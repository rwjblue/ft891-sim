#!/usr/bin/env node
/**
 * Release tooling, changelog validation, preparation, and packaged npm clean-install tests.
 */

import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import {
  chmodSync,
  copyFileSync,
  cpSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  extractReleaseNotes,
  parseAndValidateChangelog,
} from "../scripts/validate-changelog.mjs";
import {
  bumpCargoToml,
  bumpNpmPackageJson,
  prepareRelease,
  promoteChangelog,
} from "../scripts/prepare-release.mjs";
import {
  CLI_BINS,
  TARGET_MATRIX,
  detectHostPlatformKey,
  stagePlatformArtifacts,
  stageRootPackage,
  writeChecksums,
} from "../scripts/stage-release.mjs";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

test("validate-changelog accepts repository CHANGELOG.md and extracts 0.1.0 notes", () => {
  const text = readFileSync(path.join(REPO_ROOT, "CHANGELOG.md"), "utf8");
  const res = parseAndValidateChangelog(text);
  assert.equal(res.ok, true, `CHANGELOG.md validation errors:\n${res.errors.join("\n")}`);
  assert.ok(res.releases.some((r) => r.version === "0.1.0"));

  const notes = extractReleaseNotes(text, "0.1.0");
  assert.match(notes, /### Added/);
  assert.match(notes, /ft891-sim-core/);
  assert.match(notes, /Full Changelog.*releases\/tag\/v0\.1\.0/);
  assert.doesNotMatch(notes, /## \[Unreleased\]/);
  assert.throws(() => extractReleaseNotes(text, "9.9.9"), /not found/);
});

test("validate-changelog rejects missing PR links, empty sections, and bad compare refs", () => {
  const missingPr = `# Changelog

## [Unreleased]

### Added

- Something without a PR link.

## [0.1.0] - 2026-12-24

### Added

- Initial release ([#1](https://github.com/rwjblue/ft891-sim/pull/1)).

[Unreleased]: https://github.com/rwjblue/ft891-sim/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/rwjblue/ft891-sim/releases/tag/v0.1.0
`;
  const r1 = parseAndValidateChangelog(missingPr);
  assert.equal(r1.ok, false);
  assert.ok(r1.errors.some((e) => /PR link/.test(e)));

  const badRef = `# Changelog

## [Unreleased]

## [0.1.0] - 2026-12-24

### Added

- Initial release ([#1](https://github.com/rwjblue/ft891-sim/pull/1)).

[Unreleased]: https://github.com/rwjblue/ft891-sim/compare/v0.0.1...HEAD
`;
  const r2 = parseAndValidateChangelog(badRef);
  assert.equal(r2.ok, false);
  assert.ok(r2.errors.some((e) => /\[Unreleased\] link mismatch/.test(e)));
  assert.ok(r2.errors.some((e) => /\[0\.1\.0\] link mismatch/.test(e)));

  const emptySection = `# Changelog

## [Unreleased]

### Fixed

## [0.1.0] - 2026-12-24

### Added

- Initial release ([#1](https://github.com/rwjblue/ft891-sim/pull/1)).

[Unreleased]: https://github.com/rwjblue/ft891-sim/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/rwjblue/ft891-sim/releases/tag/v0.1.0
`;
  const r3 = parseAndValidateChangelog(emptySection);
  assert.equal(r3.ok, false);
  assert.ok(r3.errors.some((e) => /Empty section/.test(e)));
});

test("prepare-release promotes Unreleased and bumps Cargo.toml + npm pins in a disposable checkout", () => {
  const work = mkdtempSync(path.join(tmpdir(), "ft891-sim-prep-"));
  try {
    mkdirSync(path.join(work, "packages", "ft891-sim"), { recursive: true });
    copyFileSync(path.join(REPO_ROOT, "CHANGELOG.md"), path.join(work, "CHANGELOG.md"));
    copyFileSync(path.join(REPO_ROOT, "Cargo.toml"), path.join(work, "Cargo.toml"));
    copyFileSync(
      path.join(REPO_ROOT, "packages", "ft891-sim", "package.json"),
      path.join(work, "packages", "ft891-sim", "package.json"),
    );

    // Ensure Unreleased has at least one entry even after a real release commit lands.
    const currentCl = readFileSync(path.join(work, "CHANGELOG.md"), "utf8");
    const prevLatest = parseAndValidateChangelog(currentCl).releases[0].version;
    const seededCl = currentCl.replace(
      /## \[Unreleased\]\r?\n/,
      "## [Unreleased]\n\n### Added\n\n- Synthetic release test entry ([#999](https://github.com/rwjblue/ft891-sim/pull/999)).\n",
    );
    writeFileSync(path.join(work, "CHANGELOG.md"), seededCl, "utf8");

    prepareRelease({
      root: work,
      version: "9.8.7",
      date: "2026-12-31",
      skipCargoLock: true,
    });

    const nextCl = readFileSync(path.join(work, "CHANGELOG.md"), "utf8");
    const checked = parseAndValidateChangelog(nextCl);
    assert.equal(checked.ok, true, checked.errors.join("\n"));
    assert.equal(checked.releases[0].version, "9.8.7");
    assert.equal(checked.releases[0].date, "2026-12-31");
    assert.ok(checked.releases.some((r) => r.version === "0.1.0"), "preserves prior release history");

    const extracted = extractReleaseNotes(nextCl, "9.8.7");
    assert.match(extracted, /Synthetic release test entry/);
    assert.doesNotMatch(extracted, /pull\/1\)/);
    assert.match(extracted, new RegExp(`compare/v${prevLatest.replace(/\./g, "\\.")}\\.\\.\\.v9\\.8\\.7`));

    const nextCargo = readFileSync(path.join(work, "Cargo.toml"), "utf8");
    assert.match(nextCargo, /\[workspace\.package\][\s\S]*?version = "9\.8\.7"/);
    assert.match(nextCargo, /ft891-sim-core = \{ version = "9\.8\.7"/);
    assert.match(nextCargo, /ft891-sim-jit = \{ version = "9\.8\.7"/);
    assert.match(nextCargo, /ft891-sim-session = \{ version = "9\.8\.7"/);

    const nextPkg = JSON.parse(
      readFileSync(path.join(work, "packages", "ft891-sim", "package.json"), "utf8"),
    );
    assert.equal(nextPkg.version, "9.8.7");
    for (const [dep, ver] of Object.entries(nextPkg.optionalDependencies)) {
      assert.equal(ver, "9.8.7", `optionalDependency ${dep} must match release version`);
    }

    // Pure helpers sanity
    assert.throws(() => promoteChangelog(nextCl, "9.8.7", "2026-12-31"), /already exists/);
    assert.match(bumpCargoToml(nextCargo, "1.2.3"), /version = "1\.2\.3"/);
    assert.equal(JSON.parse(bumpNpmPackageJson(JSON.stringify(nextPkg), "1.2.3")).version, "1.2.3");
  } finally {
    rmSync(work, { recursive: true, force: true });
  }
});

test("staged @rwjblue/ft891-sim packages load cleanly from disposable node_modules without scripts", () => {
  const hostKey = detectHostPlatformKey();
  const wasmPath = path.join(REPO_ROOT, "dist", "ft891sim.wasm");
  const napiPath = path.join(REPO_ROOT, "dist", "ft891sim.node");
  if (!hostKey || !existsSync(wasmPath) || !existsSync(napiPath)) {
    return;
  }

  const work = mkdtempSync(path.join(tmpdir(), "ft891-sim-stage-"));
  try {
    const fakeReleaseDir = path.join(work, "fake-release");
    mkdirSync(fakeReleaseDir, { recursive: true });
    const spec = TARGET_MATRIX[hostKey];
    const libPrefix = spec.dylibPrefix ?? "lib";
    const exeExt = spec.exeExt ?? "";
    const archiveExt = spec.archiveExt ?? "tar.gz";
    copyFileSync(napiPath, path.join(fakeReleaseDir, `${libPrefix}ft891_sim_napi.${spec.dylibExt}`));
    for (const bin of CLI_BINS) {
      const binFile = `${bin}${exeExt}`;
      const realBin = [
        path.join(REPO_ROOT, "target", spec.rustTarget, "release", binFile),
        path.join(REPO_ROOT, "target", "release", binFile),
      ].find((p) => existsSync(p));
      const dst = path.join(fakeReleaseDir, binFile);
      if (realBin) {
        copyFileSync(realBin, dst);
      } else {
        writeFileSync(dst, "#!/bin/sh\necho synthetic-ok\n", "utf8");
      }
      if (process.platform !== "win32") {
        chmodSync(dst, 0o755);
      }
    }

    const outDir = path.join(work, "release");
    const rootRes = stageRootPackage({ root: REPO_ROOT, outDir, wasmPath });
    const platRes = stagePlatformArtifacts({
      root: REPO_ROOT,
      platformKey: hostKey,
      outDir,
      releaseDir: fakeReleaseDir,
    });
    const sumsPath = writeChecksums(path.join(outDir, "github"));
    const sumsText = readFileSync(sumsPath, "utf8");
    assert.match(sumsText, /ft891sim\.wasm/);
    assert.match(sumsText, /c674x_wasm_jit\.js/);
    assert.match(
      sumsText,
      new RegExp(`ft891-sim-v${rootRes.version}-${hostKey}\\.${archiveExt.replace(/\./g, "\\.")}`),
    );

    // Simulate a clean `npm ci --ignore-scripts` layout in a disposable consumer directory
    const consumer = path.join(work, "consumer");
    const scopeDir = path.join(consumer, "node_modules", "@rwjblue");
    mkdirSync(scopeDir, { recursive: true });
    cpSync(rootRes.npmDir, path.join(scopeDir, "ft891-sim"), { recursive: true });
    cpSync(platRes.npmDir, path.join(scopeDir, spec.dirName), { recursive: true });

    const probe = `
      import assert from "node:assert/strict";
      import { existsSync } from "node:fs";
      import { WASM_PATH, JIT_PATH, readWasmBytes, readJitSource } from "@rwjblue/ft891-sim/wasm";
      import {
        compileAndAttachWasmJit,
        createDspJitController,
        readDspRtSnapshot,
        formatSimFaultMessage,
        supportsWasmTailCall,
      } from "@rwjblue/ft891-sim/jit";
      import { RadioSim, FLASH_SIZE, getBinaryPath, resolvePlatformPackage, renderLcdPng } from "@rwjblue/ft891-sim";
      import {
        LCD_WIDTH,
        LCD_HEIGHT,
        LCD_FB_SIZE,
        lcdPixel,
        countLitPixels,
        diffLcd,
        lcdRegionNonEmpty,
        renderLcdAscii,
        renderLcdBraille,
        renderLcdStripPng,
        writeLcdPng,
        writeLcdStripPng,
      } from "@rwjblue/ft891-sim/testing";
      assert.ok(existsSync(WASM_PATH));
      assert.ok(existsSync(JIT_PATH));
      assert.match(readJitSource(), /compileAndAttachWasmJit/);
      assert.equal(typeof compileAndAttachWasmJit, "function");
      assert.equal(typeof createDspJitController, "function");
      assert.equal(typeof readDspRtSnapshot, "function");
      assert.equal(typeof formatSimFaultMessage, "function");
      assert.equal(typeof supportsWasmTailCall(), "boolean");
      const { instance } = await WebAssembly.instantiate(readWasmBytes(), {});
      assert.ok(instance.exports.__indirect_function_table instanceof WebAssembly.Table);
      assert.equal(FLASH_SIZE, 393216);
      assert.equal(LCD_WIDTH, 160);
      assert.equal(LCD_HEIGHT, 48);
      assert.equal(LCD_FB_SIZE, 960);
      assert.equal(resolvePlatformPackage(), ${JSON.stringify(spec.pkgName)});
      assert.ok(existsSync(getBinaryPath("h8sx-elf-run")));
      const sim = new RadioSim();
      try {
        assert.equal(sim.getStatus().simMs, 0);
        const fb = sim.getLcd();
        assert.equal(lcdPixel(fb, 0, 0), false);
        assert.equal(countLitPixels(fb), 0);
        assert.equal(diffLcd(fb, fb), 0);
        assert.equal(lcdRegionNonEmpty(fb, [0, 0, 16, 16]), false);
        assert.equal(renderLcdAscii(fb).split("\\n").length, 24);
        assert.equal(renderLcdBraille(fb).split("\\n").length, 12);
        const png = sim.renderLcdPng();
        assert.deepEqual(png, renderLcdPng(fb));
        const strip = renderLcdStripPng([{ fb, label: "BOOT", theme: "monochrome" }]);
        assert.equal(strip[0], 137);
        assert.equal(typeof writeLcdPng, "function");
        assert.equal(typeof writeLcdStripPng, "function");
      } finally {
        sim.close();
      }
      console.log("PACKAGED_IMPORT_OK");
    `;
    const out = execFileSync(process.execPath, ["--input-type=module", "-e", probe], {
      cwd: consumer,
      env: { ...process.env, FT891_SIM_NAPI_PATH: "", FT891_SIM_BIN_DIR: "" },
      encoding: "utf8",
    });
    assert.match(out, /PACKAGED_IMPORT_OK/);
  } finally {
    rmSync(work, { recursive: true, force: true });
  }
});
