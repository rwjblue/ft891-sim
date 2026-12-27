#!/usr/bin/env node
/**
 * Stage npm packages (`@rwjblue/ft891-sim` + platform optionalDependencies) and
 * GitHub Release tarballs + SHA256SUMS from built Cargo outputs.
 *
 * Usage:
 *   node scripts/stage-release.mjs --root-pkg [--out dist/release]
 *   node scripts/stage-release.mjs --platform <darwin-arm64|darwin-x64|linux-x64-gnu|linux-arm64-gnu|win32-x64-msvc> [--out dist/release] [--target-dir target]
 *   node scripts/stage-release.mjs --checksums [--out dist/release]
 */

import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import {
  chmodSync,
  copyFileSync,
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

export const TARGET_MATRIX = Object.freeze({
  "darwin-arm64": {
    pkgName: "@rwjblue/ft891-sim-darwin-arm64",
    dirName: "ft891-sim-darwin-arm64",
    os: ["darwin"],
    cpu: ["arm64"],
    libc: null,
    dylibExt: "dylib",
    rustTarget: "aarch64-apple-darwin",
  },
  "darwin-x64": {
    pkgName: "@rwjblue/ft891-sim-darwin-x64",
    dirName: "ft891-sim-darwin-x64",
    os: ["darwin"],
    cpu: ["x64"],
    libc: null,
    dylibExt: "dylib",
    rustTarget: "x86_64-apple-darwin",
  },
  "linux-x64-gnu": {
    pkgName: "@rwjblue/ft891-sim-linux-x64-gnu",
    dirName: "ft891-sim-linux-x64-gnu",
    os: ["linux"],
    cpu: ["x64"],
    libc: ["glibc"],
    dylibExt: "so",
    rustTarget: "x86_64-unknown-linux-gnu",
  },
  "linux-arm64-gnu": {
    pkgName: "@rwjblue/ft891-sim-linux-arm64-gnu",
    dirName: "ft891-sim-linux-arm64-gnu",
    os: ["linux"],
    cpu: ["arm64"],
    libc: ["glibc"],
    dylibPrefix: "lib",
    dylibExt: "so",
    exeExt: "",
    archiveExt: "tar.gz",
    rustTarget: "aarch64-unknown-linux-gnu",
  },
  "win32-x64-msvc": {
    pkgName: "@rwjblue/ft891-sim-win32-x64-msvc",
    dirName: "ft891-sim-win32-x64-msvc",
    os: ["win32"],
    cpu: ["x64"],
    libc: null,
    dylibPrefix: "",
    dylibExt: "dll",
    exeExt: ".exe",
    archiveExt: "zip",
    rustTarget: "x86_64-pc-windows-msvc",
  },
});

export const CLI_BINS = ["h8sx-elf-run", "c674x-run", "c674x-call", "ft891-tui", "ft891-rig"];

export function detectHostPlatformKey(platform = process.platform, arch = process.arch) {
  const map = {
    "darwin-arm64": "darwin-arm64",
    "darwin-x64": "darwin-x64",
    "linux-x64": "linux-x64-gnu",
    "linux-arm64": "linux-arm64-gnu",
    "win32-x64": "win32-x64-msvc",
  };
  return map[`${platform}-${arch}`] ?? null;
}

export function readWorkspaceVersion(root = REPO_ROOT) {
  const pkg = JSON.parse(readFileSync(path.join(root, "packages", "ft891-sim", "package.json"), "utf8"));
  const cargo = readFileSync(path.join(root, "Cargo.toml"), "utf8");
  const m = cargo.match(/\[workspace\.package\][\s\S]*?\nversion\s*=\s*"(\d+\.\d+\.\d+)"/);
  if (!m) throw new Error("Could not parse [workspace.package] version from Cargo.toml");
  if (m[1] !== pkg.version) {
    throw new Error(`Version mismatch: Cargo.toml=${m[1]} vs packages/ft891-sim/package.json=${pkg.version}`);
  }
  return pkg.version;
}

function buildStandaloneRootDts(root) {
  const napiDts = readFileSync(path.join(root, "crates", "ft891-sim-napi", "index.d.ts"), "utf8").trimEnd();
  return `${napiDts}

export { WASM_PATH, JIT_PATH, readWasmBytes, readJitSource } from "./wasm.js";

export type CliBinaryName =
  | "h8sx-elf-run"
  | "c674x-run"
  | "c674x-call"
  | "ft891-tui"
  | "ft891-rig";

export declare const PLATFORM_PACKAGES: Readonly<Record<string, string>>;
export declare const CLI_BINARIES: readonly CliBinaryName[];

export declare function resolvePlatformPackage(
  platform?: NodeJS.Platform,
  arch?: string,
): string | null;

export declare function loadNativeAddon(overridePath?: string): unknown;

export declare function getBinaryPath(name: CliBinaryName, overrideDir?: string): string;
`;
}

export function stageRootPackage({ root = REPO_ROOT, outDir, wasmPath }) {
  const version = readWorkspaceVersion(root);
  const srcWasm = wasmPath ?? path.join(root, "dist", "ft891sim.wasm");
  if (!existsSync(srcWasm)) {
    throw new Error(`Missing built WASM artifact: ${srcWasm}`);
  }
  const npmDir = path.join(outDir, "npm", "ft891-sim");
  const ghDir = path.join(outDir, "github");
  rmSync(npmDir, { recursive: true, force: true });
  mkdirSync(path.join(npmDir, "wasm"), { recursive: true });
  mkdirSync(ghDir, { recursive: true });

  const pkgSrc = path.join(root, "packages", "ft891-sim");
  for (const name of [
    "package.json",
    "index.mjs",
    "wasm.mjs",
    "wasm.d.ts",
    "c674x_wasm_jit.js",
    "c674x_wasm_jit.d.ts",
    "testing.mjs",
    "testing.d.ts",
  ]) {
    copyFileSync(path.join(pkgSrc, name), path.join(npmDir, name));
  }
  writeFileSync(path.join(npmDir, "index.d.ts"), buildStandaloneRootDts(root), "utf8");
  for (const doc of ["README.md", "LICENSE", "CHANGELOG.md"]) {
    copyFileSync(path.join(root, doc), path.join(npmDir, doc));
  }
  copyFileSync(srcWasm, path.join(npmDir, "wasm", "ft891sim.wasm"));
  copyFileSync(srcWasm, path.join(ghDir, "ft891sim.wasm"));
  copyFileSync(path.join(pkgSrc, "c674x_wasm_jit.js"), path.join(ghDir, "c674x_wasm_jit.js"));

  return { version, npmDir, wasmOut: path.join(ghDir, "ft891sim.wasm") };
}

export function stagePlatformArtifacts({
  root = REPO_ROOT,
  platformKey,
  outDir,
  releaseDir,
}) {
  const spec = TARGET_MATRIX[platformKey];
  if (!spec) {
    throw new Error(
      `Unknown platform key ${JSON.stringify(platformKey)} (expected: ${Object.keys(TARGET_MATRIX).join(", ")})`,
    );
  }
  const version = readWorkspaceVersion(root);
  const libPrefix = spec.dylibPrefix ?? "lib";
  const exeExt = spec.exeExt ?? "";
  const archiveExt = spec.archiveExt ?? "tar.gz";
  const napiLib = path.join(releaseDir, `${libPrefix}ft891_sim_napi.${spec.dylibExt}`);
  const ffiLib = path.join(releaseDir, `${libPrefix}ft891sim.${spec.dylibExt}`);
  if (!existsSync(napiLib)) {
    throw new Error(`Missing built N-API library: ${napiLib}`);
  }

  const npmDir = path.join(outDir, "npm", spec.dirName);
  const ghDir = path.join(outDir, "github");
  const bundleRoot = path.join(outDir, "bundles", `ft891-sim-v${version}-${platformKey}`);
  rmSync(npmDir, { recursive: true, force: true });
  rmSync(bundleRoot, { recursive: true, force: true });
  mkdirSync(path.join(npmDir, "bin"), { recursive: true });
  mkdirSync(path.join(bundleRoot, "bin"), { recursive: true });
  mkdirSync(ghDir, { recursive: true });

  copyFileSync(napiLib, path.join(npmDir, "ft891sim.node"));
  copyFileSync(napiLib, path.join(bundleRoot, "ft891sim.node"));
  if (existsSync(ffiLib)) {
    copyFileSync(ffiLib, path.join(bundleRoot, `${libPrefix}ft891sim.${spec.dylibExt}`));
  }

  for (const bin of CLI_BINS) {
    const fileName = `${bin}${exeExt}`;
    const src = path.join(releaseDir, fileName);
    if (!existsSync(src)) {
      throw new Error(`Missing built CLI binary: ${src}`);
    }
    const npmDst = path.join(npmDir, "bin", fileName);
    const ghDst = path.join(bundleRoot, "bin", fileName);
    copyFileSync(src, npmDst);
    copyFileSync(src, ghDst);
    if (process.platform !== "win32") {
      chmodSync(npmDst, 0o755);
      chmodSync(ghDst, 0o755);
    }
  }

  for (const doc of ["README.md", "LICENSE", "CHANGELOG.md"]) {
    copyFileSync(path.join(root, doc), path.join(npmDir, doc));
    copyFileSync(path.join(root, doc), path.join(bundleRoot, doc));
  }

  const pkgJson = {
    name: spec.pkgName,
    version,
    description: `Prebuilt ${platformKey} native N-API addon and CLI binaries for @rwjblue/ft891-sim`,
    license: "MIT",
    os: spec.os,
    cpu: spec.cpu,
    ...(spec.libc ? { libc: spec.libc } : {}),
    files: ["ft891sim.node", "bin/", "README.md", "LICENSE", "CHANGELOG.md"],
    repository: {
      type: "git",
      url: "https://github.com/rwjblue/ft891-sim.git",
    },
    homepage: "https://github.com/rwjblue/ft891-sim#readme",
    publishConfig: {
      access: "public",
    },
  };
  writeFileSync(path.join(npmDir, "package.json"), `${JSON.stringify(pkgJson, null, 2)}\n`, "utf8");

  const tarballName = `ft891-sim-v${version}-${platformKey}.${archiveExt}`;
  const tarballPath = path.join(ghDir, tarballName);
  if (archiveExt === "zip") {
    rmSync(tarballPath, { force: true });
    if (process.platform === "win32") {
      execFileSync(
        "powershell",
        [
          "-NoProfile",
          "-Command",
          `Compress-Archive -Path '${bundleRoot}' -DestinationPath '${tarballPath}' -Force`,
        ],
        { stdio: "inherit" },
      );
    } else {
      execFileSync("zip", ["-qr", tarballPath, path.basename(bundleRoot)], {
        cwd: path.dirname(bundleRoot),
        stdio: "inherit",
      });
    }
  } else {
    execFileSync(
      "tar",
      ["-czf", tarballPath, "-C", path.dirname(bundleRoot), path.basename(bundleRoot)],
      { stdio: "inherit" },
    );
  }

  return { version, npmDir, tarballPath };
}

export function writeChecksums(ghDir) {
  const entries = readdirSync(ghDir)
    .filter((name) => name !== "SHA256SUMS" && !name.startsWith("."))
    .sort();
  if (entries.length === 0) {
    throw new Error(`No release artifacts found in ${ghDir}`);
  }
  const lines = entries.map((name) => {
    const hash = createHash("sha256").update(readFileSync(path.join(ghDir, name))).digest("hex");
    return `${hash}  ${name}`;
  });
  const sumsPath = path.join(ghDir, "SHA256SUMS");
  writeFileSync(sumsPath, `${lines.join("\n")}\n`, "utf8");
  return sumsPath;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const args = process.argv.slice(2);
  let doRoot = false;
  let doChecksums = false;
  let platformKey = null;
  let outDir = path.join(REPO_ROOT, "dist", "release");
  let releaseDir = path.join(REPO_ROOT, "target", "release");
  let wasmPath = null;

  for (let i = 0; i < args.length; i++) {
    const a = args[i];
    if (a === "--root-pkg") doRoot = true;
    else if (a === "--checksums") doChecksums = true;
    else if (a === "--platform") platformKey = args[++i];
    else if (a === "--out") outDir = path.resolve(args[++i]);
    else if (a === "--release-dir") releaseDir = path.resolve(args[++i]);
    else if (a === "--wasm") wasmPath = path.resolve(args[++i]);
    else {
      console.error(`Unknown argument: ${a}`);
      process.exit(2);
    }
  }

  if (doRoot) {
    const r = stageRootPackage({ outDir, wasmPath });
    console.log(`Staged root npm package @rwjblue/ft891-sim@${r.version} -> ${r.npmDir}`);
  }
  if (platformKey) {
    const key = platformKey === "host" ? detectHostPlatformKey() : platformKey;
    if (!key) throw new Error(`Unsupported host platform: ${process.platform}-${process.arch}`);
    const r = stagePlatformArtifacts({ platformKey: key, outDir, releaseDir });
    console.log(`Staged platform ${key} (${r.version}) -> ${r.npmDir} & ${r.tarballPath}`);
  }
  if (doChecksums) {
    const sumsPath = writeChecksums(path.join(outDir, "github"));
    console.log(`Wrote ${sumsPath}`);
  }
  if (!doRoot && !platformKey && !doChecksums) {
    console.error("Specify at least one of --root-pkg, --platform <key|host>, or --checksums");
    process.exit(2);
  }
}
