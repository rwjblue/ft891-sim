#!/usr/bin/env node
/**
 * Prepare a dated release commit locally (without creating a git tag or publishing):
 *   1. Promotes CHANGELOG.md ## [Unreleased] -> ## [X.Y.Z] - YYYY-MM-DD and updates compare links
 *   2. Bumps Cargo.toml workspace.package.version + internal workspace.dependencies pins
 *   3. Bumps packages/ft891-sim/package.json version + exact optionalDependencies pins
 *   4. Refreshes Cargo.lock (when --skip-cargo-lock is not passed)
 *
 * Usage:
 *   node scripts/prepare-release.mjs <X.Y.Z> [--date YYYY-MM-DD] [--root <dir>] [--skip-cargo-lock]
 */

import { execFileSync } from "node:child_process";
import { readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { parseAndValidateChangelog } from "./validate-changelog.mjs";

const REPO_URL = "https://github.com/rwjblue/ft891-sim";
const SEMVER_RE = /^\d+\.\d+\.\d+$/;
const ISO_DATE_RE = /^\d{4}-\d{2}-\d{2}$/;

export function promoteChangelog(text, version, date) {
  if (!SEMVER_RE.test(version)) {
    throw new Error(`Invalid SemVer version: ${JSON.stringify(version)}`);
  }
  if (!ISO_DATE_RE.test(date)) {
    throw new Error(`Invalid ISO date: ${JSON.stringify(date)}`);
  }
  const parsed = parseAndValidateChangelog(text);
  if (!parsed.ok) {
    throw new Error(`Existing CHANGELOG.md is invalid:\n- ${parsed.errors.join("\n- ")}`);
  }
  if (parsed.releases.some((r) => r.version === version)) {
    throw new Error(`Version [${version}] already exists in CHANGELOG.md`);
  }

  const normalized = text.replace(/\r\n/g, "\n");
  const unreleasedIdx = normalized.indexOf("## [Unreleased]\n");
  if (unreleasedIdx < 0) {
    throw new Error(`Could not locate "## [Unreleased]" heading`);
  }
  const afterUnreleased = unreleasedIdx + "## [Unreleased]\n".length;
  const nextHeadingMatch = normalized.slice(afterUnreleased).match(/\n(## \[|\[Unreleased\]:)/);
  if (!nextHeadingMatch) {
    throw new Error("Could not find boundary after ## [Unreleased]");
  }
  const boundaryIdx = afterUnreleased + nextHeadingMatch.index;
  const unreleasedBody = normalized.slice(afterUnreleased, boundaryIdx).trim();
  if (!unreleasedBody) {
    throw new Error("## [Unreleased] has no entries to release");
  }

  let updated =
    normalized.slice(0, unreleasedIdx) +
    `## [Unreleased]\n\n## [${version}] - ${date}\n\n${unreleasedBody}\n` +
    normalized.slice(boundaryIdx);

  const prevVersion = parsed.releases[0]?.version ?? null;
  const newUnreleasedRef = `[Unreleased]: ${REPO_URL}/compare/v${version}...HEAD`;
  const newReleaseRef = prevVersion
    ? `[${version}]: ${REPO_URL}/compare/v${prevVersion}...v${version}`
    : `[${version}]: ${REPO_URL}/releases/tag/v${version}`;

  if (/^\[Unreleased\]:\s+\S+$/m.test(updated)) {
    updated = updated.replace(/^\[Unreleased\]:\s+\S+$/m, `${newUnreleasedRef}\n${newReleaseRef}`);
  } else {
    updated = `${updated.trimEnd()}\n\n${newUnreleasedRef}\n${newReleaseRef}\n`;
  }

  const check = parseAndValidateChangelog(updated);
  if (!check.ok) {
    throw new Error(`Promoted CHANGELOG.md failed validation:\n- ${check.errors.join("\n- ")}`);
  }
  return updated;
}

export function bumpCargoToml(text, version) {
  let out = text.replace(
    /(\[workspace\.package\][\s\S]*?\nversion\s*=\s*")\d+\.\d+\.\d+(")/,
    `$1${version}$2`,
  );
  for (const dep of ["ft891-sim-core", "ft891-sim-jit", "ft891-sim-session"]) {
    const re = new RegExp(`(${dep}\\s*=\\s*\\{[^\\n]*?version\\s*=\\s*")\\d+\\.\\d+\\.\\d+(")`);
    out = out.replace(re, `$1${version}$2`);
  }
  return out;
}

export function bumpNpmPackageJson(text, version) {
  const pkg = JSON.parse(text);
  pkg.version = version;
  if (pkg.optionalDependencies && typeof pkg.optionalDependencies === "object") {
    for (const key of Object.keys(pkg.optionalDependencies)) {
      if (key.startsWith("@rwjblue/ft891-sim-")) {
        pkg.optionalDependencies[key] = version;
      }
    }
  }
  return `${JSON.stringify(pkg, null, 2)}\n`;
}

export function prepareRelease({ root, version, date, skipCargoLock = false }) {
  const changelogPath = path.join(root, "CHANGELOG.md");
  const cargoTomlPath = path.join(root, "Cargo.toml");
  const npmPkgPath = path.join(root, "packages", "ft891-sim", "package.json");

  const nextChangelog = promoteChangelog(readFileSync(changelogPath, "utf8"), version, date);
  const nextCargo = bumpCargoToml(readFileSync(cargoTomlPath, "utf8"), version);
  const nextNpm = bumpNpmPackageJson(readFileSync(npmPkgPath, "utf8"), version);

  writeFileSync(changelogPath, nextChangelog, "utf8");
  writeFileSync(cargoTomlPath, nextCargo, "utf8");
  writeFileSync(npmPkgPath, nextNpm, "utf8");

  if (!skipCargoLock) {
    execFileSync("cargo", ["update", "--workspace", "--offline"], {
      cwd: root,
      stdio: "inherit",
    });
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const args = process.argv.slice(2);
  let version = null;
  let date = new Date().toISOString().slice(0, 10);
  let root = process.cwd();
  let skipCargoLock = false;
  for (let i = 0; i < args.length; i++) {
    const a = args[i];
    if (a === "--date") date = args[++i];
    else if (a === "--root") root = path.resolve(args[++i]);
    else if (a === "--skip-cargo-lock") skipCargoLock = true;
    else if (!a.startsWith("-") && !version) version = a;
    else {
      console.error(`Unknown argument: ${a}`);
      process.exit(2);
    }
  }
  if (!version) {
    console.error(
      "Usage: node scripts/prepare-release.mjs <X.Y.Z> [--date YYYY-MM-DD] [--root <dir>] [--skip-cargo-lock]",
    );
    process.exit(2);
  }
  prepareRelease({ root, version, date, skipCargoLock });
  console.log(`Prepared ft891-sim release v${version} (${date}) in ${root} (no tag created).`);
}
