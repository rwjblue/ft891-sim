#!/usr/bin/env node
/**
 * Validate Keep a Changelog structure, PR links, and compare references in CHANGELOG.md,
 * and optionally extract a single dated release's notes for GitHub Releases.
 *
 * Usage:
 *   node scripts/validate-changelog.mjs [--file CHANGELOG.md] [--extract X.Y.Z]
 */

import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const REPO_URL = "https://github.com/rwjblue/ft891-sim";
const VALID_SECTIONS = new Set([
  "Added",
  "Changed",
  "Deprecated",
  "Removed",
  "Fixed",
  "Security",
]);
const RELEASE_HEADING_RE = /^## \[(\d+\.\d+\.\d+)\] - (\d{4}-\d{2}-\d{2})$/;
const LINK_REF_RE = /^\[([^\]]+)\]:\s+(\S+)$/;
const PR_TRAILER_RE = /\(\[#\d+\]\(https:\/\/github\.com\/rwjblue\/ft891-sim\/pull\/\d+\)(?:,\s+\[#\d+\]\(https:\/\/github\.com\/rwjblue\/ft891-sim\/pull\/\d+\))*\)\.?$/;

export function parseAndValidateChangelog(text, repoUrl = REPO_URL) {
  const errors = [];
  const lines = text.replace(/\r\n/g, "\n").split("\n");

  if (lines[0] !== "# Changelog") {
    errors.push(`Line 1 must be "# Changelog" (found ${JSON.stringify(lines[0])})`);
  }

  const releases = [];
  let unreleasedFound = false;
  let current = null;
  let currentSection = null;
  let currentSectionBullets = 0;
  const linkRefs = new Map();

  const finishSection = () => {
    if (current && currentSection && currentSectionBullets === 0) {
      errors.push(`Empty section "### ${currentSection}" under [${current.version}]`);
    }
    currentSection = null;
    currentSectionBullets = 0;
  };

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const lineNo = i + 1;

    const refMatch = line.match(LINK_REF_RE);
    if (refMatch) {
      finishSection();
      current = null;
      const [, label, url] = refMatch;
      if (linkRefs.has(label)) {
        errors.push(`Duplicate link reference [${label}] at line ${lineNo}`);
      }
      linkRefs.set(label, url);
      continue;
    }

    if (line === "## [Unreleased]") {
      finishSection();
      if (unreleasedFound) {
        errors.push(`Duplicate "## [Unreleased]" heading at line ${lineNo}`);
      }
      if (releases.length > 0) {
        errors.push(`"## [Unreleased]" at line ${lineNo} must appear before dated releases`);
      }
      unreleasedFound = true;
      current = { version: "Unreleased", date: null, startLine: i, bodyLines: [] };
      continue;
    }

    if (line.startsWith("## ")) {
      finishSection();
      const m = line.match(RELEASE_HEADING_RE);
      if (!m) {
        errors.push(
          `Invalid release heading at line ${lineNo}: ${JSON.stringify(line)} (expected "## [X.Y.Z] - YYYY-MM-DD")`,
        );
        current = null;
        continue;
      }
      const [, version, date] = m;
      if (releases.some((r) => r.version === version)) {
        errors.push(`Duplicate release version [${version}] at line ${lineNo}`);
      }
      current = { version, date, startLine: i, bodyLines: [] };
      releases.push(current);
      continue;
    }

    if (!current) continue;

    if (line.startsWith("### ")) {
      finishSection();
      const name = line.slice(4);
      if (!VALID_SECTIONS.has(name)) {
        errors.push(
          `Invalid subsection "### ${name}" at line ${lineNo} (expected one of: ${[...VALID_SECTIONS].join(", ")})`,
        );
      }
      currentSection = name;
      currentSectionBullets = 0;
      current.bodyLines.push(line);
      continue;
    }

    if (line.startsWith("- ")) {
      if (!currentSection) {
        errors.push(`Bullet at line ${lineNo} is not inside a ### section`);
      } else {
        currentSectionBullets += 1;
      }
      // Support multi-line wrapped bullets by scanning continuation lines when checking the PR trailer.
      let fullBullet = line;
      let j = i + 1;
      while (j < lines.length && lines[j].startsWith("  ") && !lines[j].startsWith("  - ")) {
        fullBullet += " " + lines[j].trim();
        j += 1;
      }
      if (!PR_TRAILER_RE.test(fullBullet)) {
        errors.push(
          `Bullet at line ${lineNo} must end with full Markdown PR link(s) like ([#N](${repoUrl}/pull/N))`,
        );
      }
      current.bodyLines.push(line);
      continue;
    }

    current.bodyLines.push(line);
  }
  finishSection();

  if (!unreleasedFound) {
    errors.push(`Missing "## [Unreleased]" heading`);
  }

  // Validate chronological ordering (newest first)
  for (let i = 1; i < releases.length; i++) {
    if (releases[i].date > releases[i - 1].date) {
      errors.push(
        `Release [${releases[i].version}] (${releases[i].date}) appears after older date [${releases[i - 1].version}] (${releases[i - 1].date})`,
      );
    }
  }

  // Validate compare/tag footer references
  if (releases.length > 0) {
    const latest = releases[0].version;
    const expectedUnreleased = `${repoUrl}/compare/v${latest}...HEAD`;
    const actualUnreleased = linkRefs.get("Unreleased");
    if (actualUnreleased !== expectedUnreleased) {
      errors.push(
        `[Unreleased] link mismatch: expected ${expectedUnreleased}, got ${actualUnreleased ?? "<missing>"}`,
      );
    }
    for (let i = 0; i < releases.length; i++) {
      const curr = releases[i].version;
      const prev = releases[i + 1]?.version ?? null;
      const expected = prev
        ? `${repoUrl}/compare/v${prev}...v${curr}`
        : `${repoUrl}/releases/tag/v${curr}`;
      const actual = linkRefs.get(curr);
      if (actual !== expected) {
        errors.push(
          `[${curr}] link mismatch: expected ${expected}, got ${actual ?? "<missing>"}`,
        );
      }
    }
  }

  return { ok: errors.length === 0, errors, releases, linkRefs };
}

export function extractReleaseNotes(text, version) {
  const result = parseAndValidateChangelog(text);
  if (!result.ok) {
    throw new Error(`Invalid changelog:\n- ${result.errors.join("\n- ")}`);
  }
  const rel = result.releases.find((r) => r.version === version);
  if (!rel) {
    throw new Error(`Release version [${version}] not found in changelog`);
  }
  const body = rel.bodyLines.join("\n").trim();
  if (!body) {
    throw new Error(`Release version [${version}] has empty notes`);
  }
  const compareUrl = result.linkRefs.get(version);
  return compareUrl ? `${body}\n\n**Full Changelog**: ${compareUrl}\n` : `${body}\n`;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const args = process.argv.slice(2);
  let file = "CHANGELOG.md";
  let extractVersion = null;
  for (let i = 0; i < args.length; i++) {
    if (args[i] === "--file") {
      file = args[++i];
    } else if (args[i] === "--extract") {
      extractVersion = args[++i];
    } else {
      console.error(`Unknown argument: ${args[i]}`);
      process.exit(2);
    }
  }
  const text = readFileSync(file, "utf8");
  if (extractVersion) {
    try {
      process.stdout.write(extractReleaseNotes(text, extractVersion));
    } catch (err) {
      console.error(err instanceof Error ? err.message : String(err));
      process.exit(1);
    }
  } else {
    const res = parseAndValidateChangelog(text);
    if (!res.ok) {
      console.error(`CHANGELOG validation failed (${file}):`);
      for (const e of res.errors) console.error(`  - ${e}`);
      process.exit(1);
    }
    console.log(
      `CHANGELOG.md OK (${res.releases.length} dated release${res.releases.length === 1 ? "" : "s"}, latest ${res.releases[0]?.version ?? "none"})`,
    );
  }
}
