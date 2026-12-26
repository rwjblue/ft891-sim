# Releasing `ft891-sim`

All artifacts in this workspace ship together under a single SemVer version (`vX.Y.Z`):

- **Rust crate (`crates.io`):** `ft891-sim-core`
- **npm packages (`npmjs.com`, zero-script `optionalDependencies`):**
  - `@rwjblue/ft891-sim` (bundles `wasm/ft891sim.wasm` and resolves the host platform package)
  - `@rwjblue/ft891-sim-darwin-arm64`
  - `@rwjblue/ft891-sim-darwin-x64`
  - `@rwjblue/ft891-sim-linux-x64-gnu`
  - `@rwjblue/ft891-sim-linux-arm64-gnu`
- **GitHub Release assets:** `ft891sim.wasm`, `ft891-sim-vX.Y.Z-<platform>.tar.gz` (`ft891sim.node`, `libft891sim.{dylib,so}`, `h8sx-elf-run`, `c674x-run`, `c674x-call`, `ft891-tui`, `ft891-rig`), and `SHA256SUMS`.

## One-time OIDC Trusted Publishing setup

Before pushing your first automated tag, configure OIDC Trusted Publishing (no long-lived secrets needed):

1. **crates.io** → `ft891-sim-core` → **Settings → Trusted Publishing**:
   - Repository: `rwjblue/ft891-sim`
   - Workflow filename: `release.yml`
2. **npmjs.com** → Trusted Publisher on each of the five packages above (`@rwjblue/ft891-sim` and the four `@rwjblue/ft891-sim-<platform>` packages):
   - Repository: `rwjblue/ft891-sim`
   - Workflow filename: `release.yml`
   - *(If a scoped package does not yet exist on npmjs.com, either publish an initial placeholder or create the package before enabling OIDC trusted publishing.)*

## Step 1: Prepare the release in a PR

Run the local preparation script in a clean branch/workspace (this updates `CHANGELOG.md`, `Cargo.toml`, `Cargo.lock`, and `packages/ft891-sim/package.json` without creating a tag or publishing):

```sh
node scripts/prepare-release.mjs 0.2.0
mise run check
```

Open a PR titled `chore(release): prepare v0.2.0`, verify CI is green, and squash-merge it into `main`.

## Step 2: Optional dry-run staging (no publish)

You can trigger the **Release** workflow manually (`workflow_dispatch`) from `main` to build, stage, and smoke-test all matrix artifacts without publishing.

## Step 3: Push the approved release tag

Once the preparation PR is merged on `main`, tag the exact `main` commit and push the tag:

```sh
git fetch origin main
git tag -a v0.2.0 origin/main -m "Release v0.2.0"
git push origin v0.2.0
```

`.github/workflows/release.yml` will validate the tag against `origin/main`, `Cargo.toml`, `packages/ft891-sim/package.json`, and `CHANGELOG.md`, build and smoke-test the artifacts once without credentials, and then publish in order:

1. GitHub Release (`SHA256SUMS` + tarballs + `ft891sim.wasm`, using extracted `CHANGELOG.md` notes)
2. npm platform packages → `@rwjblue/ft891-sim` (`--provenance --access public`)
3. `ft891-sim-core` on `crates.io` (`--locked`)

Every publish step checks whether the exact version is already live before uploading, so re-running a partially failed workflow on the same tag is safe. Never move an existing release tag.

## Step 4: Bump downstream consumers

After the GitHub Release assets (`SHA256SUMS`), npm packages, and `crates.io` crate are live, update every downstream consumer so the whole FT-891 suite stays in lockstep on the new release:

1. **`rwjblue/homebrew-tap`:** Update `Formula/ft891-sim.rb` with the new version, release tarball URLs, and SHA-256 digests from `SHA256SUMS` so `brew upgrade rwjblue/tap/ft891-sim` picks up the release.
2. **`rwjblue/ft-891-firmware-study`:** Bump `@rwjblue/ft891-sim` in `package.json` / `package-lock.json` and update `rev` in `data/ft891-sim.toml` to the released commit SHA, then run `mise run check` and `mise run test-site` so `site/web/ft891sim.wasm` and `site/web/c674x_wasm_jit.js` re-stage cleanly.
3. **`rwjblue/ft-891-patches`:** Bump `@rwjblue/ft891-sim` in `package.json` / `package-lock.json` and verify `mise run check` (plus dual-MCU acceptance in CI).
4. **`rwjblue/ft891-rs`:** Update `ft891-sim-core` in `crates/ft891-radiosim/Cargo.toml` (for minor/major bumps) and refresh `Cargo.lock`, then verify `mise run check` (and `FT891_MAIN_BIN=... mise run sim-test` when available).
