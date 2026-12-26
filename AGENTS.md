# ft891-sim

commit-message-default: auto

Clean-room MIT Rust simulator workspace for the **Yaesu FT-891** (`MAIN` H8SX/1653, `PANEL` H8SX/1653, and optional `TMS320C6746` DSP).

## Constraints

- `crates/ft891-sim-core` must remain `#![no_std]` (`alloc`-only) and `#![forbid(unsafe_code)]` with zero runtime dependencies so it embeds cleanly in `wasm32-unknown-unknown` (`ft891-sim-wasm`) and `ft891-rs` (`ft891-radiosim`).
- Never commit Yaesu firmware binaries (`.bin`, `.sfl`, `.dat`, `.zip`), disassembly, Ghidra exports, or verbatim manual text. Live firmware tests must load images strictly from paths outside this checkout via environment variables and skip cleanly when unset.
- Keep `#[repr(C)]` layouts in `ft891-sim-core` (for `ft891-sim-jit` and `ft891-sim-wasm` `wasm_offset(0..=71)`) and `ft891-sim-ffi` (for the flat `libft891sim` C ABI) verified by unit tests.
- Keep standalone docs ([README.md](README.md), [docs/architecture.md](docs/architecture.md), [docs/walkthrough.md](docs/walkthrough.md)) in sync when public APIs, CLI flags, or crate responsibilities change.
- Whenever cutting a release of `ft891-sim`, follow [RELEASE.md](RELEASE.md) through Step 4 and bump all downstream consumers (`rwjblue/homebrew-tap`, `rwjblue/ft-891-firmware-study`, `rwjblue/ft-891-patches`, and `rwjblue/ft891-rs`) once the GitHub Release, npm packages, and `crates.io` crate are live.

## Commands

- `mise run check` — formatting, `#![no_std]` checks, `clippy -D warnings`, `cargo doc -D warnings`, workspace tests, WASM build/smoke test, and Node-API build/test.
- `mise run build-wasm` — build `dist/ft891sim.wasm` with `-C link-arg=--export-table`.
- `mise run test-wasm` — build `dist/ft891sim.wasm` and verify exported `__indirect_function_table` hot-patching in Node.js.
- `mise run build-napi` — build `dist/ft891sim.node` via plain `cargo build --release -p ft891-sim-napi`.
- `mise run test-napi` — build `dist/ft891sim.node` and run Node.js N-API parity tests.
