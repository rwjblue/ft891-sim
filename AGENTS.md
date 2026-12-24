# ft891-sim

commit-message-default: auto

Clean-room MIT Rust simulator for the Yaesu FT-891 (MAIN `01-10` H8SX/1653, PANEL `01-01` H8SX/1653, and optional DSP `02-05` TMS320C6746).

## Constraints

- `crates/ft891-sim-core` must remain `#![no_std]` with zero runtime dependencies by default so it embeds cleanly in `wasm32-unknown-unknown` (`ft891-sim-wasm`) and `ft891-rs` (`ft891-radiosim`).
- Never commit Yaesu firmware binaries (`.bin`, `.sfl`, `.dat`, `.zip`), disassembly, Ghidra exports, or verbatim manual text. Live firmware differential tests must load images strictly from paths outside this checkout via environment variables and skip cleanly when unset.
- Keep `#[repr(C)]` layouts in `ft891-sim-core` (for C674x JIT `wasm_offset`) and `ft891-sim-ffi` (for `ft891_api.h` Python `ctypes` ABI) verified by tests.
- Track upstream C simulator parity against `rwjblue/ft-891-firmware-study` in `PORT_BASE.toml`.

## Commands

- `mise run check` — formatting, `#![no_std]` checks, `clippy -D warnings`, workspace tests, and WASM build/test.
- `mise run build-wasm` — build `dist/ft891sim.wasm` with `-C link-arg=--export-table`.
- `mise run sync-diff` — list any new upstream C simulator commits in `ft-891-firmware-study` since `PORT_BASE.toml`.
