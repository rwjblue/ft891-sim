# ft891-sim

Clean-room MIT Rust simulator workspace for the **Yaesu FT-891** (dual-MCU `H8SX/1653` MAIN + PANEL and optional Tri-MCU `TMS320C6746` DSP).

Never distributes Yaesu firmware; all live firmware runs load user-supplied stock or patched images strictly from outside this repository.

## Workspace crates

| Path | Description |
| --- | --- |
| `crates/ft891-sim-core` | `#![no_std]`, zero-dependency simulator core (H8SX/1653 CPU, SPI Mode 3 FRAM, DSP mock, dual/tri-MCU board, C674x DSP core & peripheral board, feature-gated execution observer). |
| `crates/ft891-sim-jit` | Pure-Rust Cranelift JIT accelerator for the TMS320C6746 DSP core. |
| `crates/ft891-sim-ffi` | `cdylib` exporting the flat `libft891sim` C ABI (`ft891_api.h`) for Python `ctypes` frontends and acceptance suites. |
| `crates/ft891-sim-wasm` | `#![no_std]` `wasm32-unknown-unknown` build exporting `ft891sim.wasm` and the C674x WASM JIT indirect-table bridge. |
| `crates/ft891-sim-cli` | Native `h8sx-elf-run`, `c674x-run`, and `c674x-call` command-line runners. |

## Local development

```sh
mise run check
```

See [CHANGELOG.md](CHANGELOG.md) for unreleased changes and [PORT_BASE.toml](PORT_BASE.toml) for upstream C99 parity tracking against `rwjblue/ft-891-firmware-study`. MIT licensed; not affiliated with Yaesu.
