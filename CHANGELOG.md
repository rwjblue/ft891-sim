# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Added `Board::step_main_insn` in `ft891-sim-core` so cycle-level serial timing probes can single-step `MAIN` against the live board bus without automated SCI wire pumps.
- Extended `c674x-call` (`ft891-sim-cli`) with `write16`/`read16`, `read_reg`, and interactive `DspBoard` probe commands (`board_reset`, `board_rx_unmuted`, `board_default_uart`, `board_uart_cmd`, `board_run` with Cranelift JIT, `board_read16`, `board_read32`) so downstream DSP acceptance suites can inspect L2 state and staged UART toggles without compiling C probes ([#8](https://github.com/rwjblue/ft891-sim/pull/8)).
- Ported the isolated TMS320C674x routine runner (`c674x-call` in `ft891-sim-cli`, matching `sim/tools/c674x_call.c` from `ft-891-firmware-study` `#755`) and updated `PORT_BASE.toml` to `337e2ab7` (`#757`) with `sim/tools/` tracked in `mise run sync-diff` ([#7](https://github.com/rwjblue/ft891-sim/pull/7)).
- Synced `SPRUFE8B §4.2.14` 4-phase `MPYDP` operand sampling and its `INTDP -> MPYDP` regression test from `ft-891-firmware-study` `51167d20`, advancing `PORT_BASE.toml` to full upstream parity ([#6](https://github.com/rwjblue/ft891-sim/pull/6)).
- Built the pure-Rust Cranelift (`0.121.2`) JIT accelerator (`ft891-sim-jit`) for TMS320C674x L2 execute packets, superblocks, and steady-state `SPLOOP` kernels with halfword + fetch-packet-header SMC invalidation and bounded SHA-256 in-memory caching, wired into `ft891-sim-ffi` and `c674x-run` ([#5](https://github.com/rwjblue/ft891-sim/pull/5)).
- Ported the freestanding `wasm32-unknown-unknown` browser runtime (`wasm_api`) and double-buffered C674x WebAssembly JIT bridge (`wasm_dsp_jit_bridge`) into `ft891-sim-wasm`, exporting all 96 `wasm_*`/`rt_*` functions, `wasm_offset(0..=71)`, and `__indirect_function_table` (230 KiB `.wasm`, 100% compatible with `c674x_wasm_jit.js`) ([#4](https://github.com/rwjblue/ft891-sim/pull/4)).
- Ported the `#![no_std]` + `#![forbid(unsafe_code)]` TMS320C674x VLIW DSP core (`c674x`, with `#[repr(C)]` `wasm_offset(0..71)`-compatible layouts), full FT-891 DSP peripheral board (`dsp_board` including EMIFA CS2 JEDEC CFI NOR, DVS guards, McASP0/EDMA3 96 kHz PCM callbacks, and 368.64 MHz profiler), Tri-MCU `Board` + `libft891sim` FFI wiring, and the `c674x-run` CLI runner (WAV I/O + 37-field JSON metrics) ([#3](https://github.com/rwjblue/ft891-sim/pull/3)).
- Ported `h8sx-elf-run` (`ft891-sim-cli`) with ELF32-H8300 loading, magic syscall `0xc7`, `sleep` exit codes, `--strict`, `--stack-floor`, `--watch-pc-int`, `--watch-cycles-int`, and `--observe`/`--events` NDJSON v1 output ([#2](https://github.com/rwjblue/ft891-sim/pull/2)).
- Ported the `libft891sim` flat C ABI (`ft891-sim-ffi`) exporting all 54 `ft891_api.h` symbols, exact `#[repr(C)]` struct layouts, lossless fixed-size `Board` snapshot/restore (with `Fram`/`DspMock` raw-state helpers in `ft891-sim-core`), and full dual-MCU + FRAM observer/checkpoint provenance ([#2](https://github.com/rwjblue/ft891-sim/pull/2)).
- Ported the `#![no_std]` + `#![forbid(unsafe_code)]` H8SX/1653 CPU core (`h8sx`), 32 KiB Port F SPI Mode 3 FRAM (`fram`), virtual DSP `02-05` responder (`dsp_mock`), and dual-MCU FT-891 board (`board`) with feature-gated execution observers and ported unit test suites into `ft891-sim-core` ([#1](https://github.com/rwjblue/ft891-sim/pull/1)).
- Added a minimal linear-memory bump `#[global_allocator]` in `ft891-sim-wasm` for freestanding `wasm32-unknown-unknown` builds.
- Initial `ft891-sim` Rust workspace scaffold (`ft891-sim-core`, `ft891-sim-jit`, `ft891-sim-ffi`, `ft891-sim-wasm`, `ft891-sim-cli`) and `wasm32-unknown-unknown` exported indirect-table spike.

[Unreleased]: https://github.com/rwjblue/ft891-sim/commits/main
