# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.5.0] - 2027-01-01

### Added

- Added `MAIN AN5` (`REM` / FH-2 keypad ladder, `io_addrf` `ch[5]`) ADC input support (`Board::adc_rem`, `Board::set_rem_adc`/`rem_adc`, `SimSession::set_rem_adc`/`rem_adc`, `RadioSim.setRemAdc`/`remAdc`, `ft891_sim_set_rem_adc`/`ft891_sim_rem_adc`, and `wasm_set_rem_adc`/`wasm_rem_adc`) wired into both `MainBus` and `MainSlowBus` with default idle `0`; bumped `F891SNAP` schema to v4 and session snapshots to `FT891SN4` ([#43](https://github.com/rwjblue/ft891-sim/pull/43)).

## [0.4.1] - 2026-12-27

### Added

- Added `@rwjblue/ft891-sim-win32-x64-msvc` to `@rwjblue/ft891-sim`'s `optionalDependencies`, enabled OIDC npm publishing for `win32-x64-msvc` in `.github/workflows/release.yml`, and made `tests/release.test.mjs` cross-platform for native Windows package smoke tests ([#40](https://github.com/rwjblue/ft891-sim/pull/40)).

## [0.4.0] - 2026-12-27

### Added

- Added a deterministic pure-Rust monochrome FT-891 160×48 LCD PNG renderer (`ft891_sim_session::lcd_png`, `SimSession::render_lcd_png`, N-API `renderLcdPng`/`renderLcdStripPng`/`RadioSim.renderLcdPng`) with realistic transflective `monochrome`/`monochrome-dim`/`monochrome-off`/`amber` themes, bezel/caption support, and vertical/horizontal comparison strips, plus the `@rwjblue/ft891-sim/testing` subpath with LCD pixel/diff/ASCII/Braille and PNG capture helpers ([#38](https://github.com/rwjblue/ft891-sim/pull/38)).
- Unified `ft891-rig` interactive front-panel controls with `ft891-tui` via a headless `RigInputController` and cross-platform `crossterm` terminal UI (macOS, Linux, and Windows): all 13 front-panel keys, Shift-latched multi-key chords, non-blocking timed hold presets (`1`/`2`/`N`), VFO/MULTI/RF-SQL/AF dials, PTT/CW/FC-50/RF Scope toggles, `?` help overlay, and an interactive `:` CAT prompt with live reply capture ([#36](https://github.com/rwjblue/ft891-sim/pull/36)).
- Added Windows (`x86_64-pc-windows-msvc` / `win32-x64-msvc`) CI verification (`napi-windows`) and GitHub Release `.zip` distribution support in `scripts/stage-release.mjs` and `.github/workflows/release.yml`, plus a live stock Tri-MCU firmware Cranelift JIT + CAT + `F891SNAP` v3 smoke test (`stock_firmware_tri_mcu_smoke`) wired into CI when `FT891_STOCK_TOKEN` is configured ([#35](https://github.com/rwjblue/ft891-sim/pull/35)).

### Changed

- Replaced `actions/setup-node@v4` with `jdx/mise-action` (pinning Node from `mise.toml`) and upgraded `actions/upload-artifact` / `actions/download-artifact` to `v7` / `v8` across GitHub Actions workflows ([#35](https://github.com/rwjblue/ft891-sim/pull/35)).

## [0.3.0] - 2026-12-26

### Added

- Added opt-in baud-accurate `MAIN SCI4` (CAT) UART RX/TX pacing (`Board::set_cat_baud_accurate`, `SimSession::set_cat_baud_accurate`, `RadioSim.setCatBaudAccurate`, `ft891_sim_set_cat_baud_accurate`, `wasm_set_cat_baud_accurate`, and `ft891-rig --cat-baud-accurate`) honoring the programmed `SMR`/`BRR` bit rate and frame width (`Pφ = 22.1184 MHz`, 4800–38400 bps 8N2) while keeping fast slice-paced delivery as the default; bumped `F891SNAP` schema to v3 and session snapshots to `FT891SN3` ([#32](https://github.com/rwjblue/ft891-sim/pull/32)).

## [0.2.1] - 2026-12-26

### Added

- Bundled the zero-import client-side `TMS320C674x` WebAssembly JIT compiler, DSP telemetry/fault diagnostics, JIT lifecycle controller, and adaptive pacing helpers inside `@rwjblue/ft891-sim` (`@rwjblue/ft891-sim/jit`, `JIT_PATH`/`readJitSource()` in `@rwjblue/ft891-sim/wasm`, and `c674x_wasm_jit.js` on GitHub Releases) with full lockstep CI verification (`tests/wasm_jit.test.mjs`) ([#30](https://github.com/rwjblue/ft891-sim/pull/30)).

## [0.2.0] - 2026-12-25

### Added

- Enforced `TMS320C674x` register write-port structural hazards and same-cycle WAW register collisions deterministically with `FaultPipeline` across the interpreter, fast-op executor, and Cranelift JIT, added `port_mask` to `F891SNAP` schema v2, and fixed `SPLOOPW` predicate-exit termination ([#26](https://github.com/rwjblue/ft891-sim/pull/26)).
- Added prebuilt release distribution packaging (`@rwjblue/ft891-sim` zero-script npm `optionalDependencies`, GitHub Release tarballs with `SHA256SUMS`, and OIDC `crates.io`/npm publishing workflow), changelog validation & release preparation scripts (`RELEASE.md`), and a loopback-only `--kiwi-relay` WebSocket mode in `ft891-rig` for HTTPS browser simulator access to plain-HTTP `KiwiSDR` receivers ([#24](https://github.com/rwjblue/ft891-sim/pull/24)).
- Added allocation-free, IEEE CRC-32-verified `F891SNAP` core board snapshots (`ft891_sim_core::snapshot`) and reusable staging-buffer `wasm_snapshot_*` exports (`ft891-sim-wasm`) for instant post-boot browser caching with automatic non-flattened `SPLOOP` downgrade on `wasm-slim` builds ([#22](https://github.com/rwjblue/ft891-sim/pull/22)).
- Added the `ft891-sim-tui` crate (`ft891-tui` binary): interactive dual/tri-MCU pixel-LCD terminal simulator built on `ft891-sim-session` and `crossterm` with 160×48 Unicode half-block and Braille rendering, all 13 front-panel keys + hold presets + latchable chord holds, VFO/MULTI/RF-SQL/AF controls, interactive `:` CAT prompt, PTT/CW/FC-50/meter sliders, DSP/DVS/WDT/C6746 RT telemetry, optional 96 kHz DSP WAV injection/capture, atomic 32 KiB FRAM persistence, and a headless testable `TuiController` ([#20](https://github.com/rwjblue/ft891-sim/pull/20)).
- Added the `ft891-rig` native real-time FT-891 station bridge CLI (`crates/ft891-sim-cli`): boots `MAIN` + `PANEL` + Cranelift-JIT `TMS320C6746` DSP directly from Yaesu `.zip` / `.sfl` / `.bin` / `.dat` firmware with optional 32 KiB FRAM persistence, bridges CAT over a virtual Unix PTY (`--pty-link`) and/or TCP (`--tcp-cat`), streams full-duplex 48 kHz OS audio (`cpal`, `--audio-out` / `--audio-in` / `--list-audio`), supports virtual HF band, stereo SDR I/Q `.wav` (`auxi` + filename center-frequency detection), and live `KiwiSDR` WebSocket I/Q auto-following VFO, and renders the live 160×48 LCD in Unicode half-blocks ([#18](https://github.com/rwjblue/ft891-sim/pull/18)).
- Unified the virtual HF band across 24 kHz 3rd-IF audio (`DspAudioEngine`) and `MAIN`'s built-in LCD RF Scope (`MAIN AN3`) with 80m–6m CW/SSB/8-FSK FT8 sub-bands and QSB fading, added a `#![no_std]` stereo SDR I/Q complex upconverter and 64-point radix-2 FFT scope analyzer (`RfScopeSpectrum`, `Board::sync_dsp_audio_params()`), and exported `wasm_audio_set_rx_iq` / `wasm_audio_push_rx_iq` / `wasm_audio_clear_rx_iq` in `ft891-sim-wasm` ([#17](https://github.com/rwjblue/ft891-sim/pull/17)).
- Added freestanding `#![no_std]` `ft891_sim_core::dsp_audio` 96 kHz ↔ 48 kHz audio engine with a virtual HF 24 kHz 3rd-IF band synthesizer (`HfBand`, `CwPileup`, `TestBench`), broadband QRN impulses, 4+4 IIR all-pass Hilbert SSB voice modulator, coherent TX IF monitor demodulator, `GP0[9]` TX carrier gate (`PH2`) wiring in `Board`, and `wasm_audio_*` streaming exports in `ft891-sim-wasm` ([#15](https://github.com/rwjblue/ft891-sim/pull/15)).
- Extracted `ft891-sim-session` and added the `ft891-sim-napi` Node-API addon crate (`dist/ft891sim.node` + `index.d.ts`) exposing a disposable `RadioSim` class for Node.js/TypeScript callers without `node-gyp` ([#14](https://github.com/rwjblue/ft891-sim/pull/14)).

### Changed

- Expanded the `wasm-slim` `SPLOOP` template cache, pre-decoded hot compact C674x ops, and tightened `SPLOOP` AOT dispatch to accelerate browser Tri-MCU DSP boot and runtime performance ([#21](https://github.com/rwjblue/ft891-sim/pull/21)).
- Made `ft891-sim-cli`'s `audio` (`cpal` / ALSA / CoreAudio) feature opt-in (`default = []`) so downstream Linux and macOS builds of `h8sx-elf-run`, `c674x-run`, and `c674x-call` require zero system audio headers (`libasound2-dev` / `bindgen`) ([#19](https://github.com/rwjblue/ft891-sim/pull/19)).
- Added standalone repository documentation (`README.md`, `docs/architecture.md`, `docs/walkthrough.md`), removed the retired `PORT_BASE.toml` / `mise run sync-diff` C99-tracking scaffold, deprecated `ft891_sim_core::PORT_BASE_SHA`, scrubbed stale C99-port and drifted inline/rustdoc comments across all five crates, and enabled `cargo doc -D warnings` in local checks and CI ([#13](https://github.com/rwjblue/ft891-sim/pull/13)).

## [0.1.0] - 2026-12-24

### Added

- Clean-room `#![no_std]` + `#![forbid(unsafe_code)]` Rust `ft891-sim-core` crate implementing the Yaesu FT-891 dual-MCU `H8SX/1653` MAIN + PANEL board, SPI Mode 3 FRAM, virtual DSP `02-05` responder, `TMS320C6746` VLIW DSP core and peripheral board (EMIFA CS2 NOR, DVS guards, McASP0/EDMA3 96 kHz audio, 368.64 MHz profiler), feature-gated execution observers, and single-step `MAIN` wire-probe helpers ([#1](https://github.com/rwjblue/ft891-sim/pull/1), [#3](https://github.com/rwjblue/ft891-sim/pull/3), [#6](https://github.com/rwjblue/ft891-sim/pull/6), [#9](https://github.com/rwjblue/ft891-sim/pull/9), [#10](https://github.com/rwjblue/ft891-sim/pull/10)).
- Pure-Rust Cranelift JIT accelerator (`ft891-sim-jit`), flat `libft891sim` C ABI library with fixed-size snapshots (`ft891-sim-ffi`), freestanding `wasm32-unknown-unknown` browser runtime + double-buffered C674x WASM JIT bridge (`ft891-sim-wasm`), and native CLI runners `h8sx-elf-run`, `c674x-run`, and `c674x-call` (`ft891-sim-cli`) ([#2](https://github.com/rwjblue/ft891-sim/pull/2), [#4](https://github.com/rwjblue/ft891-sim/pull/4), [#5](https://github.com/rwjblue/ft891-sim/pull/5), [#7](https://github.com/rwjblue/ft891-sim/pull/7), [#8](https://github.com/rwjblue/ft891-sim/pull/8)).
- Optimized H8SX `FastSliceBus` + single `run_loop` and C674x cached-packet hot loops under `opt-level = "s"` with deduplicated cross-crate cold-op codegen for `ft891sim.wasm` ([#11](https://github.com/rwjblue/ft891-sim/pull/11)).

[Unreleased]: https://github.com/rwjblue/ft891-sim/compare/v0.5.0...HEAD
[0.5.0]: https://github.com/rwjblue/ft891-sim/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/rwjblue/ft891-sim/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/rwjblue/ft891-sim/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/rwjblue/ft891-sim/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/rwjblue/ft891-sim/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/rwjblue/ft891-sim/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/rwjblue/ft891-sim/releases/tag/v0.1.0
