# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Ported the `#![no_std]` + `#![forbid(unsafe_code)]` H8SX/1653 CPU core (`h8sx`), 32 KiB Port F SPI Mode 3 FRAM (`fram`), virtual DSP `02-05` responder (`dsp_mock`), and dual-MCU FT-891 board (`board`) with feature-gated execution observers and ported unit test suites into `ft891-sim-core`.
- Added a minimal linear-memory bump `#[global_allocator]` in `ft891-sim-wasm` for freestanding `wasm32-unknown-unknown` builds.
- Initial `ft891-sim` Rust workspace scaffold (`ft891-sim-core`, `ft891-sim-jit`, `ft891-sim-ffi`, `ft891-sim-wasm`, `ft891-sim-cli`) and `wasm32-unknown-unknown` exported indirect-table spike.

[Unreleased]: https://github.com/rwjblue/ft891-sim/commits/main
