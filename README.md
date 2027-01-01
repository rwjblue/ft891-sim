# ft891-sim

Clean-room MIT Rust simulator for the **Yaesu FT-891** transceiver — modeling both Renesas `H8SX/1653` microcontrollers (`MAIN` + `PANEL`), 32 KiB SPI Mode 3 FRAM, front-panel controls and 160×48 monochrome LCD, CAT/FC-50/ATAS-120A peripherals, and an optional cycle-accurate Texas Instruments `TMS320C6746` VLIW DSP (`96 kHz` audio + `EMIFA CS2` NOR flash) with native Cranelift JIT and freestanding WebAssembly runtimes.

- **Try it live in the browser:** [ft891.n1rwj.com/simulator.html](https://ft891.n1rwj.com/simulator.html) *(hosted by the companion [FT-891 Firmware Study](https://github.com/rwjblue/ft-891-firmware-study) using `ft891sim.wasm` built from this repository)*
- **Rust core crate on crates.io:** [`ft891-sim-core`](https://crates.io/crates/ft891-sim-core) (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero runtime dependencies)
- **Deep dives:** [Architecture](docs/architecture.md) · [Developer Walkthrough](docs/walkthrough.md) · [Changelog](CHANGELOG.md) · [Releasing](RELEASE.md)

> **Firmware notice:** This repository never distributes Yaesu firmware or manual content. Running real stock or patched FT-891 images requires supplying your own firmware files from outside this checkout.

## Workspace crates

| Crate | Published | Purpose |
| --- | :---: | --- |
| [`crates/ft891-sim-core`](crates/ft891-sim-core) | `crates.io` | `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero-dependency simulator core: `H8SX/1653` CPU (`h8sx`), SPI Mode 3 FRAM (`fram`), virtual DSP responder (`dsp_mock`), dual/tri-MCU board (`board`), `TMS320C6746` VLIW DSP core (`c674x`), DSP peripheral board (`dsp_board`), built-in 96 kHz ↔ 48 kHz virtual HF band & TX IF audio engine (`dsp_audio`), lossless `F891SNAP` core board snapshots (`snapshot`), and feature-gated execution observers. |
| [`crates/ft891-sim-jit`](crates/ft891-sim-jit) | internal | Pure-Rust Cranelift JIT accelerator for `TMS320C6746` L2 execute packets, superblocks, and steady-state `SPLOOP` kernels (`x86_64`, `aarch64`, `riscv64`, `s390x`, with safe interpreter fallback elsewhere). |
| [`crates/ft891-sim-session`](crates/ft891-sim-session) | internal | Pure-Rust stateful `SimSession` layer (board lifecycle, Cranelift JIT wiring, DSP PCM audio, deterministic `FT891SN4` board snapshots, provenance-checked observer checkpoints, and a deterministic monochrome `160x48` LCD PNG renderer) shared by native frontends. |
| [`crates/ft891-sim-ffi`](crates/ft891-sim-ffi) | internal | `libft891sim` `cdylib` exporting 55 flat `extern "C"` symbols and 9 `#[repr(C)]` telemetry structs over `ft891-sim-session` for C and Python `ctypes` frontends. |
| [`crates/ft891-sim-napi`](crates/ft891-sim-napi) | internal | Node-API (`napi-rs`) native addon exposing a disposable `RadioSim` class (`dist/ft891sim.node`), `renderLcdPng` / `renderLcdStripPng` PNG encoders, owned typed arrays, and `index.d.ts` declarations for Node.js/TypeScript callers without `npm` or `node-gyp`. |
| [`crates/ft891-sim-wasm`](crates/ft891-sim-wasm) | internal | Freestanding `wasm32-unknown-unknown` build (`ft891sim.wasm`) with a static `10 MiB` linear-memory allocator, 2 dual-MCU slots + shared Tri-MCU DSP, 96 `extern "C"` exports (including `wasm_audio_*` 48 kHz + stereo I/Q streaming buffers and `wasm_snapshot_*` `F891SNAP` board snapshots), `wasm_offset(0..=71)` layout introspection, and an exported `__indirect_function_table` JIT bridge. |
| [`crates/ft891-sim-cli`](crates/ft891-sim-cli) | internal | Four native command-line tools: `ft891-rig` (real-time Tri-MCU station bridge with virtual PTY/TCP CAT, full-duplex OS audio, stereo I/Q WAV, live KiwiSDR I/Q, and Unicode terminal LCD), `h8sx-elf-run` (ELF32-H8300 runner), `c674x-run` (standalone DSP + WAV audio + 43-key JSON profiler), and `c674x-call` (interactive stdin/stdout DSP routine and `DspBoard` probe). |
| [`crates/ft891-sim-tui`](crates/ft891-sim-tui) | internal | Interactive dual/tri-MCU pixel-LCD terminal simulator (`ft891-tui`) built on `ft891-sim-session` and `crossterm` with 160×48 half-block/Braille rendering, all 13 front-panel keys + chord hold-latches, encoders/pots, CAT prompt, live meter/PTT/CW/FC-50 controls, DSP telemetry, WAV audio I/O, and FRAM persistence. |

## Quickstart (Rust)

Add `ft891-sim-core` to your `Cargo.toml` (`default-features = false` disables execution observers when you don't need instruction/FRAM tracing):

```toml
[dependencies]
ft891-sim-core = { version = "0.2", default-features = false }
```

Boot a dual-MCU virtual FT-891, send a CAT command, and inspect the 160×48 monochrome LCD framebuffer:

```rust,no_run
use ft891_sim_core::board::{Board, KeyId, LCD_FB_SIZE};

let main_flash: Vec<u8> = std::fs::read("path/to/main.bin").unwrap();
let panel_flash: Vec<u8> = std::fs::read("path/to/panel.bin").unwrap();

let mut board = Board::new_boxed();
board.load_main_flash(&main_flash);
board.load_panel_flash(&panel_flash);
board.reset();

// Boot for 3 virtual seconds (steps MAIN, PANEL, SCI wires, timers, FRAM, and DSP mock).
board.step_ms(3_000).expect("board fault during boot");

// Query VFO-A frequency over the virtual CAT port (MAIN SCI4).
board.cat_write(b"FA;");
board.step_ms(50).expect("board fault during CAT poll");
let mut reply = [0u8; 64];
let n = board.cat_read(&mut reply);
println!("CAT reply: {}", String::from_utf8_lossy(&reply[..n]));

// Press a front-panel key and inspect the 960-byte (160x48 1-bpp) LCD framebuffer.
board.set_key(KeyId::Menu as u32, true);
board.step_ms(80).unwrap();
board.set_key(KeyId::Menu as u32, false);
let fb: &[u8; LCD_FB_SIZE] = board.lcd_framebuffer();
println!("LCD writes: {}, first byte: {:#04x}", board.lcd_write_count, fb[0]);
```

For Tri-MCU DSP attachment, `DspAudioHandler` audio callbacks, native Cranelift JIT, CLI usage, FFI, and WASM embedding, see the [Developer Walkthrough](docs/walkthrough.md).

## CLI tools, Node-API & WASM builds

Build and run the native CLI tools directly with Cargo:

```sh
# Launch the interactive pixel-LCD FT-891 terminal simulator (dual-MCU or Tri-MCU with --dsp)
cargo run --release -p ft891-sim-tui --bin ft891-tui -- \
  --main path/to/main.bin --panel path/to/panel.bin --dsp path/to/dsp.dat

# Launch the live real-time FT-891 Station Bridge (virtual PTY CAT + OS audio + terminal LCD)
cargo run --release -p ft891-sim-cli --features audio --bin ft891-rig -- \
  --zip path/to/FT-891_Firmware_Update_2022_12.zip --pty-link /tmp/ft891-cat

# Connect to a live KiwiSDR over WebSocket (auto-follows the FT-891 VFO) or play a stereo SDR I/Q WAV
cargo run --release -p ft891-sim-cli --features audio --bin ft891-rig -- \
  --zip path/to/FT-891_Firmware_Update_2022_12.zip --kiwisdr host.example:8073

# Or expose a loopback-only WebSocket relay for the HTTPS browser simulator to tune any plain-HTTP KiwiSDR
cargo run --release -p ft891-sim-cli --bin ft891-rig -- \
  --kiwi-relay 127.0.0.1:8074 --kiwisdr host.example:8073

# Execute a standalone H8SX ELF binary (with optional strict write checks and NDJSON observer)
cargo run --release -p ft891-sim-cli --bin h8sx-elf-run -- path/to/test.elf

# Run a decoded 256 KiB TMS320C6746 L2 DSP image with WAV audio and Cranelift JIT
cargo run --release -p ft891-sim-cli --bin c674x-run -- \
  --image path/to/dsp_l2.bin --wav-in rx.wav --wav-out out.wav --out-json report.json

# Interactively probe isolated C674x routines or full DspBoard state over stdin/stdout JSON
cargo run --release -p ft891-sim-cli --bin c674x-call -- path/to/dsp_l2.bin
```

Build and smoke-test the freestanding WebAssembly module (`dist/ft891sim.wasm`) and Node-API addon (`dist/ft891sim.node`):

```sh
mise run test-wasm
mise run test-napi
```

## Local development

Requires Rust `1.85+` (`1.88+` for `ft891-sim-napi`, pinned via `mise.toml` along with Node.js for the WASM and N-API test suites) and the `wasm32-unknown-unknown` target (`rustup target add wasm32-unknown-unknown`).

```sh
mise run check
```

`mise run check` runs `cargo fmt --all -- --check`, `#![no_std]` and `wasm-slim` feature checks on `ft891-sim-core`, `cargo clippy --workspace --all-targets -- -D warnings`, `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`, `cargo test --workspace`, `mise run test-wasm`, `mise run test-napi`, `scripts/validate-changelog.mjs`, and `tests/release.test.mjs`.

## Installing prebuilt binaries & packages

Tagged releases publish prebuilt binaries for macOS (`arm64`, `x64`) and Linux (`x64-gnu`, `arm64-gnu`) with zero build scripts required:

- **Homebrew (macOS & Linux CLIs + `libft891sim`):**
  ```sh
  brew install rwjblue/tap/ft891-sim
  ```
  Installs `ft891-rig`, `ft891-tui`, `h8sx-elf-run`, `c674x-run`, `c674x-call`, and `libft891sim` from [`rwjblue/homebrew-tap`](https://github.com/rwjblue/homebrew-tap/blob/main/Formula/ft891-sim.rb).
- **mise (GitHub Releases backend):**
  ```sh
  mise use -g github:rwjblue/ft891-sim
  ```
- **npm (Node-API `RadioSim`, CLI binaries, and freestanding WASM):**
  ```sh
  npm install @rwjblue/ft891-sim
  ```
  Bundles `wasm/ft891sim.wasm` (`@rwjblue/ft891-sim/wasm`), the zero-import browser C674x WASM JIT & DSP runtime module (`@rwjblue/ft891-sim/jit`, `JIT_PATH`/`readJitSource()`), deterministic monochrome LCD PNG & framebuffer test helpers (`@rwjblue/ft891-sim/testing`: `renderLcdPng`, `renderLcdStripPng`, `writeLcdPng`, `writeLcdStripPng`, `lcdPixel`, `countLitPixels`, `diffLcd`, `lcdRegionNonEmpty`, `renderLcdAscii`, `renderLcdBraille`), and host-platform `optionalDependencies` (`darwin-arm64`, `darwin-x64`, `linux-x64-gnu`, `linux-arm64-gnu`) with Sigstore provenance.
- **GitHub Releases & crates.io:** Release tarballs, `ft891sim.wasm`, `c674x_wasm_jit.js`, and `SHA256SUMS` live on [GitHub Releases](https://github.com/rwjblue/ft891-sim/releases); the `#![no_std]` core crate is published as [`ft891-sim-core`](https://crates.io/crates/ft891-sim-core). See [RELEASE.md](RELEASE.md) for the release and OIDC publishing steps.

## Related repositories

- **[`rwjblue/ft-891-firmware-study`](https://github.com/rwjblue/ft-891-firmware-study)** — Clean-room FT-891 firmware documentation, hardware maps, and the live browser simulator at [ft891.n1rwj.com/simulator.html](https://ft891.n1rwj.com/simulator.html).
- **[`rwjblue/ft891-rs`](https://github.com/rwjblue/ft891-rs)** — `#![no_std]` Rust SDK (`ft891-head`, `ft891-cat`, `ft891-tft-ui`) and `ft891-radiosim` test harness built on `ft891-sim-core`.
- **[`rwjblue/ft-891-patches`](https://github.com/rwjblue/ft-891-patches)** — Open-source FT-891 firmware mods verified end-to-end against `ft891-sim`.

MIT licensed. Not affiliated with Yaesu Musen Co., Ltd.
