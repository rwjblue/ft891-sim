# Developer Walkthrough

This guide walks through each way to use `ft891-sim`: embedding `ft891-sim-core` in Rust, accelerating the Tri-MCU DSP with `ft891-sim-jit`, running the native CLI tools, calling `libft891sim` over C FFI, and building `ft891sim.wasm` for the browser.

> If you just want to interact with a running virtual FT-891 in your browser, use the hosted simulator at [ft891.n1rwj.com/simulator.html](https://ft891.n1rwj.com/simulator.html).

---

## 1. Embedding `ft891-sim-core` in Rust

### Minimal `#![no_std]` or `std` setup

`ft891-sim-core` is `#![no_std]` + `alloc` with zero runtime dependencies and `#![forbid(unsafe_code)]`.

- **Default features (`observer`):** enables `h8sx::observer`, `Board::step_ms_observed*`, and `Fram` transaction observers.
- **Minimal footprint (`default-features = false`):** compiles out all observer hooks.
- **Compact WASM caches (`default-features = false, features = ["wasm-slim"]`):** trims `C674xPktCache` and `SPLOOP` pool sizes for constrained linear-memory environments.

### Dual-MCU simulation (MAIN + PANEL + CAT + FRAM)

```rust,no_run
use ft891_sim_core::board::{Board, KeyId};
use ft891_sim_core::fram::FRAM_SIZE;

let mut board = Board::new_boxed();
board.load_main_flash(&std::fs::read("main.bin").unwrap());
board.load_panel_flash(&std::fs::read("panel.bin").unwrap());

// Optional: load persistent FRAM or seed a clean power-on marker.
board.fram.seed_power_on();
board.reset();

// Step 3 seconds to reach the normal operating screen.
board.step_ms(3_000).unwrap();

// Drive CAT commands and read back responses.
board.cat_write(b"FA014200000;MD02;IF;");
board.step_ms(100).unwrap();
let mut buf = [0u8; 128];
let n = board.cat_read(&mut buf);
println!("{}", String::from_utf8_lossy(&buf[..n]));

// Drive encoders, PTT, meters, and virtual accessories.
board.turn_main_dial(4);
board.set_meters(80, 0x20, 0x00, 0x00, 0x40, 0x80, 0x00);
board.set_fc50(true, 100);
board.step_ms(200).unwrap();

// Save FRAM back to disk.
let mut fram_dump = vec![0u8; FRAM_SIZE];
board.fram.save(&mut fram_dump);
```

### Attaching the Tri-MCU `TMS320C6746` DSP (with optional Cranelift JIT)

To run real `DSP 02-05` firmware alongside `MAIN` and `PANEL`:

```rust,no_run
use ft891_sim_core::board::Board;
use ft891_sim_core::dsp_board::DspBoard;
use ft891_sim_jit::{C674xJit, JitOptions};

let mut board = Board::new_boxed();
board.load_main_flash(&std::fs::read("main.bin").unwrap());
board.load_panel_flash(&std::fs::read("panel.bin").unwrap());

// Attach a DspBoard and load a decoded 256 KiB L2 DSP image (or a Yaesu .dat via load_dsp_dat).
let dsp_l2 = std::fs::read("dsp_l2.bin").unwrap();
board.attach_dsp(DspBoard::new_boxed());
assert!(board.load_dsp_bin(&dsp_l2, 0x1181_6f00));
board.reset();

// Optional: compile reachable L2 blocks with Cranelift on supported hosts.
let mut jit = board.dsp.as_mut().and_then(|dsp| {
    let jit = C674xJit::attach_dsp_board(
        dsp,
        &JitOptions {
            entry_pc: 0x1181_6f00,
            verbose: false,
        },
    )?;
    jit.attach_to_cpu(&mut dsp.cpu);
    Some(jit)
});

for _ in 0..50 {
    board
        .step_ms_with_dsp_aot(10, jit.as_mut().map(|j| j as &mut _))
        .unwrap();
}
```

To inject or capture `96 kHz` `McASP0` PCM audio frames, either attach the built-in `#![no_std]` `ft891_sim_core::dsp_audio::DspAudioEngine` (which synthesizes virtual HF 24 kHz 3rd-IF scenes, Hilbert-modulates `48 kHz` host voice clips, and coherently demodulates TX `slot1` IF monitor audio into `48 kHz` `f32` ring buffers) or implement a custom `ft891_sim_core::dsp_board::DspAudioHandler` and attach it with `dsp.set_audio_handler(Some(Box::new(my_handler)))`.

### Single-step wire-level probing

For tests that need exact per-instruction control over `MAIN` without automated SCI wire pumps, `Board` exposes single-step helpers:

- `board.step_main_insn()` and `board.step_main_insn_with_p17(Some(true | false))`
- `board.wdt_begin_main_slice(insns, units)` / `board.wdt_end_main_slice(boundary)`
- `board.latch_main_tpu0_1ms()` / `board.try_main_tpu0_irq()`

---

## 2. Running the Native TUI & CLI Tools (`ft891-sim-tui` & `ft891-sim-cli`)

### `ft891-tui` — Interactive Dual/Tri-MCU Pixel-LCD Terminal Simulator

Runs decoded `MAIN` + `PANEL` (and optional `DSP` `.dat` or 256 KiB L2 `.bin`) firmware interactively in any terminal with a live 160×48 Unicode half-block (`160x24`) or compact Braille (`80x12`, auto-fit or `z` / `--braille`) LCD, all 13 front-panel keys plus hold-latches (`F/A/B/C/L/M`) for chords, VFO/MULTI/RF-SQL encoders, AF pot, interactive `:` CAT prompt, PTT/CW/FC-50/meter sliders, live DSP `02-05` + C6746 RT telemetry, optional 96 kHz DSP WAV I/O, and atomic 32 KiB FRAM persistence (`R` power-cycles preserving FRAM).

```sh
cargo run --release -p ft891-sim-tui --bin ft891-tui -- \
  --main path/to/main.bin \
  --panel path/to/panel.bin \
  --dsp path/to/dsp.dat \
  --fram ~/.local/share/ft891-tui.fram
```

Pass `--help` for the full flag list (`--no-aot`, `--dsp-wav-in`, `--dsp-wav-out`, `--dsp-fail-on-overrun`, `--allow-dvs-flash`, `--braille`, `--label`).

### `ft891-rig` — Real-time FT-891 Station Bridge (PTY/TCP CAT + OS Audio + I/Q + KiwiSDR)

Hosts the full Tri-MCU FT-891 (`MAIN` + `PANEL` + `TMS320C6746` with Cranelift JIT) at real-time 1.0x wall clock so external ham software (`WSJT-X`, `FLDIGI`, `JS8Call`, `Hamlib rigctl -m 1036`, `Ham2K HaLo`) plugs straight in over a real Unix virtual serial PTY (or TCP CAT) and full-duplex OS audio (`CoreAudio` / `ALSA` / `WASAPI`, including `BlackHole` / VB-Cable).

```sh
# Boot directly from Yaesu's official firmware ZIP with virtual PTY CAT + live terminal LCD + OS audio
cargo run --release -p ft891-sim-cli --features audio --bin ft891-rig -- \
  --zip ~/Downloads/FT-891_Firmware_Update_2022_12.zip \
  --pty-link /tmp/ft891-cat \
  --fram ~/.local/share/ft891-rig.fram

# Route audio through BlackHole for WSJT-X / FLDIGI and feed a real stereo SDR I/Q capture
cargo run --release -p ft891-sim-cli --features audio --bin ft891-rig -- \
  --zip ~/Downloads/FT-891_Firmware_Update_2022_12.zip \
  --audio-out BlackHole --audio-in BlackHole \
  --iq-wav ~/SDRSharp_20261224_14074000Hz_IQ.wav

# Tune live HF airwaves from a KiwiSDR (auto-retunes KiwiSDR as you spin the FT-891 VFO)
cargo run --release -p ft891-sim-cli --features audio --bin ft891-rig -- \
  --zip ~/Downloads/FT-891_Firmware_Update_2022_12.zip \
  --kiwisdr kiwisdr.example.org:8073

# Run a loopback-only WebSocket relay so the HTTPS browser simulator can tune a plain-HTTP KiwiSDR via ws://127.0.0.1:8074
cargo run --release -p ft891-sim-cli --bin ft891-rig -- \
  --kiwi-relay 127.0.0.1:8074 --kiwisdr kiwisdr.example.org:8073
```

Run `cargo run --release -p ft891-sim-cli --features audio --bin ft891-rig -- --list-audio` to inspect available OS output/input devices. Omit `--features audio` for zero-system-dependency headless/CAT-only builds (on Linux, `--features audio` requires `libasound2-dev` and `pkg-config`).

### `h8sx-elf-run` — Standalone H8SX/1653 ELF runner

Loads an `ELF32-H8300` binary into a flat 16 MiB 24-bit address space, handles magic syscall `0xc7` (`write` to stdout/stderr), and interprets `SLEEP` with `R1 = 0xdead`, `R2 = 0xbeef` as `exit(R0)`.

```sh
cargo run --release -p ft891-sim-cli --bin h8sx-elf-run -- \
  --strict \
  --stack-floor 0xffbc00 \
  --watch-cycles-int 5000000 \
  path/to/program.elf
```

To capture NDJSON v1 execution traces (branches, calls, memory/MMIO watches, and syscalls), pair `--observe <watches.txt>` with `--events <out.ndjson>`.

### `c674x-run` — Standalone TMS320C6746 DSP system runner

Boots a decoded `256 KiB` L2 DSP image on `DspBoard` with Cranelift JIT enabled by default on supported hosts, optional WAV audio injection/capture, timed `UART0` command injection, DVS NOR write guards, and a 43-key JSON telemetry report (including `368.64 MHz` cycle-budget profiling).

```sh
cargo run --release -p ft891-sim-cli --bin c674x-run -- \
  --image path/to/dsp_l2.bin \
  --entry 0x11816f00 \
  --min-int5 40 \
  --max-cycles 12000000 \
  --wav-in rx_input.wav \
  --wav-out rx_output.wav \
  --cmd 20:310200 \
  --fail-on-overrun \
  --out-json report.json
```

Pass `--no-aot` to force pure interpreter execution for differential comparison, or `--help` for the full flag list.

### `c674x-call` — Interactive DSP routine & `DspBoard` probe

Reads line-oriented commands on `stdin` and writes one JSON response per command to `stdout`. Supports two modes:

1. **Isolated CPU mode** (direct L2 execution without board peripherals):
   ```text
   reset
   base_from_work
   reg A4 0x00000100
   write16 0x1183200c 0x0002
   run 0x11812340 0x118123fc 100000
   read_reg A4
   read32 0x1183200c
   quit
   ```
2. **Full `DspBoard` probe mode** (with Cranelift JIT, UART0 scripts, and live peripherals):
   ```text
   board_reset
   board_rx_unmuted 1
   board_default_uart
   board_uart_cmd mode_usb 310200 1
   board_run 40 12000000 100
   board_read16 0x1183200c
   board_read32 0x11832010
   quit
   ```

---

## 3. Embedding via C FFI (`ft891-sim-ffi`)

Build the `libft891sim` shared library:

```sh
cargo build --release -p ft891-sim-ffi
```

This produces `target/release/libft891sim.{dylib,so,dll}` exporting 55 `extern "C"` functions (`ft891_sim_create`, `ft891_sim_destroy`, `ft891_sim_load_main`, `ft891_sim_load_panel`, `ft891_sim_load_dsp_bin`, `ft891_sim_reset`, `ft891_sim_step_ms`, `ft891_sim_cat_write`/`read`, `ft891_sim_snapshot`/`restore`, `ft891_sim_observer_*`, etc.) and `#[repr(C)]` structs defined in `crates/ft891-sim-ffi/src/types.rs`.

`ft891_sim_snapshot` / `ft891_sim_restore` serialize the complete dual-MCU board into a deterministic fixed-size buffer (`FT891SN2`) where `MAIN` flash, `PANEL` flash, and contiguous `MAIN` RAM + I/O banks sit at fixed compile-time offsets (`MAIN_FLASH_OFFSET`, `PANEL_FLASH_OFFSET`, `MAIN_RAM_OFFSET`, `MAIN_IO_EXT_OFFSET`, `MAIN_IO_OFFSET`).

---

## 4. Building & Integrating `ft891sim.wasm` & Browser JIT (`ft891-sim-wasm`, `@rwjblue/ft891-sim/jit`)

Build the freestanding `wasm32-unknown-unknown` binary and run both the indirect-table smoke test and the full C674x WASM JIT & runtime parity suite (`tests/wasm_jit.test.mjs`):

```sh
mise run test-wasm
```

For browser and Node.js consumers, `@rwjblue/ft891-sim` bundles both artifacts in lockstep so hosts never need knowledge of internal `C674xCpu` offsets or `wasm_get_dsp_rt_field` layouts:

- **`@rwjblue/ft891-sim/wasm`:** Exports `WASM_PATH`, `readWasmBytes()`, `JIT_PATH`, and `readJitSource()` for staging `ft891sim.wasm` and `c674x_wasm_jit.js` side-by-side in static sites.
- **`@rwjblue/ft891-sim/jit` (`packages/ft891-sim/c674x_wasm_jit.js`):** Zero-import ESM module exporting `compileAndAttachWasmJit`, `detachWasmJit`, `supportsWasmTailCall`, `WASM_TAIL_CALL_PROBE`, `readDspJitPollState`, `readDspRtSnapshot`, `formatSimFaultMessage`, `createDspJitController`, and `computeAdaptiveStepBudget`.

Key contract points for browser/JS hosts:

- **Zero host imports:** `WebAssembly.instantiate(bytes, {})` requires no WASI or JS import stubs, and `c674x_wasm_jit.js` has zero outgoing module imports so workers can load it directly with content-hashed `?v=` query strings.
- **Stable linear memory:** A static `10 MiB` `.bss` bump allocator backs 2 dual-MCU radio slots (`0`, `1`), 1 shared `DspBoard`, and a single lazily allocated `512 KiB` snapshot staging buffer; no `memory.grow()` occurs after instantiation, so typed array views (`Uint8Array`, `Int32Array`, `Float32Array`) stay valid.
- **Core board snapshots (`wasm_snapshot_*` / `F891SNAP`):** Unlike the session-layer `FT891SN2` fixed-offset format (which embeds flash ROMs for `ft891-sim-ffi`/`ft891-sim-napi`), `ft891_sim_core::snapshot` (`F891SNAP` magic, CRC-32 verified, max `512 KiB`) serializes only mutable dual-MCU or Tri-MCU state and preserves `main_mcu.flash`, `panel_mcu.flash`, `audio_handler`, and `dvs_nor_buf` in place. Browser hosts query `wasm_snapshot_schema_version()` for cache-key versioning and `wasm_snapshot_buf_ptr()` / `wasm_snapshot_buf_cap()` for the reusable staging buffer:
  - **Export:** call `wasm_snapshot_export(slot)` -> byte length (`> 0`) written to `wasm_snapshot_buf_ptr()`, then copy that slice out of WASM linear memory (e.g. gzip and store in `IndexedDB`).
  - **Import:** first load matching `MAIN`/`PANEL` flash (and attach/init DSP for Tri-MCU slots so `DspBoard` attachment matches), copy the snapshot bytes into `wasm_snapshot_buf_ptr()`, and call `wasm_snapshot_import(slot, len)` -> `1` on success (`0` on magic/schema/CRC/DSP-attachment/bounds failure without mutating board state). Importing into a Tri-MCU slot invalidates `C674xPktCache` and disarms any previously attached WASM JIT table slot so the host can re-warm and re-attach JIT cleanly.
- **WASM JIT hot-patching:** The module exports `__indirect_function_table` (`-C link-arg=--export-table`), `wasm_offset(0..=71)` for `C674xCpu` struct offsets, `wasm_aot_discover*` for block discovery, 18 `rt_*` direct helpers, and `wasm_get_aot_slot()` / `wasm_enable_aot()` for patching dynamically compiled WebAssembly JIT blocks directly into the table. Normal hosts use `createDspJitController()` / `compileAndAttachWasmJit()` from `@rwjblue/ft891-sim/jit`; see `tests/wasm_table_spike.mjs` for the minimal low-level table-patching spike.
- **48 kHz DSP WebAudio & stereo I/Q streaming (`wasm_audio_*`):** Hosts enable live `McASP0` synthesis and capture with `wasm_audio_enable(1)` and select a scene via `wasm_audio_set_scene(scene, noise_pct, qrn_enable, tx_mon_enable)`. Before each `wasm_step_ms`, the runtime calls `Board::sync_dsp_audio_params()` to sync active VFO frequency, RX/TX mode, IF shift, CW pitch, TX state, scope status, and any active stereo I/Q 64-bin FFT spectrum into `MAIN AN3`. Hosts drain `48 kHz` mono `f32` speaker/TX-monitor audio from `wasm_audio_tx_buf_ptr()` after calling `wasm_audio_drain_tx(max_samples)`, push `48 kHz` mic, mono RX voice, or arbitrary-rate (`4..192 kHz`) interleaved stereo SDR `(I, Q)` frames via `wasm_audio_in_buf_ptr()` + `wasm_audio_push_mic(count)` / `wasm_audio_push_rx_voice(count)` / `wasm_audio_set_rx_iq(center_hz, sample_rate_hz, swap_iq)` + `wasm_audio_push_rx_iq(complex_frames)`, and inspect ring occupancy, I/Q config, hardware mute, AF DAC, scope mute, and TX/RX IF Q15 peak/RMS levels via `wasm_audio_get_stat(slot, field_id)`.
