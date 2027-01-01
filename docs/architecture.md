# Architecture

`ft891-sim` models the digital control and baseband-DSP planes of the Yaesu FT-891 in pure safe Rust (`#![no_std]` + `alloc` in `ft891-sim-core`), with optional native and WebAssembly JIT acceleration for the `TMS320C6746` DSP.

```text
                           ┌─────────────────────────────────────────┐
                           │             ft891-sim-core              │
                           │      (#![no_std], forbid(unsafe))       │
                           │                                         │
  Front panel inputs ─────►│  PANEL H8SX/1653 ◄── SCI4/5 ──► MAIN    │◄────► CAT (SCI4)
  LCD (160x48 1-bpp) ◄─────│  (384 KiB Flash,              H8SX/1653 │◄────► FC-50 (SCI6)
  LEDs / Sidetone    ◄─────│   40 KiB RAM)                 (384 KiB, │◄────► ATAS-120A
                           │                                40 KiB)  │◄────► FRAM (32 KiB SPI)
                           │                                  │      │
                           │                            SCI2 / DRST  │
                           │                        ┌─────────┴───────────┐
                           │                        ▼                     ▼
                           │               DspMock (default)    DspBoard (Tri-MCU)
                           │               fast protocol stub   TMS320C6746 VLIW
                           │                                    256 KiB L2, 96 kHz
                           │                                    McASP0/EDMA3, NOR
                           └────────────────────────┬─────────────────────┘
                                                    │ C674xAotHook
                               ┌─────────────────────┼─────────────────────┐
                               ▼                     ▼                     ▼
                        ft891-sim-jit        ft891-sim-session       ft891-sim-wasm
                       (Cranelift JIT)    (SimSession + snapshots)  (ft891sim.wasm)
                                                     │                     │
                                       ┌─────────────┼─────────────┐       │
                                       ▼             ▼             ▼       ▼
                                ft891-sim-ffi  ft891-sim-tui  ft891-sim-napi  Browser JS JIT host
                                (libft891sim)   (ft891-tui)   (ft891sim.node) (ft891.n1rwj.com/simulator)
                                       │
                                ft891-sim-cli
                    (ft891-rig, h8sx-elf-run, c674x-*)
```

## 1. Dual-MCU Board (`H8SX/1653` MAIN + PANEL)

`Board` (`ft891_sim_core::board::Board`) owns two independent `H8sxCpu` cores and their `McuState` memory/peripheral banks (`384 KiB` flash at `0x000000`, `40 KiB` internal RAM at `0xff2000..=0xffbfff`, `4 KiB` extended I/O at `0xffe000..=0xffeffe`, and `4 KiB` I/O at `0xfff000..=0xffffff`).

### Virtual-time pacing (`step_ms`)

Each virtual millisecond is divided into `slices_per_ms` interleaved slices (default `16`):

1. **Clock scaling (`SCKCR`) & WDT slices:** Each MCU scales its instruction budget (`main_insns_per_slice` / `panel_insns_per_slice`, default `691`, ≈ `11.06 M` insns/s) by its effective `ICK` divider, and allocates fifths of `Pφ` to the hardware watchdog (`Wdt`, `TCSR.CKS` dividers `2..=131072`) for the slice.
2. **Fast-slice execution (`FastSliceBus`):** Non-observed stepping hoists direct flash and RAM slices into a single concrete `FastSliceBus<'a>`, allowing `MAIN` and `PANEL` to share one monomorphized `H8sxCpu::run_loop` while routing MMIO and `PANEL`'s watched LCD framebuffer (`0xff38b8..0xff3c78`) to cold `H8sxSlowBus` handlers.
3. **Wire pumping & peripheral IRQs:** Between slices, `Board` pumps bytes across all five virtual UARTs (`MAIN SCI5` ↔ `PANEL SCI4`, `MAIN SCI2` ↔ `DspMock` or attached `DspBoard`, `MAIN SCI4` ↔ CAT FIFO, `MAIN SCI6` ↔ `Fc50`), services pending RX/TX interrupts (with critical-section unmask retries), and latches `1 ms` `TPU0` (`MAIN`) and `TPU3` (`PANEL`) timer ticks.
4. **Module-stop gating (`MSTPCR`):** Peripheral reads/writes and SCI pumps respect `MSTPCRA`/`MSTPCRB`/`MSTPCRC` stop bits so firmware power-management sequences behave authentically.

### Modeled board peripherals

- **32 KiB SPI Mode 3 FRAM (`fram::Fram`):** Bit-banged on `MAIN` Port F (`PFDR`/`PORTF`), supporting `WREN`/`WRDI`/`RDSR`/`WRSR`/`READ`/`WRITE`, block-protect (`BP0`/`BP1`) and `/WP` write protection, power-on marker seeding, and optional transaction-level observer events.
- **Virtual DSP responder (`dsp_mock::DspMock`):** Fast default `SCI2` peer responding to the FT-891 `MAIN ↔ DSP` protocol (RX filter/mode/shift/width/AGC/DNR/Notch/APF, S-meter/COMP/zero-beat polling, and DVS voice-memory play/record/erase timing) when real DSP emulation is not attached.
- **Front-panel I/O & LCD:** 14 matrix/discrete keys (`KeyId`), 3 quadrature/timer encoders (main dial, `MULTI`, clarifier/shift), AF gain pot, MIC/DATA PTT, CW dot/dash/TX-REQ lines, power-good pin, 160×48 monochrome LCD framebuffer (`960` bytes) with write counter, LED states, and TPU sidetone pitch.
- **Accessories & synthetic sensors:** Virtual `FC-50` automatic antenna tuner (`SCI6`), virtual motorized `ATAS-120A` whip antenna (`rf_dac_ch10` + SWR curve feedback), configurable ADC meter and `REM` (`AN5`) keypad-ladder inputs, and an optional synthetic RF beacon scope.

## 2. Tri-MCU `TMS320C6746` DSP (`c674x` + `dsp_board`)

Attaching a `DspBoard` via `Board::attach_dsp` / `load_dsp_bin` / `load_dsp_dat` replaces `DspMock` as the active `MAIN SCI2` responder (`DspMock` remains attached as a passive wire tap for telemetry) and couples `MAIN`'s `PIDR.7` (`DRST`) pin to the DSP reset line.

- **CPU core (`c674x::C674xCpu`):** `#[repr(C)]` state modeling 64 GPRs (`A0..=A31`, `B0..=B31`), control registers, 16-bit compact and 32-bit standard VLIW execute packets, multi-cycle writeback ring (`E1..E10`), deferred `DP` hazard evaluation, `SPLOOP`/`SPKERNEL` software-pipelined loops, `AMR` circular addressing, IEEE-754 single/double-precision floating point, and pre-decoded packet/loop caches (`C674xPktCache`).
- **Peripheral board (`dsp_board::DspBoard`):** `256 KiB` L2 SRAM (`0x1180_0000..0x1184_0000`), `UART0` (`INT6`), `SPI1` + `ADC101S021` (`INT7`), `McASP0` + `EDMA3CC` 96 kHz ping-pong audio (`INT5`/`INT8`) driven through the pluggable `DspAudioHandler` trait, `Timer64P2` (`INT4`), `ePWM1`, `GPIO` (including `GP0[9]` TX carrier gate coupled to `MAIN` `PH2` and `GP1[12]` RX/TX), `PSC0/1`, `PLLC0`, `SYSCFG0`, `EMIFA CS2` JEDEC CFI NOR flash backing with DVS write guards, and a `368.64 MHz` cycle-budget profiler.
- **Built-in 96 kHz ↔ 48 kHz DSP audio & stereo I/Q engine (`dsp_audio::DspAudioEngine`):** Freestanding `#![no_std]` `DspAudioHandler` implementation bridging `McASP0` (`slot0` RX 24 kHz 3rd-IF / RX AF speaker out, `slot1` TX mic / TX 24 kHz 3rd-IF out) to `48 kHz` `f32` ring buffers. Includes a unified multi-band virtual HF band (`HfBand` with 80m–6m CW, SSB, 8-FSK FT8 sub-bands, QSB fading, and QRM; `CwPileup`; `TestBench`; `Off`) shared with `MAIN`'s built-in LCD RF Scope (`MAIN AN3`), broadband QRN impulses, a 4+4 IIR all-pass Hilbert SSB modulator for mono host voice clips, a complex stereo SDR I/Q upconverter + 64-point radix-2 FFT scope analyzer (`RfScopeSpectrum`) supporting `4..192 kHz` I/Q streams, and a coherent `TxIfDemodulator` with rolling Q15 peak/RMS IF telemetry. Disabled by default so boot and headless benchmarks incur zero callback overhead.

## 3. Execution Acceleration Tiers

`DspBoard` runs the exact same architectural semantics across three execution tiers via the `C674xAotHook` trait:

1. **Pre-decoded interpreter (`ft891-sim-core`):** Compiles L2 execute packets and `SPLOOP` templates into dense `C674xOp` arrays on first execution, with halfword and fetch-packet-header self-modifying-code (SMC) invalidation.
2. **Native Cranelift JIT (`ft891-sim-jit`):** Discovers reachable L2 packets, superblocks, and steady-state `SPLOOP` kernels and compiles them in memory with Cranelift (`x86_64`, `aarch64`, `riscv64`, `s390x`) with bounded SHA-256 caching and transparent interpreter fallback for cold instructions, guard PCs, and SMC writes.
3. **Freestanding WASM indirect-table bridge (`ft891-sim-wasm`) & bundled browser JIT runtime (`@rwjblue/ft891-sim/jit`):** Compiles with `default-features = false, features = ["wasm-slim"]`, a static `10 MiB` `.bss` bump allocator (zero `memory.grow()` after instantiation), and `-C link-arg=--export-table`. The companion zero-import browser module (`packages/ft891-sim/c674x_wasm_jit.js`, exported as `@rwjblue/ft891-sim/jit` and staged alongside `ft891sim.wasm` via `JIT_PATH`/`readJitSource()`) owns all WASM-ABI internals: it inspects `C674xCpu` offsets via `wasm_offset(0..=71)`, discovers L2 superblocks via `wasm_aot_discover*`, emits tail-call WebAssembly bytecode calling `rt_*` helpers directly, hot-patches `wasm_get_aot_slot()` inside `__indirect_function_table` for zero-JS-crossing dispatch, and provides the DSP telemetry (`readDspRtSnapshot`, `readDspJitPollState`), fault diagnostic (`formatSimFaultMessage`), JIT lifecycle controller (`createDspJitController`), and adaptive pacing (`computeAdaptiveStepBudget`) helpers so downstream web apps never depend on internal struct or field layouts. The WASM module also exposes `wasm_snapshot_*` exports over a single lazily allocated `512 KiB` staging buffer for allocation-free post-boot `F891SNAP` caching.

## 4. Observers, Snapshots & Native Frontends

- **Execution observer (`observer` Cargo feature, on by default):** Attaches per-CPU `H8sxObserver` watch rules (PC, RAM, MMIO, stack floor, call/return/branch/IRQ edges) and `Fram` transaction tracing without overhead when compiled out (`--no-default-features`).
- **Compact core board snapshots (`ft891-sim-core::snapshot`):** Allocation-free, CRC-32-verified binary format (`F891SNAP` magic, `SNAPSHOT_SCHEMA_VERSION = 4`, `SNAPSHOT_MAX_BYTES = 512 KiB`) capturing full mutable dual-MCU or Tri-MCU state (including `MAIN`/`PANEL` RAM, I/O, FRAM, peripherals, `DspBoard` 256 KiB L2 SRAM, and active `SPLOOP` templates with automatic non-flattened downgrade when importing native-wide templates into `wasm-slim` builds) while excluding and preserving host-loaded read-only flash ROMs (`main_mcu.flash`, `panel_mcu.flash`), `audio_handler`, and optional `dvs_nor_buf`. Callers must load the matching firmware images (and attach `DspBoard` for Tri-MCU snapshots) before calling `Board::import_snapshot` or `wasm_snapshot_import`.
- **Fixed-offset session snapshots (`ft891-sim-session::snapshot`):** Separate deterministic fixed-size dual-MCU snapshot (`FT891SN4` magic) used by `ft891-sim-ffi` and `ft891-sim-napi` that embeds `MAIN` flash, `PANEL` flash, and contiguous `MAIN` RAM + extended I/O + I/O banks at compile-time offsets for constant-time checkpoint inspection and rollback.
- **Deterministic monochrome LCD PNG renderer (`ft891-sim-session::lcd_png`, `ft891-sim-napi`, `@rwjblue/ft891-sim/testing`):** Pure-Rust indexed-color PNG encoder (`miniz_oxide` zlib `IDAT`, IEEE CRC-32, built-in 5×7 ASCII bitmap font, zero C or system font dependencies) rendering `160x48` page-major framebuffers with optional radio bezel, captions, themes (`monochrome`, `monochrome-dim`, `monochrome-off`, `amber`), and vertical/horizontal comparison strips (`render_lcd_png`, `render_lcd_strip_png`, `SimSession::render_lcd_png`, `RadioSim.renderLcdPng`). Re-exported in `@rwjblue/ft891-sim/testing` alongside pure-JS LCD inspection, pixel-diff, Unicode half-block/Braille, and PNG file-writing helpers.
- **Interactive pixel-LCD TUI (`ft891-sim-tui::ft891-tui`):** Reuses `SimSession` (`ft891-sim-session`) and `crossterm` to render PANEL's live 160×48 monochrome LCD in Unicode half-blocks (160×24) or auto-fit/toggled Braille (80×12), exposes all 13 front-panel keys, hold presets, latchable chord holds, VFO/MULTI/RF-SQL encoders, AF pot, interactive `CAT>` prompt, PTT/CW/FC-50 controls, meter sliders, DSP/DVS/WDT/C6746 RT telemetry, optional 96 kHz DSP WAV injection/capture, and atomic 32 KiB FRAM persistence. Its `TuiController` state/key/render logic is decoupled from the terminal event loop for headless unit testing.
- **Native real-time station bridge (`ft891-sim-cli::ft891-rig`):** Runs the full Tri-MCU board (`Board` + `DspBoard` + `DspAudioEngine` + `C674xJit`, or fast Dual-MCU `--no-dsp`) directly from local Yaesu `.zip`/`.sfl`/`.bin`/`.dat` firmware with optional 32 KiB FRAM persistence. Bridges `Board::cat_write`/`cat_read` to a raw Unix PTY (`openpty`, optional `--pty-link`) and/or TCP CAT server (`--tcp-cat`), bridges `DspAudioEngine`'s 48 kHz rings to full-duplex OS audio (`cpal` CoreAudio/ALSA/WASAPI behind the opt-in `audio` feature), feeds RF from the unified virtual HF band, looping stereo SDR I/Q `.wav` files (`auxi`/filename center-frequency detection), or a pure-Rust RFC 6455 `KiwiSDR` WebSocket client (`mod=iq` auto-following the FT-891 VFO), supports a loopback-only `--kiwi-relay <bind>` WebSocket bridge for HTTPS browser simulator sessions, and renders the live 160×48 LCD in Unicode half-blocks with non-blocking terminal controls.

## 5. Scope & Intentional Boundaries

- **H8SX timing is slice-paced, not cycle-accurate:** Instruction throughput uses a fixed per-slice budget (~2 clocks/insn), and WDT overflow raises `H8sxStatus::FaultWdt` rather than executing a hardware reset vector.
- **No analog RF front-end physics:** PLL/DDS/BPF/RF shift-register writes are stored in I/O shadows; meter and RF-scope ADC values come from host-supplied inputs or synthetic beacons rather than an RF-to-IF analog chain.
- **No external codec I2C/SPI state machine:** `McASP0` exchanges PCM samples directly with `DspAudioHandler` without modeling `CS4270` or `TLV320AIC3204` control registers.
- **Fail-closed ISA subsets:** Both `H8SX/1653` and `TMS320C674x` implement the instruction sets exercised by FT-891 firmware and GCC/assembly patches and return `FaultUnimpl` on unimplemented encodings rather than silently mis-executing.
