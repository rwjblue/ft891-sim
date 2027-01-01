//! Node-API (`napi-rs`) binding crate exposing [`RadioSim`] over [`ft891_sim_session::SimSession`].
//!
//! Builds with plain `cargo build --release -p ft891-sim-napi` (no `npm`, `node-gyp`, or Python
//! required) and loads directly in Node.js via `createRequire` once copied or symlinked to a
//! `.node` filename.

// `#[napi]` entry points receive JS-owned wrappers (`Uint8Array`, `Int32Array`, `Either`, etc.)
// by value as required by `FromNapiValue`.
#![allow(clippy::needless_pass_by_value)]

use std::str::FromStr;

use ft891_sim_session::{
    DspCmd, DspOptions, DspRtStatus, DspSummary, DvsState, LcdPngError, LcdPngOptions,
    LcdStripFrame, LcdStripLayout, LcdStripOptions, LcdTheme, RestoreError, RxFilter,
    SessionObsEvent, SessionObsRule, SessionObsStatus, SimSession, SimStatus, StepOutcome,
    snapshot, types,
};
use napi::bindgen_prelude::{
    BigInt, Buffer, Either, Error, Int32Array, Result, Status, Uint8Array,
};
use napi_derive::napi;

/// Maximum allowed byte length for a single bulk memory read from JavaScript (4 MiB).
const MAX_BULK_READ_LEN: usize = 4 * 1024 * 1024;

/// Native observer ABI version (`FT891_SIM_OBS_ABI_VERSION`).
#[napi]
pub const OBS_ABI_VERSION: u32 = types::OBS_ABI_VERSION;
/// Maximum number of CPU observer watch rules (`FT891_SIM_OBS_MAX_RULES`).
#[napi]
pub const OBS_MAX_RULES: u32 = types::OBS_MAX_RULES as u32;
/// Hard upper bound on buffered observer events (`FT891_SIM_OBS_HARD_MAX_EVENTS`).
#[napi]
pub const OBS_HARD_MAX_EVENTS: u32 = types::OBS_HARD_MAX_EVENTS as u32;

/// Step return code: normal completion (`FT891_SIM_STEP_OK`).
#[napi]
pub const STEP_OK: i32 = 0;
/// Step return code: MCU fault or overrun guard trip (`FT891_SIM_STEP_FAULT`).
#[napi]
pub const STEP_FAULT: i32 = -1;
/// Step return code: observer buffer overflow (`FT891_SIM_STEP_OBS_ERROR`).
#[napi]
pub const STEP_OBS_ERROR: i32 = -2;

/// Observer board identifier: MAIN H8SX/1653.
#[napi]
pub const OBS_BOARD_MAIN: u8 = types::OBS_BOARD_MAIN;
/// Observer board identifier: PANEL H8SX/1653.
#[napi]
pub const OBS_BOARD_PANEL: u8 = types::OBS_BOARD_PANEL;
/// Observer board identifier: Port F SPI FRAM.
#[napi]
pub const OBS_BOARD_FRAM: u8 = types::OBS_BOARD_FRAM;

/// Observer watch flag: data reads.
#[napi]
pub const OBS_WATCH_READ: u32 = types::OBS_WATCH_READ;
/// Observer watch flag: data writes.
#[napi]
pub const OBS_WATCH_WRITE: u32 = types::OBS_WATCH_WRITE;
/// Observer watch flag: exception/interrupt vector fetches.
#[napi]
pub const OBS_WATCH_VECTOR: u32 = types::OBS_WATCH_VECTOR;
/// Observer watch flag: exception stack reads/writes.
#[napi]
pub const OBS_WATCH_EXC: u32 = types::OBS_WATCH_EXC;
/// Observer watch flag: control-flow edges matching `[lo, hi)`.
#[napi]
pub const OBS_WATCH_CONTROL: u32 = types::OBS_WATCH_CONTROL;
/// Observer watch flag: match instruction origin PC against `[lo, hi)`.
#[napi]
pub const OBS_WATCH_ORIGIN: u32 = types::OBS_WATCH_ORIGIN;
/// Observer watch flag: match data/target address against `[lo, hi)`.
#[napi]
pub const OBS_WATCH_DEST: u32 = types::OBS_WATCH_DEST;
/// Observer watch flag: all control-flow edges (ignores `[lo, hi)`).
#[napi]
pub const OBS_WATCH_CONTROL_ALL: u32 = types::OBS_WATCH_CONTROL_ALL;

/// Observer event flag: full `ER0..ER7` registers captured.
#[napi]
pub const OBS_FLAG_HAS_REGS: u8 = types::OBS_FLAG_HAS_REGS;
/// Observer event flag: instruction executed in a delay slot.
#[napi]
pub const OBS_FLAG_DELAY_SLOT: u8 = types::OBS_FLAG_DELAY_SLOT;

/// FRAM observer event kind: `WREN`.
#[napi]
pub const OBS_FRAM_WREN: u8 = types::OBS_FRAM_WREN;
/// FRAM observer event kind: `WRDI`.
#[napi]
pub const OBS_FRAM_WRDI: u8 = types::OBS_FRAM_WRDI;
/// FRAM observer event kind: `RDSR`.
#[napi]
pub const OBS_FRAM_RDSR: u8 = types::OBS_FRAM_RDSR;
/// FRAM observer event kind: `WRSR`.
#[napi]
pub const OBS_FRAM_WRSR: u8 = types::OBS_FRAM_WRSR;
/// FRAM observer event kind: `READ`.
#[napi]
pub const OBS_FRAM_READ: u8 = types::OBS_FRAM_READ;
/// FRAM observer event kind: `WRITE`.
#[napi]
pub const OBS_FRAM_WRITE: u8 = types::OBS_FRAM_WRITE;
/// FRAM observer event kind: unknown opcode.
#[napi]
pub const OBS_FRAM_UNKNOWN_CMD: u8 = types::OBS_FRAM_UNKNOWN_CMD;
/// FRAM observer event kind: incomplete/ambiguous transaction.
#[napi]
pub const OBS_FRAM_INCOMPLETE: u8 = types::OBS_FRAM_INCOMPLETE;

/// FRAM observer flag: write committed to memory.
#[napi]
pub const OBS_FRAM_FLAG_COMMITTED: u8 = types::FRAM_FLAG_COMMITTED;
/// FRAM observer flag: hardware `/WP` pin high.
#[napi]
pub const OBS_FRAM_FLAG_WP_HIGH: u8 = types::FRAM_FLAG_WP_HIGH;
/// FRAM observer flag: `WEL` latch set.
#[napi]
pub const OBS_FRAM_FLAG_WEL_SET: u8 = types::FRAM_FLAG_WEL_SET;
/// FRAM observer flag: write blocked by `BP` status bits.
#[napi]
pub const OBS_FRAM_FLAG_BP_BLOCKED: u8 = types::FRAM_FLAG_BP_BLOCKED;
/// FRAM observer flag: partial SPI byte shifted before `/CS` rose.
#[napi]
pub const OBS_FRAM_FLAG_PARTIAL: u8 = types::FRAM_FLAG_PARTIAL;
/// FRAM observer flag: ambiguous transaction state.
#[napi]
pub const OBS_FRAM_FLAG_AMBIGUOUS: u8 = types::FRAM_FLAG_AMBIGUOUS;
/// FRAM observer flag: occurred while inside an IRQ handler.
#[napi]
pub const OBS_FRAM_FLAG_IN_IRQ: u8 = types::FRAM_FLAG_IN_IRQ;

/// LCD framebuffer width in pixels.
#[napi]
pub const LCD_WIDTH: u32 = 160;
/// LCD framebuffer height in pixels.
#[napi]
pub const LCD_HEIGHT: u32 = 48;
/// LCD framebuffer size in bytes (`6 * 160`).
#[napi]
pub const LCD_FB_SIZE: u32 = types::LCD_FB_SIZE as u32;
/// Persistent SPI FRAM size in bytes (32 KiB).
#[napi]
pub const FRAM_SIZE: u32 = types::FRAM_SIZE as u32;
/// H8SX internal flash image size in bytes (384 KiB).
#[napi]
pub const FLASH_SIZE: u32 = types::FLASH_SIZE as u32;
/// H8SX internal RAM base address (`0x00ff_2000`).
#[napi]
pub const RAM_BASE: u32 = types::RAM_BASE;
/// H8SX internal RAM size in bytes (40 KiB).
#[napi]
pub const RAM_SIZE: u32 = types::RAM_SIZE as u32;
/// C6746 DSP L2 RAM base address (`0x1180_0000`).
#[napi]
pub const DSP_L2_BASE: u32 = types::DSP_L2_BASE;
/// C6746 DSP L2 RAM size in bytes (256 KiB).
#[napi]
pub const DSP_L2_SIZE: u32 = types::DSP_L2_SIZE as u32;

/// Byte offset of `MAIN` flash inside a serialized board snapshot.
#[napi]
pub const MAIN_FLASH_OFFSET: u32 = snapshot::MAIN_FLASH_OFFSET as u32;
/// Byte offset of `PANEL` flash inside a serialized board snapshot.
#[napi]
pub const PANEL_FLASH_OFFSET: u32 = snapshot::PANEL_FLASH_OFFSET as u32;
/// Byte offset of `MAIN` RAM inside a serialized board snapshot.
#[napi]
pub const MAIN_RAM_OFFSET: u32 = snapshot::MAIN_RAM_OFFSET as u32;
/// Byte offset of `MAIN` extended I/O bank inside a serialized board snapshot.
#[napi]
pub const MAIN_IO_EXT_OFFSET: u32 = snapshot::MAIN_IO_EXT_OFFSET as u32;
/// Byte offset of `MAIN` I/O bank inside a serialized board snapshot.
#[napi]
pub const MAIN_IO_OFFSET: u32 = snapshot::MAIN_IO_OFFSET as u32;

#[inline]
fn u64_to_js_i64(v: u64) -> i64 {
    i64::try_from(v).unwrap_or(i64::MAX)
}

#[inline]
fn validate_bulk_len(len: u32) -> Result<usize> {
    let n = len as usize;
    if n > MAX_BULK_READ_LEN {
        return Err(Error::new(
            Status::InvalidArg,
            format!("read length {len} exceeds maximum {MAX_BULK_READ_LEN}"),
        ));
    }
    Ok(n)
}

/// Returns the native observer ABI version exported by this addon.
#[napi]
pub fn abi_version() -> u32 {
    SimSession::abi_version()
}

/// Returns the exact fixed byte size of a dual-MCU board snapshot.
#[napi]
pub fn state_size() -> u32 {
    SimSession::state_size() as u32
}

/// Options for rendering a single FT-891 LCD framebuffer to PNG.
#[napi(object)]
#[derive(Clone, Debug, Default)]
pub struct JsLcdPngOptions {
    /// Integer pixel scale factor (`1..=8`, default `4`).
    pub scale: Option<f64>,
    /// Draw the dark `#1B2026` radio bezel and `#343C46` 1px inner frame (default `true`).
    pub bezel: Option<bool>,
    /// LCD color theme: `"monochrome"` (default), `"monochrome-dim"`, `"monochrome-off"`, or `"amber"`.
    pub theme: Option<String>,
    /// Optional short ASCII caption rendered in the top bezel strip.
    pub label: Option<String>,
}

/// Single frame entry passed to [`render_lcd_strip_png`].
#[napi(object)]
pub struct JsLcdStripFrame {
    /// `960`-byte FT-891 LCD framebuffer (`6` pages x `160` columns, LSB = top pixel).
    pub fb: Uint8Array,
    /// Optional short ASCII caption rendered in this frame's top bezel strip.
    pub label: Option<String>,
    /// Optional per-frame LCD theme override (`"monochrome"`, `"monochrome-dim"`, `"monochrome-off"`, or `"amber"`).
    pub theme: Option<String>,
}

/// Options for rendering a multi-frame comparison strip with [`render_lcd_strip_png`].
#[napi(object)]
#[derive(Clone, Debug, Default)]
pub struct JsLcdStripOptions {
    /// Integer pixel scale factor (`1..=8`, default `4`).
    pub scale: Option<f64>,
    /// Draw the dark `#1B2026` radio bezel and `#343C46` 1px inner frame (default `true`).
    pub bezel: Option<bool>,
    /// Default LCD color theme for frames without a per-frame override (default `"monochrome"`).
    pub theme: Option<String>,
    /// Strip arrangement: `"vertical"` (default) or `"horizontal"`.
    pub layout: Option<String>,
    /// Divider gap in pixels between frames (`0..=64`, default `4`).
    pub gap: Option<f64>,
}

fn map_lcd_png_err(err: LcdPngError) -> Error {
    Error::new(Status::InvalidArg, err.to_string())
}

fn parse_js_scale(value: f64) -> Result<u8> {
    let min = f64::from(ft891_sim_session::MIN_SCALE);
    let max = f64::from(ft891_sim_session::MAX_SCALE);
    if !value.is_finite() || value.fract() != 0.0 || value < min || value > max {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "invalid LCD PNG scale {value}: expected integer in {}..={}",
                ft891_sim_session::MIN_SCALE,
                ft891_sim_session::MAX_SCALE
            ),
        ));
    }
    Ok(value as u8)
}

fn parse_js_gap(value: f64) -> Result<u16> {
    let max = f64::from(ft891_sim_session::MAX_STRIP_GAP);
    if !value.is_finite() || value.fract() != 0.0 || value < 0.0 || value > max {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "invalid LCD strip gap {value}: expected integer in 0..={}",
                ft891_sim_session::MAX_STRIP_GAP
            ),
        ));
    }
    Ok(value as u16)
}

fn parse_lcd_png_options(options: Option<JsLcdPngOptions>) -> Result<LcdPngOptions> {
    let mut out = LcdPngOptions::default();
    if let Some(opts) = options {
        if let Some(scale) = opts.scale {
            out.scale = parse_js_scale(scale)?;
        }
        if let Some(bezel) = opts.bezel {
            out.bezel = bezel;
        }
        if let Some(theme) = opts.theme {
            out.theme = LcdTheme::from_str(&theme).map_err(map_lcd_png_err)?;
        }
        out.label = opts.label;
    }
    Ok(out)
}

fn parse_lcd_strip_options(options: Option<JsLcdStripOptions>) -> Result<LcdStripOptions> {
    let mut out = LcdStripOptions::default();
    if let Some(opts) = options {
        if let Some(scale) = opts.scale {
            out.scale = parse_js_scale(scale)?;
        }
        if let Some(bezel) = opts.bezel {
            out.bezel = bezel;
        }
        if let Some(theme) = opts.theme {
            out.theme = LcdTheme::from_str(&theme).map_err(map_lcd_png_err)?;
        }
        if let Some(layout) = opts.layout {
            out.layout = LcdStripLayout::from_str(&layout).map_err(map_lcd_png_err)?;
        }
        if let Some(gap) = opts.gap {
            out.gap = parse_js_gap(gap)?;
        }
    }
    Ok(out)
}

/// Render a `960`-byte FT-891 LCD framebuffer to a deterministic monochrome PNG `Buffer`.
#[napi]
pub fn render_lcd_png(fb: Uint8Array, options: Option<JsLcdPngOptions>) -> Result<Buffer> {
    let opts = parse_lcd_png_options(options)?;
    let png = ft891_sim_session::render_lcd_png(&fb, &opts).map_err(map_lcd_png_err)?;
    Ok(Buffer::from(png))
}

/// Render 1..=16 FT-891 LCD framebuffers into a single deterministic comparison PNG `Buffer`.
#[napi]
pub fn render_lcd_strip_png(
    frames: Vec<JsLcdStripFrame>,
    options: Option<JsLcdStripOptions>,
) -> Result<Buffer> {
    let opts = parse_lcd_strip_options(options)?;
    let mut parsed_themes = Vec::with_capacity(frames.len());
    for frame in &frames {
        let theme = frame
            .theme
            .as_deref()
            .map(LcdTheme::from_str)
            .transpose()
            .map_err(map_lcd_png_err)?;
        parsed_themes.push(theme);
    }
    let strip_frames: Vec<LcdStripFrame<'_>> = frames
        .iter()
        .zip(parsed_themes)
        .map(|(frame, theme)| LcdStripFrame {
            fb: &frame.fb,
            label: frame.label.as_deref(),
            theme,
        })
        .collect();
    let png =
        ft891_sim_session::render_lcd_strip_png(&strip_frames, &opts).map_err(map_lcd_png_err)?;
    Ok(Buffer::from(png))
}

/// Tri-MCU C6746 DSP runtime options passed to [`RadioSim::set_dsp_options`].
#[napi(object)]
#[derive(Clone, Copy, Debug, Default)]
pub struct JsDspOptions {
    /// Enable Cranelift native JIT/AOT acceleration when supported (defaults to current setting).
    pub enable_aot: Option<bool>,
    /// Allow DVS NOR flash writes and enable CFI emulation (defaults to current setting).
    pub allow_dvs_flash: Option<bool>,
    /// Treat DSP audio/INT5/4 ms overruns as step faults (defaults to current setting).
    pub fail_on_overrun: Option<bool>,
}

/// Dual-MCU telemetry snapshot returned by [`RadioSim::get_status`].
#[napi(object)]
#[derive(Clone, Debug)]
#[allow(clippy::struct_excessive_bools)]
pub struct JsSimStatus {
    /// Simulated milliseconds since reset.
    pub sim_ms: i64,
    /// `MAIN` 24-bit program counter.
    pub main_pc: u32,
    /// `PANEL` 24-bit program counter.
    pub panel_pc: u32,
    /// `MAIN` last faulting instruction PC.
    pub main_fault_pc: u32,
    /// `PANEL` last faulting instruction PC.
    pub panel_fault_pc: u32,
    /// `MAIN` first 16-bit word of last faulting instruction.
    pub main_fault_word: u16,
    /// `PANEL` first 16-bit word of last faulting instruction.
    pub panel_fault_word: u16,
    /// `MAIN` CPU status (`enum h8sx_status`).
    pub main_status: u8,
    /// `PANEL` CPU status (`enum h8sx_status`).
    pub panel_status: u8,
    /// `PANEL` LED latch (`0xfffba6`).
    pub panel_leds: u8,
    /// Whether the red TX LED bit (`0x40`) is lit.
    pub tx_led: bool,
    /// Whether the green RX/busy LED bit (`0x80`) is lit.
    pub rx_led: bool,
    /// Cached supply voltage in decivolts (`MAIN 0xff2449`).
    pub vdd_decivolts: u8,
    /// Cumulative byte writes to PANEL LCD framebuffer.
    pub lcd_write_count: u32,
    /// Cumulative FRAM SPI read byte count.
    pub fram_read_count: u32,
    /// Cumulative FRAM SPI committed write byte count.
    pub fram_write_count: u32,
    /// Cumulative bytes transmitted on `MAIN SCI5`.
    pub sci5_tx_total: u32,
    /// Cumulative bytes transmitted on `PANEL SCI4`.
    pub sci4_panel_tx_total: u32,
    /// Cumulative `MAIN` instructions executed.
    pub main_insns: i64,
    /// Cumulative `PANEL` instructions executed.
    pub panel_insns: i64,
    /// `MAIN` watchdog timer reload kicks.
    pub main_wdt_kicks: u32,
    /// `PANEL` watchdog timer reload kicks.
    pub panel_wdt_kicks: u32,
    /// Peak ms elapsed between `MAIN` WDT kicks while enabled.
    pub main_wdt_max_gap_ms: u32,
    /// Peak ms elapsed between `PANEL` WDT kicks while enabled.
    pub panel_wdt_max_gap_ms: u32,
    /// `MAIN` WDT overflow count.
    pub main_wdt_overflows: u32,
    /// `PANEL` WDT overflow count.
    pub panel_wdt_overflows: u32,
    /// Total completed 3-byte FC-50 commands received.
    pub fc50_cmd_count: u32,
    /// Whether `MAIN` WDT `TME` bit is set.
    pub main_wdt_enabled: bool,
    /// Whether `PANEL` WDT `TME` bit is set.
    pub panel_wdt_enabled: bool,
    /// Whether virtual FC-50 tuner is attached.
    pub fc50_attached: bool,
    /// Whether virtual FC-50 WAIT/tune is active.
    pub fc50_wait_active: bool,
    /// Decoded DDS key-beep / CW sidetone frequency in Hz (`0` when silent).
    pub sidetone_hz: u16,
    /// Whether synthetic HF scope beacons are enabled.
    pub rf_scope_enabled: bool,
    /// Whether FC-50 current frequency is matched.
    pub fc50_matched: bool,
    /// Whether FC-50 relays are bypassed.
    pub fc50_bypassed: bool,
    /// Current effective FC-50 VSWR * 10 (`0` if passthrough).
    pub fc50_swr10: u8,
    /// Number of populated FC-50 memory buckets.
    pub fc50_mem_count: u8,
    /// Total completed FC-50 full relay tune cycles.
    pub fc50_tune_count: u32,
    /// Whether virtual ATAS-120A antenna is attached.
    pub atas_attached: bool,
    /// ATAS motor direction (`0`=stop, `1`=up, `2`=down).
    pub atas_motor_dir: u8,
    /// Current ATAS whip extension in micrometers.
    pub atas_pos_um: i32,
    /// Ideal resonant ATAS extension for active TX frequency in micrometers.
    pub atas_target_um: i32,
    /// Live ATAS VSWR * 10.
    pub atas_swr10: u8,
    /// Whether ATAS overcurrent fault is asserted.
    pub atas_overcurrent: bool,
    /// Total milliseconds ATAS motor has spent moving.
    pub atas_move_ms: u32,
}

impl From<SimStatus> for JsSimStatus {
    fn from(s: SimStatus) -> Self {
        Self {
            sim_ms: u64_to_js_i64(s.sim_ms),
            main_pc: s.main_pc,
            panel_pc: s.panel_pc,
            main_fault_pc: s.main_fault_pc,
            panel_fault_pc: s.panel_fault_pc,
            main_fault_word: s.main_fault_word,
            panel_fault_word: s.panel_fault_word,
            main_status: s.main_status,
            panel_status: s.panel_status,
            panel_leds: s.panel_leds,
            tx_led: (s.panel_leds & 0x40) != 0,
            rx_led: (s.panel_leds & 0x80) != 0,
            vdd_decivolts: s.vdd_decivolts,
            lcd_write_count: s.lcd_write_count,
            fram_read_count: s.fram_read_count,
            fram_write_count: s.fram_write_count,
            sci5_tx_total: s.sci5_tx_total,
            sci4_panel_tx_total: s.sci4_panel_tx_total,
            main_insns: u64_to_js_i64(s.main_insns),
            panel_insns: u64_to_js_i64(s.panel_insns),
            main_wdt_kicks: s.main_wdt_kicks,
            panel_wdt_kicks: s.panel_wdt_kicks,
            main_wdt_max_gap_ms: s.main_wdt_max_gap_ms,
            panel_wdt_max_gap_ms: s.panel_wdt_max_gap_ms,
            main_wdt_overflows: s.main_wdt_overflows,
            panel_wdt_overflows: s.panel_wdt_overflows,
            fc50_cmd_count: s.fc50_cmd_count,
            main_wdt_enabled: s.main_wdt_enabled,
            panel_wdt_enabled: s.panel_wdt_enabled,
            fc50_attached: s.fc50_attached,
            fc50_wait_active: s.fc50_wait_active,
            sidetone_hz: s.sidetone_hz,
            rf_scope_enabled: s.rf_scope_enabled,
            fc50_matched: s.fc50_matched,
            fc50_bypassed: s.fc50_bypassed,
            fc50_swr10: s.fc50_swr10,
            fc50_mem_count: s.fc50_mem_count,
            fc50_tune_count: s.fc50_tune_count,
            atas_attached: s.atas_attached,
            atas_motor_dir: s.atas_motor_dir,
            atas_pos_um: s.atas_pos_um,
            atas_target_um: s.atas_target_um,
            atas_swr10: s.atas_swr10,
            atas_overcurrent: s.atas_overcurrent,
            atas_move_ms: s.atas_move_ms,
        }
    }
}

/// Decoded virtual DSP `02-05` summary returned by [`RadioSim::get_dsp_summary`].
#[napi(object)]
#[derive(Clone, Debug)]
pub struct JsDspSummary {
    /// DSP major version (`0x02`).
    pub version_major: u8,
    /// DSP minor version (`0x05`).
    pub version_minor: u8,
    /// Whether MAIN has polled `0xf0`.
    pub link_ready: bool,
    /// Whether opcode `0x10` TX active is nonzero.
    pub tx_active: bool,
    /// Opcode `0x31` RX demodulation mode.
    pub rx_mode: u8,
    /// Opcode `0x51` TX modulation mode.
    pub tx_mode: u8,
    /// Whether opcode `0x3c` AGC enable is nonzero.
    pub agc_enable: bool,
    /// ABI-retained AGC mode field.
    pub agc_mode: u8,
    /// Opcodes `0x32..=0x38` width codes (7 elements).
    pub width_code: Vec<u16>,
    /// Opcode `0x41` RX IF shift.
    pub rx_if_shift: u16,
    /// Opcode `0x59` TX IF shift.
    pub tx_if_shift: u16,
    /// Opcode `0x42` CW pitch in 10 Hz units.
    pub cw_pitch_10hz: u16,
    /// Opcode `0x45` DNR level.
    pub dnr_level: u16,
    /// Opcode `0x46` auto-notch setting.
    pub auto_notch: u16,
    /// Opcode `0x3b` manual notch setting.
    pub manual_notch: u16,
    /// Opcode `0x4a` contour frequency.
    pub contour_freq: u16,
    /// Opcode `0x4b` contour level.
    pub contour_level: u16,
    /// Opcode `0x4c` contour width.
    pub contour_width: u16,
    /// Opcode `0x69` audio peak filter configuration.
    pub apf: u16,
    /// Opcode `0x71` noise blanker configuration.
    pub nb_cfg: u16,
    /// Opcode `0x72` noise blanker level.
    pub nb_level: u16,
    /// Opcode `0x56` TX speech processor level.
    pub tx_proc_level: u16,
    /// Total 3-byte DSP commands received.
    pub cmd_count: u32,
    /// Total 1-byte DSP polls answered.
    pub poll_count: u32,
}

impl From<DspSummary> for JsDspSummary {
    fn from(s: DspSummary) -> Self {
        Self {
            version_major: s.version_major,
            version_minor: s.version_minor,
            link_ready: s.link_ready,
            tx_active: s.tx_active != 0,
            rx_mode: s.rx_mode,
            tx_mode: s.tx_mode,
            agc_enable: s.agc_enable != 0,
            agc_mode: s.agc_mode,
            width_code: s.width_code.to_vec(),
            rx_if_shift: s.rx_if_shift,
            tx_if_shift: s.tx_if_shift,
            cw_pitch_10hz: s.cw_pitch_10hz,
            dnr_level: s.dnr_level,
            auto_notch: s.auto_notch,
            manual_notch: s.manual_notch,
            contour_freq: s.contour_freq,
            contour_level: s.contour_level,
            contour_width: s.contour_width,
            apf: s.apf,
            nb_cfg: s.nb_cfg,
            nb_level: s.nb_level,
            tx_proc_level: s.tx_proc_level,
            cmd_count: s.cmd_count,
            poll_count: s.poll_count,
        }
    }
}

/// Predicted RX IF filter status returned by [`RadioSim::get_rx_filter`].
#[napi(object)]
#[derive(Clone, Debug)]
pub struct JsRxFilter {
    /// Number of predicted RX IF filter coefficient rebuilds.
    pub rebuilds: u32,
    /// Active width source opcode (`0` if not yet established).
    pub width_op: u16,
    /// Active width code (`0` if `widthOp == 0`).
    pub width_code: u16,
}

impl From<RxFilter> for JsRxFilter {
    fn from(f: RxFilter) -> Self {
        Self {
            rebuilds: f.rebuilds,
            width_op: f.width_op,
            width_code: f.width_code,
        }
    }
}

/// Virtual DVS `0x47` state returned by [`RadioSim::get_dvs_state`].
#[napi(object)]
#[derive(Clone, Debug)]
pub struct JsDvsState {
    /// Current DVS mode (`0`=IDLE, `1`=ERASING, `2`=RECORDING, `3`=PLAYING, `4`=ERROR).
    pub mode: u8,
    /// Active channel (`0..=4`, or `15` for erase-all).
    pub active_ch: u8,
    /// 5-bit empty channel mask (bit `ch` = 1 if empty).
    pub empty_mask: u8,
    /// Elapsed ms in current/most recent DVS op.
    pub elapsed_ms: u32,
    /// Remaining ms in active DVS op.
    pub remaining_ms: u32,
    /// Monotonic DVS event sequence counter.
    pub event_seq: u32,
    /// Recorded durations in ms for channels `0..5`.
    pub duration_ms: Vec<u32>,
}

impl From<DvsState> for JsDvsState {
    fn from(st: DvsState) -> Self {
        Self {
            mode: st.mode,
            active_ch: st.active_ch,
            empty_mask: st.empty_mask,
            elapsed_ms: st.elapsed_ms,
            remaining_ms: st.remaining_ms,
            event_seq: st.event_seq,
            duration_ms: st.duration_ms.to_vec(),
        }
    }
}

/// Single logged DSP command entry returned by [`RadioSim::get_dsp_log`].
#[napi(object)]
#[derive(Clone, Debug)]
pub struct JsDspCmd {
    /// Command opcode byte.
    pub op: u8,
    /// Low argument byte.
    pub lo: u8,
    /// High argument byte.
    pub hi: u8,
    /// 16-bit little-endian argument `(hi << 8) | lo`.
    pub arg: u16,
}

impl From<DspCmd> for JsDspCmd {
    fn from(c: DspCmd) -> Self {
        Self {
            op: c.op,
            lo: c.lo,
            hi: c.hi,
            arg: c.arg,
        }
    }
}

/// Real C6746 DSP runtime, profiler, and DVS guard status returned by [`RadioSim::get_dsp_rt_status`].
#[napi(object)]
#[derive(Clone, Debug)]
#[allow(clippy::struct_excessive_bools)]
pub struct JsDspRtStatus {
    /// Whether a real C6746 DSP board is attached.
    pub attached: bool,
    /// Whether MAIN holds DSP in reset.
    pub in_reset: bool,
    /// C6746 CPU status code.
    pub cpu_status: u8,
    /// Whether DSP firmware has reached `main`.
    pub reached_main: bool,
    /// Whether native AOT/JIT acceleration is active.
    pub aot_active: bool,
    /// Whether AOT/JIT hit cache.
    pub aot_cache_hit: bool,
    /// Whether DVS NOR flash guard is enabled.
    pub dvs_flash_guard: bool,
    /// DVS NOR flash guard trip reason (`0` = none).
    pub dvs_guard_trip: u8,
    /// Current C6746 program counter.
    pub pc: u32,
    /// Faulting PC.
    pub fault_pc: u32,
    /// Faulting address.
    pub fault_addr: u32,
    /// PC that tripped the DVS flash guard.
    pub dvs_guard_pc: u32,
    /// Address that tripped the DVS flash guard.
    pub dvs_guard_addr: u32,
    /// Total DSP cycles executed.
    pub total_cycles: i64,
    /// Active (non-idle) DSP cycles.
    pub active_cycles: i64,
    /// Idle DSP cycles.
    pub idle_cycles: i64,
    /// MEGPD sleep cycles.
    pub megpd_sleep_cycles: i64,
    /// Execute packets retired.
    pub packets_executed: i64,
    /// INT5 audio frames processed.
    pub int5_frames: i64,
    /// Audio frames published.
    pub audio_frames_published: i64,
    /// Audio frames consumed.
    pub audio_frames_consumed: i64,
    /// Audio frame overruns.
    pub audio_frame_overruns: i64,
    /// EMIFA write count.
    pub emifa_writes: i64,
    /// EMIFA SBL fault count.
    pub emifa_sbl_faults: i64,
    /// DSP UART RX byte count.
    pub uart_rx_count: i64,
    /// DSP UART TX byte count.
    pub uart_tx_count: i64,
    /// DSP SPI1 transfer count.
    pub spi1_transfers: i64,
    /// INT5 ISR invocation count.
    pub int5_count: i64,
    /// Minimum INT5 ISR cycles.
    pub int5_cycles_min: i64,
    /// Maximum INT5 ISR cycles.
    pub int5_cycles_max: i64,
    /// Sum of INT5 ISR cycles.
    pub int5_cycles_sum: i64,
    /// INT5 cycle-budget overruns.
    pub int5_overruns: i64,
    /// 4 ms frame count.
    pub frame4ms_count: i64,
    /// Minimum active cycles per 4 ms frame.
    pub frame4ms_active_min: i64,
    /// Maximum active cycles per 4 ms frame.
    pub frame4ms_active_max: i64,
    /// Sum of active cycles across 4 ms frames.
    pub frame4ms_active_sum: i64,
    /// 4 ms frame overruns.
    pub frame4ms_overruns: i64,
    /// Cycles with `GP1[0]` high.
    pub gp1_0_high_cycles: i64,
    /// Cycles with `GP1[1]` high.
    pub gp1_1_high_cycles: i64,
    /// TX audio blocks emitted.
    pub tx_audio_blocks: i64,
    /// Rolling 64-bit TX audio checksum.
    pub tx_audio_checksum: BigInt,
}

impl From<DspRtStatus> for JsDspRtStatus {
    fn from(r: DspRtStatus) -> Self {
        Self {
            attached: r.attached,
            in_reset: r.in_reset,
            cpu_status: r.cpu_status,
            reached_main: r.reached_main,
            aot_active: r.aot_active,
            aot_cache_hit: r.aot_cache_hit,
            dvs_flash_guard: r.dvs_flash_guard,
            dvs_guard_trip: r.dvs_guard_trip,
            pc: r.pc,
            fault_pc: r.fault_pc,
            fault_addr: r.fault_addr,
            dvs_guard_pc: r.dvs_guard_pc,
            dvs_guard_addr: r.dvs_guard_addr,
            total_cycles: u64_to_js_i64(r.total_cycles),
            active_cycles: u64_to_js_i64(r.active_cycles),
            idle_cycles: u64_to_js_i64(r.idle_cycles),
            megpd_sleep_cycles: u64_to_js_i64(r.megpd_sleep_cycles),
            packets_executed: u64_to_js_i64(r.packets_executed),
            int5_frames: u64_to_js_i64(r.int5_frames),
            audio_frames_published: u64_to_js_i64(r.audio_frames_published),
            audio_frames_consumed: u64_to_js_i64(r.audio_frames_consumed),
            audio_frame_overruns: u64_to_js_i64(r.audio_frame_overruns),
            emifa_writes: u64_to_js_i64(r.emifa_writes),
            emifa_sbl_faults: u64_to_js_i64(r.emifa_sbl_faults),
            uart_rx_count: u64_to_js_i64(r.uart_rx_count),
            uart_tx_count: u64_to_js_i64(r.uart_tx_count),
            spi1_transfers: u64_to_js_i64(r.spi1_transfers),
            int5_count: u64_to_js_i64(r.int5_count),
            int5_cycles_min: u64_to_js_i64(r.int5_cycles_min),
            int5_cycles_max: u64_to_js_i64(r.int5_cycles_max),
            int5_cycles_sum: u64_to_js_i64(r.int5_cycles_sum),
            int5_overruns: u64_to_js_i64(r.int5_overruns),
            frame4ms_count: u64_to_js_i64(r.frame4ms_count),
            frame4ms_active_min: u64_to_js_i64(r.frame4ms_active_min),
            frame4ms_active_max: u64_to_js_i64(r.frame4ms_active_max),
            frame4ms_active_sum: u64_to_js_i64(r.frame4ms_active_sum),
            frame4ms_overruns: u64_to_js_i64(r.frame4ms_overruns),
            gp1_0_high_cycles: u64_to_js_i64(r.gp1_0_high_cycles),
            gp1_1_high_cycles: u64_to_js_i64(r.gp1_1_high_cycles),
            tx_audio_blocks: u64_to_js_i64(r.tx_audio_blocks),
            tx_audio_checksum: BigInt::from(r.tx_audio_checksum),
        }
    }
}

/// Single CPU watch rule passed to [`RadioSim::observer_enable`].
#[napi(object)]
#[derive(Clone, Debug)]
pub struct JsObsRule {
    /// Target board (`OBS_BOARD_MAIN` or `OBS_BOARD_PANEL`).
    pub board: u8,
    /// `OBS_WATCH_*` bitmask.
    pub flags: u32,
    /// Inclusive 24-bit start address (defaults to `0`).
    pub lo: Option<u32>,
    /// Exclusive 24-bit end address (defaults to `0`).
    pub hi: Option<u32>,
}

impl From<JsObsRule> for SessionObsRule {
    fn from(r: JsObsRule) -> Self {
        Self {
            lo: r.lo.unwrap_or(0),
            hi: r.hi.unwrap_or(0),
            flags: r.flags,
            board: r.board,
        }
    }
}

/// Unified chronological CPU / FRAM observer event returned by [`RadioSim::observer_drain`].
#[napi(object)]
#[derive(Clone, Debug)]
pub struct JsObsEvent {
    /// 0-based monotonic sequence across all matched events.
    pub seq: i64,
    /// Simulated millisecond when the event occurred.
    pub sim_ms: i64,
    /// Total CPU instructions executed at the event.
    pub insn: i64,
    /// Foreground CPU instructions executed at the event.
    pub fg_insn: i64,
    /// Monotonic observer epoch (starts at `1`; incremented on reset and checkpoint restore).
    pub epoch: u32,
    /// Instruction-start PC (24-bit).
    pub pc: u32,
    /// Memory address, control target PC, or FRAM byte address.
    pub addr: u32,
    /// Data value, call return PC, `BRA/S` delay PC, IRQ vector, or FRAM byte.
    pub value: u32,
    /// Prior FRAM byte/SR (or `0` for CPU events).
    pub old_value: u32,
    /// FRAM SPI `/CS`-fall initiator PC (`0` for CPU events).
    pub initiator_pc: u32,
    /// FRAM SPI transaction ID (`0` for CPU events).
    pub tx_id: u32,
    /// `ER0..ER7` snapshot at control boundaries (`er[7]` populated on memory accesses).
    pub er: Vec<u32>,
    /// 24-bit stack pointer (`er[7] & 0x00ff_ffff`).
    pub sp: u32,
    /// Active IRQ/trap nesting depth.
    pub irq_depth: u16,
    /// Auxiliary field (trap vector, IRQ priority, syscall fd).
    pub aux: u16,
    /// Originating board (`OBS_BOARD_MAIN`, `OBS_BOARD_PANEL`, or `OBS_BOARD_FRAM`).
    pub board: u8,
    /// Event kind (`ObsEventKind` or `OBS_FRAM_*`).
    pub kind: u8,
    /// Access width (`1`, `2`, `4` for memory/FRAM; `0` for control edges).
    pub width: u8,
    /// `CCR` at control boundary (`0` otherwise).
    pub ccr: u8,
    /// `EXR` at control boundary (`0` otherwise).
    pub exr: u8,
    /// `OBS_FLAG_*` or `OBS_FRAM_FLAG_*` bitmask.
    pub flags: u8,
}

impl From<SessionObsEvent> for JsObsEvent {
    fn from(e: SessionObsEvent) -> Self {
        Self {
            seq: u64_to_js_i64(e.seq),
            sim_ms: u64_to_js_i64(e.sim_ms),
            insn: u64_to_js_i64(e.insn),
            fg_insn: u64_to_js_i64(e.fg_insn),
            epoch: e.epoch,
            pc: e.pc,
            addr: e.addr,
            value: e.value,
            old_value: e.old_value,
            initiator_pc: e.initiator_pc,
            tx_id: e.tx_id,
            er: e.er.to_vec(),
            sp: e.er[7] & 0x00ff_ffff,
            irq_depth: e.irq_depth,
            aux: e.aux,
            board: e.board,
            kind: e.kind,
            width: e.width,
            ccr: e.ccr,
            exr: e.exr,
            flags: e.flags,
        }
    }
}

/// Observer status telemetry returned by [`RadioSim::observer_status`].
#[napi(object)]
#[derive(Clone, Debug)]
pub struct JsObsStatus {
    /// Observer ABI version (`OBS_ABI_VERSION`).
    pub version: u32,
    /// Current observer epoch.
    pub epoch: u32,
    /// Event buffer capacity.
    pub capacity: i64,
    /// Currently buffered unread events.
    pub buffered: i64,
    /// Total events written into the buffer.
    pub emitted: i64,
    /// Total matched events (including dropped events).
    pub total_matched: i64,
    /// Matched events dropped due to full buffer.
    pub dropped: i64,
    /// Whether observer is enabled.
    pub enabled: bool,
    /// Whether at least one event was dropped since enable/restore.
    pub overflow: bool,
    /// Whether FRAM SPI observation is enabled.
    pub fram_enabled: bool,
}

impl From<SessionObsStatus> for JsObsStatus {
    fn from(s: SessionObsStatus) -> Self {
        Self {
            version: s.version,
            epoch: s.epoch,
            capacity: u64_to_js_i64(s.capacity),
            buffered: u64_to_js_i64(s.buffered),
            emitted: u64_to_js_i64(s.emitted),
            total_matched: u64_to_js_i64(s.total_matched),
            dropped: u64_to_js_i64(s.dropped),
            enabled: s.enabled,
            overflow: s.overflow,
            fram_enabled: s.fram_enabled,
        }
    }
}

/// Idiomatic JS/TS controller over the FT-891 dual/tri-MCU Rust simulator.
///
/// Supports deterministic cleanup via both [`RadioSim::close`] and JS explicit resource
/// management (`using sim = new RadioSim()` / `sim[Symbol.dispose]()`), plus safe Rust `Drop`
/// fallback on garbage collection.
#[napi(disposable)]
pub struct RadioSim {
    session: Option<SimSession>,
}

impl Default for RadioSim {
    fn default() -> Self {
        Self::new()
    }
}

impl RadioSim {
    fn session(&self) -> Result<&SimSession> {
        self.session
            .as_ref()
            .ok_or_else(|| Error::new(Status::GenericFailure, "RadioSim is closed"))
    }

    fn session_mut(&mut self) -> Result<&mut SimSession> {
        self.session
            .as_mut()
            .ok_or_else(|| Error::new(Status::GenericFailure, "RadioSim is closed"))
    }
}

#[napi]
impl RadioSim {
    /// Allocate and initialize a new dual-MCU FT-891 simulator instance.
    #[napi(constructor)]
    pub fn new() -> Self {
        Self {
            session: Some(SimSession::new()),
        }
    }

    /// Release all simulator state immediately (idempotent).
    #[napi]
    pub fn close(&mut self) {
        self.session = None;
    }

    /// Returns `true` if [`RadioSim::close`] has been called on this handle.
    #[napi(getter)]
    pub fn is_closed(&self) -> bool {
        self.session.is_none()
    }

    /// Load a decoded `MAIN` flash image (up to 384 KiB; remainder filled with `0xff`).
    #[napi]
    pub fn load_main(&mut self, bytes: Uint8Array) -> Result<()> {
        self.session_mut()?.load_main(&bytes);
        Ok(())
    }

    /// Load a decoded `PANEL` flash image (up to 384 KiB; remainder filled with `0xff`).
    #[napi]
    pub fn load_panel(&mut self, bytes: Uint8Array) -> Result<()> {
        self.session_mut()?.load_panel(&bytes);
        Ok(())
    }

    /// Load a decoded raw C6746 DSP L2 binary image (up to 256 KiB) and attach Tri-MCU DSP mode.
    ///
    /// If `entryPc` is omitted or `0`, defaults to `0x1181_6f00` (`DSP_ADDR_ENTRY`).
    #[napi]
    pub fn load_dsp_bin(&mut self, bytes: Uint8Array, entry_pc: Option<u32>) -> Result<()> {
        if !self
            .session_mut()?
            .load_dsp_bin(&bytes, entry_pc.unwrap_or(0))
        {
            return Err(Error::new(
                Status::InvalidArg,
                "failed to load DSP L2 binary image",
            ));
        }
        Ok(())
    }

    /// Decode and load a TI C674x boot-table (`.dat`) image and attach Tri-MCU DSP mode.
    #[napi]
    pub fn load_dsp_dat(&mut self, bytes: Uint8Array) -> Result<()> {
        if !self.session_mut()?.load_dsp_dat(&bytes) {
            return Err(Error::new(
                Status::InvalidArg,
                "invalid or corrupt DSP .dat boot-table image",
            ));
        }
        Ok(())
    }

    /// Load either a TI C674x boot-table (`.dat`) or flat 256 KiB L2 (`.bin`) DSP image.
    #[napi]
    pub fn load_dsp(&mut self, bytes: Uint8Array, entry_pc: Option<u32>) -> Result<()> {
        let slice: &[u8] = &bytes;
        let is_dat = slice.len() >= 16
            && slice.len() != types::DSP_L2_SIZE
            && u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]) as usize == slice.len();
        if is_dat {
            self.load_dsp_dat(bytes)
        } else {
            self.load_dsp_bin(bytes, entry_pc)
        }
    }

    /// Detach any attached C6746 DSP board, returning cleanly to dual-MCU `dsp_mock` mode.
    #[napi]
    pub fn detach_dsp(&mut self) -> Result<()> {
        self.session_mut()?.detach_dsp();
        Ok(())
    }

    /// Configure Tri-MCU C6746 DSP runtime options (omitted fields retain their current values).
    #[napi]
    pub fn set_dsp_options(&mut self, options: JsDspOptions) -> Result<()> {
        let session = self.session_mut()?;
        let cur = session.dsp_options();
        session.set_dsp_options(DspOptions {
            enable_aot: options.enable_aot.unwrap_or(cur.enable_aot),
            allow_dvs_flash: options.allow_dvs_flash.unwrap_or(cur.allow_dvs_flash),
            fail_on_overrun: options.fail_on_overrun.unwrap_or(cur.fail_on_overrun),
        });
        Ok(())
    }

    /// Provide interleaved 96 kHz RX PCM pairs (`[slot0, slot1, ...]`) for Tri-MCU DSP audio injection.
    ///
    /// Pass `null`, `undefined`, or an empty `Int32Array` to clear staged RX audio.
    #[napi]
    pub fn set_dsp_audio_rx_pcm(&mut self, samples: Option<Int32Array>) -> Result<()> {
        let session = self.session_mut()?;
        let slice: &[i32] = samples.as_deref().unwrap_or(&[]);
        if !session.set_dsp_audio_rx_pcm(slice) {
            return Err(Error::new(
                Status::InvalidArg,
                "DSP RX PCM sample array must contain an even number of interleaved i32 samples",
            ));
        }
        Ok(())
    }

    /// Enable or disable Tri-MCU DSP TX PCM capture.
    #[napi]
    pub fn set_dsp_audio_tx_capture(&mut self, enabled: bool) -> Result<()> {
        self.session_mut()?.set_dsp_audio_tx_capture(enabled);
        Ok(())
    }

    /// Drain captured Tri-MCU DSP TX PCM interleaved pairs (`[slot0, slot1, ...]`) as an owned `Int32Array`.
    ///
    /// If `maxFrames` is omitted, drains all currently captured stereo frames.
    #[napi]
    pub fn drain_dsp_audio_tx_pcm(&mut self, max_frames: Option<u32>) -> Result<Int32Array> {
        let drained = self
            .session_mut()?
            .drain_dsp_audio_tx_pcm(max_frames.map(|n| n as usize));
        Ok(Int32Array::new(drained))
    }

    /// Cold-reset both MCUs from vector `0`, advancing the observer epoch if observing.
    #[napi]
    pub fn reset(&mut self) -> Result<()> {
        self.session_mut()?.reset();
        Ok(())
    }

    /// Advance the dual/tri-MCU simulation by `ms` virtual milliseconds.
    ///
    /// Returns `STEP_OK` (`0`), `STEP_FAULT` (`-1`), or `STEP_OBS_ERROR` (`-2`).
    #[napi]
    pub fn step_ms(&mut self, ms: u32) -> Result<i32> {
        Ok(match self.session_mut()?.step_ms(ms) {
            StepOutcome::Ok => STEP_OK,
            StepOutcome::Fault => STEP_FAULT,
            StepOutcome::ObsError => STEP_OBS_ERROR,
        })
    }

    /// Press or release front-panel/power key `key` (`0..14`).
    #[napi]
    pub fn set_key(&mut self, key: u32, pressed: bool) -> Result<()> {
        self.session_mut()?.set_key(key, pressed);
        Ok(())
    }

    /// Turn the main VFO dial encoder by `steps` counts.
    #[napi]
    pub fn turn_main_dial(&mut self, steps: i32) -> Result<()> {
        self.session_mut()?.turn_main_dial(steps);
        Ok(())
    }

    /// Turn the MULTI knob by `steps` detents.
    #[napi]
    pub fn turn_multi(&mut self, steps: i32) -> Result<()> {
        self.session_mut()?.turn_multi(steps);
        Ok(())
    }

    /// Turn secondary encoder `enc3` (`PANEL 0xfffb26`) by `steps` counts.
    #[napi]
    pub fn turn_enc3(&mut self, steps: i32) -> Result<()> {
        self.session_mut()?.turn_enc3(steps);
        Ok(())
    }

    /// Set PANEL `AN0` AF/RF/SQL potentiometer ADC sample (`0..=255`).
    #[napi]
    pub fn set_af_pot(&mut self, value: u8) -> Result<()> {
        self.session_mut()?.set_af_pot(value);
        Ok(())
    }

    /// Set `MAIN AN5` (`REM` / FH-2 remote keypad ladder) ADC sample (`0..=255`, `0` = idle).
    #[napi]
    pub fn set_rem_adc(&mut self, value: u8) -> Result<()> {
        self.session_mut()?.set_rem_adc(value);
        Ok(())
    }

    /// Return the current `MAIN AN5` (`REM` / FH-2 remote keypad ladder) ADC sample (`0..=255`).
    #[napi]
    pub fn rem_adc(&self) -> Result<u8> {
        Ok(self.session()?.rem_adc())
    }

    /// Set microphone PTT and optional rear-data PTT inputs (`dataPtt` defaults to `false`).
    #[napi]
    pub fn set_ptt(&mut self, mic_ptt: bool, data_ptt: Option<bool>) -> Result<()> {
        self.session_mut()?
            .set_ptt(mic_ptt, data_ptt.unwrap_or(false));
        Ok(())
    }

    /// Set CW paddle dot/dash and optional external `TX-REQ` inputs (`txReq` defaults to `false`).
    #[napi]
    pub fn set_cw_key(&mut self, dot: bool, dash: bool, tx_req: Option<bool>) -> Result<()> {
        self.session_mut()?
            .set_cw_key(dot, dash, tx_req.unwrap_or(false));
        Ok(())
    }

    /// Attach or detach the virtual FC-50 external tuner on `MAIN SCI6` (`waitMs` defaults to `250`).
    #[napi]
    pub fn set_fc50(&mut self, attached: bool, wait_ms: Option<u32>) -> Result<()> {
        self.session_mut()?
            .set_fc50(attached, wait_ms.unwrap_or(250));
        Ok(())
    }

    /// Configure the virtual FC-50 antenna/matched SWR (`* 10`) and relay tune duration.
    #[napi]
    pub fn set_fc50_load(
        &mut self,
        antenna_swr10: u8,
        matched_swr10: u8,
        tune_ms: u32,
    ) -> Result<()> {
        self.session_mut()?
            .set_fc50_load(antenna_swr10, matched_swr10, tune_ms);
        Ok(())
    }

    /// Configure the virtual ATAS-120A motorized whip antenna.
    ///
    /// Defaults match `radiosim.py`: `posUm = -1` (keep current position), `minSwr10 = 12`,
    /// `coastMs = 45`, `overcurrent = false`.
    #[napi]
    pub fn set_atas(
        &mut self,
        attached: bool,
        pos_um: Option<i32>,
        min_swr10: Option<u8>,
        coast_ms: Option<u32>,
        overcurrent: Option<bool>,
    ) -> Result<()> {
        self.session_mut()?.set_atas(
            attached,
            pos_um.unwrap_or(-1),
            min_swr10.unwrap_or(12),
            coast_ms.unwrap_or(45),
            overcurrent.unwrap_or(false),
        );
        Ok(())
    }

    /// Enable or disable synthetic HF beacons on `MAIN AN3` during scope sweeps.
    #[napi]
    pub fn set_rf_scope(&mut self, enabled: bool) -> Result<()> {
        self.session_mut()?.set_rf_scope(enabled);
        Ok(())
    }

    /// Enable or disable baud-accurate `MAIN SCI4` (CAT) UART pacing.
    #[napi]
    pub fn set_cat_baud_accurate(&mut self, enabled: bool) -> Result<()> {
        self.session_mut()?.set_cat_baud_accurate(enabled);
        Ok(())
    }

    /// Return whether baud-accurate `MAIN SCI4` (CAT) UART pacing is enabled.
    #[napi]
    pub fn cat_baud_accurate(&self) -> Result<bool> {
        Ok(self.session()?.cat_baud_accurate())
    }

    /// Return the effective programmed `MAIN SCI4` (CAT) bit rate in bps.
    #[napi]
    pub fn cat_baud_rate_bps(&self) -> Result<u32> {
        Ok(self.session()?.cat_baud_rate_bps())
    }

    /// Configure WDT timeout overrides in milliseconds (`0` = hardware `TCSR.CKS` timing).
    #[napi]
    pub fn set_wdt_timeout(
        &mut self,
        main_timeout_ms: u32,
        panel_timeout_ms: Option<u32>,
    ) -> Result<()> {
        self.session_mut()?
            .set_wdt_timeout(main_timeout_ms, panel_timeout_ms.unwrap_or(0));
        Ok(())
    }

    /// Set virtual RX/TX meter and ADC channel samples.
    #[napi]
    #[allow(clippy::too_many_arguments)]
    pub fn set_meters(
        &mut self,
        smeter_raw: u8,
        vdd_adc: u8,
        fwd_power_adc: u8,
        rev_power_adc: u8,
        alc_adc: u8,
        id_adc: u8,
        tx_comp_raw: u8,
    ) -> Result<()> {
        self.session_mut()?.set_meters(
            smeter_raw,
            vdd_adc,
            fwd_power_adc,
            rev_power_adc,
            alc_adc,
            id_adc,
            tx_comp_raw,
        );
        Ok(())
    }

    /// Configure mock DVS playback duration and empty-slot bitmask across all 5 channels.
    #[napi]
    pub fn set_dvs_playback(&mut self, duration_ms: u32, empty_mask: Option<u8>) -> Result<()> {
        self.session_mut()?
            .set_dvs_playback(duration_ms, empty_mask.unwrap_or(0));
        Ok(())
    }

    /// Configure a single mock DVS channel (`0..5`) duration and empty flag.
    #[napi]
    pub fn set_dvs_channel(&mut self, ch: u8, duration_ms: u32, empty: Option<bool>) -> Result<()> {
        self.session_mut()?
            .set_dvs_channel(ch, duration_ms, empty.unwrap_or(false));
        Ok(())
    }

    /// Write raw ASCII CAT command bytes (or string) into `MAIN SCI4` RX FIFO.
    #[napi]
    pub fn cat_write(&mut self, bytes: Either<Uint8Array, String>) -> Result<u32> {
        let session = self.session_mut()?;
        let written = match bytes {
            Either::A(buf) => session.cat_write(&buf),
            Either::B(text) => session.cat_write(text.as_bytes()),
        };
        Ok(written as u32)
    }

    /// Read up to `maxLen` (default `256`) raw ASCII CAT response bytes emitted by `MAIN SCI4` TX.
    #[napi]
    pub fn cat_read(&mut self, max_len: Option<u32>) -> Result<Uint8Array> {
        let cap = validate_bulk_len(max_len.unwrap_or(256))?;
        Ok(Uint8Array::new(self.session_mut()?.cat_read(cap)))
    }

    /// Return an owned 960-byte copy of PANEL's LCD framebuffer (6 pages x 160 cols, LSB top).
    #[napi]
    pub fn get_lcd(&self) -> Result<Uint8Array> {
        Ok(Uint8Array::new(self.session()?.lcd_framebuffer().to_vec()))
    }

    /// Render PANEL's current 160x48 LCD framebuffer to a deterministic PNG `Buffer`.
    #[napi]
    pub fn render_lcd_png(&self, options: Option<JsLcdPngOptions>) -> Result<Buffer> {
        let opts = parse_lcd_png_options(options)?;
        let png = self
            .session()?
            .render_lcd_png(&opts)
            .map_err(map_lcd_png_err)?;
        Ok(Buffer::from(png))
    }

    /// Return an owned 32 KiB copy of persistent FRAM storage.
    #[napi]
    pub fn get_fram(&self) -> Result<Uint8Array> {
        Ok(Uint8Array::new(self.session()?.get_fram()))
    }

    /// Load persistent FRAM storage from `bytes` and reset the FRAM SPI state machine.
    #[napi]
    pub fn set_fram(&mut self, bytes: Uint8Array) -> Result<()> {
        self.session_mut()?.set_fram(&bytes);
        Ok(())
    }

    /// Seed the power-on marker and erased calibration curves in FRAM.
    #[napi]
    pub fn seed_fram_power_on(&mut self) -> Result<()> {
        self.session_mut()?.seed_fram_power_on();
        Ok(())
    }

    /// Read one byte from `MAIN` internal RAM (`0xff2000..=0xffbfff`), or `0` if out of range.
    #[napi]
    pub fn read_main_ram(&self, addr: u32) -> Result<u8> {
        Ok(self.session()?.read_main_ram(addr))
    }

    /// Read `len` bytes from `MAIN` internal RAM starting at `addr` as an owned `Uint8Array`.
    #[napi]
    pub fn read_main_ram_bytes(&self, addr: u32, len: u32) -> Result<Uint8Array> {
        let n = validate_bulk_len(len)?;
        Ok(Uint8Array::new(
            self.session()?.read_main_ram_bytes(addr, n),
        ))
    }

    /// Read one byte from `PANEL` internal RAM (`0xff2000..=0xffbfff`), or `0` if out of range.
    #[napi]
    pub fn read_panel_ram(&self, addr: u32) -> Result<u8> {
        Ok(self.session()?.read_panel_ram(addr))
    }

    /// Read `len` bytes from `PANEL` internal RAM starting at `addr` as an owned `Uint8Array`.
    #[napi]
    pub fn read_panel_ram_bytes(&self, addr: u32, len: u32) -> Result<Uint8Array> {
        let n = validate_bulk_len(len)?;
        Ok(Uint8Array::new(
            self.session()?.read_panel_ram_bytes(addr, n),
        ))
    }

    /// Read `len` bytes from attached C6746 DSP L2 RAM (`0x1180_0000..0x1184_0000`) as an owned `Uint8Array`.
    #[napi]
    pub fn read_dsp_l2(&self, addr: u32, len: u32) -> Result<Uint8Array> {
        let n = validate_bulk_len(len)?;
        Ok(Uint8Array::new(self.session()?.read_dsp_l2_bytes(addr, n)))
    }

    /// Read one byte from attached C6746 DSP L2 RAM (`0x1180_0000..0x1184_0000`), or `0`.
    #[napi]
    pub fn read_dsp_l2_byte(&self, addr: u32) -> Result<u8> {
        Ok(self.session()?.read_dsp_l2(addr))
    }

    /// Read up to `len` bytes from attached C6746 DSP DVS NOR backing (`0x6018_0000..0x6040_0000`).
    #[napi]
    pub fn read_dsp_dvs_nor(&self, addr: u32, len: u32) -> Result<Uint8Array> {
        let n = validate_bulk_len(len)?;
        Ok(Uint8Array::new(self.session()?.read_dsp_dvs_nor(addr, n)))
    }

    /// Read raw `MAIN` I/O backing byte (`io` or `io_ext`), or `0` outside those arrays.
    #[napi]
    pub fn main_io_shadow(&self, addr: u32) -> Result<u8> {
        Ok(self.session()?.main_io_shadow(addr))
    }

    /// Return a dual-MCU telemetry snapshot.
    #[napi]
    pub fn get_status(&self) -> Result<JsSimStatus> {
        Ok(self.session()?.status().into())
    }

    /// Return decoded virtual DSP `02-05` summary registers and counters.
    #[napi]
    pub fn get_dsp_summary(&self) -> Result<JsDspSummary> {
        Ok(self.session()?.dsp_summary().into())
    }

    /// Return real C6746 DSP runtime, profiler, and DVS guard telemetry.
    #[napi]
    pub fn get_dsp_rt_status(&self) -> Result<JsDspRtStatus> {
        Ok(self.session()?.dsp_rt_status().into())
    }

    /// Return predicted RX IF filter width and rebuild telemetry.
    #[napi]
    pub fn get_rx_filter(&self) -> Result<JsRxFilter> {
        Ok(self.session()?.rx_filter().into())
    }

    /// Return virtual DVS `0x47` state.
    #[napi]
    pub fn get_dvs_state(&self) -> Result<JsDvsState> {
        Ok(self.session()?.dvs_state().into())
    }

    /// Return up to `maxEntries` (default `64`) most recent DSP commands in chronological order.
    #[napi]
    pub fn get_dsp_log(&self, max_entries: Option<u32>) -> Result<Vec<JsDspCmd>> {
        let cap = max_entries.unwrap_or(64) as usize;
        Ok(self
            .session()?
            .dsp_log(cap)
            .into_iter()
            .map(JsDspCmd::from)
            .collect())
    }

    /// Return the exact fixed byte size of a dual-MCU board snapshot.
    #[napi]
    pub fn state_size(&self) -> u32 {
        SimSession::state_size() as u32
    }

    /// Capture the full dual-MCU board state as an owned `Uint8Array`.
    #[napi]
    pub fn snapshot(&self) -> Result<Uint8Array> {
        let session = self.session()?;
        if session.is_dsp_attached() {
            return Err(Error::new(
                Status::GenericFailure,
                "Tri-MCU snapshots with an attached DSP board are not supported",
            ));
        }
        let buf = session
            .snapshot()
            .ok_or_else(|| Error::new(Status::GenericFailure, "failed to encode board snapshot"))?;
        Ok(Uint8Array::new(buf))
    }

    /// Restore a dual-MCU board snapshot previously captured by [`RadioSim::snapshot`].
    #[napi]
    pub fn restore(&mut self, bytes: Uint8Array) -> Result<()> {
        let session = self.session_mut()?;
        if session.is_dsp_attached() {
            return Err(Error::new(
                Status::GenericFailure,
                "Tri-MCU snapshot restore with an attached DSP board is not supported",
            ));
        }
        let expected = SimSession::state_size();
        if bytes.len() != expected {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "invalid snapshot size {} (expected {expected})",
                    bytes.len()
                ),
            ));
        }
        match session.restore(&bytes) {
            Ok(()) => Ok(()),
            Err(RestoreError::ObsError) => Err(Error::new(
                Status::GenericFailure,
                "observer error: cannot restore snapshot while observer is enabled",
            )),
            Err(RestoreError::Invalid) => Err(Error::new(
                Status::InvalidArg,
                "invalid or corrupt board snapshot",
            )),
        }
    }

    /// Enable the native dual-MCU & FRAM execution observer from cold boot.
    ///
    /// Defaults match `radiosim.py`: `maxEvents = 65536`, `observeFram = false`.
    #[napi]
    pub fn observer_enable(
        &mut self,
        rules: Vec<JsObsRule>,
        max_events: Option<u32>,
        observe_fram: Option<bool>,
    ) -> Result<()> {
        let session_rules: Vec<SessionObsRule> =
            rules.into_iter().map(SessionObsRule::from).collect();
        let cap = max_events.unwrap_or(65_536) as usize;
        if !self
            .session_mut()?
            .observer_enable(&session_rules, cap, observe_fram.unwrap_or(false))
        {
            return Err(Error::new(
                Status::InvalidArg,
                "failed to enable observer (must attach from cold boot with valid boards, ranges, and limits)",
            ));
        }
        Ok(())
    }

    /// Disable the native execution observer and release buffered events and checkpoint hashes.
    #[napi]
    pub fn observer_disable(&mut self) -> Result<()> {
        self.session_mut()?.observer_disable();
        Ok(())
    }

    /// Return current observer status telemetry.
    #[napi]
    pub fn observer_status(&self) -> Result<JsObsStatus> {
        Ok(self.session()?.observer_status().into())
    }

    /// Drain buffered observer events in chronological order (omitting `maxEvents` drains all).
    #[napi]
    pub fn observer_drain(&mut self, max_events: Option<u32>) -> Result<Vec<JsObsEvent>> {
        let drained = self
            .session_mut()?
            .observer_drain(max_events.map(|n| n as usize));
        Ok(drained.into_iter().map(JsObsEvent::from).collect())
    }

    /// Capture an observed in-session checkpoint snapshot as an owned `Uint8Array`.
    #[napi]
    pub fn observer_snapshot_checkpoint(&mut self) -> Result<Uint8Array> {
        let session = self.session_mut()?;
        if session.is_dsp_attached() {
            return Err(Error::new(
                Status::GenericFailure,
                "Tri-MCU observed checkpoints with an attached DSP board are not supported",
            ));
        }
        let buf = session.observer_snapshot_checkpoint().ok_or_else(|| {
            Error::new(
                Status::GenericFailure,
                "failed to capture observed checkpoint (observer must be enabled)",
            )
        })?;
        Ok(Uint8Array::new(buf))
    }

    /// Restore an observed in-session checkpoint while keeping observer hooks attached.
    #[napi]
    pub fn observer_restore_checkpoint(&mut self, checkpoint: Uint8Array) -> Result<()> {
        let session = self.session_mut()?;
        if session.is_dsp_attached() {
            return Err(Error::new(
                Status::GenericFailure,
                "Tri-MCU observed checkpoint restore with an attached DSP board is not supported",
            ));
        }
        let expected = SimSession::state_size();
        if checkpoint.len() != expected {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "invalid checkpoint size {} (expected {expected})",
                    checkpoint.len()
                ),
            ));
        }
        match session.observer_restore_checkpoint(&checkpoint) {
            Ok(()) => Ok(()),
            Err(RestoreError::ObsError) => Err(Error::new(
                Status::GenericFailure,
                "observer error: checkpoint flash mismatch or missing session provenance",
            )),
            Err(RestoreError::Invalid) => Err(Error::new(
                Status::InvalidArg,
                "failed to restore observed checkpoint (observer must be enabled and checkpoint valid)",
            )),
        }
    }
}
