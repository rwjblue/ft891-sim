//! Headless, TTY-independent state machine, input controller, and telemetry formatter
//! for `ft891-tui`.

use std::collections::HashSet;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use ft891_sim_core::board::KeyId;
use ft891_sim_core::dsp_board::DSP_L2_SIZE;
use ft891_sim_core::dsp_mock::{
    DSP_DVS_MODE_ERASING, DSP_DVS_MODE_ERROR, DSP_DVS_MODE_IDLE, DSP_DVS_MODE_PLAYING,
    DSP_DVS_MODE_RECORDING,
};
use ft891_sim_session::{DspRtStatus, DspSummary, DvsState, SimSession, SimStatus, StepOutcome};

use crate::lcd::{render_lcd_braille, render_lcd_halfblocks};

/// Maximum length of an interactive `CAT>` prompt input (matches `ft891_tui.py`).
pub const CAT_PROMPT_MAX_LEN: usize = 48;

/// Default `boot_to_operating` timeout in virtual milliseconds.
pub const DEFAULT_BOOT_TIMEOUT_MS: u32 = 4_500;

/// Default `boot_to_operating` polling chunk in virtual milliseconds.
pub const DEFAULT_BOOT_POLL_MS: u32 = 100;

/// Abstract keyboard input event consumed by [`TuiController::handle_key`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TuiKey {
    /// Printable character key.
    Char(char),
    /// Left arrow (VFO CCW).
    Left,
    /// Right arrow (VFO CW).
    Right,
    /// Up arrow (MULTI CCW).
    Up,
    /// Down arrow (MULTI CW).
    Down,
    /// Enter / Return key (submits active CAT prompt).
    Enter,
    /// Backspace key (deletes last character in active CAT prompt).
    Backspace,
    /// Escape key (cancels active CAT prompt, or quits in normal mode).
    Esc,
    /// `Ctrl+C` (requests immediate exit).
    CtrlC,
}

/// Fault or observer error returned when stepping the underlying [`SimSession`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SimError {
    /// Emulated MCU faulted or a configured DSP overrun guard tripped.
    Fault(String),
    /// Native execution observer buffer overflowed.
    ObsError(String),
}

impl fmt::Display for SimError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Fault(msg) | Self::ObsError(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for SimError {}

/// Live virtual meter and potentiometer ADC controls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeterControls {
    /// Raw S-meter ADC sample (`0..=255`).
    pub smeter: u8,
    /// Supply voltage VDD ADC sample (`0x8A` ≈ 13.8 V).
    pub vdd_adc: u8,
    /// Forward TX power ADC sample (`0..=255`).
    pub fwd_power: u8,
    /// Reverse TX power (SWR) ADC sample (`0..=255`).
    pub rev_power: u8,
    /// ALC ADC sample (`0..=255`).
    pub alc: u8,
    /// PA drain current (`ID`) ADC sample (`0..=255`).
    pub id_current: u8,
    /// TX speech compressor meter sample (`0..=255`).
    pub tx_comp: u8,
    /// PANEL `AN0` AF gain potentiometer sample (`0..=255`).
    pub af_pot: u8,
}

impl Default for MeterControls {
    fn default() -> Self {
        Self {
            smeter: 0x24,
            vdd_adc: 0x8A,
            fwd_power: 0x90,
            rev_power: 0x10,
            alc: 0x40,
            id_current: 0x55,
            tx_comp: 0x30,
            af_pot: 0x80,
        }
    }
}

/// Headless, terminal-independent state and command controller for the FT-891 TUI.
#[allow(clippy::struct_excessive_bools)]
pub struct TuiController {
    /// Underlying dual/tri-MCU simulator session.
    pub sim: SimSession,
    /// Banner label (e.g. `STOCK`, `STOCK+DSP`, or custom label).
    pub label: String,
    /// Optional 32 KiB FRAM persistence path.
    pub fram_path: Option<PathBuf>,
    /// Live virtual ADC meter and AF pot values.
    pub meters: MeterControls,
    /// Currently latched (held-down) front-panel keys for multi-key chords.
    pub held_keys: HashSet<KeyId>,
    /// Whether virtual microphone PTT is active.
    pub ptt_active: bool,
    /// Whether virtual CW dot paddle is active.
    pub cw_dot_active: bool,
    /// Whether virtual CW dash paddle is active.
    pub cw_dash_active: bool,
    /// Whether the virtual FC-50 external tuner is attached.
    pub fc50_attached: bool,
    /// When `true`, forces compact 80x12 Braille LCD mode regardless of terminal width.
    pub compact_lcd: bool,
    /// When `true`, expands the multi-line keybinding help overlay.
    pub show_help: bool,
    /// Most recent status/feedback line displayed at the bottom of the TUI.
    pub last_message: String,
    /// Most recent CAT command and reply string.
    pub last_cat: String,
    /// Set to `true` when the user requests exit (`Q`, `Esc`, or `Ctrl+C`).
    pub quit_requested: bool,
    /// Active interactive `CAT>` prompt input buffer, if open.
    pub cat_prompt: Option<String>,
    /// Timeout used by [`Self::boot_to_operating`] and power-cycle (`R`).
    pub boot_timeout_ms: u32,
    /// Polling chunk used by [`Self::boot_to_operating`] and power-cycle (`R`).
    pub boot_poll_ms: u32,
}

impl TuiController {
    /// Creates a new [`TuiController`] wrapping an initialized [`SimSession`].
    pub fn new(
        sim: SimSession,
        label: impl Into<String>,
        fram_path: Option<PathBuf>,
        compact_lcd: bool,
    ) -> Self {
        Self {
            sim,
            label: label.into(),
            fram_path,
            meters: MeterControls::default(),
            held_keys: HashSet::new(),
            ptt_active: false,
            cw_dot_active: false,
            cw_dash_active: false,
            fc50_attached: false,
            compact_lcd,
            show_help: false,
            last_message: "Ready. Press ? for keys, : for CAT, Q to quit.".to_string(),
            last_cat: String::new(),
            quit_requested: false,
            cat_prompt: None,
            boot_timeout_ms: DEFAULT_BOOT_TIMEOUT_MS,
            boot_poll_ms: DEFAULT_BOOT_POLL_MS,
        }
    }

    /// Returns `true` when the interactive `CAT>` prompt is currently open.
    pub fn is_cat_prompt_open(&self) -> bool {
        self.cat_prompt.is_some()
    }

    /// Advances the simulator by `ms` virtual milliseconds, mapping faults into [`SimError`].
    pub fn step_ms(&mut self, ms: u32) -> Result<(), SimError> {
        step_session_checked(&mut self.sim, ms)
    }

    /// Steps from reset until `MAIN` exits boot interlock (`0xff23fc == 0`), LCD has drawn,
    /// and the DSP handshake is ready. Returns elapsed virtual milliseconds.
    pub fn boot_to_operating(&mut self) -> Result<u32, SimError> {
        boot_session_to_operating(&mut self.sim, self.boot_timeout_ms, self.boot_poll_ms)
    }

    /// Applies the current [`MeterControls`], AF pot, and virtual FC-50 attachment state.
    pub fn apply_meters(&mut self) {
        self.sim.set_meters(
            self.meters.smeter,
            self.meters.vdd_adc,
            self.meters.fwd_power,
            self.meters.rev_power,
            self.meters.alc,
            self.meters.id_current,
            self.meters.tx_comp,
        );
        self.sim.set_af_pot(self.meters.af_pot);
        self.sim.set_fc50(self.fc50_attached, 800);
    }

    /// Taps a front-panel key (`hold_ms` down, then `settle_ms` up).
    pub fn key_tap(&mut self, key: KeyId, hold_ms: u32, settle_ms: u32) -> Result<(), SimError> {
        self.held_keys.remove(&key);
        self.sim.set_key(key as u32, true);
        self.step_ms(hold_ms)?;
        self.sim.set_key(key as u32, false);
        self.step_ms(settle_ms)
    }

    /// Holds a front-panel key for `hold_ms`, releases it, and settles for `settle_ms`.
    pub fn key_hold(&mut self, key: KeyId, hold_ms: u32, settle_ms: u32) -> Result<(), SimError> {
        self.key_tap(key, hold_ms, settle_ms)
    }

    /// Turns the main VFO dial encoder in paced chunks of up to 4 steps (`15 ms` per chunk).
    pub fn turn_main_dial(&mut self, steps: i32) -> Result<(), SimError> {
        if steps == 0 {
            return Ok(());
        }
        let sign = if steps > 0 { 1 } else { -1 };
        let mut remaining = steps.unsigned_abs();
        while remaining > 0 {
            let chunk = remaining.min(4);
            self.sim.turn_main_dial(sign * (chunk as i32));
            self.step_ms(15)?;
            remaining -= chunk;
        }
        Ok(())
    }

    /// Turns the MULTI knob encoder one detent at a time (`35 ms` per detent).
    pub fn turn_multi(&mut self, detents: i32) -> Result<(), SimError> {
        if detents == 0 {
            return Ok(());
        }
        let sign = if detents > 0 { 1 } else { -1 };
        for _ in 0..detents.unsigned_abs() {
            self.sim.turn_multi(sign);
            self.step_ms(35)?;
        }
        Ok(())
    }

    /// Turns the RF/SQL secondary encoder (`enc3`) one step at a time (`35 ms` per step).
    pub fn turn_enc3(&mut self, steps: i32) -> Result<(), SimError> {
        if steps == 0 {
            return Ok(());
        }
        let sign = if steps > 0 { 1 } else { -1 };
        for _ in 0..steps.unsigned_abs() {
            self.sim.turn_enc3(sign);
            self.step_ms(35)?;
        }
        Ok(())
    }

    /// Sends one or more semicolon-terminated ASCII CAT commands and returns the reply.
    pub fn send_cat(&mut self, raw_cmd: &str) -> Result<String, SimError> {
        let trimmed = raw_cmd.trim();
        if trimmed.is_empty() {
            return Ok(String::new());
        }
        let mut cmd = trimmed.to_string();
        if !cmd.ends_with(';') {
            cmd.push(';');
        }
        let reply = send_session_cat(&mut self.sim, &cmd, 100)?;
        let shown_reply = if reply.is_empty() {
            "(no reply)"
        } else {
            reply.as_str()
        };
        self.last_cat = format!("{cmd} -> {shown_reply}");
        self.last_message = format!("CAT: {}", self.last_cat);
        Ok(reply)
    }

    /// Processes a single keyboard input event. Returns `Ok(true)` if handled, `Ok(false)` if ignored.
    pub fn handle_key(&mut self, key: TuiKey) -> Result<bool, SimError> {
        if self.cat_prompt.is_some() {
            return self.handle_cat_prompt_key(key);
        }

        match key {
            TuiKey::Left => {
                self.turn_main_dial(-4)?;
                self.last_message = "VFO dial CCW (-4)".to_string();
                Ok(true)
            }
            TuiKey::Right => {
                self.turn_main_dial(4)?;
                self.last_message = "VFO dial CW (+4)".to_string();
                Ok(true)
            }
            TuiKey::Up => {
                self.turn_multi(-1)?;
                self.last_message = "MULTI CCW (-1)".to_string();
                Ok(true)
            }
            TuiKey::Down => {
                self.turn_multi(1)?;
                self.last_message = "MULTI CW (+1)".to_string();
                Ok(true)
            }
            TuiKey::Esc | TuiKey::CtrlC => {
                self.quit_requested = true;
                Ok(true)
            }
            TuiKey::Char(ch) => self.handle_char_key(ch),
            TuiKey::Enter | TuiKey::Backspace => Ok(false),
        }
    }

    fn handle_cat_prompt_key(&mut self, key: TuiKey) -> Result<bool, SimError> {
        match key {
            TuiKey::CtrlC => {
                self.cat_prompt = None;
                self.quit_requested = true;
                Ok(true)
            }
            TuiKey::Esc => {
                self.cat_prompt = None;
                self.last_message = "CAT prompt cancelled.".to_string();
                Ok(true)
            }
            TuiKey::Backspace => {
                if let Some(buf) = self.cat_prompt.as_mut() {
                    buf.pop();
                }
                Ok(true)
            }
            TuiKey::Enter => {
                let cmd = self.cat_prompt.take().unwrap_or_default();
                if !cmd.trim().is_empty() {
                    let _ = self.send_cat(&cmd)?;
                }
                Ok(true)
            }
            TuiKey::Char(ch) if ch.is_ascii() && !ch.is_ascii_control() => {
                if let Some(buf) = self.cat_prompt.as_mut() {
                    if buf.len() < CAT_PROMPT_MAX_LEN {
                        buf.push(ch);
                    }
                }
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    #[allow(clippy::too_many_lines)]
    fn handle_char_key(&mut self, ch: char) -> Result<bool, SimError> {
        match ch {
            'Q' => {
                self.quit_requested = true;
                Ok(true)
            }
            ':' => {
                self.cat_prompt = Some(String::new());
                Ok(true)
            }
            '?' => {
                self.show_help = !self.show_help;
                Ok(true)
            }
            'z' => {
                self.compact_lcd = !self.compact_lcd;
                self.last_message = if self.compact_lcd {
                    "LCD mode: Braille (80x12)".to_string()
                } else {
                    "LCD mode: Half-block (160x24)".to_string()
                };
                Ok(true)
            }
            ' ' | 'p' => {
                self.ptt_active = !self.ptt_active;
                self.sim.set_ptt(self.ptt_active, false);
                self.last_message = if self.ptt_active {
                    "PTT: TX ON".to_string()
                } else {
                    "PTT: RX".to_string()
                };
                Ok(true)
            }
            'd' => {
                self.cw_dot_active = !self.cw_dot_active;
                self.sim
                    .set_cw_key(self.cw_dot_active, self.cw_dash_active, false);
                self.last_message =
                    format!("CW DOT: {}", if self.cw_dot_active { "ON" } else { "OFF" });
                Ok(true)
            }
            'h' => {
                self.cw_dash_active = !self.cw_dash_active;
                self.sim
                    .set_cw_key(self.cw_dot_active, self.cw_dash_active, false);
                self.last_message = format!(
                    "CW DASH: {}",
                    if self.cw_dash_active { "ON" } else { "OFF" }
                );
                Ok(true)
            }
            't' => {
                self.fc50_attached = !self.fc50_attached;
                self.sim.set_fc50(self.fc50_attached, 800);
                self.last_message = if self.fc50_attached {
                    "Virtual FC-50 tuner: ATTACHED".to_string()
                } else {
                    "Virtual FC-50 tuner: DETACHED".to_string()
                };
                Ok(true)
            }
            'R' => {
                let held: Vec<KeyId> = self.held_keys.drain().collect();
                for k in held {
                    self.sim.set_key(k as u32, false);
                }
                self.ptt_active = false;
                self.cw_dot_active = false;
                self.cw_dash_active = false;
                self.sim.set_ptt(false, false);
                self.sim.set_cw_key(false, false, false);
                self.sim.seed_fram_power_on();
                self.sim.reset();
                self.boot_to_operating()?;
                self.apply_meters();
                self.last_message = "Power-cycled (FRAM preserved)".to_string();
                Ok(true)
            }
            ',' => {
                self.turn_main_dial(-4)?;
                self.last_message = "VFO dial CCW (-4)".to_string();
                Ok(true)
            }
            '.' => {
                self.turn_main_dial(4)?;
                self.last_message = "VFO dial CW (+4)".to_string();
                Ok(true)
            }
            '-' => {
                self.turn_multi(-1)?;
                self.last_message = "MULTI CCW (-1)".to_string();
                Ok(true)
            }
            '=' => {
                self.turn_multi(1)?;
                self.last_message = "MULTI CW (+1)".to_string();
                Ok(true)
            }
            '_' => {
                self.turn_enc3(-1)?;
                self.last_message = "RF/SQL enc3 CCW (-1)".to_string();
                Ok(true)
            }
            '+' => {
                self.turn_enc3(1)?;
                self.last_message = "RF/SQL enc3 CW (+1)".to_string();
                Ok(true)
            }
            '9' => {
                self.meters.af_pot = self.meters.af_pot.saturating_sub(16);
                self.apply_meters();
                self.last_message = format!("AF pot -> 0x{:02x}", self.meters.af_pot);
                Ok(true)
            }
            '0' => {
                self.meters.af_pot = self.meters.af_pot.saturating_add(16);
                self.apply_meters();
                self.last_message = format!("AF pot -> 0x{:02x}", self.meters.af_pot);
                Ok(true)
            }
            '1' => {
                self.key_hold(KeyId::F, 350, 80)?;
                self.last_message = "Short-held [F] (350 ms)".to_string();
                Ok(true)
            }
            '2' => {
                self.key_hold(KeyId::F, 1_250, 100)?;
                self.last_message = "Long-held [F] (1250 ms, menu)".to_string();
                Ok(true)
            }
            'N' => {
                self.key_hold(KeyId::Band, 1_200, 100)?;
                self.last_message = "Long-held [MODE] (1200 ms)".to_string();
                Ok(true)
            }
            '[' => {
                self.meters.smeter = self.meters.smeter.saturating_sub(16);
                self.apply_meters();
                self.last_message = format!("S-meter raw -> 0x{:02x}", self.meters.smeter);
                Ok(true)
            }
            ']' => {
                self.meters.smeter = self.meters.smeter.saturating_add(16);
                self.apply_meters();
                self.last_message = format!("S-meter raw -> 0x{:02x}", self.meters.smeter);
                Ok(true)
            }
            '{' => {
                self.meters.vdd_adc = self.meters.vdd_adc.saturating_sub(4);
                self.apply_meters();
                self.last_message = format!("VDD ADC -> 0x{:02x}", self.meters.vdd_adc);
                Ok(true)
            }
            '}' => {
                self.meters.vdd_adc = self.meters.vdd_adc.saturating_add(4);
                self.apply_meters();
                self.last_message = format!("VDD ADC -> 0x{:02x}", self.meters.vdd_adc);
                Ok(true)
            }
            '(' => {
                self.meters.fwd_power = self.meters.fwd_power.saturating_sub(16);
                self.apply_meters();
                self.last_message = format!("FWD PWR ADC -> 0x{:02x}", self.meters.fwd_power);
                Ok(true)
            }
            ')' => {
                self.meters.fwd_power = self.meters.fwd_power.saturating_add(16);
                self.apply_meters();
                self.last_message = format!("FWD PWR ADC -> 0x{:02x}", self.meters.fwd_power);
                Ok(true)
            }
            '<' => {
                self.meters.rev_power = self.meters.rev_power.saturating_sub(12);
                self.apply_meters();
                self.last_message = format!("REV PWR ADC -> 0x{:02x}", self.meters.rev_power);
                Ok(true)
            }
            '>' => {
                self.meters.rev_power = self.meters.rev_power.saturating_add(12);
                self.apply_meters();
                self.last_message = format!("REV PWR ADC -> 0x{:02x}", self.meters.rev_power);
                Ok(true)
            }
            _ => {
                if let Some((key_id, name)) = hold_toggle_binding(ch) {
                    if self.held_keys.remove(&key_id) {
                        self.sim.set_key(key_id as u32, false);
                        self.last_message = format!("Released {name}");
                    } else {
                        self.held_keys.insert(key_id);
                        self.sim.set_key(key_id as u32, true);
                        self.last_message = format!("Holding {name} (press {ch} again to release)");
                    }
                    return Ok(true);
                }
                if let Some((key_id, name)) = tap_binding(ch) {
                    self.key_tap(key_id, 70, 60)?;
                    self.last_message = format!("Tapped {name}");
                    return Ok(true);
                }
                Ok(false)
            }
        }
    }

    /// Formats the 160x48 LCD framebuffer lines, auto-fitting Braille (80x12) when
    /// `compact_lcd` is set or `term_cols < 164`, and half-blocks (160x24) otherwise.
    pub fn format_lcd_lines(&self, term_cols: usize) -> Vec<String> {
        let fb = self.sim.lcd_framebuffer();
        let use_braille = self.compact_lcd || term_cols < 164;
        if use_braille {
            render_lcd_braille(fb)
        } else {
            render_lcd_halfblocks(fb)
        }
    }

    /// Formats the header text (without the trailing LED badge) and LED badge indicator.
    pub fn format_header(&self) -> (String, LedBadge) {
        let st = self.sim.status();
        let badge = if (st.panel_leds & 0x40) != 0 {
            LedBadge::Tx
        } else if (st.panel_leds & 0x80) != 0 {
            LedBadge::Rx
        } else {
            LedBadge::Off
        };
        #[allow(clippy::cast_precision_loss)]
        let sim_s = (st.sim_ms as f64) / 1000.0;
        let vdd_v = f64::from(st.vdd_decivolts) / 10.0;
        let header = format!(
            " FT-891 VIRTUAL SIM [{}]  t={sim_s:6.2}s  VDD={vdd_v:4.1}V  ",
            self.label
        );
        (header, badge)
    }

    /// Formats the 3-line (dual-MCU) or 4-line (tri-MCU with C6746 DSP) telemetry status bar.
    pub fn format_dsp_lines(&self) -> Vec<String> {
        let d = self.sim.dsp_summary();
        let st = self.sim.status();
        let dvs = self.sim.dvs_state();
        let rt = self.sim.dsp_rt_status();
        format_telemetry_lines(&d, &st, &dvs, &rt, &self.meters, &self.held_keys)
    }

    /// Returns the help overlay lines (4 lines when expanded, 1 compact key strip otherwise).
    pub fn help_lines(&self) -> &'static [&'static str] {
        if self.show_help {
            &[
                "TAP: f=[F] a=[A] b=[B] c=[C] l=[CLAR] m=[MULTI] q=[QMB] v=[V/M] x=[A/B] n=[BAND] k=[FAST] 7=[M->A] 8=[A->M]",
                "HOLD TOGGLE (for chords!): F/A/B/C/L/M  |  PRESETS: 1=hold[F] 350ms  2=menu[F] 1250ms  N=hold[MODE]",
                "DIALS: Left/Right or ,/. = VFO  Up/Down or -/= = MULTI  _/+ = RF/SQL  9/0 = AF  |  Space/p = PTT  d/h = CW Dot/Dash  t = FC-50",
                "METERS: [/] S-meter  {/} VDD  (/) FWD PWR  </> REV(SWR)  |  : = CAT  R = Power-Cycle  z = LCD  ? = Help  Q/Esc = Quit",
            ]
        } else {
            &[
                "f/a/b/c/l/m/n/x/v/k=tap  F/A/B/C=hold-latch  1/2=[F]350/1250ms  Arrows=VFO/MULTI  Space=PTT  :=CAT  z=LCD  ?=help  Q=quit",
            ]
        }
    }
}

/// Front-panel TX/RX LED badge state shown in the header bar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LedBadge {
    /// TX LED active (`panel_leds & 0x40`).
    Tx,
    /// RX LED active (`panel_leds & 0x80`).
    Rx,
    /// Both LEDs dark.
    Off,
}

impl LedBadge {
    /// Returns the 4-character badge label matching `ft891_tui.py`.
    pub const fn text(self) -> &'static str {
        match self {
            Self::Tx => " TX ",
            Self::Rx => " RX ",
            Self::Off => " -- ",
        }
    }
}

/// Formats the DSP, meter, DVS, FRAM, held-key, and optional C6746 RT status lines.
pub fn format_telemetry_lines<S: std::hash::BuildHasher>(
    d: &DspSummary,
    st: &SimStatus,
    dvs: &DvsState,
    rt: &DspRtStatus,
    meters: &MeterControls,
    held_keys: &HashSet<KeyId, S>,
) -> Vec<String> {
    let held = if held_keys.is_empty() {
        "none".to_string()
    } else {
        let mut names: Vec<&'static str> = held_keys.iter().copied().map(key_enum_name).collect();
        names.sort_unstable();
        names.join(", ")
    };

    let tx_str = if d.tx_active != 0 { "TX" } else { "RX" };
    let rx_mode = dsp_mode_name(d.rx_mode);
    let tx_mode = dsp_mode_name(d.tx_mode);
    let rx_shift_hz = i32::from(d.rx_if_shift as i16) * 10;
    let cw_pitch_hz = u32::from(d.cw_pitch_10hz) * 10;
    let agc_str = if d.agc_enable != 0 { "ON" } else { "OFF" };
    let vdd_v = f64::from(st.vdd_decivolts) / 10.0;
    let fc50_str = if st.fc50_wait_active {
        "WAIT".to_string()
    } else if st.fc50_attached {
        format!("ON({})", st.fc50_cmd_count)
    } else {
        "OFF".to_string()
    };
    let dvs_str = format_dvs_state(dvs);

    let mut lines = vec![
        format!(
            "DSP {:02}-{:02} [{tx_str}] RX:{rx_mode:<6} TX:{tx_mode:<6} \
             W(LSB/USB/CW):{}/{}/{} SHIFT:{rx_shift_hz:+}Hz PITCH:{cw_pitch_hz}Hz",
            d.version_major, d.version_minor, d.width_code[0], d.width_code[1], d.width_code[2],
        ),
        format!(
            "DNR:{:<2} NB:0x{:04x}/{:<2} DNF:{} NTCH:{} CNT:0x{:04x} APF:0x{:04x} \
             AGC:{agc_str} WDT:{}/{} FC50:{fc50_str}",
            d.dnr_level,
            d.nb_cfg,
            d.nb_level,
            d.auto_notch,
            d.manual_notch,
            d.contour_freq,
            d.apf,
            st.main_wdt_kicks,
            st.panel_wdt_kicks,
        ),
        format!(
            "METERS S:0x{:02x} VDD:{vdd_v:4.1}V AF:0x{:02x} FWD:0x{:02x} REV:0x{:02x} | \
             DVS:{dvs_str} | FRAM r:{} w:{} | HELD:{held}",
            meters.smeter,
            meters.af_pot,
            meters.fwd_power,
            meters.rev_power,
            st.fram_read_count,
            st.fram_write_count,
        ),
    ];

    if rt.attached {
        let aot_tag = if rt.aot_active { "AOT" } else { "INT" };
        lines.push(format!(
            "C6746[{aot_tag}] cyc:{} act:{} megpd:{} INT5:{} UART:{}/{} ovf:{}/{}/{} emifa:{}",
            fmt_commas(rt.total_cycles),
            fmt_commas(rt.active_cycles),
            fmt_commas(rt.megpd_sleep_cycles),
            rt.int5_frames,
            rt.uart_rx_count,
            rt.uart_tx_count,
            rt.audio_frame_overruns,
            rt.int5_overruns,
            rt.frame4ms_overruns,
            rt.emifa_writes,
        ));
    }

    lines
}

/// Loads either a TI C674x boot-table (`.dat`) or decoded 256 KiB L2 (`.bin`) DSP image into `session`.
pub fn load_dsp_auto(session: &mut SimSession, data: &[u8]) -> Result<(), String> {
    let is_dat = data.len() >= 16
        && data.len() != DSP_L2_SIZE
        && (u32::from_le_bytes([data[0], data[1], data[2], data[3]]) as usize) == data.len();
    let ok = if is_dat {
        session.load_dsp_dat(data)
    } else {
        session.load_dsp_bin(data, 0)
    };
    if ok {
        Ok(())
    } else if is_dat {
        Err("invalid or corrupt DSP .dat boot-table image".to_string())
    } else {
        Err("failed to load DSP L2 binary image".to_string())
    }
}

/// Steps `session` by `ms` virtual milliseconds and returns a detailed [`SimError`] on fault.
pub fn step_session_checked(session: &mut SimSession, ms: u32) -> Result<(), SimError> {
    if ms == 0 {
        return Ok(());
    }
    match session.step_ms(ms) {
        StepOutcome::Ok => Ok(()),
        StepOutcome::ObsError => {
            let obs = session.observer_status();
            Err(SimError::ObsError(format!(
                "observer incomplete/overflow during step_ms({ms}): dropped={} capacity={}",
                obs.dropped, obs.capacity
            )))
        }
        StepOutcome::Fault => {
            let st = session.status();
            let rt = session.dsp_rt_status();
            let mut msg = format!(
                "FT-891 sim CPU fault at {} ms: \
                 MAIN(status={}, fault_pc=0x{:06x}, word=0x{:04x}) \
                 PANEL(status={}, fault_pc=0x{:06x}, word=0x{:04x})",
                st.sim_ms,
                st.main_status,
                st.main_fault_pc,
                st.main_fault_word,
                st.panel_status,
                st.panel_fault_pc,
                st.panel_fault_word,
            );
            if rt.attached {
                use std::fmt::Write as _;
                let _ = write!(
                    msg,
                    " DSP(status={}, pc=0x{:08x}, fault_pc=0x{:08x}, fault_addr=0x{:08x}, \
                     guard={}, overruns={}/{}/{})",
                    rt.cpu_status,
                    rt.pc,
                    rt.fault_pc,
                    rt.fault_addr,
                    dvs_guard_trip_name(rt.dvs_guard_trip),
                    rt.audio_frame_overruns,
                    rt.int5_overruns,
                    rt.frame4ms_overruns,
                );
            }
            Err(SimError::Fault(msg))
        }
    }
}

/// Steps a [`SimSession`] from reset until normal operating state is reached (or `timeout_ms`).
pub fn boot_session_to_operating(
    session: &mut SimSession,
    timeout_ms: u32,
    poll_ms: u32,
) -> Result<u32, SimError> {
    let step_chunk = poll_ms.max(1);
    let mut elapsed = 0u32;
    while elapsed < timeout_ms {
        let chunk = step_chunk.min(timeout_ms - elapsed);
        step_session_checked(session, chunk)?;
        elapsed += chunk;
        let dsp = session.dsp_summary();
        let st = session.status();
        let tx_seq = session.read_main_ram(0x00ff_23fc);
        if dsp.link_ready && st.lcd_write_count > 0 && tx_seq == 0 {
            return Ok(elapsed);
        }
    }
    Ok(elapsed)
}

/// Sends a raw CAT command string to `session`, steps `wait_ms`, and drains the ASCII reply.
pub fn send_session_cat(
    session: &mut SimSession,
    command: &str,
    wait_ms: u32,
) -> Result<String, SimError> {
    if !command.is_empty() {
        let _ = session.cat_write(command.as_bytes());
    }
    step_session_checked(session, wait_ms)?;
    let raw = session.cat_read(512);
    Ok(String::from_utf8_lossy(&raw).into_owned())
}

/// Persists 32 KiB FRAM bytes atomically via a sibling temporary file and rename.
pub fn save_fram_atomic(path: &Path, data: &[u8]) -> Result<(), String> {
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("fram.bin");
    let tmp_name = format!(".{file_name}.tmp.{}", std::process::id());
    let tmp_path = path.with_file_name(tmp_name);
    fs::write(&tmp_path, data).map_err(|e| {
        format!(
            "failed to write temporary FRAM file {}: {e}",
            tmp_path.display()
        )
    })?;
    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!(
            "failed to commit FRAM file {}: {err}",
            path.display()
        ));
    }
    Ok(())
}

/// Loads FRAM bytes from `path` if it exists; returns `Ok(None)` if the file does not exist yet.
pub fn load_fram_if_exists(path: &Path) -> Result<Option<Vec<u8>>, String> {
    if !path.exists() {
        return Ok(None);
    }
    fs::read(path)
        .map(Some)
        .map_err(|e| format!("failed to read FRAM file {}: {e}", path.display()))
}

const fn tap_binding(ch: char) -> Option<(KeyId, &'static str)> {
    match ch {
        'f' => Some((KeyId::F, "[F]")),
        'a' => Some((KeyId::A, "[A]")),
        'b' => Some((KeyId::B, "[B]")),
        'c' => Some((KeyId::C, "[C]")),
        'l' => Some((KeyId::Clar, "[CLAR]")),
        'm' => Some((KeyId::Multi, "[MULTI]")),
        'q' => Some((KeyId::Qmb, "[QMB]")),
        'v' => Some((KeyId::Vm, "[V/M]")),
        'x' => Some((KeyId::Ab, "[A/B]")),
        'n' => Some((KeyId::Band, "[BAND]")),
        'k' => Some((KeyId::Fast, "[FAST]")),
        '7' => Some((KeyId::MToA, "[M->A]")),
        '8' => Some((KeyId::AToM, "[A->M]")),
        _ => None,
    }
}

const fn hold_toggle_binding(ch: char) -> Option<(KeyId, &'static str)> {
    match ch {
        'F' => Some((KeyId::F, "[F]")),
        'A' => Some((KeyId::A, "[A]")),
        'B' => Some((KeyId::B, "[B]")),
        'C' => Some((KeyId::C, "[C]")),
        'L' => Some((KeyId::Clar, "[CLAR]")),
        'M' => Some((KeyId::Multi, "[MULTI]")),
        _ => None,
    }
}

const fn key_enum_name(key: KeyId) -> &'static str {
    match key {
        KeyId::Multi => "MULTI",
        KeyId::F => "F",
        KeyId::A => "A",
        KeyId::B => "B",
        KeyId::Clar => "CLAR",
        KeyId::C => "C",
        KeyId::Qmb => "QMB",
        KeyId::MToA => "M_TO_A",
        KeyId::AToM => "A_TO_M",
        KeyId::Vm => "VM",
        KeyId::Ab => "AB",
        KeyId::Band => "BAND",
        KeyId::Fast => "FAST",
        KeyId::Power => "POWER",
    }
}

fn dsp_mode_name(mode: u8) -> String {
    match mode {
        0 => "USB".to_string(),
        1 => "LSB".to_string(),
        2 => "CW-L".to_string(),
        3 => "RTTY-L".to_string(),
        4 => "DATA-L".to_string(),
        5 => "AM".to_string(),
        6 => "FM".to_string(),
        7 => "CW-U".to_string(),
        8 => "RTTY-U".to_string(),
        9 => "DATA-U".to_string(),
        other => format!("0x{other:02x}"),
    }
}

fn dvs_mode_name(mode: u8) -> &'static str {
    match mode {
        DSP_DVS_MODE_IDLE => "IDLE",
        DSP_DVS_MODE_ERASING => "ERASING",
        DSP_DVS_MODE_RECORDING => "RECORDING",
        DSP_DVS_MODE_PLAYING => "PLAYING",
        DSP_DVS_MODE_ERROR => "ERROR",
        _ => "UNKNOWN",
    }
}

fn format_dvs_state(dvs: &DvsState) -> String {
    let mode_name = dvs_mode_name(dvs.mode);
    if matches!(dvs.mode, DSP_DVS_MODE_PLAYING | DSP_DVS_MODE_RECORDING) && dvs.active_ch < 5 {
        let t_ms = if dvs.mode == DSP_DVS_MODE_PLAYING {
            dvs.remaining_ms
        } else {
            dvs.elapsed_ms
        };
        return format!(
            "{mode_name} CH{} ({:.1}s)",
            dvs.active_ch + 1,
            f64::from(t_ms) / 1000.0
        );
    }
    if dvs.mode == DSP_DVS_MODE_ERASING {
        return if dvs.active_ch == 0x0f {
            "ERASE ALL".to_string()
        } else {
            format!("ERASE CH{}", dvs.active_ch + 1)
        };
    }
    let slots: Vec<String> = (0..5)
        .filter(|&i| (dvs.empty_mask & (1 << i)) == 0 && dvs.duration_ms[i] > 0)
        .map(|i| format!("{}:{:.1}s", i + 1, f64::from(dvs.duration_ms[i]) / 1000.0))
        .collect();
    if slots.is_empty() {
        "EMPTY".to_string()
    } else {
        slots.join(" ")
    }
}

fn dvs_guard_trip_name(code: u8) -> String {
    match code {
        0 => "none".to_string(),
        1 => "emifa_sbl_write".to_string(),
        2 => "emifa_nor_write".to_string(),
        3 => "dvs_writer_entry".to_string(),
        4 => "dvs_state_unexpected_write".to_string(),
        other => format!("unknown({other})"),
    }
}

fn fmt_commas(n: u64) -> String {
    let s = n.to_string();
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (idx, &b) in bytes.iter().enumerate() {
        if idx > 0 && (bytes.len() - idx) % 3 == 0 {
            out.push(',');
        }
        out.push(b as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use ft891_sim_core::fram::FRAM_SIZE;

    fn put_be32(buf: &mut [u8], off: usize, v: u32) {
        buf[off..off + 4].copy_from_slice(&v.to_be_bytes());
    }

    /// Synthetic dual-MCU pair matching `tests/test_radiosim.py::_build_synthetic_pair`.
    fn build_synthetic_pair() -> (Vec<u8>, Vec<u8>) {
        let mut main_rom = vec![0xffu8; 0x1000];
        let mut panel_rom = vec![0xffu8; 0x1000];

        put_be32(&mut main_rom, 0, 0x0000_0400);
        put_be32(&mut main_rom, 88 * 4, 0x0000_0500);
        put_be32(&mut panel_rom, 0, 0x0000_0400);
        put_be32(&mut panel_rom, 101 * 4, 0x0000_0500);

        let mcode: &[u8] = &[
            0x7a, 0x07, 0x00, 0xff, 0xbf, 0x00, // mov.l #0xffbf00, er7
            0x01, 0x7d, 0x48, 0x20, 0x00, 0xff, 0xff, 0x32, // io_intcr = 0x20
            0x01, 0x7d, 0x48, 0x50, 0x00, 0xff, 0xfd, 0x4b, // io_iprf = 0x50
            0x01, 0x7d, 0x48, 0x01, 0x00, 0xff, 0xff, 0xc4, // io_tier_0 = 1
            0x01, 0x7d, 0x48, 0x01, 0x00, 0xff, 0xff, 0xbc, // io_tstr = 1
            0x01, 0x7d, 0x48, 0x30, 0x00, 0xff, 0xff, 0x62, // io_scr_2 = 0x30
            0x01, 0x7d, 0x48, 0x30, 0x00, 0xff, 0xfe, 0x92, // io_scr_4 = 0x30
            0x01, 0x7d, 0x48, 0xf0, 0x00, 0xff, 0xff, 0x63, // TDR2 = 0xf0
            0x01, 0x7d, 0x48, 0x00, 0x00, 0xff, 0xff, 0x64, // SSR2 = 0
            0x01, 0x7d, 0x48, 0x8a, 0x00, 0xff, 0x24, 0x49, // vdd_decivolts = 138
            0x01, 0x7d, 0x48, 0x00, 0x00, 0xff, 0x23, 0xfc, // tx_rx_seq_state = 0
            0x01, 0x41, 0x07, 0x00, // ldc #0, exr
            // loop_top (0x045a):
            0x6a, 0x28, 0x00, 0xff, 0xfe, 0x94, // mov.b @io_ssr_4:32, r0l
            0x73, 0x68, // btst #6, r0l
            0x47, 0x1e, // beq +30
            0x6a, 0x28, 0x00, 0xff, 0xfe, 0x95, // mov.b @io_rdr_4:32, r0l
            0x01, 0x7d, 0x48, 0x80, 0x00, 0xff, 0xfe, 0x94, // clear RDRF
            0x0a, 0x08, // inc.b r0l
            0x6a, 0xa8, 0x00, 0xff, 0xfe, 0x93, // mov.b r0l, @io_tdr_4:32
            0x01, 0x7d, 0x48, 0x00, 0x00, 0xff, 0xfe, 0x94, // clear TDRE
            0x01, 0x80, // sleep
            0x5a, 0x00, 0x04, 0x5a, // jmp @0x045a
        ];
        let misr: [u8; 2] = [0x56, 0x70]; // rte
        main_rom[0x0400..0x0400 + mcode.len()].copy_from_slice(mcode);
        main_rom[0x0500..0x0500 + misr.len()].copy_from_slice(&misr);

        let pcode: &[u8] = &[
            0x7a, 0x07, 0x00, 0xff, 0xbf, 0x00, 0x01, 0x7d, 0x48, 0x20, 0x00, 0xff, 0xff, 0x32,
            0x01, 0x7d, 0x48, 0x03, 0x00, 0xff, 0xfd, 0x4c, 0x01, 0x7d, 0x48, 0x01, 0x00, 0xff,
            0xff, 0xf4, 0x01, 0x7d, 0x48, 0x08, 0x00, 0xff, 0xff, 0xbc, 0x01, 0x7d, 0x48, 0x55,
            0x00, 0xff, 0x24, 0xf6, // LCD FB[0] = 0x55
            0x01, 0x7d, 0x48, 0x80, 0x00, 0xff, 0xfb, 0xa6, // RX LED on
            0x01, 0x41, 0x07, 0x00, // ldc #0, exr
            // loop_top (0x043a):
            0x6a, 0x28, 0x00, 0xff, 0xfb, 0xa3, // keys0
            0x6a, 0xa8, 0x00, 0xff, 0x21, 0x01, 0x6a, 0x28, 0x00, 0xff, 0xff, 0xd7, // enc1_lo
            0x6a, 0xa8, 0x00, 0xff, 0x21, 0x02, 0x6a, 0x28, 0x00, 0xff, 0xff, 0xe7, // enc2_lo
            0x6a, 0xa8, 0x00, 0xff, 0x21, 0x03, 0x01, 0x80, 0x5a, 0x00, 0x04, 0x3a,
        ];
        panel_rom[0x0400..0x0400 + pcode.len()].copy_from_slice(pcode);
        panel_rom[0x0500..0x0500 + misr.len()].copy_from_slice(&misr);
        (main_rom, panel_rom)
    }

    fn new_booted_controller() -> TuiController {
        let (main_img, panel_img) = build_synthetic_pair();
        let mut sim = SimSession::new();
        sim.load_main(&main_img);
        sim.load_panel(&panel_img);
        sim.reset();
        let mut ctrl = TuiController::new(sim, "SYNTH", None, false);
        ctrl.boot_timeout_ms = 200;
        ctrl.boot_poll_ms = 10;
        let elapsed = ctrl.boot_to_operating().expect("boot");
        assert!(elapsed <= 50);
        ctrl.apply_meters();
        ctrl
    }

    #[test]
    fn key_chords_encoders_meters_and_layout() {
        let mut ctrl = new_booted_controller();

        // Hold-latch [F] down, verify active-low bit 1 cleared in PANEL RAM, then release.
        assert!(ctrl.handle_key(TuiKey::Char('F')).unwrap());
        ctrl.step_ms(5).unwrap();
        assert!(ctrl.held_keys.contains(&KeyId::F));
        assert_eq!(ctrl.sim.read_panel_ram(0x00ff_2101), 0xfd);

        // Latch [A] simultaneously for a chord, check sorted HELD display.
        assert!(ctrl.handle_key(TuiKey::Char('A')).unwrap());
        ctrl.step_ms(5).unwrap();
        assert_eq!(ctrl.sim.read_panel_ram(0x00ff_2101), 0xf9);
        let dsp_lines = ctrl.format_dsp_lines();
        assert!(dsp_lines[2].contains("HELD:A, F"));

        // Release both
        assert!(ctrl.handle_key(TuiKey::Char('F')).unwrap());
        assert!(ctrl.handle_key(TuiKey::Char('A')).unwrap());
        ctrl.step_ms(5).unwrap();
        assert!(ctrl.held_keys.is_empty());
        assert_eq!(ctrl.sim.read_panel_ram(0x00ff_2101), 0xff);

        // Dial and MULTI turns (both ASCII and arrows)
        assert!(ctrl.handle_key(TuiKey::Char('.')).unwrap());
        assert_eq!(ctrl.sim.read_panel_ram(0x00ff_2102), 4);
        assert!(ctrl.handle_key(TuiKey::Left).unwrap());
        assert_eq!(ctrl.sim.read_panel_ram(0x00ff_2102), 0);

        assert!(ctrl.handle_key(TuiKey::Char('=')).unwrap());
        assert_eq!(ctrl.sim.read_panel_ram(0x00ff_2103), 0xfc);
        assert!(ctrl.handle_key(TuiKey::Up).unwrap());
        assert_eq!(ctrl.sim.read_panel_ram(0x00ff_2103), 0);

        // PTT, CW dot/dash, FC-50, enc3, AF pot, meter sliders
        assert!(ctrl.handle_key(TuiKey::Char(']')).unwrap());
        assert_eq!(ctrl.meters.smeter, 0x34);
        assert!(ctrl.handle_key(TuiKey::Char('[')).unwrap());
        assert_eq!(ctrl.meters.smeter, 0x24);
        assert!(ctrl.handle_key(TuiKey::Char('{')).unwrap());
        assert_eq!(ctrl.meters.vdd_adc, 0x86);
        assert!(ctrl.handle_key(TuiKey::Char('}')).unwrap());
        assert_eq!(ctrl.meters.vdd_adc, 0x8A);
        assert!(ctrl.handle_key(TuiKey::Char('(')).unwrap());
        assert_eq!(ctrl.meters.fwd_power, 0x80);
        assert!(ctrl.handle_key(TuiKey::Char(')')).unwrap());
        assert_eq!(ctrl.meters.fwd_power, 0x90);
        assert!(ctrl.handle_key(TuiKey::Char('<')).unwrap());
        assert_eq!(ctrl.meters.rev_power, 0x04);
        assert!(ctrl.handle_key(TuiKey::Char('>')).unwrap());
        assert_eq!(ctrl.meters.rev_power, 0x10);

        assert!(ctrl.handle_key(TuiKey::Char(' ')).unwrap());
        assert!(ctrl.ptt_active);
        assert!(ctrl.handle_key(TuiKey::Char('p')).unwrap());
        assert!(!ctrl.ptt_active);
        assert!(ctrl.handle_key(TuiKey::Char('d')).unwrap());
        assert!(ctrl.cw_dot_active);
        assert!(ctrl.handle_key(TuiKey::Char('h')).unwrap());
        assert!(ctrl.cw_dash_active);
        assert!(ctrl.handle_key(TuiKey::Char('t')).unwrap());
        assert!(ctrl.fc50_attached);
        assert!(ctrl.sim.status().fc50_attached);
        assert!(ctrl.handle_key(TuiKey::Char('+')).unwrap());
        assert!(ctrl.handle_key(TuiKey::Char('_')).unwrap());
        assert!(ctrl.handle_key(TuiKey::Char('0')).unwrap());
        assert_eq!(ctrl.meters.af_pot, 0x90);
        assert!(ctrl.handle_key(TuiKey::Char('9')).unwrap());
        assert_eq!(ctrl.meters.af_pot, 0x80);

        // LCD auto-fit and compact toggle
        assert_eq!(ctrl.format_lcd_lines(180).len(), 24);
        assert_eq!(ctrl.format_lcd_lines(80).len(), 12);
        assert!(ctrl.handle_key(TuiKey::Char('z')).unwrap());
        assert!(ctrl.compact_lcd);
        assert_eq!(ctrl.format_lcd_lines(180).len(), 12);

        // Help toggle
        assert_eq!(ctrl.help_lines().len(), 1);
        assert!(ctrl.handle_key(TuiKey::Char('?')).unwrap());
        assert_eq!(ctrl.help_lines().len(), 4);

        // Telemetry lines & header badge
        let (header, badge) = ctrl.format_header();
        assert!(header.contains("[SYNTH]"));
        assert!(header.contains("VDD=13.8V"));
        assert_eq!(badge, LedBadge::Rx);

        let lines = ctrl.format_dsp_lines();
        assert_eq!(lines.len(), 3);
        assert!(lines[1].contains("FC50:ON"));
        assert!(lines[1].contains("AGC:OFF "));
    }

    #[test]
    fn all_tap_keys_and_hold_presets_dispatch() {
        let mut ctrl = new_booted_controller();
        for ch in [
            'f', 'a', 'b', 'c', 'l', 'm', 'q', 'v', 'x', 'n', 'k', '7', '8', '1', '2', 'N',
        ] {
            assert!(
                ctrl.handle_key(TuiKey::Char(ch)).unwrap(),
                "expected key '{ch}' to be handled"
            );
        }
        assert!(!ctrl.handle_key(TuiKey::Char('~')).unwrap());
    }

    #[test]
    fn cat_prompt_editing_cancel_and_submission() {
        let mut ctrl = new_booted_controller();

        // Open prompt, type "AB", backspace -> "A", submit -> auto ';' -> synthetic MAIN echoes +1 -> "B<"
        assert!(ctrl.handle_key(TuiKey::Char(':')).unwrap());
        assert!(ctrl.is_cat_prompt_open());
        assert!(ctrl.handle_key(TuiKey::Char('A')).unwrap());
        assert!(ctrl.handle_key(TuiKey::Char('B')).unwrap());
        assert!(ctrl.handle_key(TuiKey::Backspace).unwrap());
        assert_eq!(ctrl.cat_prompt.as_deref(), Some("A"));
        assert!(ctrl.handle_key(TuiKey::Enter).unwrap());
        assert!(!ctrl.is_cat_prompt_open());
        assert_eq!(ctrl.last_cat, "A; -> B<");

        // Open prompt, type, then cancel with Esc (must NOT quit!)
        assert!(ctrl.handle_key(TuiKey::Char(':')).unwrap());
        assert!(ctrl.handle_key(TuiKey::Char('X')).unwrap());
        assert!(ctrl.handle_key(TuiKey::Esc).unwrap());
        assert!(!ctrl.is_cat_prompt_open());
        assert!(!ctrl.quit_requested);

        // Esc in normal mode quits
        assert!(ctrl.handle_key(TuiKey::Esc).unwrap());
        assert!(ctrl.quit_requested);
    }

    #[test]
    fn power_cycle_preserves_fram_and_clears_latched_inputs() {
        let mut ctrl = new_booted_controller();
        let mut fram = ctrl.sim.get_fram();
        assert_eq!(fram.len(), FRAM_SIZE);
        fram[0x1234] = 0xab;
        ctrl.sim.set_fram(&fram);

        ctrl.handle_key(TuiKey::Char('F')).unwrap();
        ctrl.handle_key(TuiKey::Char(' ')).unwrap();
        ctrl.handle_key(TuiKey::Char('d')).unwrap();
        ctrl.handle_key(TuiKey::Char('h')).unwrap();
        assert!(!ctrl.held_keys.is_empty());

        assert!(ctrl.handle_key(TuiKey::Char('R')).unwrap());
        assert!(ctrl.held_keys.is_empty());
        assert!(!ctrl.ptt_active);
        assert!(!ctrl.cw_dot_active);
        assert!(!ctrl.cw_dash_active);
        assert_eq!(ctrl.sim.get_fram()[0x1234], 0xab);
        assert_eq!(ctrl.last_message, "Power-cycled (FRAM preserved)");
    }

    #[test]
    fn fram_atomic_save_and_load_roundtrip() {
        let dir = std::env::temp_dir().join(format!("ft891-tui-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("state.fram");
        let _ = fs::remove_file(&path);

        assert_eq!(load_fram_if_exists(&path).unwrap(), None);
        let payload = vec![0x5au8; FRAM_SIZE];
        save_fram_atomic(&path, &payload).unwrap();
        let loaded = load_fram_if_exists(&path).unwrap().unwrap();
        assert_eq!(loaded, payload);

        let _ = fs::remove_file(&path);
        let _ = fs::remove_dir(&dir);
    }

    #[test]
    fn telemetry_formats_dsp_rt_and_dvs_variants() {
        let d = DspSummary {
            version_major: 2,
            version_minor: 5,
            link_ready: true,
            tx_active: 1,
            rx_mode: 2,
            tx_mode: 7,
            agc_enable: 1,
            width_code: [5, 8, 3, 0, 0, 0, 0],
            rx_if_shift: (-20i16) as u16,
            cw_pitch_10hz: 70,
            dnr_level: 3,
            nb_cfg: 0x0012,
            nb_level: 4,
            auto_notch: 1,
            manual_notch: 2,
            contour_freq: 0x0100,
            apf: 0x0001,
            ..DspSummary::default()
        };
        let st = SimStatus {
            vdd_decivolts: 138,
            main_wdt_kicks: 12,
            panel_wdt_kicks: 34,
            fc50_attached: true,
            fc50_wait_active: true,
            fram_read_count: 100,
            fram_write_count: 20,
            ..SimStatus::default()
        };
        let dvs = DvsState {
            mode: DSP_DVS_MODE_PLAYING,
            active_ch: 1,
            remaining_ms: 2_300,
            ..DvsState::default()
        };
        let rt = DspRtStatus {
            attached: true,
            aot_active: true,
            total_cycles: 1_234_567,
            active_cycles: 234_567,
            megpd_sleep_cycles: 1_000_000,
            int5_frames: 42,
            uart_rx_count: 10,
            uart_tx_count: 11,
            audio_frame_overruns: 1,
            int5_overruns: 2,
            frame4ms_overruns: 3,
            emifa_writes: 9,
            ..DspRtStatus::default()
        };
        let lines = format_telemetry_lines(
            &d,
            &st,
            &dvs,
            &rt,
            &MeterControls::default(),
            &HashSet::new(),
        );
        assert_eq!(lines.len(), 4);
        assert!(lines[0].contains("DSP 02-05 [TX] RX:CW-L   TX:CW-U"));
        assert!(lines[0].contains("SHIFT:-200Hz PITCH:700Hz"));
        assert!(lines[1].contains("AGC:ON WDT:12/34 FC50:WAIT"));
        assert!(lines[2].contains("DVS:PLAYING CH2 (2.3s)"));
        assert!(lines[3].contains("C6746[AOT] cyc:1,234,567 act:234,567 megpd:1,000,000"));
        assert!(lines[3].contains("ovf:1/2/3 emifa:9"));
    }
}
