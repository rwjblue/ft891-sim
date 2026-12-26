//! Cross-platform live Unicode half-block renderer for the FT-891 `160x48`
//! monochrome LCD, unified `ft891-tui`-compatible front-panel input controller,
//! and non-blocking `crossterm` terminal UI.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::io::{self, IsTerminal, Write};
use std::time::Duration;

use crossterm::cursor::{Hide, Show};
use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use crossterm::queue;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};

use ft891_sim_core::board::{Board, KeyId, LCD_HEIGHT, LCD_WIDTH};

/// Maximum length of an interactive `CAT>` prompt input (matches `ft891-tui`).
pub const CAT_PROMPT_MAX_LEN: usize = 48;

const TAP_HOLD_MS: u64 = 90;
const SHORT_F_HOLD_MS: u64 = 350;
const LONG_F_HOLD_MS: u64 = 1_250;
const LONG_BAND_HOLD_MS: u64 = 1_200;
const CAT_REPLY_TIMEOUT_MS: u64 = 600;
const CAT_REPLY_MAX_LEN: usize = 96;

/// Abstract keyboard input event consumed by [`RigInputController::handle_key`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RigKey {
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

/// Converts a `crossterm` [`KeyEvent`] into a [`RigKey`], ignoring key-release events.
pub fn map_crossterm_key(ev: KeyEvent) -> Option<RigKey> {
    if ev.kind == KeyEventKind::Release {
        return None;
    }
    if ev.modifiers.contains(KeyModifiers::CONTROL) && matches!(ev.code, KeyCode::Char('c' | 'C')) {
        return Some(RigKey::CtrlC);
    }
    match ev.code {
        KeyCode::Left => Some(RigKey::Left),
        KeyCode::Right => Some(RigKey::Right),
        KeyCode::Up => Some(RigKey::Up),
        KeyCode::Down => Some(RigKey::Down),
        KeyCode::Enter => Some(RigKey::Enter),
        KeyCode::Backspace => Some(RigKey::Backspace),
        KeyCode::Esc => Some(RigKey::Esc),
        KeyCode::Char(c) if !ev.modifiers.contains(KeyModifiers::CONTROL) => Some(RigKey::Char(c)),
        _ => None,
    }
}

struct PendingCatReply {
    cmd: String,
    expected_prefixes: Vec<[u8; 2]>,
    reply_buf: String,
    /// `None` while the local command is still deferred waiting for an active peer
    /// `;` boundary; armed to `Some(sim_ms + CAT_REPLY_TIMEOUT_MS)` once forwarded.
    deadline_ms: Option<u64>,
}

/// Headless, TTY-independent front-panel & interactive CAT controller for `ft891-rig`.
///
/// Mirrors `ft891-tui`'s 13-key front-panel layout, latchable Shift chord holds,
/// timed hold presets, dial/encoder controls, and `:` CAT prompt without blocking
/// the real-time 4 ms audio and CAT simulation loop.
#[allow(clippy::struct_excessive_bools)]
pub struct RigInputController {
    af_pot: u8,
    ptt_active: bool,
    cw_dot_active: bool,
    cw_dash_active: bool,
    fc50_attached: bool,
    scope_forced: bool,
    held_keys: HashSet<KeyId>,
    key_releases: [Option<u64>; 14],
    show_help: bool,
    quit_requested: bool,
    cat_prompt: Option<String>,
    pending_cat: Option<PendingCatReply>,
    last_message: String,
}

impl RigInputController {
    /// Creates a new controller initialized with `initial_af_pot` (`0..=255`).
    pub fn new(initial_af_pot: u8) -> Self {
        Self {
            af_pot: initial_af_pot,
            ptt_active: false,
            cw_dot_active: false,
            cw_dash_active: false,
            fc50_attached: false,
            scope_forced: false,
            held_keys: HashSet::new(),
            key_releases: [None; 14],
            show_help: false,
            quit_requested: false,
            cat_prompt: None,
            pending_cat: None,
            last_message: "Ready. Press ? for full keymap, : for CAT, Q/Esc to quit.".to_string(),
        }
    }

    /// Returns `true` once the operator has requested shutdown (`Q`, `Esc`, or `Ctrl+C`).
    pub fn quit_requested(&self) -> bool {
        self.quit_requested
    }

    /// Returns `true` when the expanded multi-line keybinding help overlay is visible.
    pub fn show_help(&self) -> bool {
        self.show_help
    }

    /// Returns the active interactive `CAT>` input buffer, if open.
    pub fn cat_prompt(&self) -> Option<&str> {
        self.cat_prompt.as_deref()
    }

    /// Returns the latest status or CAT feedback line.
    pub fn status_line(&self) -> &str {
        &self.last_message
    }

    /// Formats currently latched (Shift-held) front-panel keys for status display.
    pub fn held_keys_label(&self) -> String {
        if self.held_keys.is_empty() {
            "none".to_string()
        } else {
            let mut names: Vec<&'static str> =
                self.held_keys.iter().copied().map(key_enum_name).collect();
            names.sort_unstable();
            names.join(", ")
        }
    }

    /// Advances timed front-panel key releases and CAT reply timeouts at `sim_ms`.
    ///
    /// Pass `local_cat_deferred = true` while `CatBridge` is still holding a local
    /// command for an unfinished peer `;` frame so the reply timeout only begins once
    /// the command is actually forwarded to the board.
    pub fn tick(&mut self, board: &mut Board, sim_ms: u64, local_cat_deferred: bool) {
        for (kid, deadline) in self.key_releases.iter_mut().enumerate() {
            if let Some(until) = *deadline
                && sim_ms >= until
            {
                let latched = key_from_id(kid).is_some_and(|k| self.held_keys.contains(&k));
                if !latched {
                    board.set_key(kid as u32, false);
                }
                *deadline = None;
            }
        }
        if let Some(pending) = self.pending_cat.as_mut() {
            if local_cat_deferred {
                return;
            }
            let deadline = *pending
                .deadline_ms
                .get_or_insert_with(|| sim_ms.saturating_add(CAT_REPLY_TIMEOUT_MS));
            if self.last_message.ends_with("(queued) ...") {
                self.last_message = format!("CAT: {} ...", pending.cmd);
            }
            if sim_ms >= deadline {
                let done = self.pending_cat.take().unwrap();
                let shown = if done.reply_buf.is_empty() {
                    "(no reply)"
                } else {
                    done.reply_buf.as_str()
                };
                self.last_message = format!("CAT: {} -> {shown}", done.cmd);
            }
        }
    }

    /// Marks the currently submitted local CAT command as deferred until an active
    /// peer `;` command finishes, pausing its reply timeout and reply capture until forwarded.
    pub fn mark_cat_deferred(&mut self) {
        if let Some(pending) = self.pending_cat.as_mut() {
            pending.deadline_ms = None;
            pending.reply_buf.clear();
            self.last_message = format!("CAT: {} (queued) ...", pending.cmd);
        }
    }

    /// Reports that a submitted local CAT command could not be queued atomically
    /// due to RX backpressure, clearing the pending reply wait cleanly.
    pub fn mark_cat_enqueue_failed(&mut self, cmd: &str) {
        self.pending_cat = None;
        self.last_message = format!("CAT: {cmd} -> (queue full; try again)");
    }

    /// Feeds CAT reply bytes emitted by `board.cat_read` so local `:` commands
    /// display their matching response in the status bar without confusing
    /// concurrent PTY/TCP peer replies for the local query.
    pub fn on_cat_tx_bytes(&mut self, bytes: &[u8]) {
        let Some(pending) = self.pending_cat.as_mut() else {
            return;
        };
        // Ignore peer traffic while the local command has not been forwarded yet.
        if pending.deadline_ms.is_none() {
            return;
        }
        let mut matched_reply: Option<String> = None;
        for &b in bytes {
            if b.is_ascii() && !b.is_ascii_control() && pending.reply_buf.len() < CAT_REPLY_MAX_LEN
            {
                pending.reply_buf.push(b as char);
            }
            if b == b';' {
                let frame = std::mem::take(&mut pending.reply_buf);
                if cat_reply_matches(&frame, &pending.expected_prefixes) {
                    matched_reply = Some(frame);
                    break;
                }
            }
        }
        if let Some(reply) = matched_reply {
            let done = self.pending_cat.take().unwrap();
            self.last_message = format!("CAT: {} -> {reply}", done.cmd);
        }
    }

    /// Handles a single keyboard event against `board` at simulated timestamp `sim_ms`.
    ///
    /// Returns `Some(normalized_cat_cmd)` when the operator submits a command via
    /// the interactive `:` CAT prompt so the caller can enqueue it into `CatBridge`.
    pub fn handle_key(&mut self, key: RigKey, board: &mut Board, sim_ms: u64) -> Option<String> {
        if self.cat_prompt.is_some() {
            return self.handle_cat_prompt_key(key, sim_ms);
        }

        match key {
            RigKey::Left => {
                board.turn_main_dial(-4);
                self.last_message = "VFO dial CCW (-4)".to_string();
                None
            }
            RigKey::Right => {
                board.turn_main_dial(4);
                self.last_message = "VFO dial CW (+4)".to_string();
                None
            }
            RigKey::Up => {
                board.turn_multi(-1);
                self.last_message = "MULTI CCW (-1)".to_string();
                None
            }
            RigKey::Down => {
                board.turn_multi(1);
                self.last_message = "MULTI CW (+1)".to_string();
                None
            }
            RigKey::Esc | RigKey::CtrlC => {
                self.quit_requested = true;
                None
            }
            RigKey::Char(ch) => {
                self.handle_char_key(ch, board, sim_ms);
                None
            }
            RigKey::Enter | RigKey::Backspace => None,
        }
    }

    fn handle_cat_prompt_key(&mut self, key: RigKey, sim_ms: u64) -> Option<String> {
        match key {
            RigKey::CtrlC => {
                self.cat_prompt = None;
                self.quit_requested = true;
                None
            }
            RigKey::Esc => {
                self.cat_prompt = None;
                self.last_message = "CAT prompt cancelled.".to_string();
                None
            }
            RigKey::Backspace => {
                if let Some(buf) = self.cat_prompt.as_mut() {
                    buf.pop();
                }
                None
            }
            RigKey::Enter => {
                let raw = self.cat_prompt.take().unwrap_or_default();
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    return None;
                }
                let mut cmd = trimmed.to_string();
                if !cmd.ends_with(';') {
                    cmd.push(';');
                }
                self.last_message = format!("CAT: {cmd} ...");
                self.pending_cat = Some(PendingCatReply {
                    expected_prefixes: extract_cat_prefixes(&cmd),
                    cmd: cmd.clone(),
                    reply_buf: String::new(),
                    deadline_ms: Some(sim_ms.saturating_add(CAT_REPLY_TIMEOUT_MS)),
                });
                Some(cmd)
            }
            RigKey::Char(ch) if ch.is_ascii() && !ch.is_ascii_control() => {
                if let Some(buf) = self.cat_prompt.as_mut()
                    && buf.len() < CAT_PROMPT_MAX_LEN
                {
                    buf.push(ch);
                }
                None
            }
            _ => None,
        }
    }

    fn trigger_timed_key(&mut self, key: KeyId, hold_ms: u64, board: &mut Board, sim_ms: u64) {
        self.held_keys.remove(&key);
        let idx = key as usize;
        board.set_key(idx as u32, true);
        if idx < self.key_releases.len() {
            self.key_releases[idx] = Some(sim_ms.saturating_add(hold_ms));
        }
    }

    #[allow(clippy::too_many_lines)]
    fn handle_char_key(&mut self, ch: char, board: &mut Board, sim_ms: u64) {
        match ch {
            'Q' => {
                self.quit_requested = true;
            }
            ':' => {
                self.cat_prompt = Some(String::new());
            }
            '?' => {
                self.show_help = !self.show_help;
            }
            ' ' | 'p' | 'P' => {
                self.ptt_active = !self.ptt_active;
                board.set_ptt(self.ptt_active, false);
                self.last_message = if self.ptt_active {
                    "PTT: TX ON".to_string()
                } else {
                    "PTT: RX".to_string()
                };
            }
            'd' => {
                self.cw_dot_active = !self.cw_dot_active;
                board.set_cw_key(self.cw_dot_active, self.cw_dash_active, false);
                self.last_message =
                    format!("CW DOT: {}", if self.cw_dot_active { "ON" } else { "OFF" });
            }
            'h' => {
                self.cw_dash_active = !self.cw_dash_active;
                board.set_cw_key(self.cw_dot_active, self.cw_dash_active, false);
                self.last_message = format!(
                    "CW DASH: {}",
                    if self.cw_dash_active { "ON" } else { "OFF" }
                );
            }
            't' => {
                self.fc50_attached = !self.fc50_attached;
                board.set_fc50(self.fc50_attached, 800);
                self.last_message = if self.fc50_attached {
                    "Virtual FC-50 tuner: ATTACHED".to_string()
                } else {
                    "Virtual FC-50 tuner: DETACHED".to_string()
                };
            }
            's' | 'S' => {
                self.scope_forced = !self.scope_forced;
                board.set_rf_scope(self.scope_forced);
                self.last_message = format!(
                    "RF Scope override: {}",
                    if self.scope_forced { "ON" } else { "OFF" }
                );
            }
            ',' | '[' => {
                board.turn_main_dial(-4);
                self.last_message = "VFO dial CCW (-4)".to_string();
            }
            '.' | ']' => {
                board.turn_main_dial(4);
                self.last_message = "VFO dial CW (+4)".to_string();
            }
            '-' => {
                board.turn_multi(-1);
                self.last_message = "MULTI CCW (-1)".to_string();
            }
            '=' => {
                board.turn_multi(1);
                self.last_message = "MULTI CW (+1)".to_string();
            }
            '_' => {
                board.turn_enc3(-1);
                self.last_message = "RF/SQL enc3 CCW (-1)".to_string();
            }
            '+' => {
                board.turn_enc3(1);
                self.last_message = "RF/SQL enc3 CW (+1)".to_string();
            }
            '9' => {
                self.af_pot = self.af_pot.saturating_sub(16);
                board.set_af_pot(self.af_pot);
                self.last_message = format!("AF pot -> 0x{:02x}", self.af_pot);
            }
            '0' => {
                self.af_pot = self.af_pot.saturating_add(16);
                board.set_af_pot(self.af_pot);
                self.last_message = format!("AF pot -> 0x{:02x}", self.af_pot);
            }
            '1' => {
                self.trigger_timed_key(KeyId::F, SHORT_F_HOLD_MS, board, sim_ms);
                self.last_message = "Short-holding [F] (350 ms)".to_string();
            }
            '2' => {
                self.trigger_timed_key(KeyId::F, LONG_F_HOLD_MS, board, sim_ms);
                self.last_message = "Long-holding [F] (1250 ms, menu)".to_string();
            }
            'N' => {
                self.trigger_timed_key(KeyId::Band, LONG_BAND_HOLD_MS, board, sim_ms);
                self.last_message = "Long-holding [BAND/MODE] (1200 ms)".to_string();
            }
            _ => {
                if let Some((key_id, name)) = hold_toggle_binding(ch) {
                    let idx = key_id as usize;
                    if idx < self.key_releases.len() {
                        self.key_releases[idx] = None;
                    }
                    if self.held_keys.remove(&key_id) {
                        board.set_key(idx as u32, false);
                        self.last_message = format!("Released {name}");
                    } else {
                        self.held_keys.insert(key_id);
                        board.set_key(idx as u32, true);
                        self.last_message = format!("Holding {name} (press {ch} again to release)");
                    }
                } else if let Some((key_id, name)) = tap_binding(ch) {
                    self.trigger_timed_key(key_id, TAP_HOLD_MS, board, sim_ms);
                    self.last_message = format!("Tapped {name}");
                }
            }
        }
    }
}

fn extract_cat_prefixes(cmd: &str) -> Vec<[u8; 2]> {
    let mut out = Vec::new();
    for part in cmd.split(';') {
        let b = part.trim().as_bytes();
        if b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1].is_ascii_alphabetic() {
            out.push([b[0].to_ascii_uppercase(), b[1].to_ascii_uppercase()]);
        }
    }
    out
}

fn cat_reply_matches(frame: &str, expected_prefixes: &[[u8; 2]]) -> bool {
    if frame == "?;" || expected_prefixes.is_empty() {
        return true;
    }
    let b = frame.as_bytes();
    if b.len() < 2 {
        return false;
    }
    let prefix = [b[0].to_ascii_uppercase(), b[1].to_ascii_uppercase()];
    expected_prefixes.contains(&prefix)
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

const fn key_from_id(id: usize) -> Option<KeyId> {
    match id {
        0 => Some(KeyId::Multi),
        1 => Some(KeyId::F),
        2 => Some(KeyId::A),
        3 => Some(KeyId::B),
        4 => Some(KeyId::Clar),
        5 => Some(KeyId::C),
        6 => Some(KeyId::Qmb),
        7 => Some(KeyId::MToA),
        8 => Some(KeyId::AToM),
        9 => Some(KeyId::Vm),
        10 => Some(KeyId::Ab),
        11 => Some(KeyId::Band),
        12 => Some(KeyId::Fast),
        13 => Some(KeyId::Power),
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

/// Status line telemetry displayed above/below the live terminal LCD.
pub struct UiStatus<'a> {
    /// Active VFO frequency in Hz.
    pub vfo_hz: u32,
    /// Human-readable mode label (`USB`, `LSB`, `CW`, etc.).
    pub mode_label: &'a str,
    /// `true` when transmitting.
    pub tx_active: bool,
    /// AF gain percentage (`0..=100`).
    pub af_pct: u8,
    /// Active RF source label (`HF Band`, `I/Q WAV`, `KiwiSDR`).
    pub rf_source: &'a str,
    /// Unix PTY path, if enabled.
    pub pty_path: Option<&'a str>,
    /// TCP CAT address string, if enabled.
    pub tcp_cat: Option<&'a str>,
    /// Real-time execution ratio (`100` = 1.0x wall clock).
    pub rt_pct: u32,
    /// `true` when Cranelift JIT is active.
    pub jit_active: bool,
    /// Total CAT `(rx, tx)` byte counters.
    pub cat_bytes: (u64, u64),
    /// Formatted list of latched front-panel keys (`"none"` or `"F, C"`).
    pub held_keys: &'a str,
    /// Latest operator feedback or CAT reply line.
    pub status_line: &'a str,
    /// Active interactive `CAT>` prompt text, when open.
    pub cat_prompt: Option<&'a str>,
    /// When `true`, expands the multi-line keybinding help overlay.
    pub show_help: bool,
}

/// Renders the FT-891 `160x48` 1-bpp page-major LCD framebuffer into a framed
/// Unicode half-block string (`160x24` full resolution when `wide` is `true`,
/// or `80x24` horizontally decimated when `wide` is `false`).
pub fn render_lcd_frame(fb: &[u8], status: &UiStatus<'_>, wide: bool) -> String {
    let cols = if wide { LCD_WIDTH } else { LCD_WIDTH / 2 };
    let mut out = String::with_capacity((cols + 12) * 32);

    let mhz = status.vfo_hz / 1_000_000;
    let khz = (status.vfo_hz % 1_000_000) / 1_000;
    let hz = status.vfo_hz % 1_000;
    let tx_tag = if status.tx_active { "TX" } else { "RX" };
    let jit_tag = if status.jit_active { "JIT" } else { "INT" };

    let _ = write!(
        out,
        "\x1b[HFT-891 Station Bridge | {mhz:>2}.{khz:03}.{hz:03} MHz | {mode} | {tx_tag} | AF {af:>3}% | {jit_tag} {rt:>3}% | RF: {rf}\x1b[K\r\n",
        mode = status.mode_label,
        af = status.af_pct,
        rt = status.rt_pct,
        rf = status.rf_source,
    );

    out.push('┌');
    for _ in 0..cols {
        out.push('─');
    }
    out.push_str("┐\x1b[K\r\n");

    for row_pair in 0..(LCD_HEIGHT / 2) {
        let y_top = row_pair * 2;
        let y_bot = y_top + 1;
        out.push('│');
        for cx in 0..cols {
            let top = if wide {
                lcd_pixel(fb, cx, y_top)
            } else {
                lcd_pixel(fb, cx * 2, y_top) || lcd_pixel(fb, cx * 2 + 1, y_top)
            };
            let bot = if wide {
                lcd_pixel(fb, cx, y_bot)
            } else {
                lcd_pixel(fb, cx * 2, y_bot) || lcd_pixel(fb, cx * 2 + 1, y_bot)
            };
            let ch = match (top, bot) {
                (false, false) => ' ',
                (true, false) => '▀',
                (false, true) => '▄',
                (true, true) => '█',
            };
            out.push(ch);
        }
        out.push_str("│\x1b[K\r\n");
    }

    out.push('└');
    for _ in 0..cols {
        out.push('─');
    }
    out.push_str("┘\x1b[K\r\n");

    let pty = status.pty_path.unwrap_or("off");
    let tcp = status.tcp_cat.unwrap_or("off");
    let _ = write!(
        out,
        "CAT PTY: {pty} | TCP: {tcp} | Bytes RX/TX: {}/{} | HELD: {}\x1b[K\r\n",
        status.cat_bytes.0, status.cat_bytes.1, status.held_keys
    );

    if status.show_help {
        out.push_str("TAP: f=[F] a=[A] b=[B] c=[C] l=[CLAR] m=[MULTI] q=[QMB] v=[V/M] x=[A/B] n=[BAND] k=[FAST] 7=[M->A] 8=[A->M]\x1b[K\r\n");
        out.push_str("HOLD-LATCH (chords): F/A/B/C/L/M  |  PRESETS: 1=hold[F] 350ms  2=menu[F] 1250ms  N=hold[BAND/MODE] 1200ms\x1b[K\r\n");
        out.push_str("DIALS: Left/Right or ,/. or [/] = VFO  Up/Down or -/= = MULTI  _/+ = RF/SQL  9/0 = AF  |  Space/p=PTT d/h=CW t=FC-50 s=Scope\x1b[K\r\n");
    } else {
        out.push_str("f/a/b/c/l/m/n/x/v/k/q=tap  F/A/B/C=hold  1/2=[F]350/1250ms  Arrows=VFO/MULTI  Space/p=PTT  s=Scope  :=CAT  ?=Help  Q/Esc=Quit\x1b[K\r\n");
    }

    if let Some(prompt) = status.cat_prompt {
        let _ = write!(out, "CAT> {prompt}_   (Enter send, Esc cancel)\x1b[K\x1b[J");
    } else {
        let _ = write!(out, "{}\x1b[K\x1b[J", status.status_line);
    }
    out
}

#[inline]
fn lcd_pixel(fb: &[u8], x: usize, y: usize) -> bool {
    let page = y / 8;
    let bit = y % 8;
    let idx = page * LCD_WIDTH + x;
    fb.get(idx).is_some_and(|&b| ((b >> bit) & 1) != 0)
}

/// Interactive cross-platform `crossterm` terminal UI managing alternate screen,
/// raw mode, cursor visibility, dynamic resize, and non-blocking key polling.
pub struct TerminalUi {
    active: bool,
    wide: bool,
    raw_enabled: bool,
}

impl TerminalUi {
    /// Initializes live terminal rendering if `enabled` and stdout is a TTY.
    pub fn init(enabled: bool) -> Self {
        if !enabled || !io::stdout().is_terminal() {
            return Self {
                active: false,
                wide: false,
                raw_enabled: false,
            };
        }

        let wide =
            crossterm::terminal::size().is_ok_and(|(cols, _)| usize::from(cols) >= LCD_WIDTH + 2);
        let raw_enabled = io::stdin().is_terminal() && enable_raw_mode().is_ok();

        let mut stdout = io::stdout().lock();
        let _ = queue!(stdout, EnterAlternateScreen, Hide);
        let _ = write!(stdout, "\x1b[2J\x1b[H");
        let _ = stdout.flush();

        Self {
            active: true,
            wide,
            raw_enabled,
        }
    }

    /// Returns `true` when interactive terminal UI is active.
    pub fn is_active(&self) -> bool {
        self.active
    }

    /// Draws the current LCD frame and status lines.
    pub fn draw(&mut self, fb: &[u8], status: &UiStatus<'_>) {
        if !self.active {
            return;
        }
        let frame = render_lcd_frame(fb, status, self.wide);
        let mut stdout = io::stdout().lock();
        let _ = stdout.write_all(frame.as_bytes());
        let _ = stdout.flush();
    }

    /// Polls any pending terminal input event without blocking.
    pub fn poll_key(&mut self) -> Option<RigKey> {
        if !self.active || !self.raw_enabled {
            return None;
        }
        while event::poll(Duration::ZERO).unwrap_or(false) {
            match event::read() {
                Ok(Event::Key(ev)) => {
                    if let Some(mapped) = map_crossterm_key(ev) {
                        return Some(mapped);
                    }
                }
                Ok(Event::Resize(cols, _)) => {
                    self.wide = usize::from(cols) >= LCD_WIDTH + 2;
                }
                Ok(_) => {}
                Err(_) => break,
            }
        }
        None
    }
}

impl Drop for TerminalUi {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let mut stdout = io::stdout().lock();
        let _ = queue!(stdout, Show, LeaveAlternateScreen);
        let _ = stdout.flush();
        if self.raw_enabled {
            let _ = disable_raw_mode();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ft891_sim_core::board::LCD_FB_SIZE;

    #[test]
    fn renders_half_block_pixels_from_page_major_framebuffer() {
        let mut fb = vec![0u8; LCD_FB_SIZE];
        // Column 0: bit 0 (y=0) set -> '▀'
        fb[0] = 0b0000_0001;
        // Column 1: bit 1 (y=1) set -> '▄'
        fb[1] = 0b0000_0010;
        // Column 2: bits 0 and 1 set -> '█'
        fb[2] = 0b0000_0011;

        let status = UiStatus {
            vfo_hz: 14_030_000,
            mode_label: "CW",
            tx_active: false,
            af_pct: 50,
            rf_source: "HF Band",
            pty_path: Some("/dev/ttys005"),
            tcp_cat: None,
            rt_pct: 100,
            jit_active: true,
            cat_bytes: (12, 34),
            held_keys: "F, C",
            status_line: "CAT: ID; -> ID0650;",
            cat_prompt: None,
            show_help: false,
        };
        let rendered = render_lcd_frame(&fb, &status, true);
        assert!(rendered.contains("14.030.000 MHz"));
        assert!(rendered.contains("│▀▄█ "));
        assert!(rendered.contains("HELD: F, C"));
        assert!(rendered.contains("CAT: ID; -> ID0650;"));
    }

    #[test]
    fn renders_cat_prompt_and_expanded_help_overlay() {
        let fb = vec![0u8; LCD_FB_SIZE];
        let status = UiStatus {
            vfo_hz: 7_074_000,
            mode_label: "USB",
            tx_active: false,
            af_pct: 60,
            rf_source: "HF Band",
            pty_path: None,
            tcp_cat: Some("127.0.0.1:4532"),
            rt_pct: 100,
            jit_active: true,
            cat_bytes: (0, 0),
            held_keys: "none",
            status_line: "Ready.",
            cat_prompt: Some("FA014074000"),
            show_help: true,
        };
        let rendered = render_lcd_frame(&fb, &status, false);
        assert!(rendered.contains("HOLD-LATCH (chords)"));
        assert!(rendered.contains("CAT> FA014074000_"));
    }

    #[test]
    fn maps_all_13_taps_timed_holds_and_latchable_chords() {
        let mut board = Board::new_boxed();
        let mut ctrl = RigInputController::new(140);

        // Tap [QMB] via lowercase 'q' (must NOT quit!) and verify 90 ms auto-release.
        ctrl.handle_key(RigKey::Char('q'), &mut board, 100);
        assert!(!ctrl.quit_requested());
        assert_ne!(board.key_mask & (1 << (KeyId::Qmb as u32)), 0);
        ctrl.tick(&mut board, 189, false);
        assert_ne!(board.key_mask & (1 << (KeyId::Qmb as u32)), 0);
        ctrl.tick(&mut board, 190, false);
        assert_eq!(board.key_mask & (1 << (KeyId::Qmb as u32)), 0);

        // Preset '2' holds [F] for 1250 ms.
        ctrl.handle_key(RigKey::Char('2'), &mut board, 200);
        assert_ne!(board.key_mask & (1 << (KeyId::F as u32)), 0);
        ctrl.tick(&mut board, 1_449, false);
        assert_ne!(board.key_mask & (1 << (KeyId::F as u32)), 0);
        ctrl.tick(&mut board, 1_450, false);
        assert_eq!(board.key_mask & (1 << (KeyId::F as u32)), 0);

        // Latch chord [F] + [C] via Shift keys and verify held_keys_label + release.
        ctrl.handle_key(RigKey::Char('F'), &mut board, 1_500);
        ctrl.handle_key(RigKey::Char('C'), &mut board, 1_500);
        assert_eq!(ctrl.held_keys_label(), "C, F");
        assert_ne!(board.key_mask & (1 << (KeyId::F as u32)), 0);
        assert_ne!(board.key_mask & (1 << (KeyId::C as u32)), 0);
        ctrl.tick(&mut board, 10_000, false);
        assert_ne!(board.key_mask & (1 << (KeyId::F as u32)), 0);
        ctrl.handle_key(RigKey::Char('F'), &mut board, 10_000);
        assert_eq!(board.key_mask & (1 << (KeyId::F as u32)), 0);
        assert_eq!(ctrl.held_keys_label(), "C");

        // Quit requires 'Q', Esc, or Ctrl+C.
        ctrl.handle_key(RigKey::Char('Q'), &mut board, 10_000);
        assert!(ctrl.quit_requested());
    }

    #[test]
    fn interactive_cat_prompt_submits_normalized_command_and_captures_reply() {
        let mut board = Board::new_boxed();
        let mut ctrl = RigInputController::new(140);

        assert_eq!(ctrl.handle_key(RigKey::Char(':'), &mut board, 500), None);
        assert_eq!(ctrl.cat_prompt(), Some(""));
        for ch in "IDx".chars() {
            assert_eq!(ctrl.handle_key(RigKey::Char(ch), &mut board, 500), None);
        }
        assert_eq!(ctrl.handle_key(RigKey::Backspace, &mut board, 500), None);
        assert_eq!(ctrl.cat_prompt(), Some("ID"));

        let submitted = ctrl.handle_key(RigKey::Enter, &mut board, 500);
        assert_eq!(submitted.as_deref(), Some("ID;"));
        assert_eq!(ctrl.cat_prompt(), None);

        ctrl.on_cat_tx_bytes(b"ID06");
        ctrl.on_cat_tx_bytes(b"50;");
        assert_eq!(ctrl.status_line(), "CAT: ID; -> ID0650;");
    }

    #[test]
    fn ignores_unrelated_peer_cat_replies_until_matching_opcode_arrives() {
        let mut board = Board::new_boxed();
        let mut ctrl = RigInputController::new(140);

        ctrl.handle_key(RigKey::Char(':'), &mut board, 1_000);
        for ch in "FA".chars() {
            ctrl.handle_key(RigKey::Char(ch), &mut board, 1_000);
        }
        assert_eq!(
            ctrl.handle_key(RigKey::Enter, &mut board, 1_000).as_deref(),
            Some("FA;")
        );

        // Concurrent PTY/TCP peer receives `ID0650;` first; local `FA;` must wait for `FA...;`.
        ctrl.on_cat_tx_bytes(b"ID0650;");
        assert_eq!(ctrl.status_line(), "CAT: FA; ...");

        ctrl.on_cat_tx_bytes(b"FA014250000;");
        assert_eq!(ctrl.status_line(), "CAT: FA; -> FA014250000;");

        // Backpressure rejection clears pending state cleanly.
        ctrl.handle_key(RigKey::Char(':'), &mut board, 1_100);
        for ch in "MD0".chars() {
            ctrl.handle_key(RigKey::Char(ch), &mut board, 1_100);
        }
        let cmd = ctrl.handle_key(RigKey::Enter, &mut board, 1_100).unwrap();
        ctrl.mark_cat_enqueue_failed(&cmd);
        assert_eq!(ctrl.status_line(), "CAT: MD0; -> (queue full; try again)");
    }

    #[test]
    fn deferred_cat_timeout_starts_only_after_forwarding() {
        let mut board = Board::new_boxed();
        let mut ctrl = RigInputController::new(140);

        ctrl.handle_key(RigKey::Char(':'), &mut board, 1_000);
        for ch in "FA".chars() {
            ctrl.handle_key(RigKey::Char(ch), &mut board, 1_000);
        }
        assert_eq!(
            ctrl.handle_key(RigKey::Enter, &mut board, 1_000).as_deref(),
            Some("FA;")
        );
        ctrl.mark_cat_deferred();
        assert_eq!(ctrl.status_line(), "CAT: FA; (queued) ...");

        // Even after > 600 ms deferred, the request does not expire or consume stale peer replies.
        ctrl.tick(&mut board, 2_500, true);
        ctrl.on_cat_tx_bytes(b"FA007074000;");
        assert_eq!(ctrl.status_line(), "CAT: FA; (queued) ...");

        // Once forwarded at 3_000 ms, timeout arms to 3_600 ms and reply capture activates.
        ctrl.tick(&mut board, 3_000, false);
        assert_eq!(ctrl.status_line(), "CAT: FA; ...");
        ctrl.tick(&mut board, 3_500, false);
        assert_eq!(ctrl.status_line(), "CAT: FA; ...");
        ctrl.on_cat_tx_bytes(b"FA014250000;");
        assert_eq!(ctrl.status_line(), "CAT: FA; -> FA014250000;");
    }

    #[test]
    fn maps_crossterm_events_and_ignores_key_releases() {
        let release = KeyEvent::new_with_kind(
            KeyCode::Char('f'),
            KeyModifiers::NONE,
            KeyEventKind::Release,
        );
        assert_eq!(map_crossterm_key(release), None);

        let ctrl_c = KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL);
        assert_eq!(map_crossterm_key(ctrl_c), Some(RigKey::CtrlC));

        let left = KeyEvent::new(KeyCode::Left, KeyModifiers::NONE);
        assert_eq!(map_crossterm_key(left), Some(RigKey::Left));
    }
}
