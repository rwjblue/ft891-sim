//! Interactive `crossterm` terminal renderer and event loop for `ft891-tui`.

use std::io::{self, Write};
use std::time::{Duration, Instant};

use crossterm::cursor::{Hide, MoveTo, Show};
use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use crossterm::queue;
use crossterm::style::{
    Attribute, Color, Print, ResetColor, SetAttribute, SetBackgroundColor, SetForegroundColor,
};
use crossterm::terminal::{
    self, Clear, ClearType, EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode,
    enable_raw_mode,
};

use ft891_sim_session::SimSession;

use crate::controller::{LedBadge, SimError, TuiController, TuiKey};

const FRAME_BUDGET: Duration = Duration::from_millis(35);
const SIM_STEP_PER_FRAME_MS: u32 = 40;

/// Error returned by the interactive terminal runner.
#[derive(Debug)]
pub enum TerminalError {
    /// I/O error communicating with the terminal.
    Io(io::Error),
    /// Simulator fault or observer error during execution.
    Sim(SimError),
    /// Error returned by a per-frame host hook (e.g. incremental WAV capture).
    Hook(String),
}

impl std::fmt::Display for TerminalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(err) => write!(f, "terminal I/O error: {err}"),
            Self::Sim(err) => write!(f, "{err}"),
            Self::Hook(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for TerminalError {}

impl From<io::Error> for TerminalError {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}

impl From<SimError> for TerminalError {
    fn from(value: SimError) -> Self {
        Self::Sim(value)
    }
}

struct TerminalGuard;

impl TerminalGuard {
    fn enter() -> io::Result<Self> {
        enable_raw_mode()?;
        let mut stdout = io::stdout();
        if let Err(err) = queue!(stdout, EnterAlternateScreen, Hide).and_then(|()| stdout.flush()) {
            let _ = disable_raw_mode();
            return Err(err);
        }
        Ok(Self)
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let mut stdout = io::stdout();
        let _ = queue!(stdout, ResetColor, Show, LeaveAlternateScreen);
        let _ = stdout.flush();
        let _ = disable_raw_mode();
    }
}

/// Converts a `crossterm` [`KeyEvent`] into a [`TuiKey`], ignoring release events.
pub fn map_crossterm_key(ev: KeyEvent) -> Option<TuiKey> {
    if ev.kind == KeyEventKind::Release {
        return None;
    }
    if ev.modifiers.contains(KeyModifiers::CONTROL) && matches!(ev.code, KeyCode::Char('c' | 'C')) {
        return Some(TuiKey::CtrlC);
    }
    match ev.code {
        KeyCode::Left => Some(TuiKey::Left),
        KeyCode::Right => Some(TuiKey::Right),
        KeyCode::Up => Some(TuiKey::Up),
        KeyCode::Down => Some(TuiKey::Down),
        KeyCode::Enter => Some(TuiKey::Enter),
        KeyCode::Backspace => Some(TuiKey::Backspace),
        KeyCode::Esc => Some(TuiKey::Esc),
        KeyCode::Char(c) if !ev.modifiers.contains(KeyModifiers::CONTROL) => Some(TuiKey::Char(c)),
        _ => None,
    }
}

fn render_header_row<W: Write>(out: &mut W, ctrl: &TuiController, max_x: usize) -> io::Result<()> {
    let (header, badge) = ctrl.format_header();
    let header_clip = clip_str(&header, max_x);
    let header_chars = header_clip.chars().count();
    queue!(
        out,
        MoveTo(0, 0),
        SetAttribute(Attribute::Bold),
        Print(header_clip),
        ResetColor
    )?;
    if header_chars < max_x {
        let badge_clip = clip_str(badge.text(), max_x - header_chars);
        match badge {
            LedBadge::Tx => {
                queue!(
                    out,
                    SetAttribute(Attribute::Bold),
                    SetForegroundColor(Color::White),
                    SetBackgroundColor(Color::Red),
                    Print(badge_clip),
                    ResetColor
                )?;
            }
            LedBadge::Rx => {
                queue!(
                    out,
                    SetAttribute(Attribute::Bold),
                    SetForegroundColor(Color::Black),
                    SetBackgroundColor(Color::Green),
                    Print(badge_clip),
                    ResetColor
                )?;
            }
            LedBadge::Off => {
                queue!(out, Print(badge_clip))?;
            }
        }
    }
    Ok(())
}

fn render_lcd_panel<W: Write>(
    out: &mut W,
    ctrl: &TuiController,
    max_x: usize,
    max_y: usize,
) -> io::Result<usize> {
    let lcd_lines = ctrl.format_lcd_lines(max_x);
    let lcd_w = lcd_lines.first().map_or(80, |line| line.chars().count());
    let has_side_bezel = max_x >= lcd_w + 2;
    let mut row = 1usize;

    if row < max_y {
        let top_border = if has_side_bezel {
            format!("┌{}┐", "─".repeat(lcd_w))
        } else {
            "─".repeat(lcd_w.min(max_x))
        };
        queue!(
            out,
            MoveTo(0, row as u16),
            Print(clip_str(&top_border, max_x))
        )?;
        row += 1;
    }

    for line in &lcd_lines {
        if row >= max_y {
            break;
        }
        if has_side_bezel {
            queue!(
                out,
                MoveTo(0, row as u16),
                Print("│"),
                SetForegroundColor(Color::Black),
                SetBackgroundColor(Color::Cyan),
                Print(clip_str(line, max_x - 2)),
                ResetColor,
                MoveTo((1 + lcd_w) as u16, row as u16),
                Print("│")
            )?;
        } else {
            queue!(
                out,
                MoveTo(0, row as u16),
                SetForegroundColor(Color::Black),
                SetBackgroundColor(Color::Cyan),
                Print(clip_str(line, max_x)),
                ResetColor
            )?;
        }
        row += 1;
    }

    if row < max_y {
        let bot_border = if has_side_bezel {
            format!("└{}┘", "─".repeat(lcd_w))
        } else {
            "─".repeat(lcd_w.min(max_x))
        };
        queue!(
            out,
            MoveTo(0, row as u16),
            Print(clip_str(&bot_border, max_x))
        )?;
        row += 1;
    }

    Ok(row)
}

/// Renders one complete ANSI frame for `ctrl` into `out` clipped to `(cols, rows)`.
pub fn render_frame_to<W: Write>(
    out: &mut W,
    ctrl: &TuiController,
    cols: u16,
    rows: u16,
) -> io::Result<()> {
    let max_x = usize::from(cols);
    let max_y = usize::from(rows);
    if max_x == 0 || max_y == 0 {
        return Ok(());
    }

    queue!(out, Hide, MoveTo(0, 0), Clear(ClearType::All))?;
    render_header_row(out, ctrl, max_x)?;
    let mut row = render_lcd_panel(out, ctrl, max_x, max_y)?;

    // DSP + telemetry lines
    for dline in ctrl.format_dsp_lines() {
        if row >= max_y {
            break;
        }
        queue!(
            out,
            MoveTo(0, row as u16),
            SetForegroundColor(Color::Yellow),
            Print(clip_str(&dline, max_x)),
            ResetColor
        )?;
        row += 1;
    }

    // Key strip / help overlay
    for hline in ctrl.help_lines() {
        if row >= max_y {
            break;
        }
        queue!(out, MoveTo(0, row as u16), Print(clip_str(hline, max_x)))?;
        row += 1;
    }

    // Bottom status line or interactive CAT> prompt
    let prompt_row = row.min(max_y - 1);
    if let Some(cat_buf) = ctrl.cat_prompt.as_deref() {
        let prompt_line = format!("CAT> {cat_buf}");
        let clipped = clip_str(&prompt_line, max_x);
        let cursor_x = clipped.chars().count().min(max_x.saturating_sub(1));
        queue!(
            out,
            MoveTo(0, prompt_row as u16),
            Clear(ClearType::CurrentLine),
            Print(clipped),
            MoveTo(cursor_x as u16, prompt_row as u16),
            Show
        )?;
    } else {
        let msg_line = format!("> {}", ctrl.last_message);
        queue!(
            out,
            MoveTo(0, prompt_row as u16),
            Clear(ClearType::CurrentLine),
            Print(clip_str(&msg_line, max_x))
        )?;
    }

    Ok(())
}

/// Runs the interactive terminal event loop until `ctrl.quit_requested` becomes `true`.
pub fn run_terminal(ctrl: &mut TuiController) -> Result<(), TerminalError> {
    run_terminal_with_tick(ctrl, |_| Ok(()))
}

/// Runs the interactive terminal event loop, invoking `on_frame` after each simulation tick
/// so callers can stream captured DSP audio without unbounded memory growth.
pub fn run_terminal_with_tick<F>(
    ctrl: &mut TuiController,
    mut on_frame: F,
) -> Result<(), TerminalError>
where
    F: FnMut(&mut SimSession) -> Result<(), String>,
{
    let _guard = TerminalGuard::enter()?;
    let mut frame_buf = Vec::with_capacity(32 * 1024);

    while !ctrl.quit_requested {
        let frame_start = Instant::now();

        while event::poll(Duration::ZERO)? {
            if let Event::Key(key_ev) = event::read()? {
                if let Some(key) = map_crossterm_key(key_ev) {
                    let _ = ctrl.handle_key(key)?;
                }
            }
            if ctrl.quit_requested {
                break;
            }
        }
        if ctrl.quit_requested {
            on_frame(&mut ctrl.sim).map_err(TerminalError::Hook)?;
            break;
        }

        // Advance virtual radio 40 ms per ~25 FPS frame unless paused in the CAT prompt.
        if !ctrl.is_cat_prompt_open() {
            ctrl.step_ms(SIM_STEP_PER_FRAME_MS)?;
        }
        on_frame(&mut ctrl.sim).map_err(TerminalError::Hook)?;

        let (cols, rows) = terminal::size()?;
        frame_buf.clear();
        render_frame_to(&mut frame_buf, ctrl, cols, rows)?;
        let mut stdout = io::stdout().lock();
        stdout.write_all(&frame_buf)?;
        stdout.flush()?;

        let elapsed = frame_start.elapsed();
        if let Some(remaining) = FRAME_BUDGET.checked_sub(elapsed) {
            // Wake early if a keypress arrives before the next frame tick.
            let _ = event::poll(remaining)?;
        }
    }

    Ok(())
}

fn clip_str(s: &str, max_chars: usize) -> &str {
    if max_chars == 0 {
        return "";
    }
    match s.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => &s[..byte_idx],
        None => s,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ft891_sim_session::SimSession;

    #[test]
    fn maps_crossterm_keys_and_ignores_release() {
        let ctrl_c = KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL);
        assert_eq!(map_crossterm_key(ctrl_c), Some(TuiKey::CtrlC));

        let mut release = KeyEvent::new(KeyCode::Char('f'), KeyModifiers::NONE);
        release.kind = KeyEventKind::Release;
        assert_eq!(map_crossterm_key(release), None);

        let left = KeyEvent::new(KeyCode::Left, KeyModifiers::NONE);
        assert_eq!(map_crossterm_key(left), Some(TuiKey::Left));
    }

    #[test]
    fn renders_ansi_frame_headlessly_without_panicking() {
        let sim = SimSession::new();
        let mut ctrl = TuiController::new(sim, "TEST", None, false);
        let mut out = Vec::new();
        render_frame_to(&mut out, &ctrl, 170, 40).expect("render wide");
        let text = String::from_utf8(out).expect("utf8");
        assert!(text.contains("FT-891 VIRTUAL SIM [TEST]"));
        assert!(text.contains("┌"));
        assert!(text.contains("└"));

        // Narrow terminal + open CAT prompt
        ctrl.cat_prompt = Some("FA".to_string());
        let mut narrow = Vec::new();
        render_frame_to(&mut narrow, &ctrl, 60, 10).expect("render narrow");
        let narrow_text = String::from_utf8(narrow).expect("utf8");
        assert!(narrow_text.contains("CAT> FA"));
    }

    #[test]
    fn eighty_column_terminal_preserves_rightmost_braille_cell() {
        let mut sim = SimSession::new();
        // Light the rightmost LCD column (x = 159, y = 0 -> Braille dot 0x08 -> U+2808 '⠈').
        sim.board_mut().panel_mcu.ram[0x04f6 + 159] = 0x01;
        let ctrl = TuiController::new(sim, "TEST", None, false);

        let mut out = Vec::new();
        render_frame_to(&mut out, &ctrl, 80, 24).expect("render 80x24");
        let text = String::from_utf8(out).expect("utf8");
        // All 80 Braille cells (79 blanks + rightmost '⠈') must appear without side-bezel clipping.
        let expected_row = format!("{}\u{2808}", "\u{2800}".repeat(79));
        assert!(text.contains(&expected_row));
        assert!(!text.contains('│'));
    }
}
