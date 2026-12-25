//! Live Unicode half-block renderer for the FT-891 `160x48` monochrome LCD
//! plus non-blocking raw terminal keyboard controls.

use std::fmt::Write as _;
use std::io::{self, Write};

use ft891_sim_core::board::{LCD_HEIGHT, LCD_WIDTH};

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
}

/// Renders the FT-891 `160x48` 1-bpp page-major LCD framebuffer into a framed
/// Unicode half-block string (`160x24` full resolution when `wide` is `true`,
/// or `80x24` horizontally decimated when `wide` is `false`).
pub fn render_lcd_frame(fb: &[u8], status: &UiStatus<'_>, wide: bool) -> String {
    let cols = if wide { LCD_WIDTH } else { LCD_WIDTH / 2 };
    let mut out = String::with_capacity((cols + 8) * 28);

    let mhz = status.vfo_hz / 1_000_000;
    let khz = (status.vfo_hz % 1_000_000) / 1_000;
    let hz = status.vfo_hz % 1_000;
    let tx_tag = if status.tx_active { "TX" } else { "RX" };
    let jit_tag = if status.jit_active { "JIT" } else { "INT" };

    let _ = writeln!(
        out,
        "\x1b[HFT-891 Station Bridge | {mhz:>2}.{khz:03}.{hz:03} MHz | {mode} | {tx_tag} | AF {af:>3}% | {jit_tag} {rt:>3}% | RF: {rf}\x1b[K",
        mode = status.mode_label,
        af = status.af_pct,
        rt = status.rt_pct,
        rf = status.rf_source,
    );

    out.push('┌');
    for _ in 0..cols {
        out.push('─');
    }
    out.push_str("┐\x1b[K\n");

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
        out.push_str("│\x1b[K\n");
    }

    out.push('└');
    for _ in 0..cols {
        out.push('─');
    }
    out.push_str("┘\x1b[K\n");

    let pty = status.pty_path.unwrap_or("off");
    let tcp = status.tcp_cat.unwrap_or("off");
    let _ = writeln!(
        out,
        "CAT PTY: {pty} | TCP: {tcp} | Bytes RX/TX: {}/{}\x1b[K",
        status.cat_bytes.0, status.cat_bytes.1
    );
    let _ = write!(
        out,
        "Keys: [ / ] VFO  - / + MULTI  p PTT  m BAND/MODE  f [F]  s SCOPE  q Quit\x1b[K\x1b[J"
    );
    out
}

#[inline]
fn lcd_pixel(fb: &[u8], x: usize, y: usize) -> bool {
    let page = y / 8;
    let bit = y % 8;
    let idx = page * LCD_WIDTH + x;
    fb.get(idx).is_some_and(|&b| ((b >> bit) & 1) != 0)
}

/// Interactive terminal controller managing alternate screen, cursor visibility,
/// and non-blocking raw key reads (restored automatically on drop).
pub struct TerminalUi {
    active: bool,
    wide: bool,
    stdin_ready: bool,
    #[cfg(unix)]
    orig_termios: Option<libc::termios>,
    #[cfg(unix)]
    orig_stdin_flags: Option<libc::c_int>,
}

impl TerminalUi {
    /// Initializes live terminal rendering if `enabled` and stdout is a TTY.
    pub fn init(enabled: bool) -> Self {
        if !enabled || !is_stdout_tty() {
            return Self {
                active: false,
                wide: false,
                stdin_ready: false,
                #[cfg(unix)]
                orig_termios: None,
                #[cfg(unix)]
                orig_stdin_flags: None,
            };
        }

        let wide = terminal_columns().unwrap_or(100) >= LCD_WIDTH + 2;

        #[cfg(unix)]
        let (orig_termios, orig_stdin_flags) = enter_raw_stdin();
        #[cfg(unix)]
        let stdin_ready = orig_stdin_flags.is_some();
        #[cfg(not(unix))]
        let stdin_ready = false;

        let mut stdout = io::stdout().lock();
        let _ = write!(stdout, "\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H");
        let _ = stdout.flush();

        Self {
            active: true,
            wide,
            stdin_ready,
            #[cfg(unix)]
            orig_termios,
            #[cfg(unix)]
            orig_stdin_flags,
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

    /// Reads any single pending raw keypress byte without blocking.
    pub fn poll_key(&mut self) -> Option<u8> {
        if !self.active || !self.stdin_ready {
            return None;
        }
        #[cfg(unix)]
        {
            let mut b = 0u8;
            // SAFETY: non-blocking 1-byte read from STDIN_FILENO.
            let n = unsafe { libc::read(libc::STDIN_FILENO, (&raw mut b).cast(), 1) };
            if n == 1 { Some(b) } else { None }
        }
        #[cfg(not(unix))]
        {
            None
        }
    }
}

impl Drop for TerminalUi {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        #[cfg(unix)]
        {
            if let Some(term) = self.orig_termios.take() {
                // SAFETY: restoring original termios saved at startup.
                unsafe {
                    let _ = libc::tcsetattr(libc::STDIN_FILENO, libc::TCSANOW, &raw const term);
                }
            }
            if let Some(flags) = self.orig_stdin_flags.take() {
                // SAFETY: restoring original stdin fcntl flags.
                unsafe {
                    let _ = libc::fcntl(libc::STDIN_FILENO, libc::F_SETFL, flags);
                }
            }
        }
        let mut stdout = io::stdout().lock();
        let _ = write!(stdout, "\x1b[?25h\x1b[?1049l");
        let _ = stdout.flush();
    }
}

fn is_stdout_tty() -> bool {
    #[cfg(unix)]
    {
        // SAFETY: `isatty` is thread-safe and reads fd metadata only.
        unsafe { libc::isatty(libc::STDOUT_FILENO) == 1 }
    }
    #[cfg(not(unix))]
    {
        false
    }
}

fn terminal_columns() -> Option<usize> {
    #[cfg(unix)]
    {
        let mut ws: libc::winsize = unsafe { std::mem::zeroed() };
        // SAFETY: `ioctl(TIOCGWINSZ)` writes `libc::winsize`.
        let rc = unsafe { libc::ioctl(libc::STDOUT_FILENO, libc::TIOCGWINSZ, &mut ws) };
        if rc == 0 && ws.ws_col > 0 {
            Some(usize::from(ws.ws_col))
        } else {
            None
        }
    }
    #[cfg(not(unix))]
    {
        None
    }
}

#[cfg(unix)]
fn enter_raw_stdin() -> (Option<libc::termios>, Option<libc::c_int>) {
    // SAFETY: checking stdin TTY and saving original termios + flags.
    unsafe {
        if libc::isatty(libc::STDIN_FILENO) != 1 {
            return (None, None);
        }
        let mut orig: libc::termios = std::mem::zeroed();
        let saved_term = if libc::tcgetattr(libc::STDIN_FILENO, &raw mut orig) == 0 {
            let mut raw = orig;
            raw.c_lflag &= !(libc::ICANON | libc::ECHO);
            raw.c_cc[libc::VMIN] = 0;
            raw.c_cc[libc::VTIME] = 0;
            let _ = libc::tcsetattr(libc::STDIN_FILENO, libc::TCSANOW, &raw const raw);
            Some(orig)
        } else {
            None
        };
        let flags = libc::fcntl(libc::STDIN_FILENO, libc::F_GETFL);
        let saved_flags = if flags >= 0
            && libc::fcntl(libc::STDIN_FILENO, libc::F_SETFL, flags | libc::O_NONBLOCK) == 0
        {
            Some(flags)
        } else {
            None
        };
        (saved_term, saved_flags)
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
        };
        let rendered = render_lcd_frame(&fb, &status, true);
        assert!(rendered.contains("14.030.000 MHz"));
        assert!(rendered.contains("│▀▄█ "));
    }
}
