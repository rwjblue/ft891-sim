//! Interactive pixel-LCD terminal UI (`ft891-tui`) for the Yaesu FT-891 dual/tri-MCU simulator.
//!
//! Separates headless [`controller::TuiController`] state, input handling, and LCD/telemetry
//! formatting from the [`terminal`] event loop so every interaction can be unit-tested without
//! a TTY.

#![forbid(unsafe_code)]

pub mod cli;
pub mod controller;
pub mod lcd;
pub mod terminal;
pub mod wav;

pub use cli::{CliArgs, CliError};
pub use controller::{MeterControls, SimError, TuiController, TuiKey};
pub use lcd::{lcd_pixel, lcd_region_popcount, render_lcd_braille, render_lcd_halfblocks};
