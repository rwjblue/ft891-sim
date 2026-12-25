//! Clean-room `#![no_std]` Rust simulator core for the Yaesu FT-891.
//!
//! Covers the dual `H8SX/1653` processors (`MAIN 01-10` and `PANEL 01-01`),
//! SPI Mode 3 FRAM, virtual DSP `02-05` responder, dual-MCU board peripherals,
//! and the optional Tri-MCU `TMS320C6746` VLIW DSP (`c674x` and `dsp_board`),
//! plus feature-gated execution observers (`observer`) and compact WASM caches
//! (`wasm-slim`).

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod board;
pub mod c674x;
pub mod dsp_audio;
pub mod dsp_board;
pub mod dsp_mock;
pub mod fram;
pub mod h8sx;
pub mod snapshot;

#[deprecated(
    since = "0.1.1",
    note = "ft891-sim is now standalone; this constant will be removed in 0.2.0"
)]
#[doc(hidden)]
pub const PORT_BASE_SHA: &str = "337e2ab780bf5fa505193418bd18efc3a0e7f0cf";

/// Allocates a fixed-size array directly on the heap without placing a
/// large temporary on the stack in debug builds.
#[inline]
pub(crate) fn alloc_array<T: Copy, const N: usize>(fill: T) -> alloc::boxed::Box<[T; N]> {
    let slice: alloc::boxed::Box<[T]> = alloc::vec![fill; N].into_boxed_slice();
    match slice.try_into() {
        Ok(arr) => arr,
        Err(_) => unreachable!("vec![fill; N] always has length N"),
    }
}

/// Allocates a fixed-size byte array directly on the heap without placing a
/// large temporary on the stack in debug builds.
#[inline]
pub(crate) fn alloc_byte_array<const N: usize>(fill: u8) -> alloc::boxed::Box<[u8; N]> {
    alloc_array(fill)
}
