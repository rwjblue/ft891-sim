//! Clean-room `#![no_std]` Rust simulator core for the Yaesu FT-891.
//!
//! Covers the dual `H8SX/1653` processors (`MAIN 01-10` and `PANEL 01-01`),
//! SPI Mode 3 FRAM, DSP `02-05` responder, dual-MCU board peripherals, and
//! feature-gated execution observers.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod board;
pub mod c674x;
pub mod dsp_board;
pub mod dsp_mock;
pub mod fram;
pub mod h8sx;

/// Upstream `ft-891-firmware-study` C99 parity baseline revision.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn baseline_sha_is_populated() {
        assert_eq!(PORT_BASE_SHA.len(), 40);
    }
}
