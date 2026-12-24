//! Clean-room `#![no_std]` Rust simulator core for the Yaesu FT-891.
//!
//! Covers the dual `H8SX/1653` processors (`MAIN 01-10` and `PANEL 01-01`),
//! SPI Mode 3 FRAM, DSP `02-05` responder, optional `TMS320C6746` DSP core
//! and peripheral board, and feature-gated execution observers.

#![no_std]
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;

/// Upstream `ft-891-firmware-study` C99 parity baseline revision.
pub const PORT_BASE_SHA: &str = "e95127d25f6bb15cf39d452155be52cb738a5b1f";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn baseline_sha_is_populated() {
        assert_eq!(PORT_BASE_SHA.len(), 40);
    }
}
