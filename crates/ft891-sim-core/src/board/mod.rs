//! Dual- and Tri-MCU virtual Yaesu FT-891 board (`MAIN 01-10` + `PANEL 01-01`,
//! with optional `TMS320C6746` DSP).
//!
//! Wires two `H8SX/1653` CPUs, 32 KiB Port F SPI Mode 3 FRAM, virtual DSP
//! `02-05` responder on `MAIN SCI2`, `MAIN SCI5 <-> PANEL SCI4` wire link,
//! virtual CAT on `MAIN SCI4`, virtual FC-50 tuner on `MAIN SCI6`, virtual
//! ATAS-120A motorized whip antenna, 1 ms TPU0/TPU3 tick interrupts, SCKCR
//! clock scaling & MSTPCR module-stop gating, H8SX WDT, instant virtual ADC
//! channels, front-panel keys/encoders/LEDs, PTT/CW/power pins, and PANEL's
//! 160x48 LCD framebuffer.
//!
//! Optionally attaches a full `TMS320C6746` [`DspBoard`] via
//! [`Board::attach_dsp`], [`Board::load_dsp_bin`], or [`Board::load_dsp_dat`]
//! for Tri-MCU execution with live `MAIN SCI2 <-> DSP UART0` byte streaming
//! and `DRST` reset control.
//!
//! Clean-room `#![no_std]` + `#![forbid(unsafe_code)]` board implementation.

#[cfg(test)]
mod tests;

use alloc::boxed::Box;

use crate::c674x::C674xStatus;
use crate::dsp_audio::{DspAudioEngine, RadioAudioParams, RfScopeSpectrum, virtual_hf_scope_adc};
use crate::dsp_board::{
    C674xAotHook, DSP_ADDR_ENTRY, DSP_CPU_HZ, DSP_L2_SIZE, DSP_MAX_GUARD_PCS, DspBoard,
};
use crate::dsp_mock::DspMock;
use crate::fram::{FRAM_PIN_CS, FRAM_PIN_MISO, FRAM_PIN_SCK, Fram};
#[cfg(feature = "observer")]
use crate::fram::{FramObsContext, FramObsEvent};
use crate::h8sx::{ADDR_MASK, FastSliceBus, H8sxBus, H8sxCpu, H8sxSlowBus, H8sxStatus};
#[cfg(feature = "observer")]
use crate::h8sx::{H8sxObserver, ObsSink};

/// Per-MCU H8SX/1653 flash size in bytes (384 KiB).
pub const FLASH_SIZE: usize = 393_216;
/// On-chip RAM base address (`0xff2000..=0xffbfff`).
pub const RAM_BASE: u32 = 0x00ff_2000;
/// On-chip RAM size in bytes (40 KiB).
pub const RAM_SIZE: usize = 40_960;
/// Default instructions per slice (16 slices/ms at ~2 clocks/insn).
pub const SLICE_INSNS: u32 = 691;
/// Extended I/O register window base (`0xffe000..=0xffefff`).
pub const IO_EXT_BASE: u32 = 0x00ff_e000;
/// Extended I/O register window size (4 KiB).
pub const IO_EXT_SIZE: usize = 4_096;
/// Primary I/O register window base (`0xfff000..=0xffffff`).
pub const IO_BASE: u32 = 0x00ff_f000;
/// Primary I/O register window size (4 KiB).
pub const IO_SIZE: usize = 4_096;

/// PANEL monochrome LCD width in pixels.
pub const LCD_WIDTH: usize = 160;
/// PANEL monochrome LCD height in pixels.
pub const LCD_HEIGHT: usize = 48;
/// PANEL LCD framebuffer start address (`0xff24f6..=0xff28b5`).
pub const LCD_FB_ADDR: u32 = 0x00ff_24f6;
/// PANEL LCD framebuffer size in bytes (6 pages x 160 columns, LSB top).
pub const LCD_FB_SIZE: usize = 960;

/// Per-SCI TX/RX FIFO capacity in bytes.
pub const SCI_FIFO_SIZE: usize = 512;
/// Host-side CAT RX ring capacity in bytes.
pub const CAT_FIFO_SIZE: usize = 512;
/// Virtual FC-50 TX FIFO capacity in bytes.
pub const FC50_FIFO_SIZE: usize = 32;
/// Virtual FC-50 frequency memory bucket capacity.
pub const FC50_MEM_SLOTS: usize = 32;

/// Maximum virtual ATAS-120A whip extension in micrometers (500 mm).
pub const ATAS_POS_MAX_UM: i32 = 500_000;
/// Nominal virtual ATAS-120A motor speed in micrometers per millisecond.
pub const ATAS_SPEED_UM_MS: i32 = 13;
/// ATAS motor stopped state.
pub const ATAS_MOTOR_STOP: u8 = 0;
/// ATAS motor extending (up) state.
pub const ATAS_MOTOR_UP: u8 = 1;
/// ATAS motor retracting (down) state.
pub const ATAS_MOTOR_DOWN: u8 = 2;

/// Total number of front-panel and power keys.
pub const KEY_COUNT: u32 = 14;

// H8SX/1653 I/O register addresses
const IO_SCKCR_HI: u32 = 0x00ff_fdc4;
const IO_SCKCR_LO: u32 = 0x00ff_fdc5;
const IO_MSTPCRA_HI: u32 = 0x00ff_fdc8;
const IO_MSTPCRA_LO: u32 = 0x00ff_fdc9;
const IO_MSTPCRB_HI: u32 = 0x00ff_fdca;
const IO_MSTPCRC_HI: u32 = 0x00ff_fdcc;
const IO_INTCR: u32 = 0x00ff_ff32;
const IO_PORT1: u32 = 0x00ff_ff40;
const IO_PORT2: u32 = 0x00ff_ff41;
const IO_PORTA: u32 = 0x00ff_ff49;
const IO_PORTB: u32 = 0x00ff_ff4a;
const IO_PORTF: u32 = 0x00ff_ff4e;
const IO_PFDR: u32 = 0x00ff_ff5e;
const IO_PORTI: u32 = 0x00ff_fba1;
const IO_PIDR: u32 = 0x00ff_fba5;
const IO_ADDRA: u32 = 0x00ff_ff90;
const IO_ADCSR: u32 = 0x00ff_ffa0;
const IO_WDT_WRITE: u32 = 0x00ff_ffa4;
const IO_WDT_TCSR: u32 = 0x00ff_ffa4;
const IO_WDT_TCNT: u32 = 0x00ff_ffa5;
const IO_WDT_RSTCSR: u32 = 0x00ff_ffa6;
const IO_WDT_RSTCSR_R: u32 = 0x00ff_ffa7;
const IO_TSTR: u32 = 0x00ff_ffbc;
const IO_TIER_0: u32 = 0x00ff_ffc4;
const IO_TPU_TCNT_1: u32 = 0x00ff_ffd6;
const IO_TPU_TCNT_2: u32 = 0x00ff_ffe6;
const IO_TIER_3: u32 = 0x00ff_fff4;

// Module stop control register bit masks
const MSTPA_HI_TMR23: u8 = 0x02;
const MSTPA_HI_TMR01: u8 = 0x01;
const MSTPA_LO_DAC: u8 = 0x20;
const MSTPA_LO_ADC: u8 = 0x08;
const MSTPA_LO_TPU: u8 = 0x01;
const MSTPB_HI_SCI4: u8 = 0x10;
const MSTPB_HI_SCI2: u8 = 0x04;
const MSTPC_HI_SCI5: u8 = 0x80;
const MSTPC_HI_SCI6: u8 = 0x40;
const MSTPC_HI_TMR45: u8 = 0x20;
const MSTPC_HI_TMR67: u8 = 0x10;

const IO_PANEL_ENC3: u32 = 0x00ff_fb26;
const IO_PANEL_P2: u32 = 0x00ff_fba2;
const IO_PANEL_KEYS0: u32 = 0x00ff_fba3;
const IO_PANEL_LEDS: u32 = 0x00ff_fba6;

// Interrupt vectors & IPR offsets (relative to 0xfff000)
const VEC_TGI0A: u8 = 88;
const VEC_TGI3A: u8 = 101;
const VEC_ERI2: u8 = 152;
const VEC_RXI2: u8 = 153;
const VEC_TXI2: u8 = 154;
const VEC_ERI4: u8 = 160;
const VEC_RXI4: u8 = 161;
const VEC_TXI4: u8 = 162;
const VEC_RXI5: u8 = 220;
const VEC_TXI5: u8 = 221;
const VEC_ERI5: u8 = 222;
const VEC_RXI6: u8 = 224;
const VEC_TXI6: u8 = 225;
const VEC_ERI6: u8 = 226;

const IPR_OFF_TPU0: u16 = 0x0d4b;
const IPR_OFF_TPU3: u16 = 0x0d4c;
const IPR_OFF_SCI2: u16 = 0x0d56;
const IPR_OFF_SCI4: u16 = 0x0d57;
const IPR_OFF_SCI5: u16 = 0x0d61;
const IPR_OFF_SCI6: u16 = 0x0d62;

// SCI register offsets from base
const SCI_SMR: u32 = 0;
const SCI_BRR: u32 = 1;
const SCI_SCR: u32 = 2;
const SCI_TDR: u32 = 3;
const SCI_SSR: u32 = 4;
const SCI_RDR: u32 = 5;
const SCI_SCMR: u32 = 6;

const SCI_SCR_TIE: u8 = 0x80;
const SCI_SCR_RIE: u8 = 0x40;
const SCI_SCR_TE: u8 = 0x20;
const SCI_SCR_RE: u8 = 0x10;

const SCI_SSR_TDRE: u8 = 0x80;
const SCI_SSR_RDRF: u8 = 0x40;
const SCI_SSR_TEND: u8 = 0x04;

const IRQ_UNMASK_RETRY_STEPS: u32 = 8;

/// Front-panel key IDs matching `PANEL 01-01` / `MAIN 01-10` key matrix (`0..=13`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[repr(u32)]
pub enum KeyId {
    /// MULTI knob push (`0xfffba3` bit 0).
    Multi = 0,
    /// `[F]` (`0xfffba3` bit 1).
    F = 1,
    /// `[A]` (`0xfffba3` bit 2).
    A = 2,
    /// `[B]` (`0xfffba3` bit 3).
    B = 3,
    /// `[CLAR]` (`0xfffba3` bit 4).
    Clar = 4,
    /// `[C]` (`0xfffba3` bit 5).
    C = 5,
    /// `[QMB]` (`0xfffba3` bit 6).
    Qmb = 6,
    /// `[M->A]` (`0xfffba3` bit 7).
    MToA = 7,
    /// `[A->M]` (PANEL `io_portf` bit 0).
    AToM = 8,
    /// `[V/M]` (PANEL `io_portf` bit 1).
    Vm = 9,
    /// `[A/B]` (PANEL `io_portf` bit 2).
    Ab = 10,
    /// `[BAND/MODE]` (PANEL `io_portf` bit 3).
    Band = 11,
    /// `[FAST]` (PANEL `io_portf` bit 4).
    Fast = 12,
    /// `[PWR/LOCK]` (MAIN `io_port1` bit 3).
    Power = 13,
}

impl KeyId {
    /// Converts a raw numeric key ID (`0..=13`) into a [`KeyId`].
    #[must_use]
    pub const fn from_u32(id: u32) -> Option<Self> {
        match id {
            0 => Some(Self::Multi),
            1 => Some(Self::F),
            2 => Some(Self::A),
            3 => Some(Self::B),
            4 => Some(Self::Clar),
            5 => Some(Self::C),
            6 => Some(Self::Qmb),
            7 => Some(Self::MToA),
            8 => Some(Self::AToM),
            9 => Some(Self::Vm),
            10 => Some(Self::Ab),
            11 => Some(Self::Band),
            12 => Some(Self::Fast),
            13 => Some(Self::Power),
            _ => None,
        }
    }
}

/// Fault returned by [`Board::step_ms`] when an emulated MCU stops abnormally.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum BoardFault {
    /// Either `MAIN` or `PANEL` H8SX CPU entered a fault status (unimplemented opcode, bus, or WDT).
    CpuFault {
        /// `MAIN` CPU status at the fault point.
        main_status: H8sxStatus,
        /// `PANEL` CPU status at the fault point.
        panel_status: H8sxStatus,
    },
    /// The attached Tri-MCU `TMS320C6746` DSP core entered a fail-closed fault status.
    DspFault {
        /// DSP CPU status at the fault point.
        status: C674xStatus,
    },
}

/// H8SX/1653 peripheral clock (`Pφ`) on the FT-891 MAIN board (`11.0592 MHz * 4 / 2`).
///
/// With asynchronous `SMR.CKS = 0` (`n = 0`), `BRR = 0x8e`, `0x47`, `0x23`, and `0x11`
/// produce 4834 (4800), 9600, 19200, and 38400 bps respectively.
pub const SCI_P_PHI_HZ: u64 = 22_118_400;

/// Virtual H8SX SCI UART channel (`SMR`/`BRR`/`SCR`/`TDR`/`SSR`/`RDR`/`SCMR`).
#[derive(Clone, Debug)]
pub struct Sci {
    /// Base MMIO address of the 7-byte SCI block.
    pub base_addr: u32,
    /// Receive error interrupt vector.
    pub vec_eri: u8,
    /// Receive data full interrupt vector.
    pub vec_rxi: u8,
    /// Transmit data empty interrupt vector.
    pub vec_txi: u8,
    /// Bit shift (`0` or `4`) within the MCU `IPR` byte.
    pub ipr_shift: u8,
    /// Byte offset of the `IPR` register within `mcu.io[0..4096]`.
    pub ipr_offset: u16,

    /// Serial Mode Register.
    pub smr: u8,
    /// Bit Rate Register.
    pub brr: u8,
    /// Serial Control Register.
    pub scr: u8,
    /// Transmit Data Register.
    pub tdr: u8,
    /// Serial Status Register.
    pub ssr: u8,
    /// Receive Data Register.
    pub rdr: u8,
    /// Smart Card Mode Register.
    pub scmr: u8,
    /// `true` once `TDR` was written; allows software to clear `TDRE`.
    pub tdr_written: bool,
    /// `true` while shift-out is pending before `TDRE` returns to 1.
    pub tx_busy: bool,
    /// Latched outgoing byte held in the TX shift register while `baud_accurate && tx_busy`.
    pub tx_shift: u8,

    /// RX FIFO ring buffer.
    pub rx_fifo: [u8; SCI_FIFO_SIZE],
    /// RX FIFO read index.
    pub rx_head: u16,
    /// RX FIFO write index.
    pub rx_tail: u16,
    /// Number of bytes buffered in `rx_fifo`.
    pub rx_count: u16,

    /// TX FIFO ring buffer.
    pub tx_fifo: [u8; SCI_FIFO_SIZE],
    /// TX FIFO read index.
    pub tx_head: u16,
    /// TX FIFO write index.
    pub tx_tail: u16,
    /// Number of bytes buffered in `tx_fifo`.
    pub tx_count: u16,

    /// Cumulative bytes transmitted.
    pub tx_total: u32,
    /// Cumulative bytes received into `RDR`.
    pub rx_total: u32,
    /// When `true`, pace `RX` (`rx_fifo -> RDR`) and `TX` (`tx_busy -> TDRE`)
    /// using the programmed `SMR`/`BRR` baud rate and frame width (`SCI_P_PHI_HZ`).
    /// Default `false` advances one byte per simulation slice (~16 bytes/ms).
    pub baud_accurate: bool,
    /// Accumulated `Pφ` numerator ticks toward the next RX byte delivery.
    pub rx_baud_acc: u64,
    /// Accumulated `Pφ` numerator ticks toward completing the active TX byte.
    pub tx_baud_acc: u64,
}

impl Sci {
    const fn zeroed() -> Self {
        Self {
            base_addr: 0,
            vec_eri: 0,
            vec_rxi: 0,
            vec_txi: 0,
            ipr_shift: 0,
            ipr_offset: 0,
            smr: 0,
            brr: 0,
            scr: 0,
            tdr: 0,
            ssr: 0,
            rdr: 0,
            scmr: 0,
            tdr_written: false,
            tx_busy: false,
            tx_shift: 0,
            rx_fifo: [0; SCI_FIFO_SIZE],
            rx_head: 0,
            rx_tail: 0,
            rx_count: 0,
            tx_fifo: [0; SCI_FIFO_SIZE],
            tx_head: 0,
            tx_tail: 0,
            tx_count: 0,
            tx_total: 0,
            rx_total: 0,
            baud_accurate: false,
            rx_baud_acc: 0,
            tx_baud_acc: 0,
        }
    }

    #[allow(clippy::similar_names)]
    fn init(
        &mut self,
        base_addr: u32,
        vec_eri: u8,
        vec_rxi: u8,
        vec_txi: u8,
        ipr_offset: u16,
        ipr_shift: u8,
    ) {
        self.base_addr = base_addr;
        self.vec_eri = vec_eri;
        self.vec_rxi = vec_rxi;
        self.vec_txi = vec_txi;
        self.ipr_offset = ipr_offset;
        self.ipr_shift = ipr_shift;
        self.smr = 0;
        self.brr = 0;
        self.scr = 0;
        self.tdr = 0xff;
        self.ssr = SCI_SSR_TDRE | SCI_SSR_TEND;
        self.rdr = 0;
        self.scmr = 0xf2;
        self.tdr_written = false;
        self.tx_busy = false;
        self.tx_shift = 0;
        self.rx_fifo.fill(0);
        self.rx_head = 0;
        self.rx_tail = 0;
        self.rx_count = 0;
        self.tx_fifo.fill(0);
        self.tx_head = 0;
        self.tx_tail = 0;
        self.tx_count = 0;
        self.tx_total = 0;
        self.rx_total = 0;
        self.rx_baud_acc = 0;
        self.tx_baud_acc = 0;
    }

    fn reset(&mut self) {
        let base = self.base_addr;
        let ve = self.vec_eri;
        let vr = self.vec_rxi;
        let vt = self.vec_txi;
        let ioff = self.ipr_offset;
        let ishift = self.ipr_shift;
        self.init(base, ve, vr, vt, ioff, ishift);
    }

    /// Push one incoming byte into the SCI RX FIFO; returns `false` if full.
    pub fn push_rx(&mut self, b: u8) -> bool {
        if usize::from(self.rx_count) >= SCI_FIFO_SIZE {
            return false;
        }
        self.rx_fifo[usize::from(self.rx_tail)] = b;
        self.rx_tail = ((usize::from(self.rx_tail) + 1) % SCI_FIFO_SIZE) as u16;
        self.rx_count += 1;
        true
    }

    /// Pop one byte from the SCI RX FIFO (used by host-side custom head bridges).
    pub fn pop_rx(&mut self) -> Option<u8> {
        if self.rx_count == 0 {
            return None;
        }
        let b = self.rx_fifo[usize::from(self.rx_head)];
        self.rx_head = ((usize::from(self.rx_head) + 1) % SCI_FIFO_SIZE) as u16;
        self.rx_count -= 1;
        Some(b)
    }

    /// Pop one outgoing byte from the SCI TX FIFO.
    pub fn pop_tx(&mut self) -> Option<u8> {
        if self.tx_count == 0 {
            return None;
        }
        let b = self.tx_fifo[usize::from(self.tx_head)];
        self.tx_head = ((usize::from(self.tx_head) + 1) % SCI_FIFO_SIZE) as u16;
        self.tx_count -= 1;
        Some(b)
    }

    /// Push one outgoing byte into the SCI TX FIFO (without touching `tx_total`).
    pub fn push_tx_raw(&mut self, b: u8) -> bool {
        if usize::from(self.tx_count) >= SCI_FIFO_SIZE {
            return false;
        }
        self.tx_fifo[usize::from(self.tx_tail)] = b;
        self.tx_tail = ((usize::from(self.tx_tail) + 1) % SCI_FIFO_SIZE) as u16;
        self.tx_count += 1;
        true
    }

    fn push_tx(&mut self, b: u8) {
        if usize::from(self.tx_count) >= SCI_FIFO_SIZE {
            return;
        }
        self.tx_fifo[usize::from(self.tx_tail)] = b;
        self.tx_tail = ((usize::from(self.tx_tail) + 1) % SCI_FIFO_SIZE) as u16;
        self.tx_count += 1;
        self.tx_total = self.tx_total.wrapping_add(1);
    }

    fn read(&self, off: u32) -> u8 {
        match off {
            SCI_SMR => self.smr,
            SCI_BRR => self.brr,
            SCI_SCR => self.scr,
            SCI_TDR => self.tdr,
            SCI_SSR => self.ssr,
            SCI_RDR => self.rdr,
            SCI_SCMR => self.scmr,
            _ => 0,
        }
    }

    fn write(&mut self, off: u32, val: u8) {
        match off {
            SCI_SMR => self.smr = val,
            SCI_BRR => self.brr = val,
            SCI_SCR => {
                self.scr = val;
                if (val & SCI_SCR_TE) == 0 {
                    self.ssr |= SCI_SSR_TDRE | SCI_SSR_TEND;
                    self.tdr_written = false;
                    self.tx_busy = false;
                    self.tx_baud_acc = 0;
                }
                if (val & SCI_SCR_RE) == 0 {
                    self.rx_baud_acc = 0;
                }
            }
            SCI_TDR => {
                self.tdr = val;
                self.tdr_written = true;
            }
            SCI_SSR => {
                if (val & SCI_SSR_TDRE) == 0 && self.tdr_written {
                    self.tdr_written = false;
                    self.ssr &= !(SCI_SSR_TDRE | SCI_SSR_TEND);
                    self.tx_busy = true;
                    if (self.scr & SCI_SCR_TE) != 0 {
                        if self.baud_accurate {
                            self.tx_shift = self.tdr;
                        } else {
                            self.push_tx(self.tdr);
                        }
                    }
                }
                if (val & SCI_SSR_RDRF) == 0 {
                    self.ssr &= !SCI_SSR_RDRF;
                }
                self.ssr &= val | 0xc7;
            }
            SCI_SCMR => self.scmr = val,
            _ => {}
        }
    }

    /// Asynchronous wire frame width in bits from `SMR` (`start + data + parity + stop`).
    #[must_use]
    pub const fn frame_bits(&self) -> u64 {
        let data = if (self.smr & 0x40) != 0 { 7 } else { 8 };
        let parity = if (self.smr & 0x20) != 0 { 1 } else { 0 };
        let stop = if (self.smr & 0x08) != 0 { 2 } else { 1 };
        1 + data + parity + stop
    }

    /// Effective asynchronous bit rate in bits per second from `SMR.CKS` and `BRR`.
    #[must_use]
    pub const fn baud_rate_bps(&self) -> u32 {
        let cks = (self.smr & 0x03) as u32;
        let div = (32u64 << (2 * cks)) * (self.brr as u64 + 1);
        (SCI_P_PHI_HZ / div) as u32
    }

    const fn byte_period_ticks(&self, slices_per_ms: u32) -> u64 {
        let cks = (self.smr & 0x03) as u32;
        let cycles_per_byte = self.frame_bits() * (32u64 << (2 * cks)) * (self.brr as u64 + 1);
        let slices_per_sec = (if slices_per_ms == 0 {
            1u64
        } else {
            slices_per_ms as u64
        }) * 1_000;
        cycles_per_byte * slices_per_sec
    }

    fn advance_hw(&mut self, slices_per_ms: u32) {
        if !self.baud_accurate {
            if self.tx_busy {
                self.tx_busy = false;
                self.ssr |= SCI_SSR_TDRE | SCI_SSR_TEND;
            }
            if (self.scr & SCI_SCR_RE) != 0 && (self.ssr & SCI_SSR_RDRF) == 0 && self.rx_count > 0 {
                self.rdr = self.rx_fifo[usize::from(self.rx_head)];
                self.rx_head = ((usize::from(self.rx_head) + 1) % SCI_FIFO_SIZE) as u16;
                self.rx_count -= 1;
                self.rx_total = self.rx_total.wrapping_add(1);
                self.ssr |= SCI_SSR_RDRF;
            }
            return;
        }

        let threshold = self.byte_period_ticks(slices_per_ms);
        if self.tx_busy {
            self.tx_baud_acc = self.tx_baud_acc.saturating_add(SCI_P_PHI_HZ);
            if self.tx_baud_acc >= threshold {
                self.tx_baud_acc = (self.tx_baud_acc - threshold).min(threshold);
                self.tx_busy = false;
                self.ssr |= SCI_SSR_TDRE | SCI_SSR_TEND;
                if (self.scr & SCI_SCR_TE) != 0 {
                    self.push_tx(self.tx_shift);
                }
            }
        } else {
            self.tx_baud_acc = 0;
        }

        if (self.scr & SCI_SCR_RE) != 0 && self.rx_count > 0 {
            self.rx_baud_acc = self.rx_baud_acc.saturating_add(SCI_P_PHI_HZ);
            if (self.ssr & SCI_SSR_RDRF) == 0 {
                if self.rx_baud_acc >= threshold {
                    self.rx_baud_acc = (self.rx_baud_acc - threshold).min(threshold);
                    self.rdr = self.rx_fifo[usize::from(self.rx_head)];
                    self.rx_head = ((usize::from(self.rx_head) + 1) % SCI_FIFO_SIZE) as u16;
                    self.rx_count -= 1;
                    self.rx_total = self.rx_total.wrapping_add(1);
                    self.ssr |= SCI_SSR_RDRF;
                }
            } else {
                self.rx_baud_acc = self.rx_baud_acc.min(threshold);
            }
        } else {
            self.rx_baud_acc = 0;
        }
    }
}

/// Per-MCU H8SX/1653 Watchdog Timer (`0xffffa4..=0xffffa7`).
#[derive(Clone, Debug, Default)]
pub struct Wdt {
    /// Bit 5 (`0x20`) = `TME` (timer enable).
    pub tcsr: u8,
    /// Counter written via `0x5axx` password.
    pub tcnt: u8,
    /// Reset control/status register.
    pub rstcsr: u8,
    /// Number of `0x5axx` `TCNT` reload writes.
    pub kick_count: u32,
    /// Elapsed ms while `TME=1` since last kick/enable.
    pub ms_since_kick: u32,
    /// Peak `ms_since_kick` observed while `TME=1`.
    pub max_gap_ms: u32,
    /// Number of WDT overflows triggered.
    pub overflow_count: u32,
    /// Instruction counter at start of current slice.
    pub slice_start: u64,
    /// Budgeted instructions for current slice.
    pub slice_insns: u32,
    /// Fifths of `Pphi` clock allocated to current slice.
    pub slice_units: u32,
    /// Units already charged during current slice.
    pub charged: u32,
    /// Fractional `TCNT` tick accumulator, in fifths of a clock.
    pub phase: u32,
    /// `0` = hardware `TCSR.CKS` timing; `> 0` = test deadline override in ms.
    pub timeout_ms: u32,
}

impl Wdt {
    const fn zeroed() -> Self {
        Self {
            tcsr: 0,
            tcnt: 0,
            rstcsr: 0,
            kick_count: 0,
            ms_since_kick: 0,
            max_gap_ms: 0,
            overflow_count: 0,
            slice_start: 0,
            slice_insns: 0,
            slice_units: 0,
            charged: 0,
            phase: 0,
            timeout_ms: 0,
        }
    }

    fn reset_runtime(&mut self) {
        let timeout = self.timeout_ms;
        *self = Self::zeroed();
        self.timeout_ms = timeout;
    }
}

/// Virtual FC-50 external antenna tuner on `MAIN SCI6` (`0xfff610..=0xfff616`).
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Debug)]
pub struct Fc50 {
    /// `true` = FC-50 present (clears `MAIN IO_PORTI` bit 2).
    pub attached: bool,
    /// `true` = WAIT/tune in progress between `0xa0` and `0xa1`.
    pub wait_active: bool,
    /// Accumulated bytes in current 3-byte frame.
    pub rx_len: u8,
    /// Last completed command opcode (`0xe0`/`0xf0`..`0xf5`).
    pub last_cmd: u8,
    /// Incoming 3-byte command buffer.
    pub rx_buf: [u8; 3],
    /// `true` = power-on `0xa1` ready byte queued after `SCI6 RE`.
    pub announced: bool,
    /// `true` = relays bypassed (`0xf1`), raw antenna SWR exposed.
    pub bypassed: bool,
    /// `true` = current frequency matched by LC relays.
    pub matched: bool,
    /// `true` = `0xf2` full relay tune cycle in progress.
    pub tuning: bool,
    /// Raw untuned antenna VSWR * 10 (`0` = passthrough to manual ADC).
    pub antenna_swr10: u8,
    /// Post-tune matched VSWR * 10 (default `11` = `1.1:1`).
    pub matched_swr10: u8,
    /// Current effective VSWR * 10 (`0` when `antenna_swr10 == 0`).
    pub swr10: u8,
    /// Number of populated frequency buckets in `mem_keys`.
    pub mem_count: u8,
    /// Circular write index into `mem_keys`.
    pub mem_write_idx: u8,
    /// Delay in ms between `0xa0` and `0xa1` for recall (`0xf0`/`0xf4`/`0xf5`).
    pub wait_ms: u32,
    /// Delay in ms between `0xa0` and `0xa1` for full `0xf2` relay tune.
    pub tune_ms: u32,
    /// Remaining ms before queuing `0xa1`.
    pub pending_done_ms: u32,
    /// Total completed 3-byte FC-50 commands received.
    pub cmd_count: u32,
    /// Total completed `0xf2` full relay tune cycles.
    pub tune_count: u32,
    /// Last `(rx_buf[1] << 8) | rx_buf[2]` BCD key.
    pub cur_freq_key: u16,
    /// 32-slot frequency memory keys.
    pub mem_keys: [u16; FC50_MEM_SLOTS],
    /// Outgoing byte ring toward `MAIN SCI6`.
    pub tx_fifo: [u8; FC50_FIFO_SIZE],
    /// TX ring read index.
    pub tx_head: u16,
    /// TX ring write index.
    pub tx_tail: u16,
    /// Buffered outgoing bytes.
    pub tx_count: u16,
}

impl Fc50 {
    const fn zeroed() -> Self {
        Self {
            attached: false,
            wait_active: false,
            rx_len: 0,
            last_cmd: 0,
            rx_buf: [0; 3],
            announced: false,
            bypassed: false,
            matched: false,
            tuning: false,
            antenna_swr10: 0,
            matched_swr10: 0,
            swr10: 0,
            mem_count: 0,
            mem_write_idx: 0,
            wait_ms: 0,
            tune_ms: 0,
            pending_done_ms: 0,
            cmd_count: 0,
            tune_count: 0,
            cur_freq_key: 0,
            mem_keys: [0; FC50_MEM_SLOTS],
            tx_fifo: [0; FC50_FIFO_SIZE],
            tx_head: 0,
            tx_tail: 0,
            tx_count: 0,
        }
    }

    fn update_swr(&mut self) {
        if self.antenna_swr10 < 10 {
            self.swr10 = 0;
            return;
        }
        if self.bypassed {
            self.swr10 = self.antenna_swr10;
            return;
        }
        if self.tuning && self.tune_ms > 0 {
            let elapsed = self.tune_ms.saturating_sub(self.pending_done_ms);
            let hi = u32::from(self.antenna_swr10);
            let lo = if self.matched_swr10 >= 10 && u32::from(self.matched_swr10) < hi {
                u32::from(self.matched_swr10)
            } else {
                hi
            };
            if hi < 50 {
                let cur = hi - ((hi - lo) * elapsed) / self.tune_ms;
                self.swr10 = cur as u8;
            } else {
                self.swr10 = self.antenna_swr10;
            }
            return;
        }
        if self.matched && self.matched_swr10 >= 10 {
            self.swr10 = self.matched_swr10;
        } else {
            self.swr10 = self.antenna_swr10;
        }
    }

    fn mem_contains(&self, key: u16) -> bool {
        let n = usize::from(self.mem_count).min(FC50_MEM_SLOTS);
        self.mem_keys[..n].contains(&key)
    }

    fn mem_store(&mut self, key: u16) {
        if self.mem_contains(key) {
            return;
        }
        self.mem_keys[usize::from(self.mem_write_idx)] = key;
        self.mem_write_idx = ((usize::from(self.mem_write_idx) + 1) % FC50_MEM_SLOTS) as u8;
        if usize::from(self.mem_count) < FC50_MEM_SLOTS {
            self.mem_count += 1;
        }
    }

    fn reset_runtime(&mut self) {
        let attached = self.attached;
        let antenna_swr10 = self.antenna_swr10;
        let matched_swr10 = self.matched_swr10;
        let mem_count = self.mem_count;
        let mem_write_idx = self.mem_write_idx;
        let wait_ms = self.wait_ms;
        let tune_ms = self.tune_ms;
        let tune_count = self.tune_count;
        let saved_keys = self.mem_keys;

        *self = Self::zeroed();
        self.attached = attached;
        self.antenna_swr10 = antenna_swr10;
        self.matched_swr10 = matched_swr10;
        self.mem_count = mem_count;
        self.mem_write_idx = mem_write_idx;
        self.wait_ms = wait_ms;
        self.tune_ms = tune_ms;
        self.tune_count = tune_count;
        self.mem_keys = saved_keys;
        self.update_swr();
    }

    fn push_tx(&mut self, b: u8) {
        if usize::from(self.tx_count) >= FC50_FIFO_SIZE {
            return;
        }
        self.tx_fifo[usize::from(self.tx_tail)] = b;
        self.tx_tail = ((usize::from(self.tx_tail) + 1) % FC50_FIFO_SIZE) as u16;
        self.tx_count += 1;
    }

    fn pop_tx(&mut self) -> Option<u8> {
        if self.tx_count == 0 {
            return None;
        }
        let b = self.tx_fifo[usize::from(self.tx_head)];
        self.tx_head = ((usize::from(self.tx_head) + 1) % FC50_FIFO_SIZE) as u16;
        self.tx_count -= 1;
        Some(b)
    }

    fn rx_byte(&mut self, b: u8) {
        if !self.attached {
            return;
        }
        if self.rx_len == 0 {
            if b == 0xff {
                return;
            }
            if b != 0xe0 && (b & 0xf0) != 0xf0 {
                return;
            }
        }
        self.rx_buf[usize::from(self.rx_len)] = b;
        self.rx_len += 1;
        if self.rx_len < 3 {
            return;
        }

        self.rx_len = 0;
        self.last_cmd = self.rx_buf[0];
        self.cmd_count = self.cmd_count.wrapping_add(1);
        let freq_key = u16::from_be_bytes([self.rx_buf[1], self.rx_buf[2]]);

        match self.last_cmd {
            0xf2 => {
                self.cur_freq_key = freq_key;
                self.bypassed = false;
                self.tuning = true;
                let delay_ms = if self.antenna_swr10 >= 10 && self.tune_ms > 0 {
                    self.tune_ms
                } else {
                    self.wait_ms
                };
                self.push_tx(0xa0);
                if delay_ms == 0 {
                    self.wait_active = false;
                    self.tuning = false;
                    self.pending_done_ms = 0;
                    if self.antenna_swr10 == 0 || self.antenna_swr10 < 50 {
                        self.matched = true;
                        self.mem_store(self.cur_freq_key);
                        self.tune_count = self.tune_count.wrapping_add(1);
                    } else {
                        self.matched = false;
                    }
                    self.push_tx(0xa1);
                } else {
                    self.wait_active = true;
                    self.pending_done_ms = delay_ms;
                }
                self.update_swr();
            }
            0xf0 | 0xf4 | 0xf5 => {
                self.cur_freq_key = freq_key;
                self.bypassed = false;
                self.tuning = false;
                self.matched = self.mem_contains(freq_key);
                self.push_tx(0xa0);
                if self.wait_ms == 0 {
                    self.wait_active = false;
                    self.pending_done_ms = 0;
                    self.push_tx(0xa1);
                } else {
                    self.wait_active = true;
                    self.pending_done_ms = self.wait_ms;
                }
                self.update_swr();
            }
            0xf1 => {
                self.wait_active = false;
                self.tuning = false;
                self.bypassed = true;
                self.matched = false;
                if self.wait_ms == 0 {
                    self.pending_done_ms = 0;
                    self.push_tx(0xa1);
                } else {
                    self.pending_done_ms = 10;
                }
                self.update_swr();
            }
            0xf3 => {
                self.wait_active = false;
                self.tuning = false;
                if self.wait_ms == 0 {
                    self.pending_done_ms = 0;
                    self.push_tx(0xa1);
                } else {
                    self.pending_done_ms = 10;
                }
                self.update_swr();
            }
            _ => {}
        }
    }

    fn tick_ms(&mut self) {
        if !self.attached || self.pending_done_ms == 0 {
            return;
        }
        self.pending_done_ms -= 1;
        if self.pending_done_ms == 0 {
            self.wait_active = false;
            if self.tuning {
                self.tuning = false;
                if self.antenna_swr10 == 0 || self.antenna_swr10 < 50 {
                    self.matched = true;
                    self.mem_store(self.cur_freq_key);
                    self.tune_count = self.tune_count.wrapping_add(1);
                } else {
                    self.matched = false;
                }
            }
            self.push_tx(0xa1);
        }
        self.update_swr();
    }
}

/// Virtual ATAS-120A motorized whip antenna driven by `MAIN rf_dac_ch10` (`0xff245f`).
#[derive(Clone, Debug, Default)]
pub struct Atas {
    /// `true` = ATAS-120A physical model active.
    pub attached: bool,
    /// `0` = stop, `1` = up (extend), `2` = down (retract).
    pub motor_dir: u8,
    /// `true` = assert `MAIN IO_PORTA` bit 7 overcurrent fault.
    pub overcurrent: bool,
    /// Minimum achievable VSWR * 10 at exact null (default `12` = `1.2:1`).
    pub min_swr10: u8,
    /// Live VSWR * 10 (`10..=99`) at current position & TX frequency.
    pub swr10: u8,
    /// Current whip extension in micrometers (`0..=500_000`).
    pub pos_um: i32,
    /// Ideal resonant extension for current TX frequency.
    pub target_um: i32,
    /// Current signed velocity in nm/ms (models spin-up/coast-down inertia).
    pub vel_nm_ms: i32,
    /// Mechanical coast-down ramp duration in ms (default `45`).
    pub coast_ms: u32,
    /// Total ms motor has spent moving.
    pub move_ms: u32,
}

impl Atas {
    const fn zeroed() -> Self {
        Self {
            attached: false,
            motor_dir: ATAS_MOTOR_STOP,
            overcurrent: false,
            min_swr10: 0,
            swr10: 0,
            pos_um: 0,
            target_um: 0,
            vel_nm_ms: 0,
            coast_ms: 0,
            move_ms: 0,
        }
    }

    fn reset_runtime(&mut self) {
        self.motor_dir = ATAS_MOTOR_STOP;
        self.vel_nm_ms = 0;
        self.move_ms = 0;
    }
}

/// Computes ideal virtual ATAS-120A resonant whip extension (in micrometers) for `freq_hz`.
#[must_use]
pub fn atas_resonant_pos_um(freq_hz: u32) -> i32 {
    const FREQ_PTS: [u32; 9] = [
        7_000_000, 7_300_000, 10_100_000, 14_200_000, 18_100_000, 21_200_000, 24_900_000,
        28_400_000, 50_100_000,
    ];
    const POS_PTS: [i32; 9] = [
        475_000, 457_000, 380_000, 290_000, 230_000, 185_000, 140_000, 100_000, 25_000,
    ];
    if freq_hz <= FREQ_PTS[0] {
        return POS_PTS[0];
    }
    if freq_hz >= FREQ_PTS[8] {
        return POS_PTS[8];
    }
    for i in 0..8 {
        if freq_hz <= FREQ_PTS[i + 1] {
            let span_f = i64::from(FREQ_PTS[i + 1] - FREQ_PTS[i]);
            let df = i64::from(freq_hz - FREQ_PTS[i]);
            let dp = i64::from(POS_PTS[i + 1] - POS_PTS[i]);
            return POS_PTS[i] + ((dp * df) / span_f) as i32;
        }
    }
    POS_PTS[8]
}

const fn atas_valley_halfwidth_um(freq_hz: u32) -> u32 {
    if freq_hz < 9_000_000 {
        600
    } else if freq_hz < 12_000_000 {
        1_500
    } else if freq_hz < 16_000_000 {
        3_500
    } else {
        5_500
    }
}

/// Computes live virtual ATAS-120A VSWR * 10 (`10..=99`) for position `pos_um` at `freq_hz`.
#[must_use]
pub fn atas_compute_swr10(pos_um: i32, freq_hz: u32, min_swr10: u8) -> u8 {
    let target = atas_resonant_pos_um(freq_hz);
    let adiff = i64::from(pos_um).abs_diff(i64::from(target));
    let hw = u64::from(atas_valley_halfwidth_um(freq_hz));
    let floor_swr = if min_swr10 >= 10 {
        u64::from(min_swr10)
    } else {
        12
    };
    if adiff > hw * 10 {
        return 99;
    }
    let add = (10 * adiff * adiff) / (hw * hw);
    (floor_swr + add).min(99) as u8
}

/// Per-MCU memory banks, WDT, clock divider, and peripheral backing registers.
#[derive(Clone, Debug)]
pub struct McuState {
    /// Watchdog timer state.
    pub wdt: Wdt,
    /// Rejected flash/unmapped byte writes.
    pub invalid_writes: u32,
    /// 384 KiB on-chip flash (`0x000000..=0x05ffff`).
    pub flash: Box<[u8; FLASH_SIZE]>,
    /// 40 KiB on-chip RAM (`0xff2000..=0xffbfff`).
    pub ram: Box<[u8; RAM_SIZE]>,
    /// 4 KiB extended I/O register window (`0xffe000..=0xffefff`).
    pub io_ext: Box<[u8; IO_EXT_SIZE]>,
    /// 4 KiB primary I/O register window (`0xfff000..=0xffffff`).
    pub io: Box<[u8; IO_SIZE]>,
    /// `true` for `PANEL`, `false` for `MAIN`.
    pub is_panel: bool,
    /// Fractional 1 ms TPU tick accumulator (8 units/tick).
    pub tpu_phase: u8,
}

impl McuState {
    fn zeroed(is_panel: bool) -> Self {
        Self {
            wdt: Wdt::zeroed(),
            invalid_writes: 0,
            flash: crate::alloc_byte_array(0),
            ram: crate::alloc_byte_array(0),
            io_ext: crate::alloc_byte_array(0),
            io: crate::alloc_byte_array(0),
            is_panel,
            tpu_phase: 0,
        }
    }

    const fn sckcr_clamp_code(code: u8) -> u8 {
        if code <= 4 { code } else { 4 }
    }

    /// Effective H8SX/1658R `ICK` divider code decoded from `SCKCR` (`0=x4..4=x1/4`).
    #[must_use]
    pub fn eff_ick(&self) -> u8 {
        Self::sckcr_clamp_code(self.io[(IO_SCKCR_HI - IO_BASE) as usize] & 0x07)
    }

    /// Effective H8SX/1658R `PCK` divider code clamped to honor `Iphi >= Pphi`.
    #[must_use]
    pub fn eff_pck(&self) -> u8 {
        let ick = self.eff_ick();
        let pck = Self::sckcr_clamp_code((self.io[(IO_SCKCR_LO - IO_BASE) as usize] >> 4) & 0x07);
        if pck < ick { ick } else { pck }
    }

    /// Effective H8SX/1658R `BCK` divider code clamped to honor `Iphi >= Bphi`.
    #[must_use]
    pub fn eff_bck(&self) -> u8 {
        let ick = self.eff_ick();
        let bck = Self::sckcr_clamp_code(self.io[(IO_SCKCR_LO - IO_BASE) as usize] & 0x07);
        if bck < ick { ick } else { bck }
    }

    fn slice_insns(&self, base_insns: u32) -> u32 {
        let ick = self.eff_ick();
        let scaled = base_insns >> ick;
        if scaled != 0 { scaled } else { 1 }
    }

    fn wdt_units_for_slice(&self, s: u32, slices: u32) -> u32 {
        let pck = self.eff_pck();
        let per_ms = if pck == 0 {
            110_592u32 << 1
        } else {
            110_592u32 >> (pck - 1)
        };
        per_ms / slices + u32::from(s < per_ms % slices)
    }

    fn init_clock_defaults(&mut self) {
        self.io[(IO_SCKCR_HI - IO_BASE) as usize] = 0x00;
        self.io[(IO_SCKCR_LO - IO_BASE) as usize] = 0x10;
        self.tpu_phase = 0;
    }

    #[inline]
    fn mstp_tpu(&self) -> bool {
        (self.io[(IO_MSTPCRA_LO - IO_BASE) as usize] & MSTPA_LO_TPU) != 0
    }

    #[inline]
    fn mstp_sci2(&self) -> bool {
        (self.io[(IO_MSTPCRB_HI - IO_BASE) as usize] & MSTPB_HI_SCI2) != 0
    }

    #[inline]
    fn mstp_sci4(&self) -> bool {
        (self.io[(IO_MSTPCRB_HI - IO_BASE) as usize] & MSTPB_HI_SCI4) != 0
    }

    #[inline]
    fn mstp_sci5(&self) -> bool {
        (self.io[(IO_MSTPCRC_HI - IO_BASE) as usize] & MSTPC_HI_SCI5) != 0
    }

    #[inline]
    fn mstp_sci6(&self) -> bool {
        (self.io[(IO_MSTPCRC_HI - IO_BASE) as usize] & MSTPC_HI_SCI6) != 0
    }

    #[inline]
    fn sci_stopped(&self, sci: &Sci) -> bool {
        match sci.base_addr {
            0x00ff_ff60 => self.mstp_sci2(),
            0x00ff_fe90 => self.mstp_sci4(),
            0x00ff_f600 => self.mstp_sci5(),
            0x00ff_f610 => self.mstp_sci6(),
            _ => false,
        }
    }

    fn addr_stopped(&self, addr: u32) -> bool {
        addr_stopped_io(&self.io, addr)
    }

    #[inline]
    fn irq_prio(&self, cpu: &H8sxCpu, ipr_off: u16, shift: u8) -> u8 {
        let p = (self.io[(ipr_off & 0x0fff) as usize] >> shift) & 0x07;
        if cpu.intm == 2 { p } else { 1 }
    }

    fn wdt_advance(&mut self, cpu: &mut H8sxCpu, units: u32) -> bool {
        wdt_advance_parts(&mut self.wdt, &mut self.io, cpu, units)
    }

    fn wdt_write16(&mut self, cpu: &mut H8sxCpu, addr: u32, val: u16) -> bool {
        wdt_write16_parts(&mut self.wdt, &mut self.io, cpu, addr, val)
    }

    fn wdt_begin_slice(&mut self, cpu: &H8sxCpu, insns: u32, units: u32) {
        self.wdt.slice_start = cpu.insns;
        self.wdt.slice_insns = insns;
        self.wdt.slice_units = units;
        self.wdt.charged = 0;
    }

    fn wdt_end_slice(&mut self, cpu: &mut H8sxCpu, last: bool) -> bool {
        self.wdt.slice_insns = 0;
        if last && (self.wdt.tcsr & 0x20) != 0 {
            self.wdt.ms_since_kick = self.wdt.ms_since_kick.wrapping_add(1);
            if self.wdt.ms_since_kick > self.wdt.max_gap_ms {
                self.wdt.max_gap_ms = self.wdt.ms_since_kick;
            }
        }
        let rem = self.wdt.slice_units.saturating_sub(self.wdt.charged);
        self.wdt_advance(cpu, rem)
    }

    fn latch_tpu_tick(
        &mut self,
        tstr_mask: u8,
        tier_addr: u32,
        s: u32,
        slices: u32,
        pending: &mut bool,
    ) {
        if self.mstp_tpu() || (self.io[(IO_TSTR - IO_BASE) as usize] & tstr_mask) == 0 {
            *pending = false;
            self.tpu_phase = 0;
            return;
        }
        let pck = self.eff_pck();
        if s != 0 && !(pck == 0 && slices >= 2 && s == slices / 2) {
            return;
        }
        let step = if pck == 0 { 8u8 } else { 16u8 >> pck };
        self.tpu_phase = self.tpu_phase.wrapping_add(step);
        if self.tpu_phase >= 8 {
            self.tpu_phase -= 8;
            *pending = (self.io[(tier_addr - IO_BASE) as usize] & 0x01) != 0;
        }
    }
}

#[inline]
const fn cpu_faulted(cpu: &H8sxCpu) -> bool {
    !matches!(cpu.status, H8sxStatus::Ok | H8sxStatus::Sleep)
}

#[inline]
const fn smeter_strength_to_dsp_raw(strength: u8) -> u8 {
    (254u32 - ((strength as u32) * 250u32) / 255u32) as u8
}

#[allow(clippy::too_many_lines)]
fn synthetic_rf_scope_adc(
    override_spec: Option<&RfScopeSpectrum>,
    freq_hz: u32,
    sim_ms: u64,
) -> u8 {
    match override_spec {
        Some(spec) => spec.sample_adc(freq_hz),
        None => virtual_hf_scope_adc(freq_hz, sim_ms),
    }
}

fn rev_adc_for_swr10_ram(ram: &[u8], fwd_adc: u8, swr10: u8) -> u8 {
    let s = u32::from(swr10.max(10));
    if s <= 10 || fwd_adc == 0 {
        return 0;
    }
    let fwd = u32::from(fwd_adc);
    let mut r_cal = (fwd * (s - 10) + u32::midpoint(s, 10)) / (s + 10);
    if r_cal >= fwd {
        r_cal = fwd - 1;
    }
    let grp = ram[(0x00ff_23af - RAM_BASE) as usize];
    let mut scale = if grp == 0 {
        u32::from(ram[(0x00ff_8c77 - RAM_BASE) as usize])
    } else if grp <= 3 {
        u32::from(ram[(0x00ff_8c7b - RAM_BASE) as usize])
    } else {
        u32::from(ram[(0x00ff_8c7f - RAM_BASE) as usize])
    };
    if scale == 0 {
        scale = 128;
    }
    let raw = (r_cal * 128 + scale / 2) / scale;
    raw.min(255) as u8
}

fn rev_adc_for_swr10(m: &McuState, fwd_adc: u8, swr10: u8) -> u8 {
    rev_adc_for_swr10_ram(&m.ram[..], fwd_adc, swr10)
}

/// Complete dual-/tri-MCU FT-891 virtual board state (`Clone`-able for dual-MCU snapshots).
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug)]
pub struct Board {
    /// `MAIN 01-10` H8SX/1653 CPU state.
    pub main_cpu: H8sxCpu,
    /// `PANEL 01-01` H8SX/1653 CPU state.
    pub panel_cpu: H8sxCpu,
    /// `MAIN` memory banks, WDT, and I/O backing registers.
    pub main_mcu: McuState,
    /// `PANEL` memory banks, WDT, and I/O backing registers.
    pub panel_mcu: McuState,
    /// 32 KiB Port F SPI Mode 3 FRAM.
    pub fram: Fram,
    /// Virtual DSP `02-05` responder on `MAIN SCI2` (also passive wire-tap in Tri-MCU mode).
    pub dsp_mock: DspMock,
    /// Optional attached real `TMS320C6746` DSP board (`Some` => Tri-MCU mode).
    pub dsp: Option<Box<DspBoard>>,
    /// Virtual FC-50 external tuner on `MAIN SCI6`.
    pub fc50: Fc50,
    /// Virtual ATAS-120A motorized whip antenna.
    pub atas: Atas,

    /// `MAIN` SCI5 (`MAIN -> PANEL`).
    pub main_sci5: Sci,
    /// `PANEL` SCI4 (`PANEL -> MAIN`).
    pub panel_sci4: Sci,
    /// `MAIN` SCI2 (`MAIN <-> DSP`).
    pub main_sci2: Sci,
    /// `MAIN` SCI4 (`MAIN <-> CAT`).
    pub main_sci4: Sci,
    /// `MAIN` SCI6 (`MAIN <-> FC-50`).
    pub main_sci6: Sci,

    /// Host-side CAT RX ring (`MAIN -> host`).
    pub cat_out: [u8; CAT_FIFO_SIZE],
    /// `cat_out` read index.
    pub cat_out_head: u16,
    /// `cat_out` write index.
    pub cat_out_tail: u16,
    /// Bytes buffered in `cat_out`.
    pub cat_out_count: u16,

    /// Pressed front-panel / power key bitmask (bit `k` = key `k` pressed).
    pub key_mask: u32,
    /// Microphone PTT keyed (`MAIN io_port2` bit 7 active-low).
    pub mic_ptt: bool,
    /// Data PTT keyed (`MAIN io_port2` bit 4 active-low).
    pub data_ptt: bool,
    /// CW dot / straight key keyed (`MAIN io_port2` bit 3 active-low).
    pub cw_dot: bool,
    /// CW dash keyed (`MAIN io_port2` bit 2 active-low).
    pub cw_dash: bool,
    /// External `TX-REQ` keyed (`MAIN io_port2` bit 6 active-low).
    pub tx_req: bool,
    /// DC power-good (`true` = 13.8 V present).
    pub dc_power_good: bool,

    /// Main VFO dial counter (`PANEL io_tpu_tcnt_1`).
    pub enc1_count: u16,
    /// MULTI knob counter (`PANEL io_tpu_tcnt_2`).
    pub enc2_count: u16,
    /// Secondary encoder (`PANEL 0xfffb26`).
    pub enc3_count: u16,

    /// `MAIN AN0` ALC ADC sample.
    pub adc_alc: u8,
    /// `MAIN AN1` reflected RF power ADC sample.
    pub adc_rev_power: u8,
    /// `MAIN AN2` (TX) forward RF power ADC sample.
    pub adc_fwd_power: u8,
    /// `MAIN AN2` (RX) FM S-meter ADC sample.
    pub adc_fm_smeter: u8,
    /// `MAIN AN3` PA drain current ADC sample.
    pub adc_id_current: u8,
    /// `MAIN AN4` supply voltage ADC sample (`0x8a` ≈ 13.8 V).
    pub adc_vdd: u8,
    /// `MAIN AN5` (`REM` / FH-2 remote keypad ladder) ADC sample (`0` = idle / no button pressed).
    pub adc_rem: u8,
    /// `PANEL AN0` AF/RF/SQL potentiometer ADC sample.
    pub panel_adc_an0: u8,
    /// Synthesize HF beacons on `MAIN AN3` during scope sweeps.
    pub rf_scope_enabled: bool,
    /// Optional live 64-bin RF spectrum override (e.g. from [`DspAudioEngine::iq_scope_spectrum`])
    /// sampled by `MAIN AN3` during active RF scope sweeps.
    pub rf_scope_override: Option<RfScopeSpectrum>,

    /// Total simulated milliseconds since reset.
    pub sim_ms: u64,
    /// Instructions per slice for `MAIN` at stock `ICK=0`.
    pub main_insns_per_slice: u32,
    /// Instructions per slice for `PANEL` at stock `ICK=0`.
    pub panel_insns_per_slice: u32,
    /// Number of execution slices per millisecond (default `16`).
    pub slices_per_ms: u32,
    /// Cumulative byte writes to PANEL LCD framebuffer (`0xff24f6..=0xff28b5`).
    pub lcd_write_count: u32,
    /// Latched 1 ms `MAIN` TPU0 TGI0A tick awaiting delivery.
    pub main_tpu0_pending: bool,
    /// Latched 1 ms `PANEL` TPU3 TGI3A tick awaiting delivery.
    pub panel_tpu3_pending: bool,
    /// Enable direct flash/RAM fast bus paths (default `true`; toggleable for tests).
    pub fast_bus_enabled: bool,

    // Tri-MCU DSP synchronization state (used when `dsp` is `Some`)
    /// Entry PC for attached real `C6746` DSP (default [`DSP_ADDR_ENTRY`]).
    pub dsp_entry_pc: u32,
    /// `true` while `MAIN PI7` (`DRST`) holds the DSP in reset.
    pub dsp_in_reset: bool,
    /// Remaining `0xf0` version reply bytes (`0..=2`) expected from real DSP.
    pub dsp_f0_pending: u8,
    /// `true` = `GP0[9]` high (RX unmuted) when key is up.
    pub dsp_rx_unmuted: bool,
    /// Remaining fine-grained DSP sync slices after UART/GPIO activity.
    pub dsp_sync_slices: u8,
    /// Exact cumulative 368.64 MHz DSP cycle target.
    pub dsp_target_cycles: u64,
}

/// Clones the dual-MCU board state for safe snapshots (`dsp` is not cloned and resets to `None`).
impl Clone for Board {
    fn clone(&self) -> Self {
        Self {
            main_cpu: self.main_cpu.clone(),
            panel_cpu: self.panel_cpu.clone(),
            main_mcu: self.main_mcu.clone(),
            panel_mcu: self.panel_mcu.clone(),
            fram: self.fram.clone(),
            dsp_mock: self.dsp_mock.clone(),
            dsp: None,
            fc50: self.fc50.clone(),
            atas: self.atas.clone(),
            main_sci5: self.main_sci5.clone(),
            panel_sci4: self.panel_sci4.clone(),
            main_sci2: self.main_sci2.clone(),
            main_sci4: self.main_sci4.clone(),
            main_sci6: self.main_sci6.clone(),
            cat_out: self.cat_out,
            cat_out_head: self.cat_out_head,
            cat_out_tail: self.cat_out_tail,
            cat_out_count: self.cat_out_count,
            key_mask: self.key_mask,
            mic_ptt: self.mic_ptt,
            data_ptt: self.data_ptt,
            cw_dot: self.cw_dot,
            cw_dash: self.cw_dash,
            tx_req: self.tx_req,
            dc_power_good: self.dc_power_good,
            enc1_count: self.enc1_count,
            enc2_count: self.enc2_count,
            enc3_count: self.enc3_count,
            adc_alc: self.adc_alc,
            adc_rev_power: self.adc_rev_power,
            adc_fwd_power: self.adc_fwd_power,
            adc_fm_smeter: self.adc_fm_smeter,
            adc_id_current: self.adc_id_current,
            adc_vdd: self.adc_vdd,
            adc_rem: self.adc_rem,
            panel_adc_an0: self.panel_adc_an0,
            rf_scope_enabled: self.rf_scope_enabled,
            rf_scope_override: self.rf_scope_override,
            sim_ms: self.sim_ms,
            main_insns_per_slice: self.main_insns_per_slice,
            panel_insns_per_slice: self.panel_insns_per_slice,
            slices_per_ms: self.slices_per_ms,
            lcd_write_count: self.lcd_write_count,
            main_tpu0_pending: self.main_tpu0_pending,
            panel_tpu3_pending: self.panel_tpu3_pending,
            fast_bus_enabled: self.fast_bus_enabled,
            dsp_entry_pc: self.dsp_entry_pc,
            dsp_in_reset: false,
            dsp_f0_pending: 0,
            dsp_rx_unmuted: self.dsp_rx_unmuted,
            dsp_sync_slices: 0,
            dsp_target_cycles: 0,
        }
    }
}

impl Default for Board {
    fn default() -> Self {
        Self::new()
    }
}

impl Board {
    /// Returns a freshly initialized [`Board`] with erased flash (`0xff`),
    /// power-on-seeded FRAM, default ~13.8 V analog inputs, and stock clock settings.
    #[must_use]
    pub fn new() -> Self {
        let mut b = Self::new_zeroed();
        b.init_in_place();
        b
    }

    /// Returns a zero-initialized [`Board`] with heap-backed MCU/FRAM memory buffers.
    ///
    /// Call [`Board::init_in_place`] before executing firmware.
    #[must_use]
    pub fn new_zeroed() -> Self {
        Self {
            main_cpu: H8sxCpu::new(),
            panel_cpu: H8sxCpu::new(),
            main_mcu: McuState::zeroed(false),
            panel_mcu: McuState::zeroed(true),
            fram: Fram::new_zeroed(),
            dsp_mock: DspMock::new_zeroed(),
            dsp: None,
            fc50: Fc50::zeroed(),
            atas: Atas::zeroed(),
            main_sci5: Sci::zeroed(),
            panel_sci4: Sci::zeroed(),
            main_sci2: Sci::zeroed(),
            main_sci4: Sci::zeroed(),
            main_sci6: Sci::zeroed(),
            cat_out: [0; CAT_FIFO_SIZE],
            cat_out_head: 0,
            cat_out_tail: 0,
            cat_out_count: 0,
            key_mask: 0,
            mic_ptt: false,
            data_ptt: false,
            cw_dot: false,
            cw_dash: false,
            tx_req: false,
            dc_power_good: false,
            enc1_count: 0,
            enc2_count: 0,
            enc3_count: 0,
            adc_alc: 0,
            adc_rev_power: 0,
            adc_fwd_power: 0,
            adc_fm_smeter: 0,
            adc_id_current: 0,
            adc_vdd: 0,
            adc_rem: 0,
            panel_adc_an0: 0,
            rf_scope_enabled: false,
            rf_scope_override: None,
            sim_ms: 0,
            main_insns_per_slice: 0,
            panel_insns_per_slice: 0,
            slices_per_ms: 0,
            lcd_write_count: 0,
            main_tpu0_pending: false,
            panel_tpu3_pending: false,
            fast_bus_enabled: true,
            dsp_entry_pc: DSP_ADDR_ENTRY,
            dsp_in_reset: false,
            dsp_f0_pending: 0,
            dsp_rx_unmuted: false,
            dsp_sync_slices: 0,
            dsp_target_cycles: 0,
        }
    }

    /// Allocates and initializes a [`Board`] on the heap.
    #[must_use]
    pub fn new_boxed() -> Box<Self> {
        Box::new(Self::new())
    }

    /// Initializes the board in place with erased flash (`0xff`), power-on-seeded
    /// FRAM, default ~13.8 V analog inputs, and stock clock settings.
    pub fn init_in_place(&mut self) {
        self.main_cpu = H8sxCpu::new();
        self.panel_cpu = H8sxCpu::new();

        self.main_mcu.wdt = Wdt::zeroed();
        self.main_mcu.invalid_writes = 0;
        self.main_mcu.flash.fill(0xff);
        self.main_mcu.ram.fill(0);
        self.main_mcu.io_ext.fill(0);
        self.main_mcu.io.fill(0);
        self.main_mcu.is_panel = false;
        self.main_mcu.tpu_phase = 0;

        self.panel_mcu.wdt = Wdt::zeroed();
        self.panel_mcu.invalid_writes = 0;
        self.panel_mcu.flash.fill(0xff);
        self.panel_mcu.ram.fill(0);
        self.panel_mcu.io_ext.fill(0);
        self.panel_mcu.io.fill(0);
        self.panel_mcu.is_panel = true;
        self.panel_mcu.tpu_phase = 0;

        self.fram.init_in_place();
        self.fram.seed_power_on();
        self.dsp_mock = DspMock::new();
        self.dsp = None;
        self.dsp_entry_pc = DSP_ADDR_ENTRY;
        self.dsp_in_reset = false;
        self.dsp_f0_pending = 0;
        self.dsp_rx_unmuted = true;
        self.dsp_sync_slices = 0;
        self.dsp_target_cycles = 0;

        self.main_sci5
            .init(0x00ff_f600, VEC_ERI5, VEC_RXI5, VEC_TXI5, IPR_OFF_SCI5, 0);
        self.panel_sci4
            .init(0x00ff_fe90, VEC_ERI4, VEC_RXI4, VEC_TXI4, IPR_OFF_SCI4, 4);
        self.main_sci2
            .init(0x00ff_ff60, VEC_ERI2, VEC_RXI2, VEC_TXI2, IPR_OFF_SCI2, 4);
        self.main_sci4
            .init(0x00ff_fe90, VEC_ERI4, VEC_RXI4, VEC_TXI4, IPR_OFF_SCI4, 4);
        self.main_sci6
            .init(0x00ff_f610, VEC_ERI6, VEC_RXI6, VEC_TXI6, IPR_OFF_SCI6, 4);

        self.fc50 = Fc50::zeroed();
        self.fc50.attached = false;
        self.fc50.wait_ms = 250;
        self.fc50.tune_ms = 800;
        self.fc50.antenna_swr10 = 0;
        self.fc50.matched_swr10 = 11;

        self.atas = Atas::zeroed();
        self.atas.attached = false;
        self.atas.pos_um = 290_000;
        self.atas.target_um = 290_000;
        self.atas.min_swr10 = 12;
        self.atas.swr10 = 12;
        self.atas.coast_ms = 45;
        self.atas.overcurrent = false;

        self.cat_out.fill(0);
        self.cat_out_head = 0;
        self.cat_out_tail = 0;
        self.cat_out_count = 0;

        self.key_mask = 0;
        self.mic_ptt = false;
        self.data_ptt = false;
        self.cw_dot = false;
        self.cw_dash = false;
        self.tx_req = false;
        self.dc_power_good = true;

        self.enc1_count = 0;
        self.enc2_count = 0;
        self.enc3_count = 0;

        self.rf_scope_enabled = true;
        self.rf_scope_override = None;
        self.adc_vdd = 0x8a;
        self.adc_rem = 0;
        self.adc_fwd_power = 0x80;
        self.adc_rev_power = 0x08;
        self.adc_alc = 0x40;
        self.adc_id_current = 0x50;
        self.adc_fm_smeter = 53;
        self.dsp_mock.state.smeter_raw = smeter_strength_to_dsp_raw(53);
        self.panel_adc_an0 = 0x80;

        self.sim_ms = 0;
        self.slices_per_ms = 16;
        self.main_insns_per_slice = SLICE_INSNS;
        self.panel_insns_per_slice = SLICE_INSNS;
        self.lcd_write_count = 0;
        self.main_tpu0_pending = false;
        self.panel_tpu3_pending = false;
        self.fast_bus_enabled = true;

        self.main_mcu.init_clock_defaults();
        self.panel_mcu.init_clock_defaults();
    }

    /// Loads a decoded `MAIN` flash image (up to 384 KiB; remainder filled with `0xff`).
    pub fn load_main_flash(&mut self, buf: &[u8]) {
        let n = buf.len().min(FLASH_SIZE);
        self.main_mcu.flash[..n].copy_from_slice(&buf[..n]);
        self.main_mcu.flash[n..].fill(0xff);
    }

    /// Loads a decoded `PANEL` flash image (up to 384 KiB; remainder filled with `0xff`).
    pub fn load_panel_flash(&mut self, buf: &[u8]) {
        let n = buf.len().min(FLASH_SIZE);
        self.panel_mcu.flash[..n].copy_from_slice(&buf[..n]);
        self.panel_mcu.flash[n..].fill(0xff);
    }

    /// Attaches a real `TMS320C6746` [`DspBoard`] for always-on Tri-MCU execution.
    pub fn attach_dsp(&mut self, mut dsp: Box<DspBoard>) {
        self.dsp_in_reset = false;
        self.dsp_f0_pending = 0;
        self.dsp_sync_slices = 0;
        self.dsp_target_cycles = 0;
        dsp.set_rx_unmuted(self.dsp_rx_unmuted);
        self.dsp = Some(dsp);
    }

    /// Detaches any attached [`DspBoard`], returning the board cleanly to dual-MCU `dsp_mock` mode.
    pub fn detach_dsp(&mut self) -> Option<Box<DspBoard>> {
        self.dsp_in_reset = false;
        self.dsp_f0_pending = 0;
        self.dsp_sync_slices = 0;
        self.dsp_target_cycles = 0;
        self.dsp.take()
    }

    /// Finalizes a decoded DSP L2 binary already written into the attached [`DspBoard`]'s
    /// L2 RAM (zeroing `[len..256 KiB)`, invalidating the packet cache, and resetting the DSP).
    ///
    /// If `entry_pc == 0`, defaults to [`DSP_ADDR_ENTRY`] (`0x1181_6f00`).
    /// Returns `false` if no DSP is attached or `len == 0 || len > DSP_L2_SIZE`.
    pub fn load_dsp_l2_in_place(&mut self, len: usize, entry_pc: u32) -> bool {
        if len == 0 || len > DSP_L2_SIZE {
            return false;
        }
        let Some(dsp) = self.dsp.as_deref_mut() else {
            return false;
        };
        dsp.state.l2_ram[len..].fill(0);
        dsp.cpu.cache_invalidate();
        self.dsp_entry_pc = if entry_pc != 0 {
            entry_pc
        } else {
            DSP_ADDR_ENTRY
        };
        self.dsp_in_reset = false;
        self.dsp_reset_attached();
        true
    }

    /// Loads a decoded DSP L2 binary (up to 256 KiB) into the attached [`DspBoard`].
    ///
    /// If `entry_pc == 0`, defaults to [`DSP_ADDR_ENTRY`] (`0x1181_6f00`).
    /// Returns `false` if no DSP is attached or `buf` is empty.
    pub fn load_dsp_bin(&mut self, buf: &[u8], entry_pc: u32) -> bool {
        if buf.is_empty() {
            return false;
        }
        let Some(dsp) = self.dsp.as_deref_mut() else {
            return false;
        };
        dsp.load_l2(buf);
        self.dsp_entry_pc = if entry_pc != 0 {
            entry_pc
        } else {
            DSP_ADDR_ENTRY
        };
        self.dsp_in_reset = false;
        self.dsp_reset_attached();
        true
    }

    /// Decodes and loads a TI C674x boot-table (`.dat`) image into the attached [`DspBoard`].
    ///
    /// Returns `false` if no DSP is attached, `dat` is empty, or `.dat` validation fails.
    pub fn load_dsp_dat(&mut self, dat: &[u8]) -> bool {
        if dat.is_empty() {
            return false;
        }
        let Some(dsp) = self.dsp.as_deref_mut() else {
            return false;
        };
        let Some(entry_pc) = dsp.load_dat(dat) else {
            return false;
        };
        self.dsp_entry_pc = entry_pc;
        self.dsp_in_reset = false;
        self.dsp_reset_attached();
        true
    }

    fn dsp_reset_attached(&mut self) {
        if let Some(dsp) = self.dsp.as_deref_mut() {
            dsp_reset_attached_parts(
                dsp,
                self.dsp_entry_pc,
                self.dsp_rx_unmuted,
                &mut self.dsp_target_cycles,
                &mut self.dsp_f0_pending,
                &mut self.dsp_sync_slices,
            );
        }
    }

    /// Resets both H8SX CPUs from vector `0`, `dsp_mock` runtime state, and any
    /// attached [`DspBoard`] while preserving flash and FRAM data.
    pub fn reset(&mut self) {
        self.reset_state_before_cpu();
        {
            let (cpu, mut mbus) = self.split_main();
            cpu.reset(&mut mbus);
        }
        {
            let (cpu, mut pbus) = self.split_panel();
            cpu.reset(&mut pbus);
        }
    }

    /// Resets both H8SX CPUs, `dsp_mock` runtime state, and any attached
    /// [`DspBoard`] with optional execution observation.
    #[cfg(feature = "observer")]
    pub fn reset_observed<'s>(
        &mut self,
        main_obs: Option<&mut H8sxObserver>,
        panel_obs: Option<&mut H8sxObserver>,
        mut cpu_sink: Option<&mut (dyn ObsSink + 's)>,
    ) {
        self.reset_state_before_cpu();
        {
            let (cpu, mut mbus) = self.split_main();
            cpu.reset_observed(&mut mbus, main_obs, cpu_sink.as_deref_mut());
        }
        {
            let (cpu, mut pbus) = self.split_panel();
            cpu.reset_observed(&mut pbus, panel_obs, cpu_sink);
        }
    }

    fn reset_state_before_cpu(&mut self) {
        self.main_mcu.invalid_writes = 0;
        self.panel_mcu.invalid_writes = 0;
        self.main_mcu.ram.fill(0);
        self.main_mcu.io_ext.fill(0);
        self.main_mcu.io.fill(0);
        self.panel_mcu.ram.fill(0);
        self.panel_mcu.io_ext.fill(0);
        self.panel_mcu.io.fill(0);

        self.main_mcu.io[(IO_PFDR - IO_BASE) as usize] = FRAM_PIN_CS | FRAM_PIN_SCK;
        self.main_mcu.init_clock_defaults();
        self.panel_mcu.init_clock_defaults();
        self.fram.reset_bus();
        self.dsp_mock.reset_runtime();
        self.dsp_in_reset = false;
        self.dsp_f0_pending = 0;
        self.dsp_sync_slices = 0;
        self.dsp_target_cycles = 0;
        if self.dsp.is_some() {
            self.dsp_reset_attached();
        }

        self.main_sci5.reset();
        self.panel_sci4.reset();
        self.main_sci2.reset();
        self.main_sci4.reset();
        self.main_sci6.reset();
        self.main_mcu.wdt.reset_runtime();
        self.panel_mcu.wdt.reset_runtime();
        self.fc50.reset_runtime();
        self.atas.reset_runtime();

        self.cat_out_head = 0;
        self.cat_out_tail = 0;
        self.cat_out_count = 0;
        self.sim_ms = 0;
        self.lcd_write_count = 0;
        self.main_tpu0_pending = false;
        self.panel_tpu3_pending = false;

        self.main_cpu = H8sxCpu::new();
        self.panel_cpu = H8sxCpu::new();
    }

    /// Returns the active VFO frequency in Hz from `MAIN` RAM (defaulting to `14_200_000`).
    pub fn active_vfo_hz(&self) -> u32 {
        self.active_tx_freq_hz()
    }

    /// Returns `MAIN`'s last written AF volume DAC byte (`0xff244c`, `0..=255`).
    pub fn af_dac_value(&self) -> u8 {
        self.main_mcu.ram[(0x00ff_244c - RAM_BASE) as usize]
    }

    /// Returns `true` when `MAIN`'s hardware RX audio path is muted (`PH4=1` or `PH5=0`).
    pub fn rx_hw_muted(&self) -> bool {
        let phdr = self.main_mcu.io[(0x00ff_fba4 - IO_BASE) as usize];
        (phdr & 0x10) != 0 || (phdr & 0x20) == 0
    }

    /// Returns `true` while `MAIN`'s RF scope sweep flag (`0xff8a57`) is nonzero.
    pub fn scope_active(&self) -> bool {
        self.main_mcu.ram[(0x00ff_8a57 - RAM_BASE) as usize] != 0
    }

    fn active_tx_freq_hz(&self) -> u32 {
        let ram = &self.main_mcu.ram;
        let o1 = (0x00ff_23a6 - RAM_BASE) as usize;
        let f = u32::from_be_bytes([ram[o1], ram[o1 + 1], ram[o1 + 2], ram[o1 + 3]]);
        if (100_000..=60_000_000).contains(&f) {
            return f;
        }
        let o2 = (0x00ff_8b82 - RAM_BASE) as usize;
        let f2 = u32::from_be_bytes([ram[o2], ram[o2 + 1], ram[o2 + 2], ram[o2 + 3]]);
        if (100_000..=60_000_000).contains(&f2) {
            return f2;
        }
        14_200_000
    }

    fn atas_tick_ms(&mut self) {
        if !self.atas.attached {
            return;
        }
        let dac = self.main_mcu.ram[(0x00ff_245f - RAM_BASE) as usize];
        let bias_t = (self.main_mcu.ram[(0x00ff_2054 - RAM_BASE) as usize] & 0x01) != 0;
        let target_vel_nm = if !bias_t {
            self.atas.motor_dir = ATAS_MOTOR_STOP;
            0
        } else if dac >= 0xb0 {
            self.atas.motor_dir = ATAS_MOTOR_UP;
            ATAS_SPEED_UM_MS * 1_000
        } else if (0x38..=0x58).contains(&dac) {
            self.atas.motor_dir = ATAS_MOTOR_DOWN;
            -(ATAS_SPEED_UM_MS * 1_000)
        } else {
            self.atas.motor_dir = ATAS_MOTOR_STOP;
            0
        };

        if let Some(step) = ((ATAS_SPEED_UM_MS as u32) * 1_000 + self.atas.coast_ms / 2)
            .checked_div(self.atas.coast_ms)
        {
            let step = step.max(1) as i32;
            if self.atas.vel_nm_ms < target_vel_nm {
                self.atas.vel_nm_ms = (self.atas.vel_nm_ms + step).min(target_vel_nm);
            } else if self.atas.vel_nm_ms > target_vel_nm {
                self.atas.vel_nm_ms = (self.atas.vel_nm_ms - step).max(target_vel_nm);
            }
        } else {
            self.atas.vel_nm_ms = target_vel_nm;
        }

        if self.atas.vel_nm_ms != 0 {
            let mut next_pos = self.atas.pos_um + (self.atas.vel_nm_ms / 1_000);
            if next_pos < 0 {
                next_pos = 0;
                self.atas.vel_nm_ms = 0;
            } else if next_pos > ATAS_POS_MAX_UM {
                next_pos = ATAS_POS_MAX_UM;
                self.atas.vel_nm_ms = 0;
            }
            self.atas.pos_um = next_pos;
            self.atas.move_ms = self.atas.move_ms.wrapping_add(1);
        }

        let freq_hz = self.active_tx_freq_hz();
        self.atas.target_um = atas_resonant_pos_um(freq_hz);
        self.atas.swr10 = atas_compute_swr10(self.atas.pos_um, freq_hz, self.atas.min_swr10);
    }

    fn drain_sci4_tx_to_cat_out(&mut self) {
        while let Some(b) = self.main_sci4.pop_tx() {
            if usize::from(self.cat_out_count) < CAT_FIFO_SIZE {
                self.cat_out[usize::from(self.cat_out_tail)] = b;
                self.cat_out_tail = ((usize::from(self.cat_out_tail) + 1) % CAT_FIFO_SIZE) as u16;
                self.cat_out_count += 1;
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn pump_wires(&mut self) {
        let m_sci5_run = !self.main_mcu.mstp_sci5();
        let p_sci4_run = !self.panel_mcu.mstp_sci4();
        let m_sci2_run = !self.main_mcu.mstp_sci2();
        let m_sci4_run = !self.main_mcu.mstp_sci4();
        let m_sci6_run = !self.main_mcu.mstp_sci6();

        // MAIN SCI5 -> PANEL SCI4
        if m_sci5_run {
            while let Some(b) = self.main_sci5.pop_tx() {
                if p_sci4_run {
                    let _ = self.panel_sci4.push_rx(b);
                }
            }
        }
        // PANEL SCI4 -> MAIN SCI5
        if p_sci4_run {
            while let Some(b) = self.panel_sci4.pop_tx() {
                if m_sci5_run {
                    let _ = self.main_sci5.push_rx(b);
                }
            }
        }
        // MAIN SCI2 <-> DSP (always-on real C6746 DSP when attached, else dsp_mock)
        if let Some(dsp) = self.dsp.as_deref_mut() {
            if !dsp.state.tx_toggle_enabled {
                let tx_active = (self.main_mcu.ram[(0x00ff_2011 - RAM_BASE) as usize] & 0x80) != 0
                    || self.dsp_mock.state.tx_active != 0;
                if tx_active {
                    dsp.state.gpio_in01 &= !(1 << 28); // GP1[12] low = TX
                } else {
                    dsp.state.gpio_in01 |= 1 << 28; // GP1[12] high = RX
                }
            }
            let phdr = self.main_mcu.io[(0x00ff_fba4 - IO_BASE) as usize];
            let tx_snd_gate = ((self.main_mcu.ram[(0x00ff_2011 - RAM_BASE) as usize] & 0x80) != 0
                || self.dsp_mock.state.tx_active != 0)
                && (phdr & 0x04) != 0;
            let cw_keyed = self.cw_dot || self.cw_dash || self.tx_req;
            dsp.set_rx_unmuted(self.dsp_rx_unmuted && !cw_keyed && !tx_snd_gate);

            if m_sci2_run {
                while let Some(b) = self.main_sci2.pop_tx() {
                    let was_link_ready = self.dsp_mock.state.link_ready;
                    let was_rx_pos = self.dsp_mock.rx_pos();
                    if !self.dsp_in_reset {
                        dsp.uart_push_rx(b);
                    }
                    // Passive wire-tap into dsp_mock for telemetry/assertions; discard mock TX
                    self.dsp_mock.rx_byte(b);
                    self.dsp_mock.state.link_ready = was_link_ready;
                    if was_rx_pos == 0 {
                        self.dsp_f0_pending = if b == 0xf0 { 2 } else { 0 };
                    }
                    self.dsp_mock.clear_tx();
                }
            }
            if !self.dsp_in_reset {
                while let Some(b) = dsp.uart_pop_tx() {
                    if self.dsp_f0_pending == 2 {
                        self.dsp_mock.state.version_minor = b;
                        self.dsp_f0_pending = 1;
                    } else if self.dsp_f0_pending == 1 {
                        self.dsp_mock.state.version_major = b;
                        self.dsp_mock.state.link_ready = true;
                        self.dsp_f0_pending = 0;
                    }
                    if m_sci2_run {
                        let _ = self.main_sci2.push_rx(b);
                    }
                }
            }
        } else {
            if m_sci2_run {
                while let Some(b) = self.main_sci2.pop_tx() {
                    self.dsp_mock.rx_byte(b);
                }
            }
            if m_sci2_run
                && self.dsp_mock.dvs_pending_valid()
                && (self.main_sci2.scr & SCI_SCR_RE) != 0
                && self.main_sci2.tx_count == 0
                && !self.main_sci2.tx_busy
                && !self.main_sci2.tdr_written
                && self.main_sci2.rx_count == 0
                && (self.main_sci2.ssr & SCI_SSR_RDRF) == 0
            {
                let expect_mode = self.main_mcu.ram[(0x00ff_2d43 - RAM_BASE) as usize];
                let link_flags = self.main_mcu.ram[(0x00ff_202c - RAM_BASE) as usize];
                if expect_mode == 0 && (link_flags & 0x18) == 0 {
                    let _ = self.dsp_mock.try_emit_async();
                }
            }
            while let Some(b) = self.dsp_mock.pop_tx() {
                if m_sci2_run {
                    let _ = self.main_sci2.push_rx(b);
                }
            }
        }

        // MAIN SCI4 -> Host CAT ring
        if m_sci4_run {
            self.drain_sci4_tx_to_cat_out();
        }

        // MAIN SCI6 <-> Virtual FC-50 external tuner
        if m_sci6_run
            && self.fc50.attached
            && !self.fc50.announced
            && (self.main_sci6.scr & SCI_SCR_RE) != 0
        {
            self.fc50.announced = true;
            self.fc50.push_tx(0xa1);
        }
        if m_sci6_run {
            while let Some(b) = self.main_sci6.pop_tx() {
                self.fc50.rx_byte(b);
            }
        }
        while let Some(b) = self.fc50.pop_tx() {
            if m_sci6_run {
                let _ = self.main_sci6.push_rx(b);
            }
        }
    }

    fn step_dsp_slice<'o>(
        &mut self,
        s: u32,
        slices: u32,
        dsp_aot: Option<&mut (dyn C674xAotHook + 'o)>,
    ) -> Result<(), BoardFault> {
        if self.dsp_in_reset {
            return Ok(());
        }
        let Some(dsp) = self.dsp.as_deref_mut() else {
            return Ok(());
        };
        let dsp_per_ms = DSP_CPU_HZ / 1_000; // 368,640 cycles/ms
        let dsp_slice =
            dsp_per_ms / u64::from(slices) + u64::from(s < (dsp_per_ms % u64::from(slices)) as u32);
        let mut need_sync = (s + 1 == slices)
            || self.dsp_sync_slices > 0
            || !dsp.state.reached_main
            || dsp.state.stop_on_breakpoint
            || self.dsp_f0_pending > 0
            || dsp.state.uart_rx.count > 0
            || dsp.state.uart_tx.count > 0
            || dsp.state.uart_tx_busy;
        if !self.main_mcu.mstp_sci2()
            && (self.main_sci2.tx_count > 0 || self.main_sci2.tx_busy || self.main_sci2.tdr_written)
        {
            need_sync = true;
            self.dsp_sync_slices = slices.min(255) as u8;
        }
        if !dsp.state.tx_toggle_enabled {
            let tx_active = (self.main_mcu.ram[(0x00ff_2011 - RAM_BASE) as usize] & 0x80) != 0
                || self.dsp_mock.state.tx_active != 0;
            let want_gp12 = if tx_active { 0 } else { 1u32 << 28 };
            if (dsp.state.gpio_in01 & (1 << 28)) != want_gp12 {
                need_sync = true;
            }
        }
        let phdr = self.main_mcu.io[(0x00ff_fba4 - IO_BASE) as usize];
        let tx_snd_gate = ((self.main_mcu.ram[(0x00ff_2011 - RAM_BASE) as usize] & 0x80) != 0
            || self.dsp_mock.state.tx_active != 0)
            && (phdr & 0x04) != 0;
        let cw_keyed = self.cw_dot || self.cw_dash || self.tx_req;
        let want_gp09 = if self.dsp_rx_unmuted && !cw_keyed && !tx_snd_gate {
            1u32 << 9
        } else {
            0
        };
        if (dsp.state.gpio_in01 & (1 << 9)) != want_gp09 {
            need_sync = true;
        }

        self.dsp_target_cycles += dsp_slice;
        if need_sync && dsp.cpu.cycle < self.dsp_target_cycles {
            let delta = self.dsp_target_cycles - dsp.cpu.cycle;
            let dsp_st = dsp.step_cycles_with_aot(delta, dsp_aot);
            if dsp_st != C674xStatus::Ok && dsp_st != C674xStatus::Idle {
                return Err(BoardFault::DspFault { status: dsp_st });
            }
        }
        if self.dsp_sync_slices > 0 {
            self.dsp_sync_slices -= 1;
        }
        Ok(())
    }

    fn latch_1ms_timers(&mut self, s: u32, slices: u32) {
        self.main_mcu
            .latch_tpu_tick(0x01, IO_TIER_0, s, slices, &mut self.main_tpu0_pending);
        self.panel_mcu
            .latch_tpu_tick(0x08, IO_TIER_3, s, slices, &mut self.panel_tpu3_pending);
    }

    fn run_main_fast<'h, 'ah>(
        &mut self,
        max_insns: u64,
        dsp_aot: Option<&'h mut (dyn C674xAotHook + 'ah)>,
    ) -> H8sxStatus {
        let fast = self.fast_bus_enabled;
        let flash_slice: &[u8] = if fast { &self.main_mcu.flash[..] } else { &[] };
        let mut slow = MainSlowBus {
            mcu: McuIoRef {
                wdt: &mut self.main_mcu.wdt,
                invalid_writes: &mut self.main_mcu.invalid_writes,
                io_ext: &mut self.main_mcu.io_ext,
                io: &mut self.main_mcu.io,
            },
            flash: &self.main_mcu.flash,
            fram: &mut self.fram,
            sci5: &mut self.main_sci5,
            sci2: &mut self.main_sci2,
            sci4: &mut self.main_sci4,
            sci6: &mut self.main_sci6,
            fc50: &self.fc50,
            atas: &self.atas,
            dc_power_good: self.dc_power_good,
            key_mask: self.key_mask,
            mic_ptt: self.mic_ptt,
            data_ptt: self.data_ptt,
            cw_dot: self.cw_dot,
            cw_dash: self.cw_dash,
            tx_req: self.tx_req,
            adc_alc: self.adc_alc,
            adc_rev_power: self.adc_rev_power,
            adc_fwd_power: self.adc_fwd_power,
            adc_fm_smeter: self.adc_fm_smeter,
            adc_id_current: self.adc_id_current,
            adc_vdd: self.adc_vdd,
            adc_rem: self.adc_rem,
            rf_scope_enabled: self.rf_scope_enabled,
            rf_scope_override: self.rf_scope_override,
            sim_ms: self.sim_ms,
            dsp: self.dsp.as_deref_mut(),
            dsp_aot,
            dsp_entry_pc: self.dsp_entry_pc,
            dsp_in_reset: &mut self.dsp_in_reset,
            dsp_f0_pending: &mut self.dsp_f0_pending,
            dsp_rx_unmuted: self.dsp_rx_unmuted,
            dsp_sync_slices: &mut self.dsp_sync_slices,
            dsp_target_cycles: &mut self.dsp_target_cycles,
        };
        let mut fbus = FastSliceBus {
            flash: flash_slice,
            ram_base: RAM_BASE,
            ram: &mut self.main_mcu.ram[..],
            fast_ram_len: if fast { RAM_SIZE } else { 0 },
            watch_lo: 0,
            watch_hi: 0,
            slow: &mut slow,
        };
        if max_insns == 1 {
            self.main_cpu.step(&mut fbus)
        } else {
            let _ = self.main_cpu.run(&mut fbus, max_insns);
            self.main_cpu.status
        }
    }

    fn run_panel_fast(&mut self, max_insns: u64) -> H8sxStatus {
        let fast = self.fast_bus_enabled;
        let flash_slice: &[u8] = if fast { &self.panel_mcu.flash[..] } else { &[] };
        let mut slow = PanelSlowBus {
            mcu: McuIoRef {
                wdt: &mut self.panel_mcu.wdt,
                invalid_writes: &mut self.panel_mcu.invalid_writes,
                io_ext: &mut self.panel_mcu.io_ext,
                io: &mut self.panel_mcu.io,
            },
            flash: &self.panel_mcu.flash,
            sci4: &mut self.panel_sci4,
            enc1_count: &mut self.enc1_count,
            enc2_count: &mut self.enc2_count,
            enc3_count: &mut self.enc3_count,
            lcd_write_count: &mut self.lcd_write_count,
            dc_power_good: self.dc_power_good,
            key_mask: self.key_mask,
            panel_adc_an0: self.panel_adc_an0,
        };
        let mut fbus = FastSliceBus {
            flash: flash_slice,
            ram_base: RAM_BASE,
            ram: &mut self.panel_mcu.ram[..],
            fast_ram_len: if fast { RAM_SIZE } else { 0 },
            watch_lo: LCD_FB_ADDR,
            watch_hi: LCD_FB_ADDR + LCD_FB_SIZE as u32,
            slow: &mut slow,
        };
        if max_insns == 1 {
            self.panel_cpu.step(&mut fbus)
        } else {
            let _ = self.panel_cpu.run(&mut fbus, max_insns);
            self.panel_cpu.status
        }
    }

    /// Advances the dual-MCU (and any attached Tri-MCU [`DspBoard`]) simulation
    /// by `ms` virtual milliseconds.
    pub fn step_ms(&mut self, ms: u32) -> Result<(), BoardFault> {
        self.step_ms_with_dsp_aot(ms, None)
    }

    /// Executes a single `MAIN` H8SX instruction against the live board bus
    /// without advancing timers, `PANEL`, or automated SCI wire pumps.
    pub fn step_main_insn(&mut self) -> H8sxStatus {
        let (cpu, mut mbus) = self.split_main_with_dsp_aot(None);
        cpu.step(&mut mbus)
    }

    /// Executes a single `MAIN` H8SX instruction with an optional override for
    /// `IO_PORT1` bit 7 (`P17`), returning `(status, port1_was_read)`.
    ///
    /// When `p17_override` is `None`, behaves identically to [`Self::step_main_insn`]
    /// and reports `port1_was_read = false`.
    pub fn step_main_insn_with_p17(&mut self, p17_override: Option<bool>) -> (H8sxStatus, bool) {
        let (cpu, mut mbus) = self.split_main_with_dsp_aot(None);
        mbus.p17_override = p17_override.map(|high| if high { 0x80 } else { 0 });
        let status = cpu.step(&mut mbus);
        (status, mbus.port1_read)
    }

    /// Starts a custom `MAIN` watchdog accounting slice for single-step test harnesses.
    pub fn wdt_begin_main_slice(&mut self, insns: u32, units: u32) {
        self.main_mcu.wdt_begin_slice(&self.main_cpu, insns, units);
    }

    /// Completes a custom `MAIN` watchdog accounting slice, returning `true` on WDT fault.
    pub fn wdt_end_main_slice(&mut self, boundary: bool) -> bool {
        self.main_mcu.wdt_end_slice(&mut self.main_cpu, boundary)
    }

    /// Latches one 1 ms `MAIN` TPU0 tick at slice 0 of 1.
    pub fn latch_main_tpu0_1ms(&mut self) {
        self.main_mcu
            .latch_tpu_tick(0x01, IO_TIER_0, 0, 1, &mut self.main_tpu0_pending);
    }

    /// Attempts to deliver a pending `MAIN` TPU0 (`VEC_TGI0A`) interrupt.
    ///
    /// Clears `main_tpu0_pending` without dispatching if TPU0 has since been
    /// disabled or module-stopped. Returns `true` if the CPU accepted the IRQ.
    pub fn try_main_tpu0_irq(&mut self) -> bool {
        if !self.main_tpu0_pending {
            return false;
        }
        if self.main_mcu.mstp_tpu()
            || (self.main_mcu.io[(IO_TSTR - IO_BASE) as usize] & 0x01) == 0
            || (self.main_mcu.io[(IO_TIER_0 - IO_BASE) as usize] & 0x01) == 0
        {
            self.main_tpu0_pending = false;
            return false;
        }
        let (cpu, mut mbus) = self.split_main_with_dsp_aot(None);
        let prio = mbus.mcu.irq_prio(cpu, IPR_OFF_TPU0, 4);
        if cpu.irq(&mut mbus, VEC_TGI0A, prio) {
            self.main_tpu0_pending = false;
            return true;
        }
        false
    }

    /// Advances the dual-MCU simulation by `ms` virtual milliseconds with an optional
    /// Tier-3 AOT/JIT hook for the attached `TMS320C6746` DSP.
    pub fn step_ms_with_dsp_aot<'o>(
        &mut self,
        ms: u32,
        mut dsp_aot: Option<&mut (dyn C674xAotHook + 'o)>,
    ) -> Result<(), BoardFault> {
        let base_slices = if self.slices_per_ms != 0 {
            self.slices_per_ms
        } else {
            16
        };
        let m_insns = if self.main_insns_per_slice != 0 {
            self.main_insns_per_slice
        } else {
            SLICE_INSNS
        };
        let p_insns = if self.panel_insns_per_slice != 0 {
            self.panel_insns_per_slice
        } else {
            SLICE_INSNS
        };

        for _ in 0..ms {
            let mut slices = base_slices;
            let mut split_single = false;
            if slices == 1 && (self.main_mcu.eff_pck() == 0 || self.panel_mcu.eff_pck() == 0) {
                slices = 2;
                split_single = true;
            }

            for s in 0..slices {
                let m_base = if split_single {
                    if s == 0 {
                        m_insns - (m_insns >> 1)
                    } else {
                        m_insns >> 1
                    }
                } else {
                    m_insns
                };
                let p_base = if split_single {
                    if s == 0 {
                        p_insns - (p_insns >> 1)
                    } else {
                        p_insns >> 1
                    }
                } else {
                    p_insns
                };
                let m_slice = self.main_mcu.slice_insns(m_base.max(1));
                let p_slice = self.panel_mcu.slice_insns(p_base.max(1));
                let m_units = self.main_mcu.wdt_units_for_slice(s, slices);
                let p_units = self.panel_mcu.wdt_units_for_slice(s, slices);

                self.latch_1ms_timers(s, slices);
                self.main_mcu
                    .wdt_begin_slice(&self.main_cpu, m_slice, m_units);
                self.panel_mcu
                    .wdt_begin_slice(&self.panel_cpu, p_slice, p_units);

                self.service_pending_timers();
                if cpu_faulted(&self.main_cpu) || cpu_faulted(&self.panel_cpu) {
                    return Err(self.fault_err());
                }

                let _ = self.run_main_fast(u64::from(m_slice), dsp_aot.as_deref_mut());
                let _ = self.run_panel_fast(u64::from(p_slice));
                if cpu_faulted(&self.main_cpu) || cpu_faulted(&self.panel_cpu) {
                    return Err(self.fault_err());
                }
                self.step_dsp_slice(s, slices, dsp_aot.as_deref_mut())?;

                self.pump_wires();
                self.service_main_scis(s, slices);
                self.service_panel_sci(slices);

                if cpu_faulted(&self.main_cpu) || cpu_faulted(&self.panel_cpu) {
                    return Err(self.fault_err());
                }

                let last = s + 1 == slices;
                let main_fault = self.main_mcu.wdt_end_slice(&mut self.main_cpu, last);
                let panel_fault = self.panel_mcu.wdt_end_slice(&mut self.panel_cpu, last);
                if main_fault || panel_fault {
                    return Err(self.fault_err());
                }
            }

            self.sim_ms += 1;
            self.fc50.tick_ms();
            if self.dsp.is_none() {
                self.dsp_mock.tick_ms();
            }
            self.atas_tick_ms();
        }
        Ok(())
    }

    /// Advances the dual-MCU simulation by `ms` virtual milliseconds with native
    /// CPU and FRAM observation active.
    #[cfg(feature = "observer")]
    pub fn step_ms_observed<'c, 'f>(
        &mut self,
        ms: u32,
        main_obs: Option<&mut H8sxObserver>,
        panel_obs: Option<&mut H8sxObserver>,
        cpu_sink: Option<&mut (dyn ObsSink + 'c)>,
        fram_sink: Option<&mut (dyn FnMut(FramObsEvent) + 'f)>,
    ) -> Result<(), BoardFault> {
        self.step_ms_observed_with_dsp_aot(ms, main_obs, panel_obs, cpu_sink, fram_sink, None)
    }

    /// Advances the dual-MCU simulation by `ms` virtual milliseconds with native
    /// CPU and FRAM observation active and an optional Tier-3 C6746 DSP AOT/JIT hook.
    #[cfg(feature = "observer")]
    #[allow(clippy::too_many_lines)]
    pub fn step_ms_observed_with_dsp_aot<'c, 'f, 'a>(
        &mut self,
        ms: u32,
        mut main_obs: Option<&mut H8sxObserver>,
        mut panel_obs: Option<&mut H8sxObserver>,
        mut cpu_sink: Option<&mut (dyn ObsSink + 'c)>,
        mut fram_sink: Option<&mut (dyn FnMut(FramObsEvent) + 'f)>,
        mut dsp_aot: Option<&mut (dyn C674xAotHook + 'a)>,
    ) -> Result<(), BoardFault> {
        let base_slices = if self.slices_per_ms != 0 {
            self.slices_per_ms
        } else {
            16
        };
        let m_insns = if self.main_insns_per_slice != 0 {
            self.main_insns_per_slice
        } else {
            SLICE_INSNS
        };
        let p_insns = if self.panel_insns_per_slice != 0 {
            self.panel_insns_per_slice
        } else {
            SLICE_INSNS
        };

        for _ in 0..ms {
            let mut slices = base_slices;
            let mut split_single = false;
            if slices == 1 && (self.main_mcu.eff_pck() == 0 || self.panel_mcu.eff_pck() == 0) {
                slices = 2;
                split_single = true;
            }

            for s in 0..slices {
                let m_base = if split_single {
                    if s == 0 {
                        m_insns - (m_insns >> 1)
                    } else {
                        m_insns >> 1
                    }
                } else {
                    m_insns
                };
                let p_base = if split_single {
                    if s == 0 {
                        p_insns - (p_insns >> 1)
                    } else {
                        p_insns >> 1
                    }
                } else {
                    p_insns
                };
                let m_slice = self.main_mcu.slice_insns(m_base.max(1));
                let p_slice = self.panel_mcu.slice_insns(p_base.max(1));
                let m_units = self.main_mcu.wdt_units_for_slice(s, slices);
                let p_units = self.panel_mcu.wdt_units_for_slice(s, slices);

                self.latch_1ms_timers(s, slices);
                self.main_mcu
                    .wdt_begin_slice(&self.main_cpu, m_slice, m_units);
                self.panel_mcu
                    .wdt_begin_slice(&self.panel_cpu, p_slice, p_units);

                self.service_pending_timers_observed(
                    main_obs.as_deref_mut(),
                    panel_obs.as_deref_mut(),
                    cpu_sink.as_deref_mut(),
                    fram_sink.as_deref_mut(),
                );
                if cpu_faulted(&self.main_cpu) || cpu_faulted(&self.panel_cpu) {
                    return Err(self.fault_err());
                }

                {
                    let (cpu, mut mbus) = self.split_main_observed(fram_sink.as_deref_mut());
                    let _ = cpu.run_observed(
                        &mut mbus,
                        u64::from(m_slice),
                        main_obs.as_deref_mut(),
                        cpu_sink.as_deref_mut(),
                    );
                }
                {
                    let (cpu, mut pbus) = self.split_panel();
                    let _ = cpu.run_observed(
                        &mut pbus,
                        u64::from(p_slice),
                        panel_obs.as_deref_mut(),
                        cpu_sink.as_deref_mut(),
                    );
                }
                if cpu_faulted(&self.main_cpu) || cpu_faulted(&self.panel_cpu) {
                    return Err(self.fault_err());
                }
                self.step_dsp_slice(s, slices, dsp_aot.as_deref_mut())?;

                self.pump_wires();
                self.service_main_scis_observed(
                    s,
                    slices,
                    main_obs.as_deref_mut(),
                    cpu_sink.as_deref_mut(),
                    fram_sink.as_deref_mut(),
                );
                self.service_panel_sci_observed(
                    slices,
                    panel_obs.as_deref_mut(),
                    cpu_sink.as_deref_mut(),
                );

                if cpu_faulted(&self.main_cpu) || cpu_faulted(&self.panel_cpu) {
                    return Err(self.fault_err());
                }

                let last = s + 1 == slices;
                let main_fault = self.main_mcu.wdt_end_slice(&mut self.main_cpu, last);
                let panel_fault = self.panel_mcu.wdt_end_slice(&mut self.panel_cpu, last);
                if main_fault || panel_fault {
                    return Err(self.fault_err());
                }
            }

            self.sim_ms += 1;
            self.fc50.tick_ms();
            if self.dsp.is_none() {
                self.dsp_mock.tick_ms();
            }
            self.atas_tick_ms();
        }
        Ok(())
    }

    const fn fault_err(&self) -> BoardFault {
        BoardFault::CpuFault {
            main_status: self.main_cpu.status,
            panel_status: self.panel_cpu.status,
        }
    }

    fn service_pending_timers(&mut self) {
        if self.main_tpu0_pending {
            if self.main_mcu.mstp_tpu()
                || (self.main_mcu.io[(IO_TSTR - IO_BASE) as usize] & 0x01) == 0
                || (self.main_mcu.io[(IO_TIER_0 - IO_BASE) as usize] & 0x01) == 0
            {
                self.main_tpu0_pending = false;
            } else {
                let mut cleared = false;
                {
                    let prio = self.main_mcu.irq_prio(&self.main_cpu, IPR_OFF_TPU0, 4);
                    let (cpu, mut mbus) = self.split_main();
                    if cpu.irq(&mut mbus, VEC_TGI0A, prio) {
                        cleared = true;
                    }
                }
                if !cleared && self.main_cpu.status == H8sxStatus::Ok {
                    for _ in 0..IRQ_UNMASK_RETRY_STEPS {
                        if self.run_main_fast(1, None) != H8sxStatus::Ok {
                            break;
                        }
                        if self.main_mcu.mstp_tpu()
                            || (self.main_mcu.io[(IO_TSTR - IO_BASE) as usize] & 0x01) == 0
                            || (self.main_mcu.io[(IO_TIER_0 - IO_BASE) as usize] & 0x01) == 0
                        {
                            cleared = true;
                            break;
                        }
                        let prio = self.main_mcu.irq_prio(&self.main_cpu, IPR_OFF_TPU0, 4);
                        let (cpu, mut mbus) = self.split_main();
                        if cpu.irq(&mut mbus, VEC_TGI0A, prio) {
                            cleared = true;
                            break;
                        }
                    }
                }
                if cleared {
                    self.main_tpu0_pending = false;
                }
            }
        }

        if self.panel_tpu3_pending {
            if self.panel_mcu.mstp_tpu()
                || (self.panel_mcu.io[(IO_TSTR - IO_BASE) as usize] & 0x08) == 0
                || (self.panel_mcu.io[(IO_TIER_3 - IO_BASE) as usize] & 0x01) == 0
            {
                self.panel_tpu3_pending = false;
            } else {
                let mut cleared = false;
                {
                    let prio = self.panel_mcu.irq_prio(&self.panel_cpu, IPR_OFF_TPU3, 0);
                    let (cpu, mut pbus) = self.split_panel();
                    if cpu.irq(&mut pbus, VEC_TGI3A, prio) {
                        cleared = true;
                    }
                }
                if !cleared && self.panel_cpu.status == H8sxStatus::Ok {
                    for _ in 0..IRQ_UNMASK_RETRY_STEPS {
                        if self.run_panel_fast(1) != H8sxStatus::Ok {
                            break;
                        }
                        if self.panel_mcu.mstp_tpu()
                            || (self.panel_mcu.io[(IO_TSTR - IO_BASE) as usize] & 0x08) == 0
                            || (self.panel_mcu.io[(IO_TIER_3 - IO_BASE) as usize] & 0x01) == 0
                        {
                            cleared = true;
                            break;
                        }
                        let prio = self.panel_mcu.irq_prio(&self.panel_cpu, IPR_OFF_TPU3, 0);
                        let (cpu, mut pbus) = self.split_panel();
                        if cpu.irq(&mut pbus, VEC_TGI3A, prio) {
                            cleared = true;
                            break;
                        }
                    }
                }
                if cleared {
                    self.panel_tpu3_pending = false;
                }
            }
        }
    }

    #[cfg(feature = "observer")]
    #[allow(clippy::too_many_lines)]
    fn service_pending_timers_observed<'c, 'f>(
        &mut self,
        mut main_obs: Option<&mut H8sxObserver>,
        mut panel_obs: Option<&mut H8sxObserver>,
        mut cpu_sink: Option<&mut (dyn ObsSink + 'c)>,
        fram_sink: Option<&mut (dyn FnMut(FramObsEvent) + 'f)>,
    ) {
        if self.main_tpu0_pending {
            if self.main_mcu.mstp_tpu()
                || (self.main_mcu.io[(IO_TSTR - IO_BASE) as usize] & 0x01) == 0
                || (self.main_mcu.io[(IO_TIER_0 - IO_BASE) as usize] & 0x01) == 0
            {
                self.main_tpu0_pending = false;
            } else {
                let mut cleared = false;
                {
                    let (cpu, mut mbus) = self.split_main_observed(fram_sink);
                    let mut prio = mbus.mcu.irq_prio(cpu, IPR_OFF_TPU0, 4);
                    if cpu.irq_observed(
                        &mut mbus,
                        VEC_TGI0A,
                        prio,
                        main_obs.as_deref_mut(),
                        cpu_sink.as_deref_mut(),
                    ) {
                        cleared = true;
                    } else if cpu.status == H8sxStatus::Ok {
                        for _ in 0..IRQ_UNMASK_RETRY_STEPS {
                            if cpu.step_observed(
                                &mut mbus,
                                main_obs.as_deref_mut(),
                                cpu_sink.as_deref_mut(),
                            ) != H8sxStatus::Ok
                            {
                                break;
                            }
                            if mbus.mcu.mstp_tpu()
                                || (mbus.mcu.io[(IO_TSTR - IO_BASE) as usize] & 0x01) == 0
                                || (mbus.mcu.io[(IO_TIER_0 - IO_BASE) as usize] & 0x01) == 0
                            {
                                cleared = true;
                                break;
                            }
                            prio = mbus.mcu.irq_prio(cpu, IPR_OFF_TPU0, 4);
                            if cpu.irq_observed(
                                &mut mbus,
                                VEC_TGI0A,
                                prio,
                                main_obs.as_deref_mut(),
                                cpu_sink.as_deref_mut(),
                            ) {
                                cleared = true;
                                break;
                            }
                        }
                    }
                }
                if cleared {
                    self.main_tpu0_pending = false;
                }
            }
        }

        if self.panel_tpu3_pending {
            if self.panel_mcu.mstp_tpu()
                || (self.panel_mcu.io[(IO_TSTR - IO_BASE) as usize] & 0x08) == 0
                || (self.panel_mcu.io[(IO_TIER_3 - IO_BASE) as usize] & 0x01) == 0
            {
                self.panel_tpu3_pending = false;
            } else {
                let mut cleared = false;
                {
                    let (cpu, mut pbus) = self.split_panel();
                    let mut prio = pbus.mcu.irq_prio(cpu, IPR_OFF_TPU3, 0);
                    if cpu.irq_observed(
                        &mut pbus,
                        VEC_TGI3A,
                        prio,
                        panel_obs.as_deref_mut(),
                        cpu_sink.as_deref_mut(),
                    ) {
                        cleared = true;
                    } else if cpu.status == H8sxStatus::Ok {
                        for _ in 0..IRQ_UNMASK_RETRY_STEPS {
                            if cpu.step_observed(
                                &mut pbus,
                                panel_obs.as_deref_mut(),
                                cpu_sink.as_deref_mut(),
                            ) != H8sxStatus::Ok
                            {
                                break;
                            }
                            if pbus.mcu.mstp_tpu()
                                || (pbus.mcu.io[(IO_TSTR - IO_BASE) as usize] & 0x08) == 0
                                || (pbus.mcu.io[(IO_TIER_3 - IO_BASE) as usize] & 0x01) == 0
                            {
                                cleared = true;
                                break;
                            }
                            prio = pbus.mcu.irq_prio(cpu, IPR_OFF_TPU3, 0);
                            if cpu.irq_observed(
                                &mut pbus,
                                VEC_TGI3A,
                                prio,
                                panel_obs.as_deref_mut(),
                                cpu_sink.as_deref_mut(),
                            ) {
                                cleared = true;
                                break;
                            }
                        }
                    }
                }
                if cleared {
                    self.panel_tpu3_pending = false;
                }
            }
        }
    }

    fn service_main_scis(&mut self, s: u32, slices: u32) {
        if cpu_faulted(&self.main_cpu) {
            return;
        }
        if !self.main_mcu.sci_stopped(&self.main_sci5) {
            self.main_sci5.advance_hw(slices);
        }
        if !self.main_mcu.sci_stopped(&self.main_sci2) {
            self.main_sci2.advance_hw(slices);
        }
        if !self.main_mcu.sci_stopped(&self.main_sci4) {
            self.main_sci4.advance_hw(slices);
            if self.main_sci4.baud_accurate {
                self.drain_sci4_tx_to_cat_out();
            }
        }
        if !self.main_mcu.sci_stopped(&self.main_sci6) {
            self.main_sci6.advance_hw(slices);
        }
        let base_idx = ((self.sim_ms as u32).wrapping_add(s)) & 3;
        for k in 0..4u32 {
            let idx = (base_idx + k) & 3;
            let stopped = match idx {
                0 => self.main_mcu.sci_stopped(&self.main_sci5),
                1 => self.main_mcu.sci_stopped(&self.main_sci2),
                2 => self.main_mcu.sci_stopped(&self.main_sci4),
                _ => self.main_mcu.sci_stopped(&self.main_sci6),
            };
            if !stopped && self.try_main_sci_irq(idx) {
                break;
            }
        }
    }

    #[cfg(feature = "observer")]
    fn service_main_scis_observed<'c, 'f>(
        &mut self,
        s: u32,
        slices: u32,
        mut main_obs: Option<&mut H8sxObserver>,
        mut cpu_sink: Option<&mut (dyn ObsSink + 'c)>,
        mut fram_sink: Option<&mut (dyn FnMut(FramObsEvent) + 'f)>,
    ) {
        if cpu_faulted(&self.main_cpu) {
            return;
        }
        if !self.main_mcu.sci_stopped(&self.main_sci5) {
            self.main_sci5.advance_hw(slices);
        }
        if !self.main_mcu.sci_stopped(&self.main_sci2) {
            self.main_sci2.advance_hw(slices);
        }
        if !self.main_mcu.sci_stopped(&self.main_sci4) {
            self.main_sci4.advance_hw(slices);
            if self.main_sci4.baud_accurate {
                self.drain_sci4_tx_to_cat_out();
            }
        }
        if !self.main_mcu.sci_stopped(&self.main_sci6) {
            self.main_sci6.advance_hw(slices);
        }
        let base_idx = ((self.sim_ms as u32).wrapping_add(s)) & 3;
        for k in 0..4u32 {
            let idx = (base_idx + k) & 3;
            let stopped = match idx {
                0 => self.main_mcu.sci_stopped(&self.main_sci5),
                1 => self.main_mcu.sci_stopped(&self.main_sci2),
                2 => self.main_mcu.sci_stopped(&self.main_sci4),
                _ => self.main_mcu.sci_stopped(&self.main_sci6),
            };
            if !stopped
                && self.try_main_sci_irq_observed(
                    idx,
                    main_obs.as_deref_mut(),
                    cpu_sink.as_deref_mut(),
                    fram_sink.as_deref_mut(),
                )
            {
                break;
            }
        }
    }

    fn main_sci_ref(&self, idx: u32) -> &Sci {
        match idx {
            0 => &self.main_sci5,
            1 => &self.main_sci2,
            2 => &self.main_sci4,
            _ => &self.main_sci6,
        }
    }

    #[allow(clippy::similar_names)]
    fn try_main_sci_irq(&mut self, idx: u32) -> bool {
        if cpu_faulted(&self.main_cpu) {
            return false;
        }
        let (vec_rxi, vec_txi, ipr_off, ipr_shift) = {
            let s = self.main_sci_ref(idx);
            (s.vec_rxi, s.vec_txi, s.ipr_offset, s.ipr_shift)
        };
        if (self.main_sci_ref(idx).scr & SCI_SCR_RIE) != 0
            && (self.main_sci_ref(idx).ssr & SCI_SSR_RDRF) != 0
        {
            let prio = self.main_mcu.irq_prio(&self.main_cpu, ipr_off, ipr_shift);
            {
                let (cpu, mut mbus) = self.split_main();
                if cpu.irq(&mut mbus, vec_rxi, prio) {
                    return true;
                }
            }
            if self.main_cpu.status == H8sxStatus::Ok {
                for _ in 0..IRQ_UNMASK_RETRY_STEPS {
                    if self.run_main_fast(1, None) != H8sxStatus::Ok {
                        return false;
                    }
                    let s = self.main_sci_ref(idx);
                    if (s.scr & SCI_SCR_RIE) == 0 || (s.ssr & SCI_SSR_RDRF) == 0 {
                        break;
                    }
                    let prio = self.main_mcu.irq_prio(&self.main_cpu, ipr_off, ipr_shift);
                    let (cpu, mut mbus) = self.split_main();
                    if cpu.irq(&mut mbus, vec_rxi, prio) {
                        return true;
                    }
                }
            }
        }
        if (self.main_sci_ref(idx).scr & SCI_SCR_TIE) != 0
            && (self.main_sci_ref(idx).ssr & SCI_SSR_TDRE) != 0
        {
            let prio = self.main_mcu.irq_prio(&self.main_cpu, ipr_off, ipr_shift);
            {
                let (cpu, mut mbus) = self.split_main();
                if cpu.irq(&mut mbus, vec_txi, prio) {
                    return true;
                }
            }
            if self.main_cpu.status == H8sxStatus::Ok {
                for _ in 0..IRQ_UNMASK_RETRY_STEPS {
                    if self.run_main_fast(1, None) != H8sxStatus::Ok {
                        return false;
                    }
                    let s = self.main_sci_ref(idx);
                    if (s.scr & SCI_SCR_TIE) == 0 || (s.ssr & SCI_SSR_TDRE) == 0 {
                        break;
                    }
                    let prio = self.main_mcu.irq_prio(&self.main_cpu, ipr_off, ipr_shift);
                    let (cpu, mut mbus) = self.split_main();
                    if cpu.irq(&mut mbus, vec_txi, prio) {
                        return true;
                    }
                }
            }
        }
        false
    }

    #[cfg(feature = "observer")]
    #[allow(clippy::similar_names)]
    fn try_main_sci_irq_observed<'c, 'f>(
        &mut self,
        idx: u32,
        mut main_obs: Option<&mut H8sxObserver>,
        mut cpu_sink: Option<&mut (dyn ObsSink + 'c)>,
        fram_sink: Option<&mut (dyn FnMut(FramObsEvent) + 'f)>,
    ) -> bool {
        if cpu_faulted(&self.main_cpu) {
            return false;
        }
        let (cpu, mut mbus) = self.split_main_observed(fram_sink);
        let (vec_rxi, vec_txi, ipr_off, ipr_shift) = {
            let s = mbus.sci_by_idx(idx);
            (s.vec_rxi, s.vec_txi, s.ipr_offset, s.ipr_shift)
        };
        if (mbus.sci_by_idx(idx).scr & SCI_SCR_RIE) != 0
            && (mbus.sci_by_idx(idx).ssr & SCI_SSR_RDRF) != 0
        {
            let mut prio = mbus.mcu.irq_prio(cpu, ipr_off, ipr_shift);
            if cpu.irq_observed(
                &mut mbus,
                vec_rxi,
                prio,
                main_obs.as_deref_mut(),
                cpu_sink.as_deref_mut(),
            ) {
                return true;
            }
            if cpu.status == H8sxStatus::Ok {
                for _ in 0..IRQ_UNMASK_RETRY_STEPS {
                    if cpu.step_observed(
                        &mut mbus,
                        main_obs.as_deref_mut(),
                        cpu_sink.as_deref_mut(),
                    ) != H8sxStatus::Ok
                    {
                        return false;
                    }
                    let s = mbus.sci_by_idx(idx);
                    if (s.scr & SCI_SCR_RIE) == 0 || (s.ssr & SCI_SSR_RDRF) == 0 {
                        break;
                    }
                    prio = mbus.mcu.irq_prio(cpu, ipr_off, ipr_shift);
                    if cpu.irq_observed(
                        &mut mbus,
                        vec_rxi,
                        prio,
                        main_obs.as_deref_mut(),
                        cpu_sink.as_deref_mut(),
                    ) {
                        return true;
                    }
                }
            }
        }
        if (mbus.sci_by_idx(idx).scr & SCI_SCR_TIE) != 0
            && (mbus.sci_by_idx(idx).ssr & SCI_SSR_TDRE) != 0
        {
            let mut prio = mbus.mcu.irq_prio(cpu, ipr_off, ipr_shift);
            if cpu.irq_observed(
                &mut mbus,
                vec_txi,
                prio,
                main_obs.as_deref_mut(),
                cpu_sink.as_deref_mut(),
            ) {
                return true;
            }
            if cpu.status == H8sxStatus::Ok {
                for _ in 0..IRQ_UNMASK_RETRY_STEPS {
                    if cpu.step_observed(
                        &mut mbus,
                        main_obs.as_deref_mut(),
                        cpu_sink.as_deref_mut(),
                    ) != H8sxStatus::Ok
                    {
                        return false;
                    }
                    let s = mbus.sci_by_idx(idx);
                    if (s.scr & SCI_SCR_TIE) == 0 || (s.ssr & SCI_SSR_TDRE) == 0 {
                        break;
                    }
                    prio = mbus.mcu.irq_prio(cpu, ipr_off, ipr_shift);
                    if cpu.irq_observed(
                        &mut mbus,
                        vec_txi,
                        prio,
                        main_obs.as_deref_mut(),
                        cpu_sink.as_deref_mut(),
                    ) {
                        return true;
                    }
                }
            }
        }
        false
    }

    #[allow(clippy::similar_names)]
    fn service_panel_sci(&mut self, slices: u32) {
        if self.panel_mcu.mstp_sci4() || cpu_faulted(&self.panel_cpu) {
            return;
        }
        self.panel_sci4.advance_hw(slices);
        let (vec_rxi, vec_txi, ipr_off, ipr_shift) = (
            self.panel_sci4.vec_rxi,
            self.panel_sci4.vec_txi,
            self.panel_sci4.ipr_offset,
            self.panel_sci4.ipr_shift,
        );
        if (self.panel_sci4.scr & SCI_SCR_RIE) != 0 && (self.panel_sci4.ssr & SCI_SSR_RDRF) != 0 {
            let prio = self.panel_mcu.irq_prio(&self.panel_cpu, ipr_off, ipr_shift);
            {
                let (cpu, mut pbus) = self.split_panel();
                if cpu.irq(&mut pbus, vec_rxi, prio) {
                    return;
                }
            }
            if self.panel_cpu.status == H8sxStatus::Ok {
                for _ in 0..IRQ_UNMASK_RETRY_STEPS {
                    if self.run_panel_fast(1) != H8sxStatus::Ok {
                        return;
                    }
                    if (self.panel_sci4.scr & SCI_SCR_RIE) == 0
                        || (self.panel_sci4.ssr & SCI_SSR_RDRF) == 0
                    {
                        break;
                    }
                    let prio = self.panel_mcu.irq_prio(&self.panel_cpu, ipr_off, ipr_shift);
                    let (cpu, mut pbus) = self.split_panel();
                    if cpu.irq(&mut pbus, vec_rxi, prio) {
                        return;
                    }
                }
            }
        }
        if (self.panel_sci4.scr & SCI_SCR_TIE) != 0 && (self.panel_sci4.ssr & SCI_SSR_TDRE) != 0 {
            let prio = self.panel_mcu.irq_prio(&self.panel_cpu, ipr_off, ipr_shift);
            {
                let (cpu, mut pbus) = self.split_panel();
                if cpu.irq(&mut pbus, vec_txi, prio) {
                    return;
                }
            }
            if self.panel_cpu.status == H8sxStatus::Ok {
                for _ in 0..IRQ_UNMASK_RETRY_STEPS {
                    if self.run_panel_fast(1) != H8sxStatus::Ok {
                        return;
                    }
                    if (self.panel_sci4.scr & SCI_SCR_TIE) == 0
                        || (self.panel_sci4.ssr & SCI_SSR_TDRE) == 0
                    {
                        break;
                    }
                    let prio = self.panel_mcu.irq_prio(&self.panel_cpu, ipr_off, ipr_shift);
                    let (cpu, mut pbus) = self.split_panel();
                    if cpu.irq(&mut pbus, vec_txi, prio) {
                        return;
                    }
                }
            }
        }
    }

    #[cfg(feature = "observer")]
    #[allow(clippy::similar_names)]
    fn service_panel_sci_observed<'c>(
        &mut self,
        slices: u32,
        mut panel_obs: Option<&mut H8sxObserver>,
        mut cpu_sink: Option<&mut (dyn ObsSink + 'c)>,
    ) {
        if self.panel_mcu.mstp_sci4() || cpu_faulted(&self.panel_cpu) {
            return;
        }
        self.panel_sci4.advance_hw(slices);
        let (cpu, mut pbus) = self.split_panel();
        let (vec_rxi, vec_txi, ipr_off, ipr_shift) = (
            pbus.sci4.vec_rxi,
            pbus.sci4.vec_txi,
            pbus.sci4.ipr_offset,
            pbus.sci4.ipr_shift,
        );
        if (pbus.sci4.scr & SCI_SCR_RIE) != 0 && (pbus.sci4.ssr & SCI_SSR_RDRF) != 0 {
            let mut prio = pbus.mcu.irq_prio(cpu, ipr_off, ipr_shift);
            if cpu.irq_observed(
                &mut pbus,
                vec_rxi,
                prio,
                panel_obs.as_deref_mut(),
                cpu_sink.as_deref_mut(),
            ) {
                return;
            }
            if cpu.status == H8sxStatus::Ok {
                for _ in 0..IRQ_UNMASK_RETRY_STEPS {
                    if cpu.step_observed(
                        &mut pbus,
                        panel_obs.as_deref_mut(),
                        cpu_sink.as_deref_mut(),
                    ) != H8sxStatus::Ok
                    {
                        return;
                    }
                    if (pbus.sci4.scr & SCI_SCR_RIE) == 0 || (pbus.sci4.ssr & SCI_SSR_RDRF) == 0 {
                        break;
                    }
                    prio = pbus.mcu.irq_prio(cpu, ipr_off, ipr_shift);
                    if cpu.irq_observed(
                        &mut pbus,
                        vec_rxi,
                        prio,
                        panel_obs.as_deref_mut(),
                        cpu_sink.as_deref_mut(),
                    ) {
                        return;
                    }
                }
            }
        }
        if (pbus.sci4.scr & SCI_SCR_TIE) != 0 && (pbus.sci4.ssr & SCI_SSR_TDRE) != 0 {
            let mut prio = pbus.mcu.irq_prio(cpu, ipr_off, ipr_shift);
            if cpu.irq_observed(
                &mut pbus,
                vec_txi,
                prio,
                panel_obs.as_deref_mut(),
                cpu_sink.as_deref_mut(),
            ) {
                return;
            }
            if cpu.status == H8sxStatus::Ok {
                for _ in 0..IRQ_UNMASK_RETRY_STEPS {
                    if cpu.step_observed(
                        &mut pbus,
                        panel_obs.as_deref_mut(),
                        cpu_sink.as_deref_mut(),
                    ) != H8sxStatus::Ok
                    {
                        return;
                    }
                    if (pbus.sci4.scr & SCI_SCR_TIE) == 0 || (pbus.sci4.ssr & SCI_SSR_TDRE) == 0 {
                        break;
                    }
                    prio = pbus.mcu.irq_prio(cpu, ipr_off, ipr_shift);
                    if cpu.irq_observed(
                        &mut pbus,
                        vec_txi,
                        prio,
                        panel_obs.as_deref_mut(),
                        cpu_sink.as_deref_mut(),
                    ) {
                        return;
                    }
                }
            }
        }
    }

    // --- Front-panel & radio control inputs ---

    /// Press or release front-panel/power key `key_id` (`0..14`).
    pub fn set_key(&mut self, key_id: u32, pressed: bool) {
        if key_id >= KEY_COUNT {
            return;
        }
        if pressed {
            self.key_mask |= 1u32 << key_id;
        } else {
            self.key_mask &= !(1u32 << key_id);
        }
    }

    /// Turn the main VFO dial encoder by `delta` counts.
    pub fn turn_main_dial(&mut self, delta: i32) {
        if self.panel_mcu.mstp_tpu() {
            return;
        }
        self.enc1_count = self.enc1_count.wrapping_add(delta as u16);
    }

    /// Turn the MULTI knob by `delta` detents (positive = clockwise / scroll down).
    pub fn turn_multi(&mut self, delta: i32) {
        if self.panel_mcu.mstp_tpu() {
            return;
        }
        self.enc2_count = self.enc2_count.wrapping_sub((delta.wrapping_mul(4)) as u16);
    }

    /// Turn secondary encoder `enc3` (`PANEL 0xfffb26`) by `delta` counts.
    pub fn turn_enc3(&mut self, delta: i32) {
        self.enc3_count = self.enc3_count.wrapping_add(delta as u16);
    }

    /// Set PANEL `AN0` AF/RF/SQL potentiometer ADC value.
    pub fn set_af_pot(&mut self, val: u8) {
        self.panel_adc_an0 = val;
    }

    /// Set `MAIN AN5` (`REM` / FH-2 remote keypad ladder) ADC sample (`0` = idle).
    pub fn set_rem_adc(&mut self, val: u8) {
        self.adc_rem = val;
    }

    /// Return the current `MAIN AN5` (`REM` / FH-2 remote keypad ladder) ADC sample.
    #[must_use]
    pub const fn rem_adc(&self) -> u8 {
        self.adc_rem
    }

    /// Set microphone and rear-data PTT inputs.
    pub fn set_ptt(&mut self, mic_ptt: bool, data_ptt: bool) {
        self.mic_ptt = mic_ptt;
        self.data_ptt = data_ptt;
    }

    /// Set CW paddle dot/dash and external `TX-REQ` inputs.
    pub fn set_cw_key(&mut self, dot: bool, dash: bool, tx_req: bool) {
        self.cw_dot = dot;
        self.cw_dash = dash;
        self.tx_req = tx_req;
    }

    /// Attach or detach the virtual FC-50 external antenna tuner on `MAIN SCI6`.
    pub fn set_fc50(&mut self, attached: bool, wait_ms: u32) {
        let prev = self.fc50.attached;
        self.fc50.attached = attached;
        self.fc50.wait_ms = wait_ms;
        if !self.fc50.attached {
            self.fc50.rx_len = 0;
            self.fc50.wait_active = false;
            self.fc50.tuning = false;
            self.fc50.announced = false;
            self.fc50.pending_done_ms = 0;
            self.fc50.tx_head = 0;
            self.fc50.tx_tail = 0;
            self.fc50.tx_count = 0;
        } else if !prev {
            self.fc50.announced = false;
        }
        self.fc50.update_swr();
    }

    /// Configure the virtual FC-50 load SWR and relay tune duration.
    pub fn set_fc50_load(&mut self, antenna_swr10: u8, matched_swr10: u8, tune_ms: u32) {
        self.fc50.antenna_swr10 = antenna_swr10;
        self.fc50.matched_swr10 = if matched_swr10 >= 10 {
            matched_swr10
        } else {
            11
        };
        self.fc50.tune_ms = tune_ms;
        self.fc50.update_swr();
    }

    /// Configure the virtual ATAS-120A motorized whip antenna.
    pub fn set_atas(
        &mut self,
        attached: bool,
        pos_um: i32,
        min_swr10: u8,
        coast_ms: u32,
        overcurrent: bool,
    ) {
        self.atas.attached = attached;
        if pos_um >= 0 {
            self.atas.pos_um = pos_um.min(ATAS_POS_MAX_UM);
        }
        if min_swr10 >= 10 {
            self.atas.min_swr10 = min_swr10.min(99);
        }
        self.atas.coast_ms = coast_ms;
        self.atas.overcurrent = overcurrent;
        if !self.atas.attached {
            self.atas.motor_dir = ATAS_MOTOR_STOP;
            self.atas.vel_nm_ms = 0;
        }
        let freq_hz = self.active_tx_freq_hz();
        self.atas.target_um = atas_resonant_pos_um(freq_hz);
        self.atas.swr10 = atas_compute_swr10(self.atas.pos_um, freq_hz, self.atas.min_swr10);
    }

    /// Enable or disable synthetic HF beacons on `MAIN AN3` during scope sweeps.
    pub fn set_rf_scope(&mut self, enabled: bool) {
        self.rf_scope_enabled = enabled;
    }

    /// Synchronizes live radio tuning/mode state into an attached [`DspAudioEngine`] (if enabled)
    /// and updates [`Self::rf_scope_override`] from its live stereo I/Q FFT spectrum.
    pub fn sync_dsp_audio_params(&mut self) {
        if self.dsp.is_none() {
            self.rf_scope_override = None;
            return;
        }
        let vfo_hz = self.active_vfo_hz();
        let scope_active = self.scope_active();
        let tx_active =
            self.dsp_mock.state.tx_active != 0 || (self.read_main_ram(0x00ff_2011) & 0x80) != 0;
        let rx_mode = self.dsp_mock.state.rx_mode;
        let rx_if_shift_hz = self.dsp_mock.rx_if_shift_hz();
        let tx_mode = self.dsp_mock.state.tx_mode;
        let tx_if_shift_hz = self.dsp_mock.tx_if_shift_hz();
        let cw_pitch_hz = self.dsp_mock.state.cw_pitch_10hz.saturating_mul(10);
        let mut next_scope = None;
        if let Some(dsp) = self.dsp.as_deref_mut()
            && let Some(eng) = dsp
                .state
                .audio_handler
                .as_deref_mut()
                .and_then(|h| h.as_any_mut())
                .and_then(|a| a.downcast_mut::<DspAudioEngine>())
            && eng.is_enabled()
        {
            eng.set_radio_params(RadioAudioParams {
                vfo_hz,
                rx_mode,
                rx_if_shift_hz,
                tx_mode,
                tx_if_shift_hz,
                cw_pitch_hz: if cw_pitch_hz == 0 { 700 } else { cw_pitch_hz },
                tx_active,
                scope_active,
            });
            next_scope = eng.iq_scope_spectrum();
        }
        self.rf_scope_override = next_scope;
    }

    /// Set WDT timeout overrides in ms (`0` = hardware `TCSR.CKS` timing).
    pub fn set_wdt_timeout(&mut self, main_timeout_ms: u32, panel_timeout_ms: u32) {
        self.main_mcu.wdt.timeout_ms = main_timeout_ms;
        self.panel_mcu.wdt.timeout_ms = panel_timeout_ms;
    }

    /// Set virtual RX/TX meter and ADC samples.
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
    ) {
        self.dsp_mock.state.smeter_raw = smeter_strength_to_dsp_raw(smeter_raw);
        self.dsp_mock.state.tx_comp_raw = tx_comp_raw;
        if let Some(dsp) = self.dsp.as_deref_mut() {
            dsp.state.mock_adc_sample = u32::from(smeter_raw) << 2;
        }
        self.adc_fm_smeter = smeter_raw;
        self.adc_vdd = vdd_adc;
        self.adc_fwd_power = fwd_power_adc;
        self.adc_rev_power = rev_power_adc;
        self.adc_alc = alc_adc;
        self.adc_id_current = id_adc;
    }

    /// Configure mock DVS playback duration and empty-slot mask.
    pub fn set_dvs_playback(&mut self, duration_ms: u32, empty_mask: u8) {
        self.dsp_mock.set_dvs_playback(duration_ms, empty_mask);
    }

    /// Configure a single mock DVS channel (`0..5`).
    pub fn set_dvs_channel(&mut self, ch: u8, duration_ms: u32, empty: bool) {
        self.dsp_mock.set_dvs_channel(ch, duration_ms, empty);
    }

    // --- Virtual CAT UART (MAIN SCI4) ---

    /// Enable or disable baud-accurate `MAIN SCI4` (CAT) UART pacing.
    ///
    /// When `false` (default), `MAIN SCI4` transfers one byte per simulation slice
    /// (~16 bytes/ms) for fast acceptance testing. When `true`, `RX` and `TX` byte
    /// delivery honors the programmed `SMR`/`BRR` bit rate and frame width
    /// (e.g., 4800–38400 bps 8N2). Preserved across [`Self::reset`].
    pub fn set_cat_baud_accurate(&mut self, enabled: bool) {
        if self.main_sci4.baud_accurate != enabled && self.main_sci4.tx_busy {
            if self.main_sci4.baud_accurate && (self.main_sci4.scr & SCI_SCR_TE) != 0 {
                // Flush the latched in-flight TX byte when leaving baud-accurate mode.
                self.main_sci4.push_tx(self.main_sci4.tx_shift);
                if !self.main_mcu.mstp_sci4() {
                    self.drain_sci4_tx_to_cat_out();
                }
            }
            // Complete the in-flight TX byte cleanly so enabling baud-accurate mode
            // never re-enqueues a fast-mode byte that was already pushed to tx_fifo.
            self.main_sci4.tx_busy = false;
            self.main_sci4.ssr |= SCI_SSR_TDRE | SCI_SSR_TEND;
        }
        self.main_sci4.baud_accurate = enabled;
        self.main_sci4.rx_baud_acc = 0;
        self.main_sci4.tx_baud_acc = 0;
    }

    /// Return whether baud-accurate `MAIN SCI4` (CAT) pacing is enabled.
    #[must_use]
    pub const fn cat_baud_accurate(&self) -> bool {
        self.main_sci4.baud_accurate
    }

    /// Return the effective programmed `MAIN SCI4` (CAT) bit rate in bits per second.
    #[must_use]
    pub const fn cat_baud_rate_bps(&self) -> u32 {
        self.main_sci4.baud_rate_bps()
    }

    /// Write raw ASCII bytes into `MAIN SCI4` CAT RX FIFO.
    pub fn cat_write(&mut self, data: &[u8]) -> usize {
        if self.main_mcu.mstp_sci4() {
            return data.len();
        }
        let mut written = 0;
        for &b in data {
            if !self.main_sci4.push_rx(b) {
                break;
            }
            written += 1;
        }
        written
    }

    /// Read raw ASCII bytes emitted by `MAIN SCI4` CAT TX.
    pub fn cat_read(&mut self, out: &mut [u8]) -> usize {
        let mut n = 0;
        while n < out.len() && self.cat_out_count > 0 {
            out[n] = self.cat_out[usize::from(self.cat_out_head)];
            self.cat_out_head = ((usize::from(self.cat_out_head) + 1) % CAT_FIFO_SIZE) as u16;
            self.cat_out_count -= 1;
            n += 1;
        }
        n
    }

    // --- Direct PANEL wire helpers (for custom Rust control heads / ft891-radiosim) ---

    /// Read bytes transmitted by `MAIN SCI5` toward the control head (`panel_sci4.rx_fifo`).
    pub fn panel_wire_read(&mut self, out: &mut [u8]) -> usize {
        let mut n = 0;
        while n < out.len() {
            let Some(b) = self.panel_sci4.pop_rx() else {
                break;
            };
            out[n] = b;
            n += 1;
        }
        n
    }

    /// Write bytes from a custom control head toward `MAIN SCI5` (`panel_sci4.tx_fifo`).
    pub fn panel_wire_write(&mut self, data: &[u8]) -> usize {
        let mut n = 0;
        for &b in data {
            if !self.panel_sci4.push_tx_raw(b) {
                break;
            }
            n += 1;
        }
        n
    }

    /// Returns `true` once `MAIN` has asserted `PON` (`PH6`) and enabled `SCI5` RX.
    #[must_use]
    pub const fn is_panel_powered(&self) -> bool {
        (self.main_mcu.io[(0x00ff_fba4 - IO_BASE) as usize] & 0x40) != 0
            && (self.main_sci5.scr & 0x10) != 0
    }

    // --- Live outputs & memory inspection ---

    /// Returns a slice view of PANEL's 960-byte LCD framebuffer (`0xff24f6..=0xff28b5`).
    #[must_use]
    pub fn lcd_framebuffer(&self) -> &[u8] {
        let start = (LCD_FB_ADDR - RAM_BASE) as usize;
        &self.panel_mcu.ram[start..start + LCD_FB_SIZE]
    }

    /// Returns PANEL LED output latch (`0xfffba6`).
    #[must_use]
    pub const fn panel_leds(&self) -> u8 {
        self.panel_mcu.io[(IO_PANEL_LEDS - IO_BASE) as usize]
    }

    /// Decodes active DDS key-beep / CW sidetone frequency in Hz (`0` when silent).
    #[must_use]
    pub fn sidetone_hz(&self) -> u16 {
        let m = &self.main_mcu;
        if m.mstp_tpu()
            || (m.io[(IO_TSTR - IO_BASE) as usize] & 0x08) == 0
            || (m.io[(IO_TIER_3 - IO_BASE) as usize] & 0x01) == 0
            || m.ram[(0x00ff_2471 - RAM_BASE) as usize] == 2
        {
            return 0;
        }
        let step = u16::from_be_bytes([
            m.ram[(0x00ff_2462 - RAM_BASE) as usize],
            m.ram[(0x00ff_2463 - RAM_BASE) as usize],
        ]);
        if step == 0 {
            return 0;
        }
        let pck = m.eff_pck();
        let sample_hz = if pck == 0 {
            10_840u32 << 1
        } else {
            10_840u32 >> (pck - 1)
        };
        ((u32::from(step) * sample_hz + 32_768) >> 16) as u16
    }

    /// Reads one byte from `MAIN` internal RAM (`0xff2000..=0xffbfff`), or `0` if out of range.
    #[must_use]
    pub const fn read_main_ram(&self, addr: u32) -> u8 {
        if addr < RAM_BASE || addr >= RAM_BASE + RAM_SIZE as u32 {
            return 0;
        }
        self.main_mcu.ram[(addr - RAM_BASE) as usize]
    }

    /// Reads one byte from `PANEL` internal RAM (`0xff2000..=0xffbfff`), or `0` if out of range.
    #[must_use]
    pub const fn read_panel_ram(&self, addr: u32) -> u8 {
        if addr < RAM_BASE || addr >= RAM_BASE + RAM_SIZE as u32 {
            return 0;
        }
        self.panel_mcu.ram[(addr - RAM_BASE) as usize]
    }

    /// Reads one byte from the attached DSP L2 RAM (`0x1180_0000..0x1184_0000`), or `0`.
    #[must_use]
    pub fn read_dsp_l2(&self, addr: u32) -> u8 {
        self.dsp.as_deref().map_or(0, |d| d.read_l2(addr))
    }

    /// Reads the raw stored byte in `MAIN`'s `io_ext` or `io` backing array (not a bus read).
    #[must_use]
    pub const fn main_io_shadow(&self, addr: u32) -> u8 {
        if addr >= IO_EXT_BASE && addr < IO_EXT_BASE + IO_EXT_SIZE as u32 {
            return self.main_mcu.io_ext[(addr - IO_EXT_BASE) as usize];
        }
        if addr >= IO_BASE && addr < IO_BASE + IO_SIZE as u32 {
            return self.main_mcu.io[(addr - IO_BASE) as usize];
        }
        0
    }

    // --- Direct bus read/write helpers for tests & frontends ---

    /// Performs an 8-bit bus read on the `MAIN` MCU bus.
    pub fn main_bus_read8(&mut self, addr: u32) -> u8 {
        let (_, mut bus) = self.split_main();
        crate::h8sx::read8(&mut bus, addr)
    }

    /// Performs a 16-bit big-endian bus read on the `MAIN` MCU bus.
    pub fn main_bus_read16(&mut self, addr: u32) -> u16 {
        let (_, mut bus) = self.split_main();
        crate::h8sx::read16(&mut bus, addr)
    }

    /// Performs an 8-bit bus write on the `MAIN` MCU bus.
    pub fn main_bus_write8(&mut self, addr: u32, val: u8) {
        let (cpu, mut bus) = self.split_main();
        cpu.write8_cpu(&mut bus, addr, val);
    }

    /// Performs a 16-bit big-endian bus write on the `MAIN` MCU bus.
    pub fn main_bus_write16(&mut self, addr: u32, val: u16) {
        let (cpu, mut bus) = self.split_main();
        cpu.write16_cpu(&mut bus, addr, val);
    }

    /// Performs an 8-bit bus read on the `PANEL` MCU bus.
    pub fn panel_bus_read8(&mut self, addr: u32) -> u8 {
        let (_, mut bus) = self.split_panel();
        crate::h8sx::read8(&mut bus, addr)
    }

    /// Performs a 16-bit big-endian bus read on the `PANEL` MCU bus.
    pub fn panel_bus_read16(&mut self, addr: u32) -> u16 {
        let (_, mut bus) = self.split_panel();
        crate::h8sx::read16(&mut bus, addr)
    }

    /// Performs an 8-bit bus write on the `PANEL` MCU bus.
    pub fn panel_bus_write8(&mut self, addr: u32, val: u8) {
        let (cpu, mut bus) = self.split_panel();
        cpu.write8_cpu(&mut bus, addr, val);
    }

    /// Performs a 16-bit big-endian bus write on the `PANEL` MCU bus.
    pub fn panel_bus_write16(&mut self, addr: u32, val: u16) {
        let (cpu, mut bus) = self.split_panel();
        cpu.write16_cpu(&mut bus, addr, val);
    }

    // --- Internal split-borrow bus constructors ---

    fn split_main(&mut self) -> (&mut H8sxCpu, MainBus<'_, '_, '_, '_, '_>) {
        self.split_main_with_dsp_aot(None)
    }

    fn split_main_with_dsp_aot<'a, 'h, 'ah>(
        &'a mut self,
        dsp_aot: Option<&'h mut (dyn C674xAotHook + 'ah)>,
    ) -> (&'a mut H8sxCpu, MainBus<'a, 'a, 'a, 'h, 'ah>) {
        (
            &mut self.main_cpu,
            MainBus {
                mcu: &mut self.main_mcu,
                fram: &mut self.fram,
                sci5: &mut self.main_sci5,
                sci2: &mut self.main_sci2,
                sci4: &mut self.main_sci4,
                sci6: &mut self.main_sci6,
                fc50: &self.fc50,
                atas: &self.atas,
                dc_power_good: self.dc_power_good,
                key_mask: self.key_mask,
                mic_ptt: self.mic_ptt,
                data_ptt: self.data_ptt,
                cw_dot: self.cw_dot,
                cw_dash: self.cw_dash,
                tx_req: self.tx_req,
                adc_alc: self.adc_alc,
                adc_rev_power: self.adc_rev_power,
                adc_fwd_power: self.adc_fwd_power,
                adc_fm_smeter: self.adc_fm_smeter,
                adc_id_current: self.adc_id_current,
                adc_vdd: self.adc_vdd,
                adc_rem: self.adc_rem,
                rf_scope_enabled: self.rf_scope_enabled,
                rf_scope_override: self.rf_scope_override,
                sim_ms: self.sim_ms,
                fast_bus_enabled: self.fast_bus_enabled,
                dsp: self.dsp.as_deref_mut(),
                dsp_aot,
                dsp_entry_pc: self.dsp_entry_pc,
                dsp_in_reset: &mut self.dsp_in_reset,
                dsp_f0_pending: &mut self.dsp_f0_pending,
                dsp_rx_unmuted: self.dsp_rx_unmuted,
                dsp_sync_slices: &mut self.dsp_sync_slices,
                dsp_target_cycles: &mut self.dsp_target_cycles,
                p17_override: None,
                port1_read: false,
                #[cfg(feature = "observer")]
                fram_sink: None,
                #[cfg(not(feature = "observer"))]
                _marker: core::marker::PhantomData,
            },
        )
    }

    #[cfg(feature = "observer")]
    fn split_main_observed<'a, 'f, 'o>(
        &'a mut self,
        fram_sink: Option<&'f mut (dyn FnMut(FramObsEvent) + 'o)>,
    ) -> (&'a mut H8sxCpu, MainBus<'a, 'f, 'o, 'a, 'a>) {
        (
            &mut self.main_cpu,
            MainBus {
                mcu: &mut self.main_mcu,
                fram: &mut self.fram,
                sci5: &mut self.main_sci5,
                sci2: &mut self.main_sci2,
                sci4: &mut self.main_sci4,
                sci6: &mut self.main_sci6,
                fc50: &self.fc50,
                atas: &self.atas,
                dc_power_good: self.dc_power_good,
                key_mask: self.key_mask,
                mic_ptt: self.mic_ptt,
                data_ptt: self.data_ptt,
                cw_dot: self.cw_dot,
                cw_dash: self.cw_dash,
                tx_req: self.tx_req,
                adc_alc: self.adc_alc,
                adc_rev_power: self.adc_rev_power,
                adc_fwd_power: self.adc_fwd_power,
                adc_fm_smeter: self.adc_fm_smeter,
                adc_id_current: self.adc_id_current,
                adc_vdd: self.adc_vdd,
                adc_rem: self.adc_rem,
                rf_scope_enabled: self.rf_scope_enabled,
                rf_scope_override: self.rf_scope_override,
                sim_ms: self.sim_ms,
                fast_bus_enabled: self.fast_bus_enabled,
                dsp: self.dsp.as_deref_mut(),
                dsp_aot: None,
                dsp_entry_pc: self.dsp_entry_pc,
                dsp_in_reset: &mut self.dsp_in_reset,
                dsp_f0_pending: &mut self.dsp_f0_pending,
                dsp_rx_unmuted: self.dsp_rx_unmuted,
                dsp_sync_slices: &mut self.dsp_sync_slices,
                dsp_target_cycles: &mut self.dsp_target_cycles,
                p17_override: None,
                port1_read: false,
                fram_sink,
            },
        )
    }

    fn split_panel(&mut self) -> (&mut H8sxCpu, PanelBus<'_>) {
        (
            &mut self.panel_cpu,
            PanelBus {
                mcu: &mut self.panel_mcu,
                sci4: &mut self.panel_sci4,
                enc1_count: &mut self.enc1_count,
                enc2_count: &mut self.enc2_count,
                enc3_count: &mut self.enc3_count,
                lcd_write_count: &mut self.lcd_write_count,
                dc_power_good: self.dc_power_good,
                key_mask: self.key_mask,
                panel_adc_an0: self.panel_adc_an0,
                fast_bus_enabled: self.fast_bus_enabled,
            },
        )
    }
}

fn dsp_reset_attached_parts(
    d: &mut DspBoard,
    entry_pc: u32,
    rx_unmuted: bool,
    target_cycles: &mut u64,
    f0_pending: &mut u8,
    sync_slices: &mut u8,
) {
    let guard_enabled = d.state.dvs_flash_guard;
    let cfi_enabled = d.state.dvs_cfi_enabled;
    let guard_pc_count = usize::from(d.state.dvs_writer_pc_count).min(DSP_MAX_GUARD_PCS);
    let mut guard_pcs = [0u32; DSP_MAX_GUARD_PCS];
    guard_pcs[..guard_pc_count].copy_from_slice(&d.state.dvs_writer_pcs[..guard_pc_count]);
    let saved_audio = d.state.audio_handler.take();
    let mock_adc = d.state.mock_adc_sample;
    let t2_presc = d.state.timer2_prescale;
    let tx_tog = d.state.tx_toggle_enabled;
    let tx_s = d.state.tx_toggle_start_int5;
    let tx_e = d.state.tx_toggle_end_int5;
    let saved_aot_active = d.cpu.aot_active;
    let saved_aot_code_page_mask = d.cpu.aot_code_page_mask;

    d.reset();

    d.cpu.aot_active = saved_aot_active;
    d.cpu.aot_code_page_mask = saved_aot_code_page_mask;
    d.cpu.pc = if entry_pc != 0 {
        entry_pc
    } else {
        DSP_ADDR_ENTRY
    };
    d.set_dvs_writer_pcs(&guard_pcs[..guard_pc_count]);
    d.set_dvs_flash_guard(guard_enabled);
    d.set_dvs_cfi(cfi_enabled);
    d.state.audio_handler = saved_audio;
    d.set_rx_unmuted(rx_unmuted);
    d.state.mock_adc_sample = mock_adc;
    d.state.timer2_prescale = if t2_presc != 0 { t2_presc } else { 1 };
    if tx_tog {
        d.set_tx_toggle(tx_s, tx_e);
    }
    *target_cycles = 0;
    *f0_pending = 0;
    *sync_slices = 0;
}

#[allow(clippy::struct_excessive_bools)]
struct MainBus<'a, 'f, 'o, 'h, 'ah> {
    mcu: &'a mut McuState,
    fram: &'a mut Fram,
    sci5: &'a mut Sci,
    sci2: &'a mut Sci,
    sci4: &'a mut Sci,
    sci6: &'a mut Sci,
    fc50: &'a Fc50,
    atas: &'a Atas,
    dc_power_good: bool,
    key_mask: u32,
    mic_ptt: bool,
    data_ptt: bool,
    cw_dot: bool,
    cw_dash: bool,
    tx_req: bool,
    adc_alc: u8,
    adc_rev_power: u8,
    adc_fwd_power: u8,
    adc_fm_smeter: u8,
    adc_id_current: u8,
    adc_vdd: u8,
    adc_rem: u8,
    rf_scope_enabled: bool,
    rf_scope_override: Option<RfScopeSpectrum>,
    sim_ms: u64,
    fast_bus_enabled: bool,
    dsp: Option<&'a mut DspBoard>,
    dsp_aot: Option<&'h mut (dyn C674xAotHook + 'ah)>,
    dsp_entry_pc: u32,
    dsp_in_reset: &'a mut bool,
    dsp_f0_pending: &'a mut u8,
    dsp_rx_unmuted: bool,
    dsp_sync_slices: &'a mut u8,
    dsp_target_cycles: &'a mut u64,
    p17_override: Option<u8>,
    port1_read: bool,
    #[cfg(feature = "observer")]
    fram_sink: Option<&'f mut (dyn FnMut(FramObsEvent) + 'o)>,
    #[cfg(not(feature = "observer"))]
    _marker: core::marker::PhantomData<(&'f (), &'o ())>,
}

impl MainBus<'_, '_, '_, '_, '_> {
    #[cfg(feature = "observer")]
    fn sci_by_idx(&self, idx: u32) -> &Sci {
        match idx {
            0 => self.sci5,
            1 => self.sci2,
            2 => self.sci4,
            _ => self.sci6,
        }
    }

    fn find_sci(&self, addr: u32) -> Option<(&Sci, u32)> {
        if addr >= self.sci5.base_addr && addr < self.sci5.base_addr + 7 {
            return Some((self.sci5, addr - self.sci5.base_addr));
        }
        if addr >= self.sci2.base_addr && addr < self.sci2.base_addr + 7 {
            return Some((self.sci2, addr - self.sci2.base_addr));
        }
        if addr >= self.sci4.base_addr && addr < self.sci4.base_addr + 7 {
            return Some((self.sci4, addr - self.sci4.base_addr));
        }
        if addr >= self.sci6.base_addr && addr < self.sci6.base_addr + 7 {
            return Some((self.sci6, addr - self.sci6.base_addr));
        }
        None
    }

    fn find_sci_mut(&mut self, addr: u32) -> Option<(&mut Sci, u32)> {
        if addr >= self.sci5.base_addr && addr < self.sci5.base_addr + 7 {
            let off = addr - self.sci5.base_addr;
            return Some((self.sci5, off));
        }
        if addr >= self.sci2.base_addr && addr < self.sci2.base_addr + 7 {
            let off = addr - self.sci2.base_addr;
            return Some((self.sci2, off));
        }
        if addr >= self.sci4.base_addr && addr < self.sci4.base_addr + 7 {
            let off = addr - self.sci4.base_addr;
            return Some((self.sci4, off));
        }
        if addr >= self.sci6.base_addr && addr < self.sci6.base_addr + 7 {
            let off = addr - self.sci6.base_addr;
            return Some((self.sci6, off));
        }
        None
    }

    fn handle_adc_start(&mut self, adcsr: u8) {
        let mut ch = [0u8; 8];
        let tx_active = (self.mcu.ram[(0x00ff_2011 - RAM_BASE) as usize] & 0x80) != 0;
        let scope_active = self.mcu.ram[(0x00ff_8a57 - RAM_BASE) as usize];
        ch[0] = self.adc_alc;
        if tx_active && self.atas.attached {
            ch[2] = self.adc_fwd_power;
            ch[1] = rev_adc_for_swr10(self.mcu, self.adc_fwd_power, self.atas.swr10);
        } else if tx_active && self.fc50.attached && self.fc50.antenna_swr10 >= 10 {
            ch[2] = self.adc_fwd_power;
            ch[1] = rev_adc_for_swr10(self.mcu, self.adc_fwd_power, self.fc50.swr10);
        } else {
            ch[1] = self.adc_rev_power;
            ch[2] = if tx_active {
                self.adc_fwd_power
            } else {
                self.adc_fm_smeter
            };
        }
        if self.rf_scope_enabled && !tx_active && scope_active != 0 {
            let o = (0x00ff_8a3c - RAM_BASE) as usize;
            let freq_hz = u32::from_be_bytes([
                self.mcu.ram[o],
                self.mcu.ram[o + 1],
                self.mcu.ram[o + 2],
                self.mcu.ram[o + 3],
            ]);
            ch[3] = synthetic_rf_scope_adc(self.rf_scope_override.as_ref(), freq_hz, self.sim_ms);
        } else {
            ch[3] = self.adc_id_current;
        }
        ch[4] = self.adc_vdd;
        ch[5] = self.adc_rem;

        for (i, &sample) in ch.iter().enumerate() {
            let reg_off = (IO_ADDRA - IO_BASE) as usize + i * 2;
            self.mcu.io[reg_off] = sample;
            self.mcu.io[reg_off + 1] = 0;
        }
        self.mcu.io[(IO_ADCSR - IO_BASE) as usize] = (adcsr & 0xdf) | 0x80;
    }

    fn write8_impl(&mut self, cpu: Option<&mut H8sxCpu>, addr: u32, mut val: u8) {
        let addr = addr & ADDR_MASK;
        if addr < RAM_BASE || (addr >= RAM_BASE + RAM_SIZE as u32 && addr < IO_EXT_BASE) {
            self.mcu.invalid_writes = self.mcu.invalid_writes.wrapping_add(1);
            return;
        }
        if addr >= RAM_BASE && addr < RAM_BASE + RAM_SIZE as u32 {
            self.mcu.ram[(addr - RAM_BASE) as usize] = val;
            return;
        }
        if addr >= IO_EXT_BASE && addr < IO_EXT_BASE + IO_EXT_SIZE as u32 {
            if self.mcu.addr_stopped(addr) {
                return;
            }
            self.mcu.io_ext[(addr - IO_EXT_BASE) as usize] = val;
            return;
        }
        if addr >= IO_BASE {
            if self.mcu.addr_stopped(addr) {
                return;
            }
            if let Some((sci, off)) = self.find_sci_mut(addr) {
                sci.write(off, val);
                return;
            }
            if addr == IO_SCKCR_HI {
                val &= 0x07;
            } else if addr == IO_SCKCR_LO {
                val &= 0x77;
            }
            let prev_io = self.mcu.io[(addr - IO_BASE) as usize];
            self.mcu.io[(addr - IO_BASE) as usize] = val;
            match addr {
                IO_INTCR => {
                    if let Some(c) = cpu {
                        c.intm = (val >> 4) & 0x03;
                    }
                }
                IO_PIDR => {
                    if let Some(dsp) = self.dsp.as_deref_mut() {
                        let prev_drst = (prev_io & 0x80) != 0;
                        let next_drst = (val & 0x80) != 0;
                        if prev_drst && !next_drst {
                            if dsp.cpu.cycle < *self.dsp_target_cycles {
                                let delta = *self.dsp_target_cycles - dsp.cpu.cycle;
                                let _ =
                                    dsp.step_cycles_with_aot(delta, self.dsp_aot.as_deref_mut());
                            }
                            *self.dsp_in_reset = true;
                            *self.dsp_sync_slices = 0;
                        } else if !prev_drst && next_drst && *self.dsp_in_reset {
                            *self.dsp_in_reset = false;
                            dsp_reset_attached_parts(
                                dsp,
                                self.dsp_entry_pc,
                                self.dsp_rx_unmuted,
                                self.dsp_target_cycles,
                                self.dsp_f0_pending,
                                self.dsp_sync_slices,
                            );
                        }
                    }
                }
                IO_PFDR => {
                    #[cfg(feature = "observer")]
                    {
                        if let Some(sink) = self.fram_sink.as_deref_mut() {
                            let ctx = if let Some(c) = cpu {
                                FramObsContext {
                                    exec_pc: c.exec_pc,
                                    insn: c.insns,
                                    fg_insn: c.fg_insns,
                                    irq_depth: c.irq_depth,
                                }
                            } else {
                                FramObsContext::default()
                            };
                            let _ = self.fram.portf_write_with_ctx(val, ctx, Some(sink));
                        } else {
                            let _ = self.fram.portf_write(val);
                        }
                    }
                    #[cfg(not(feature = "observer"))]
                    {
                        let _ = self.fram.portf_write(val);
                    }
                }
                IO_ADCSR if (val & 0x20) != 0 => {
                    self.handle_adc_start(val);
                }
                _ => {}
            }
        }
    }
}

impl H8sxBus for MainBus<'_, '_, '_, '_, '_> {
    fn read8(&mut self, addr: u32) -> u8 {
        let addr = addr & ADDR_MASK;
        if (addr as usize) < FLASH_SIZE {
            return self.mcu.flash[addr as usize];
        }
        if addr >= RAM_BASE && addr < RAM_BASE + RAM_SIZE as u32 {
            return self.mcu.ram[(addr - RAM_BASE) as usize];
        }
        if addr >= IO_EXT_BASE && addr < IO_EXT_BASE + IO_EXT_SIZE as u32 {
            if self.mcu.addr_stopped(addr) {
                return 0;
            }
            return self.mcu.io_ext[(addr - IO_EXT_BASE) as usize];
        }
        if addr >= IO_BASE {
            if self.mcu.addr_stopped(addr) {
                return 0;
            }
            if let Some((sci, off)) = self.find_sci(addr) {
                return sci.read(off);
            }
            return match addr {
                IO_PORT1 => {
                    let mut v = 0x7fu8;
                    if !self.dc_power_good {
                        v &= !0x04;
                    }
                    if (self.key_mask & (1u32 << (KeyId::Power as u32))) != 0 {
                        v &= !0x08;
                    }
                    if let Some(p17_bit) = self.p17_override {
                        self.port1_read = true;
                        v = (v & 0x7f) | p17_bit;
                    }
                    v
                }
                IO_PORT2 => {
                    let mut v = 0xffu8;
                    if self.mic_ptt {
                        v &= !0x80;
                    }
                    if self.tx_req {
                        v &= !0x40;
                    }
                    if self.data_ptt {
                        v &= !0x10;
                    }
                    if self.cw_dot {
                        v &= !0x08;
                    }
                    if self.cw_dash {
                        v &= !0x04;
                    }
                    v
                }
                IO_PORTA => {
                    if self.atas.attached && self.atas.overcurrent {
                        0x80
                    } else {
                        0x00
                    }
                }
                IO_PORTB => 0xff,
                IO_PORTI => {
                    if self.fc50.attached {
                        0xf9
                    } else {
                        0xfd
                    }
                }
                IO_PORTF => {
                    let pfdr = self.mcu.io[(IO_PFDR - IO_BASE) as usize];
                    (pfdr & !FRAM_PIN_MISO) | self.fram.miso_pin_bit()
                }
                _ => self.mcu.io[(addr - IO_BASE) as usize],
            };
        }
        0xff
    }

    fn write8(&mut self, addr: u32, val: u8) {
        self.write8_impl(None, addr, val);
    }

    fn write8_with_cpu(&mut self, cpu: &mut H8sxCpu, addr: u32, val: u8) {
        self.write8_impl(Some(cpu), addr, val);
    }

    fn write16_with_cpu(&mut self, cpu: &mut H8sxCpu, addr: u32, val: u16) {
        let addr = addr & ADDR_MASK;
        if self.mcu.wdt_write16(cpu, addr, val) {
            return;
        }
        self.write8_impl(Some(cpu), addr, (val >> 8) as u8);
        self.write8_impl(Some(cpu), addr.wrapping_add(1) & ADDR_MASK, val as u8);
    }

    fn fast_flash(&self) -> Option<&[u8]> {
        self.fast_bus_enabled.then_some(&self.mcu.flash[..])
    }

    fn fast_ram(&mut self) -> Option<(u32, &mut [u8], u32, u32)> {
        self.fast_bus_enabled
            .then_some((RAM_BASE, &mut self.mcu.ram[..], 0, 0))
    }
}

struct PanelBus<'a> {
    mcu: &'a mut McuState,
    sci4: &'a mut Sci,
    enc1_count: &'a mut u16,
    enc2_count: &'a mut u16,
    enc3_count: &'a mut u16,
    lcd_write_count: &'a mut u32,
    dc_power_good: bool,
    key_mask: u32,
    panel_adc_an0: u8,
    fast_bus_enabled: bool,
}

impl PanelBus<'_> {
    fn handle_adc_start(&mut self, adcsr: u8) {
        let mut ch = [0u8; 8];
        ch[0] = self.panel_adc_an0;
        for (i, &sample) in ch.iter().enumerate() {
            let reg_off = (IO_ADDRA - IO_BASE) as usize + i * 2;
            self.mcu.io[reg_off] = sample;
            self.mcu.io[reg_off + 1] = 0;
        }
        self.mcu.io[(IO_ADCSR - IO_BASE) as usize] = (adcsr & 0xdf) | 0x80;
    }

    fn write8_impl(&mut self, cpu: Option<&mut H8sxCpu>, addr: u32, mut val: u8) {
        let addr = addr & ADDR_MASK;
        if addr < RAM_BASE || (addr >= RAM_BASE + RAM_SIZE as u32 && addr < IO_EXT_BASE) {
            self.mcu.invalid_writes = self.mcu.invalid_writes.wrapping_add(1);
            return;
        }
        if addr >= RAM_BASE && addr < RAM_BASE + RAM_SIZE as u32 {
            self.mcu.ram[(addr - RAM_BASE) as usize] = val;
            if addr >= LCD_FB_ADDR && addr < LCD_FB_ADDR + LCD_FB_SIZE as u32 {
                *self.lcd_write_count = self.lcd_write_count.wrapping_add(1);
            }
            return;
        }
        if addr >= IO_EXT_BASE && addr < IO_EXT_BASE + IO_EXT_SIZE as u32 {
            if self.mcu.addr_stopped(addr) {
                return;
            }
            self.mcu.io_ext[(addr - IO_EXT_BASE) as usize] = val;
            return;
        }
        if addr >= IO_BASE {
            if self.mcu.addr_stopped(addr) {
                return;
            }
            if addr >= self.sci4.base_addr && addr < self.sci4.base_addr + 7 {
                self.sci4.write(addr - self.sci4.base_addr, val);
                return;
            }
            if addr == IO_SCKCR_HI {
                val &= 0x07;
            } else if addr == IO_SCKCR_LO {
                val &= 0x77;
            }
            self.mcu.io[(addr - IO_BASE) as usize] = val;
            match addr {
                IO_INTCR => {
                    if let Some(c) = cpu {
                        c.intm = (val >> 4) & 0x03;
                    }
                }
                IO_ADCSR if (val & 0x20) != 0 => {
                    self.handle_adc_start(val);
                }
                IO_TPU_TCNT_1 => {
                    *self.enc1_count = (*self.enc1_count & 0x00ff) | (u16::from(val) << 8);
                }
                addr if addr == IO_TPU_TCNT_1 + 1 => {
                    *self.enc1_count = (*self.enc1_count & 0xff00) | u16::from(val);
                }
                IO_TPU_TCNT_2 => {
                    *self.enc2_count = (*self.enc2_count & 0x00ff) | (u16::from(val) << 8);
                }
                addr if addr == IO_TPU_TCNT_2 + 1 => {
                    *self.enc2_count = (*self.enc2_count & 0xff00) | u16::from(val);
                }
                IO_PANEL_ENC3 => {
                    *self.enc3_count = (*self.enc3_count & 0x00ff) | (u16::from(val) << 8);
                }
                addr if addr == IO_PANEL_ENC3 + 1 => {
                    *self.enc3_count = (*self.enc3_count & 0xff00) | u16::from(val);
                }
                _ => {}
            }
        }
    }
}

impl H8sxBus for PanelBus<'_> {
    fn read8(&mut self, addr: u32) -> u8 {
        let addr = addr & ADDR_MASK;
        if (addr as usize) < FLASH_SIZE {
            return self.mcu.flash[addr as usize];
        }
        if addr >= RAM_BASE && addr < RAM_BASE + RAM_SIZE as u32 {
            return self.mcu.ram[(addr - RAM_BASE) as usize];
        }
        if addr >= IO_EXT_BASE && addr < IO_EXT_BASE + IO_EXT_SIZE as u32 {
            if self.mcu.addr_stopped(addr) {
                return 0;
            }
            return self.mcu.io_ext[(addr - IO_EXT_BASE) as usize];
        }
        if addr >= IO_BASE {
            if self.mcu.addr_stopped(addr) {
                return 0;
            }
            if addr >= self.sci4.base_addr && addr < self.sci4.base_addr + 7 {
                return self.sci4.read(addr - self.sci4.base_addr);
            }
            return match addr {
                IO_PORT1 => {
                    if self.dc_power_good {
                        0xff
                    } else {
                        0xfe
                    }
                }
                IO_PANEL_KEYS0 => !(self.key_mask & 0xff) as u8,
                IO_PORTF => !((self.key_mask >> 8) & 0x1f) as u8,
                IO_PANEL_P2 => 0xff,
                IO_TPU_TCNT_1 => (*self.enc1_count >> 8) as u8,
                addr if addr == IO_TPU_TCNT_1 + 1 => *self.enc1_count as u8,
                IO_TPU_TCNT_2 => (*self.enc2_count >> 8) as u8,
                addr if addr == IO_TPU_TCNT_2 + 1 => *self.enc2_count as u8,
                IO_PANEL_ENC3 => (*self.enc3_count >> 8) as u8,
                addr if addr == IO_PANEL_ENC3 + 1 => *self.enc3_count as u8,
                _ => self.mcu.io[(addr - IO_BASE) as usize],
            };
        }
        0xff
    }

    fn write8(&mut self, addr: u32, val: u8) {
        self.write8_impl(None, addr, val);
    }

    fn write8_with_cpu(&mut self, cpu: &mut H8sxCpu, addr: u32, val: u8) {
        self.write8_impl(Some(cpu), addr, val);
    }

    fn write16_with_cpu(&mut self, cpu: &mut H8sxCpu, addr: u32, val: u16) {
        let addr = addr & ADDR_MASK;
        if self.mcu.wdt_write16(cpu, addr, val) {
            return;
        }
        self.write8_impl(Some(cpu), addr, (val >> 8) as u8);
        self.write8_impl(Some(cpu), addr.wrapping_add(1) & ADDR_MASK, val as u8);
    }

    fn fast_flash(&self) -> Option<&[u8]> {
        self.fast_bus_enabled.then_some(&self.mcu.flash[..])
    }

    fn fast_ram(&mut self) -> Option<(u32, &mut [u8], u32, u32)> {
        self.fast_bus_enabled.then_some((
            RAM_BASE,
            &mut self.mcu.ram[..],
            LCD_FB_ADDR,
            LCD_FB_ADDR + LCD_FB_SIZE as u32,
        ))
    }
}

fn addr_stopped_io(io: &[u8; IO_SIZE], addr: u32) -> bool {
    let hi_a = io[(IO_MSTPCRA_HI - IO_BASE) as usize];
    let lo_a = io[(IO_MSTPCRA_LO - IO_BASE) as usize];
    let hi_b = io[(IO_MSTPCRB_HI - IO_BASE) as usize];
    let hi_c = io[(IO_MSTPCRC_HI - IO_BASE) as usize];
    if (0x00ff_ea40..=0x00ff_ea4b).contains(&addr) {
        return (hi_c & MSTPC_HI_TMR45) != 0;
    }
    if (0x00ff_ea50..=0x00ff_ea5b).contains(&addr) {
        return (hi_c & MSTPC_HI_TMR67) != 0;
    }
    if (0x00ff_f600..=0x00ff_f606).contains(&addr) || addr == 0x00ff_f608 || addr == 0x00ff_f60c {
        return (hi_c & MSTPC_HI_SCI5) != 0;
    }
    if (0x00ff_f610..=0x00ff_f616).contains(&addr) || addr == 0x00ff_f618 {
        return (hi_c & MSTPC_HI_SCI6) != 0;
    }
    if (0x00ff_ff60..=0x00ff_ff66).contains(&addr) || addr == 0x00ff_fe84 {
        return (hi_b & MSTPB_HI_SCI2) != 0;
    }
    if (0x00ff_fe90..=0x00ff_fe96).contains(&addr) {
        return (hi_b & MSTPB_HI_SCI4) != 0;
    }
    if (0x00ff_fec0..=0x00ff_fecb).contains(&addr) {
        return (hi_a & MSTPA_HI_TMR23) != 0;
    }
    if (0x00ff_ffb0..=0x00ff_ffbb).contains(&addr) {
        return (hi_a & MSTPA_HI_TMR01) != 0;
    }
    if (0x00ff_ff68..=0x00ff_ff6a).contains(&addr) {
        return (lo_a & MSTPA_LO_DAC) != 0;
    }
    if (0x00ff_ff90..=0x00ff_ffa1).contains(&addr) {
        return (lo_a & MSTPA_LO_ADC) != 0;
    }
    if (0x00ff_ffbc..=0x00ff_ffbd).contains(&addr)
        || (0x00ff_ffc0..=0x00ff_ffcf).contains(&addr)
        || (0x00ff_ffd0..=0x00ff_ffdb).contains(&addr)
        || (0x00ff_ffe0..=0x00ff_ffeb).contains(&addr)
        || (0x00ff_fff0..=0x00ff_ffff).contains(&addr)
        || (0x00ff_fee0..=0x00ff_feeb).contains(&addr)
        || (0x00ff_fef0..=0x00ff_fefb).contains(&addr)
    {
        return (lo_a & MSTPA_LO_TPU) != 0;
    }
    false
}

fn wdt_advance_parts(wdt: &mut Wdt, io: &mut [u8; IO_SIZE], cpu: &mut H8sxCpu, units: u32) -> bool {
    const DIVISORS: [u32; 8] = [2, 64, 128, 512, 2_048, 8_192, 32_768, 131_072];
    if (wdt.tcsr & 0x20) == 0 {
        return false;
    }
    let period = 5 * DIVISORS[(wdt.tcsr & 7) as usize];
    wdt.phase = wdt.phase.wrapping_add(units);
    let ticks = u32::from(wdt.tcnt) + wdt.phase / period;
    wdt.phase %= period;
    wdt.tcnt = ticks as u8;
    io[(IO_WDT_TCNT - IO_BASE) as usize] = wdt.tcnt;
    let expired = if wdt.timeout_ms != 0 {
        wdt.ms_since_kick >= wdt.timeout_ms
    } else {
        ticks >= 256
    };
    if expired {
        wdt.tcsr |= 0x80;
        io[(IO_WDT_TCSR - IO_BASE) as usize] = wdt.tcsr;
        wdt.overflow_count = wdt.overflow_count.wrapping_add(1);
        cpu.status = H8sxStatus::FaultWdt;
        cpu.fault_pc = cpu.pc;
        cpu.fault_word = 0;
        return true;
    }
    false
}

fn wdt_sync_parts(wdt: &mut Wdt, io: &mut [u8; IO_SIZE], cpu: &mut H8sxCpu) -> bool {
    if wdt.slice_insns == 0 {
        return false;
    }
    let elapsed = cpu.insns.saturating_sub(wdt.slice_start);
    let now = if elapsed >= u64::from(wdt.slice_insns) {
        wdt.slice_units
    } else {
        ((elapsed * u64::from(wdt.slice_units)) / u64::from(wdt.slice_insns)) as u32
    };
    let delta = now.saturating_sub(wdt.charged);
    wdt.charged = now;
    wdt_advance_parts(wdt, io, cpu, delta)
}

fn wdt_write16_parts(
    wdt: &mut Wdt,
    io: &mut [u8; IO_SIZE],
    cpu: &mut H8sxCpu,
    addr: u32,
    val: u16,
) -> bool {
    let hi = (val >> 8) as u8;
    let lo = (val & 0xff) as u8;
    if addr == IO_WDT_WRITE {
        if wdt_sync_parts(wdt, io, cpu) {
            return true;
        }
        if hi == 0xa5 {
            if (lo & 0x20) != 0 && (wdt.tcsr & 0x20) == 0 {
                wdt.ms_since_kick = 0;
            }
            if (lo & 0x20) == 0 {
                wdt.tcnt = 0;
                io[(IO_WDT_TCNT - IO_BASE) as usize] = 0;
            }
            if ((lo ^ wdt.tcsr) & 0x27) != 0 {
                wdt.phase = 0;
            }
            wdt.tcsr = lo;
            io[(IO_WDT_TCSR - IO_BASE) as usize] = lo;
        } else if hi == 0x5a {
            wdt.tcnt = lo;
            wdt.phase = 0;
            wdt.kick_count = wdt.kick_count.wrapping_add(1);
            wdt.ms_since_kick = 0;
            io[(IO_WDT_TCNT - IO_BASE) as usize] = lo;
        }
        return true;
    }
    if addr == IO_WDT_RSTCSR {
        if hi == 0xa5 {
            if (lo & 0x80) == 0 {
                wdt.rstcsr &= 0x7f;
            }
        } else if hi == 0x5a {
            wdt.rstcsr = (wdt.rstcsr & 0x80) | (lo & 0x60);
        }
        io[(IO_WDT_RSTCSR_R - IO_BASE) as usize] = wdt.rstcsr;
        return true;
    }
    false
}

struct McuIoRef<'a> {
    wdt: &'a mut Wdt,
    invalid_writes: &'a mut u32,
    io_ext: &'a mut [u8; IO_EXT_SIZE],
    io: &'a mut [u8; IO_SIZE],
}

impl McuIoRef<'_> {
    fn addr_stopped(&self, addr: u32) -> bool {
        addr_stopped_io(self.io, addr)
    }

    fn wdt_write16(&mut self, cpu: &mut H8sxCpu, addr: u32, val: u16) -> bool {
        wdt_write16_parts(self.wdt, self.io, cpu, addr, val)
    }
}

#[allow(clippy::struct_excessive_bools)]
struct MainSlowBus<'a, 'h, 'ah> {
    mcu: McuIoRef<'a>,
    flash: &'a [u8; FLASH_SIZE],
    fram: &'a mut Fram,
    sci5: &'a mut Sci,
    sci2: &'a mut Sci,
    sci4: &'a mut Sci,
    sci6: &'a mut Sci,
    fc50: &'a Fc50,
    atas: &'a Atas,
    dc_power_good: bool,
    key_mask: u32,
    mic_ptt: bool,
    data_ptt: bool,
    cw_dot: bool,
    cw_dash: bool,
    tx_req: bool,
    adc_alc: u8,
    adc_rev_power: u8,
    adc_fwd_power: u8,
    adc_fm_smeter: u8,
    adc_id_current: u8,
    adc_vdd: u8,
    adc_rem: u8,
    rf_scope_enabled: bool,
    rf_scope_override: Option<RfScopeSpectrum>,
    sim_ms: u64,
    dsp: Option<&'a mut DspBoard>,
    dsp_aot: Option<&'h mut (dyn C674xAotHook + 'ah)>,
    dsp_entry_pc: u32,
    dsp_in_reset: &'a mut bool,
    dsp_f0_pending: &'a mut u8,
    dsp_rx_unmuted: bool,
    dsp_sync_slices: &'a mut u8,
    dsp_target_cycles: &'a mut u64,
}

impl MainSlowBus<'_, '_, '_> {
    fn find_sci(&self, addr: u32) -> Option<(&Sci, u32)> {
        if addr >= self.sci5.base_addr && addr < self.sci5.base_addr + 7 {
            return Some((self.sci5, addr - self.sci5.base_addr));
        }
        if addr >= self.sci2.base_addr && addr < self.sci2.base_addr + 7 {
            return Some((self.sci2, addr - self.sci2.base_addr));
        }
        if addr >= self.sci4.base_addr && addr < self.sci4.base_addr + 7 {
            return Some((self.sci4, addr - self.sci4.base_addr));
        }
        if addr >= self.sci6.base_addr && addr < self.sci6.base_addr + 7 {
            return Some((self.sci6, addr - self.sci6.base_addr));
        }
        None
    }
    fn find_sci_mut(&mut self, addr: u32) -> Option<(&mut Sci, u32)> {
        if addr >= self.sci5.base_addr && addr < self.sci5.base_addr + 7 {
            let off = addr - self.sci5.base_addr;
            return Some((self.sci5, off));
        }
        if addr >= self.sci2.base_addr && addr < self.sci2.base_addr + 7 {
            let off = addr - self.sci2.base_addr;
            return Some((self.sci2, off));
        }
        if addr >= self.sci4.base_addr && addr < self.sci4.base_addr + 7 {
            let off = addr - self.sci4.base_addr;
            return Some((self.sci4, off));
        }
        if addr >= self.sci6.base_addr && addr < self.sci6.base_addr + 7 {
            let off = addr - self.sci6.base_addr;
            return Some((self.sci6, off));
        }
        None
    }
    fn handle_adc_start(&mut self, ram: &[u8], adcsr: u8) {
        let mut ch = [0u8; 8];
        let tx_active = (ram[(0x00ff_2011 - RAM_BASE) as usize] & 0x80) != 0;
        let scope_active = ram[(0x00ff_8a57 - RAM_BASE) as usize];
        ch[0] = self.adc_alc;
        if tx_active && self.atas.attached {
            ch[2] = self.adc_fwd_power;
            ch[1] = rev_adc_for_swr10_ram(ram, self.adc_fwd_power, self.atas.swr10);
        } else if tx_active && self.fc50.attached && self.fc50.antenna_swr10 >= 10 {
            ch[2] = self.adc_fwd_power;
            ch[1] = rev_adc_for_swr10_ram(ram, self.adc_fwd_power, self.fc50.swr10);
        } else {
            ch[1] = self.adc_rev_power;
            ch[2] = if tx_active {
                self.adc_fwd_power
            } else {
                self.adc_fm_smeter
            };
        }
        if self.rf_scope_enabled && !tx_active && scope_active != 0 {
            let o = (0x00ff_8a3c - RAM_BASE) as usize;
            let freq_hz = u32::from_be_bytes([ram[o], ram[o + 1], ram[o + 2], ram[o + 3]]);
            ch[3] = synthetic_rf_scope_adc(self.rf_scope_override.as_ref(), freq_hz, self.sim_ms);
        } else {
            ch[3] = self.adc_id_current;
        }
        ch[4] = self.adc_vdd;
        ch[5] = self.adc_rem;
        for (i, &sample) in ch.iter().enumerate() {
            let reg_off = (IO_ADDRA - IO_BASE) as usize + i * 2;
            self.mcu.io[reg_off] = sample;
            self.mcu.io[reg_off + 1] = 0;
        }
        self.mcu.io[(IO_ADCSR - IO_BASE) as usize] = (adcsr & 0xdf) | 0x80;
    }
    fn write8_impl(&mut self, cpu: Option<&mut H8sxCpu>, ram: &mut [u8], addr: u32, mut val: u8) {
        let addr = addr & ADDR_MASK;
        if addr < RAM_BASE || (addr >= RAM_BASE + RAM_SIZE as u32 && addr < IO_EXT_BASE) {
            *self.mcu.invalid_writes = self.mcu.invalid_writes.wrapping_add(1);
            return;
        }
        if addr >= RAM_BASE && addr < RAM_BASE + RAM_SIZE as u32 {
            ram[(addr - RAM_BASE) as usize] = val;
            return;
        }
        if addr >= IO_EXT_BASE && addr < IO_EXT_BASE + IO_EXT_SIZE as u32 {
            if self.mcu.addr_stopped(addr) {
                return;
            }
            self.mcu.io_ext[(addr - IO_EXT_BASE) as usize] = val;
            return;
        }
        if addr >= IO_BASE {
            if self.mcu.addr_stopped(addr) {
                return;
            }
            if let Some((sci, off)) = self.find_sci_mut(addr) {
                sci.write(off, val);
                return;
            }
            if addr == IO_SCKCR_HI {
                val &= 0x07;
            } else if addr == IO_SCKCR_LO {
                val &= 0x77;
            }
            let prev_io = self.mcu.io[(addr - IO_BASE) as usize];
            self.mcu.io[(addr - IO_BASE) as usize] = val;
            match addr {
                IO_INTCR => {
                    if let Some(c) = cpu {
                        c.intm = (val >> 4) & 0x03;
                    }
                }
                IO_PIDR => {
                    if let Some(dsp) = self.dsp.as_deref_mut() {
                        let prev_drst = (prev_io & 0x80) != 0;
                        let next_drst = (val & 0x80) != 0;
                        if prev_drst && !next_drst {
                            if dsp.cpu.cycle < *self.dsp_target_cycles {
                                let delta = *self.dsp_target_cycles - dsp.cpu.cycle;
                                let _ =
                                    dsp.step_cycles_with_aot(delta, self.dsp_aot.as_deref_mut());
                            }
                            *self.dsp_in_reset = true;
                            *self.dsp_sync_slices = 0;
                        } else if !prev_drst && next_drst && *self.dsp_in_reset {
                            *self.dsp_in_reset = false;
                            dsp_reset_attached_parts(
                                dsp,
                                self.dsp_entry_pc,
                                self.dsp_rx_unmuted,
                                self.dsp_target_cycles,
                                self.dsp_f0_pending,
                                self.dsp_sync_slices,
                            );
                        }
                    }
                }
                IO_PFDR => {
                    let _ = self.fram.portf_write(val);
                }
                IO_ADCSR if (val & 0x20) != 0 => {
                    self.handle_adc_start(ram, val);
                }
                _ => {}
            }
        }
    }
}

impl H8sxSlowBus for MainSlowBus<'_, '_, '_> {
    fn slow_read8(&mut self, ram: &[u8], addr: u32) -> u8 {
        let addr = addr & ADDR_MASK;
        if (addr as usize) < FLASH_SIZE {
            return self.flash[addr as usize];
        }
        if addr >= RAM_BASE && addr < RAM_BASE + RAM_SIZE as u32 {
            return ram[(addr - RAM_BASE) as usize];
        }
        if addr >= IO_EXT_BASE && addr < IO_EXT_BASE + IO_EXT_SIZE as u32 {
            if self.mcu.addr_stopped(addr) {
                return 0;
            }
            return self.mcu.io_ext[(addr - IO_EXT_BASE) as usize];
        }
        if addr >= IO_BASE {
            if self.mcu.addr_stopped(addr) {
                return 0;
            }
            if let Some((sci, off)) = self.find_sci(addr) {
                return sci.read(off);
            }
            return match addr {
                IO_PORT1 => {
                    let mut v = 0x7fu8;
                    if !self.dc_power_good {
                        v &= !0x04;
                    }
                    if (self.key_mask & (1u32 << (KeyId::Power as u32))) != 0 {
                        v &= !0x08;
                    }
                    v
                }
                IO_PORT2 => {
                    let mut v = 0xffu8;
                    if self.mic_ptt {
                        v &= !0x80;
                    }
                    if self.tx_req {
                        v &= !0x40;
                    }
                    if self.data_ptt {
                        v &= !0x10;
                    }
                    if self.cw_dot {
                        v &= !0x08;
                    }
                    if self.cw_dash {
                        v &= !0x04;
                    }
                    v
                }
                IO_PORTA => {
                    if self.atas.attached && self.atas.overcurrent {
                        0x80
                    } else {
                        0x00
                    }
                }
                IO_PORTB => 0xff,
                IO_PORTI => {
                    if self.fc50.attached {
                        0xf9
                    } else {
                        0xfd
                    }
                }
                IO_PORTF => {
                    let pfdr = self.mcu.io[(IO_PFDR - IO_BASE) as usize];
                    (pfdr & !FRAM_PIN_MISO) | self.fram.miso_pin_bit()
                }
                _ => self.mcu.io[(addr - IO_BASE) as usize],
            };
        }
        0xff
    }
    fn slow_write8(&mut self, ram: &mut [u8], addr: u32, val: u8) {
        self.write8_impl(None, ram, addr, val);
    }
    fn slow_write8_with_cpu(&mut self, cpu: &mut H8sxCpu, ram: &mut [u8], addr: u32, val: u8) {
        self.write8_impl(Some(cpu), ram, addr, val);
    }
    fn slow_write16_with_cpu(&mut self, cpu: &mut H8sxCpu, ram: &mut [u8], addr: u32, val: u16) {
        let addr = addr & ADDR_MASK;
        if self.mcu.wdt_write16(cpu, addr, val) {
            return;
        }
        self.write8_impl(Some(cpu), ram, addr, (val >> 8) as u8);
        self.write8_impl(Some(cpu), ram, addr.wrapping_add(1) & ADDR_MASK, val as u8);
    }
}

struct PanelSlowBus<'a> {
    mcu: McuIoRef<'a>,
    flash: &'a [u8; FLASH_SIZE],
    sci4: &'a mut Sci,
    enc1_count: &'a mut u16,
    enc2_count: &'a mut u16,
    enc3_count: &'a mut u16,
    lcd_write_count: &'a mut u32,
    dc_power_good: bool,
    key_mask: u32,
    panel_adc_an0: u8,
}

impl PanelSlowBus<'_> {
    fn handle_adc_start(&mut self, adcsr: u8) {
        let mut ch = [0u8; 8];
        ch[0] = self.panel_adc_an0;
        for (i, &sample) in ch.iter().enumerate() {
            let reg_off = (IO_ADDRA - IO_BASE) as usize + i * 2;
            self.mcu.io[reg_off] = sample;
            self.mcu.io[reg_off + 1] = 0;
        }
        self.mcu.io[(IO_ADCSR - IO_BASE) as usize] = (adcsr & 0xdf) | 0x80;
    }
    fn write8_impl(&mut self, cpu: Option<&mut H8sxCpu>, ram: &mut [u8], addr: u32, mut val: u8) {
        let addr = addr & ADDR_MASK;
        if addr < RAM_BASE || (addr >= RAM_BASE + RAM_SIZE as u32 && addr < IO_EXT_BASE) {
            *self.mcu.invalid_writes = self.mcu.invalid_writes.wrapping_add(1);
            return;
        }
        if addr >= RAM_BASE && addr < RAM_BASE + RAM_SIZE as u32 {
            ram[(addr - RAM_BASE) as usize] = val;
            if addr >= LCD_FB_ADDR && addr < LCD_FB_ADDR + LCD_FB_SIZE as u32 {
                *self.lcd_write_count = self.lcd_write_count.wrapping_add(1);
            }
            return;
        }
        if addr >= IO_EXT_BASE && addr < IO_EXT_BASE + IO_EXT_SIZE as u32 {
            if self.mcu.addr_stopped(addr) {
                return;
            }
            self.mcu.io_ext[(addr - IO_EXT_BASE) as usize] = val;
            return;
        }
        if addr >= IO_BASE {
            if self.mcu.addr_stopped(addr) {
                return;
            }
            if addr >= self.sci4.base_addr && addr < self.sci4.base_addr + 7 {
                self.sci4.write(addr - self.sci4.base_addr, val);
                return;
            }
            if addr == IO_SCKCR_HI {
                val &= 0x07;
            } else if addr == IO_SCKCR_LO {
                val &= 0x77;
            }
            self.mcu.io[(addr - IO_BASE) as usize] = val;
            match addr {
                IO_INTCR => {
                    if let Some(c) = cpu {
                        c.intm = (val >> 4) & 0x03;
                    }
                }
                IO_ADCSR if (val & 0x20) != 0 => {
                    self.handle_adc_start(val);
                }
                IO_TPU_TCNT_1 => {
                    *self.enc1_count = (*self.enc1_count & 0x00ff) | (u16::from(val) << 8);
                }
                addr if addr == IO_TPU_TCNT_1 + 1 => {
                    *self.enc1_count = (*self.enc1_count & 0xff00) | u16::from(val);
                }
                IO_TPU_TCNT_2 => {
                    *self.enc2_count = (*self.enc2_count & 0x00ff) | (u16::from(val) << 8);
                }
                addr if addr == IO_TPU_TCNT_2 + 1 => {
                    *self.enc2_count = (*self.enc2_count & 0xff00) | u16::from(val);
                }
                IO_PANEL_ENC3 => {
                    *self.enc3_count = (*self.enc3_count & 0x00ff) | (u16::from(val) << 8);
                }
                addr if addr == IO_PANEL_ENC3 + 1 => {
                    *self.enc3_count = (*self.enc3_count & 0xff00) | u16::from(val);
                }
                _ => {}
            }
        }
    }
}

impl H8sxSlowBus for PanelSlowBus<'_> {
    fn slow_read8(&mut self, ram: &[u8], addr: u32) -> u8 {
        let addr = addr & ADDR_MASK;
        if (addr as usize) < FLASH_SIZE {
            return self.flash[addr as usize];
        }
        if addr >= RAM_BASE && addr < RAM_BASE + RAM_SIZE as u32 {
            return ram[(addr - RAM_BASE) as usize];
        }
        if addr >= IO_EXT_BASE && addr < IO_EXT_BASE + IO_EXT_SIZE as u32 {
            if self.mcu.addr_stopped(addr) {
                return 0;
            }
            return self.mcu.io_ext[(addr - IO_EXT_BASE) as usize];
        }
        if addr >= IO_BASE {
            if self.mcu.addr_stopped(addr) {
                return 0;
            }
            if addr >= self.sci4.base_addr && addr < self.sci4.base_addr + 7 {
                return self.sci4.read(addr - self.sci4.base_addr);
            }
            return match addr {
                IO_PORT1 => {
                    if self.dc_power_good {
                        0xff
                    } else {
                        0xfe
                    }
                }
                IO_PANEL_KEYS0 => !(self.key_mask & 0xff) as u8,
                IO_PORTF => !((self.key_mask >> 8) & 0x1f) as u8,
                IO_PANEL_P2 => 0xff,
                IO_TPU_TCNT_1 => (*self.enc1_count >> 8) as u8,
                addr if addr == IO_TPU_TCNT_1 + 1 => *self.enc1_count as u8,
                IO_TPU_TCNT_2 => (*self.enc2_count >> 8) as u8,
                addr if addr == IO_TPU_TCNT_2 + 1 => *self.enc2_count as u8,
                IO_PANEL_ENC3 => (*self.enc3_count >> 8) as u8,
                addr if addr == IO_PANEL_ENC3 + 1 => *self.enc3_count as u8,
                _ => self.mcu.io[(addr - IO_BASE) as usize],
            };
        }
        0xff
    }
    fn slow_write8(&mut self, ram: &mut [u8], addr: u32, val: u8) {
        self.write8_impl(None, ram, addr, val);
    }
    fn slow_write8_with_cpu(&mut self, cpu: &mut H8sxCpu, ram: &mut [u8], addr: u32, val: u8) {
        self.write8_impl(Some(cpu), ram, addr, val);
    }
    fn slow_write16_with_cpu(&mut self, cpu: &mut H8sxCpu, ram: &mut [u8], addr: u32, val: u16) {
        let addr = addr & ADDR_MASK;
        if self.mcu.wdt_write16(cpu, addr, val) {
            return;
        }
        self.write8_impl(Some(cpu), ram, addr, (val >> 8) as u8);
        self.write8_impl(Some(cpu), ram, addr.wrapping_add(1) & ADDR_MASK, val as u8);
    }
}
