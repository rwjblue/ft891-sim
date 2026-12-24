//! Clean-room `#![no_std]` TMS320C6746 / FT-891 DSP peripheral board emulator.
//!
//! Covers 256 KiB L2 RAM, C64x+ INTC, PDC (`PDCCMD` privilege & MEGPD sleep),
//! EDMA3CC, PSC0/PSC1/PLLC0/SYSCFG0, UART0 (16-byte FIFOs, scripted & timed
//! commands, live Tri-MCU byte streaming), `McASP0` + 3 kHz (122,880-cycle)
//! ping-pong audio + 96 kHz stereo PCM callbacks, GPIO (GP0\[9\] mute, GP1\[12\]
//! TX, GP1\[0..1\] hardware load-pin profiling), ePWM1, `Timer64P2`, SPI1 +
//! ADC101S021, EMIFA CS2 JEDEC CFI NOR flash (MX29GL640E 16-word write-buffer
//! & 64 KiB sector erase, permanent SBL write guard, opt-out DVS flash /
//! writer-PC / `dsp_dvs_state` guards), TI `.dat` boot-table loader, and strict
//! 368.64 MHz CPU-budget profiling with zero `unsafe` code.

#[cfg(test)]
mod tests;

use alloc::boxed::Box;
use alloc::vec;
use core::fmt;

use crate::c674x::{
    C674xBus, C674xCpu, C674xCtrlReg, C674xInsn, C674xPktCache, C674xStatus, MAX_GUARD_PCS,
};

// ---- Architectural memory map (TMS320C6746 / FT-891 DSP 02-05) ----

/// Base address of 256 KiB DSP L2 RAM (`0x1180_0000`).
pub const DSP_L2_BASE: u32 = 0x1180_0000;
/// Size of DSP L2 RAM in bytes (256 KiB).
pub const DSP_L2_SIZE: usize = 256 * 1024;
/// Exclusive end address of DSP L2 RAM (`0x1184_0000`).
pub const DSP_L2_END: u32 = DSP_L2_BASE + DSP_L2_SIZE as u32;

/// C64x+ interrupt controller base address.
pub const DSP_INTC_BASE: u32 = 0x0180_0000;
/// Power-down controller command register address (`PDCCMD`).
pub const DSP_PDCCMD_ADDR: u32 = 0x0181_0000;
/// EDMA3 channel controller base address.
pub const DSP_EDMA_BASE: u32 = 0x01c0_0000;
/// PSC0 base address.
pub const DSP_PSC0_BASE: u32 = 0x01c1_0000;
/// PLLC0 base address.
pub const DSP_PLLC0_BASE: u32 = 0x01c1_1000;
/// SYSCFG0 base address.
pub const DSP_SYSCFG0_BASE: u32 = 0x01c1_4000;
/// UART0 base address (`MAIN SCI2 <-> DSP UART0`).
pub const DSP_UART0_BASE: u32 = 0x01c4_2000;
/// `McASP0` base address.
pub const DSP_MCASP0_BASE: u32 = 0x01d0_0000;
/// GPIO controller base address.
pub const DSP_GPIO_BASE: u32 = 0x01e2_6000;
/// PSC1 base address.
pub const DSP_PSC1_BASE: u32 = 0x01e2_7000;
/// ePWM1 base address.
pub const DSP_EPWM1_BASE: u32 = 0x01f0_2000;
/// `Timer64P2` base address.
pub const DSP_TIMER2_BASE: u32 = 0x01f0_c000;
/// SPI1 base address (ADC101S021 S-meter/ALC).
pub const DSP_SPI1_BASE: u32 = 0x01f0_e000;

/// EMIFA CS2 NOR flash base address (`0x6000_0000`).
pub const DSP_EMIFA_CS2_BASE: u32 = 0x6000_0000;
/// Exclusive end of permanently protected SBL region (`0x6018_0000`).
pub const DSP_EMIFA_SBL_END: u32 = 0x6018_0000;
/// Exclusive end of EMIFA CS2 NOR DVS region (`0x6040_0000`).
pub const DSP_EMIFA_CS2_END: u32 = 0x6040_0000;
/// Size of DVS NOR backing region in bytes (2.5 MiB).
pub const DSP_DVS_NOR_SIZE: usize = (DSP_EMIFA_CS2_END - DSP_EMIFA_SBL_END) as usize;
/// MX29GL640E CFI NOR sector size (64 KiB).
pub const DSP_CFI_SECTOR_SIZE: u32 = 0x0001_0000;
/// MX29GL640E 16-word (32-byte) write-buffer page size.
pub const DSP_CFI_WBUF_PAGE_SIZE: u32 = 32;
/// MX29GL640E 16-halfword write-buffer capacity.
pub const DSP_CFI_WBUF_MAX: usize = 16;
/// Exclusive end of EMIFA NOR address range (`0x6800_0000`).
pub const DSP_EMIFA_NOR_END: u32 = 0x6800_0000;
/// Exclusive end of EMIFA controller config MMRs (`0x6800_8000`).
pub const DSP_EMIFA_CFG_END: u32 = 0x6800_8000;
/// Exclusive end of guarded EMIFA window (`0x6900_0000`).
pub const DSP_EMIFA_GUARD_END: u32 = 0x6900_0000;

// ---- Clock & audio timing constants ----

/// Nominal TMS320C6746 CPU clock frequency (368.64 MHz).
pub const DSP_CPU_HZ: u64 = 368_640_000;
/// Nominal `SYSCLK2` peripheral frequency (`CPU_HZ / 2`).
pub const DSP_SYSCLK2_HZ: u64 = DSP_CPU_HZ / 2;
/// 3 kHz McASP0/EDMA audio DMA period in CPU cycles (122,880 cycles).
pub const DSP_AUDIO_PERIOD: u64 = 122_880;
/// Stereo audio sample rate (96 kHz = 32 stereo frames per 3 kHz INT5).
pub const DSP_AUDIO_SAMPLE_RATE: u32 = 96_000;
/// Per-INT5 ISR cycle budget (`DSP_AUDIO_PERIOD`).
pub const DSP_INT5_BUDGET_CYCLES: u64 = DSP_AUDIO_PERIOD;
/// Number of 3 kHz INT5 ticks per 4 ms AF processing frame.
pub const DSP_FRAME4MS_INT5_TICKS: u64 = 12;
/// Per-4 ms AF frame cycle budget (1,474,560 cycles).
pub const DSP_FRAME4MS_BUDGET_CYCLES: u64 = DSP_FRAME4MS_INT5_TICKS * DSP_AUDIO_PERIOD;

// ---- Public FT-891 DSP 02-05 RAM & DVS guard addresses ----

/// Stock DSP `02-05` `tx_active` flag address in L2 RAM.
pub const DSP_ADDR_TX_ACTIVE: u32 = 0x1182_5c86;
/// Stock DSP `02-05` `audio_frame_ready` flag address in L2 RAM.
pub const DSP_ADDR_AUDIO_FRAME_READY: u32 = 0x1182_5c9c;
/// Stock DSP `02-05` `dsp_main` entry watchpoint address.
pub const DSP_ADDR_MAIN: u32 = 0x1181_5000;
/// Stock DSP `02-05` reset entry point (`_c_int00`).
pub const DSP_ADDR_ENTRY: u32 = 0x1181_6f00;
/// Stock DSP `02-05` `dsp_dvs_state` start address (inclusive).
pub const DSP_ADDR_DVS_STATE_LO: u32 = 0x1183_3300;
/// Stock DSP `02-05` `dsp_dvs_state` end address (exclusive).
pub const DSP_ADDR_DVS_STATE_HI: u32 = 0x1183_3328;
/// Stock DSP `02-05` `dsp_dvs_init` start PC (inclusive).
pub const DSP_ADDR_DVS_INIT_LO: u32 = 0x1180_af44;
/// Stock DSP `02-05` `dsp_dvs_init` end PC (exclusive).
pub const DSP_ADDR_DVS_INIT_HI: u32 = 0x1180_afc0;
/// Stock DSP `02-05` `dvs_flash_erase` guarded entrypoint PC.
pub const DSP_ADDR_DVS_FLASH_ERASE: u32 = 0x1180_ac34;
/// Stock DSP `02-05` `dvs_record_append` guarded entrypoint PC.
pub const DSP_ADDR_DVS_RECORD_APPEND: u32 = 0x1180_ab28;
/// Stock DSP `02-05` `dvs_record_flush` guarded entrypoint PC.
pub const DSP_ADDR_DVS_RECORD_FLUSH: u32 = 0x1180_aa78;

// ---- Fixed queue / buffer capacities ----

/// UART0 hardware RX/TX FIFO capacity in bytes.
pub const DSP_UART_FIFO_CAP: usize = 16;
/// Maximum scripted UART0 probe commands.
pub const DSP_UART_MAX_CMDS: usize = 16;
/// Maximum byte length per scripted or timed UART0 command.
pub const DSP_UART_CMD_BYTES: usize = 16;
/// Maximum scheduled timed UART0 commands.
pub const DSP_TIMED_CMD_MAX: usize = 64;
/// Sparse fallback DVS byte store capacity when no flat NOR buffer is attached.
pub const DSP_DVS_STORE_CAP: usize = 256;
/// Maximum guarded DVS writer entrypoint PCs.
pub const DSP_MAX_GUARD_PCS: usize = MAX_GUARD_PCS;

/// Reason why a fail-loudly DVS / EMIFA flash safety guard tripped.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum DspGuardTrip {
    /// No guard has tripped.
    #[default]
    None = 0,
    /// Write or CFI command targeted the permanently protected SBL region (`[0x6000_0000, 0x6018_0000)`).
    EmifaSbl = 1,
    /// Write targeted EMIFA NOR or post-boot EMIFA config while `dvs_flash_guard` was enabled.
    EmifaNor = 2,
    /// Execution reached a guarded DVS NOR writer entrypoint PC.
    DvsWriterPc = 3,
    /// Unexpected write to `dsp_dvs_state` outside pre-GIE `dsp_dvs_init`.
    DvsStateWrite = 4,
}

impl DspGuardTrip {
    /// Converts a raw `u8` guard trip code into [`DspGuardTrip`].
    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::None),
            1 => Some(Self::EmifaSbl),
            2 => Some(Self::EmifaNor),
            3 => Some(Self::DvsWriterPc),
            4 => Some(Self::DvsStateWrite),
            _ => None,
        }
    }

    /// Human-readable guard trip name.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::EmifaSbl => "emifa_sbl_write",
            Self::EmifaNor => "emifa_nor_write",
            Self::DvsWriterPc => "dvs_writer_entry",
            Self::DvsStateWrite => "dvs_state_unexpected_write",
        }
    }
}

/// Returns the human-readable name for a raw `u8` guard trip code.
#[inline]
pub const fn dsp_guard_trip_name(trip: u8) -> &'static str {
    match DspGuardTrip::from_u8(trip) {
        Some(t) => t.name(),
        None => "unknown",
    }
}

/// JEDEC CFI NOR flash command state machine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum DspCfiState {
    /// Waiting for unlock cycle 1 (`0x6000_0AAA <- 0x00AA`).
    #[default]
    Idle = 0,
    /// Received unlock cycle 1; waiting for unlock cycle 2 (`0x6000_0554/5 <- 0x0055`).
    Unlock1 = 1,
    /// Unlocked; waiting for erase setup (`0x0080`) or write-buffer setup (`0x0025`).
    Unlock2 = 2,
    /// Erase setup received; waiting for erase unlock cycle 1.
    EraseSetup = 3,
    /// Erase unlock cycle 1 received; waiting for erase unlock cycle 2.
    EraseUnlock1 = 4,
    /// Erase unlock cycle 2 received; waiting for sector erase confirm (`0x0030`).
    EraseUnlock2 = 5,
    /// Write-buffer setup received; waiting for word count minus 1 (`0..=15`).
    WbufCount = 6,
    /// Loading halfwords into the 16-word write buffer.
    WbufData = 7,
    /// Waiting for write-buffer program confirm (`0x0029`).
    WbufConfirm = 8,
}

/// Freestanding 96 kHz stereo 24-bit PCM audio injection/capture handler for `McASP0`.
///
/// `slot0` = RX 3rd-IF in / RX AF out, `slot1` = TX mic in / TX IF out.
pub trait DspAudioHandler: Send {
    /// Returns `true` when this handler supplies custom RX stereo frames instead of
    /// the built-in synthetic sine generator.
    fn has_rx(&self) -> bool {
        false
    }

    /// Produces the next RX stereo 24-bit PCM pair `(slot0, slot1)`.
    fn read_rx_frame(&mut self) -> (i32, i32) {
        (0, 0)
    }

    /// Returns `true` when this handler captures outgoing TX stereo frames.
    fn has_tx(&self) -> bool {
        false
    }

    /// Receives one outgoing TX stereo 24-bit PCM pair `(slot0, slot1)`.
    fn write_tx_frame(&mut self, _slot0: i32, _slot1: i32) {}

    /// Optional [`core::any::Any`] downcast hook for host inspection/control of
    /// a concrete handler owned by [`DspBoard`].
    fn as_any_mut(&mut self) -> Option<&mut dyn core::any::Any> {
        None
    }
}

/// Optional Tier-3 AOT/JIT execution hook pluggable into [`DspBoard`].
pub trait C674xAotHook {
    /// Halfword bitmask of AOT-compiled packet entrypoints in L2 RAM.
    fn pkt_hw_mask(&self) -> Option<&[u64]> {
        None
    }

    /// Runs compiled code up to `cycle_limit`, returning `-1` to fall back to
    /// the interpreter for one cycle, or a `C674xStatus as i32` code.
    fn run(&mut self, _cpu: &mut C674xCpu, _state: &mut DspBoardState, _cycle_limit: u64) -> i32 {
        -1
    }

    /// Invalidates external AOT/JIT compiled code (e.g., on L2 reload or SMC).
    fn invalidate(&mut self, _cpu: &mut C674xCpu) {}

    /// Handles an L2 write hitting a compiled code page in `cpu.aot_code_page_mask`.
    fn check_l2_write(&mut self, _cpu: &mut C674xCpu, _off: u32, _size: u32) {}
}

/// Scheduled raw UART0 command packet injected at an exact CPU cycle.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DspTimedCmd {
    /// Simulated CPU cycle at which the packet becomes eligible for injection.
    pub trigger_cycle: u64,
    /// Raw command payload bytes.
    pub bytes: [u8; DSP_UART_CMD_BYTES],
    /// Number of valid bytes in `bytes` (`1..=16`).
    pub len: u8,
    /// `true` once pushed into UART0 RX FIFO.
    pub injected: bool,
}

/// Strict 368.64 MHz C6746 CPU-budget & GP1\[0..1\] hardware load-pin profiler.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct DspProfile {
    /// Total completed INT5 audio ISR executions.
    pub int5_count: u64,
    /// Minimum observed INT5 ISR duration in cycles.
    pub int5_cycles_min: u64,
    /// Maximum observed INT5 ISR duration in cycles.
    pub int5_cycles_max: u64,
    /// Sum of completed INT5 ISR durations in cycles.
    pub int5_cycles_sum: u64,
    /// Number of INT5 ISRs exceeding [`DSP_INT5_BUDGET_CYCLES`].
    pub int5_overruns: u64,

    /// Total completed 4 ms AF frames (12 INT5 DMA ticks each).
    pub frame4ms_count: u64,
    /// Minimum active CPU cycles per 4 ms frame.
    pub frame4ms_active_min: u64,
    /// Maximum active CPU cycles per 4 ms frame.
    pub frame4ms_active_max: u64,
    /// Sum of active CPU cycles across 4 ms frames.
    pub frame4ms_active_sum: u64,
    /// Number of 4 ms frames or GP1\[1\] pulses exceeding budget.
    pub frame4ms_overruns: u64,

    /// Cumulative cycles with `GP1[0]` (`gpio_out01` bit 16) high.
    pub gp1_0_high_cycles: u64,
    /// Cumulative cycles with `GP1[1]` (`gpio_out01` bit 17) high.
    pub gp1_1_high_cycles: u64,
    /// Number of completed `GP1[0]` high pulses.
    pub gp1_0_pulse_count: u64,
    /// Minimum `GP1[0]` pulse duration in cycles.
    pub gp1_0_cycles_min: u64,
    /// Maximum `GP1[0]` pulse duration in cycles.
    pub gp1_0_cycles_max: u64,
    /// Sum of `GP1[0]` pulse durations in cycles.
    pub gp1_0_cycles_sum: u64,
    /// Number of completed `GP1[1]` high pulses.
    pub gp1_1_pulse_count: u64,
    /// Minimum `GP1[1]` pulse duration in cycles.
    pub gp1_1_cycles_min: u64,
    /// Maximum `GP1[1]` pulse duration in cycles.
    pub gp1_1_cycles_max: u64,
    /// Sum of `GP1[1]` pulse durations in cycles.
    pub gp1_1_cycles_sum: u64,

    /// `true` while currently executing inside an INT5 ISR.
    pub in_int5: bool,
    /// Current nested maskable IRQ depth.
    pub irq_depth: u8,
    /// IRQ depth recorded when the active INT5 began.
    pub int5_depth: u8,
    /// `true` while a `GP1[0]` pulse is active.
    pub gp1_0_active: bool,
    /// `true` while a `GP1[1]` pulse is active.
    pub gp1_1_active: bool,
    /// `true` once [`DspBoard::finalize_profile`] has flushed end-of-run checks.
    pub finalized: bool,
    /// CPU cycle when the current INT5 began.
    pub int5_start_cycle: u64,
    /// Cumulative 3 kHz McASP0/EDMA audio DMA ticks.
    pub dma_tick_count: u64,
    /// CPU cycle at the start of the current 4 ms frame window.
    pub frame4ms_window_cycle_start: u64,
    /// Active CPU cycles at the start of the current 4 ms frame window.
    pub frame4ms_window_active_start: u64,
    /// `audio_frame_overruns` count at the start of the current 4 ms frame window.
    pub frame4ms_window_audio_overruns_start: u64,
    /// Last CPU cycle accounted for `GP1[0..1]` high-time integration.
    pub gp1_last_cycle: u64,
    /// CPU cycle of the most recent rising edge on `GP1[0]`.
    pub gp1_0_rise_cycle: u64,
    /// CPU cycle of the most recent rising edge on `GP1[1]`.
    pub gp1_1_rise_cycle: u64,
}

/// 16-byte circular FIFO for UART0 RX/TX.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DspFifo {
    /// Circular byte storage.
    pub buf: [u8; DSP_UART_FIFO_CAP],
    /// Read index.
    pub head: u8,
    /// Write index.
    pub tail: u8,
    /// Current occupancy (`0..=16`).
    pub count: u8,
}

impl DspFifo {
    /// Returns `true` when the FIFO holds zero bytes.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Pushes one byte, dropping the oldest byte if already at capacity.
    pub fn push(&mut self, b: u8) {
        if usize::from(self.count) == DSP_UART_FIFO_CAP {
            self.head = ((usize::from(self.head) + 1) % DSP_UART_FIFO_CAP) as u8;
            self.count -= 1;
        }
        self.buf[usize::from(self.tail)] = b;
        self.tail = ((usize::from(self.tail) + 1) % DSP_UART_FIFO_CAP) as u8;
        self.count += 1;
    }

    /// Pops one byte, returning `0` if empty (matching UART0 RBR behavior).
    pub fn pop(&mut self) -> u8 {
        if self.count == 0 {
            return 0;
        }
        let v = self.buf[usize::from(self.head)];
        self.head = ((usize::from(self.head) + 1) % DSP_UART_FIFO_CAP) as u8;
        self.count -= 1;
        v
    }

    /// Resets the FIFO to empty.
    pub fn clear(&mut self) {
        self.head = 0;
        self.tail = 0;
        self.count = 0;
    }
}

/// Scripted UART0 probe command and captured reply telemetry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DspUartCmd {
    /// NUL-terminated ASCII label buffer.
    pub label: [u8; 32],
    /// Outgoing command bytes injected into UART0 RX.
    pub tx: [u8; DSP_UART_CMD_BYTES],
    /// Number of bytes in `tx`.
    pub tx_len: u8,
    /// Expected number of reply bytes on UART0 TX.
    pub expected_reply: u8,
    /// Captured reply bytes from UART0 TX.
    pub reply: [u8; DSP_UART_CMD_BYTES],
    /// Number of captured reply bytes.
    pub reply_len: u8,
    /// CPU cycle when command was injected, or `-1`.
    pub sent_cycle: i64,
    /// CPU cycle of the first reply byte, or `-1`.
    pub first_reply_cycle: i64,
    /// CPU cycle of the last reply byte, or `-1`.
    pub last_reply_cycle: i64,
}

impl Default for DspUartCmd {
    fn default() -> Self {
        Self {
            label: [0; 32],
            tx: [0; DSP_UART_CMD_BYTES],
            tx_len: 0,
            expected_reply: 0,
            reply: [0; DSP_UART_CMD_BYTES],
            reply_len: 0,
            sent_cycle: -1,
            first_reply_cycle: -1,
            last_reply_cycle: -1,
        }
    }
}

impl DspUartCmd {
    /// Returns the label string slice up to the first NUL byte.
    pub fn label_str(&self) -> &str {
        let len = self
            .label
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(self.label.len());
        core::str::from_utf8(&self.label[..len]).unwrap_or("")
    }
}

/// Sparse fallback DVS byte entry used when no flat NOR buffer is attached.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DspDvsByte {
    /// Physical EMIFA address.
    pub addr: u32,
    /// Stored byte value.
    pub val: u8,
    /// `true` when this slot is populated.
    pub valid: bool,
}

/// Complete non-CPU peripheral, L2 RAM, DVS NOR, and profiler state of [`DspBoard`].
///
/// Kept as a separate field alongside [`DspBoard::cpu`] so CPU execution can
/// borrow `(&mut C674xCpu, DspBus<'_>)` disjointly with zero `unsafe` code.
#[allow(clippy::struct_excessive_bools)]
pub struct DspBoardState {
    /// 256 KiB DSP L2 RAM (`0x1180_0000..0x1184_0000`), heap-allocated.
    pub l2_ram: Box<[u8; DSP_L2_SIZE]>,

    // C64x+ INTC (0x0180_0000)
    /// INTC event flag registers (`EVTFLAG0..3`).
    pub intc_evtflag: [u32; 4],
    /// INTC event mask registers (`EVTMASK0..3`).
    pub intc_evtmask: [u32; 4],
    /// INTC interrupt mux registers (`INTMUX0..3`).
    pub intc_mux: [u32; 4],
    /// Accepted wakeup counts per CPU interrupt line (`0..16`).
    pub wakeups: [u64; 16],

    // PDC (0x0181_0000)
    /// Power-down controller command register (`PDCCMD`).
    pub pdccmd: u32,
    /// Cumulative idle cycles spent with `PDCCMD.MEGPD` armed.
    pub megpd_sleep_cycles: u64,
    /// Cumulative `IDLE` entries.
    pub idle_entries: u64,
    /// Cumulative `IDLE` entries with `PDCCMD.MEGPD` armed.
    pub megpd_idle_entries: u64,
    /// `true` while the current `IDLE` sleep has `MEGPD` armed.
    pub idle_megpd_armed: bool,

    // EDMA3CC (0x01c0_0000)
    /// General EDMA3CC register file (16 KiB, heap-allocated).
    pub edma_regs: Box<[u32; 0x1000]>,
    /// EDMA3CC `PaRAM` sets (128 × 8 words, heap-allocated).
    pub edma_param: Box<[u32; 128 * 8]>,
    /// Event Enable Register (`EER`).
    pub edma_eer: u32,
    /// Interrupt Enable Register (`IER`).
    pub edma_ier: u32,
    /// Interrupt Pending Register (`IPR`).
    pub edma_ipr: u32,
    /// Event Missed Register (`EMR`).
    pub edma_emr: u32,

    // PSC0 / PSC1 / PLLC0 / SYSCFG0
    /// PSC0 module control registers.
    pub psc0_mdctl: [u32; 32],
    /// PSC0 module status registers.
    pub psc0_mdstat: [u32; 32],
    /// PSC1 module control registers.
    pub psc1_mdctl: [u32; 32],
    /// PSC1 module status registers.
    pub psc1_mdstat: [u32; 32],
    /// PLLC0 register backing.
    pub pllc0_regs: [u32; 128],
    /// SYSCFG0 register backing.
    pub syscfg0_regs: [u32; 128],

    // UART0 (0x01c4_2000)
    /// UART0 receive FIFO (`MAIN -> DSP`).
    pub uart_rx: DspFifo,
    /// UART0 transmit FIFO (`DSP -> MAIN`).
    pub uart_tx: DspFifo,
    /// Interrupt Enable Register (`IER`).
    pub uart_ier: u32,
    /// FIFO Control Register (`FCR`).
    pub uart_fcr: u32,
    /// Line Control Register (`LCR`).
    pub uart_lcr: u32,
    /// Modem Control Register (`MCR`).
    pub uart_mcr: u32,
    /// Divisor Latch Low (`DLL`).
    pub uart_dll: u32,
    /// Divisor Latch High (`DLH`).
    pub uart_dlh: u32,
    /// Power and Emulation Management Register (`PWREMU_MGMT`).
    pub uart_pwremu: u32,
    /// Mode Definition Register (`MDR`).
    pub uart_mdr: u32,
    /// `true` while a transmitted UART0 byte is shifting out.
    pub uart_tx_busy: bool,
    /// `true` when a THRE interrupt is pending in `IIR`.
    pub uart_tx_int_pending: bool,
    /// CPU cycle when the current UART0 TX shift completes, or `u64::MAX`.
    pub next_uart_tx_done_cycle: u64,
    /// Total bytes written to UART0 THR.
    pub uart_tx_count: u64,
    /// Total bytes pushed into UART0 RX FIFO.
    pub uart_rx_count: u64,
    /// Scripted UART0 probe commands.
    pub uart_cmds: [DspUartCmd; DSP_UART_MAX_CMDS],
    /// Number of populated scripted UART0 commands.
    pub uart_cmd_count: u8,
    /// Index of the currently active scripted UART0 command, or `-1`.
    pub active_uart_cmd: i8,
    /// Index of the next scripted UART0 command to inject.
    pub next_uart_cmd: u8,
    /// CPU cycle to inject the next scripted UART0 command, or `u64::MAX`.
    pub next_uart_cmd_inject_cycle: u64,
    /// Maximum observed reply latency in cycles across scripted UART0 commands.
    pub uart_max_reply_latency_cycles: u64,

    // Timed UART0 command injection
    /// Cycle-sorted timed UART0 command queue.
    pub timed_cmds: [DspTimedCmd; DSP_TIMED_CMD_MAX],
    /// Total scheduled timed commands.
    pub timed_cmd_count: u8,
    /// Index of the next timed command awaiting injection.
    pub timed_cmd_next: u8,
    /// Total timed commands injected so far.
    pub timed_cmds_injected: u64,
    /// Cycle of the next timed command trigger, or `u64::MAX`.
    pub next_timed_cmd_cycle: u64,
    /// Minimum CPU cycle to settle after the most recent timed command injection.
    pub timed_cmd_settle_until_cycle: u64,
    /// Minimum INT5 frame count to settle after the most recent timed command injection.
    pub timed_cmd_settle_until_int5: u64,

    // McASP0 (0x01d0_0000) + 3 kHz ping-pong audio
    /// `McASP0` register file (5 KiB, heap-allocated).
    pub mcasp_regs: Box<[u32; 0x500]>,
    /// `McASP0` global control (`GBLCTL`).
    pub mcasp_gblctl: u32,
    /// `McASP0` receive status (`RSTAT`).
    pub mcasp_rstat: u32,
    /// `McASP0` transmit status (`XSTAT`).
    pub mcasp_xstat: u32,
    /// `true` once `McASP0` RX/TX + EDMA RX channel 0 have started the 3 kHz audio stream.
    pub audio_stream_started: bool,
    /// Next 3 kHz McASP0/EDMA DMA cycle, or `u64::MAX`.
    pub next_audio_cycle: u64,
    /// Total INT5 audio frames accepted.
    pub int5_frames: u64,
    /// Total non-zero writes to `audio_frame_ready`.
    pub audio_frames_published: u64,
    /// Total `1 -> 0` transitions of `audio_frame_ready`.
    pub audio_frames_consumed: u64,
    /// Number of times `audio_frame_ready` was written non-zero while already non-zero.
    pub audio_frame_overruns: u64,
    /// Total EDMA channel 1 TX audio blocks transferred.
    pub tx_audio_blocks: u64,
    /// Rolling FNV-1a checksum over all TX audio block bytes.
    pub tx_audio_checksum: u64,
    /// Running RX sample counter for the default sine generator.
    pub rx_sample_counter: u64,
    /// Optional custom 96 kHz stereo RX/TX PCM audio handler.
    pub audio_handler: Option<Box<dyn DspAudioHandler>>,

    // GPIO (0x01e2_6000)
    /// GPIO register file.
    pub gpio_regs: [u32; 64],
    /// Banks 0/1 output latch (`OUT_DATA01`).
    pub gpio_out01: u32,
    /// Banks 0/1 input state (`IN_DATA01`: bit 9 = GP0\[9\] RX unmute, bit 28 = GP1\[12\] RX/TX).
    pub gpio_in01: u32,
    /// Banks 6/7 output latch (`OUT_DATA67`).
    pub gpio_out67: u32,
    /// Banks 6/7 input state (`IN_DATA67`).
    pub gpio_in67: u32,
    /// `true` when scripted `GP1[12]` TX toggle is active.
    pub tx_toggle_enabled: bool,
    /// Start INT5 frame for scripted TX toggle (inclusive).
    pub tx_toggle_start_int5: i64,
    /// End INT5 frame for scripted TX toggle (exclusive), or `< 0` for indefinite.
    pub tx_toggle_end_int5: i64,
    /// `true` once `tx_active` in L2 RAM was observed non-zero.
    pub tx_active_observed: bool,
    /// `true` once `tx_active` returned to `0` after being non-zero.
    pub rx_return_observed: bool,

    // ePWM1 (0x01f0_2000)
    /// ePWM1 16-bit register file.
    pub epwm_regs: [u16; 64],
    /// Total writes to ePWM1 `CMPB` (offset `0x14`).
    pub epwm_cmpb_writes: u64,
    /// Most recent value written to ePWM1 `CMPB`.
    pub epwm_cmpb_last: u16,

    // Timer64P2 (0x01f0_c000)
    /// `Timer64P2` register file.
    pub timer2_regs: [u32; 32],
    /// `Timer64P2` divider prescale (default `1`).
    pub timer2_prescale: u64,
    /// Next `Timer64P2` expiry cycle, or `u64::MAX`.
    pub next_timer2_cycle: u64,

    // SPI1 (0x01f0_e000) + ADC101S021
    /// SPI1 register file.
    pub spi1_regs: [u32; 32],
    /// SPI1 receive buffer (`SPIBUF`, bit 31 = `RXEMPTY`).
    pub spi1_buf: u32,
    /// SPI1 interrupt vector register (`INTVEC1`).
    pub spi1_intvec1: u32,
    /// Next SPI1 transfer completion cycle, or `u64::MAX`.
    pub next_spi1_cycle: u64,
    /// Total completed SPI1 transfers.
    pub spi1_transfers: u64,
    /// Completed SPI1 transfers after `GIE=1`.
    pub spi1_steady_transfers: u64,
    /// Cycle of first steady-state SPI1 transfer, or `-1`.
    pub spi1_first_steady_cycle: i64,
    /// Cycle of last steady-state SPI1 transfer, or `-1`.
    pub spi1_last_steady_cycle: i64,
    /// Total INT7 wakeups accepted.
    pub int7_wakeups: u64,
    /// Mock 10-bit ADC101S021 sample shifted left 2 bits into `SPIBUF`.
    pub mock_adc_sample: u32,

    // EMIFA CS2 (0x6000_0000..0x6040_0000) write-guard & DVS backing
    /// Sparse fallback byte store when `dvs_nor_buf` is `None`.
    pub dvs_store: [DspDvsByte; DSP_DVS_STORE_CAP],
    /// Number of entries used in `dvs_store`.
    pub dvs_store_count: u32,
    /// Optional flat heap-allocated DVS NOR buffer covering `[0x6018_0000, 0x6018_0000 + len)`.
    /// Preserved across [`DspBoard::reset`].
    pub dvs_nor_buf: Option<Box<[u8]>>,
    /// `true` when JEDEC CFI NOR state-machine decoding is enabled for EMIFA CS2 writes.
    pub dvs_cfi_enabled: bool,
    /// Current JEDEC CFI NOR state machine state.
    pub dvs_cfi_state: DspCfiState,
    /// Expected number of halfwords in the active CFI write-buffer burst (`1..=16`).
    pub dvs_cfi_wbuf_expected: u8,
    /// Number of halfwords loaded so far into the active CFI write-buffer burst.
    pub dvs_cfi_wbuf_loaded: u8,
    /// Sector base address of the active CFI write-buffer operation.
    pub dvs_cfi_sector_base: u32,
    /// 32-byte write-buffer page base of the active CFI burst.
    pub dvs_cfi_wbuf_page_base: u32,
    /// Buffered target addresses for the active CFI write-buffer burst.
    pub dvs_cfi_wbuf_addr: [u32; DSP_CFI_WBUF_MAX],
    /// Buffered halfwords for the active CFI write-buffer burst.
    pub dvs_cfi_wbuf_data: [u16; DSP_CFI_WBUF_MAX],
    /// Total completed 64 KiB JEDEC sector erases.
    pub dvs_cfi_sectors_erased: u64,
    /// Total completed JEDEC write-buffer program confirms.
    pub dvs_cfi_wbuf_programs: u64,
    /// Total EMIFA writes observed (excluding permitted pre-GIE config writes).
    pub emifa_writes: u64,
    /// Total permanent SBL write-protection faults triggered.
    pub emifa_sbl_faults: u64,

    // Fail-loudly DVS flash safety guards (enabled by default)
    /// `true` to trip fail-closed on DVS NOR writes, writer PCs, and unexpected `dsp_dvs_state` writes.
    pub dvs_flash_guard: bool,
    /// Most recent DVS / EMIFA guard trip reason.
    pub dvs_guard_trip: DspGuardTrip,
    /// CPU PC that tripped `dvs_guard_trip`.
    pub dvs_guard_pc: u32,
    /// Memory address or PC that tripped `dvs_guard_trip`.
    pub dvs_guard_addr: u32,
    /// Guarded DVS NOR flash writer entrypoint PCs.
    pub dvs_writer_pcs: [u32; DSP_MAX_GUARD_PCS],
    /// Number of valid entries in `dvs_writer_pcs`.
    pub dvs_writer_pc_count: u8,
    /// Count of permitted pre-GIE boot writes to `dsp_dvs_state`.
    pub dvs_state_init_writes: u64,
    /// Count of unexpected writes to `dsp_dvs_state` outside `dsp_dvs_init`.
    pub dvs_state_unexpected_writes: u64,

    /// Strict 368.64 MHz CPU-budget & load-pin profiler state.
    pub profile: DspProfile,

    // Run bounds & observation
    /// Maximum CPU cycle limit for [`DspBoard::run`].
    pub max_cycles: u64,
    /// Optional minimum INT5 frame target for [`DspBoard::run`] (`-1` disables).
    pub target_min_int5: i64,
    /// `true` once `cpu.watch_pc` (`dsp_main`) has been reached.
    pub reached_main: bool,
    /// CPU cycle at which `dsp_main` was first reached, or `-1`.
    pub reached_main_cycle: i64,
    /// `true` to stop execution when `cpu.pc == breakpoint_pc`.
    pub stop_on_breakpoint: bool,
    /// Breakpoint PC checked when `stop_on_breakpoint` is `true`.
    pub breakpoint_pc: u32,
}

impl fmt::Debug for DspBoardState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DspBoardState")
            .field("int5_frames", &self.int5_frames)
            .field("uart_rx_count", &self.uart_rx_count)
            .field("uart_tx_count", &self.uart_tx_count)
            .field("dvs_flash_guard", &self.dvs_flash_guard)
            .field("dvs_guard_trip", &self.dvs_guard_trip)
            .field("dvs_nor_attached", &self.dvs_nor_buf.is_some())
            .field("audio_handler_attached", &self.audio_handler.is_some())
            .field("reached_main", &self.reached_main)
            .finish_non_exhaustive()
    }
}

/// Complete TMS320C6746 / FT-891 DSP peripheral board emulator.
#[derive(Debug)]
pub struct DspBoard {
    /// `TMS320C674x` CPU core (with attached heap-allocated [`C674xPktCache`]).
    pub cpu: C674xCpu,
    /// Peripheral, L2 RAM, DVS NOR, and profiler state.
    pub state: DspBoardState,
}

impl Default for DspBoard {
    fn default() -> Self {
        Self::new()
    }
}

// ---- Freestanding IEEE-754 sin(x) ----

#[allow(
    clippy::approx_constant,
    clippy::cast_precision_loss,
    clippy::excessive_precision,
    clippy::unreadable_literal
)]
fn dsp_sin(x: f64) -> f64 {
    const TWO_PI_HI: f64 = 6.28318530717958623200;
    const TWO_PI_LO: f64 = 2.44929359829470641379e-16;
    const PI: f64 = 3.14159265358979323846;
    const HALF_PI: f64 = 1.57079632679489661923;

    let k = (x / TWO_PI_HI) as i64;
    let mut r = (x - (k as f64) * TWO_PI_HI) - (k as f64) * TWO_PI_LO;

    while r > PI {
        r -= TWO_PI_HI;
    }
    while r < -PI {
        r += TWO_PI_HI;
    }
    if r > HALF_PI {
        r = PI - r;
    } else if r < -HALF_PI {
        r = -PI - r;
    }

    let r2 = r * r;
    let mut term = r;
    let mut sum = r;
    for i in 1u32..=10u32 {
        term = -term * r2 / f64::from((2 * i) * (2 * i + 1));
        sum += term;
    }
    sum
}

#[inline]
const fn extract_subword(word: u32, addr: u32, size: u32) -> u64 {
    let shifted = word >> ((addr & 3) * 8);
    if size == 1 {
        (shifted & 0xff) as u64
    } else if size == 2 {
        (shifted & 0xffff) as u64
    } else {
        shifted as u64
    }
}

#[inline]
fn psc_read(mdctl: &[u32; 32], mdstat: &[u32; 32], off: u32) -> u32 {
    if off == 0x128 {
        return 0; // PTSTAT = 0 (idle)
    }
    if (0x800..0x880).contains(&off) {
        return mdstat[((off - 0x800) >> 2) as usize];
    }
    if (0xa00..0xa80).contains(&off) {
        return mdctl[((off - 0xa00) >> 2) as usize];
    }
    0
}

#[inline]
fn psc_write(mdctl: &mut [u32; 32], mdstat: &mut [u32; 32], off: u32, val: u32) {
    if (0xa00..0xa80).contains(&off) {
        let idx = ((off - 0xa00) >> 2) as usize;
        mdctl[idx] = val;
        mdstat[idx] = (mdstat[idx] & !0x3f) | (val & 0x1f);
    }
}

#[inline]
fn prof_record_minmax(
    val: u64,
    count: &mut u64,
    min_out: &mut u64,
    max_out: &mut u64,
    sum_out: &mut u64,
) {
    if *count == 0 {
        *min_out = val;
        *max_out = val;
    } else {
        if val < *min_out {
            *min_out = val;
        }
        if val > *max_out {
            *max_out = val;
        }
    }
    *count += 1;
    *sum_out = sum_out.wrapping_add(val);
}

#[inline]
fn dat_read_le32(p: &[u8]) -> u32 {
    u32::from_le_bytes([p[0], p[1], p[2], p[3]])
}

impl DspBoardState {
    /// Non-generic wrapper for WASM JIT `rt_exec_cold32` so `exec_insn32::<DspBus>` is
    /// monomorphized once inside `ft891-sim-core` instead of duplicated in `ft891-sim-wasm`.
    pub fn rt_exec_cold32_with_aot<'a>(
        &mut self,
        cpu: &mut C674xCpu,
        ci: &C674xInsn,
        aot: Option<&mut (dyn C674xAotHook + 'a)>,
    ) {
        let mut bus = DspBus { state: self, aot };
        cpu.rt_exec_cold32(&mut bus, ci);
    }

    /// Non-generic wrapper for WASM JIT `rt_exec_cold16`.
    pub fn rt_exec_cold16_with_aot<'a>(
        &mut self,
        cpu: &mut C674xCpu,
        ci: &C674xInsn,
        aot: Option<&mut (dyn C674xAotHook + 'a)>,
    ) {
        let mut bus = DspBus { state: self, aot };
        cpu.rt_exec_cold16(&mut bus, ci);
    }
    #[allow(clippy::too_many_lines)]
    fn new_uninitialized() -> Self {
        Self {
            l2_ram: crate::alloc_byte_array(0),
            intc_evtflag: [0; 4],
            intc_evtmask: [0; 4],
            intc_mux: [0x7f7f_7f7f; 4],
            wakeups: [0; 16],
            pdccmd: 0,
            megpd_sleep_cycles: 0,
            idle_entries: 0,
            megpd_idle_entries: 0,
            idle_megpd_armed: false,
            edma_regs: crate::alloc_array(0),
            edma_param: crate::alloc_array(0),
            edma_eer: 0,
            edma_ier: 0,
            edma_ipr: 0,
            edma_emr: 0,
            psc0_mdctl: [0; 32],
            psc0_mdstat: [3; 32],
            psc1_mdctl: [0; 32],
            psc1_mdstat: [3; 32],
            pllc0_regs: [0; 128],
            syscfg0_regs: [0; 128],
            uart_rx: DspFifo::default(),
            uart_tx: DspFifo::default(),
            uart_ier: 0,
            uart_fcr: 0,
            uart_lcr: 0,
            uart_mcr: 0,
            uart_dll: 0x2c,
            uart_dlh: 0x01,
            uart_pwremu: 0,
            uart_mdr: 0,
            uart_tx_busy: false,
            uart_tx_int_pending: false,
            next_uart_tx_done_cycle: u64::MAX,
            uart_tx_count: 0,
            uart_rx_count: 0,
            uart_cmds: [DspUartCmd::default(); DSP_UART_MAX_CMDS],
            uart_cmd_count: 0,
            active_uart_cmd: -1,
            next_uart_cmd: 0,
            next_uart_cmd_inject_cycle: u64::MAX,
            uart_max_reply_latency_cycles: 0,
            timed_cmds: [DspTimedCmd::default(); DSP_TIMED_CMD_MAX],
            timed_cmd_count: 0,
            timed_cmd_next: 0,
            timed_cmds_injected: 0,
            next_timed_cmd_cycle: u64::MAX,
            timed_cmd_settle_until_cycle: 0,
            timed_cmd_settle_until_int5: 0,
            mcasp_regs: crate::alloc_array(0),
            mcasp_gblctl: 0,
            mcasp_rstat: 0,
            mcasp_xstat: 0,
            audio_stream_started: false,
            next_audio_cycle: u64::MAX,
            int5_frames: 0,
            audio_frames_published: 0,
            audio_frames_consumed: 0,
            audio_frame_overruns: 0,
            tx_audio_blocks: 0,
            tx_audio_checksum: 0xcbf2_9ce4_8422_2325,
            rx_sample_counter: 0,
            audio_handler: None,
            gpio_regs: [0; 64],
            gpio_out01: 0,
            gpio_in01: 1 << 28,
            gpio_out67: 0,
            gpio_in67: 0,
            tx_toggle_enabled: false,
            tx_toggle_start_int5: -1,
            tx_toggle_end_int5: -1,
            tx_active_observed: false,
            rx_return_observed: false,
            epwm_regs: [0; 64],
            epwm_cmpb_writes: 0,
            epwm_cmpb_last: 0,
            timer2_regs: [0; 32],
            timer2_prescale: 1,
            next_timer2_cycle: u64::MAX,
            spi1_regs: [0; 32],
            spi1_buf: 0x8000_0000,
            spi1_intvec1: 0,
            next_spi1_cycle: u64::MAX,
            spi1_transfers: 0,
            spi1_steady_transfers: 0,
            spi1_first_steady_cycle: -1,
            spi1_last_steady_cycle: -1,
            int7_wakeups: 0,
            mock_adc_sample: 0x0240,
            dvs_store: [DspDvsByte {
                addr: 0,
                val: 0,
                valid: false,
            }; DSP_DVS_STORE_CAP],
            dvs_store_count: 0,
            dvs_nor_buf: None,
            dvs_cfi_enabled: false,
            dvs_cfi_state: DspCfiState::Idle,
            dvs_cfi_wbuf_expected: 0,
            dvs_cfi_wbuf_loaded: 0,
            dvs_cfi_sector_base: 0,
            dvs_cfi_wbuf_page_base: 0,
            dvs_cfi_wbuf_addr: [0; DSP_CFI_WBUF_MAX],
            dvs_cfi_wbuf_data: [0; DSP_CFI_WBUF_MAX],
            dvs_cfi_sectors_erased: 0,
            dvs_cfi_wbuf_programs: 0,
            emifa_writes: 0,
            emifa_sbl_faults: 0,
            dvs_flash_guard: true,
            dvs_guard_trip: DspGuardTrip::None,
            dvs_guard_pc: 0,
            dvs_guard_addr: 0,
            dvs_writer_pcs: [0; DSP_MAX_GUARD_PCS],
            dvs_writer_pc_count: 0,
            dvs_state_init_writes: 0,
            dvs_state_unexpected_writes: 0,
            profile: DspProfile::default(),
            max_cycles: 6_000_000,
            target_min_int5: -1,
            reached_main: false,
            reached_main_cycle: -1,
            stop_on_breakpoint: false,
            breakpoint_pc: 0,
        }
    }

    #[inline]
    fn read_l2_u16(&self, addr: u32) -> u16 {
        let off = (addr - DSP_L2_BASE) as usize;
        u16::from_le_bytes([self.l2_ram[off], self.l2_ram[off + 1]])
    }

    #[inline]
    fn read_l2_u32(&self, addr: u32) -> u32 {
        let off = (addr - DSP_L2_BASE) as usize;
        u32::from_le_bytes([
            self.l2_ram[off],
            self.l2_ram[off + 1],
            self.l2_ram[off + 2],
            self.l2_ram[off + 3],
        ])
    }

    #[inline]
    fn write_l2_u32(&mut self, addr: u32, val: u32) {
        let off = (addr - DSP_L2_BASE) as usize;
        self.l2_ram[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }

    fn raise_intc_event(&mut self, cpu: &mut C674xCpu, evt: u32) {
        if evt >= 128 {
            return;
        }
        self.intc_evtflag[(evt >> 5) as usize] |= 1u32 << (evt & 31);
        for n in 4u32..16u32 {
            let mapped = (self.intc_mux[(n >> 2) as usize] >> ((n & 3) * 8)) & 0x7f;
            if mapped == evt {
                cpu.irq(n);
            }
        }
    }

    fn on_uart_tx_byte(&mut self, cpu: &C674xCpu, byte: u8) {
        if self.active_uart_cmd >= 0 && (self.active_uart_cmd as u8) < self.uart_cmd_count {
            let idx = self.active_uart_cmd as usize;
            let cmd = &mut self.uart_cmds[idx];
            if cmd.sent_cycle >= 0 && cmd.reply_len < cmd.expected_reply {
                if cmd.first_reply_cycle < 0 {
                    cmd.first_reply_cycle = cpu.cycle as i64;
                }
                cmd.last_reply_cycle = cpu.cycle as i64;
                if usize::from(cmd.reply_len) < DSP_UART_CMD_BYTES {
                    cmd.reply[usize::from(cmd.reply_len)] = byte;
                }
                cmd.reply_len += 1;
                let latency = cpu.cycle.saturating_sub(cmd.sent_cycle as u64);
                if latency > self.uart_max_reply_latency_cycles {
                    self.uart_max_reply_latency_cycles = latency;
                }
                if cmd.reply_len >= cmd.expected_reply {
                    self.active_uart_cmd = -1;
                    if self.next_uart_cmd < self.uart_cmd_count {
                        self.next_uart_cmd_inject_cycle = cpu.cycle.saturating_add(40_000);
                    }
                }
            }
        }
    }

    fn inject_uart_rx_bytes(&mut self, cpu: &mut C674xCpu, bytes: &[u8]) {
        for &b in bytes {
            self.uart_rx.push(b);
            self.uart_rx_count += 1;
        }
        if (self.uart_ier & 1) != 0 && !self.uart_rx.is_empty() {
            self.raise_intc_event(cpu, 0x26);
        }
    }

    fn earliest_pending_event_cycle(&self) -> u64 {
        self.next_audio_cycle
            .min(self.next_spi1_cycle)
            .min(self.next_timer2_cycle)
            .min(self.next_uart_tx_done_cycle)
            .min(self.next_uart_cmd_inject_cycle)
            .min(self.next_timed_cmd_cycle)
    }

    #[inline]
    fn sync_cpu_run_limit(&self, cpu: &mut C674xCpu) {
        let e = self.earliest_pending_event_cycle();
        if e < cpu.run_limit {
            cpu.run_limit = e;
        }
    }

    fn maybe_arm_deferred_timed_cmd(&mut self, cpu: &mut C674xCpu) {
        if self.timed_cmd_next < self.timed_cmd_count {
            let tc = &self.timed_cmds[usize::from(self.timed_cmd_next)];
            if cpu.cycle >= tc.trigger_cycle
                && usize::from(self.uart_rx.count) + usize::from(tc.len) <= DSP_UART_FIFO_CAP
            {
                self.next_timed_cmd_cycle = cpu.cycle;
                self.sync_cpu_run_limit(cpu);
            }
        }
    }

    fn board_stop_conditions_met(&self, cpu: &C674xCpu) -> bool {
        if self.target_min_int5 <= 0 {
            return false;
        }
        if (self.int5_frames as i64) < self.target_min_int5 {
            return false;
        }
        if self.active_uart_cmd >= 0 || self.next_uart_cmd < self.uart_cmd_count {
            return false;
        }
        if self.timed_cmd_next < self.timed_cmd_count {
            return false;
        }
        if self.timed_cmds_injected > 0 {
            if self.uart_rx.count != 0 || self.uart_tx_busy {
                return false;
            }
            if cpu.cycle < self.timed_cmd_settle_until_cycle {
                return false;
            }
            if self.audio_stream_started && self.int5_frames < self.timed_cmd_settle_until_int5 {
                return false;
            }
        }
        !self.tx_toggle_enabled || self.rx_return_observed
    }

    fn maybe_check_stop_soon(&self, cpu: &mut C674xCpu, stop_at: u64) {
        if self.board_stop_conditions_met(cpu) && stop_at < cpu.run_limit {
            cpu.run_limit = stop_at;
        }
    }

    fn uart0_read(&mut self, cpu: &mut C674xCpu, off: u32) -> u32 {
        match off {
            0x00 => {
                let v = u32::from(self.uart_rx.pop());
                self.maybe_arm_deferred_timed_cmd(cpu);
                v
            }
            0x04 => self.uart_ier,
            0x08 => {
                let fifo_bits = if (self.uart_fcr & 1) != 0 { 0xc0 } else { 0x00 };
                if (self.uart_ier & 1) != 0 && !self.uart_rx.is_empty() {
                    return fifo_bits | 0x04; // RDA
                }
                if (self.uart_ier & 2) != 0 && !self.uart_tx_busy && self.uart_tx_int_pending {
                    self.uart_tx_int_pending = false;
                    return fifo_bits | 0x02; // THRE
                }
                fifo_bits | 0x01 // No interrupt pending
            }
            0x0c => self.uart_lcr,
            0x10 => self.uart_mcr,
            0x14 => {
                let mut lsr = 0u32;
                if !self.uart_rx.is_empty() {
                    lsr |= 0x01; // DR
                }
                if !self.uart_tx_busy {
                    lsr |= 0x60; // THRE | TEMT
                }
                lsr
            }
            0x20 => self.uart_dll,
            0x24 => self.uart_dlh,
            0x30 => self.uart_pwremu,
            0x34 => self.uart_mdr,
            _ => 0,
        }
    }

    fn uart0_write(&mut self, cpu: &mut C674xCpu, off: u32, val: u32) {
        match off {
            0x00 => {
                let byte = (val & 0xff) as u8;
                self.uart_tx_count += 1;
                self.uart_tx.push(byte);
                self.on_uart_tx_byte(cpu, byte);
                self.uart_tx_busy = true;
                self.uart_tx_int_pending = false;
                let div = ((self.uart_dlh & 0xff) << 8) | (self.uart_dll & 0xff);
                let byte_cycles = if div > 0 {
                    (10u64 * 16 * u64::from(div) * 2).min(96_000)
                } else {
                    4_000
                };
                self.next_uart_tx_done_cycle = cpu.cycle.saturating_add(byte_cycles);
            }
            0x04 => {
                let prev = self.uart_ier;
                self.uart_ier = val & 0x0f;
                if (self.uart_ier & 1) != 0 && !self.uart_rx.is_empty() {
                    self.raise_intc_event(cpu, 0x26);
                }
                if (self.uart_ier & 2) != 0 && (prev & 2) == 0 && !self.uart_tx_busy {
                    self.uart_tx_int_pending = true;
                    self.raise_intc_event(cpu, 0x26);
                }
            }
            0x08 => {
                self.uart_fcr = val & 0xff;
                if (val & 0x02) != 0 {
                    self.uart_rx.clear();
                    self.maybe_arm_deferred_timed_cmd(cpu);
                }
                if (val & 0x04) != 0 {
                    self.uart_tx.clear();
                }
            }
            0x0c => self.uart_lcr = val & 0xff,
            0x10 => self.uart_mcr = val & 0xff,
            0x20 => self.uart_dll = val & 0xff,
            0x24 => self.uart_dlh = val & 0xff,
            0x30 => self.uart_pwremu = val,
            0x34 => self.uart_mdr = val & 0xff,
            _ => {}
        }
    }

    // ---- SPI1 dynamic timing ----

    fn compute_spi1_transfer_cycles(&self, use_wdelay: bool) -> u64 {
        let fmt0 = self.spi1_regs[0x50 >> 2];
        let mut charlen = fmt0 & 0x1f;
        let prescale = (fmt0 >> 8) & 0xff;
        if charlen == 0 {
            charlen = 16;
        }
        let mut cycles = u64::from(charlen) * 2 * (u64::from(prescale) + 1);
        if use_wdelay {
            let wdelay = (fmt0 >> 24) & 0x3f;
            if wdelay > 0 {
                cycles += 2 * (u64::from(wdelay) + 2);
            }
        }
        cycles.max(16)
    }

    fn schedule_spi1_transfer(&mut self, cpu: &C674xCpu, use_wdelay: bool) {
        self.next_spi1_cycle = cpu
            .cycle
            .saturating_add(self.compute_spi1_transfer_cycles(use_wdelay));
    }

    fn complete_spi1_transfer(&mut self, cpu: &mut C674xCpu) {
        self.next_spi1_cycle = u64::MAX;
        self.spi1_buf = (self.mock_adc_sample & 0x3ff) << 2;
        self.spi1_intvec1 = 0x24; // RX buffer full
        self.spi1_transfers += 1;
        if cpu.gie_enabled_cycle != u64::MAX {
            self.spi1_steady_transfers += 1;
            if self.spi1_first_steady_cycle < 0 {
                self.spi1_first_steady_cycle = cpu.cycle as i64;
            }
            self.spi1_last_steady_cycle = cpu.cycle as i64;
        }
        let spi_int0 = self.spi1_regs[0x08 >> 2];
        if (spi_int0 & (1 << 8)) != 0 {
            self.raise_intc_event(cpu, 0x2b);
        }
    }

    // ---- Profiler helpers ----

    fn prof_sync_gp1(&mut self, cpu: &C674xCpu) {
        let now = cpu.cycle;
        if now > self.profile.gp1_last_cycle {
            let dt = now - self.profile.gp1_last_cycle;
            if (self.gpio_out01 & (1 << 16)) != 0 {
                self.profile.gp1_0_high_cycles += dt;
            }
            if (self.gpio_out01 & (1 << 17)) != 0 {
                self.profile.gp1_1_high_cycles += dt;
            }
            self.profile.gp1_last_cycle = now;
        }
    }

    fn prof_on_gpio01_change(&mut self, cpu: &C674xCpu, prev: u32, next: u32) {
        let now = cpu.cycle;
        let diff = prev ^ next;
        if (diff & (1 << 16)) != 0 {
            if (next & (1 << 16)) != 0 {
                self.profile.gp1_0_rise_cycle = now;
                self.profile.gp1_0_active = true;
            } else if self.profile.gp1_0_active {
                let dur = now.saturating_sub(self.profile.gp1_0_rise_cycle);
                prof_record_minmax(
                    dur,
                    &mut self.profile.gp1_0_pulse_count,
                    &mut self.profile.gp1_0_cycles_min,
                    &mut self.profile.gp1_0_cycles_max,
                    &mut self.profile.gp1_0_cycles_sum,
                );
                self.profile.gp1_0_active = false;
            }
        }
        if (diff & (1 << 17)) != 0 {
            if (next & (1 << 17)) != 0 {
                self.profile.gp1_1_rise_cycle = now;
                self.profile.gp1_1_active = true;
            } else if self.profile.gp1_1_active {
                let dur = now.saturating_sub(self.profile.gp1_1_rise_cycle);
                prof_record_minmax(
                    dur,
                    &mut self.profile.gp1_1_pulse_count,
                    &mut self.profile.gp1_1_cycles_min,
                    &mut self.profile.gp1_1_cycles_max,
                    &mut self.profile.gp1_1_cycles_sum,
                );
                if dur > DSP_FRAME4MS_BUDGET_CYCLES {
                    self.profile.frame4ms_overruns += 1;
                }
                self.profile.gp1_1_active = false;
            }
        }
    }

    fn finalize_profile(&mut self, cpu: &C674xCpu) {
        self.prof_sync_gp1(cpu);
        if !self.profile.finalized {
            if self.profile.in_int5 && cpu.cycle > self.profile.int5_start_cycle {
                let dur = cpu.cycle - self.profile.int5_start_cycle;
                if dur > DSP_INT5_BUDGET_CYCLES {
                    self.profile.int5_overruns += 1;
                }
            }
            if self.profile.gp1_1_active && cpu.cycle > self.profile.gp1_1_rise_cycle {
                let dur = cpu.cycle - self.profile.gp1_1_rise_cycle;
                if dur > DSP_FRAME4MS_BUDGET_CYCLES {
                    self.profile.frame4ms_overruns += 1;
                }
            }
            self.profile.finalized = true;
        }
    }

    // ---- McASP0 + EDMA3CC 3 kHz ping-pong audio ----

    fn maybe_start_audio_stream(&mut self, cpu: &C674xCpu) {
        if self.audio_stream_started {
            return;
        }
        let rx_active = (self.mcasp_gblctl & 0x1c) == 0x1c;
        let tx_active = (self.mcasp_gblctl & 0x1c00) == 0x1c00;
        let edma_rx = (self.edma_eer & 1) != 0;
        if rx_active && tx_active && edma_rx {
            self.audio_stream_started = true;
            self.next_audio_cycle = cpu.cycle.saturating_add(DSP_AUDIO_PERIOD);
            self.profile.dma_tick_count = 0;
            self.profile.frame4ms_window_cycle_start = cpu.cycle;
            self.profile.frame4ms_window_active_start = cpu.active_cycles;
            self.profile.frame4ms_window_audio_overruns_start = self.audio_frame_overruns;
        }
    }

    fn reload_param_set(&mut self, ch: usize, link_byte_off: u32) {
        if link_byte_off == 0xffff {
            return;
        }
        let rel = if (0x4000..0x5000).contains(&link_byte_off) {
            link_byte_off - 0x4000
        } else {
            link_byte_off
        };
        if rel + 32 > 0x1000 {
            return;
        }
        let src_idx = (rel >> 2) as usize;
        let dst_idx = ch * 8;
        for i in 0..8 {
            self.edma_param[dst_idx + i] = self.edma_param[src_idx + i];
        }
    }

    #[allow(
        clippy::cast_precision_loss,
        clippy::similar_names,
        clippy::too_many_lines
    )]
    fn run_audio_dma_transfer(&mut self, cpu: &mut C674xCpu) {
        self.next_audio_cycle = cpu.cycle.saturating_add(DSP_AUDIO_PERIOD);

        // Per-4 ms AF-frame (12 exact 122,880-cycle DMA ticks) active-cycle profiling
        self.profile.dma_tick_count += 1;
        if self.profile.dma_tick_count % DSP_FRAME4MS_INT5_TICKS == 0 {
            let delta_total = cpu
                .cycle
                .saturating_sub(self.profile.frame4ms_window_cycle_start);
            let mut delta_active = cpu
                .active_cycles
                .saturating_sub(self.profile.frame4ms_window_active_start);
            if delta_total > DSP_FRAME4MS_BUDGET_CYCLES && delta_active > DSP_FRAME4MS_BUDGET_CYCLES
            {
                let excess = delta_total - DSP_FRAME4MS_BUDGET_CYCLES;
                delta_active = delta_active.saturating_sub(excess);
            }
            prof_record_minmax(
                delta_active,
                &mut self.profile.frame4ms_count,
                &mut self.profile.frame4ms_active_min,
                &mut self.profile.frame4ms_active_max,
                &mut self.profile.frame4ms_active_sum,
            );
            if delta_active > DSP_FRAME4MS_BUDGET_CYCLES
                || self.audio_frame_overruns > self.profile.frame4ms_window_audio_overruns_start
            {
                self.profile.frame4ms_overruns += 1;
            }
            self.profile.frame4ms_window_cycle_start = cpu.cycle;
            self.profile.frame4ms_window_active_start = cpu.active_cycles;
            self.profile.frame4ms_window_audio_overruns_start = self.audio_frame_overruns;
        }

        // Channel 0 (RX): McASP0 -> L2 RAM using live PaRAM 0
        if (self.edma_eer & 1) != 0 {
            let opt0 = self.edma_param[0];
            let abcnt0 = self.edma_param[2];
            let dst0 = self.edma_param[3];
            let link0 = self.edma_param[5] & 0xffff;
            let acnt0 = abcnt0 & 0xffff;
            let bcnt0 = (abcnt0 >> 16) & 0xffff;
            let total = acnt0.wrapping_mul(if bcnt0 > 0 { bcnt0 } else { 1 });
            if (DSP_L2_BASE..=DSP_L2_END).contains(&dst0) && total <= DSP_L2_END - dst0 {
                let use_rx_cb = self
                    .audio_handler
                    .as_deref()
                    .is_some_and(DspAudioHandler::has_rx);
                if use_rx_cb {
                    let mut handler = self.audio_handler.take();
                    if let Some(h) = handler.as_deref_mut() {
                        let mut off = 0u32;
                        while off + 8 <= total {
                            let (s0, s1) = h.read_rx_frame();
                            self.write_l2_u32(dst0 + off, s0 as u32);
                            self.write_l2_u32(dst0 + off + 4, s1 as u32);
                            self.rx_sample_counter += 2;
                            off += 8;
                        }
                        if off + 4 <= total {
                            let (s0, _) = h.read_rx_frame();
                            self.write_l2_u32(dst0 + off, s0 as u32);
                            self.rx_sample_counter += 1;
                        }
                    }
                    self.audio_handler = handler;
                } else {
                    let mut off = 0u32;
                    while off + 4 <= total {
                        let sample = (dsp_sin((self.rx_sample_counter as f64) * 0.130_899_69)
                            * 32_768.0) as i32;
                        self.rx_sample_counter += 1;
                        self.write_l2_u32(dst0 + off, sample as u32);
                        off += 4;
                    }
                }
            }
            self.reload_param_set(0, link0);
            if (opt0 & (1 << 20)) != 0 {
                let tcc = (opt0 >> 12) & 0x3f;
                if tcc < 32 {
                    self.edma_ipr |= 1u32 << tcc;
                    if (self.edma_ier & (1u32 << tcc)) != 0 {
                        self.raise_intc_event(cpu, 0x08);
                    }
                }
            }
        }

        // Channel 1 (TX): L2 RAM -> McASP0 using live PaRAM 1
        if (self.edma_eer & 2) != 0 {
            let abcnt1 = self.edma_param[8 + 2];
            let src1 = self.edma_param[8 + 1];
            let link1 = self.edma_param[8 + 5] & 0xffff;
            let acnt1 = abcnt1 & 0xffff;
            let bcnt1 = (abcnt1 >> 16) & 0xffff;
            let total = acnt1.wrapping_mul(if bcnt1 > 0 { bcnt1 } else { 1 });
            if (DSP_L2_BASE..=DSP_L2_END).contains(&src1) && total <= DSP_L2_END - src1 {
                let base_off = (src1 - DSP_L2_BASE) as usize;
                for i in 0..total as usize {
                    self.tx_audio_checksum ^= u64::from(self.l2_ram[base_off + i]);
                    self.tx_audio_checksum = self.tx_audio_checksum.wrapping_mul(0x0100_0000_01b3);
                }
                let use_tx_cb = self
                    .audio_handler
                    .as_deref()
                    .is_some_and(DspAudioHandler::has_tx);
                if use_tx_cb {
                    let mut handler = self.audio_handler.take();
                    if let Some(h) = handler.as_deref_mut() {
                        let mut off = 0u32;
                        while off + 8 <= total {
                            let s0 = self.read_l2_u32(src1 + off) as i32;
                            let s1 = self.read_l2_u32(src1 + off + 4) as i32;
                            h.write_tx_frame(s0, s1);
                            off += 8;
                        }
                        if off + 4 <= total {
                            let s0 = self.read_l2_u32(src1 + off) as i32;
                            h.write_tx_frame(s0, 0);
                        }
                    }
                    self.audio_handler = handler;
                }
                self.tx_audio_blocks += 1;
            }
            self.reload_param_set(1, link1);
        }
    }

    // ---- Timer64P2 (0x01f0_c000) ----

    fn update_timer2_schedule(&mut self, cpu: &C674xCpu) {
        let tcr = self.timer2_regs[0x20 >> 2];
        let enamode12 = (tcr >> 6) & 3;
        let prd12 = self.timer2_regs[0x18 >> 2];
        if enamode12 != 0 && prd12 != 0 {
            let presc = if self.timer2_prescale > 0 {
                self.timer2_prescale
            } else {
                1
            };
            let period = ((u64::from(prd12) * 2) / presc).max(1_000);
            if self.next_timer2_cycle == u64::MAX {
                self.next_timer2_cycle = cpu.cycle.saturating_add(period);
            }
        } else {
            self.next_timer2_cycle = u64::MAX;
        }
    }

    fn fire_timer2(&mut self, cpu: &mut C674xCpu) {
        let tcr = self.timer2_regs[0x20 >> 2];
        let enamode12 = (tcr >> 6) & 3;
        let prd12 = self.timer2_regs[0x18 >> 2];
        if enamode12 == 2 && prd12 != 0 {
            let presc = if self.timer2_prescale > 0 {
                self.timer2_prescale
            } else {
                1
            };
            let period = ((u64::from(prd12) * 2) / presc).max(1_000);
            self.next_timer2_cycle = cpu.cycle.saturating_add(period);
        } else {
            self.next_timer2_cycle = u64::MAX;
        }
        let intctl = self.timer2_regs[0x44 >> 2];
        self.timer2_regs[0x44 >> 2] = intctl | 0x02; // PRDINTSTAT12
        if (intctl & 0x01) != 0 {
            self.raise_intc_event(cpu, 0x19);
        }
    }

    // ---- EMIFA CS2 DVS backing store & JEDEC CFI NOR model ----

    fn dvs_read_byte(&self, addr: u32) -> u8 {
        if addr >= DSP_EMIFA_SBL_END {
            if let Some(buf) = self.dvs_nor_buf.as_deref() {
                let off = (addr - DSP_EMIFA_SBL_END) as usize;
                return buf.get(off).copied().unwrap_or(0xff);
            }
        }
        for entry in &self.dvs_store[..self.dvs_store_count as usize] {
            if entry.valid && entry.addr == addr {
                return entry.val;
            }
        }
        0xff
    }

    fn dvs_write_byte(&mut self, addr: u32, val: u8) {
        if addr >= DSP_EMIFA_SBL_END {
            if let Some(buf) = self.dvs_nor_buf.as_deref_mut() {
                let off = (addr - DSP_EMIFA_SBL_END) as usize;
                if let Some(slot) = buf.get_mut(off) {
                    *slot = val;
                }
                return;
            }
        }
        let count = self.dvs_store_count as usize;
        for entry in &mut self.dvs_store[..count] {
            if entry.valid && entry.addr == addr {
                entry.val = val;
                return;
            }
        }
        if count < DSP_DVS_STORE_CAP {
            self.dvs_store[count] = DspDvsByte {
                addr,
                val,
                valid: true,
            };
            self.dvs_store_count += 1;
        }
    }

    fn dvs_program_byte(&mut self, addr: u32, val: u8) {
        if addr >= DSP_EMIFA_SBL_END {
            if let Some(buf) = self.dvs_nor_buf.as_deref_mut() {
                let off = (addr - DSP_EMIFA_SBL_END) as usize;
                if let Some(slot) = buf.get_mut(off) {
                    *slot &= val;
                }
                return;
            }
        }
        let cur = self.dvs_read_byte(addr);
        self.dvs_write_byte(addr, cur & val);
    }

    fn dvs_erase_sector(&mut self, sector_base: u32) {
        if !(DSP_EMIFA_SBL_END..DSP_EMIFA_CS2_END).contains(&sector_base) {
            return;
        }
        if let Some(buf) = self.dvs_nor_buf.as_deref_mut() {
            let off = (sector_base - DSP_EMIFA_SBL_END) as usize;
            if off < buf.len() {
                let n = (buf.len() - off).min(DSP_CFI_SECTOR_SIZE as usize);
                buf[off..off + n].fill(0xff);
            }
        }
        let sector_end = sector_base + DSP_CFI_SECTOR_SIZE;
        for entry in &mut self.dvs_store[..self.dvs_store_count as usize] {
            if entry.valid && entry.addr >= sector_base && entry.addr < sector_end {
                entry.valid = false;
            }
        }
    }

    fn dvs_trip_sbl_fault(&mut self, cpu: &mut C674xCpu, addr: u32) {
        self.dvs_cfi_state = DspCfiState::Idle;
        self.dvs_cfi_wbuf_expected = 0;
        self.dvs_cfi_wbuf_loaded = 0;
        self.emifa_sbl_faults += 1;
        self.dvs_guard_trip = DspGuardTrip::EmifaSbl;
        self.dvs_guard_pc = cpu.pc;
        self.dvs_guard_addr = addr;
        cpu.set_fault(C674xStatus::FaultFlashWrite, addr);
    }

    #[allow(clippy::too_many_lines)]
    fn dvs_cfi_handle_write(&mut self, cpu: &mut C674xCpu, addr: u32, size: u32, val: u32) {
        let hw = (val & 0xffff) as u16;
        let is_unlock_555 = size == 2 && addr == DSP_EMIFA_CS2_BASE + 0x0aaa;
        // C674x STH to 0x60000555 drops bit 0 on the 16-bit bus (0x60000554); accept both.
        let is_unlock_2aa = size == 2 && (addr & !1) == DSP_EMIFA_CS2_BASE + 0x0554;

        match self.dvs_cfi_state {
            DspCfiState::Idle => {
                if is_unlock_555 && hw == 0x00aa {
                    self.dvs_cfi_state = DspCfiState::Unlock1;
                    return;
                }
                if addr < DSP_EMIFA_SBL_END {
                    self.dvs_trip_sbl_fault(cpu, addr);
                }
            }
            DspCfiState::Unlock1 => {
                if is_unlock_2aa && hw == 0x0055 {
                    self.dvs_cfi_state = DspCfiState::Unlock2;
                    return;
                }
                if addr < DSP_EMIFA_SBL_END {
                    self.dvs_trip_sbl_fault(cpu, addr);
                    return;
                }
                self.dvs_cfi_state = DspCfiState::Idle;
            }
            DspCfiState::Unlock2 => {
                if is_unlock_555 && hw == 0x0080 {
                    self.dvs_cfi_state = DspCfiState::EraseSetup;
                    return;
                }
                if addr < DSP_EMIFA_SBL_END {
                    self.dvs_trip_sbl_fault(cpu, addr);
                    return;
                }
                if size == 2 && addr < DSP_EMIFA_CS2_END && hw == 0x0025 {
                    self.dvs_cfi_sector_base = addr & !(DSP_CFI_SECTOR_SIZE - 1);
                    self.dvs_cfi_wbuf_expected = 0;
                    self.dvs_cfi_wbuf_loaded = 0;
                    self.dvs_cfi_state = DspCfiState::WbufCount;
                    return;
                }
                self.dvs_cfi_state = DspCfiState::Idle;
            }
            DspCfiState::EraseSetup => {
                if is_unlock_555 && hw == 0x00aa {
                    self.dvs_cfi_state = DspCfiState::EraseUnlock1;
                    return;
                }
                if addr < DSP_EMIFA_SBL_END {
                    self.dvs_trip_sbl_fault(cpu, addr);
                    return;
                }
                self.dvs_cfi_state = DspCfiState::Idle;
            }
            DspCfiState::EraseUnlock1 => {
                if is_unlock_2aa && hw == 0x0055 {
                    self.dvs_cfi_state = DspCfiState::EraseUnlock2;
                    return;
                }
                if addr < DSP_EMIFA_SBL_END {
                    self.dvs_trip_sbl_fault(cpu, addr);
                    return;
                }
                self.dvs_cfi_state = DspCfiState::Idle;
            }
            DspCfiState::EraseUnlock2 => {
                if addr < DSP_EMIFA_SBL_END {
                    self.dvs_trip_sbl_fault(cpu, addr);
                    return;
                }
                if size == 2 && addr < DSP_EMIFA_CS2_END && hw == 0x0030 {
                    self.dvs_erase_sector(addr & !(DSP_CFI_SECTOR_SIZE - 1));
                    self.dvs_cfi_sectors_erased += 1;
                }
                self.dvs_cfi_state = DspCfiState::Idle;
            }
            DspCfiState::WbufCount => {
                if addr < DSP_EMIFA_SBL_END {
                    self.dvs_trip_sbl_fault(cpu, addr);
                    return;
                }
                if size == 2
                    && addr < DSP_EMIFA_CS2_END
                    && (addr & !(DSP_CFI_SECTOR_SIZE - 1)) == self.dvs_cfi_sector_base
                    && usize::from(hw) < DSP_CFI_WBUF_MAX
                {
                    self.dvs_cfi_wbuf_expected = (hw + 1) as u8;
                    self.dvs_cfi_wbuf_loaded = 0;
                    self.dvs_cfi_state = DspCfiState::WbufData;
                    return;
                }
                self.dvs_cfi_state = DspCfiState::Idle;
            }
            DspCfiState::WbufData => {
                if addr < DSP_EMIFA_SBL_END {
                    self.dvs_trip_sbl_fault(cpu, addr);
                    return;
                }
                if size == 2
                    && addr.saturating_add(1) < DSP_EMIFA_CS2_END
                    && (addr & !(DSP_CFI_SECTOR_SIZE - 1)) == self.dvs_cfi_sector_base
                    && self.dvs_cfi_wbuf_loaded < self.dvs_cfi_wbuf_expected
                    && usize::from(self.dvs_cfi_wbuf_loaded) < DSP_CFI_WBUF_MAX
                {
                    let aligned = addr & !1;
                    let page_base = aligned & !(DSP_CFI_WBUF_PAGE_SIZE - 1);
                    if self.dvs_cfi_wbuf_loaded == 0 {
                        self.dvs_cfi_wbuf_page_base = page_base;
                    } else if page_base != self.dvs_cfi_wbuf_page_base {
                        self.dvs_cfi_state = DspCfiState::Idle;
                        self.dvs_cfi_wbuf_expected = 0;
                        self.dvs_cfi_wbuf_loaded = 0;
                        return;
                    }
                    let idx = usize::from(self.dvs_cfi_wbuf_loaded);
                    self.dvs_cfi_wbuf_loaded += 1;
                    self.dvs_cfi_wbuf_addr[idx] = aligned;
                    self.dvs_cfi_wbuf_data[idx] = hw;
                    if self.dvs_cfi_wbuf_loaded >= self.dvs_cfi_wbuf_expected {
                        self.dvs_cfi_state = DspCfiState::WbufConfirm;
                    }
                    return;
                }
                self.dvs_cfi_state = DspCfiState::Idle;
                self.dvs_cfi_wbuf_expected = 0;
                self.dvs_cfi_wbuf_loaded = 0;
            }
            DspCfiState::WbufConfirm => {
                if addr < DSP_EMIFA_SBL_END {
                    self.dvs_trip_sbl_fault(cpu, addr);
                    return;
                }
                if size == 2
                    && addr < DSP_EMIFA_CS2_END
                    && (addr & !(DSP_CFI_SECTOR_SIZE - 1)) == self.dvs_cfi_sector_base
                    && hw == 0x0029
                {
                    for k in 0..usize::from(self.dvs_cfi_wbuf_loaded) {
                        let wa = self.dvs_cfi_wbuf_addr[k];
                        let wd = self.dvs_cfi_wbuf_data[k];
                        self.dvs_program_byte(wa, (wd & 0xff) as u8);
                        self.dvs_program_byte(wa + 1, (wd >> 8) as u8);
                    }
                    self.dvs_cfi_wbuf_programs += 1;
                }
                self.dvs_cfi_state = DspCfiState::Idle;
                self.dvs_cfi_wbuf_expected = 0;
                self.dvs_cfi_wbuf_loaded = 0;
            }
        }
    }

    // ---- MMIO Read / Write ----

    /// Performs an MMIO read at `addr` of `size` bytes (`1`, `2`, `4`, or `8`).
    #[allow(clippy::too_many_lines)]
    pub fn mmio_read(&mut self, cpu: &mut C674xCpu, addr: u32, size: u32) -> u64 {
        // Hot steady-state peripherals first (UART0 polling, GPIO, SPI1, INTC)
        // UART0 (0x01c4_2000)
        if (addr & 0xffff_f000) == DSP_UART0_BASE {
            let w = self.uart0_read(cpu, addr & 0xff);
            return extract_subword(w, addr, size);
        }
        // GPIO (0x01e2_6000)
        if (addr & 0xffff_f000) == DSP_GPIO_BASE {
            let off = addr & 0xff;
            let word = if off == 0x14 {
                self.gpio_out01
            } else if off == 0x20 {
                let dir01 = self.gpio_regs[0x10 >> 2];
                (self.gpio_in01 & dir01) | (self.gpio_out01 & !dir01)
            } else if off == 0x8c {
                self.gpio_out67
            } else if off == 0x98 {
                let dir67 = self.gpio_regs[0x88 >> 2];
                (self.gpio_in67 & dir67) | (self.gpio_out67 & !dir67)
            } else if ((off >> 2) as usize) < 64 {
                self.gpio_regs[(off >> 2) as usize]
            } else {
                0
            };
            return extract_subword(word, addr, size);
        }
        // SPI1 (0x01f0_e000)
        if (addr & 0xffff_f000) == DSP_SPI1_BASE {
            let off = addr & 0xff;
            let word = if off == 0x40 {
                let w = self.spi1_buf;
                self.spi1_buf |= 0x8000_0000; // Mark RXEMPTY after read
                self.spi1_intvec1 = 0;
                w
            } else if off == 0x64 {
                self.spi1_intvec1
            } else if ((off >> 2) as usize) < 32 {
                self.spi1_regs[(off >> 2) as usize]
            } else {
                0
            };
            return extract_subword(word, addr, size);
        }
        // C64x+ INTC (0x0180_0000..0x0180_0fff)
        if (addr & 0xffff_f000) == DSP_INTC_BASE {
            let off = addr & 0xfff;
            let word = if off < 0x10 {
                self.intc_evtflag[(off >> 2) as usize]
            } else if (0x80..0x90).contains(&off) {
                self.intc_evtmask[((off - 0x80) >> 2) as usize]
            } else if (0xa0..0xb0).contains(&off) {
                let idx = ((off - 0xa0) >> 2) as usize;
                self.intc_evtflag[idx] & !self.intc_evtmask[idx]
            } else if (0x100..0x110).contains(&off) {
                self.intc_mux[((off - 0x100) >> 2) as usize]
            } else {
                0
            };
            return extract_subword(word, addr, size);
        }
        // EMIFA CS2 (0x6000_0000..0x603f_ffff)
        if (DSP_EMIFA_CS2_BASE..DSP_EMIFA_CS2_END).contains(&addr) {
            let mut out = 0u64;
            for i in 0..size {
                out |= u64::from(self.dvs_read_byte(addr.wrapping_add(i))) << (i * 8);
            }
            return out;
        }
        // PDCCMD (0x0181_0000)
        if addr == DSP_PDCCMD_ADDR {
            return u64::from(self.pdccmd);
        }
        // EDMA3CC (0x01c0_0000..0x01c0_7fff)
        if (addr & 0xffff_8000) == DSP_EDMA_BASE {
            let off = addr & 0x7fff;
            let word = if (0x4000..0x5000).contains(&off) {
                self.edma_param[((off - 0x4000) >> 2) as usize]
            } else if off == 0x2220 || off == 0x1020 || off == 0x2230 || off == 0x1030 {
                self.edma_eer
            } else if off == 0x2250 || off == 0x1050 || off == 0x2260 || off == 0x1060 {
                self.edma_ier
            } else if off == 0x2268 || off == 0x1068 {
                self.edma_ipr
            } else if off == 0x0300 || off == 0x0308 {
                self.edma_emr
            } else if ((off >> 2) as usize) < 0x1000 {
                self.edma_regs[(off >> 2) as usize]
            } else {
                0
            };
            return extract_subword(word, addr, size);
        }
        // PSC0 (0x01c1_0000)
        if (addr & 0xffff_f000) == DSP_PSC0_BASE {
            return extract_subword(
                psc_read(&self.psc0_mdctl, &self.psc0_mdstat, addr & 0xfff),
                addr,
                size,
            );
        }
        // PLLC0 (0x01c1_1000)
        if (addr & 0xffff_f000) == DSP_PLLC0_BASE {
            let off = addr & 0xfff;
            let word = if off == 0x13c {
                0
            } else if ((off >> 2) as usize) < 128 {
                self.pllc0_regs[(off >> 2) as usize]
            } else {
                0
            };
            return extract_subword(word, addr, size);
        }
        // SYSCFG0 (0x01c1_4000)
        if (addr & 0xffff_f000) == DSP_SYSCFG0_BASE {
            let off = addr & 0xfff;
            let word = if ((off >> 2) as usize) < 128 {
                self.syscfg0_regs[(off >> 2) as usize]
            } else {
                0
            };
            return extract_subword(word, addr, size);
        }
        // McASP0 (0x01d0_0000..0x01d0_3fff)
        if (addr & 0xffff_c000) == DSP_MCASP0_BASE {
            let off = addr & 0x3fff;
            let word = if off == 0x44 || off == 0x60 || off == 0xa0 {
                self.mcasp_gblctl
            } else if off == 0x80 {
                self.mcasp_rstat
            } else if off == 0xc0 {
                self.mcasp_xstat
            } else if ((off >> 2) as usize) < 0x500 {
                self.mcasp_regs[(off >> 2) as usize]
            } else {
                0
            };
            return extract_subword(word, addr, size);
        }
        // PSC1 (0x01e2_7000)
        if (addr & 0xffff_f000) == DSP_PSC1_BASE {
            return extract_subword(
                psc_read(&self.psc1_mdctl, &self.psc1_mdstat, addr & 0xfff),
                addr,
                size,
            );
        }
        // ePWM1 (0x01f0_2000)
        if (addr & 0xffff_f000) == DSP_EPWM1_BASE {
            let off = addr & 0xff;
            if size == 2 && ((off >> 1) as usize) < 64 {
                let mut v = u32::from(self.epwm_regs[(off >> 1) as usize]);
                if off == 0x0e {
                    v &= !0x0300;
                }
                return u64::from(v);
            }
            let lo = if ((off >> 1) as usize) < 64 {
                u32::from(self.epwm_regs[(off >> 1) as usize])
            } else {
                0
            };
            let hi_idx = u32::midpoint(off, 2) as usize;
            let hi = if hi_idx < 64 {
                u32::from(self.epwm_regs[hi_idx])
            } else {
                0
            };
            return extract_subword(lo | (hi << 16), addr, size);
        }
        // Timer64P2 (0x01f0_c000)
        if (addr & 0xffff_f000) == DSP_TIMER2_BASE {
            let off = addr & 0xff;
            let word = if ((off >> 2) as usize) < 32 {
                self.timer2_regs[(off >> 2) as usize]
            } else {
                0
            };
            return extract_subword(word, addr, size);
        }
        0
    }

    /// Performs an MMIO write at `addr` of `size` bytes (`1`, `2`, `4`, or `8`).
    #[allow(clippy::too_many_lines)]
    pub fn mmio_write(&mut self, cpu: &mut C674xCpu, addr: u32, size: u32, raw_val: u64) {
        let val = raw_val as u32;

        // EMIFA NOR flash write-guard (0x6000_0000..0x68ff_ffff)
        if (DSP_EMIFA_CS2_BASE..DSP_EMIFA_GUARD_END).contains(&addr) {
            if addr >= DSP_EMIFA_NOR_END {
                if addr < DSP_EMIFA_CFG_END && cpu.gie_enabled_cycle == u64::MAX {
                    return;
                }
                self.emifa_writes += 1;
                if self.dvs_flash_guard {
                    self.dvs_guard_trip = DspGuardTrip::EmifaNor;
                    self.dvs_guard_pc = cpu.pc;
                    self.dvs_guard_addr = addr;
                    cpu.set_fault(C674xStatus::FaultFlashWrite, addr);
                }
                return;
            }
            self.emifa_writes += 1;
            if !self.dvs_flash_guard && self.dvs_cfi_enabled {
                self.dvs_cfi_handle_write(cpu, addr, size, val);
                return;
            }
            if addr < DSP_EMIFA_SBL_END {
                self.dvs_trip_sbl_fault(cpu, addr);
                return;
            }
            if self.dvs_flash_guard {
                self.dvs_guard_trip = DspGuardTrip::EmifaNor;
                self.dvs_guard_pc = cpu.pc;
                self.dvs_guard_addr = addr;
                cpu.set_fault(C674xStatus::FaultFlashWrite, addr);
                return;
            }
            if addr < DSP_EMIFA_CS2_END {
                for i in 0..size {
                    self.dvs_write_byte(addr.wrapping_add(i), (raw_val >> (i * 8)) as u8);
                }
            }
            return;
        }
        // C64x+ INTC (0x0180_0000)
        if (addr & 0xffff_f000) == DSP_INTC_BASE {
            let off = addr & 0xfff;
            if (0x20..0x30).contains(&off) {
                let bank = (off - 0x20) >> 2;
                for bit in 0u32..32u32 {
                    if (val & (1u32 << bit)) != 0 {
                        self.raise_intc_event(cpu, bank * 32 + bit);
                    }
                }
            } else if (0x40..0x50).contains(&off) {
                self.intc_evtflag[((off - 0x40) >> 2) as usize] &= !val;
            } else if (0x80..0x90).contains(&off) {
                self.intc_evtmask[((off - 0x80) >> 2) as usize] = val;
            } else if (0x100..0x110).contains(&off) {
                self.intc_mux[((off - 0x100) >> 2) as usize] = val;
            }
            return;
        }
        // PDCCMD (0x0181_0000): enforce Supervisor mode (TSR.CXM == 0, bits 7:6)
        if addr == DSP_PDCCMD_ADDR {
            let cxm = (cpu.ctrl[C674xCtrlReg::Tsr.idx()] >> 6) & 3;
            if cxm != 0 {
                cpu.set_fault(C674xStatus::FaultPrivilege, addr);
                return;
            }
            self.pdccmd = val;
            return;
        }
        // EDMA3CC (0x01c0_0000)
        if (addr & 0xffff_8000) == DSP_EDMA_BASE {
            let off = addr & 0x7fff;
            if (0x4000..0x5000).contains(&off) {
                self.edma_param[((off - 0x4000) >> 2) as usize] = val;
            } else if off == 0x2230 || off == 0x1030 {
                self.edma_eer |= val;
                self.maybe_start_audio_stream(cpu);
                self.sync_cpu_run_limit(cpu);
            } else if off == 0x2228 || off == 0x1028 {
                self.edma_eer &= !val;
            } else if off == 0x2260 || off == 0x1060 {
                self.edma_ier |= val;
            } else if off == 0x2258 || off == 0x1058 {
                self.edma_ier &= !val;
            } else if off == 0x2270 || off == 0x1070 {
                self.edma_ipr &= !val;
            } else if off == 0x0308 {
                self.edma_emr &= !val;
            } else if ((off >> 2) as usize) < 0x1000 {
                self.edma_regs[(off >> 2) as usize] = val;
            }
            return;
        }
        // PSC0
        if (addr & 0xffff_f000) == DSP_PSC0_BASE {
            psc_write(
                &mut self.psc0_mdctl,
                &mut self.psc0_mdstat,
                addr & 0xfff,
                val,
            );
            return;
        }
        // PLLC0
        if (addr & 0xffff_f000) == DSP_PLLC0_BASE {
            let off = addr & 0xfff;
            if ((off >> 2) as usize) < 128 {
                self.pllc0_regs[(off >> 2) as usize] = val;
            }
            return;
        }
        // SYSCFG0
        if (addr & 0xffff_f000) == DSP_SYSCFG0_BASE {
            let off = addr & 0xfff;
            if ((off >> 2) as usize) < 128 {
                self.syscfg0_regs[(off >> 2) as usize] = val;
            }
            return;
        }
        // UART0
        if (addr & 0xffff_f000) == DSP_UART0_BASE {
            self.uart0_write(cpu, addr & 0xff, val);
            self.sync_cpu_run_limit(cpu);
            self.maybe_check_stop_soon(cpu, cpu.cycle.saturating_add(1));
            return;
        }
        // McASP0
        if (addr & 0xffff_c000) == DSP_MCASP0_BASE {
            let off = addr & 0x3fff;
            if off == 0x44 {
                self.mcasp_gblctl = val;
                self.maybe_start_audio_stream(cpu);
                self.sync_cpu_run_limit(cpu);
            } else if off == 0x60 {
                self.mcasp_gblctl = (self.mcasp_gblctl & !0x1f) | (val & 0x1f);
                self.maybe_start_audio_stream(cpu);
                self.sync_cpu_run_limit(cpu);
            } else if off == 0xa0 {
                self.mcasp_gblctl = (self.mcasp_gblctl & !0x1f00) | (val & 0x1f00);
                self.maybe_start_audio_stream(cpu);
                self.sync_cpu_run_limit(cpu);
            } else if off == 0x80 {
                self.mcasp_rstat &= !val;
            } else if off == 0xc0 {
                self.mcasp_xstat &= !val;
            } else if ((off >> 2) as usize) < 0x500 {
                self.mcasp_regs[(off >> 2) as usize] = val;
            }
            return;
        }
        // GPIO
        if (addr & 0xffff_f000) == DSP_GPIO_BASE {
            let off = addr & 0xff;
            if off == 0x14 || off == 0x18 || off == 0x1c {
                let prev = self.gpio_out01;
                self.prof_sync_gp1(cpu);
                if off == 0x14 {
                    self.gpio_out01 = val;
                } else if off == 0x18 {
                    self.gpio_out01 |= val;
                } else {
                    self.gpio_out01 &= !val;
                }
                self.prof_on_gpio01_change(cpu, prev, self.gpio_out01);
            } else if off == 0x8c {
                self.gpio_out67 = val;
            } else if off == 0x90 {
                self.gpio_out67 |= val;
            } else if off == 0x94 {
                self.gpio_out67 &= !val;
            } else if ((off >> 2) as usize) < 64 {
                self.gpio_regs[(off >> 2) as usize] = val;
            }
            return;
        }
        // PSC1
        if (addr & 0xffff_f000) == DSP_PSC1_BASE {
            psc_write(
                &mut self.psc1_mdctl,
                &mut self.psc1_mdstat,
                addr & 0xfff,
                val,
            );
            return;
        }
        // ePWM1
        if (addr & 0xffff_f000) == DSP_EPWM1_BASE {
            let off = addr & 0xff;
            if size == 2 && ((off >> 1) as usize) < 64 {
                self.epwm_regs[(off >> 1) as usize] = val as u16;
                if off == 0x14 {
                    self.epwm_cmpb_writes += 1;
                    self.epwm_cmpb_last = (val & 0xffff) as u16;
                }
            } else if size == 4 && (u32::midpoint(off, 2) as usize) < 64 {
                self.epwm_regs[(off >> 1) as usize] = val as u16;
                self.epwm_regs[u32::midpoint(off, 2) as usize] = (val >> 16) as u16;
                if off == 0x14 {
                    self.epwm_cmpb_writes += 1;
                    self.epwm_cmpb_last = (val & 0xffff) as u16;
                } else if off == 0x12 {
                    self.epwm_cmpb_writes += 1;
                    self.epwm_cmpb_last = ((val >> 16) & 0xffff) as u16;
                }
            }
            return;
        }
        // Timer64P2
        if (addr & 0xffff_f000) == DSP_TIMER2_BASE {
            let off = addr & 0xff;
            if off == 0x44 {
                let prev = self.timer2_regs[(off >> 2) as usize];
                let mut next = (prev & !0x03) | (val & 0x01);
                if (val & 0x02) == 0 {
                    next |= prev & 0x02;
                }
                self.timer2_regs[(off >> 2) as usize] = next;
            } else if ((off >> 2) as usize) < 32 {
                self.timer2_regs[(off >> 2) as usize] = val;
            }
            if off == 0x20 || off == 0x18 || off == 0x44 {
                self.update_timer2_schedule(cpu);
                self.sync_cpu_run_limit(cpu);
            }
            return;
        }
        // SPI1
        if (addr & 0xffff_f000) == DSP_SPI1_BASE {
            let off = addr & 0xff;
            if ((off >> 2) as usize) < 32 {
                self.spi1_regs[(off >> 2) as usize] = val;
            }
            if off == 0x38 || off == 0x3c {
                self.schedule_spi1_transfer(cpu, off == 0x3c && (val & (1 << 26)) != 0);
                self.sync_cpu_run_limit(cpu);
            }
        }
    }

    fn on_l2_write(&mut self, cpu: &mut C674xCpu, addr: u32, size: u32, val: u64) {
        if addr < DSP_ADDR_DVS_STATE_HI && addr.saturating_add(size) > DSP_ADDR_DVS_STATE_LO {
            let stock_boot_init = cpu.gie_enabled_cycle == u64::MAX
                && (DSP_ADDR_DVS_INIT_LO..DSP_ADDR_DVS_INIT_HI).contains(&cpu.pc);
            if stock_boot_init {
                self.dvs_state_init_writes += 1;
            } else {
                self.dvs_state_unexpected_writes += 1;
                if self.dvs_flash_guard {
                    self.dvs_guard_trip = DspGuardTrip::DvsStateWrite;
                    self.dvs_guard_pc = cpu.pc;
                    self.dvs_guard_addr = addr;
                    cpu.set_fault(C674xStatus::FaultFlashWrite, addr);
                    return;
                }
            }
        }
        if size != 2 {
            return;
        }
        if addr == DSP_ADDR_AUDIO_FRAME_READY {
            let prev = self.read_l2_u16(DSP_ADDR_AUDIO_FRAME_READY);
            let next = (val & 0xffff) as u16;
            if next != 0 {
                if prev != 0 {
                    self.audio_frame_overruns += 1;
                }
                self.audio_frames_published += 1;
            } else if prev != 0 {
                self.audio_frames_consumed += 1;
            }
        } else if addr == DSP_ADDR_TX_ACTIVE {
            let next = (val & 0xffff) as u16;
            if next != 0 {
                self.tx_active_observed = true;
            } else if self.tx_active_observed {
                self.rx_return_observed = true;
                self.maybe_check_stop_soon(cpu, cpu.cycle.saturating_add(1));
            }
        }
    }

    fn on_irq_accept(&mut self, cpu: &mut C674xCpu, irq_num: u32) {
        if irq_num < 16 {
            self.wakeups[irq_num as usize] += 1;
        }
        self.profile.irq_depth = self.profile.irq_depth.wrapping_add(1);
        if irq_num == 5 {
            self.int5_frames += 1;
            if !self.profile.in_int5 {
                self.profile.in_int5 = true;
                self.profile.int5_depth = self.profile.irq_depth;
                self.profile.int5_start_cycle = cpu.cycle;
            }
            if self.next_uart_cmd == 0
                && self.uart_cmd_count > 0
                && self.next_uart_cmd_inject_cycle == u64::MAX
                && self.int5_frames >= 3
                && cpu.cycle < cpu.run_limit
            {
                cpu.run_limit = cpu.cycle;
            }
            if self.tx_toggle_enabled
                && ((self.int5_frames as i64) == self.tx_toggle_start_int5
                    || (self.int5_frames as i64) == self.tx_toggle_end_int5)
                && cpu.cycle < cpu.run_limit
            {
                cpu.run_limit = cpu.cycle;
            }
            self.maybe_check_stop_soon(cpu, cpu.cycle);
        }
        if irq_num == 7 {
            self.int7_wakeups += 1;
        }
    }

    fn on_irq_return(&mut self, cpu: &C674xCpu) {
        if self.profile.in_int5 && self.profile.irq_depth == self.profile.int5_depth {
            // B.S2 IRP takes 5 delay slots before returning to IRP (lands at cycle + 6)
            let end_cycle = cpu.cycle.saturating_add(6);
            let dur = end_cycle.saturating_sub(self.profile.int5_start_cycle);
            prof_record_minmax(
                dur,
                &mut self.profile.int5_count,
                &mut self.profile.int5_cycles_min,
                &mut self.profile.int5_cycles_max,
                &mut self.profile.int5_cycles_sum,
            );
            if dur > DSP_INT5_BUDGET_CYCLES {
                self.profile.int5_overruns += 1;
            }
            self.profile.in_int5 = false;
        }
        if self.profile.irq_depth > 0 {
            self.profile.irq_depth -= 1;
        }
    }

    fn on_guard_pc(&mut self, cpu: &mut C674xCpu, pc: u32) {
        self.dvs_guard_trip = DspGuardTrip::DvsWriterPc;
        self.dvs_guard_pc = pc;
        self.dvs_guard_addr = pc;
        cpu.set_fault(C674xStatus::FaultFlashWrite, pc);
    }

    fn sync_dvs_guards(&self, cpu: &mut C674xCpu) {
        if self.dvs_flash_guard {
            cpu.set_guard_pcs(&self.dvs_writer_pcs[..usize::from(self.dvs_writer_pc_count)]);
            cpu.bus_watch_write2_lo = DSP_ADDR_DVS_STATE_LO;
            cpu.bus_watch_write2_hi = DSP_ADDR_DVS_STATE_HI;
        } else {
            cpu.set_guard_pcs(&[]);
            cpu.bus_watch_write2_lo = 0;
            cpu.bus_watch_write2_hi = 0;
        }
    }

    #[allow(clippy::too_many_lines)]
    fn reset_peripherals(&mut self, cpu: &mut C674xCpu) {
        self.intc_evtflag = [0; 4];
        self.intc_evtmask = [0; 4];
        self.intc_mux = [0x7f7f_7f7f; 4];
        self.wakeups = [0; 16];
        self.pdccmd = 0;
        self.megpd_sleep_cycles = 0;
        self.idle_entries = 0;
        self.megpd_idle_entries = 0;
        self.idle_megpd_armed = false;

        self.edma_regs.fill(0);
        self.edma_param.fill(0);
        self.edma_eer = 0;
        self.edma_ier = 0;
        self.edma_ipr = 0;
        self.edma_emr = 0;

        self.psc0_mdctl = [0; 32];
        self.psc0_mdstat = [3; 32];
        self.psc1_mdctl = [0; 32];
        self.psc1_mdstat = [3; 32];
        self.pllc0_regs = [0; 128];
        self.syscfg0_regs = [0; 128];

        self.uart_rx.clear();
        self.uart_tx.clear();
        self.uart_ier = 0;
        self.uart_fcr = 0;
        self.uart_lcr = 0;
        self.uart_mcr = 0;
        self.uart_dll = 0x2c;
        self.uart_dlh = 0x01;
        self.uart_pwremu = 0;
        self.uart_mdr = 0;
        self.uart_tx_busy = false;
        self.uart_tx_int_pending = false;
        self.next_uart_tx_done_cycle = u64::MAX;
        self.uart_tx_count = 0;
        self.uart_rx_count = 0;
        self.uart_cmd_count = 0;
        self.active_uart_cmd = -1;
        self.next_uart_cmd = 0;
        self.next_uart_cmd_inject_cycle = u64::MAX;
        self.uart_max_reply_latency_cycles = 0;
        self.timed_cmd_count = 0;
        self.timed_cmd_next = 0;
        self.timed_cmds_injected = 0;
        self.next_timed_cmd_cycle = u64::MAX;
        self.timed_cmd_settle_until_cycle = 0;
        self.timed_cmd_settle_until_int5 = 0;

        self.mcasp_regs.fill(0);
        self.mcasp_gblctl = 0;
        self.mcasp_rstat = 0;
        self.mcasp_xstat = 0;
        self.audio_stream_started = false;
        self.next_audio_cycle = u64::MAX;
        self.int5_frames = 0;
        self.audio_frames_published = 0;
        self.audio_frames_consumed = 0;
        self.audio_frame_overruns = 0;
        self.tx_audio_blocks = 0;
        self.tx_audio_checksum = 0xcbf2_9ce4_8422_2325;
        self.rx_sample_counter = 0;
        self.audio_handler = None;

        self.gpio_regs = [0; 64];
        self.gpio_regs[0x10 >> 2] = 0xffff_ffff;
        self.gpio_regs[0x88 >> 2] = 0xffff_ffff;
        self.gpio_out01 = 0;
        self.gpio_in01 = 1 << 28; // GP1[12] bit 28: 1 = RX, 0 = TX
        self.gpio_out67 = 0;
        self.gpio_in67 = 0;
        self.tx_toggle_enabled = false;
        self.tx_toggle_start_int5 = -1;
        self.tx_toggle_end_int5 = -1;
        self.tx_active_observed = false;
        self.rx_return_observed = false;

        self.epwm_regs = [0; 64];
        self.epwm_cmpb_writes = 0;
        self.epwm_cmpb_last = 0;

        self.timer2_regs = [0; 32];
        self.timer2_prescale = 1;
        self.next_timer2_cycle = u64::MAX;

        self.spi1_regs = [0; 32];
        self.spi1_buf = 0x8000_0000; // RXEMPTY = 1
        self.spi1_intvec1 = 0;
        self.next_spi1_cycle = u64::MAX;
        self.spi1_transfers = 0;
        self.spi1_steady_transfers = 0;
        self.spi1_first_steady_cycle = -1;
        self.spi1_last_steady_cycle = -1;
        self.int7_wakeups = 0;
        self.mock_adc_sample = 0x0240;

        for entry in &mut self.dvs_store {
            entry.valid = false;
        }
        self.dvs_store_count = 0;
        self.dvs_cfi_enabled = false;
        self.dvs_cfi_state = DspCfiState::Idle;
        self.dvs_cfi_wbuf_expected = 0;
        self.dvs_cfi_wbuf_loaded = 0;
        self.dvs_cfi_sector_base = 0;
        self.dvs_cfi_wbuf_page_base = 0;
        self.dvs_cfi_sectors_erased = 0;
        self.dvs_cfi_wbuf_programs = 0;
        self.emifa_writes = 0;
        self.emifa_sbl_faults = 0;

        self.dvs_flash_guard = true;
        self.dvs_guard_trip = DspGuardTrip::None;
        self.dvs_guard_pc = 0;
        self.dvs_guard_addr = 0;
        self.dvs_writer_pcs = [0; DSP_MAX_GUARD_PCS];
        self.dvs_writer_pcs[0] = DSP_ADDR_DVS_FLASH_ERASE;
        self.dvs_writer_pcs[1] = DSP_ADDR_DVS_RECORD_APPEND;
        self.dvs_writer_pcs[2] = DSP_ADDR_DVS_RECORD_FLUSH;
        self.dvs_writer_pc_count = 3;
        self.dvs_state_init_writes = 0;
        self.dvs_state_unexpected_writes = 0;

        self.profile = DspProfile::default();

        self.max_cycles = 6_000_000;
        self.target_min_int5 = -1;
        self.reached_main = false;
        self.reached_main_cycle = -1;
        self.stop_on_breakpoint = false;
        self.breakpoint_pc = 0;

        cpu.watch_pc = DSP_ADDR_MAIN;
        cpu.watch_pc_cycle = -1;
        cpu.watch_pc_hit = 0;
        self.sync_dvs_guards(cpu);
    }

    fn service_peripherals(&mut self, cpu: &mut C674xCpu) {
        let cyc = cpu.cycle;
        if cyc >= self.next_spi1_cycle {
            self.complete_spi1_transfer(cpu);
        }
        if cyc >= self.next_audio_cycle {
            self.run_audio_dma_transfer(cpu);
        }
        if cyc >= self.next_timer2_cycle {
            self.fire_timer2(cpu);
        }
        if cyc >= self.next_uart_tx_done_cycle {
            self.next_uart_tx_done_cycle = u64::MAX;
            self.uart_tx_busy = false;
            if (self.uart_ier & 2) != 0 {
                self.uart_tx_int_pending = true;
                self.raise_intc_event(cpu, 0x26);
            }
        }
        if cyc >= self.next_uart_cmd_inject_cycle {
            self.next_uart_cmd_inject_cycle = u64::MAX;
            if self.active_uart_cmd < 0 && self.next_uart_cmd < self.uart_cmd_count {
                let idx = usize::from(self.next_uart_cmd);
                self.active_uart_cmd = self.next_uart_cmd as i8;
                self.next_uart_cmd += 1;
                let tx_len = usize::from(self.uart_cmds[idx].tx_len);
                let expected_reply = self.uart_cmds[idx].expected_reply;
                let tx_copy = self.uart_cmds[idx].tx;
                self.uart_cmds[idx].sent_cycle = cyc as i64;
                self.inject_uart_rx_bytes(cpu, &tx_copy[..tx_len]);
                if expected_reply == 0 {
                    self.active_uart_cmd = -1;
                    if self.next_uart_cmd < self.uart_cmd_count {
                        self.next_uart_cmd_inject_cycle = cyc.saturating_add(40_000);
                    }
                }
            }
        }
        if cyc >= self.next_timed_cmd_cycle {
            while self.timed_cmd_next < self.timed_cmd_count
                && cyc >= self.timed_cmds[usize::from(self.timed_cmd_next)].trigger_cycle
            {
                let idx = usize::from(self.timed_cmd_next);
                let len = usize::from(self.timed_cmds[idx].len);
                if usize::from(self.uart_rx.count) + len > DSP_UART_FIFO_CAP {
                    // Wait for the DSP to drain UART0 RX FIFO rather than overflowing it
                    break;
                }
                let bytes_copy = self.timed_cmds[idx].bytes;
                self.timed_cmd_next += 1;
                self.timed_cmds[idx].injected = true;
                self.timed_cmds_injected += 1;
                self.inject_uart_rx_bytes(cpu, &bytes_copy[..len]);
                self.timed_cmd_settle_until_cycle = cyc.saturating_add(DSP_FRAME4MS_BUDGET_CYCLES);
                self.timed_cmd_settle_until_int5 = self.int5_frames + DSP_FRAME4MS_INT5_TICKS;
            }
            if self.timed_cmd_next < self.timed_cmd_count {
                let next_cyc = self.timed_cmds[usize::from(self.timed_cmd_next)].trigger_cycle;
                self.next_timed_cmd_cycle = if next_cyc > cyc { next_cyc } else { u64::MAX };
            } else {
                self.next_timed_cmd_cycle = u64::MAX;
            }
        }
        if self.tx_toggle_enabled {
            if self.tx_toggle_start_int5 >= 0
                && (self.int5_frames as i64) >= self.tx_toggle_start_int5
                && (self.tx_toggle_end_int5 < 0
                    || (self.int5_frames as i64) < self.tx_toggle_end_int5)
            {
                self.gpio_in01 &= !(1 << 28); // Low = TX
            } else {
                self.gpio_in01 |= 1 << 28; // High = RX
            }
        }
    }

    fn advance_board_idle(
        &mut self,
        cpu: &mut C674xCpu,
        end_cycle: u64,
        allow_external_wake: bool,
    ) -> C674xStatus {
        let mut woke = false;
        while cpu.cycle < end_cycle {
            if (cpu.ctrl[C674xCtrlReg::Ifr.idx()] & cpu.ctrl[C674xCtrlReg::Ier.idx()] & 0xfff0) != 0
            {
                woke = true;
                break;
            }
            let next_evt = self.earliest_pending_event_cycle();
            if next_evt == u64::MAX && !allow_external_wake {
                cpu.set_fault(C674xStatus::FaultIdleDeadlock, cpu.pc);
                return cpu.status_enum();
            }
            let target = next_evt.min(end_cycle);
            let sleep = if target > cpu.cycle {
                target - cpu.cycle
            } else {
                1
            };
            cpu.cycle += sleep;
            cpu.idle_cycles += sleep;
            if self.idle_megpd_armed {
                self.megpd_sleep_cycles += sleep;
            }
            self.service_peripherals(cpu);
        }
        if !woke
            && (cpu.ctrl[C674xCtrlReg::Ifr.idx()] & cpu.ctrl[C674xCtrlReg::Ier.idx()] & 0xfff0) != 0
        {
            woke = true;
        }
        if woke || !allow_external_wake {
            // PDCCMD MEGPD bit is one-shot per IDLE entry
            self.pdccmd &= !(1 << 16);
            self.idle_megpd_armed = false;
            cpu.in_idle = 0;
            if cpu.status == C674xStatus::Idle as u8 {
                cpu.status = C674xStatus::Ok as u8;
            }
        }
        cpu.status_enum()
    }

    fn handle_board_idle(&mut self, cpu: &mut C674xCpu) -> C674xStatus {
        self.idle_megpd_armed = (self.pdccmd & (1 << 16)) != 0;
        self.idle_entries += 1;
        if self.idle_megpd_armed {
            self.megpd_idle_entries += 1;
        }
        let max_cycles = self.max_cycles;
        self.advance_board_idle(cpu, max_cycles, false)
    }
}

/// Disjoint-borrow bus adapter wiring [`C674xCpu`] to [`DspBoardState`] and an
/// optional Tier-3 [`C674xAotHook`].
pub struct DspBus<'a, 'h, 'o> {
    /// Mutable borrow of DSP board peripheral & L2 state.
    pub state: &'a mut DspBoardState,
    /// Optional mutable borrow of an external AOT/JIT backend.
    pub aot: Option<&'h mut (dyn C674xAotHook + 'o)>,
}

impl C674xBus for DspBus<'_, '_, '_> {
    #[inline]
    fn l2_ram(&self) -> &[u8] {
        &self.state.l2_ram[..]
    }

    #[inline]
    fn l2_ram_mut(&mut self) -> &mut [u8] {
        &mut self.state.l2_ram[..]
    }

    #[inline]
    fn l2_base(&self) -> u32 {
        DSP_L2_BASE
    }

    #[inline]
    fn mmio_read(&mut self, cpu: &mut C674xCpu, addr: u32, size: u32) -> u64 {
        self.state.mmio_read(cpu, addr, size)
    }

    #[inline]
    fn mmio_write(&mut self, cpu: &mut C674xCpu, addr: u32, size: u32, val: u64) {
        self.state.mmio_write(cpu, addr, size, val);
    }

    #[inline]
    fn has_on_l2_write(&self) -> bool {
        true
    }

    #[inline]
    fn on_l2_write(&mut self, cpu: &mut C674xCpu, addr: u32, size: u32, val: u64) {
        self.state.on_l2_write(cpu, addr, size, val);
    }

    #[inline]
    fn on_irq_accept(&mut self, cpu: &mut C674xCpu, irq_num: u32) {
        self.state.on_irq_accept(cpu, irq_num);
    }

    #[inline]
    fn on_irq_return(&mut self, cpu: &mut C674xCpu) {
        self.state.on_irq_return(cpu);
    }

    #[inline]
    fn on_guard_pc(&mut self, cpu: &mut C674xCpu, pc: u32) {
        self.state.on_guard_pc(cpu, pc);
    }

    #[inline]
    fn aot_pkt_hw_mask(&self) -> Option<&[u64]> {
        self.aot.as_deref().and_then(C674xAotHook::pkt_hw_mask)
    }

    #[inline]
    fn aot_run(&mut self, cpu: &mut C674xCpu, cycle_limit: u64) -> i32 {
        if let Some(aot) = self.aot.as_deref_mut() {
            aot.run(cpu, self.state, cycle_limit)
        } else {
            -1
        }
    }

    #[inline]
    fn aot_invalidate(&mut self, cpu: &mut C674xCpu) {
        if let Some(aot) = self.aot.as_deref_mut() {
            aot.invalidate(cpu);
        }
    }

    #[inline]
    fn aot_check_l2_write(&mut self, cpu: &mut C674xCpu, off: u32, size: u32) {
        if let Some(aot) = self.aot.as_deref_mut() {
            aot.check_l2_write(cpu, off, size);
        }
    }
}

impl DspBoard {
    /// Creates and initializes a fresh [`DspBoard`] with heap-allocated L2 RAM,
    /// EDMA/McASP register files, and an attached [`C674xPktCache`].
    pub fn new() -> Self {
        let mut cpu = C674xCpu::new(DSP_L2_BASE);
        cpu.bus_watch_write_lo = DSP_ADDR_TX_ACTIVE & !3;
        cpu.bus_watch_write_hi = DSP_ADDR_AUDIO_FRAME_READY + 4;
        cpu.bus_watch_write2_lo = DSP_ADDR_DVS_STATE_LO;
        cpu.bus_watch_write2_hi = DSP_ADDR_DVS_STATE_HI;
        cpu.bus_has_on_l2_write = 1;
        cpu.attach_cache(C674xPktCache::new_boxed());

        let mut state = DspBoardState::new_uninitialized();
        state.reset_peripherals(&mut cpu);
        Self { cpu, state }
    }

    /// Allocates and initializes a [`DspBoard`] on the heap.
    pub fn new_boxed() -> Box<Self> {
        Box::new(Self::new())
    }

    /// Returns an immutable slice of the 256 KiB DSP L2 RAM.
    #[inline]
    pub fn l2_ram(&self) -> &[u8] {
        &self.state.l2_ram[..]
    }

    /// Returns a mutable slice of the 256 KiB DSP L2 RAM.
    #[inline]
    pub fn l2_ram_mut(&mut self) -> &mut [u8] {
        &mut self.state.l2_ram[..]
    }

    /// Returns disjoint borrows of `(&mut C674xCpu, DspBus)` for direct CPU stepping or testing.
    #[inline]
    pub fn split_bus(&mut self) -> (&mut C674xCpu, DspBus<'_, '_, '_>) {
        (
            &mut self.cpu,
            DspBus {
                state: &mut self.state,
                aot: None,
            },
        )
    }

    /// Returns disjoint borrows of `(&mut C674xCpu, DspBus)` with an optional AOT/JIT hook.
    #[inline]
    pub fn split_bus_with_aot<'a, 'h, 'o>(
        &'a mut self,
        aot: Option<&'h mut (dyn C674xAotHook + 'o)>,
    ) -> (&'a mut C674xCpu, DspBus<'a, 'h, 'o>) {
        (
            &mut self.cpu,
            DspBus {
                state: &mut self.state,
                aot,
            },
        )
    }

    /// Resets CPU and peripheral state while preserving loaded L2 RAM and any
    /// attached flat DVS NOR buffer.
    pub fn reset(&mut self) {
        self.cpu.reset(DSP_L2_BASE);
        self.state.reset_peripherals(&mut self.cpu);
    }

    /// Resets CPU and peripheral state while also notifying an optional AOT hook to invalidate.
    pub fn reset_with_aot(&mut self, aot: Option<&mut dyn C674xAotHook>) {
        if let Some(hook) = aot {
            hook.invalidate(&mut self.cpu);
        }
        self.reset();
    }

    /// Loads a flat decoded DSP L2 image (up to 256 KiB, remainder zeroed) and
    /// invalidates the packet cache.
    pub fn load_l2(&mut self, buf: &[u8]) {
        let n = buf.len().min(DSP_L2_SIZE);
        self.state.l2_ram[..n].copy_from_slice(&buf[..n]);
        self.state.l2_ram[n..].fill(0);
        self.cpu.cache_invalidate();
    }

    /// Decodes and loads a TI C674x boot-table (`.dat`) image into L2 RAM.
    ///
    /// Validates header length, 32-bit byte checksum, 4-byte alignment, L2
    /// bounds, non-overlapping sections, zero-length terminator, and entry point.
    /// Returns `Some(entry_pc)` on success, or `None` without mutating L2 RAM on error.
    pub fn load_dat(&mut self, dat: &[u8]) -> Option<u32> {
        if dat.len() < 16 {
            return None;
        }
        let file_length = dat_read_le32(&dat[0..4]);
        let header_sum = dat_read_le32(&dat[4..8]);
        let entry_point = dat_read_le32(&dat[8..12]);
        if (entry_point & 3) != 0 {
            return None;
        }
        if (file_length as usize) != dat.len() {
            return None;
        }
        let mut actual_sum = 0u32;
        for &b in &dat[8..] {
            actual_sum = actual_sum.wrapping_add(u32::from(b));
        }
        if actual_sum != header_sum {
            return None;
        }

        let mut sec_lo = [0u32; 64];
        let mut sec_hi = [0u32; 64];
        let mut sec_off = [0usize; 64];
        let mut sec_count = 0usize;
        let mut offset = 12usize;
        let mut terminated = false;
        let mut entry_valid = false;

        while offset + 4 <= dat.len() {
            let sz = dat_read_le32(&dat[offset..offset + 4]);
            if sz == 0 {
                if offset + 4 != dat.len() {
                    return None;
                }
                terminated = true;
                break;
            }
            if offset + 8 > dat.len() || sec_count >= 64 {
                return None;
            }
            let addr = dat_read_le32(&dat[offset + 4..offset + 8]);
            let payload = offset + 8;
            if (sz as usize) > dat.len() - payload {
                return None;
            }
            if !(DSP_L2_BASE..=DSP_L2_END).contains(&addr) || sz > DSP_L2_END - addr {
                return None;
            }
            if (addr & 3) != 0 || (sz & 3) != 0 {
                return None;
            }
            let end_addr = addr + sz;
            for k in 0..sec_count {
                if addr < sec_hi[k] && sec_lo[k] < end_addr {
                    return None;
                }
            }
            sec_lo[sec_count] = addr;
            sec_hi[sec_count] = end_addr;
            sec_off[sec_count] = payload;
            sec_count += 1;
            if entry_point >= addr && entry_point < end_addr {
                entry_valid = true;
            }
            offset = payload + sz as usize;
        }

        if !terminated || sec_count == 0 || !entry_valid {
            return None;
        }

        self.state.l2_ram.fill(0);
        for i in 0..sec_count {
            let rel = (sec_lo[i] - DSP_L2_BASE) as usize;
            let sz = (sec_hi[i] - sec_lo[i]) as usize;
            let payload_off = sec_off[i];
            self.state.l2_ram[rel..rel + sz].copy_from_slice(&dat[payload_off..payload_off + sz]);
        }
        self.cpu.cache_invalidate();
        Some(entry_point)
    }

    /// Reads one byte from DSP L2 RAM (`0x1180_0000..0x1184_0000`), or `0` if out of range.
    #[inline]
    pub const fn read_l2(&self, addr: u32) -> u8 {
        if addr < DSP_L2_BASE || addr >= DSP_L2_END {
            return 0;
        }
        self.state.l2_ram[(addr - DSP_L2_BASE) as usize]
    }

    /// Pushes one live byte into UART0 RX FIFO (for Tri-MCU `MAIN SCI2 -> DSP UART0`).
    pub fn uart_push_rx(&mut self, byte: u8) {
        self.state.inject_uart_rx_bytes(&mut self.cpu, &[byte]);
    }

    /// Pops one live byte from UART0 TX FIFO (for Tri-MCU `DSP UART0 -> MAIN SCI2`).
    pub fn uart_pop_tx(&mut self) -> Option<u8> {
        if self.state.uart_tx.is_empty() {
            return None;
        }
        Some(self.state.uart_tx.pop())
    }

    /// Adds a scripted UART0 probe command injected after DSP link startup.
    pub fn add_uart_cmd(&mut self, label: &str, tx: &[u8], expected_reply: u8) -> bool {
        if usize::from(self.state.uart_cmd_count) >= DSP_UART_MAX_CMDS
            || tx.len() > DSP_UART_CMD_BYTES
        {
            return false;
        }
        let idx = usize::from(self.state.uart_cmd_count);
        self.state.uart_cmd_count += 1;
        let cmd = &mut self.state.uart_cmds[idx];
        *cmd = DspUartCmd::default();
        let label_bytes = label.as_bytes();
        let n = label_bytes.len().min(31);
        cmd.label[..n].copy_from_slice(&label_bytes[..n]);
        cmd.label[n] = 0;
        cmd.tx[..tx.len()].copy_from_slice(tx);
        cmd.tx_len = tx.len() as u8;
        cmd.expected_reply = expected_reply;
        true
    }

    /// Adds the standard 3-command FT-891 DSP probe script (`0xf0`, `0x31 0x01 0x00`, `0xa1`).
    pub fn add_default_uart_script(&mut self) {
        let _ = self.add_uart_cmd("version", &[0xf0], 2);
        let _ = self.add_uart_cmd("rx_mode_usb", &[0x31, 0x01, 0x00], 1);
        let _ = self.add_uart_cmd("smeter", &[0xa1], 2);
    }

    /// Schedules a raw UART0 command packet at an exact simulated CPU cycle.
    ///
    /// Returns `true` on success, or `false` if the queue is full or `bytes.len()` is `0` or `> 16`.
    pub fn add_timed_uart_cmd(&mut self, trigger_cycle: u64, bytes: &[u8]) -> bool {
        if usize::from(self.state.timed_cmd_count) >= DSP_TIMED_CMD_MAX
            || bytes.is_empty()
            || bytes.len() > DSP_UART_CMD_BYTES
        {
            return false;
        }
        let mut pos = usize::from(self.state.timed_cmd_count);
        let next_idx = usize::from(self.state.timed_cmd_next);
        while pos > next_idx && self.state.timed_cmds[pos - 1].trigger_cycle > trigger_cycle {
            self.state.timed_cmds[pos] = self.state.timed_cmds[pos - 1];
            pos -= 1;
        }
        let mut cmd = DspTimedCmd {
            trigger_cycle,
            bytes: [0; DSP_UART_CMD_BYTES],
            len: bytes.len() as u8,
            injected: false,
        };
        cmd.bytes[..bytes.len()].copy_from_slice(bytes);
        self.state.timed_cmds[pos] = cmd;
        self.state.timed_cmd_count += 1;
        if self.state.timed_cmd_next < self.state.timed_cmd_count {
            self.state.next_timed_cmd_cycle =
                self.state.timed_cmds[usize::from(self.state.timed_cmd_next)].trigger_cycle;
        }
        true
    }

    /// Attaches or clears the `McASP0` 96 kHz stereo RX/TX PCM audio handler.
    pub fn set_audio_handler(&mut self, handler: Option<Box<dyn DspAudioHandler>>) {
        self.state.audio_handler = handler;
    }

    /// Takes ownership of the currently attached audio handler, if any.
    pub fn take_audio_handler(&mut self) -> Option<Box<dyn DspAudioHandler>> {
        self.state.audio_handler.take()
    }

    /// Controls `GP0[9]` (bit 9 of `gpio_in01`, active-low CW/TX key mute input).
    pub fn set_rx_unmuted(&mut self, unmuted: bool) {
        if unmuted {
            self.state.gpio_in01 |= 1 << 9;
        } else {
            self.state.gpio_in01 &= !(1 << 9);
        }
    }

    /// Enables or disables fail-loudly DVS flash guards (`EMIFA NOR`, DVS writer PCs,
    /// `dsp_dvs_state`). The SBL region `[0x6000_0000, 0x6018_0000)` always stays protected.
    pub fn set_dvs_flash_guard(&mut self, enabled: bool) {
        self.state.dvs_flash_guard = enabled;
        self.state.sync_dvs_guards(&mut self.cpu);
    }

    /// Attaches an owned flat DVS NOR backing buffer covering `[0x6018_0000, 0x6018_0000 + buf.len())`.
    pub fn attach_dvs_nor(&mut self, buf: Box<[u8]>) {
        self.state.dvs_nor_buf = Some(buf);
    }

    /// Lazily allocates and attaches an erased (`0xff`-filled) 2.5 MiB flat DVS NOR buffer
    /// if one is not already attached.
    pub fn ensure_dvs_nor_erased(&mut self) {
        if self.state.dvs_nor_buf.is_none() {
            self.state.dvs_nor_buf = Some(vec![0xffu8; DSP_DVS_NOR_SIZE].into_boxed_slice());
        }
    }

    /// Detaches and returns the attached flat DVS NOR buffer, if any.
    pub fn detach_dvs_nor(&mut self) -> Option<Box<[u8]>> {
        self.state.dvs_nor_buf.take()
    }

    /// Enables or disables JEDEC CFI NOR command-sequence decoding for EMIFA CS2 writes.
    pub fn set_dvs_cfi(&mut self, enabled: bool) {
        self.state.dvs_cfi_enabled = enabled;
        self.state.dvs_cfi_state = DspCfiState::Idle;
        self.state.dvs_cfi_wbuf_expected = 0;
        self.state.dvs_cfi_wbuf_loaded = 0;
    }

    /// Copies up to `out.len()` bytes from the DVS NOR region `[0x6018_0000, 0x6040_0000)`.
    pub fn read_dvs_nor(&self, addr: u32, out: &mut [u8]) -> usize {
        if out.is_empty() || !(DSP_EMIFA_SBL_END..DSP_EMIFA_CS2_END).contains(&addr) {
            return 0;
        }
        let avail = (DSP_EMIFA_CS2_END - addr) as usize;
        let n = out.len().min(avail);
        for (i, slot) in out[..n].iter_mut().enumerate() {
            *slot = self.state.dvs_read_byte(addr + i as u32);
        }
        n
    }

    /// Overrides the guarded DVS NOR flash writer entrypoint PCs.
    pub fn set_dvs_writer_pcs(&mut self, pcs: &[u32]) {
        let count = pcs.len().min(DSP_MAX_GUARD_PCS);
        self.state.dvs_writer_pc_count = count as u8;
        self.state.dvs_writer_pcs[..count].copy_from_slice(&pcs[..count]);
        self.state.sync_dvs_guards(&mut self.cpu);
    }

    /// Flushes final `GP1[0..1]` cycle accounting and checks in-flight overruns.
    pub fn finalize_profile(&mut self) {
        self.state.finalize_profile(&self.cpu);
    }

    /// Enables scripted `GP1[12]` (bit 28) TX/RX toggle on `[start_int5, end_int5)`.
    pub fn set_tx_toggle(&mut self, start_int5: i64, end_int5: i64) {
        self.state.tx_toggle_enabled = true;
        self.state.tx_toggle_start_int5 = start_int5;
        self.state.tx_toggle_end_int5 = end_int5;
    }

    /// Performs a direct peripheral MMIO read (useful for unit tests and board setup).
    pub fn mmio_read(&mut self, addr: u32, size: u32) -> u64 {
        self.state.mmio_read(&mut self.cpu, addr, size)
    }

    /// Performs a direct peripheral MMIO write (useful for unit tests and board setup).
    pub fn mmio_write(&mut self, addr: u32, size: u32, val: u64) {
        self.state.mmio_write(&mut self.cpu, addr, size, val);
    }

    /// Services all timed peripheral events due at or before `self.cpu.cycle`.
    pub fn service_peripherals(&mut self) {
        self.state.service_peripherals(&mut self.cpu);
    }

    /// Returns `true` if all configured run targets (INT5 count, scripted & timed UART0
    /// commands including post-injection settle, and TX toggle) have been met.
    pub fn target_reached(&self) -> bool {
        if self.state.target_min_int5 <= 0 {
            return true;
        }
        self.state.board_stop_conditions_met(&self.cpu)
    }

    /// Executes a single CPU cycle using the board bus.
    pub fn step_one_cycle(&mut self) -> C674xStatus {
        let (cpu, mut bus) = self.split_bus();
        cpu.step_cycle(&mut bus)
    }

    /// Advances the DSP board by `delta_cycles` (preserving `IDLE` sleep across slice boundaries).
    pub fn step_cycles(&mut self, delta_cycles: u64) -> C674xStatus {
        self.step_cycles_with_aot(delta_cycles, None)
    }

    /// Advances the DSP board by `delta_cycles` with an optional Tier-3 AOT/JIT hook.
    pub fn step_cycles_with_aot<'o>(
        &mut self,
        delta_cycles: u64,
        mut aot: Option<&mut (dyn C674xAotHook + 'o)>,
    ) -> C674xStatus {
        if self.cpu.status != C674xStatus::Ok as u8 && self.cpu.status != C674xStatus::Idle as u8 {
            return self.cpu.status_enum();
        }
        if delta_cycles == 0 {
            return C674xStatus::Ok;
        }
        let end_cycle = self.cpu.cycle.saturating_add(delta_cycles);
        self.state.max_cycles = end_cycle;
        self.state.target_min_int5 = -1;
        self.cpu.stop_on_breakpoint = u8::from(self.state.stop_on_breakpoint);
        self.cpu.breakpoint_pc = self.state.breakpoint_pc;

        while self.cpu.cycle < end_cycle {
            self.state.service_peripherals(&mut self.cpu);

            if self.cpu.in_idle != 0 {
                let st = self
                    .state
                    .advance_board_idle(&mut self.cpu, end_cycle, true);
                if st != C674xStatus::Ok && st != C674xStatus::Idle {
                    self.state.finalize_profile(&self.cpu);
                    return st;
                }
                if self.cpu.in_idle != 0 || self.cpu.cycle >= end_cycle {
                    break;
                }
            }

            if self.state.stop_on_breakpoint
                && self.cpu.pc == self.state.breakpoint_pc
                && self.cpu.nop_remaining == 0
                && self.cpu.loop_state.active == 0
            {
                self.cpu.commit_writebacks();
                break;
            }

            let next_evt = self.state.earliest_pending_event_cycle();
            let mut limit = next_evt.min(end_cycle);
            if limit <= self.cpu.cycle {
                limit = self.cpu.cycle + 1;
            }

            let st = {
                let mut bus = DspBus {
                    state: &mut self.state,
                    aot: aot.as_deref_mut(),
                };
                self.cpu.run_cycles(&mut bus, limit)
            };
            if self.cpu.watch_pc_hit != 0 && !self.state.reached_main {
                self.state.reached_main = true;
                self.state.reached_main_cycle = self.cpu.watch_pc_cycle;
            }
            if st == C674xStatus::Idle {
                self.state.idle_megpd_armed = (self.state.pdccmd & (1 << 16)) != 0;
                self.state.idle_entries += 1;
                if self.state.idle_megpd_armed {
                    self.state.megpd_idle_entries += 1;
                }
                self.cpu.in_idle = 1;
                let st = self
                    .state
                    .advance_board_idle(&mut self.cpu, end_cycle, true);
                if st != C674xStatus::Ok && st != C674xStatus::Idle {
                    self.state.finalize_profile(&self.cpu);
                    return st;
                }
                if self.cpu.in_idle != 0 {
                    break;
                }
            } else if st != C674xStatus::Ok {
                self.state.finalize_profile(&self.cpu);
                return st;
            }
        }
        if self.cpu.watch_pc_hit != 0 && !self.state.reached_main {
            self.state.reached_main = true;
            self.state.reached_main_cycle = self.cpu.watch_pc_cycle;
        }
        if self.cpu.status == C674xStatus::Idle as u8 {
            C674xStatus::Ok
        } else {
            self.cpu.status_enum()
        }
    }

    /// Runs until `max_cycles`, `target_min_int5` + script completion, breakpoint, or fault.
    pub fn run(&mut self) -> C674xStatus {
        self.run_with_aot(None)
    }

    /// Runs until completion or fault with an optional Tier-3 AOT/JIT hook.
    pub fn run_with_aot<'o>(
        &mut self,
        mut aot: Option<&mut (dyn C674xAotHook + 'o)>,
    ) -> C674xStatus {
        self.cpu.stop_on_breakpoint = u8::from(self.state.stop_on_breakpoint);
        self.cpu.breakpoint_pc = self.state.breakpoint_pc;

        while self.cpu.cycle < self.state.max_cycles {
            self.state.service_peripherals(&mut self.cpu);

            if self.state.board_stop_conditions_met(&self.cpu) {
                break;
            }
            if self.state.stop_on_breakpoint
                && self.cpu.pc == self.state.breakpoint_pc
                && self.cpu.nop_remaining == 0
                && self.cpu.loop_state.active == 0
            {
                self.cpu.commit_writebacks();
                break;
            }

            // Start UART0 script on the first non-stalled, non-IRQ cycle after INT5 >= 3 & GIE=1
            if self.state.next_uart_cmd == 0
                && self.state.uart_cmd_count > 0
                && self.state.next_uart_cmd_inject_cycle == u64::MAX
                && self.state.active_uart_cmd < 0
                && self.cpu.gie_enabled_cycle != u64::MAX
                && self.state.int5_frames >= 3
            {
                let irq_ready = self.cpu.br_count == 0
                    && (self.cpu.ctrl[C674xCtrlReg::Csr.idx()] & 1) != 0
                    && (self.cpu.ctrl[C674xCtrlReg::Ifr.idx()]
                        & self.cpu.ctrl[C674xCtrlReg::Ier.idx()]
                        & 0xfff0)
                        != 0;
                if self.cpu.loop_state.active == 0 && self.cpu.nop_remaining == 0 && !irq_ready {
                    self.state.next_uart_cmd_inject_cycle = self.cpu.cycle.saturating_add(10_000);
                } else {
                    let st = {
                        let mut bus = DspBus {
                            state: &mut self.state,
                            aot: aot.as_deref_mut(),
                        };
                        self.cpu.step_cycle(&mut bus)
                    };
                    if self.cpu.watch_pc_hit != 0 && !self.state.reached_main {
                        self.state.reached_main = true;
                        self.state.reached_main_cycle = self.cpu.watch_pc_cycle;
                    }
                    if st == C674xStatus::Idle {
                        let st = self.state.handle_board_idle(&mut self.cpu);
                        if st != C674xStatus::Ok {
                            self.state.finalize_profile(&self.cpu);
                            return st;
                        }
                    } else if st != C674xStatus::Ok {
                        self.state.finalize_profile(&self.cpu);
                        return st;
                    }
                    continue;
                }
            }

            let next_evt = self.state.earliest_pending_event_cycle();
            let mut limit = next_evt.min(self.state.max_cycles);
            if self.state.timed_cmd_count > 0
                && self.state.timed_cmd_settle_until_cycle > self.cpu.cycle
                && self.state.timed_cmd_settle_until_cycle < limit
            {
                limit = self.state.timed_cmd_settle_until_cycle;
            }
            if limit <= self.cpu.cycle {
                limit = self.cpu.cycle + 1;
            }

            let st = {
                let mut bus = DspBus {
                    state: &mut self.state,
                    aot: aot.as_deref_mut(),
                };
                self.cpu.run_cycles(&mut bus, limit)
            };
            if self.cpu.watch_pc_hit != 0 && !self.state.reached_main {
                self.state.reached_main = true;
                self.state.reached_main_cycle = self.cpu.watch_pc_cycle;
            }
            if st == C674xStatus::Idle {
                let st = self.state.handle_board_idle(&mut self.cpu);
                if st != C674xStatus::Ok {
                    self.state.finalize_profile(&self.cpu);
                    return st;
                }
            } else if st != C674xStatus::Ok {
                self.state.finalize_profile(&self.cpu);
                return st;
            }
        }
        if self.cpu.watch_pc_hit != 0 && !self.state.reached_main {
            self.state.reached_main = true;
            self.state.reached_main_cycle = self.cpu.watch_pc_cycle;
        }
        self.state.finalize_profile(&self.cpu);
        self.cpu.status_enum()
    }
}
