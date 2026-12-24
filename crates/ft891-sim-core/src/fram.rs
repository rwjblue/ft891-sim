//! Virtual 32 KiB SPI FRAM (Mode 3, bit-banged on MAIN Port F) for the FT-891
//! virtual radio simulator.
//!
//! Clean-room `#![no_std]` model of the 32 KiB Port F SPI Mode 3 FRAM storage
//! and write-protection state machine.

use alloc::boxed::Box;

/// Total virtual FRAM storage capacity in bytes (32 KiB).
pub const FRAM_SIZE: usize = 32_768;

/// MAIN Port F bit 0 (`PF0`): active-low chip select (`/CS`).
pub const FRAM_PIN_CS: u8 = 0x01;
/// MAIN Port F bit 1 (`PF1`): master out, slave in (`MOSI`).
pub const FRAM_PIN_MOSI: u8 = 0x02;
/// MAIN Port F bit 2 (`PF2`): active-low write protect (`/WP`).
pub const FRAM_PIN_WP: u8 = 0x04;
/// MAIN Port F bit 3 (`PF3`): SPI clock (`SCK`, idle high, Mode 3).
pub const FRAM_PIN_SCK: u8 = 0x08;
/// MAIN Port F bit 4 (`PF4`): master in, slave out (`MISO`).
pub const FRAM_PIN_MISO: u8 = 0x10;

/// Factory alignment validity signature high byte address checked by MAIN `fram_verify_boot_sig`.
pub const FRAM_ADDR_ALIGN_SIG_HI: usize = 0x0002;
/// Factory alignment validity signature low byte address checked by MAIN `fram_verify_boot_sig`.
pub const FRAM_ADDR_ALIGN_SIG_LO: usize = 0x0003;
/// Expected factory alignment signature high byte (`0xa5`).
pub const FRAM_ALIGN_SIG_HI: u8 = 0xa5;
/// Expected factory alignment signature low byte (`0x5a`).
pub const FRAM_ALIGN_SIG_LO: u8 = 0x5a;
/// Well-known power-state marker address checked by MAIN `boot_power_state_check`.
pub const FRAM_ADDR_POWER_STATE: usize = 0x0008;
/// Magic power-on marker value (`0xa5`) so MAIN boots straight to power-on.
pub const FRAM_POWER_ON_MAGIC: u8 = 0xa5;
/// Alignment flag address loaded into `cal_tx_led_and_misc`; `0xff` inhibits TX carrier/meters.
pub const FRAM_ADDR_CAL_TX_READY: usize = 0x000d;
/// FM S-meter output breakpoints address loaded into `cal_fm_smeter_s1`/`s9`/`full`.
pub const FRAM_ADDR_CAL_FM_SMETER_OUT: usize = 0x002b;
/// 11-byte descending RX S-meter curve address (floor + 10 points).
pub const FRAM_ADDR_CAL_RX_SMETER: usize = 0x00ec;
/// 3-byte ascending FM S-meter curve address loaded into `cal_fm_smeter_curve`.
pub const FRAM_ADDR_CAL_FM_SMETER: usize = 0x00f7;

const FRAM_CMD_WRSR: u8 = 0x01;
const FRAM_CMD_WRITE: u8 = 0x02;
const FRAM_CMD_READ: u8 = 0x03;
const FRAM_CMD_WRDI: u8 = 0x04;
const FRAM_CMD_RDSR: u8 = 0x05;
const FRAM_CMD_WREN: u8 = 0x06;

const FRAM_SR_WEL: u8 = 0x02;

const DEFAULT_RX_SMETER_CURVE: [u8; 11] = [254, 229, 204, 179, 154, 129, 104, 79, 54, 29, 4];
const DEFAULT_FM_SMETER_CURVE: [u8; 3] = [0x08, 0x80, 0xf8];
const DEFAULT_FM_SMETER_OUT: [u8; 3] = [0x00, 0x80, 0xff];

/// Internal SPI Mode 3 state machine phase for [`Fram`].
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
#[repr(u8)]
pub enum FramState {
    /// Chip select high or waiting for next `/CS` falling edge.
    #[default]
    Idle = 0,
    /// Shifting in an 8-bit SPI command opcode.
    Cmd = 1,
    /// Shifting in the upper 7 bits of a 15-bit FRAM address.
    AddrHi = 2,
    /// Shifting in the lower 8 bits of a 15-bit FRAM address.
    AddrLo = 3,
    /// Streaming sequential read bytes onto `MISO`.
    ReadData = 4,
    /// Receiving sequential write bytes from `MOSI`.
    WriteData = 5,
    /// Streaming status register bytes onto `MISO`.
    RdsrData = 6,
    /// Receiving a status register write byte from `MOSI`.
    WrsrData = 7,
}

impl FramState {
    /// Return the numeric wire discriminant.
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Reconstruct a [`FramState`] from its numeric wire discriminant.
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Idle),
            1 => Some(Self::Cmd),
            2 => Some(Self::AddrHi),
            3 => Some(Self::AddrLo),
            4 => Some(Self::ReadData),
            5 => Some(Self::WriteData),
            6 => Some(Self::RdsrData),
            7 => Some(Self::WrsrData),
            _ => None,
        }
    }
}

/// Complete internal SPI register, counter, and observer transaction state of
/// [`Fram`] (excluding the 32 KiB storage array accessed via [`Fram::data`]).
#[allow(clippy::struct_excessive_bools)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct FramRawState {
    /// Status register (`bit 1 = WEL`, `bits 3..2 = BP1..BP0`).
    pub status_reg: u8,
    /// SPI bus state machine phase.
    pub state: FramState,
    /// Previous `/CS` pin level.
    pub prev_cs: bool,
    /// Previous `SCK` pin level.
    pub prev_sck: bool,
    /// Current `MISO` output level (`0` or `1`).
    pub miso: u8,
    /// Incoming MOSI shift register.
    pub shift_in: u8,
    /// Outgoing MISO shift register.
    pub shift_out: u8,
    /// Number of bits shifted into `shift_in` (`0..=7`).
    pub bit_cnt: u8,
    /// Current 15-bit FRAM address (plus internal read-mode marker bit 15).
    pub addr: u16,
    /// Cumulative SPI `READ` byte count.
    pub read_count: u32,
    /// Cumulative committed SPI `WRITE` byte count.
    pub write_count: u32,
    /// Observer transaction ID (always `0` when the `observer` feature is disabled).
    pub obs_tx_id: u32,
    /// Observer `/CS`-fall initiator PC.
    pub obs_init_pc: u32,
    /// Observer last MAIN CPU PC.
    pub obs_pc: u32,
    /// Observer last MAIN CPU total instruction count.
    pub obs_insn: u64,
    /// Observer last MAIN CPU foreground instruction count.
    pub obs_fg_insn: u64,
    /// Observer IRQ depth at `/CS` fall.
    pub obs_init_irq_depth: u16,
    /// Observer last IRQ depth.
    pub obs_irq_depth: u16,
    /// Observer active transaction flag.
    pub obs_tx_active: bool,
    /// Observer active transaction opcode.
    pub obs_tx_cmd: u8,
    /// Observer data-seen flag for the current transaction.
    pub obs_tx_data_seen: bool,
    /// Observer IRQ-interleaved ambiguity flag for the current transaction.
    pub obs_tx_ambiguous: bool,
}

/// Decoded FRAM SPI observer event kind.
#[cfg(feature = "observer")]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum FramObsKind {
    /// `WREN` (`0x06`) set write-enable latch.
    Wren = 1,
    /// `WRDI` (`0x04`) cleared write-enable latch.
    Wrdi = 2,
    /// `RDSR` (`0x05`) read status register byte.
    Rdsr = 3,
    /// `WRSR` (`0x01`) attempted status register write.
    Wrsr = 4,
    /// `READ` (`0x03`) clocked out one FRAM byte.
    Read = 5,
    /// `WRITE` (`0x02`) attempted write of one FRAM byte.
    Write = 6,
    /// Unrecognized SPI command opcode received.
    UnknownCmd = 7,
    /// Transaction ended while partial or ambiguous (e.g., `/CS` raised early or IRQ interleaved).
    Incomplete = 8,
}

#[cfg(feature = "observer")]
impl FramObsKind {
    /// Return the numeric wire discriminant for this observer event kind.
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Event flag: operation committed to FRAM state or array.
#[cfg(feature = "observer")]
pub const FRAM_FLAG_COMMITTED: u8 = 0x01;
/// Event flag: `/WP` pin was high (write-unprotected) when the byte completed.
#[cfg(feature = "observer")]
pub const FRAM_FLAG_WP_HIGH: u8 = 0x02;
/// Event flag: `WEL` status latch was set at the time of the operation.
#[cfg(feature = "observer")]
pub const FRAM_FLAG_WEL_SET: u8 = 0x04;
/// Event flag: write address fell inside the `BP1..BP0` block-protected range.
#[cfg(feature = "observer")]
pub const FRAM_FLAG_BP_BLOCKED: u8 = 0x08;
/// Event flag: transaction ended before completing a full frame or opcode was unknown.
#[cfg(feature = "observer")]
pub const FRAM_FLAG_PARTIAL: u8 = 0x10;
/// Event flag: IRQ nesting depth changed mid-transaction while `/CS` remained low.
#[cfg(feature = "observer")]
pub const FRAM_FLAG_AMBIGUOUS: u8 = 0x20;
/// Event flag: transaction started or completed while inside an IRQ handler.
#[cfg(feature = "observer")]
pub const FRAM_FLAG_IN_IRQ: u8 = 0x40;

/// CPU execution metadata passed when observing FRAM SPI pin transitions.
#[cfg(feature = "observer")]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct FramObsContext {
    /// Executing MAIN CPU program counter.
    pub exec_pc: u32,
    /// Total MAIN CPU instructions executed so far.
    pub insn: u64,
    /// Foreground (non-IRQ) MAIN CPU instructions executed so far.
    pub fg_insn: u64,
    /// Current MAIN CPU interrupt nesting depth (`0` = foreground).
    pub irq_depth: u16,
}

#[cfg(feature = "observer")]
impl FramObsContext {
    /// Construct an observer context from an executing PC and an `in_irq` boolean.
    pub const fn from_pc_irq(exec_pc: u32, in_irq: bool) -> Self {
        Self {
            exec_pc,
            insn: 0,
            fg_insn: 0,
            irq_depth: if in_irq { 1 } else { 0 },
        }
    }
}

/// Chronological FRAM SPI transaction event emitted to an observer sink.
#[cfg(feature = "observer")]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct FramObsEvent {
    /// Monotonic transaction ID incremented on each `/CS` falling edge.
    pub tx_id: u32,
    /// MAIN CPU PC at the `/CS` falling edge that initiated this transaction.
    pub initiator_pc: u32,
    /// MAIN CPU PC when this byte or transaction termination completed.
    pub pc: u32,
    /// Total MAIN CPU instruction counter at event emission.
    pub insn: u64,
    /// Foreground MAIN CPU instruction counter at event emission.
    pub fg_insn: u64,
    /// 15-bit FRAM byte address (or `0` for status/command-only events).
    pub fram_addr: u16,
    /// MAIN CPU interrupt nesting depth at event emission.
    pub irq_depth: u16,
    /// Decoded event kind.
    pub kind: FramObsKind,
    /// Primary byte value (written/read byte, status byte, or command opcode).
    pub value: u8,
    /// Previous byte value (prior array byte, prior status register, or partial `bit_cnt`).
    pub old_value: u8,
    /// Bitmask of `FRAM_FLAG_*` flags.
    pub flags: u8,
}

#[cfg(feature = "observer")]
#[derive(Clone, Debug, Default)]
struct FramObsState {
    tx_id: u32,
    init_pc: u32,
    pc: u32,
    insn: u64,
    fg_insn: u64,
    init_irq_depth: u16,
    irq_depth: u16,
    tx_active: bool,
    tx_cmd: u8,
    tx_data_seen: bool,
    tx_ambiguous: bool,
}

#[cfg(feature = "observer")]
impl FramObsState {
    const fn zeroed() -> Self {
        Self {
            tx_id: 0,
            init_pc: 0,
            pc: 0,
            insn: 0,
            fg_insn: 0,
            init_irq_depth: 0,
            irq_depth: 0,
            tx_active: false,
            tx_cmd: 0,
            tx_data_seen: false,
            tx_ambiguous: false,
        }
    }
}

/// Virtual 32 KiB SPI Mode 3 FRAM device attached to MAIN Port F.
#[derive(Clone, Debug)]
pub struct Fram {
    data: Box<[u8; FRAM_SIZE]>,
    status_reg: u8,
    state: FramState,
    prev_cs: bool,
    prev_sck: bool,
    miso: u8,
    shift_in: u8,
    shift_out: u8,
    bit_cnt: u8,
    addr: u16,
    read_count: u32,
    write_count: u32,
    #[cfg(feature = "observer")]
    obs: FramObsState,
}

impl Default for Fram {
    fn default() -> Self {
        Self::new()
    }
}

impl Fram {
    /// Returns a zeroed [`Fram`] backed by a heap-allocated 32 KiB buffer.
    #[must_use]
    pub fn new_zeroed() -> Self {
        Self {
            data: crate::alloc_byte_array(0),
            status_reg: 0,
            state: FramState::Idle,
            prev_cs: false,
            prev_sck: false,
            miso: 0,
            shift_in: 0,
            shift_out: 0,
            bit_cnt: 0,
            addr: 0,
            read_count: 0,
            write_count: 0,
            #[cfg(feature = "observer")]
            obs: FramObsState::zeroed(),
        }
    }

    /// Create a new FRAM initialized to erased `0xff` storage, `BP1=1`/`BP0=1`/`WEL=0`,
    /// and idle SPI lines.
    #[must_use]
    pub fn new() -> Self {
        let mut fram = Self::new_zeroed();
        fram.init_in_place();
        fram
    }

    /// Re-initialize FRAM in place to erased `0xff` storage, `BP1=1`/`BP0=1`/`WEL=0`,
    /// and idle SPI lines without reallocating the backing 32 KiB buffer.
    pub fn init_in_place(&mut self) {
        self.data.fill(0xff);
        self.status_reg = 0x0c;
        self.state = FramState::Idle;
        self.prev_cs = true;
        self.prev_sck = true;
        self.miso = 1;
        self.shift_in = 0;
        self.shift_out = 0;
        self.bit_cnt = 0;
        self.addr = 0;
        self.read_count = 0;
        self.write_count = 0;
        #[cfg(feature = "observer")]
        {
            self.obs = FramObsState::default();
        }
    }

    /// Reset only the SPI bus state machine, clearing `WEL` while preserving FRAM contents.
    pub fn reset_bus(&mut self) {
        #[cfg(feature = "observer")]
        {
            self.obs.tx_active = false;
            self.obs.tx_cmd = 0;
            self.obs.tx_data_seen = false;
            self.obs.tx_ambiguous = false;
        }
        self.reset_bus_lines();
    }

    /// Reset the SPI bus state machine while emitting an [`FramObsKind::Incomplete`] event
    /// if a transaction was active when reset occurred.
    #[cfg(feature = "observer")]
    pub fn reset_bus_observed(
        &mut self,
        ctx: FramObsContext,
        sink: Option<&mut dyn FnMut(FramObsEvent)>,
    ) {
        self.apply_obs_context(ctx);
        self.check_incomplete_on_end(true, sink);
        self.reset_bus_lines();
    }

    fn reset_bus_lines(&mut self) {
        self.status_reg &= !FRAM_SR_WEL;
        self.state = FramState::Idle;
        self.prev_cs = true;
        self.prev_sck = true;
        self.miso = 1;
        self.shift_in = 0;
        self.shift_out = 0;
        self.bit_cnt = 0;
        self.addr = 0;
    }

    /// Seed the power-on marker at `0x0008 = 0xa5` so MAIN boots straight to power-on,
    /// and seed erased (`0xff`) factory alignment markers and S-meter calibration curves so
    /// a fresh virtual radio boots without `ADJ Err` or TX inhibit.
    pub fn seed_power_on(&mut self) {
        self.data[FRAM_ADDR_POWER_STATE] = FRAM_POWER_ON_MAGIC;
        if self.data[FRAM_ADDR_ALIGN_SIG_HI] == 0xff && self.data[FRAM_ADDR_ALIGN_SIG_LO] == 0xff {
            self.data[FRAM_ADDR_ALIGN_SIG_HI] = FRAM_ALIGN_SIG_HI;
            self.data[FRAM_ADDR_ALIGN_SIG_LO] = FRAM_ALIGN_SIG_LO;
        }
        if self.data[FRAM_ADDR_CAL_TX_READY] == 0xff {
            self.data[FRAM_ADDR_CAL_TX_READY] = 0x00;
        }
        if self.range_is_erased(FRAM_ADDR_CAL_RX_SMETER, DEFAULT_RX_SMETER_CURVE.len()) {
            self.data
                [FRAM_ADDR_CAL_RX_SMETER..FRAM_ADDR_CAL_RX_SMETER + DEFAULT_RX_SMETER_CURVE.len()]
                .copy_from_slice(&DEFAULT_RX_SMETER_CURVE);
        }
        if self.range_is_erased(FRAM_ADDR_CAL_FM_SMETER, DEFAULT_FM_SMETER_CURVE.len()) {
            self.data
                [FRAM_ADDR_CAL_FM_SMETER..FRAM_ADDR_CAL_FM_SMETER + DEFAULT_FM_SMETER_CURVE.len()]
                .copy_from_slice(&DEFAULT_FM_SMETER_CURVE);
        }
        if self.range_is_erased(FRAM_ADDR_CAL_FM_SMETER_OUT, DEFAULT_FM_SMETER_OUT.len()) {
            self.data[FRAM_ADDR_CAL_FM_SMETER_OUT
                ..FRAM_ADDR_CAL_FM_SMETER_OUT + DEFAULT_FM_SMETER_OUT.len()]
                .copy_from_slice(&DEFAULT_FM_SMETER_OUT);
        }
    }

    fn range_is_erased(&self, addr: usize, len: usize) -> bool {
        self.data[addr..addr + len].iter().all(|&b| b == 0xff)
    }

    /// Copy an external image into FRAM storage (clamped to [`FRAM_SIZE`]) and reset the SPI bus.
    pub fn load(&mut self, buf: &[u8]) {
        let n = buf.len().min(FRAM_SIZE);
        self.data[..n].copy_from_slice(&buf[..n]);
        self.reset_bus();
    }

    /// Copy FRAM storage into `buf` (clamped to [`FRAM_SIZE`]), returning the byte count copied.
    pub fn save(&self, buf: &mut [u8]) -> usize {
        let n = buf.len().min(FRAM_SIZE);
        buf[..n].copy_from_slice(&self.data[..n]);
        n
    }

    /// Immutable reference to the raw 32 KiB FRAM array.
    pub fn data(&self) -> &[u8; FRAM_SIZE] {
        &self.data
    }

    /// Mutable reference to the raw 32 KiB FRAM array.
    pub fn data_mut(&mut self) -> &mut [u8; FRAM_SIZE] {
        &mut self.data
    }

    /// Current FRAM status register (`bit 1 = WEL`, `bits 3..2 = BP1..BP0`).
    pub const fn status_reg(&self) -> u8 {
        self.status_reg
    }

    /// Current SPI bus state machine phase.
    pub const fn state(&self) -> FramState {
        self.state
    }

    /// Current `MISO` logic level (`0` or `1`).
    pub const fn miso(&self) -> u8 {
        self.miso
    }

    /// Current `MISO` level formatted as a Port F bit mask (`0` or [`FRAM_PIN_MISO`]).
    pub const fn miso_pin_bit(&self) -> u8 {
        if self.miso != 0 { FRAM_PIN_MISO } else { 0 }
    }

    /// Total number of FRAM data bytes read via SPI `READ`.
    pub const fn read_count(&self) -> u32 {
        self.read_count
    }

    /// Total number of FRAM data bytes committed via SPI `WRITE`.
    pub const fn write_count(&self) -> u32 {
        self.write_count
    }

    /// Export internal SPI state, counters, and observer tracking state for lossless snapshotting.
    pub const fn raw_state(&self) -> FramRawState {
        #[cfg(feature = "observer")]
        {
            FramRawState {
                status_reg: self.status_reg,
                state: self.state,
                prev_cs: self.prev_cs,
                prev_sck: self.prev_sck,
                miso: self.miso,
                shift_in: self.shift_in,
                shift_out: self.shift_out,
                bit_cnt: self.bit_cnt,
                addr: self.addr,
                read_count: self.read_count,
                write_count: self.write_count,
                obs_tx_id: self.obs.tx_id,
                obs_init_pc: self.obs.init_pc,
                obs_pc: self.obs.pc,
                obs_insn: self.obs.insn,
                obs_fg_insn: self.obs.fg_insn,
                obs_init_irq_depth: self.obs.init_irq_depth,
                obs_irq_depth: self.obs.irq_depth,
                obs_tx_active: self.obs.tx_active,
                obs_tx_cmd: self.obs.tx_cmd,
                obs_tx_data_seen: self.obs.tx_data_seen,
                obs_tx_ambiguous: self.obs.tx_ambiguous,
            }
        }
        #[cfg(not(feature = "observer"))]
        {
            FramRawState {
                status_reg: self.status_reg,
                state: self.state,
                prev_cs: self.prev_cs,
                prev_sck: self.prev_sck,
                miso: self.miso,
                shift_in: self.shift_in,
                shift_out: self.shift_out,
                bit_cnt: self.bit_cnt,
                addr: self.addr,
                read_count: self.read_count,
                write_count: self.write_count,
                obs_tx_id: 0,
                obs_init_pc: 0,
                obs_pc: 0,
                obs_insn: 0,
                obs_fg_insn: 0,
                obs_init_irq_depth: 0,
                obs_irq_depth: 0,
                obs_tx_active: false,
                obs_tx_cmd: 0,
                obs_tx_data_seen: false,
                obs_tx_ambiguous: false,
            }
        }
    }

    /// Restore internal SPI state, counters, and observer tracking state from a [`FramRawState`].
    pub fn set_raw_state(&mut self, raw: FramRawState) {
        self.status_reg = raw.status_reg;
        self.state = raw.state;
        self.prev_cs = raw.prev_cs;
        self.prev_sck = raw.prev_sck;
        self.miso = raw.miso;
        self.shift_in = raw.shift_in;
        self.shift_out = raw.shift_out;
        self.bit_cnt = raw.bit_cnt;
        self.addr = raw.addr;
        self.read_count = raw.read_count;
        self.write_count = raw.write_count;
        #[cfg(feature = "observer")]
        {
            self.obs.tx_id = raw.obs_tx_id;
            self.obs.init_pc = raw.obs_init_pc;
            self.obs.pc = raw.obs_pc;
            self.obs.insn = raw.obs_insn;
            self.obs.fg_insn = raw.obs_fg_insn;
            self.obs.init_irq_depth = raw.obs_init_irq_depth;
            self.obs.irq_depth = raw.obs_irq_depth;
            self.obs.tx_active = raw.obs_tx_active;
            self.obs.tx_cmd = raw.obs_tx_cmd;
            self.obs.tx_data_seen = raw.obs_tx_data_seen;
            self.obs.tx_ambiguous = raw.obs_tx_ambiguous;
        }
    }

    /// Update SPI pins directly (`cs`, `sck`, `mosi`, `wp` are `0` or nonzero) and return
    /// the resulting `MISO` logic level (`0` or `1`).
    pub fn update_pins(&mut self, cs: u8, sck: u8, mosi: u8, wp: u8) -> u8 {
        self.update_pins_impl(
            Self::pack_pins(cs, sck, mosi, wp),
            #[cfg(feature = "observer")]
            None,
        )
    }

    /// Update SPI pins from a MAIN Port F data register value (`io_pfdr`) and return
    /// the resulting `MISO` logic level (`0` or `1`).
    pub fn portf_write(&mut self, pfdr: u8) -> u8 {
        self.update_pins_impl(
            pfdr,
            #[cfg(feature = "observer")]
            None,
        )
    }

    const fn pack_pins(cs: u8, sck: u8, mosi: u8, wp: u8) -> u8 {
        (if cs != 0 { FRAM_PIN_CS } else { 0 })
            | (if sck != 0 { FRAM_PIN_SCK } else { 0 })
            | (if mosi != 0 { FRAM_PIN_MOSI } else { 0 })
            | (if wp != 0 { FRAM_PIN_WP } else { 0 })
    }

    /// Update cached observer instruction counters (`insn` and `fg_insn`) prior to calling
    /// [`Fram::portf_write_observed`] or [`Fram::finalize_observed`].
    #[cfg(feature = "observer")]
    pub fn set_obs_counters(&mut self, insn: u64, fg_insn: u64) {
        self.obs.insn = insn;
        self.obs.fg_insn = fg_insn;
    }

    /// Update SPI pins from MAIN `io_pfdr`, emitting chronological FRAM events to `sink`.
    #[cfg(feature = "observer")]
    pub fn portf_write_observed(
        &mut self,
        pfdr: u8,
        exec_pc: u32,
        in_irq: bool,
        sink: Option<&mut dyn FnMut(FramObsEvent)>,
    ) -> u8 {
        self.obs.pc = exec_pc;
        self.obs.irq_depth = u16::from(in_irq);
        self.update_pins_impl(pfdr, sink)
    }

    /// Update SPI pins from MAIN `io_pfdr` with full [`FramObsContext`] metadata, emitting
    /// chronological FRAM events to `sink`.
    #[cfg(feature = "observer")]
    pub fn portf_write_with_ctx(
        &mut self,
        pfdr: u8,
        ctx: FramObsContext,
        sink: Option<&mut dyn FnMut(FramObsEvent)>,
    ) -> u8 {
        self.apply_obs_context(ctx);
        self.update_pins_impl(pfdr, sink)
    }

    /// Update SPI pins directly with full [`FramObsContext`] metadata, emitting chronological
    /// FRAM events to `sink`.
    #[cfg(feature = "observer")]
    pub fn update_pins_observed(
        &mut self,
        cs: u8,
        sck: u8,
        mosi: u8,
        wp: u8,
        ctx: FramObsContext,
        sink: Option<&mut dyn FnMut(FramObsEvent)>,
    ) -> u8 {
        self.apply_obs_context(ctx);
        self.update_pins_impl(Self::pack_pins(cs, sck, mosi, wp), sink)
    }

    /// Finalize any open FRAM transaction at the end of an observation capture or reset,
    /// emitting [`FramObsKind::Incomplete`] with [`FRAM_FLAG_PARTIAL`] if `/CS` is still low.
    #[cfg(feature = "observer")]
    pub fn finalize_observed(
        &mut self,
        exec_pc: u32,
        in_irq: bool,
        sink: Option<&mut dyn FnMut(FramObsEvent)>,
    ) {
        self.obs.pc = exec_pc;
        self.obs.irq_depth = u16::from(in_irq);
        self.check_incomplete_on_end(true, sink);
    }

    /// Finalize any open FRAM transaction with full [`FramObsContext`] metadata.
    #[cfg(feature = "observer")]
    pub fn finalize_with_ctx(
        &mut self,
        ctx: FramObsContext,
        sink: Option<&mut dyn FnMut(FramObsEvent)>,
    ) {
        self.apply_obs_context(ctx);
        self.check_incomplete_on_end(true, sink);
    }

    #[cfg(feature = "observer")]
    fn apply_obs_context(&mut self, ctx: FramObsContext) {
        self.obs.pc = ctx.exec_pc;
        self.obs.insn = ctx.insn;
        self.obs.fg_insn = ctx.fg_insn;
        self.obs.irq_depth = ctx.irq_depth;
    }

    #[cfg(feature = "observer")]
    fn emit(
        &self,
        kind: FramObsKind,
        fram_addr: u16,
        value: u8,
        old_value: u8,
        mut flags: u8,
        sink: Option<&mut dyn FnMut(FramObsEvent)>,
    ) {
        let Some(cb) = sink else {
            return;
        };
        if self.obs.tx_ambiguous {
            flags |= FRAM_FLAG_AMBIGUOUS;
        }
        if self.obs.init_irq_depth > 0 || self.obs.irq_depth > 0 {
            flags |= FRAM_FLAG_IN_IRQ;
        }
        cb(FramObsEvent {
            tx_id: self.obs.tx_id,
            initiator_pc: self.obs.init_pc,
            pc: self.obs.pc,
            insn: self.obs.insn,
            fg_insn: self.obs.fg_insn,
            fram_addr,
            irq_depth: self.obs.irq_depth,
            kind,
            value,
            old_value,
            flags,
        });
    }

    #[cfg(feature = "observer")]
    fn check_incomplete_on_end(
        &mut self,
        forced_reset: bool,
        sink: Option<&mut dyn FnMut(FramObsEvent)>,
    ) {
        if !self.obs.tx_active {
            return;
        }
        let partial = forced_reset
            || self.bit_cnt != 0
            || matches!(
                self.state,
                FramState::AddrHi | FramState::AddrLo | FramState::WrsrData
            )
            || (matches!(
                self.state,
                FramState::ReadData | FramState::WriteData | FramState::RdsrData
            ) && !self.obs.tx_data_seen)
            || (self.state == FramState::Cmd && self.obs.tx_cmd == 0);
        if partial || self.obs.tx_ambiguous {
            let flags = if partial { FRAM_FLAG_PARTIAL } else { 0 };
            self.emit(
                FramObsKind::Incomplete,
                self.addr & 0x7fff,
                self.obs.tx_cmd,
                self.bit_cnt,
                flags,
                sink,
            );
        }
        self.obs.tx_active = false;
        self.obs.tx_cmd = 0;
        self.obs.tx_data_seen = false;
        self.obs.tx_ambiguous = false;
    }

    fn update_pins_impl(
        &mut self,
        pfdr: u8,
        #[cfg(feature = "observer")] sink: Option<&mut dyn FnMut(FramObsEvent)>,
    ) -> u8 {
        let cs = (pfdr & FRAM_PIN_CS) != 0;
        let sck = (pfdr & FRAM_PIN_SCK) != 0;
        let mosi = (pfdr & FRAM_PIN_MOSI) != 0;
        let wp = (pfdr & FRAM_PIN_WP) != 0;

        // Chip select rising or high: end transaction.
        if cs {
            #[cfg(feature = "observer")]
            if !self.prev_cs {
                self.check_incomplete_on_end(false, sink);
            }
            if self.state == FramState::WriteData {
                self.status_reg &= !FRAM_SR_WEL;
            }
            self.state = FramState::Idle;
            self.bit_cnt = 0;
            self.shift_in = 0;
            self.miso = 1;
            self.prev_cs = true;
            self.prev_sck = sck;
            return self.miso;
        }

        // Chip select falling edge: begin command phase.
        if self.prev_cs && !cs {
            self.state = FramState::Cmd;
            self.bit_cnt = 0;
            self.shift_in = 0;
            #[cfg(feature = "observer")]
            {
                self.obs.tx_id = self.obs.tx_id.wrapping_add(1);
                self.obs.init_pc = self.obs.pc;
                self.obs.init_irq_depth = self.obs.irq_depth;
                self.obs.tx_active = true;
                self.obs.tx_cmd = 0;
                self.obs.tx_data_seen = false;
                self.obs.tx_ambiguous = false;
            }
        }

        // Mode 3 (CPOL=1, CPHA=1):
        // - Falling SCK edge (1 -> 0): drive next MISO bit so master can read it
        //   while SCK is low (matches MAIN fram_spi_read_byte).
        // - Rising SCK edge (0 -> 1): sample MOSI bit and advance byte machine.
        if self.prev_sck && !sck {
            if matches!(self.state, FramState::ReadData | FramState::RdsrData) {
                self.miso = u8::from((self.shift_out & 0x80) != 0);
                self.shift_out <<= 1;
            } else {
                self.miso = 1;
            }
        } else if !self.prev_sck && sck {
            #[cfg(feature = "observer")]
            if self.obs.tx_active && self.obs.irq_depth != self.obs.init_irq_depth {
                self.obs.tx_ambiguous = true;
            }
            self.shift_in = (self.shift_in << 1) | u8::from(mosi);
            self.bit_cnt += 1;
            if self.bit_cnt == 8 {
                let byte_val = self.shift_in;
                self.bit_cnt = 0;
                self.shift_in = 0;
                self.handle_rx_byte(
                    byte_val,
                    wp,
                    #[cfg(feature = "observer")]
                    sink,
                );
            }
        }

        self.prev_cs = cs;
        self.prev_sck = sck;
        self.miso
    }

    fn handle_rx_byte(
        &mut self,
        b: u8,
        wp: bool,
        #[cfg(feature = "observer")] sink: Option<&mut dyn FnMut(FramObsEvent)>,
    ) {
        const ADDR_MASK: u16 = (FRAM_SIZE as u16) - 1;

        match self.state {
            FramState::Cmd => self.handle_cmd_byte(
                b,
                wp,
                #[cfg(feature = "observer")]
                sink,
            ),
            FramState::AddrHi => {
                self.addr = (self.addr & 0x8000) | (u16::from(b & 0x7f) << 8);
                self.state = FramState::AddrLo;
            }
            FramState::AddrLo => {
                let is_read = (self.addr & 0x8000) != 0;
                self.addr = (self.addr & 0x7f00) | u16::from(b);
                if is_read {
                    self.state = FramState::ReadData;
                    self.shift_out = self.data[usize::from(self.addr)];
                } else {
                    self.state = FramState::WriteData;
                }
            }
            FramState::WriteData => self.handle_write_data(
                b,
                wp,
                #[cfg(feature = "observer")]
                sink,
            ),
            FramState::WrsrData => self.handle_wrsr_data(
                b,
                wp,
                #[cfg(feature = "observer")]
                sink,
            ),
            FramState::ReadData => {
                let cur_addr = self.addr;
                #[cfg(feature = "observer")]
                let val = self.data[usize::from(cur_addr)];
                self.read_count = self.read_count.wrapping_add(1);
                #[cfg(feature = "observer")]
                {
                    self.obs.tx_data_seen = true;
                    let flags = FRAM_FLAG_COMMITTED
                        | if wp { FRAM_FLAG_WP_HIGH } else { 0 }
                        | if (self.status_reg & FRAM_SR_WEL) != 0 {
                            FRAM_FLAG_WEL_SET
                        } else {
                            0
                        };
                    self.emit(FramObsKind::Read, cur_addr, val, val, flags, sink);
                }
                self.addr = cur_addr.wrapping_add(1) & ADDR_MASK;
                self.shift_out = self.data[usize::from(self.addr)];
            }
            FramState::RdsrData => {
                #[cfg(feature = "observer")]
                {
                    self.obs.tx_data_seen = true;
                    let flags = FRAM_FLAG_COMMITTED
                        | if wp { FRAM_FLAG_WP_HIGH } else { 0 }
                        | if (self.status_reg & FRAM_SR_WEL) != 0 {
                            FRAM_FLAG_WEL_SET
                        } else {
                            0
                        };
                    self.emit(
                        FramObsKind::Rdsr,
                        0,
                        self.status_reg,
                        self.status_reg,
                        flags,
                        sink,
                    );
                }
                self.shift_out = self.status_reg;
            }
            FramState::Idle => {}
        }
    }

    fn handle_write_data(
        &mut self,
        b: u8,
        wp: bool,
        #[cfg(feature = "observer")] sink: Option<&mut dyn FnMut(FramObsEvent)>,
    ) {
        const BP_LIMIT: [u16; 4] = [0x8000, 0x6000, 0x4000, 0];
        const ADDR_MASK: u16 = (FRAM_SIZE as u16) - 1;

        // BP protects none, top quarter, top half, or the whole array.
        // Recheck on every byte, including sequential writes across a boundary.
        let cur_addr = self.addr;
        #[cfg(feature = "observer")]
        let old_val = self.data[usize::from(cur_addr)];
        let bp_lim = BP_LIMIT[usize::from((self.status_reg >> 2) & 3)];
        let wel_set = (self.status_reg & FRAM_SR_WEL) != 0;
        let bp_ok = cur_addr < bp_lim;
        let committed = wp && wel_set && bp_ok;
        if committed {
            self.data[usize::from(cur_addr)] = b;
            self.write_count = self.write_count.wrapping_add(1);
        }
        #[cfg(feature = "observer")]
        {
            self.obs.tx_data_seen = true;
            let flags = if committed { FRAM_FLAG_COMMITTED } else { 0 }
                | if wp { FRAM_FLAG_WP_HIGH } else { 0 }
                | if wel_set { FRAM_FLAG_WEL_SET } else { 0 }
                | if bp_ok { 0 } else { FRAM_FLAG_BP_BLOCKED };
            self.emit(FramObsKind::Write, cur_addr, b, old_val, flags, sink);
        }
        self.addr = cur_addr.wrapping_add(1) & ADDR_MASK;
    }

    fn handle_wrsr_data(
        &mut self,
        b: u8,
        wp: bool,
        #[cfg(feature = "observer")] sink: Option<&mut dyn FnMut(FramObsEvent)>,
    ) {
        // MAIN combines WREN + unlock, then relocks after WRITE has
        // consumed WEL. Allow that lock-all operation, never an unlock.
        let old_sr = self.status_reg;
        let wel_set = (old_sr & FRAM_SR_WEL) != 0;
        let committed = wp && (wel_set || b == 0x0e);
        if committed {
            self.status_reg = (b & 0x0c) | (old_sr & FRAM_SR_WEL);
        }
        #[cfg(feature = "observer")]
        {
            self.obs.tx_data_seen = true;
            let flags = if committed { FRAM_FLAG_COMMITTED } else { 0 }
                | if wp { FRAM_FLAG_WP_HIGH } else { 0 }
                | if wel_set { FRAM_FLAG_WEL_SET } else { 0 };
            self.emit(FramObsKind::Wrsr, 0, b, old_sr, flags, sink);
        }
        self.state = FramState::Cmd;
    }

    fn handle_cmd_byte(
        &mut self,
        b: u8,
        #[cfg_attr(not(feature = "observer"), allow(unused_variables))] wp: bool,
        #[cfg(feature = "observer")] sink: Option<&mut dyn FnMut(FramObsEvent)>,
    ) {
        #[cfg(feature = "observer")]
        {
            self.obs.tx_cmd = b;
            self.obs.tx_data_seen = false;
        }
        match b {
            FRAM_CMD_WREN => {
                self.status_reg |= FRAM_SR_WEL;
                // Stay in Cmd so back-to-back WREN + WRSR without /CS toggle works.
                self.state = FramState::Cmd;
                #[cfg(feature = "observer")]
                {
                    let flags = FRAM_FLAG_COMMITTED
                        | if wp { FRAM_FLAG_WP_HIGH } else { 0 }
                        | FRAM_FLAG_WEL_SET;
                    self.emit(FramObsKind::Wren, 0, self.status_reg, 0, flags, sink);
                }
            }
            FRAM_CMD_WRDI => {
                self.status_reg &= !FRAM_SR_WEL;
                self.state = FramState::Cmd;
                #[cfg(feature = "observer")]
                {
                    let flags = FRAM_FLAG_COMMITTED | if wp { FRAM_FLAG_WP_HIGH } else { 0 };
                    self.emit(FramObsKind::Wrdi, 0, self.status_reg, 0, flags, sink);
                }
            }
            FRAM_CMD_RDSR => {
                self.state = FramState::RdsrData;
                self.shift_out = self.status_reg;
            }
            FRAM_CMD_WRSR => {
                self.state = FramState::WrsrData;
            }
            FRAM_CMD_READ => {
                self.state = FramState::AddrHi;
                // Use bit 15 of addr temporarily as write=0 / read=1 marker.
                self.addr = 0x8000;
            }
            FRAM_CMD_WRITE => {
                self.state = FramState::AddrHi;
                self.addr = 0;
            }
            _ => {
                self.state = FramState::Idle;
                #[cfg(feature = "observer")]
                self.emit(FramObsKind::UnknownCmd, 0, b, 0, FRAM_FLAG_PARTIAL, sink);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spi_tx(f: &mut Fram, wp: u8, b: u8) {
        for i in (0..8).rev() {
            let mosi = (b >> i) & 1;
            let _ = f.update_pins(0, 0, mosi, wp);
            let _ = f.update_pins(0, 1, mosi, wp);
        }
    }

    fn spi_rx(f: &mut Fram, wp: u8) -> u8 {
        let mut v = 0u8;
        for _ in 0..8 {
            let bit = f.update_pins(0, 0, 0, wp);
            v = (v << 1) | (bit & 1);
            let _ = f.update_pins(0, 1, 0, wp);
        }
        v
    }

    fn spi_rdsr(f: &mut Fram, wp: u8) -> u8 {
        let _ = f.update_pins(0, 1, 0, wp);
        spi_tx(f, wp, 0x05);
        let sr = spi_rx(f, wp);
        let _ = f.update_pins(1, 1, 0, wp);
        sr
    }

    fn pfdr_val(cs: u8, sck: u8, mosi: u8, wp: u8) -> u8 {
        Fram::pack_pins(cs, sck, mosi, wp)
    }

    #[test]
    fn seed_power_on_populates_erased_markers_without_overwriting_existing() {
        let mut f = Fram::new();
        assert_eq!(f.data()[0], 0xff);
        assert_eq!(f.data()[FRAM_ADDR_ALIGN_SIG_HI], 0xff);
        assert_eq!(f.data()[FRAM_ADDR_ALIGN_SIG_LO], 0xff);
        assert_eq!(f.data()[FRAM_ADDR_POWER_STATE], 0xff);
        assert_eq!(f.data()[FRAM_ADDR_CAL_TX_READY], 0xff);

        f.seed_power_on();
        assert_eq!(f.data()[FRAM_ADDR_POWER_STATE], FRAM_POWER_ON_MAGIC);
        assert_eq!(f.data()[FRAM_ADDR_ALIGN_SIG_HI], FRAM_ALIGN_SIG_HI);
        assert_eq!(f.data()[FRAM_ADDR_ALIGN_SIG_LO], FRAM_ALIGN_SIG_LO);
        assert_eq!(f.data()[FRAM_ADDR_CAL_TX_READY], 0x00);
        assert_eq!(f.data()[FRAM_ADDR_CAL_RX_SMETER], 254);
        assert_eq!(f.data()[FRAM_ADDR_CAL_RX_SMETER + 10], 4);
        assert_eq!(f.data()[FRAM_ADDR_CAL_FM_SMETER], 0x08);
        assert_eq!(f.data()[FRAM_ADDR_CAL_FM_SMETER_OUT + 2], 0xff);

        f.data_mut()[FRAM_ADDR_ALIGN_SIG_HI] = 0x00;
        f.data_mut()[FRAM_ADDR_ALIGN_SIG_LO] = 0x00;
        f.data_mut()[FRAM_ADDR_CAL_TX_READY] = 0x01;
        f.data_mut()[FRAM_ADDR_CAL_RX_SMETER] = 200;
        f.data_mut()[FRAM_ADDR_CAL_FM_SMETER] = 0x12;
        f.data_mut()[FRAM_ADDR_CAL_FM_SMETER_OUT] = 0x34;
        f.seed_power_on();
        assert_eq!(f.data()[FRAM_ADDR_ALIGN_SIG_HI], 0x00);
        assert_eq!(f.data()[FRAM_ADDR_ALIGN_SIG_LO], 0x00);
        assert_eq!(f.data()[FRAM_ADDR_CAL_TX_READY], 0x01);
        assert_eq!(f.data()[FRAM_ADDR_CAL_RX_SMETER], 200);
        assert_eq!(f.data()[FRAM_ADDR_CAL_FM_SMETER], 0x12);
        assert_eq!(f.data()[FRAM_ADDR_CAL_FM_SMETER_OUT], 0x34);
    }

    #[test]
    fn spi_three_phase_write_read_and_load_save() {
        let mut f = Fram::new();
        assert_eq!(spi_rdsr(&mut f, 0), 0x0c);

        // Phase 1: back-to-back WREN + WRSR unlock without /CS toggle.
        let _ = f.portf_write(pfdr_val(1, 1, 0, 0));
        let _ = f.portf_write(pfdr_val(0, 1, 0, 0));
        spi_tx(&mut f, 0, 0x06);
        spi_tx(&mut f, 1, 0x01);
        spi_tx(&mut f, 1, 0x02);
        let _ = f.portf_write(pfdr_val(1, 1, 0, 1));
        assert_eq!(spi_rdsr(&mut f, 1), 0x02);

        // Phase 2: WRITE 4 bytes at 0x1234.
        let _ = f.update_pins(0, 1, 0, 1);
        spi_tx(&mut f, 1, 0x02);
        spi_tx(&mut f, 1, 0x12);
        spi_tx(&mut f, 1, 0x34);
        spi_tx(&mut f, 1, 0xde);
        spi_tx(&mut f, 1, 0xad);
        spi_tx(&mut f, 1, 0xbe);
        spi_tx(&mut f, 1, 0xef);
        let _ = f.update_pins(1, 1, 0, 1);
        assert_eq!(f.write_count(), 4);
        // /CS rising after WRITE clears WEL.
        assert_eq!(spi_rdsr(&mut f, 1), 0x00);

        // Phase 3: WRSR relock (0x0e allowed even when WEL=0) + WRDI.
        let _ = f.update_pins(0, 1, 0, 1);
        spi_tx(&mut f, 1, 0x01);
        spi_tx(&mut f, 1, 0x0e);
        spi_tx(&mut f, 0, 0x04);
        let _ = f.update_pins(1, 1, 0, 0);
        assert_eq!(spi_rdsr(&mut f, 0), 0x0c);

        // Sequential READ from 0x1234.
        let _ = f.update_pins(0, 1, 0, 0);
        spi_tx(&mut f, 0, 0x03);
        spi_tx(&mut f, 0, 0x12);
        spi_tx(&mut f, 0, 0x34);
        assert_eq!(spi_rx(&mut f, 0), 0xde);
        assert_eq!(spi_rx(&mut f, 0), 0xad);
        assert_eq!(spi_rx(&mut f, 0), 0xbe);
        assert_eq!(spi_rx(&mut f, 0), 0xef);
        let _ = f.update_pins(1, 1, 0, 0);
        assert_eq!(f.read_count(), 4);

        // Write while WEL=0 must be ignored.
        let _ = f.update_pins(0, 1, 0, 0);
        spi_tx(&mut f, 0, 0x02);
        spi_tx(&mut f, 0, 0x12);
        spi_tx(&mut f, 0, 0x34);
        spi_tx(&mut f, 0, 0x00);
        let _ = f.update_pins(1, 1, 0, 0);
        assert_eq!(f.data()[0x1234], 0xde);
        assert_eq!(f.write_count(), 4);

        // Load / save round-trip.
        let mut buf = [0u8; 16];
        for (i, slot) in buf.iter_mut().enumerate() {
            *slot = 0x40 + i as u8;
        }
        f.load(&buf);
        let mut out = [0u8; 16];
        assert_eq!(f.save(&mut out), 16);
        assert_eq!(buf, out);
    }

    #[test]
    fn wp_and_bp_protection_enforced_per_byte() {
        let mut f = Fram::new();

        // Attempt WRSR unlock with WP=0 must fail.
        let _ = f.update_pins(0, 1, 0, 0);
        spi_tx(&mut f, 0, 0x06); // WREN
        spi_tx(&mut f, 0, 0x01); // WRSR with WP=0
        spi_tx(&mut f, 0, 0x00);
        let _ = f.update_pins(1, 1, 0, 0);
        assert_eq!(f.status_reg(), 0x0e); // BP still 11, WEL set

        // Set BP=01 (top quarter 0x6000..0x7fff protected) with WP=1.
        let _ = f.update_pins(0, 1, 0, 1);
        spi_tx(&mut f, 1, 0x01);
        spi_tx(&mut f, 1, 0x04);
        let _ = f.update_pins(1, 1, 0, 1);
        assert_eq!(f.status_reg(), 0x06); // BP=01, WEL=1

        // Sequential write across 0x5fff -> 0x6000: 0x5fff commits, 0x6000 blocked.
        let _ = f.update_pins(0, 1, 0, 1);
        spi_tx(&mut f, 1, 0x02);
        spi_tx(&mut f, 1, 0x5f);
        spi_tx(&mut f, 1, 0xff);
        spi_tx(&mut f, 1, 0x11);
        spi_tx(&mut f, 1, 0x22);
        let _ = f.update_pins(1, 1, 0, 1);
        assert_eq!(f.data()[0x5fff], 0x11);
        assert_eq!(f.data()[0x6000], 0xff);
        assert_eq!(f.write_count(), 1);

        // Set BP=10 (top half 0x4000..0x7fff protected), attempt write with WP=0 vs WP=1.
        let _ = f.update_pins(0, 1, 0, 1);
        spi_tx(&mut f, 1, 0x06);
        spi_tx(&mut f, 1, 0x01);
        spi_tx(&mut f, 1, 0x08);
        let _ = f.update_pins(1, 1, 0, 1);

        // WP=0 blocks write even below 0x4000.
        let _ = f.update_pins(0, 1, 0, 0);
        spi_tx(&mut f, 0, 0x02);
        spi_tx(&mut f, 0, 0x3f);
        spi_tx(&mut f, 0, 0xff);
        spi_tx(&mut f, 0, 0x33);
        let _ = f.update_pins(1, 1, 0, 0);
        assert_eq!(f.data()[0x3fff], 0xff);

        // WP=1 allows 0x3fff, blocks 0x4000.
        let _ = f.update_pins(0, 1, 0, 1);
        spi_tx(&mut f, 1, 0x06);
        let _ = f.update_pins(1, 1, 0, 1);
        let _ = f.update_pins(0, 1, 0, 1);
        spi_tx(&mut f, 1, 0x02);
        spi_tx(&mut f, 1, 0x3f);
        spi_tx(&mut f, 1, 0xff);
        spi_tx(&mut f, 1, 0x44);
        spi_tx(&mut f, 1, 0x55);
        let _ = f.update_pins(1, 1, 0, 1);
        assert_eq!(f.data()[0x3fff], 0x44);
        assert_eq!(f.data()[0x4000], 0xff);

        // Unlock (0x00) without WEL must be rejected, even with WP=1.
        let _ = f.update_pins(0, 1, 0, 1);
        spi_tx(&mut f, 1, 0x01);
        spi_tx(&mut f, 1, 0x00);
        let _ = f.update_pins(1, 1, 0, 1);
        assert_eq!(f.status_reg(), 0x08);

        // Clone preserves storage and state independently.
        let cloned = f.clone();
        assert_eq!(cloned.data()[0x3fff], 0x44);
        assert_eq!(cloned.status_reg(), 0x08);
    }

    #[cfg(feature = "observer")]
    mod observer_tests {
        use super::*;
        use alloc::vec::Vec;

        fn bitbang_obs(
            f: &mut Fram,
            val: u8,
            wp: u8,
            ctx: FramObsContext,
            log: &mut Vec<FramObsEvent>,
        ) {
            for bit in (0..8).rev() {
                let mosi = (val >> bit) & 1;
                let _ = f.portf_write_with_ctx(
                    pfdr_val(0, 0, mosi, wp),
                    ctx,
                    Some(&mut |ev| log.push(ev)),
                );
                let _ = f.portf_write_with_ctx(
                    pfdr_val(0, 1, mosi, wp),
                    ctx,
                    Some(&mut |ev| log.push(ev)),
                );
            }
        }

        #[test]
        fn observer_records_blocked_committed_and_partial_transactions() {
            let mut f = Fram::new();
            let mut log = Vec::new();

            // 1) Blocked write under default BP=11 + WEL=0.
            let ctx1 = FramObsContext {
                exec_pc: 0x04_1000,
                insn: 10,
                fg_insn: 10,
                irq_depth: 0,
            };
            let _ =
                f.portf_write_with_ctx(pfdr_val(0, 1, 0, 1), ctx1, Some(&mut |ev| log.push(ev)));
            bitbang_obs(&mut f, 0x02, 1, ctx1, &mut log);
            bitbang_obs(&mut f, 0x02, 1, ctx1, &mut log);
            bitbang_obs(&mut f, 0x00, 1, ctx1, &mut log);
            let ctx1_data = FramObsContext {
                exec_pc: 0x04_1020,
                ..ctx1
            };
            bitbang_obs(&mut f, 0x5a, 1, ctx1_data, &mut log);
            let _ = f.portf_write_with_ctx(
                pfdr_val(1, 1, 0, 1),
                ctx1_data,
                Some(&mut |ev| log.push(ev)),
            );
            assert_eq!(f.write_count(), 0);
            assert_eq!(f.data()[0x0200], 0xff);
            assert_eq!(log.len(), 1);
            assert_eq!(log[0].kind, FramObsKind::Write);
            assert_eq!(log[0].fram_addr, 0x0200);
            assert_eq!(log[0].value, 0x5a);
            assert_eq!(log[0].old_value, 0xff);
            assert_eq!(log[0].initiator_pc, 0x04_1000);
            assert_eq!(log[0].pc, 0x04_1020);
            assert_eq!(log[0].flags & FRAM_FLAG_COMMITTED, 0);
            assert_ne!(log[0].flags & FRAM_FLAG_BP_BLOCKED, 0);

            // 2) Unlock (WREN + WRSR 0x00), then commit WRITE at 0x0200.
            let ctx2 = FramObsContext::from_pc_irq(0x04_2000, false);
            let _ =
                f.portf_write_with_ctx(pfdr_val(0, 1, 0, 1), ctx2, Some(&mut |ev| log.push(ev)));
            bitbang_obs(&mut f, 0x06, 1, ctx2, &mut log);
            bitbang_obs(&mut f, 0x01, 1, ctx2, &mut log);
            bitbang_obs(&mut f, 0x00, 1, ctx2, &mut log);
            let _ =
                f.portf_write_with_ctx(pfdr_val(1, 1, 0, 1), ctx2, Some(&mut |ev| log.push(ev)));
            let _ =
                f.portf_write_with_ctx(pfdr_val(0, 1, 0, 1), ctx2, Some(&mut |ev| log.push(ev)));
            bitbang_obs(&mut f, 0x02, 1, ctx2, &mut log);
            bitbang_obs(&mut f, 0x02, 1, ctx2, &mut log);
            bitbang_obs(&mut f, 0x00, 1, ctx2, &mut log);
            bitbang_obs(&mut f, 0x5a, 1, ctx2, &mut log);
            let _ =
                f.portf_write_with_ctx(pfdr_val(1, 1, 0, 1), ctx2, Some(&mut |ev| log.push(ev)));
            assert_eq!(f.write_count(), 1);
            assert_eq!(f.data()[0x0200], 0x5a);
            assert_eq!(log.len(), 4);
            assert_eq!(log[1].kind, FramObsKind::Wren);
            assert_eq!(log[2].kind, FramObsKind::Wrsr);
            assert_ne!(log[2].flags & FRAM_FLAG_COMMITTED, 0);
            assert_eq!(log[3].kind, FramObsKind::Write);
            assert_ne!(log[3].flags & FRAM_FLAG_COMMITTED, 0);

            // 3) Partial aborted transaction (CS raised mid-address).
            let ctx3 = FramObsContext::from_pc_irq(0x04_3000, false);
            let _ =
                f.portf_write_with_ctx(pfdr_val(0, 1, 0, 1), ctx3, Some(&mut |ev| log.push(ev)));
            bitbang_obs(&mut f, 0x02, 1, ctx3, &mut log);
            bitbang_obs(&mut f, 0x03, 1, ctx3, &mut log);
            let _ =
                f.portf_write_with_ctx(pfdr_val(1, 1, 0, 1), ctx3, Some(&mut |ev| log.push(ev)));
            assert_eq!(log.len(), 5);
            assert_eq!(log[4].kind, FramObsKind::Incomplete);
            assert_ne!(log[4].flags & FRAM_FLAG_PARTIAL, 0);
            assert_eq!(log[4].initiator_pc, 0x04_3000);
        }

        #[test]
        fn observer_records_ambiguous_aborted_and_finalized_transactions() {
            let mut f = Fram::new();
            let mut log = Vec::new();

            // 1) Ambiguous transaction (IRQ depth changes mid-transaction).
            let ctx_fg = FramObsContext::from_pc_irq(0x04_4000, false);
            let ctx_irq = FramObsContext::from_pc_irq(0x04_4000, true);
            let _ =
                f.portf_write_with_ctx(pfdr_val(0, 1, 0, 1), ctx_fg, Some(&mut |ev| log.push(ev)));
            bitbang_obs(&mut f, 0x03, 1, ctx_fg, &mut log);
            bitbang_obs(&mut f, 0x02, 1, ctx_irq, &mut log);
            bitbang_obs(&mut f, 0x00, 1, ctx_irq, &mut log);
            bitbang_obs(&mut f, 0x00, 1, ctx_irq, &mut log);
            let _ =
                f.portf_write_with_ctx(pfdr_val(1, 1, 0, 1), ctx_irq, Some(&mut |ev| log.push(ev)));
            assert_eq!(log.len(), 2);
            assert_eq!(log[0].kind, FramObsKind::Read);
            assert_ne!(log[0].flags & FRAM_FLAG_AMBIGUOUS, 0);
            assert_ne!(log[0].flags & FRAM_FLAG_IN_IRQ, 0);
            assert_eq!(log[1].kind, FramObsKind::Incomplete);
            assert_ne!(log[1].flags & FRAM_FLAG_AMBIGUOUS, 0);

            // 2) Aborted RDSR (CS raised before clocking status byte).
            let ctx5 = FramObsContext::from_pc_irq(0x04_5000, false);
            let _ =
                f.portf_write_with_ctx(pfdr_val(0, 1, 0, 1), ctx5, Some(&mut |ev| log.push(ev)));
            bitbang_obs(&mut f, 0x05, 1, ctx5, &mut log);
            let _ =
                f.portf_write_with_ctx(pfdr_val(1, 1, 0, 1), ctx5, Some(&mut |ev| log.push(ev)));
            assert_eq!(log.len(), 3);
            assert_eq!(log[2].kind, FramObsKind::Incomplete);
            assert_ne!(log[2].flags & FRAM_FLAG_PARTIAL, 0);
            assert_eq!(log[2].value, 0x05);
            assert_eq!(log[2].initiator_pc, 0x04_5000);

            // 3) Back-to-back WREN + WRSR + aborted READ under one /CS.
            let ctx6 = FramObsContext::from_pc_irq(0x04_6000, false);
            let _ =
                f.portf_write_with_ctx(pfdr_val(0, 1, 0, 1), ctx6, Some(&mut |ev| log.push(ev)));
            bitbang_obs(&mut f, 0x06, 1, ctx6, &mut log);
            bitbang_obs(&mut f, 0x01, 1, ctx6, &mut log);
            bitbang_obs(&mut f, 0x00, 1, ctx6, &mut log);
            bitbang_obs(&mut f, 0x03, 1, ctx6, &mut log);
            bitbang_obs(&mut f, 0x02, 1, ctx6, &mut log);
            bitbang_obs(&mut f, 0x00, 1, ctx6, &mut log);
            let _ =
                f.portf_write_with_ctx(pfdr_val(1, 1, 0, 1), ctx6, Some(&mut |ev| log.push(ev)));
            assert_eq!(log.len(), 6);
            assert_eq!(log[3].kind, FramObsKind::Wren);
            assert_eq!(log[4].kind, FramObsKind::Wrsr);
            assert_eq!(log[5].kind, FramObsKind::Incomplete);
            assert_ne!(log[5].flags & FRAM_FLAG_PARTIAL, 0);
            assert_eq!(log[5].value, 0x03);
            assert_eq!(log[5].initiator_pc, 0x04_6000);

            // 4) portf_write_observed + finalize_observed on an open transaction.
            let _ = f.portf_write_observed(
                pfdr_val(0, 1, 0, 1),
                0x04_7000,
                false,
                Some(&mut |ev| log.push(ev)),
            );
            f.finalize_observed(0x04_7010, false, Some(&mut |ev| log.push(ev)));
            assert_eq!(log.len(), 7);
            assert_eq!(log[6].kind, FramObsKind::Incomplete);
            assert_ne!(log[6].flags & FRAM_FLAG_PARTIAL, 0);
            assert_eq!(log[6].initiator_pc, 0x04_7000);
            assert_eq!(log[6].pc, 0x04_7010);
        }
    }
}
