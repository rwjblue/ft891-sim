//! Clean-room `#![no_std]` Rust port of the Renesas `H8SX/1653` CPU core.
#![allow(clippy::inline_always)]
//!
//! Implements the H8/300H base ISA plus the H8SX extensions used by FT-891
//! `MAIN 01-10`, `PANEL 01-01`, and H8SX GCC/assembly patches. All execution
//! observer infrastructure is compiled out when the `observer` feature is
//! disabled (e.g., `--no-default-features` or `--features wasm-slim`).

mod alu;
mod exec;
#[cfg(feature = "observer")]
mod observer;
#[cfg(test)]
mod tests;

#[cfg(feature = "observer")]
pub use observer::{
    H8sxObserver, OBS_FLAG_DELAY_SLOT, OBS_FLAG_HAS_REGS, OBS_PROTOCOL_VERSION, OBS_WATCH_CONTROL,
    OBS_WATCH_CONTROL_ALL, OBS_WATCH_DEST, OBS_WATCH_EXC, OBS_WATCH_ORIGIN, OBS_WATCH_READ,
    OBS_WATCH_VECTOR, OBS_WATCH_WRITE, ObsBoard, ObsEvent, ObsEventKind, ObsRule, ObsSink,
};

#[cfg(feature = "observer")]
use observer::ActiveObs;

/// 24-bit H8SX address space mask.
pub const ADDR_MASK: u32 = 0x00ff_ffff;

/// Condition Code Register (`CCR`) Carry flag (`C`, bit 0).
pub const CCR_C: u8 = 0x01;
/// Condition Code Register (`CCR`) Overflow flag (`V`, bit 1).
pub const CCR_V: u8 = 0x02;
/// Condition Code Register (`CCR`) Zero flag (`Z`, bit 2).
pub const CCR_Z: u8 = 0x04;
/// Condition Code Register (`CCR`) Negative flag (`N`, bit 3).
pub const CCR_N: u8 = 0x08;
/// Condition Code Register (`CCR`) User bit (`U`, bit 4).
pub const CCR_U: u8 = 0x10;
/// Condition Code Register (`CCR`) Half-carry flag (`H`, bit 5).
pub const CCR_H: u8 = 0x20;
/// Condition Code Register (`CCR`) User / Interrupt bit (`UI`, bit 6).
pub const CCR_UI: u8 = 0x40;
/// Condition Code Register (`CCR`) Interrupt mask bit (`I`, bit 7).
pub const CCR_I: u8 = 0x80;

/// Extended Control Register (`EXR`) interrupt mask bits (`I2..I0`, bits 2..0).
pub const EXR_I_MASK: u8 = 0x07;
/// Extended Control Register (`EXR`) trace bit (`T`, bit 7).
pub const EXR_T: u8 = 0x80;

/// Step / run return status codes matching C `enum h8sx_status`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum H8sxStatus {
    /// Normal instruction completion.
    Ok = 0,
    /// CPU is halted by `SLEEP` awaiting an interrupt.
    Sleep = 1,
    /// `TRAPA` instruction intercepted by [`H8sxBus::on_trapa`].
    Trapa = 2,
    /// Unimplemented or illegal instruction encountered.
    FaultUnimpl = 3,
    /// Bus fault encountered.
    FaultBus = 4,
    /// Watchdog timer expired during execution.
    FaultWdt = 5,
}

/// 24-bit big-endian memory and I/O bus interface for [`H8sxCpu`].
pub trait H8sxBus {
    /// Read a byte from 24-bit masked `addr`.
    fn read8(&mut self, addr: u32) -> u8;

    /// Write a byte to 24-bit masked `addr`.
    fn write8(&mut self, addr: u32, val: u8);

    /// Read a big-endian 16-bit word from 24-bit masked `addr`.
    fn read16(&mut self, addr: u32) -> u16 {
        let hi = u16::from(self.read8(addr & ADDR_MASK));
        let lo = u16::from(self.read8(addr.wrapping_add(1) & ADDR_MASK));
        (hi << 8) | lo
    }

    /// Write a big-endian 16-bit word to 24-bit masked `addr`.
    fn write16(&mut self, addr: u32, val: u16) {
        self.write8(addr & ADDR_MASK, (val >> 8) as u8);
        self.write8(addr.wrapping_add(1) & ADDR_MASK, val as u8);
    }

    /// Write a byte with access to the executing [`H8sxCpu`] (e.g., for `INTCR`
    /// interrupt-mode updates or FRAM observer PC/instruction capture).
    ///
    /// Defaults to [`H8sxBus::write8`].
    fn write8_with_cpu(&mut self, _cpu: &mut H8sxCpu, addr: u32, val: u8) {
        self.write8(addr, val);
    }

    /// Write a big-endian 16-bit word with access to the executing [`H8sxCpu`]
    /// (e.g., for H8SX WDT 16-bit password writes that sync/fault the CPU).
    ///
    /// Defaults to [`H8sxBus::write16`].
    fn write16_with_cpu(&mut self, _cpu: &mut H8sxCpu, addr: u32, val: u16) {
        self.write16(addr, val);
    }

    /// Optional `TRAPA #vec` hook (`vec` in `0..=3`).
    ///
    /// Return `true` to intercept and stop with [`H8sxStatus::Trapa`];
    /// return `false` to dispatch through the exception vector table.
    fn on_trapa(&mut self, _cpu: &mut H8sxCpu, _vec: u8) -> bool {
        false
    }

    /// Optional `SLEEP` hook invoked when the CPU enters sleep state.
    fn on_sleep(&mut self, _cpu: &mut H8sxCpu) -> bool {
        false
    }

    /// Optional direct backing slice for side-effect-free flash reads (base `0`).
    fn fast_flash(&self) -> Option<&[u8]> {
        None
    }

    /// Optional direct backing slice for RAM reads/writes:
    /// `(ram_base, ram_slice, watch_lo, watch_hi)`.
    ///
    /// Writes intersecting `[watch_lo, watch_hi)` fall back to `write8`/`write16`.
    fn fast_ram(&mut self) -> Option<(u32, &mut [u8], u32, u32)> {
        None
    }
}

/// Cold slow-path bus for [`FastSliceBus`] (MMIO, watched RAM, unmapped reads/writes).
pub trait H8sxSlowBus {
    /// Slow-path 8-bit read (receives direct access to the MCU RAM slice for MMIO side effects).
    fn slow_read8(&mut self, ram: &[u8], addr: u32) -> u8;
    /// Slow-path 8-bit write without CPU access.
    fn slow_write8(&mut self, ram: &mut [u8], addr: u32, val: u8);
    /// Slow-path 8-bit write with CPU access.
    fn slow_write8_with_cpu(&mut self, cpu: &mut H8sxCpu, ram: &mut [u8], addr: u32, val: u8);
    /// Slow-path 16-bit write with CPU access.
    fn slow_write16_with_cpu(&mut self, cpu: &mut H8sxCpu, ram: &mut [u8], addr: u32, val: u16);
}

/// Concrete unified fast-path bus hoisting direct flash and RAM slices.
pub struct FastSliceBus<'a> {
    /// Direct flash backing slice (empty when fast-bus is disabled).
    pub flash: &'a [u8],
    /// Base address of on-chip RAM (`0xff2000`).
    pub ram_base: u32,
    /// Direct mutable on-chip RAM backing slice.
    pub ram: &'a mut [u8],
    /// Fast-path enabled RAM length (`0` disables fast RAM bypass).
    pub fast_ram_len: usize,
    /// Watched RAM range start (inclusive).
    pub watch_lo: u32,
    /// Watched RAM range end (exclusive).
    pub watch_hi: u32,
    /// Cold MMIO / watched-RAM fallback handler.
    pub slow: &'a mut dyn H8sxSlowBus,
}

impl H8sxBus for FastSliceBus<'_> {
    #[inline(never)]
    #[cold]
    fn read8(&mut self, addr: u32) -> u8 {
        self.slow.slow_read8(self.ram, addr)
    }
    #[inline(never)]
    #[cold]
    fn write8(&mut self, addr: u32, val: u8) {
        self.slow.slow_write8(self.ram, addr, val);
    }
    #[inline(never)]
    #[cold]
    fn write8_with_cpu(&mut self, cpu: &mut H8sxCpu, addr: u32, val: u8) {
        self.slow.slow_write8_with_cpu(cpu, self.ram, addr, val);
    }
    #[inline(never)]
    #[cold]
    fn write16_with_cpu(&mut self, cpu: &mut H8sxCpu, addr: u32, val: u16) {
        self.slow.slow_write16_with_cpu(cpu, self.ram, addr, val);
    }
    #[inline(always)]
    fn fast_flash(&self) -> Option<&[u8]> {
        if self.flash.is_empty() {
            None
        } else {
            Some(self.flash)
        }
    }
    #[inline(always)]
    fn fast_ram(&mut self) -> Option<(u32, &mut [u8], u32, u32)> {
        if self.fast_ram_len == 0 {
            None
        } else {
            Some((
                self.ram_base,
                &mut self.ram[..self.fast_ram_len],
                self.watch_lo,
                self.watch_hi,
            ))
        }
    }
}

/// Renesas `H8SX/1653` CPU architectural state.
///
/// Derives [`Clone`] and [`Debug`] cleanly with no interior raw pointers so
/// board state can be snapshotted and restored directly.
#[derive(Clone, Debug)]
pub struct H8sxCpu {
    /// General-purpose 32-bit registers `ER0..ER7` (`ER7` is the stack pointer `SP`).
    pub er: [u32; 8],
    /// 24-bit Program Counter.
    pub pc: u32,
    /// Vector Base Register (defaults to `0`).
    pub vbr: u32,
    /// Short Address Base Register (defaults to `0xffff_ff00`).
    pub sbr: u32,
    /// Multiply-Accumulate High register.
    pub mach: u32,
    /// Multiply-Accumulate Low register.
    pub macl: u32,
    /// Condition Code Register.
    pub ccr: u8,
    /// Extended Control Register.
    pub exr: u8,
    /// Interrupt control mode: `0` (`CCR.I`) or `2` (`EXR.I2..0`).
    pub intm: u8,
    /// `true` while halted by `SLEEP` awaiting an interrupt.
    pub sleeping: bool,
    /// Last [`H8sxStatus`].
    pub status: H8sxStatus,
    /// Last `TRAPA` vector (`0..=3`).
    pub last_trapa: u8,
    /// PC of the last unimplemented/faulting instruction.
    pub fault_pc: u32,
    /// First 16-bit word of the last faulting instruction.
    pub fault_word: u16,
    /// Approximate executed cycle counter.
    pub cycles: u64,
    /// Total executed instruction counter.
    pub insns: u64,
    /// Instruction-start PC of the currently executing instruction.
    #[cfg(feature = "observer")]
    pub exec_pc: u32,
    /// `true` while executing a `BRA/S` delay-slot instruction.
    pub in_delay_slot: bool,
    /// Active IRQ/trap nesting depth (`0` = foreground).
    #[cfg(feature = "observer")]
    pub irq_depth: u16,
    /// Executed foreground instructions (`irq_depth == 0`).
    #[cfg(feature = "observer")]
    pub fg_insns: u64,
    /// Executed IRQ/trap instructions (`irq_depth > 0`).
    #[cfg(feature = "observer")]
    pub irq_insns: u64,
}

impl Default for H8sxCpu {
    fn default() -> Self {
        Self::new()
    }
}

impl H8sxCpu {
    /// Create a freshly initialized `H8SX/1653` CPU state (matches C `h8sx_init`).
    pub const fn new() -> Self {
        Self {
            er: [0; 8],
            pc: 0,
            vbr: 0,
            sbr: 0xffff_ff00,
            mach: 0,
            macl: 0,
            ccr: CCR_I,
            exr: 0x07,
            intm: 0,
            sleeping: false,
            status: H8sxStatus::Ok,
            last_trapa: 0,
            fault_pc: 0,
            fault_word: 0,
            cycles: 0,
            insns: 0,
            #[cfg(feature = "observer")]
            exec_pc: 0,
            in_delay_slot: false,
            #[cfg(feature = "observer")]
            irq_depth: 0,
            #[cfg(feature = "observer")]
            fg_insns: 0,
            #[cfg(feature = "observer")]
            irq_insns: 0,
        }
    }

    /// Read an 8-bit register using H8SX 4-bit encoding:
    /// `0..=7 = R0H..R7H`, `8..=15 = R0L..R7L`.
    #[inline(always)]
    pub const fn get_r8(&self, reg: u8) -> u8 {
        let v = self.er[(reg & 7) as usize];
        if (reg & 8) != 0 {
            (v & 0xff) as u8
        } else {
            ((v >> 8) & 0xff) as u8
        }
    }

    /// Write an 8-bit register using H8SX 4-bit encoding:
    /// `0..=7 = R0H..R7H`, `8..=15 = R0L..R7L`.
    #[inline(always)]
    pub fn set_r8(&mut self, reg: u8, val: u8) {
        let slot = &mut self.er[(reg & 7) as usize];
        if (reg & 8) != 0 {
            *slot = (*slot & 0xffff_ff00) | u32::from(val);
        } else {
            *slot = (*slot & 0xffff_00ff) | (u32::from(val) << 8);
        }
    }

    /// Read a 16-bit register using H8SX 4-bit encoding:
    /// `0..=7 = R0..R7`, `8..=15 = E0..E7`.
    #[inline(always)]
    pub const fn get_r16(&self, reg: u8) -> u16 {
        let v = self.er[(reg & 7) as usize];
        if (reg & 8) != 0 {
            ((v >> 16) & 0xffff) as u16
        } else {
            (v & 0xffff) as u16
        }
    }

    /// Write a 16-bit register using H8SX 4-bit encoding:
    /// `0..=7 = R0..R7`, `8..=15 = E0..E7`.
    #[inline(always)]
    pub fn set_r16(&mut self, reg: u8, val: u16) {
        let slot = &mut self.er[(reg & 7) as usize];
        if (reg & 8) != 0 {
            *slot = (*slot & 0x0000_ffff) | (u32::from(val) << 16);
        } else {
            *slot = (*slot & 0xffff_0000) | u32::from(val);
        }
    }

    /// Read a 32-bit extended register (`ER0..ER7`).
    #[inline(always)]
    pub const fn get_r32(&self, reg: u8) -> u32 {
        self.er[(reg & 7) as usize]
    }

    /// Write a 32-bit extended register (`ER0..ER7`).
    #[inline(always)]
    pub fn set_r32(&mut self, reg: u8, val: u32) {
        self.er[(reg & 7) as usize] = val;
    }

    /// Reset CPU registers and load `PC` from vector `0` (matches C `h8sx_reset`).
    pub fn reset(&mut self, bus: &mut impl H8sxBus) {
        self.reset_inner(bus, &mut NoObs);
    }

    /// Reset CPU registers with optional execution observation.
    #[cfg(feature = "observer")]
    pub fn reset_observed(
        &mut self,
        bus: &mut impl H8sxBus,
        obs: Option<&mut H8sxObserver>,
        sink: Option<&mut (dyn ObsSink + '_)>,
    ) {
        if let Some(observer) = obs {
            let mut active = ActiveObs { observer, sink };
            self.reset_inner(bus, &mut active);
        } else {
            self.reset_inner(bus, &mut NoObs);
        }
    }

    fn reset_inner(&mut self, bus: &mut impl H8sxBus, obs: &mut impl ObsHook) {
        self.er = [0; 8];
        self.vbr = 0;
        self.sbr = 0xffff_ff00;
        self.mach = 0;
        self.macl = 0;
        self.ccr = CCR_I;
        self.exr = 0x07;
        self.intm = 0;
        self.sleeping = false;
        self.status = H8sxStatus::Ok;
        self.fault_pc = 0;
        self.fault_word = 0;
        self.in_delay_slot = false;
        #[cfg(feature = "observer")]
        {
            self.exec_pc = 0;
            self.irq_depth = 0;
        }
        self.pc = self.vec_read32(bus, obs, 0) & ADDR_MASK;
    }

    /// Execute a single instruction (or one sleep tick if sleeping).
    pub fn step(&mut self, bus: &mut impl H8sxBus) -> H8sxStatus {
        self.step_inner(bus, &mut NoObs)
    }

    /// Execute a single instruction with optional execution observation and
    /// streaming sink.
    #[cfg(feature = "observer")]
    pub fn step_observed(
        &mut self,
        bus: &mut impl H8sxBus,
        obs: Option<&mut H8sxObserver>,
        sink: Option<&mut (dyn ObsSink + '_)>,
    ) -> H8sxStatus {
        if let Some(observer) = obs {
            let mut active = ActiveObs { observer, sink };
            self.step_inner(bus, &mut active)
        } else {
            self.step_inner(bus, &mut NoObs)
        }
    }

    #[inline]
    fn step_inner(&mut self, bus: &mut impl H8sxBus, obs: &mut impl ObsHook) -> H8sxStatus {
        self.run_loop(bus, obs, 1).1
    }

    /// Execute up to `max_insns` steps, stopping early if any step returns a
    /// status other than [`H8sxStatus::Ok`]. Returns the number of steps run.
    pub fn run(&mut self, bus: &mut impl H8sxBus, max_insns: u64) -> u64 {
        self.run_inner(bus, &mut NoObs, max_insns)
    }

    /// Execute up to `max_insns` steps with optional execution observation and
    /// streaming sink.
    #[cfg(feature = "observer")]
    pub fn run_observed(
        &mut self,
        bus: &mut impl H8sxBus,
        max_insns: u64,
        obs: Option<&mut H8sxObserver>,
        sink: Option<&mut (dyn ObsSink + '_)>,
    ) -> u64 {
        if let Some(observer) = obs {
            let mut active = ActiveObs { observer, sink };
            self.run_inner(bus, &mut active, max_insns)
        } else {
            self.run_inner(bus, &mut NoObs, max_insns)
        }
    }

    #[inline(never)]
    pub(crate) fn run_loop(
        &mut self,
        bus: &mut impl H8sxBus,
        obs: &mut impl ObsHook,
        max_insns: u64,
    ) -> (u64, H8sxStatus) {
        let mut done = 0u64;
        let mut last = H8sxStatus::Ok;
        while done < max_insns {
            if self.status == H8sxStatus::FaultWdt {
                return (done + 1, self.status);
            }
            if self.sleeping {
                self.cycles = self.cycles.wrapping_add(2);
                return (done + 1, H8sxStatus::Sleep);
            }
            let result = self.exec_one(bus, obs);
            last = if self.status == H8sxStatus::FaultWdt {
                self.status
            } else {
                result
            };
            done += 1;
            if last != H8sxStatus::Ok {
                break;
            }
        }
        (done, last)
    }

    #[inline]
    fn run_inner(&mut self, bus: &mut impl H8sxBus, obs: &mut impl ObsHook, max_insns: u64) -> u64 {
        self.run_loop(bus, obs, max_insns).0
    }

    /// Deliver an interrupt vector (`0..=255`) at `priority` (`1..=7`, or `8` for NMI).
    ///
    /// Returns `true` if accepted and dispatched, or `false` if masked or faulted.
    pub fn irq(&mut self, bus: &mut impl H8sxBus, vector_num: u8, priority: u8) -> bool {
        self.irq_inner(bus, &mut NoObs, vector_num, priority)
    }

    /// Deliver an interrupt vector with optional execution observation and
    /// streaming sink.
    #[cfg(feature = "observer")]
    pub fn irq_observed(
        &mut self,
        bus: &mut impl H8sxBus,
        vector_num: u8,
        priority: u8,
        obs: Option<&mut H8sxObserver>,
        sink: Option<&mut (dyn ObsSink + '_)>,
    ) -> bool {
        if let Some(observer) = obs {
            let mut active = ActiveObs { observer, sink };
            self.irq_inner(bus, &mut active, vector_num, priority)
        } else {
            self.irq_inner(bus, &mut NoObs, vector_num, priority)
        }
    }

    fn irq_inner(
        &mut self,
        bus: &mut impl H8sxBus,
        obs: &mut impl ObsHook,
        vector_num: u8,
        priority: u8,
    ) -> bool {
        if self.status != H8sxStatus::Ok && self.status != H8sxStatus::Sleep {
            return false;
        }
        if priority < 8 {
            if self.intm == 2 {
                if priority <= (self.exr & EXR_I_MASK) {
                    return false;
                }
            } else if (self.ccr & CCR_I) != 0 {
                return false;
            }
        }

        let pre_pc = self.pc;
        self.in_delay_slot = false;
        #[cfg(feature = "observer")]
        {
            self.exec_pc = pre_pc;
        }
        self.sleeping = false;
        self.exc_push32(bus, obs, (u32::from(self.ccr) << 24) | (pre_pc & ADDR_MASK));
        if self.intm == 2 {
            self.exc_push16(bus, obs, u16::from(self.exr) << 8);
            self.exr = (self.exr & !(EXR_T | EXR_I_MASK)) | priority.min(7);
        } else {
            self.ccr |= CCR_I;
        }
        let vec_addr = self.vbr.wrapping_add(u32::from(vector_num) * 4) & ADDR_MASK;
        self.pc = self.vec_read32(bus, obs, vec_addr) & ADDR_MASK;
        self.status = H8sxStatus::Ok;
        self.cycles = self.cycles.wrapping_add(12);
        #[cfg(feature = "observer")]
        {
            self.irq_depth = self.irq_depth.wrapping_add(1);
            obs.edge(
                self,
                ObsEventKind::EdgeIrq,
                pre_pc,
                self.pc,
                u32::from(vector_num),
                u16::from(priority),
                false,
            );
        }
        true
    }

    /// Record a host-intercepted syscall control edge (matches C `h8sx_obs_record_syscall`).
    #[cfg(feature = "observer")]
    pub fn obs_record_syscall(
        &self,
        obs: &mut H8sxObserver,
        sink: Option<&mut (dyn ObsSink + '_)>,
        from_pc: u32,
        to_pc: u32,
        fd: u32,
    ) {
        let mut active = ActiveObs {
            observer: obs,
            sink,
        };
        active.edge(
            self,
            ObsEventKind::EdgeSyscall,
            from_pc,
            to_pc,
            0,
            (fd & 0xffff) as u16,
            false,
        );
    }

    // --- Internal observed/unobserved memory and stack helpers ---

    #[inline(always)]
    pub(crate) fn bus_read8(
        &self,
        bus: &mut impl H8sxBus,
        obs: &mut impl ObsHook,
        addr: u32,
    ) -> u8 {
        let v = read8(bus, addr);
        obs.data_read(self, addr, 1, u32::from(v));
        v
    }

    #[inline(always)]
    pub(crate) fn bus_write8(
        &mut self,
        bus: &mut impl H8sxBus,
        obs: &mut impl ObsHook,
        addr: u32,
        val: u8,
    ) {
        obs.data_write(self, addr, 1, u32::from(val));
        self.write8_cpu(bus, addr, val);
    }

    #[inline(always)]
    pub(crate) fn bus_read16(
        &self,
        bus: &mut impl H8sxBus,
        obs: &mut impl ObsHook,
        addr: u32,
    ) -> u16 {
        let v = read16(bus, addr);
        obs.data_read(self, addr, 2, u32::from(v));
        v
    }

    #[inline(always)]
    pub(crate) fn bus_write16(
        &mut self,
        bus: &mut impl H8sxBus,
        obs: &mut impl ObsHook,
        addr: u32,
        val: u16,
    ) {
        obs.data_write(self, addr, 2, u32::from(val));
        self.write16_cpu(bus, addr, val);
    }

    #[inline(always)]
    pub(crate) fn bus_read32(
        &self,
        bus: &mut impl H8sxBus,
        obs: &mut impl ObsHook,
        addr: u32,
    ) -> u32 {
        let v = read32(bus, addr);
        obs.data_read(self, addr, 4, v);
        v
    }

    #[inline(always)]
    pub(crate) fn bus_write32(
        &mut self,
        bus: &mut impl H8sxBus,
        obs: &mut impl ObsHook,
        addr: u32,
        val: u32,
    ) {
        obs.data_write(self, addr, 4, val);
        self.write32_cpu(bus, addr, val);
    }

    #[inline]
    pub(crate) fn vec_read32(
        &self,
        bus: &mut impl H8sxBus,
        obs: &mut impl ObsHook,
        addr: u32,
    ) -> u32 {
        let v = read32(bus, addr);
        obs.vector_read(self, addr, v);
        v
    }

    #[inline]
    pub(crate) fn exc_push16(&mut self, bus: &mut impl H8sxBus, obs: &mut impl ObsHook, v: u16) {
        self.er[7] = self.er[7].wrapping_sub(2);
        let sp = self.er[7];
        obs.exc_write(self, sp, 2, u32::from(v));
        self.write16_cpu(bus, sp, v);
    }

    #[inline]
    pub(crate) fn exc_pop16(&mut self, bus: &mut impl H8sxBus, obs: &mut impl ObsHook) -> u16 {
        let sp = self.er[7];
        let v = read16(bus, sp);
        self.er[7] = sp.wrapping_add(2);
        obs.exc_read(self, sp, 2, u32::from(v));
        v
    }

    #[inline]
    pub(crate) fn exc_push32(&mut self, bus: &mut impl H8sxBus, obs: &mut impl ObsHook, v: u32) {
        self.er[7] = self.er[7].wrapping_sub(4);
        let sp = self.er[7];
        obs.exc_write(self, sp, 4, v);
        self.write32_cpu(bus, sp, v);
    }

    /// Raw unobserved 8-bit bus write routed through [`H8sxBus::write8_with_cpu`].
    #[inline(always)]
    pub fn write8_cpu<B: H8sxBus + ?Sized>(&mut self, bus: &mut B, addr: u32, val: u8) {
        let addr = addr & ADDR_MASK;
        if let Some((base, ram, watch_lo, watch_hi)) = bus.fast_ram() {
            if addr >= base && fast_ram_unwatched(watch_lo, watch_hi, addr, 1) {
                let off = (addr - base) as usize;
                if off < ram.len() {
                    ram[off] = val;
                    return;
                }
            }
        }
        slow_write8_cpu(self, bus, addr, val);
    }

    /// Raw unobserved big-endian 16-bit bus write routed through [`H8sxBus::write16_with_cpu`].
    #[inline(always)]
    pub fn write16_cpu<B: H8sxBus + ?Sized>(&mut self, bus: &mut B, addr: u32, val: u16) {
        let addr = addr & ADDR_MASK;
        if let Some((base, ram, watch_lo, watch_hi)) = bus.fast_ram() {
            if addr >= base && fast_ram_unwatched(watch_lo, watch_hi, addr, 2) {
                let off = (addr - base) as usize;
                if ram.len() >= 2 && off <= ram.len() - 2 {
                    let bytes = val.to_be_bytes();
                    ram[off] = bytes[0];
                    ram[off + 1] = bytes[1];
                    return;
                }
            }
        }
        slow_write16_cpu(self, bus, addr, val);
    }

    /// Raw unobserved big-endian 32-bit bus write routed through [`H8sxBus::write16_with_cpu`].
    #[inline]
    pub fn write32_cpu<B: H8sxBus + ?Sized>(&mut self, bus: &mut B, addr: u32, val: u32) {
        let addr = addr & ADDR_MASK;
        if let Some((base, ram, watch_lo, watch_hi)) = bus.fast_ram() {
            if addr >= base && fast_ram_unwatched(watch_lo, watch_hi, addr, 4) {
                let off = (addr - base) as usize;
                if ram.len() >= 4 && off <= ram.len() - 4 {
                    let bytes = val.to_be_bytes();
                    ram[off] = bytes[0];
                    ram[off + 1] = bytes[1];
                    ram[off + 2] = bytes[2];
                    ram[off + 3] = bytes[3];
                    return;
                }
            }
        }
        slow_write32_cpu(self, bus, addr, val);
    }

    #[inline]
    pub(crate) fn exc_pop32(&mut self, bus: &mut impl H8sxBus, obs: &mut impl ObsHook) -> u32 {
        let sp = self.er[7];
        let v = read32(bus, sp);
        self.er[7] = sp.wrapping_add(4);
        obs.exc_read(self, sp, 4, v);
        v
    }

    #[inline]
    pub(crate) fn push32(&mut self, bus: &mut impl H8sxBus, obs: &mut impl ObsHook, v: u32) {
        self.er[7] = self.er[7].wrapping_sub(4);
        let sp = self.er[7];
        self.bus_write32(bus, obs, sp, v);
    }

    #[inline]
    pub(crate) fn pop32(&mut self, bus: &mut impl H8sxBus, obs: &mut impl ObsHook) -> u32 {
        let sp = self.er[7];
        let v = self.bus_read32(bus, obs, sp);
        self.er[7] = sp.wrapping_add(4);
        v
    }

    #[cold]
    #[inline(never)]
    fn fetch16_slow(bus: &mut impl H8sxBus, pc: u32) -> u16 {
        read16(bus, pc)
    }

    #[inline(always)]
    pub(crate) fn fetch16(&mut self, bus: &mut impl H8sxBus) -> u16 {
        let pc = self.pc;
        let w = if let Some(flash) = bus.fast_flash() {
            let idx = pc as usize;
            if flash.len() >= 2 && idx <= flash.len() - 2 {
                u16::from_be_bytes([flash[idx], flash[idx + 1]])
            } else {
                Self::fetch16_slow(bus, pc)
            }
        } else {
            Self::fetch16_slow(bus, pc)
        };
        self.pc = pc.wrapping_add(2) & ADDR_MASK;
        w
    }

    #[inline]
    pub(crate) fn fetch32(&mut self, bus: &mut impl H8sxBus) -> u32 {
        let hi = u32::from(self.fetch16(bus));
        let lo = u32::from(self.fetch16(bus));
        (hi << 16) | lo
    }
}

// --- Raw bus access helpers (24-bit masked, big-endian, fast-path aware) ---

#[inline(always)]
const fn fast_ram_unwatched(watch_lo: u32, watch_hi: u32, addr: u32, width: u32) -> bool {
    watch_lo >= watch_hi || addr + width <= watch_lo || addr >= watch_hi
}

/// Raw unobserved 8-bit bus read (24-bit masked, fast-path aware).
#[inline(always)]
pub fn read8<B: H8sxBus + ?Sized>(bus: &mut B, addr: u32) -> u8 {
    let addr = addr & ADDR_MASK;
    if let Some(flash) = bus.fast_flash() {
        let idx = addr as usize;
        if idx < flash.len() {
            return flash[idx];
        }
    }
    if let Some((base, ram, _, _)) = bus.fast_ram() {
        if addr >= base {
            let off = (addr - base) as usize;
            if off < ram.len() {
                return ram[off];
            }
        }
    }
    slow_read8(bus, addr)
}

/// Raw unobserved 8-bit bus write (24-bit masked, fast-path aware).
#[inline]
pub fn write8<B: H8sxBus + ?Sized>(bus: &mut B, addr: u32, val: u8) {
    let addr = addr & ADDR_MASK;
    if let Some((base, ram, watch_lo, watch_hi)) = bus.fast_ram() {
        if addr >= base && fast_ram_unwatched(watch_lo, watch_hi, addr, 1) {
            let off = (addr - base) as usize;
            if off < ram.len() {
                ram[off] = val;
                return;
            }
        }
    }
    bus.write8(addr, val);
}

/// Raw unobserved big-endian 16-bit bus read (24-bit masked, fast-path aware).
#[inline(always)]
pub fn read16<B: H8sxBus + ?Sized>(bus: &mut B, addr: u32) -> u16 {
    let addr = addr & ADDR_MASK;
    if let Some(flash) = bus.fast_flash() {
        let idx = addr as usize;
        if flash.len() >= 2 && idx <= flash.len() - 2 {
            return u16::from_be_bytes([flash[idx], flash[idx + 1]]);
        }
    }
    if let Some((base, ram, _, _)) = bus.fast_ram() {
        if addr >= base {
            let off = (addr - base) as usize;
            if ram.len() >= 2 && off <= ram.len() - 2 {
                return u16::from_be_bytes([ram[off], ram[off + 1]]);
            }
        }
    }
    slow_read16(bus, addr)
}

/// Raw unobserved big-endian 16-bit bus write (24-bit masked, fast-path aware).
#[inline]
pub fn write16<B: H8sxBus + ?Sized>(bus: &mut B, addr: u32, val: u16) {
    let addr = addr & ADDR_MASK;
    if let Some((base, ram, watch_lo, watch_hi)) = bus.fast_ram() {
        if addr >= base && fast_ram_unwatched(watch_lo, watch_hi, addr, 2) {
            let off = (addr - base) as usize;
            if ram.len() >= 2 && off <= ram.len() - 2 {
                let bytes = val.to_be_bytes();
                ram[off] = bytes[0];
                ram[off + 1] = bytes[1];
                return;
            }
        }
    }
    bus.write16(addr, val);
}

/// Raw unobserved big-endian 32-bit bus read (24-bit masked, fast-path aware).
#[inline]
pub fn read32<B: H8sxBus + ?Sized>(bus: &mut B, addr: u32) -> u32 {
    let addr = addr & ADDR_MASK;
    if let Some(flash) = bus.fast_flash() {
        let idx = addr as usize;
        if flash.len() >= 4 && idx <= flash.len() - 4 {
            return u32::from_be_bytes([
                flash[idx],
                flash[idx + 1],
                flash[idx + 2],
                flash[idx + 3],
            ]);
        }
    }
    if let Some((base, ram, _, _)) = bus.fast_ram() {
        if addr >= base {
            let off = (addr - base) as usize;
            if ram.len() >= 4 && off <= ram.len() - 4 {
                return u32::from_be_bytes([ram[off], ram[off + 1], ram[off + 2], ram[off + 3]]);
            }
        }
    }
    slow_read32(bus, addr)
}

/// Raw unobserved big-endian 32-bit bus write (24-bit masked, fast-path aware).
#[inline]
pub fn write32<B: H8sxBus + ?Sized>(bus: &mut B, addr: u32, val: u32) {
    let addr = addr & ADDR_MASK;
    if let Some((base, ram, watch_lo, watch_hi)) = bus.fast_ram() {
        if addr >= base && fast_ram_unwatched(watch_lo, watch_hi, addr, 4) {
            let off = (addr - base) as usize;
            if ram.len() >= 4 && off <= ram.len() - 4 {
                let bytes = val.to_be_bytes();
                ram[off] = bytes[0];
                ram[off + 1] = bytes[1];
                ram[off + 2] = bytes[2];
                ram[off + 3] = bytes[3];
                return;
            }
        }
    }
    write16(bus, addr, (val >> 16) as u16);
    write16(bus, addr.wrapping_add(2), (val & 0xffff) as u16);
}

// --- Zero-cost internal observer hook ---

pub(crate) trait ObsHook {
    fn data_read(&mut self, cpu: &H8sxCpu, addr: u32, width: u8, value: u32);
    fn data_write(&mut self, cpu: &H8sxCpu, addr: u32, width: u8, value: u32);
    fn vector_read(&mut self, cpu: &H8sxCpu, addr: u32, value: u32);
    fn exc_read(&mut self, cpu: &H8sxCpu, addr: u32, width: u8, value: u32);
    fn exc_write(&mut self, cpu: &H8sxCpu, addr: u32, width: u8, value: u32);

    #[cfg(feature = "observer")]
    #[allow(clippy::too_many_arguments)]
    fn edge(
        &mut self,
        cpu: &H8sxCpu,
        kind: ObsEventKind,
        from_pc: u32,
        to_pc: u32,
        value: u32,
        aux: u16,
        boundary_only: bool,
    );
}

pub(crate) struct NoObs;

impl ObsHook for NoObs {
    #[inline(always)]
    fn data_read(&mut self, _cpu: &H8sxCpu, _addr: u32, _width: u8, _value: u32) {}
    #[inline(always)]
    fn data_write(&mut self, _cpu: &H8sxCpu, _addr: u32, _width: u8, _value: u32) {}
    #[inline(always)]
    fn vector_read(&mut self, _cpu: &H8sxCpu, _addr: u32, _value: u32) {}
    #[inline(always)]
    fn exc_read(&mut self, _cpu: &H8sxCpu, _addr: u32, _width: u8, _value: u32) {}
    #[inline(always)]
    fn exc_write(&mut self, _cpu: &H8sxCpu, _addr: u32, _width: u8, _value: u32) {}

    #[cfg(feature = "observer")]
    #[inline(always)]
    fn edge(
        &mut self,
        _cpu: &H8sxCpu,
        _kind: ObsEventKind,
        _from_pc: u32,
        _to_pc: u32,
        _value: u32,
        _aux: u16,
        _boundary_only: bool,
    ) {
    }
}

#[cold]
#[inline(never)]
fn slow_read8<B: H8sxBus + ?Sized>(bus: &mut B, addr: u32) -> u8 {
    bus.read8(addr)
}
#[cold]
#[inline(never)]
fn slow_read16<B: H8sxBus + ?Sized>(bus: &mut B, addr: u32) -> u16 {
    bus.read16(addr)
}
#[cold]
#[inline(never)]
fn slow_read32<B: H8sxBus + ?Sized>(bus: &mut B, addr: u32) -> u32 {
    let hi = u32::from(read16(bus, addr));
    let lo = u32::from(read16(bus, addr.wrapping_add(2)));
    (hi << 16) | lo
}
#[cold]
#[inline(never)]
fn slow_write8_cpu<B: H8sxBus + ?Sized>(cpu: &mut H8sxCpu, bus: &mut B, addr: u32, val: u8) {
    bus.write8_with_cpu(cpu, addr, val);
}
#[cold]
#[inline(never)]
fn slow_write16_cpu<B: H8sxBus + ?Sized>(cpu: &mut H8sxCpu, bus: &mut B, addr: u32, val: u16) {
    bus.write16_with_cpu(cpu, addr, val);
}
#[cold]
#[inline(never)]
fn slow_write32_cpu<B: H8sxBus + ?Sized>(cpu: &mut H8sxCpu, bus: &mut B, addr: u32, val: u32) {
    cpu.write16_cpu(bus, addr, (val >> 16) as u16);
    cpu.write16_cpu(bus, addr.wrapping_add(2), (val & 0xffff) as u16);
}
