//! Clean-room `#![no_std]` implementation of the Texas Instruments
//! `TMS320C674x` DSP CPU core for FT-891 DSP firmware simulation.
//!
//! Implements C674x VLIW execute packets, C64x+ 16-bit compact packets (`CPKT`),
//! cycle-accurate `E1..E10` register writeback ring, split DP writebacks and
//! late-read deferral, 5-delay-slot branch queue, `B IRP` / `B NRP`, `DINT` /
//! `RINT`, `MVC` with `CSR.GIE <-> TSR.GIE` mirroring, `SPLOOP` / `SPLOOPD` /
//! `SPLOOPW` loop buffer, `IDLE` deadlock checks, `AMR` circular addressing,
//! IEEE-754 SP/DP floating point, speculative AOT decode helpers, and JIT-ready
//! `#[repr(C)]` struct layouts with zero `unsafe` code.

mod decode;
mod exec;
mod fp;
mod sploop;
#[cfg(test)]
mod tests;
mod types;

pub use types::{
    BR_QUEUE_CAP, C674xActiveLoop, C674xCachedPkt, C674xCpu, C674xCtrlReg, C674xDecodedPkt,
    C674xDeferredEval, C674xInsn, C674xLoopCycle, C674xOp, C674xOpKind, C674xPktCache,
    C674xSploopTpl, C674xStatus, C674xWbSlot, CODE_PG_WORDS, COLD_POOL_CAP, CTRL_BASE,
    DEFERRED_CAP, IF_BNOP, IF_IDLE, IF_LOAD, IF_SPKERNEL, IF_SPKERNELR, IF_SPMASK, IF_STORE,
    L2_HW_COUNT, LOOP_COLD_CAP, LOOP_MAX_CYC, LOOP_MAX_II, LOOP_MAX_OPS, LOOP_STEADY_CAP,
    MAX_GUARD_PCS, OP_COUNT, OP_POOL_CAP, PKT_POOL_CAP, REG_PIPE_ILC, REG_PIPE_RILC,
    SPLOOP_CACHE_CAP, UNIT_D1, UNIT_D2, UNIT_L1, UNIT_L2, UNIT_M1, UNIT_M2, UNIT_S1, UNIT_S2,
    WB_PORT_LD1, WB_PORT_LD2, WB_RING_MASK, WB_RING_SIZE, WB_SLOT_CAP, load_wb_port, reg_a, reg_b,
};

use alloc::boxed::Box;
use decode::{cache_compile_miss, compile_op, fetch_packet_raw};
use exec::{
    accept_interrupt, apply_branch_landings, cache_check_l2_write, check_guard_pc,
    commit_e1_writes, commit_wb_fast, eval_pred, exec_cached_op_range, exec_insn16,
    exec_loop_steady_ops, execute_insn, execute_packet_at_pc, execute_packet_uncached,
    handle_cached_ctrl, run_deferred_evals, schedule_gpr_write, schedule_or_ctrl,
    schedule_write_pair_port,
};
use fp::{fp_addsub_sp, fp_mpysp, fp_mpysp2dp, fp_round_dp_to_sp};
use sploop::{
    active_tpl, compile_sploop_tpl_raw, finish_loop_cycle_tail, launch_sploop, step_loop_cycle,
    step_loop_cycle_slow,
};
use types::C674xPacket;

/// Memory, L2 RAM, peripheral MMIO, and optional AOT/JIT bus interface for [`C674xCpu`].
pub trait C674xBus {
    /// Direct immutable backing slice for fast L2 RAM reads and instruction fetches.
    fn l2_ram(&self) -> &[u8];

    /// Direct mutable backing slice for fast L2 RAM writes.
    fn l2_ram_mut(&mut self) -> &mut [u8];

    /// Base physical address of L2 RAM (e.g., `0x1180_0000` on TMS320C6746).
    fn l2_base(&self) -> u32;

    /// Peripheral / external memory read outside L2 RAM (`size` in `{1, 2, 4, 8}`).
    fn mmio_read(&mut self, cpu: &mut C674xCpu, addr: u32, size: u32) -> u64;

    /// Peripheral / external memory write outside L2 RAM (`size` in `{1, 2, 4, 8}`).
    fn mmio_write(&mut self, cpu: &mut C674xCpu, addr: u32, size: u32, val: u64);

    /// Returns `true` if [`C674xBus::on_l2_write`] should be invoked for watched L2 writes.
    fn has_on_l2_write(&self) -> bool {
        false
    }

    /// Optional L2 RAM write observer invoked BEFORE mutating `l2_ram_mut()`.
    ///
    /// If `on_l2_write` faults `cpu`, the store is aborted without mutating L2 RAM.
    fn on_l2_write(&mut self, _cpu: &mut C674xCpu, _addr: u32, _size: u32, _val: u64) {}

    /// Optional notification invoked after maskable interrupt `irq_num` (`4..=15`) is accepted.
    fn on_irq_accept(&mut self, _cpu: &mut C674xCpu, _irq_num: u32) {}

    /// Optional notification invoked when `B.S2 IRP` executes.
    fn on_irq_return(&mut self, _cpu: &mut C674xCpu) {}

    /// Optional guarded-PC trap callback invoked when `cpu.pc` matches `cpu.guard_pcs`.
    ///
    /// Defaults to failing closed with [`C674xStatus::FaultFlashWrite`].
    fn on_guard_pc(&mut self, cpu: &mut C674xCpu, pc: u32) {
        cpu.set_fault(C674xStatus::FaultFlashWrite, pc);
    }

    /// Optional halfword bitmask of AOT-compiled packet entrypoints in L2 RAM.
    fn aot_pkt_hw_mask(&self) -> Option<&[u64]> {
        None
    }

    /// Optional Tier-3 AOT/JIT execution hook.
    ///
    /// Return `-1` to fall back to the interpreter for one cycle, or a
    /// `C674xStatus as i32` code to return immediately from [`C674xCpu::run_cycles`].
    fn aot_run(&mut self, _cpu: &mut C674xCpu, _cycle_limit: u64) -> i32 {
        -1
    }

    /// Optional notification to invalidate external AOT/JIT compiled code.
    fn aot_invalidate(&mut self, _cpu: &mut C674xCpu) {}

    /// Optional notification when an L2 write hits a page marked in `cpu.aot_code_page_mask`.
    fn aot_check_l2_write(&mut self, _cpu: &mut C674xCpu, _off: u32, _size: u32) {}
}

impl C674xCpu {
    /// Creates a freshly initialized [`C674xCpu`] reset to `l2_base` with no packet cache attached.
    pub fn new(l2_base: u32) -> Self {
        let mut cpu = Self {
            gpr: [0; 64],
            ctrl: [0; 32],
            pipe_ilc: 0,
            pipe_rilc: 0,
            pc: 0,
            cycle: 0,
            active_cycles: 0,
            idle_cycles: 0,
            packets_executed: 0,
            nop_remaining: 0,
            tsc_enabled: 0,
            tsc_high_latch: 0,
            link_addr: 0xffff_ffff,
            link_valid: 0,
            status: C674xStatus::Ok as u8,
            in_idle: 0,
            fault_pc: 0,
            fault_opcode: 0,
            fault_addr: 0,
            gie_enabled_cycle: u64::MAX,
            watch_pc: 0,
            watch_pc_cycle: -1,
            watch_pc_hit: 0,
            stop_on_breakpoint: 0,
            breakpoint_pc: 0,
            guard_pcs: [0; MAX_GUARD_PCS],
            guard_pc_min: 0xffff_ffff,
            guard_pc_max: 0,
            guard_pc_count: 0,
            run_limit: 0,
            wb: [C674xWbSlot::default(); WB_RING_SIZE],
            wb_mask: 0,
            wb_slow_mask: 0,
            total_pending_wb: 0,
            deferred: [C674xDeferredEval::default(); DEFERRED_CAP],
            deferred_count: 0,
            br_cycle: [0; BR_QUEUE_CAP],
            br_target: [0; BR_QUEUE_CAP],
            br_count: 0,
            loop_state: C674xActiveLoop::default(),
            bus_watch_write_lo: 0,
            bus_watch_write_hi: 0,
            bus_watch_write2_lo: 0,
            bus_watch_write2_hi: 0,
            bus_has_on_l2_write: 0,
            aot_code_page_mask: [0; CODE_PG_WORDS],
            aot_active: 0,
            cache: None,
        };
        cpu.reset(l2_base);
        cpu
    }

    /// Resets CPU architectural and pipeline state using `l2_base` as the reset PC and `ISTP`.
    ///
    /// Preserves attached packet cache (invalidating it), watch/breakpoint configuration,
    /// L2 write-watch ranges, and AOT enable flags.
    pub fn reset(&mut self, l2_base: u32) {
        self.gpr = [0; 64];
        self.ctrl = [0; 32];
        self.ctrl[C674xCtrlReg::Csr.idx()] = 0x0000_0100; // EN=1 (little-endian), GIE=0
        self.ctrl[C674xCtrlReg::Ier.idx()] = 1; // Reset bit
        self.ctrl[C674xCtrlReg::Istp.idx()] = l2_base;
        self.ctrl[C674xCtrlReg::Tsr.idx()] = 0; // CXM=0 (Supervisor), GIE=0
        self.pipe_ilc = 0;
        self.pipe_rilc = 0;
        self.pc = l2_base;
        self.cycle = 0;
        self.active_cycles = 0;
        self.idle_cycles = 0;
        self.packets_executed = 0;
        self.nop_remaining = 0;
        self.tsc_enabled = 0;
        self.tsc_high_latch = 0;
        self.link_addr = 0xffff_ffff;
        self.link_valid = 0;
        self.status = C674xStatus::Ok as u8;
        self.in_idle = 0;
        self.fault_pc = 0;
        self.fault_opcode = 0;
        self.fault_addr = 0;
        self.gie_enabled_cycle = u64::MAX;
        self.watch_pc_cycle = -1;
        self.watch_pc_hit = 0;
        self.guard_pc_min = 0xffff_ffff;
        self.guard_pc_max = 0;
        self.guard_pc_count = 0;
        self.run_limit = 0;
        for slot in &mut self.wb {
            slot.count = 0;
            slot.has_slow = 0;
            slot.port_mask = 0;
        }
        self.wb_mask = 0;
        self.wb_slow_mask = 0;
        self.total_pending_wb = 0;
        for de in &mut self.deferred {
            de.active = 0;
        }
        self.deferred_count = 0;
        self.br_count = 0;
        self.loop_state.active = 0;
        self.loop_state.tpl_ptr = 0;
        if let Some(cache) = self.cache.as_mut() {
            cache.invalidate();
        }
    }

    /// Resets CPU state using `bus.l2_base()`, syncs JIT-visible bus flags, and notifies
    /// `bus.aot_invalidate`.
    pub fn reset_with_bus<B: C674xBus + ?Sized>(&mut self, bus: &mut B) {
        self.reset(bus.l2_base());
        self.bus_has_on_l2_write = usize::from(bus.has_on_l2_write());
        bus.aot_invalidate(self);
    }

    /// Attaches a heap-allocated [`C674xPktCache`] and invalidates it.
    pub fn attach_cache(&mut self, mut cache: Box<C674xPktCache>) {
        cache.invalidate();
        self.cache = Some(cache);
    }

    /// Detaches and returns the attached [`C674xPktCache`], if any.
    pub fn detach_cache(&mut self) -> Option<Box<C674xPktCache>> {
        self.cache.take()
    }

    /// Invalidates the attached packet cache, if any.
    pub fn cache_invalidate(&mut self) {
        if let Some(cache) = self.cache.as_mut() {
            cache.invalidate();
        }
    }

    /// Invalidates both any external AOT/JIT cache (via `bus.aot_invalidate`) and
    /// the attached packet cache.
    pub fn cache_invalidate_with_bus<B: C674xBus + ?Sized>(&mut self, bus: &mut B) {
        bus.aot_invalidate(self);
        if let Some(cache) = self.cache.as_mut() {
            cache.invalidate();
        }
    }

    /// Returns the typed execution status [`C674xStatus`].
    #[inline]
    pub const fn status_enum(&self) -> C674xStatus {
        C674xStatus::from_u8(self.status)
    }

    /// Reads a unified register slot (`0..63` GPR, `64..95` ctrl, `96` `pipe_ilc`, `97` `pipe_rilc`).
    pub fn read_reg32(&self, slot: u8) -> u32 {
        if slot < 64 {
            return self.gpr[usize::from(slot)];
        }
        if slot < CTRL_BASE + 32 {
            let c = slot - CTRL_BASE;
            if c == C674xCtrlReg::Pce1 as u8 {
                return self.pc;
            }
            return self.ctrl[usize::from(c)];
        }
        if slot == REG_PIPE_ILC {
            return self.pipe_ilc;
        }
        if slot == REG_PIPE_RILC {
            return self.pipe_rilc;
        }
        0
    }

    /// Writes a unified register slot applying `CSR.GIE <-> TSR.GIE` mirroring and
    /// `ICR`/`ISR`/`ECR` write-only side effects.
    pub fn write_reg32(&mut self, slot: u8, val: u32, mask: u32) {
        if slot < 64 {
            let idx = usize::from(slot);
            self.gpr[idx] = if mask == 0xffff_ffff {
                val
            } else {
                (self.gpr[idx] & !mask) | (val & mask)
            };
            return;
        }
        if slot < CTRL_BASE + 32 {
            let c = slot - CTRL_BASE;
            if c == C674xCtrlReg::Icr as u8 {
                self.ctrl[C674xCtrlReg::Ifr.idx()] &= !(val & 0xfff0);
                return;
            }
            if c == C674xCtrlReg::Isr as u8 {
                self.ctrl[C674xCtrlReg::Ifr.idx()] |= val & 0xfff0;
                return;
            }
            if c == C674xCtrlReg::Ecr as u8 {
                self.ctrl[C674xCtrlReg::Efr.idx()] &= !(val & 0xc000_0003);
                return;
            }
            let c_idx = usize::from(c);
            let updated = if mask == 0xffff_ffff {
                val
            } else {
                (self.ctrl[c_idx] & !mask) | (val & mask)
            };
            self.ctrl[c_idx] = updated;
            if c == C674xCtrlReg::Csr as u8 {
                let tsr_idx = C674xCtrlReg::Tsr.idx();
                self.ctrl[tsr_idx] = (self.ctrl[tsr_idx] & !1) | (updated & 1);
                if (updated & 1) != 0 && self.gie_enabled_cycle == u64::MAX {
                    self.gie_enabled_cycle = self.cycle;
                }
            } else if c == C674xCtrlReg::Tsr as u8 {
                let csr_idx = C674xCtrlReg::Csr.idx();
                self.ctrl[csr_idx] = (self.ctrl[csr_idx] & !1) | (updated & 1);
                if (updated & 1) != 0 && self.gie_enabled_cycle == u64::MAX {
                    self.gie_enabled_cycle = self.cycle;
                }
            }
            return;
        }
        if slot == REG_PIPE_ILC {
            self.pipe_ilc = val;
        } else if slot == REG_PIPE_RILC {
            self.pipe_rilc = val;
        }
    }

    /// Raises maskable CPU interrupt `irq_num` (`4..=15`) in `IFR` and wakes from `IDLE` if unmasked.
    pub fn irq(&mut self, irq_num: u32) {
        if !(4..16).contains(&irq_num) {
            return;
        }
        self.ctrl[C674xCtrlReg::Ifr.idx()] |= 1u32 << irq_num;
        if self.in_idle != 0
            && (self.ctrl[C674xCtrlReg::Ifr.idx()] & self.ctrl[C674xCtrlReg::Ier.idx()] & 0xfff0)
                != 0
        {
            self.in_idle = 0;
            if self.status == C674xStatus::Idle as u8 {
                self.status = C674xStatus::Ok as u8;
            }
        }
    }

    /// Records a fail-closed fault from a bus or peripheral callback (first fault wins).
    pub fn set_fault(&mut self, status: C674xStatus, addr: u32) {
        if self.status == C674xStatus::Ok as u8 || self.status == C674xStatus::Idle as u8 {
            self.status = status as u8;
            self.fault_pc = self.pc;
            self.fault_addr = addr;
        }
    }

    /// Internal helper recording a fault with explicit PC and opcode.
    pub(crate) fn fault_insn(&mut self, status: C674xStatus, pc: u32, opcode: u32, addr: u32) {
        if self.status == C674xStatus::Ok as u8 || self.status == C674xStatus::Idle as u8 {
            self.status = status as u8;
            self.fault_pc = pc;
            self.fault_opcode = opcode;
            self.fault_addr = addr;
        }
    }

    /// Configures optional guarded PC trap addresses (empty slice disables).
    pub fn set_guard_pcs(&mut self, pcs: &[u32]) {
        let count = pcs.len().min(MAX_GUARD_PCS);
        self.guard_pc_count = count as u8;
        if count == 0 {
            self.guard_pc_min = 0xffff_ffff;
            self.guard_pc_max = 0;
            return;
        }
        let mut lo = pcs[0];
        let mut hi = pcs[0];
        for (i, &pc) in pcs[..count].iter().enumerate() {
            self.guard_pcs[i] = pc;
            if pc < lo {
                lo = pc;
            }
            if pc > hi {
                hi = pc;
            }
        }
        self.guard_pc_min = lo;
        self.guard_pc_max = hi;
    }

    /// Commits all writebacks scheduled for `self.cycle`.
    #[inline]
    pub fn commit_writebacks(&mut self) {
        commit_wb_fast(self);
    }

    /// Drains all in-flight pipeline writebacks and deferred DP evaluations (up to 16 cycles).
    pub fn drain_pipeline<B: C674xBus + ?Sized>(&mut self, bus: &mut B) {
        let mut guard = 0u32;
        while (self.total_pending_wb > 0 || self.deferred_count > 0) && guard < 16 {
            self.cycle += 1;
            self.active_cycles += 1;
            self.commit_writebacks();
            run_deferred_evals(self, bus);
            guard += 1;
        }
    }

    /// Executes one CPU cycle.
    pub fn step_cycle<B: C674xBus + ?Sized>(&mut self, bus: &mut B) -> C674xStatus {
        self.bus_has_on_l2_write = usize::from(bus.has_on_l2_write());

        if self.status != C674xStatus::Ok as u8 && self.status != C674xStatus::Idle as u8 {
            return C674xStatus::from_u8(self.status);
        }

        if self.in_idle != 0 {
            if (self.ctrl[C674xCtrlReg::Ifr.idx()] & self.ctrl[C674xCtrlReg::Ier.idx()] & 0xfff0)
                == 0
            {
                self.cycle += 1;
                self.idle_cycles += 1;
                return C674xStatus::Idle;
            }
            self.in_idle = 0;
            self.status = C674xStatus::Ok as u8;
        }

        self.commit_writebacks();
        if self.deferred_count != 0 {
            run_deferred_evals(self, bus);
            if self.status != C674xStatus::Ok as u8 {
                return C674xStatus::from_u8(self.status);
            }
        }

        if self.br_count != 0 {
            apply_branch_landings(self);
        }

        if self.loop_state.active != 0 {
            step_loop_cycle(self, bus);
            if self.status != C674xStatus::Ok as u8 {
                return C674xStatus::from_u8(self.status);
            }
            self.cycle += 1;
            self.active_cycles += 1;
            return C674xStatus::Ok;
        }

        if self.nop_remaining > 0 {
            self.nop_remaining -= 1;
            self.cycle += 1;
            self.active_cycles += 1;
            return C674xStatus::Ok;
        }

        if self.br_count == 0 && (self.ctrl[C674xCtrlReg::Csr.idx()] & 1) != 0 {
            let pending =
                self.ctrl[C674xCtrlReg::Ifr.idx()] & self.ctrl[C674xCtrlReg::Ier.idx()] & 0xfff0;
            if pending != 0 {
                accept_interrupt(self, bus, pending.trailing_zeros());
                return C674xStatus::from_u8(self.status);
            }
        }

        execute_packet_at_pc(self, bus)
    }

    /// Batch-executes cycles until `self.cycle >= self.run_limit` (initialized to
    /// `cycle_limit`, dynamically lowerable by peripherals), `breakpoint_pc` is hit,
    /// `IDLE` halts the core, or a fail-closed fault occurs.
    #[allow(clippy::too_many_lines)]
    pub fn run_cycles<B: C674xBus + ?Sized>(
        &mut self,
        bus: &mut B,
        cycle_limit: u64,
    ) -> C674xStatus {
        let l2_base = bus.l2_base();
        let l2_size = bus.l2_ram().len() as u32;
        let mut e1_reg = [0u8; 32];
        let mut e1_val = [0u32; 32];
        let mut e1_port = [0u16; 32];

        self.bus_has_on_l2_write = usize::from(bus.has_on_l2_write());
        self.run_limit = cycle_limit;

        if self.status != C674xStatus::Ok as u8 && self.status != C674xStatus::Idle as u8 {
            return C674xStatus::from_u8(self.status);
        }

        if self.in_idle != 0 {
            if (self.ctrl[C674xCtrlReg::Ifr.idx()] & self.ctrl[C674xCtrlReg::Ier.idx()] & 0xfff0)
                == 0
            {
                return C674xStatus::Idle;
            }
            self.in_idle = 0;
            self.status = C674xStatus::Ok as u8;
        }

        while self.cycle < self.run_limit {
            if self.aot_active != 0 && self.cache.is_some() {
                let can_aot = if self.loop_state.active != 0 {
                    self.loop_state.steady_ready != 0
                        && self.loop_state.ph == 0
                        && (self.loop_state.t == 0
                            || self.loop_state.t >= i32::from(self.loop_state.dynlen))
                        && self.loop_state.final_iteration == i32::MAX
                        && self.loop_state.initially_zero == 0
                        && self.loop_state.post_body_started == 0
                        && self.br_count == 0
                } else if self.ctrl[C674xCtrlReg::Amr.idx()] != 0
                    || ((self.ctrl[C674xCtrlReg::Fadcr.idx()]
                        | self.ctrl[C674xCtrlReg::Fmcr.idx()])
                        & 0x0600_0600)
                        != 0
                    || self.deferred_count != 0
                    || self.wb_slow_mask != 0
                    || self.br_count != 0
                {
                    false
                } else if self.nop_remaining == 0 {
                    if let Some(mask) = bus.aot_pkt_hw_mask() {
                        let off = self.pc.wrapping_sub(l2_base);
                        if off >= l2_size || (off & 1) != 0 {
                            false
                        } else {
                            let hw = (off >> 1) as usize;
                            mask.get(hw >> 6)
                                .is_some_and(|&w| (w & (1u64 << (hw & 63))) != 0)
                        }
                    } else {
                        true
                    }
                } else {
                    true
                };
                if can_aot {
                    let aot_rc = bus.aot_run(self, self.run_limit);
                    if aot_rc != -1 {
                        return C674xStatus::from_u8(aot_rc as u8);
                    }
                    if self.cycle >= self.run_limit {
                        return C674xStatus::from_u8(self.status);
                    }
                }
            }

            // 1. Commit scheduled register writebacks & deferred DP evaluations
            commit_wb_fast(self);
            if self.deferred_count != 0 {
                run_deferred_evals(self, bus);
                if self.status != C674xStatus::Ok as u8 {
                    return C674xStatus::from_u8(self.status);
                }
            }

            // 2. Apply any branch landing on this cycle
            if self.br_count != 0 {
                apply_branch_landings(self);
            }

            // 3. Active SPLOOP execution path
            if self.loop_state.active != 0 {
                let mut e1_n = 0usize;
                if self.loop_state.steady_ready != 0
                    && self.loop_state.t >= i32::from(self.loop_state.dynlen)
                    && self.loop_state.final_iteration == i32::MAX
                    && self.loop_state.initially_zero == 0
                    && self.loop_state.post_body_started == 0
                {
                    let ph = usize::from(self.loop_state.ph);
                    let cnt = usize::from(active_tpl(self).steady_count[ph]);
                    if cnt > 0 {
                        exec_loop_steady_ops(
                            self,
                            bus,
                            ph,
                            cnt,
                            &mut e1_reg,
                            &mut e1_val,
                            &mut e1_port,
                            &mut e1_n,
                        );
                        if self.status != C674xStatus::Ok as u8 {
                            return C674xStatus::from_u8(self.status);
                        }
                    }
                    finish_loop_cycle_tail(self, &e1_reg, &e1_val, &e1_port, e1_n);
                    if self.status != C674xStatus::Ok as u8 {
                        return C674xStatus::from_u8(self.status);
                    }
                    self.cycle += 1;
                    self.active_cycles += 1;
                    continue;
                }
                step_loop_cycle_slow(self, bus, &mut e1_reg, &mut e1_val, &mut e1_port, &mut e1_n);
                if self.status != C674xStatus::Ok as u8 {
                    return C674xStatus::from_u8(self.status);
                }
                finish_loop_cycle_tail(self, &e1_reg, &e1_val, &e1_port, e1_n);
                if self.status != C674xStatus::Ok as u8 {
                    return C674xStatus::from_u8(self.status);
                }
                self.cycle += 1;
                self.active_cycles += 1;
                continue;
            }

            // 4. Multi-cycle NOP / CALLP / BNOP / PROT stall with O(1) cycle skip
            if self.nop_remaining > 0 {
                let mut skip = u64::from(self.nop_remaining);
                let rem = self.run_limit - self.cycle;
                if skip > rem {
                    skip = rem;
                }

                if skip > 1 && self.wb_mask != 0 {
                    let rot = (self.cycle & 15) as u32;
                    let m = (u32::from(self.wb_mask) >> rot)
                        | ((u32::from(self.wb_mask) << (16 - rot)) & 0xffff);
                    if m != 0 {
                        let dist = u64::from(m.trailing_zeros());
                        if dist < skip {
                            skip = dist;
                        }
                    }
                }
                if skip > 1 && self.br_count != 0 {
                    for k in 0..usize::from(self.br_count) {
                        if self.br_cycle[k] > self.cycle {
                            let dist = self.br_cycle[k] - self.cycle;
                            if dist < skip {
                                skip = dist;
                            }
                        } else {
                            skip = 1;
                        }
                    }
                }
                if skip > 1 && self.deferred_count != 0 {
                    skip = 1;
                }

                self.nop_remaining -= skip as u32;
                self.cycle += skip;
                self.active_cycles += skip;
                continue;
            }

            // 5. Optional breakpoint stop
            if self.stop_on_breakpoint != 0 && self.pc == self.breakpoint_pc {
                return C674xStatus::Ok;
            }

            // 6. Interrupt acceptance at execute-packet boundary
            if self.br_count == 0 && (self.ctrl[C674xCtrlReg::Csr.idx()] & 1) != 0 {
                let pending = self.ctrl[C674xCtrlReg::Ifr.idx()]
                    & self.ctrl[C674xCtrlReg::Ier.idx()]
                    & 0xfff0;
                if pending != 0 {
                    accept_interrupt(self, bus, pending.trailing_zeros());
                    continue;
                }
            }

            // 7. Watchpoint, guarded-PC check & inline cached packet fetch
            if self.watch_pc_hit == 0 && self.watch_pc != 0 && self.pc == self.watch_pc {
                self.watch_pc_hit = 1;
                self.watch_pc_cycle = self.cycle as i64;
            }
            if check_guard_pc(self, bus) {
                return C674xStatus::from_u8(self.status);
            }

            if self.cache.is_some() {
                let off = self.pc.wrapping_sub(l2_base);
                let cp_opt = if off < l2_size && (off & 1) == 0 {
                    let slot =
                        self.cache.as_ref().expect("cache attached").pkt_idx[(off >> 1) as usize];
                    if slot == 0xffff {
                        cache_compile_miss(self, bus, self.pc)
                    } else {
                        Some(self.cache.as_ref().expect("cache attached").pkts[usize::from(slot)])
                    }
                } else {
                    cache_compile_miss(self, bus, self.pc)
                };

                if let Some(cp) = cp_opt {
                    let mut e1_n = 0usize;
                    self.packets_executed += 1;
                    if cp.count > 0 {
                        exec_cached_op_range(
                            self,
                            bus,
                            cp.op_start as usize,
                            usize::from(cp.count),
                            &mut e1_reg,
                            &mut e1_val,
                            &mut e1_port,
                            &mut e1_n,
                        );
                        if self.status != C674xStatus::Ok as u8 {
                            return C674xStatus::from_u8(self.status);
                        }
                    }
                    if cp.has_ctrl != 0 {
                        let cci = self.cache.as_ref().expect("cache attached").cold_insns
                            [usize::from(cp.cold_ctrl_idx)];
                        let ctrl_pred_ok = eval_pred(self, cci.pred_reg, cci.pred_inv, None);
                        if e1_n > 0 {
                            commit_e1_writes(self, &e1_reg, &e1_val, &e1_port, e1_n);
                            if self.status != C674xStatus::Ok as u8 {
                                return C674xStatus::from_u8(self.status);
                            }
                        }
                        let st = handle_cached_ctrl(
                            self,
                            bus,
                            cp.has_ctrl,
                            cci,
                            cp.next_pc,
                            cp.span,
                            ctrl_pred_ok,
                        );
                        if st != C674xStatus::Ok {
                            return st;
                        }
                        continue;
                    }
                    if e1_n > 0 {
                        commit_e1_writes(self, &e1_reg, &e1_val, &e1_port, e1_n);
                        if self.status != C674xStatus::Ok as u8 {
                            return C674xStatus::from_u8(self.status);
                        }
                    }
                    self.pc = cp.next_pc;
                    if cp.span > 1 {
                        self.nop_remaining = u32::from(cp.span) - 1;
                    }
                    self.cycle += 1;
                    self.active_cycles += 1;
                    continue;
                }
                if self.status != C674xStatus::Ok as u8 {
                    return C674xStatus::from_u8(self.status);
                }
            }

            let st = execute_packet_uncached(self, bus);
            if st != C674xStatus::Ok {
                return st;
            }
        }

        C674xStatus::from_u8(self.status)
    }

    // ---- Speculative Decode Helpers for Static AOT / JIT Transpilation ----

    /// Speculatively decodes one execute packet at `pc` into `out` without mutating
    /// CPU execution state or raising faults on invalid code.
    pub fn decode_packet_ops<B: C674xBus + ?Sized>(
        &self,
        bus: &B,
        pc: u32,
        out: &mut C674xDecodedPkt,
    ) -> bool {
        let mut pkt = C674xPacket::default();
        if fetch_packet_raw(bus.l2_ram(), bus.l2_base(), pc, &mut pkt).is_err() {
            return false;
        }
        out.pc = pc;
        out.next_pc = pkt.next_pc;
        out.op_count = 0;
        out.span = pkt.span;
        out.spmask_bits = pkt.spmask_bits;
        out.has_ctrl = u8::from(pkt.idle_idx >= 0) | (u8::from(pkt.sploop_idx >= 0) << 1);
        out.raw_count = pkt.count;

        let mut cold_cnt = 0u32;
        for i in 0..usize::from(pkt.count) {
            let ci = &pkt.insns[i];
            let mut tmp = C674xOp::default();
            out.insn_addrs[i] = ci.addr;
            if !compile_op(ci, &mut tmp, &mut out.cold_insns, &mut cold_cnt, 10) {
                return false;
            }
            if tmp.op != C674xOpKind::Nop as u8 {
                if usize::from(out.op_count) >= 16 {
                    return false;
                }
                out.ops[usize::from(out.op_count)] = tmp;
                out.op_count += 1;
            }
        }
        out.cold_count = cold_cnt as u8;
        if pkt.sploop_idx >= 0 {
            out.ctrl_insn = pkt.insns[pkt.sploop_idx as usize];
        } else if pkt.idle_idx >= 0 {
            out.ctrl_insn = pkt.insns[pkt.idle_idx as usize];
        }
        true
    }

    /// Speculatively decodes an `SPLOOP` / `SPLOOPD` / `SPLOOPW` template starting at
    /// `body_start_pc` without mutating CPU execution state or the live packet cache.
    pub fn decode_sploop_tpl<B: C674xBus + ?Sized>(
        &self,
        bus: &B,
        sl: &C674xInsn,
        body_start_pc: u32,
        tpl: &mut C674xSploopTpl,
    ) -> bool {
        compile_sploop_tpl_raw(bus.l2_ram(), bus.l2_base(), sl, body_start_pc, tpl, None).is_ok()
    }

    // ---- Runtime Helpers for AOT / JIT-Compiled Modules ----

    /// Runtime helper: executes a cold 32-bit instruction descriptor.
    pub fn rt_exec_cold32<B: C674xBus + ?Sized>(&mut self, bus: &mut B, ci: &C674xInsn) {
        execute_insn(self, bus, ci, None, self.cycle);
    }

    /// Runtime helper: executes a cold 16-bit compact instruction descriptor.
    pub fn rt_exec_cold16<B: C674xBus + ?Sized>(&mut self, bus: &mut B, ci: &C674xInsn) {
        exec_insn16(self, bus, ci);
    }

    /// Runtime helper: handles `IDLE` / `SPLOOP*` packet-tail control transitions.
    pub fn rt_handle_ctrl<B: C674xBus + ?Sized>(
        &mut self,
        bus: &mut B,
        has_ctrl: u8,
        ctrl_ci: &C674xInsn,
        next_pc: u32,
        span: u8,
    ) -> C674xStatus {
        if (has_ctrl & 1) != 0 && eval_pred(self, ctrl_ci.pred_reg, ctrl_ci.pred_inv, None) {
            self.drain_pipeline(bus);
            if (self.ctrl[C674xCtrlReg::Csr.idx()] & 1) == 0
                || (self.ctrl[C674xCtrlReg::Ier.idx()] & 0xfff0) == 0
            {
                self.fault_insn(
                    C674xStatus::FaultIdleDeadlock,
                    self.pc,
                    ctrl_ci.raw,
                    self.pc,
                );
                return C674xStatus::from_u8(self.status);
            }
            self.pc = next_pc;
            self.in_idle = 1;
            self.status = C674xStatus::Idle as u8;
            return C674xStatus::Idle;
        }
        if (has_ctrl & 2) != 0
            && (ctrl_ci.loop_kind == 3 || eval_pred(self, ctrl_ci.pred_reg, ctrl_ci.pred_inv, None))
        {
            if !launch_sploop(self, bus, ctrl_ci, next_pc) {
                return C674xStatus::from_u8(self.status);
            }
            self.pc = next_pc;
            self.cycle += 1;
            self.active_cycles += 1;
            return C674xStatus::Ok;
        }
        self.pc = next_pc;
        if span > 1 {
            self.nop_remaining = u32::from(span) - 1;
        }
        self.cycle += 1;
        self.active_cycles += 1;
        C674xStatus::Ok
    }

    /// Runtime helper: accepts maskable interrupt `irq_num` (`4..=15`).
    pub fn rt_accept_irq<B: C674xBus + ?Sized>(&mut self, bus: &mut B, irq_num: u32) {
        accept_interrupt(self, bus, irq_num);
    }

    /// Runtime helper: slow path for single-precision FP ops (`ADDSP`/`SUBSP`/`MPYSP`/`MPYSP2DP`/`SPDP`/`INTSP`).
    pub fn rt_fp_slow_sp(&mut self, op_kind: u8, a: u32, b: u32, dst: u8, aux: u8) {
        let side2 = aux != 0;
        let inferred_unit = match op_kind {
            x if x == C674xOpKind::Mpysp as u8 || x == C674xOpKind::Mpysp2dp as u8 => {
                if side2 {
                    UNIT_M2
                } else {
                    UNIT_M1
                }
            }
            x if x == C674xOpKind::Spdp as u8 => {
                if side2 {
                    UNIT_S2
                } else {
                    UNIT_S1
                }
            }
            x if x == C674xOpKind::Intsp as u8 => {
                if side2 {
                    UNIT_L2
                } else {
                    UNIT_L1
                }
            }
            _ => 0,
        };
        self.rt_fp_slow_sp_unit(op_kind, a, b, dst, aux, inferred_unit);
    }

    /// Runtime helper: slow path for single-precision FP ops with explicit functional-unit write port.
    pub fn rt_fp_slow_sp_unit(
        &mut self,
        op_kind: u8,
        a: u32,
        b: u32,
        dst: u8,
        aux: u8,
        unit_bit: u8,
    ) {
        let port = u16::from(unit_bit);
        let mut fl = 0u32;
        if op_kind == C674xOpKind::Addsp as u8 || op_kind == C674xOpKind::Subsp as u8 {
            let rm = (self.ctrl[C674xCtrlReg::Fadcr.idx()] >> (9 + u32::from(aux))) & 3;
            let r = fp_addsub_sp(
                a,
                b,
                rm,
                op_kind == C674xOpKind::Subsp as u8,
                false,
                &mut fl,
            );
            schedule_gpr_write(self, 4, dst, r, port);
            schedule_or_ctrl(self, 4, C674xCtrlReg::Fadcr, fl << aux);
        } else if op_kind == C674xOpKind::Mpysp as u8 {
            let rm = (self.ctrl[C674xCtrlReg::Fmcr.idx()] >> (9 + u32::from(aux))) & 3;
            let r = fp_mpysp(a, b, rm, &mut fl);
            schedule_gpr_write(self, 4, dst, r, port);
            schedule_or_ctrl(self, 4, C674xCtrlReg::Fmcr, fl << aux);
        } else if op_kind == C674xOpKind::Mpysp2dp as u8 {
            let r = fp_mpysp2dp(a, b, &mut fl);
            schedule_gpr_write(self, 4, dst, r as u32, port);
            schedule_gpr_write(self, 5, dst + 1, (r >> 32) as u32, port);
            schedule_or_ctrl(self, 4, C674xCtrlReg::Fmcr, fl << aux);
        } else if op_kind == C674xOpKind::Spdp as u8 {
            let exp = (b >> 23) & 0xff;
            let frac = b & 0x7f_ffff;
            let sign = b & 0x8000_0000;
            let r = if exp == 255 {
                if frac != 0 {
                    fl = if (frac & 0x40_0000) != 0 { 2 } else { 0x12 };
                    0x7fff_ffff_ffff_ffff
                } else {
                    fl = 0x20;
                    (u64::from(sign) << 32) | 0x7ff0_0000_0000_0000
                }
            } else {
                fl = 0x88;
                u64::from(sign) << 32
            };
            schedule_write_pair_port(self, 1, 2, dst, r, port);
            schedule_or_ctrl(self, 1, C674xCtrlReg::Faucr, fl << aux);
        } else if op_kind == C674xOpKind::Intsp as u8 {
            let rm = (self.ctrl[C674xCtrlReg::Fadcr.idx()] >> (9 + u32::from(aux))) & 3;
            let r = fp_round_dp_to_sp(f64::from(b as i32), rm, &mut fl);
            schedule_gpr_write(self, 4, dst, r, port);
            schedule_or_ctrl(self, 4, C674xCtrlReg::Fadcr, fl << aux);
        }
    }

    /// Runtime helper: slow path for `DPSP` conversion.
    pub fn rt_fp_slow_dpsp(&mut self, raw: u64, dst: u8, aux: u8) {
        let port = u16::from(if aux != 0 { UNIT_L2 } else { UNIT_L1 });
        let exp = ((raw >> 52) & 0x7ff) as u32;
        let frac = raw & 0x000f_ffff_ffff_ffff;
        let rm = (self.ctrl[C674xCtrlReg::Fadcr.idx()] >> (9 + u32::from(aux))) & 3;
        let sign_sp = ((raw >> 32) as u32) & 0x8000_0000;
        let mut fl = 0u32;
        let r = if exp == 2047 {
            if frac != 0 {
                fl = if (frac & 0x0008_0000_0000_0000) != 0 {
                    2
                } else {
                    0x12
                };
                0x7fff_ffff
            } else {
                fl = 0x20;
                sign_sp | 0x7f80_0000
            }
        } else if exp == 0 && frac != 0 {
            fl = 0x88;
            sign_sp
        } else {
            fp_round_dp_to_sp(f64::from_bits(raw), rm, &mut fl)
        };
        schedule_gpr_write(self, 4, dst, r, port);
        schedule_or_ctrl(self, 4, C674xCtrlReg::Fadcr, fl << aux);
    }

    /// Runtime helper: checks whether an L2 write invalidated cached or AOT code pages.
    pub fn rt_check_l2_write<B: C674xBus + ?Sized>(&mut self, bus: &mut B, off: u32, size: u32) {
        cache_check_l2_write(self, bus, off, size);
    }
}
