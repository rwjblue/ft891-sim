//! Runtime trampolines and bus bridge shared between Cranelift-compiled native
//! code and `ft891_sim_core::c674x`.

use ft891_sim_core::c674x::{
    C674xBus, C674xCpu, C674xCtrlReg, C674xInsn, C674xStatus, CODE_PG_WORDS, L2_HW_COUNT,
};

/// Chunk/SPLOOP return code: keep running in JIT dispatcher (cross-chunk jump,
/// IRQ pending, `SPLOOP` transition, or `cycle >= run_limit`).
pub(crate) const RET_CONTINUE: i32 = 0;
/// Chunk/SPLOOP return code: exit JIT and return `-1` to fall back to interpreter.
pub(crate) const RET_FALLBACK: i32 = 1;
/// Chunk/SPLOOP return code: exit JIT and return `cpu.status as i32` immediately.
pub(crate) const RET_STATUS: i32 = 2;

/// Returns `true` if `cpu` has entered a microarchitectural mode handled by the
/// interpreter (`AMR != 0`, non-RNE FP rounding mode, deferred DP evals,
/// pending control-register writebacks, invalidated JIT, or cacheless CPU).
#[inline]
pub(crate) fn cpu_in_slow_state(cpu: &C674xCpu) -> bool {
    cpu.ctrl[C674xCtrlReg::Amr.idx()] != 0
        || ((cpu.ctrl[C674xCtrlReg::Fadcr.idx()] | cpu.ctrl[C674xCtrlReg::Fmcr.idx()])
            & 0x0600_0600)
            != 0
        || cpu.deferred_count != 0
        || cpu.wb_slow_mask != 0
        || cpu.aot_active == 0
        || cpu.cache.is_none()
}

/// Checks whether a halfword-granularity L2 write `(off, size)` overlaps any
/// compiled code halfword in `code_hw_mask`, invalidating JIT and packet cache
/// when true.
pub(crate) fn check_smc_halfwords(
    cpu: &mut C674xCpu,
    code_hw_mask: &[u64],
    dirty: &mut bool,
    off: u32,
    size: u32,
) {
    if *dirty || size == 0 || code_hw_mask.is_empty() {
        return;
    }
    let hw0 = (off >> 1) as usize;
    let hw1 = ((off.saturating_add(size - 1) >> 1) as usize).min(L2_HW_COUNT - 1);
    for hw in hw0..=hw1 {
        let word_idx = hw >> 6;
        if let Some(&word) = code_hw_mask.get(word_idx) {
            if (word & (1u64 << (hw & 63))) != 0 {
                *dirty = true;
                cpu.aot_active = 0;
                cpu.aot_code_page_mask = [0; CODE_PG_WORDS];
                cpu.cache_invalidate();
                return;
            }
        }
    }
}

/// Internal `C674xBus` wrapper active during a JIT execution call so that BOTH
/// direct JIT store slow-paths AND `Cold32`/`Cold16` interpreter callbacks
/// trigger exact halfword SMC invalidation on the owning [`crate::C674xJit`].
pub(crate) struct JitInternalBus<'a, B: C674xBus + ?Sized> {
    pub inner: &'a mut B,
    pub code_hw_mask: &'a [u64],
    pub dirty: &'a mut bool,
}

impl<B: C674xBus + ?Sized> C674xBus for JitInternalBus<'_, B> {
    #[inline]
    fn l2_ram(&self) -> &[u8] {
        self.inner.l2_ram()
    }

    #[inline]
    fn l2_ram_mut(&mut self) -> &mut [u8] {
        self.inner.l2_ram_mut()
    }

    #[inline]
    fn l2_base(&self) -> u32 {
        self.inner.l2_base()
    }

    #[inline]
    fn mmio_read(&mut self, cpu: &mut C674xCpu, addr: u32, size: u32) -> u64 {
        self.inner.mmio_read(cpu, addr, size)
    }

    #[inline]
    fn mmio_write(&mut self, cpu: &mut C674xCpu, addr: u32, size: u32, val: u64) {
        self.inner.mmio_write(cpu, addr, size, val);
    }

    #[inline]
    fn has_on_l2_write(&self) -> bool {
        self.inner.has_on_l2_write()
    }

    #[inline]
    fn on_l2_write(&mut self, cpu: &mut C674xCpu, addr: u32, size: u32, val: u64) {
        self.inner.on_l2_write(cpu, addr, size, val);
    }

    #[inline]
    fn on_irq_accept(&mut self, cpu: &mut C674xCpu, irq_num: u32) {
        self.inner.on_irq_accept(cpu, irq_num);
    }

    #[inline]
    fn on_irq_return(&mut self, cpu: &mut C674xCpu) {
        self.inner.on_irq_return(cpu);
    }

    #[inline]
    fn on_guard_pc(&mut self, cpu: &mut C674xCpu, pc: u32) {
        self.inner.on_guard_pc(cpu, pc);
    }

    #[inline]
    fn aot_invalidate(&mut self, cpu: &mut C674xCpu) {
        *self.dirty = true;
        cpu.aot_active = 0;
        cpu.aot_code_page_mask = [0; CODE_PG_WORDS];
    }

    #[inline]
    fn aot_check_l2_write(&mut self, cpu: &mut C674xCpu, off: u32, size: u32) {
        check_smc_halfwords(cpu, self.code_hw_mask, self.dirty, off, size);
    }
}

/// Monomorphized bus callback table bridging type-erased `JitInternalBus<B>`
/// pointers across `extern "C"` JIT trampolines.
pub(crate) struct BusVtable {
    pub exec_cold: unsafe fn(*mut (), &mut C674xCpu, bool, &C674xInsn),
    pub handle_ctrl: unsafe fn(*mut (), &mut C674xCpu, u8, &C674xInsn, u32, u8) -> C674xStatus,
    pub mmio_read: unsafe fn(*mut (), &mut C674xCpu, u32, u32) -> u64,
    pub store_cold: unsafe fn(*mut (), &mut C674xCpu, u32, u32, u64),
}

impl BusVtable {
    pub const fn for_bus<B: C674xBus + ?Sized>() -> Self {
        unsafe fn exec_cold_impl<B: C674xBus + ?Sized>(
            bus_ptr: *mut (),
            cpu: &mut C674xCpu,
            is16: bool,
            ci: &C674xInsn,
        ) {
            // SAFETY: `bus_ptr` points to a live `JitInternalBus<B>` for the call duration.
            let bus = unsafe { &mut *bus_ptr.cast::<JitInternalBus<'_, B>>() };
            if is16 {
                cpu.rt_exec_cold16(bus, ci);
            } else {
                cpu.rt_exec_cold32(bus, ci);
            }
        }

        unsafe fn handle_ctrl_impl<B: C674xBus + ?Sized>(
            bus_ptr: *mut (),
            cpu: &mut C674xCpu,
            has_ctrl: u8,
            ci: &C674xInsn,
            next_pc: u32,
            span: u8,
        ) -> C674xStatus {
            // SAFETY: `bus_ptr` points to a live `JitInternalBus<B>` for the call duration.
            let bus = unsafe { &mut *bus_ptr.cast::<JitInternalBus<'_, B>>() };
            cpu.rt_handle_ctrl(bus, has_ctrl, ci, next_pc, span)
        }

        unsafe fn mmio_read_impl<B: C674xBus + ?Sized>(
            bus_ptr: *mut (),
            cpu: &mut C674xCpu,
            addr: u32,
            size: u32,
        ) -> u64 {
            // SAFETY: `bus_ptr` points to a live `JitInternalBus<B>` for the call duration.
            let bus = unsafe { &mut *bus_ptr.cast::<JitInternalBus<'_, B>>() };
            bus.mmio_read(cpu, addr, size)
        }

        unsafe fn store_cold_impl<B: C674xBus + ?Sized>(
            bus_ptr: *mut (),
            cpu: &mut C674xCpu,
            addr: u32,
            size: u32,
            val: u64,
        ) {
            // SAFETY: `bus_ptr` points to a live `JitInternalBus<B>` for the call duration.
            let bus = unsafe { &mut *bus_ptr.cast::<JitInternalBus<'_, B>>() };
            let l2_base = bus.l2_base();
            let l2_len = bus.l2_ram().len() as u32;
            let off = addr.wrapping_sub(l2_base);
            if size <= l2_len && off <= l2_len - size {
                if bus.has_on_l2_write() && l2_write_watched(cpu, addr, size) {
                    bus.on_l2_write(cpu, addr, size, val);
                    if cpu.status != C674xStatus::Ok as u8 {
                        return;
                    }
                }
                cpu.rt_check_l2_write(bus, off, size);
                let l2 = bus.l2_ram_mut();
                let o = off as usize;
                match size {
                    4 => l2[o..o + 4].copy_from_slice(&(val as u32).to_le_bytes()),
                    2 => l2[o..o + 2].copy_from_slice(&(val as u16).to_le_bytes()),
                    1 => l2[o] = val as u8,
                    8 => l2[o..o + 8].copy_from_slice(&val.to_le_bytes()),
                    _ => {}
                }
                return;
            }
            bus.mmio_write(cpu, addr, size, val);
        }

        Self {
            exec_cold: exec_cold_impl::<B>,
            handle_ctrl: handle_ctrl_impl::<B>,
            mmio_read: mmio_read_impl::<B>,
            store_cold: store_cold_impl::<B>,
        }
    }
}

#[inline]
fn l2_write_watched(cpu: &C674xCpu, addr: u32, size: u32) -> bool {
    let has1 = cpu.bus_watch_write_hi > cpu.bus_watch_write_lo;
    let has2 = cpu.bus_watch_write2_hi > cpu.bus_watch_write2_lo;
    if !has1 && !has2 {
        return true;
    }
    let end = u64::from(addr) + u64::from(size);
    if has1 && addr < cpu.bus_watch_write_hi && end > u64::from(cpu.bus_watch_write_lo) {
        return true;
    }
    if has2 && addr < cpu.bus_watch_write2_hi && end > u64::from(cpu.bus_watch_write2_lo) {
        return true;
    }
    false
}

/// Execution context passed as argument 0 (`ctx`) to every Cranelift-compiled
/// chunk and `SPLOOP` function.
#[repr(C)]
pub(crate) struct JitRunCtx {
    pub cpu: *mut C674xCpu,
    pub l2_ptr: *mut u8,
    pub cache_code_page_mask: *const u64,
    pub pc_to_chunk: *const u32,
    pub cold_insns: *const C674xInsn,
    pub cold_len: usize,
    pub bus_ctx: *mut (),
    pub vtable: *const BusVtable,
    pub dirty_ptr: *const bool,
    pub l2_base: u32,
    pub l2_size: u32,
    pub watch1_lo: u32,
    pub watch1_hi: u32,
    pub watch2_lo: u32,
    pub watch2_hi: u32,
}

impl JitRunCtx {
    /// Computes normalized watch ranges so JIT store fast-paths can use two
    /// branchless range comparisons `(addr < hi) & (addr + sz > lo)`.
    pub fn compute_watch_ranges(cpu: &C674xCpu) -> (u32, u32, u32, u32) {
        if cpu.bus_has_on_l2_write == 0 {
            return (0, 0, 0, 0);
        }
        let has1 = cpu.bus_watch_write_hi > cpu.bus_watch_write_lo;
        let has2 = cpu.bus_watch_write2_hi > cpu.bus_watch_write2_lo;
        if !has1 && !has2 {
            // Unfiltered L2 write observer: every L2 store must go to slow path.
            return (0, u32::MAX, 0, 0);
        }
        let (w1lo, w1hi) = if has1 {
            (cpu.bus_watch_write_lo, cpu.bus_watch_write_hi)
        } else {
            (0, 0)
        };
        let (w2lo, w2hi) = if has2 {
            (cpu.bus_watch_write2_lo, cpu.bus_watch_write2_hi)
        } else {
            (0, 0)
        };
        (w1lo, w1hi, w2lo, w2hi)
    }
}

// ---- `extern "C"` Runtime Trampolines called by Cranelift JIT code ----

/// Commits a writeback ring slot with `has_slow != 0` and returns `1` if the
/// CPU entered a slow mode requiring interpreter fallback.
pub(crate) unsafe extern "C" fn jit_rt_commit_wb_slow(ctx: *mut JitRunCtx) -> u32 {
    // SAFETY: `ctx` and `ctx.cpu` are valid for the duration of the JIT call.
    let cpu = unsafe { &mut *(*ctx).cpu };
    cpu.commit_writebacks();
    u32::from(cpu_in_slow_state(cpu))
}

/// Executes a `Cold32` (`is16 == 0`) or `Cold16` (`is16 != 0`) instruction.
/// Returns bit 0 = fault/non-Ok status, bit 1 = slow mode or SMC invalidation.
pub(crate) unsafe extern "C" fn jit_rt_exec_cold(
    ctx: *mut JitRunCtx,
    is16: u32,
    cold_idx: u32,
) -> u32 {
    // SAFETY: All pointers in `JitRunCtx` are valid for the duration of the JIT call.
    unsafe {
        let r = &*ctx;
        let cpu = &mut *r.cpu;
        let idx = cold_idx as usize;
        if idx >= r.cold_len {
            cpu.set_fault(C674xStatus::FaultDecode, cpu.pc);
            return 1;
        }
        let ci = *r.cold_insns.add(idx);
        ((*r.vtable).exec_cold)(r.bus_ctx, cpu, is16 != 0, &ci);
        let mut flags = 0u32;
        if cpu.status != C674xStatus::Ok as u8 {
            flags |= 1;
        }
        if *r.dirty_ptr || cpu_in_slow_state(cpu) {
            flags |= 2;
        }
        flags
    }
}

/// Handles `IDLE` / `SPLOOP*` packet-tail control transitions.
/// Returns `RET_CONTINUE` on `Ok` or `RET_STATUS` on `Idle`/fault.
pub(crate) unsafe extern "C" fn jit_rt_handle_ctrl(
    ctx: *mut JitRunCtx,
    has_ctrl: u32,
    ctrl_cold_idx: u32,
    next_pc: u32,
    span: u32,
) -> i32 {
    // SAFETY: All pointers in `JitRunCtx` are valid for the duration of the JIT call.
    unsafe {
        let r = &*ctx;
        let cpu = &mut *r.cpu;
        let idx = ctrl_cold_idx as usize;
        if idx >= r.cold_len {
            cpu.set_fault(C674xStatus::FaultDecode, cpu.pc);
            return RET_STATUS;
        }
        let ci = *r.cold_insns.add(idx);
        let st =
            ((*r.vtable).handle_ctrl)(r.bus_ctx, cpu, has_ctrl as u8, &ci, next_pc, span as u8);
        if st == C674xStatus::Ok {
            RET_CONTINUE
        } else {
            RET_STATUS
        }
    }
}

/// Performs an MMIO read outside L2 RAM.
pub(crate) unsafe extern "C" fn jit_rt_mmio_read(ctx: *mut JitRunCtx, addr: u32, size: u32) -> u64 {
    // SAFETY: All pointers in `JitRunCtx` are valid for the duration of the JIT call.
    unsafe {
        let r = &*ctx;
        let cpu = &mut *r.cpu;
        ((*r.vtable).mmio_read)(r.bus_ctx, cpu, addr, size)
    }
}

/// Performs a watched/code-page L2 write or an MMIO write.
/// Returns bit 0 = fault/non-Ok status, bit 1 = SMC invalidation or slow mode.
pub(crate) unsafe extern "C" fn jit_rt_store_cold(
    ctx: *mut JitRunCtx,
    addr: u32,
    size: u32,
    val: u64,
) -> u32 {
    // SAFETY: All pointers in `JitRunCtx` are valid for the duration of the JIT call.
    unsafe {
        let r = &*ctx;
        let cpu = &mut *r.cpu;
        ((*r.vtable).store_cold)(r.bus_ctx, cpu, addr, size, val);
        let mut flags = 0u32;
        if cpu.status != C674xStatus::Ok as u8 {
            flags |= 1;
        }
        if *r.dirty_ptr || cpu_in_slow_state(cpu) {
            flags |= 2;
        }
        flags
    }
}

/// Slow path for single-precision FP ops (`ADDSP`, `SUBSP`, `MPYSP`, `MPYSP2DP`, `SPDP`, `INTSP`).
/// Returns `1` if scheduling faulted (`FaultPipeline`), else `0`.
pub(crate) unsafe extern "C" fn jit_rt_fp_slow_sp(
    ctx: *mut JitRunCtx,
    op_kind: u32,
    a: u32,
    b: u32,
    dst: u32,
    aux: u32,
    unit_bit: u32,
) -> u32 {
    // SAFETY: `ctx` and `ctx.cpu` are valid for the duration of the JIT call.
    let cpu = unsafe { &mut *(*ctx).cpu };
    cpu.rt_fp_slow_sp_unit(op_kind as u8, a, b, dst as u8, aux as u8, unit_bit as u8);
    u32::from(cpu.status != C674xStatus::Ok as u8)
}

/// Slow path for `DPSP` double-to-single conversion.
/// Returns `1` if scheduling faulted (`FaultPipeline`), else `0`.
pub(crate) unsafe extern "C" fn jit_rt_fp_slow_dpsp(
    ctx: *mut JitRunCtx,
    raw: u64,
    dst: u32,
    aux: u32,
) -> u32 {
    // SAFETY: `ctx` and `ctx.cpu` are valid for the duration of the JIT call.
    let cpu = unsafe { &mut *(*ctx).cpu };
    cpu.rt_fp_slow_dpsp(raw, dst as u8, aux as u8);
    u32::from(cpu.status != C674xStatus::Ok as u8)
}

/// Records a pipeline overflow or write-port/WAW hazard fault (`FaultPipeline`).
pub(crate) unsafe extern "C" fn jit_rt_pipe_fault(ctx: *mut JitRunCtx, addr: u32) {
    // SAFETY: `ctx` and `ctx.cpu` are valid for the duration of the JIT call.
    let cpu = unsafe { &mut *(*ctx).cpu };
    cpu.set_fault(C674xStatus::FaultPipeline, addr);
    if cpu.status == C674xStatus::FaultPipeline as u8 && cpu.fault_addr == addr {
        cpu.fault_pc = addr;
    }
}
