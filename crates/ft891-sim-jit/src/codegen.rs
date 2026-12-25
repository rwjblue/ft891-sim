//! Cranelift IR lowering for discovered C674x execute-packet chunks and
//! steady-state `SPLOOP` kernels.

use core::mem::{offset_of, size_of};

use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::types::{F32, F64, I8, I16, I32, I64};
use cranelift_codegen::ir::{
    AbiParam, Block, Endianness, FuncRef, InstBuilder, JumpTableData, MemFlags, Signature, Type,
    Value,
};
use cranelift_codegen::isa::CallConv;
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{FuncId, Linkage, Module};

use ft891_sim_core::c674x::{
    BR_QUEUE_CAP, C674xActiveLoop, C674xCpu, C674xCtrlReg, C674xInsn, C674xOp, C674xOpKind,
    C674xWbSlot, WB_SLOT_CAP, load_wb_port,
};

use crate::discover::{ChunkRange, DiscoveredImage, DiscoveredPkt, DiscoveredSploop};
use crate::runtime::{
    JitRunCtx, RET_CONTINUE, RET_FALLBACK, RET_STATUS, jit_rt_commit_wb_slow, jit_rt_exec_cold,
    jit_rt_fp_slow_dpsp, jit_rt_fp_slow_sp, jit_rt_handle_ctrl, jit_rt_mmio_read,
    jit_rt_pipe_fault, jit_rt_store_cold,
};

/// Function pointer type for a compiled execute-packet chunk.
pub(crate) type ChunkFn = unsafe extern "C" fn(*mut JitRunCtx, u32) -> i32;
/// Function pointer type for a compiled steady-state `SPLOOP` kernel.
pub(crate) type SploopFn = unsafe extern "C" fn(*mut JitRunCtx) -> i32;

/// Compiled, immutable Cranelift machine-code bundle for one L2 image.
pub(crate) struct CompiledModule {
    module: Option<JITModule>,
    pub chunk_fns: Vec<ChunkFn>,
    pub sploop_fns: Vec<SploopFn>,
}

// SAFETY: Once `finalize_definitions()` completes, the JIT executable pages are
// read-only and never mutated; function pointers are safe to call across threads
// with distinct `JitRunCtx` instances.
unsafe impl Send for CompiledModule {}
unsafe impl Sync for CompiledModule {}

impl Drop for CompiledModule {
    fn drop(&mut self) {
        if let Some(module) = self.module.take() {
            // SAFETY: No pointers into this `JITModule` outlive `CompiledModule`.
            unsafe {
                module.free_memory();
            }
        }
    }
}

// ---- Compile-time field offsets into `#[repr(C)]` core structs ----

const OFF_CTX_CPU: i32 = offset_of!(JitRunCtx, cpu) as i32;
const OFF_CTX_L2: i32 = offset_of!(JitRunCtx, l2_ptr) as i32;
const OFF_CTX_CACHE_PG: i32 = offset_of!(JitRunCtx, cache_code_page_mask) as i32;
const OFF_CTX_PC_TO_CHUNK: i32 = offset_of!(JitRunCtx, pc_to_chunk) as i32;
const OFF_CTX_L2_BASE: i32 = offset_of!(JitRunCtx, l2_base) as i32;
const OFF_CTX_L2_SIZE: i32 = offset_of!(JitRunCtx, l2_size) as i32;
const OFF_CTX_W1_LO: i32 = offset_of!(JitRunCtx, watch1_lo) as i32;
const OFF_CTX_W1_HI: i32 = offset_of!(JitRunCtx, watch1_hi) as i32;
const OFF_CTX_W2_LO: i32 = offset_of!(JitRunCtx, watch2_lo) as i32;
const OFF_CTX_W2_HI: i32 = offset_of!(JitRunCtx, watch2_hi) as i32;

const OFF_CPU_GPR: i32 = offset_of!(C674xCpu, gpr) as i32;
const OFF_CPU_CTRL: i32 = offset_of!(C674xCpu, ctrl) as i32;
const OFF_CPU_PIPE_ILC: i32 = offset_of!(C674xCpu, pipe_ilc) as i32;
const OFF_CPU_PC: i32 = offset_of!(C674xCpu, pc) as i32;
const OFF_CPU_CYCLE: i32 = offset_of!(C674xCpu, cycle) as i32;
const OFF_CPU_ACTIVE: i32 = offset_of!(C674xCpu, active_cycles) as i32;
const OFF_CPU_PKTS: i32 = offset_of!(C674xCpu, packets_executed) as i32;
const OFF_CPU_NOP: i32 = offset_of!(C674xCpu, nop_remaining) as i32;
const OFF_CPU_RUN_LIMIT: i32 = offset_of!(C674xCpu, run_limit) as i32;
const OFF_CPU_WB: i32 = offset_of!(C674xCpu, wb) as i32;
const OFF_CPU_WB_MASK: i32 = offset_of!(C674xCpu, wb_mask) as i32;
const OFF_CPU_WB_SLOW_MASK: i32 = offset_of!(C674xCpu, wb_slow_mask) as i32;
const OFF_CPU_TOTAL_PENDING_WB: i32 = offset_of!(C674xCpu, total_pending_wb) as i32;
const OFF_CPU_BR_CYCLE: i32 = offset_of!(C674xCpu, br_cycle) as i32;
const OFF_CPU_BR_TARGET: i32 = offset_of!(C674xCpu, br_target) as i32;
const OFF_CPU_BR_COUNT: i32 = offset_of!(C674xCpu, br_count) as i32;
const OFF_CPU_AOT_CODE_PG: i32 = offset_of!(C674xCpu, aot_code_page_mask) as i32;

const SIZEOF_WB_SLOT: i64 = size_of::<C674xWbSlot>() as i64;
const OFF_WB_REG: i32 = offset_of!(C674xWbSlot, reg) as i32;
const OFF_WB_VAL: i32 = offset_of!(C674xWbSlot, val) as i32;
const OFF_WB_MASK: i32 = offset_of!(C674xWbSlot, mask) as i32;
const OFF_WB_COUNT: i32 = offset_of!(C674xWbSlot, count) as i32;
const OFF_WB_HAS_SLOW: i32 = offset_of!(C674xWbSlot, has_slow) as i32;
const OFF_WB_PORT_MASK: i32 = offset_of!(C674xWbSlot, port_mask) as i32;

const OFF_CPU_LOOP: i32 = offset_of!(C674xCpu, loop_state) as i32;
const OFF_LOOP_ACTIVE: i32 = OFF_CPU_LOOP + offset_of!(C674xActiveLoop, active) as i32;
const OFF_LOOP_KIND: i32 = OFF_CPU_LOOP + offset_of!(C674xActiveLoop, kind) as i32;
const OFF_LOOP_PRED_REG: i32 = OFF_CPU_LOOP + offset_of!(C674xActiveLoop, pred_reg) as i32;
const OFF_LOOP_PRED_INV: i32 = OFF_CPU_LOOP + offset_of!(C674xActiveLoop, pred_inv) as i32;
const OFF_LOOP_PH: i32 = OFF_CPU_LOOP + offset_of!(C674xActiveLoop, ph) as i32;
const OFF_LOOP_T: i32 = OFF_CPU_LOOP + offset_of!(C674xActiveLoop, t) as i32;
const OFF_LOOP_ILC: i32 = OFF_CPU_LOOP + offset_of!(C674xActiveLoop, ilc) as i32;
const OFF_LOOP_FINAL_ITER: i32 = OFF_CPU_LOOP + offset_of!(C674xActiveLoop, final_iteration) as i32;
const OFF_LOOP_DRAIN_END: i32 = OFF_CPU_LOOP + offset_of!(C674xActiveLoop, drain_end) as i32;
const OFF_LOOP_FIRST_POST: i32 =
    OFF_CPU_LOOP + offset_of!(C674xActiveLoop, first_post_body_cycle) as i32;
const OFF_LOOP_TPL_PTR: i32 = OFF_CPU_LOOP + offset_of!(C674xActiveLoop, tpl_ptr) as i32;

/// Declared module-level runtime & helper function IDs.
#[derive(Clone, Copy)]
struct RuntimeIds {
    rt_commit_wb_slow: FuncId,
    rt_exec_cold: FuncId,
    rt_handle_ctrl: FuncId,
    rt_mmio_read: FuncId,
    rt_store_cold: FuncId,
    rt_fp_slow_sp: FuncId,
    rt_fp_slow_dpsp: FuncId,
    rt_pipe_fault: FuncId,
    hlp_wb_commit: FuncId,
    hlp_sched_gpr: FuncId,
    hlp_sched_br: FuncId,
    hlp_apply_br: FuncId,
}

/// Imported `FuncRef`s inside the currently compiling function.
#[derive(Clone, Copy)]
struct FuncRefs {
    rt_exec_cold: FuncRef,
    rt_handle_ctrl: FuncRef,
    rt_mmio_read: FuncRef,
    rt_store_cold: FuncRef,
    rt_fp_slow_sp: FuncRef,
    rt_fp_slow_dpsp: FuncRef,
    hlp_wb_commit: FuncRef,
    hlp_sched_gpr: FuncRef,
    hlp_sched_br: FuncRef,
    hlp_apply_br: FuncRef,
}

impl RuntimeIds {
    fn import_into(&self, module: &mut JITModule, fb: &mut FunctionBuilder<'_>) -> FuncRefs {
        FuncRefs {
            rt_exec_cold: module.declare_func_in_func(self.rt_exec_cold, fb.func),
            rt_handle_ctrl: module.declare_func_in_func(self.rt_handle_ctrl, fb.func),
            rt_mmio_read: module.declare_func_in_func(self.rt_mmio_read, fb.func),
            rt_store_cold: module.declare_func_in_func(self.rt_store_cold, fb.func),
            rt_fp_slow_sp: module.declare_func_in_func(self.rt_fp_slow_sp, fb.func),
            rt_fp_slow_dpsp: module.declare_func_in_func(self.rt_fp_slow_dpsp, fb.func),
            hlp_wb_commit: module.declare_func_in_func(self.hlp_wb_commit, fb.func),
            hlp_sched_gpr: module.declare_func_in_func(self.hlp_sched_gpr, fb.func),
            hlp_sched_br: module.declare_func_in_func(self.hlp_sched_br, fb.func),
            hlp_apply_br: module.declare_func_in_func(self.hlp_apply_br, fb.func),
        }
    }
}

/// Buffered single-cycle E1 register write emitted within one execute packet.
struct E1Pending {
    dst: u8,
    val: Value,
    pred: Option<Value>,
    port: u16,
}

/// Per-function Cranelift SSA variable allocation helper.
struct VarAlloc {
    next: u32,
}

impl VarAlloc {
    fn new() -> Self {
        Self { next: 0 }
    }

    fn declare(&mut self, fb: &mut FunctionBuilder<'_>, ty: Type) -> Variable {
        let v = Variable::from_u32(self.next);
        self.next += 1;
        fb.declare_var(v, ty);
        v
    }
}

fn make_sig(cc: CallConv, params: &[Type], returns: &[Type]) -> Signature {
    let mut sig = Signature::new(cc);
    for &p in params {
        sig.params.push(AbiParam::new(p));
    }
    for &r in returns {
        sig.returns.push(AbiParam::new(r));
    }
    sig
}

#[inline]
fn gpr_off(reg: u8) -> i32 {
    OFF_CPU_GPR + i32::from(reg) * 4
}

#[inline]
fn ctrl_off(reg: C674xCtrlReg) -> i32 {
    OFF_CPU_CTRL + (reg.idx() as i32) * 4
}

#[inline]
fn load_gpr(fb: &mut FunctionBuilder<'_>, cpu_ptr: Value, reg: u8) -> Value {
    fb.ins()
        .load(I32, MemFlags::trusted(), cpu_ptr, gpr_off(reg))
}

#[inline]
fn store_gpr(fb: &mut FunctionBuilder<'_>, cpu_ptr: Value, reg: u8, val: Value) {
    fb.ins()
        .store(MemFlags::trusted(), val, cpu_ptr, gpr_off(reg));
}

#[inline]
fn load_ctrl(fb: &mut FunctionBuilder<'_>, cpu_ptr: Value, reg: C674xCtrlReg) -> Value {
    fb.ins()
        .load(I32, MemFlags::trusted(), cpu_ptr, ctrl_off(reg))
}

/// Emits `sp_bad(u)`: `1` iff `u` is subnormal, Inf, or NaN.
fn emit_sp_bad(fb: &mut FunctionBuilder<'_>, u: Value) -> Value {
    let abs = fb.ins().band_imm(u, 0x7fff_ffff);
    let nz = fb.ins().icmp_imm(IntCC::NotEqual, abs, 0);
    let shifted = fb.ins().iadd_imm(abs, -0x0080_0000i64);
    let out_of_range = fb
        .ins()
        .icmp_imm(IntCC::UnsignedGreaterThanOrEqual, shifted, 0x7f00_0000);
    let bad = fb.ins().band(nz, out_of_range);
    fb.ins().uextend(I32, bad)
}

/// Emits `dp_bad(u)`: `1` iff `u` is subnormal, Inf, or NaN.
fn emit_dp_bad(fb: &mut FunctionBuilder<'_>, u: Value) -> Value {
    let mask = fb.ins().iconst(I64, 0x7fff_ffff_ffff_ffffi64);
    let abs = fb.ins().band(u, mask);
    let nz = fb.ins().icmp_imm(IntCC::NotEqual, abs, 0);
    let sub_c = fb.ins().iconst(I64, 0x0010_0000_0000_0000i64);
    let shifted = fb.ins().isub(abs, sub_c);
    let lim = fb.ins().iconst(I64, 0x7fe0_0000_0000_0000i64);
    let out_of_range = fb
        .ins()
        .icmp(IntCC::UnsignedGreaterThanOrEqual, shifted, lim);
    let bad = fb.ins().band(nz, out_of_range);
    fb.ins().uextend(I32, bad)
}

/// Emits `fp_needs_flag(cpu, ctrl_reg, aux)`: returns I8 nonzero iff the INEX
/// flag bit `(0x80 << aux)` is not yet set in `ctrl[ctrl_reg]` OR `wb_slow_mask != 0`.
fn emit_fp_needs_flag(
    fb: &mut FunctionBuilder<'_>,
    cpu_ptr: Value,
    ctrl_reg: C674xCtrlReg,
    aux: u8,
) -> Value {
    let creg = load_ctrl(fb, cpu_ptr, ctrl_reg);
    let flag_bit = i64::from(0x80u32 << aux);
    let masked = fb.ins().band_imm(creg, flag_bit);
    let bit_clear = fb.ins().icmp_imm(IntCC::Equal, masked, 0);
    let slow_mask = fb
        .ins()
        .load(I16, MemFlags::trusted(), cpu_ptr, OFF_CPU_WB_SLOW_MASK);
    let slow_nz = fb.ins().icmp_imm(IntCC::NotEqual, slow_mask, 0);
    fb.ins().bor(bit_clear, slow_nz)
}

// ---- Internal L1i Cranelift Helpers ----

/// Compiles `hlp_wb_commit(ctx, cyc) -> i32`:
/// Commits writeback slot `cyc & 15`. Returns `(slow_exit << 16) | new_wb_mask`.
#[allow(clippy::too_many_lines)]
fn compile_hlp_wb_commit(
    module: &mut JITModule,
    fb_ctx: &mut FunctionBuilderContext,
    ptr_ty: Type,
    ids: &RuntimeIds,
) -> Result<(), String> {
    let cc = module.isa().default_call_conv();
    let mut ctx = module.make_context();
    ctx.func.signature = make_sig(cc, &[ptr_ty, I64], &[I32]);

    let mut fb = FunctionBuilder::new(&mut ctx.func, fb_ctx);
    let mut vars = VarAlloc::new();
    let rt_slow = module.declare_func_in_func(ids.rt_commit_wb_slow, fb.func);

    let entry = fb.create_block();
    fb.append_block_params_for_function_params(entry);
    fb.switch_to_block(entry);
    fb.seal_block(entry);

    let ctx_ptr = fb.block_params(entry)[0];
    let cyc = fb.block_params(entry)[1];
    let cpu_ptr = fb
        .ins()
        .load(ptr_ty, MemFlags::trusted(), ctx_ptr, OFF_CTX_CPU);

    let ridx = fb.ins().band_imm(cyc, 15);
    let slot_off = fb.ins().imul_imm(ridx, SIZEOF_WB_SLOT);
    let wb_base = fb.ins().iadd_imm(cpu_ptr, i64::from(OFF_CPU_WB));
    let slot_ptr = fb.ins().iadd(wb_base, slot_off);

    let has_slow = fb
        .ins()
        .load(I8, MemFlags::trusted(), slot_ptr, OFF_WB_HAS_SLOW);
    let is_slow = fb.ins().icmp_imm(IntCC::NotEqual, has_slow, 0);

    let fast_blk = fb.create_block();
    let slow_blk = fb.create_block();
    fb.ins().brif(is_slow, slow_blk, &[], fast_blk, &[]);

    // Fast path: GPR-only full-mask writebacks
    fb.switch_to_block(fast_blk);
    fb.seal_block(fast_blk);
    let count8 = fb
        .ins()
        .load(I8, MemFlags::trusted(), slot_ptr, OFF_WB_COUNT);
    let count = fb.ins().uextend(I32, count8);
    let v_i = vars.declare(&mut fb, I32);
    let zero32 = fb.ins().iconst(I32, 0);
    fb.def_var(v_i, zero32);

    let loop_hdr = fb.create_block();
    let loop_body = fb.create_block();
    let loop_done = fb.create_block();
    fb.ins().jump(loop_hdr, &[]);

    fb.switch_to_block(loop_hdr);
    let cur_i = fb.use_var(v_i);
    let cond = fb.ins().icmp(IntCC::UnsignedLessThan, cur_i, count);
    fb.ins().brif(cond, loop_body, &[], loop_done, &[]);

    fb.switch_to_block(loop_body);
    fb.seal_block(loop_body);
    let i_ext = fb.ins().uextend(ptr_ty, cur_i);
    let reg_base = fb.ins().iadd_imm(slot_ptr, i64::from(OFF_WB_REG));
    let reg_addr = fb.ins().iadd(reg_base, i_ext);
    let reg8 = fb.ins().load(I8, MemFlags::trusted(), reg_addr, 0);
    let reg_ext = fb.ins().uextend(ptr_ty, reg8);
    let reg_off = fb.ins().ishl_imm(reg_ext, 2);

    let val_base = fb.ins().iadd_imm(slot_ptr, i64::from(OFF_WB_VAL));
    let val_off = fb.ins().ishl_imm(i_ext, 2);
    let val_addr = fb.ins().iadd(val_base, val_off);
    let val32 = fb.ins().load(I32, MemFlags::trusted(), val_addr, 0);

    let gpr_base = fb.ins().iadd_imm(cpu_ptr, i64::from(OFF_CPU_GPR));
    let gpr_addr = fb.ins().iadd(gpr_base, reg_off);
    fb.ins().store(MemFlags::trusted(), val32, gpr_addr, 0);

    let next_i = fb.ins().iadd_imm(cur_i, 1);
    fb.def_var(v_i, next_i);
    fb.ins().jump(loop_hdr, &[]);
    fb.seal_block(loop_hdr);

    fb.switch_to_block(loop_done);
    fb.seal_block(loop_done);
    let zero8 = fb.ins().iconst(I8, 0);
    let zero16 = fb.ins().iconst(I16, 0);
    fb.ins()
        .store(MemFlags::trusted(), zero8, slot_ptr, OFF_WB_COUNT);
    fb.ins()
        .store(MemFlags::trusted(), zero16, slot_ptr, OFF_WB_PORT_MASK);
    let wbm16 = fb
        .ins()
        .load(I16, MemFlags::trusted(), cpu_ptr, OFF_CPU_WB_MASK);
    let wbm32 = fb.ins().uextend(I32, wbm16);
    let one32 = fb.ins().iconst(I32, 1);
    let ridx32 = fb.ins().ireduce(I32, ridx);
    let bit = fb.ins().ishl(one32, ridx32);
    let nbit = fb.ins().bnot(bit);
    let new_wbm32 = fb.ins().band(wbm32, nbit);
    let new_wbm16 = fb.ins().ireduce(I16, new_wbm32);
    fb.ins()
        .store(MemFlags::trusted(), new_wbm16, cpu_ptr, OFF_CPU_WB_MASK);

    let pending = fb
        .ins()
        .load(I32, MemFlags::trusted(), cpu_ptr, OFF_CPU_TOTAL_PENDING_WB);
    let new_pending = fb.ins().isub(pending, count);
    fb.ins().store(
        MemFlags::trusted(),
        new_pending,
        cpu_ptr,
        OFF_CPU_TOTAL_PENDING_WB,
    );
    fb.ins().return_(&[new_wbm32]);

    // Slow path: control register or masked writeback
    fb.switch_to_block(slow_blk);
    fb.seal_block(slow_blk);
    fb.ins()
        .store(MemFlags::trusted(), cyc, cpu_ptr, OFF_CPU_CYCLE);
    let call = fb.ins().call(rt_slow, &[ctx_ptr]);
    let slow_exit = fb.inst_results(call)[0];
    let wbm_after16 = fb
        .ins()
        .load(I16, MemFlags::trusted(), cpu_ptr, OFF_CPU_WB_MASK);
    let wbm_after32 = fb.ins().uextend(I32, wbm_after16);
    let shifted_slow = fb.ins().ishl_imm(slow_exit, 16);
    let packed = fb.ins().bor(wbm_after32, shifted_slow);
    fb.ins().return_(&[packed]);

    fb.finalize();
    module
        .define_function(ids.hlp_wb_commit, &mut ctx)
        .map_err(|e| format!("wb_commit: {e:?}"))?;
    module.clear_context(&mut ctx);
    Ok(())
}

/// Compiles `hlp_sched_gpr(ctx, target_cyc, slot, val, cur_pc, port) -> i32`:
/// Schedules a GPR writeback with functional-unit write-port and same-register WAW
/// hazard detection. Returns `(fault_flag << 16) | new_wb_mask`.
#[allow(clippy::too_many_lines)]
fn compile_hlp_sched_gpr(
    module: &mut JITModule,
    fb_ctx: &mut FunctionBuilderContext,
    ptr_ty: Type,
    ids: &RuntimeIds,
) -> Result<(), String> {
    let cc = module.isa().default_call_conv();
    let mut ctx = module.make_context();
    ctx.func.signature = make_sig(cc, &[ptr_ty, I64, I32, I32, I32, I32], &[I32]);

    let mut fb = FunctionBuilder::new(&mut ctx.func, fb_ctx);
    let mut vars = VarAlloc::new();
    let rt_fault = module.declare_func_in_func(ids.rt_pipe_fault, fb.func);

    let entry = fb.create_block();
    fb.append_block_params_for_function_params(entry);
    fb.switch_to_block(entry);
    fb.seal_block(entry);

    let ctx_ptr = fb.block_params(entry)[0];
    let target_cyc = fb.block_params(entry)[1];
    let slot32 = fb.block_params(entry)[2];
    let val32 = fb.block_params(entry)[3];
    let cur_pc = fb.block_params(entry)[4];
    let port32 = fb.block_params(entry)[5];

    let cpu_ptr = fb
        .ins()
        .load(ptr_ty, MemFlags::trusted(), ctx_ptr, OFF_CTX_CPU);
    let ridx = fb.ins().band_imm(target_cyc, 15);
    let slot_off = fb.ins().imul_imm(ridx, SIZEOF_WB_SLOT);
    let wb_base = fb.ins().iadd_imm(cpu_ptr, i64::from(OFF_CPU_WB));
    let s_ptr = fb.ins().iadd(wb_base, slot_off);

    let cnt8 = fb.ins().load(I8, MemFlags::trusted(), s_ptr, OFF_WB_COUNT);
    let cnt32 = fb.ins().uextend(I32, cnt8);
    let reg_base = fb.ins().iadd_imm(s_ptr, i64::from(OFF_WB_REG));
    let is_empty = fb.ins().icmp_imm(IntCC::Equal, cnt32, 0);

    let check_blk = fb.create_block();
    let fault_blk = fb.create_block();
    let ok_blk = fb.create_block();
    fb.append_block_param(ok_blk, I32);

    let zero32 = fb.ins().iconst(I32, 0);
    fb.ins()
        .brif(is_empty, ok_blk, &[zero32.into()], check_blk, &[]);

    fb.switch_to_block(check_blk);
    fb.seal_block(check_blk);
    let pm16 = fb
        .ins()
        .load(I16, MemFlags::trusted(), s_ptr, OFF_WB_PORT_MASK);
    let pm32 = fb.ins().uextend(I32, pm16);
    let port_hit = fb.ins().band(pm32, port32);
    let port_conflict = fb.ins().icmp_imm(IntCC::NotEqual, port_hit, 0);
    let full = fb
        .ins()
        .icmp_imm(IntCC::UnsignedGreaterThanOrEqual, cnt32, WB_SLOT_CAP as i64);
    let bad_fast = fb.ins().bor(port_conflict, full);

    let scan_hdr = fb.create_block();
    let scan_body = fb.create_block();
    let scan_next = fb.create_block();
    let v_k = vars.declare(&mut fb, I32);
    fb.def_var(v_k, zero32);
    fb.ins().brif(bad_fast, fault_blk, &[], scan_hdr, &[]);

    fb.switch_to_block(scan_hdr);
    let k = fb.use_var(v_k);
    let k_lt = fb.ins().icmp(IntCC::UnsignedLessThan, k, cnt32);
    fb.ins().brif(k_lt, scan_body, &[], ok_blk, &[pm32.into()]);

    fb.switch_to_block(scan_body);
    fb.seal_block(scan_body);
    let k_ext = fb.ins().uextend(ptr_ty, k);
    let k_reg_addr = fb.ins().iadd(reg_base, k_ext);
    let ex8 = fb.ins().load(I8, MemFlags::trusted(), k_reg_addr, 0);
    let ex32 = fb.ins().uextend(I32, ex8);
    let same_reg = fb.ins().icmp(IntCC::Equal, ex32, slot32);
    fb.ins().brif(same_reg, fault_blk, &[], scan_next, &[]);

    fb.switch_to_block(scan_next);
    fb.seal_block(scan_next);
    let next_k = fb.ins().iadd_imm(k, 1);
    fb.def_var(v_k, next_k);
    fb.ins().jump(scan_hdr, &[]);
    fb.seal_block(scan_hdr);

    fb.switch_to_block(fault_blk);
    fb.seal_block(fault_blk);
    fb.ins().call(rt_fault, &[ctx_ptr, cur_pc]);
    let cur_wbm = fb
        .ins()
        .load(I16, MemFlags::trusted(), cpu_ptr, OFF_CPU_WB_MASK);
    let cur_wbm32 = fb.ins().uextend(I32, cur_wbm);
    let fault_ret = fb.ins().bor_imm(cur_wbm32, 1 << 16);
    fb.ins().return_(&[fault_ret]);

    fb.switch_to_block(ok_blk);
    fb.seal_block(ok_blk);
    let cur_pm32 = fb.block_params(ok_blk)[0];
    let new_pm32 = fb.ins().bor(cur_pm32, port32);
    let new_pm16 = fb.ins().ireduce(I16, new_pm32);
    fb.ins()
        .store(MemFlags::trusted(), new_pm16, s_ptr, OFF_WB_PORT_MASK);

    let cnt_ext = fb.ins().uextend(ptr_ty, cnt32);
    let reg_addr = fb.ins().iadd(reg_base, cnt_ext);
    let slot8 = fb.ins().ireduce(I8, slot32);
    fb.ins().store(MemFlags::trusted(), slot8, reg_addr, 0);

    let val_off = fb.ins().ishl_imm(cnt_ext, 2);
    let val_base = fb.ins().iadd_imm(s_ptr, i64::from(OFF_WB_VAL));
    let val_addr = fb.ins().iadd(val_base, val_off);
    fb.ins().store(MemFlags::trusted(), val32, val_addr, 0);

    let has_slow = fb
        .ins()
        .load(I8, MemFlags::trusted(), s_ptr, OFF_WB_HAS_SLOW);
    let is_slow = fb.ins().icmp_imm(IntCC::NotEqual, has_slow, 0);
    let set_mask_blk = fb.create_block();
    let after_mask_blk = fb.create_block();
    fb.ins()
        .brif(is_slow, set_mask_blk, &[], after_mask_blk, &[]);

    fb.switch_to_block(set_mask_blk);
    fb.seal_block(set_mask_blk);
    let mask_base = fb.ins().iadd_imm(s_ptr, i64::from(OFF_WB_MASK));
    let mask_addr = fb.ins().iadd(mask_base, val_off);
    let all_ones = fb.ins().iconst(I32, -1i64);
    fb.ins().store(MemFlags::trusted(), all_ones, mask_addr, 0);
    fb.ins().jump(after_mask_blk, &[]);

    fb.switch_to_block(after_mask_blk);
    fb.seal_block(after_mask_blk);
    let new_cnt = fb.ins().iadd_imm(cnt32, 1);
    let new_cnt8 = fb.ins().ireduce(I8, new_cnt);
    fb.ins()
        .store(MemFlags::trusted(), new_cnt8, s_ptr, OFF_WB_COUNT);

    let wbm16 = fb
        .ins()
        .load(I16, MemFlags::trusted(), cpu_ptr, OFF_CPU_WB_MASK);
    let wbm32 = fb.ins().uextend(I32, wbm16);
    let one32 = fb.ins().iconst(I32, 1);
    let ridx32 = fb.ins().ireduce(I32, ridx);
    let bit = fb.ins().ishl(one32, ridx32);
    let new_wbm32 = fb.ins().bor(wbm32, bit);
    let new_wbm16 = fb.ins().ireduce(I16, new_wbm32);
    fb.ins()
        .store(MemFlags::trusted(), new_wbm16, cpu_ptr, OFF_CPU_WB_MASK);

    let pending = fb
        .ins()
        .load(I32, MemFlags::trusted(), cpu_ptr, OFF_CPU_TOTAL_PENDING_WB);
    let new_pending = fb.ins().iadd_imm(pending, 1);
    fb.ins().store(
        MemFlags::trusted(),
        new_pending,
        cpu_ptr,
        OFF_CPU_TOTAL_PENDING_WB,
    );
    fb.ins().return_(&[new_wbm32]);

    fb.finalize();
    module
        .define_function(ids.hlp_sched_gpr, &mut ctx)
        .map_err(|e| format!("sched_gpr: {e:?}"))?;
    module.clear_context(&mut ctx);
    Ok(())
}

/// Compiles `hlp_sched_br(ctx, target_cyc, target_pc) -> i32` (new `br_count`).
fn compile_hlp_sched_br(
    module: &mut JITModule,
    fb_ctx: &mut FunctionBuilderContext,
    ptr_ty: Type,
    ids: &RuntimeIds,
) -> Result<(), String> {
    let cc = module.isa().default_call_conv();
    let mut ctx = module.make_context();
    ctx.func.signature = make_sig(cc, &[ptr_ty, I64, I32], &[I32]);

    let mut fb = FunctionBuilder::new(&mut ctx.func, fb_ctx);
    let rt_fault = module.declare_func_in_func(ids.rt_pipe_fault, fb.func);

    let entry = fb.create_block();
    fb.append_block_params_for_function_params(entry);
    fb.switch_to_block(entry);
    fb.seal_block(entry);

    let ctx_ptr = fb.block_params(entry)[0];
    let target_cyc = fb.block_params(entry)[1];
    let target_pc = fb.block_params(entry)[2];
    let cpu_ptr = fb
        .ins()
        .load(ptr_ty, MemFlags::trusted(), ctx_ptr, OFF_CTX_CPU);

    let cnt8 = fb
        .ins()
        .load(I8, MemFlags::trusted(), cpu_ptr, OFF_CPU_BR_COUNT);
    let cnt32 = fb.ins().uextend(I32, cnt8);
    let full = fb.ins().icmp_imm(
        IntCC::UnsignedGreaterThanOrEqual,
        cnt32,
        BR_QUEUE_CAP as i64,
    );

    let fault_blk = fb.create_block();
    let ok_blk = fb.create_block();
    fb.ins().brif(full, fault_blk, &[], ok_blk, &[]);

    fb.switch_to_block(fault_blk);
    fb.seal_block(fault_blk);
    fb.ins().call(rt_fault, &[ctx_ptr, target_pc]);
    fb.ins().return_(&[cnt32]);

    fb.switch_to_block(ok_blk);
    fb.seal_block(ok_blk);
    let cnt_ext = fb.ins().uextend(ptr_ty, cnt32);
    let cyc_off = fb.ins().ishl_imm(cnt_ext, 3);
    let cyc_base = fb.ins().iadd_imm(cpu_ptr, i64::from(OFF_CPU_BR_CYCLE));
    let cyc_addr = fb.ins().iadd(cyc_base, cyc_off);
    fb.ins().store(MemFlags::trusted(), target_cyc, cyc_addr, 0);

    let tgt_off = fb.ins().ishl_imm(cnt_ext, 2);
    let tgt_base = fb.ins().iadd_imm(cpu_ptr, i64::from(OFF_CPU_BR_TARGET));
    let tgt_addr = fb.ins().iadd(tgt_base, tgt_off);
    fb.ins().store(MemFlags::trusted(), target_pc, tgt_addr, 0);

    let new_cnt = fb.ins().iadd_imm(cnt32, 1);
    let new_cnt8 = fb.ins().ireduce(I8, new_cnt);
    fb.ins()
        .store(MemFlags::trusted(), new_cnt8, cpu_ptr, OFF_CPU_BR_COUNT);
    fb.ins().return_(&[new_cnt]);

    fb.finalize();
    module
        .define_function(ids.hlp_sched_br, &mut ctx)
        .map_err(|e| format!("sched_br: {e:?}"))?;
    module.clear_context(&mut ctx);
    Ok(())
}

/// Compiles `hlp_apply_br(ctx, cyc) -> i64`:
/// Matches `apply_branch_landings(cpu)`. Returns `(landed_flag << 32) | landed_pc`.
fn compile_hlp_apply_br(
    module: &mut JITModule,
    fb_ctx: &mut FunctionBuilderContext,
    ptr_ty: Type,
    ids: &RuntimeIds,
) -> Result<(), String> {
    let cc = module.isa().default_call_conv();
    let mut ctx = module.make_context();
    ctx.func.signature = make_sig(cc, &[ptr_ty, I64], &[I64]);

    let mut fb = FunctionBuilder::new(&mut ctx.func, fb_ctx);
    let mut vars = VarAlloc::new();

    let entry = fb.create_block();
    fb.append_block_params_for_function_params(entry);
    fb.switch_to_block(entry);
    fb.seal_block(entry);

    let ctx_ptr = fb.block_params(entry)[0];
    let cyc = fb.block_params(entry)[1];
    let cpu_ptr = fb
        .ins()
        .load(ptr_ty, MemFlags::trusted(), ctx_ptr, OFF_CTX_CPU);

    let cnt8 = fb
        .ins()
        .load(I8, MemFlags::trusted(), cpu_ptr, OFF_CPU_BR_COUNT);
    let v_cnt = vars.declare(&mut fb, I32);
    let v_k = vars.declare(&mut fb, I32);
    let v_landed = vars.declare(&mut fb, I32);
    let v_pc = vars.declare(&mut fb, I32);

    let cnt32 = fb.ins().uextend(I32, cnt8);
    let zero32 = fb.ins().iconst(I32, 0);
    fb.def_var(v_cnt, cnt32);
    fb.def_var(v_k, zero32);
    fb.def_var(v_landed, zero32);
    fb.def_var(v_pc, zero32);

    let cyc_base = fb.ins().iadd_imm(cpu_ptr, i64::from(OFF_CPU_BR_CYCLE));
    let tgt_base = fb.ins().iadd_imm(cpu_ptr, i64::from(OFF_CPU_BR_TARGET));

    let hdr = fb.create_block();
    let body = fb.create_block();
    let match_blk = fb.create_block();
    let nomatch_blk = fb.create_block();
    let done = fb.create_block();
    fb.ins().jump(hdr, &[]);

    fb.switch_to_block(hdr);
    let k = fb.use_var(v_k);
    let cnt = fb.use_var(v_cnt);
    let cond = fb.ins().icmp(IntCC::UnsignedLessThan, k, cnt);
    fb.ins().brif(cond, body, &[], done, &[]);

    fb.switch_to_block(body);
    fb.seal_block(body);
    let k_ext = fb.ins().uextend(ptr_ty, k);
    let k_cyc_off = fb.ins().ishl_imm(k_ext, 3);
    let k_cyc_addr = fb.ins().iadd(cyc_base, k_cyc_off);
    let bcyc = fb.ins().load(I64, MemFlags::trusted(), k_cyc_addr, 0);
    let eq = fb.ins().icmp(IntCC::Equal, bcyc, cyc);
    fb.ins().brif(eq, match_blk, &[], nomatch_blk, &[]);

    fb.switch_to_block(match_blk);
    fb.seal_block(match_blk);
    let k_tgt_off = fb.ins().ishl_imm(k_ext, 2);
    let k_tgt_addr = fb.ins().iadd(tgt_base, k_tgt_off);
    let btgt = fb.ins().load(I32, MemFlags::trusted(), k_tgt_addr, 0);
    fb.ins()
        .store(MemFlags::trusted(), btgt, cpu_ptr, OFF_CPU_PC);
    fb.ins()
        .store(MemFlags::trusted(), zero32, cpu_ptr, OFF_CPU_NOP);
    let one32 = fb.ins().iconst(I32, 1);
    fb.def_var(v_landed, one32);
    fb.def_var(v_pc, btgt);

    let last = fb.ins().iadd_imm(cnt, -1);
    fb.def_var(v_cnt, last);
    let last8 = fb.ins().ireduce(I8, last);
    fb.ins()
        .store(MemFlags::trusted(), last8, cpu_ptr, OFF_CPU_BR_COUNT);

    let last_ext = fb.ins().uextend(ptr_ty, last);
    let last_cyc_off = fb.ins().ishl_imm(last_ext, 3);
    let last_cyc_addr = fb.ins().iadd(cyc_base, last_cyc_off);
    let last_cyc = fb.ins().load(I64, MemFlags::trusted(), last_cyc_addr, 0);
    fb.ins().store(MemFlags::trusted(), last_cyc, k_cyc_addr, 0);

    let last_tgt_off = fb.ins().ishl_imm(last_ext, 2);
    let last_tgt_addr = fb.ins().iadd(tgt_base, last_tgt_off);
    let last_tgt = fb.ins().load(I32, MemFlags::trusted(), last_tgt_addr, 0);
    fb.ins().store(MemFlags::trusted(), last_tgt, k_tgt_addr, 0);
    fb.ins().jump(hdr, &[]);

    fb.switch_to_block(nomatch_blk);
    fb.seal_block(nomatch_blk);
    let next_k = fb.ins().iadd_imm(k, 1);
    fb.def_var(v_k, next_k);
    fb.ins().jump(hdr, &[]);
    fb.seal_block(hdr);

    fb.switch_to_block(done);
    fb.seal_block(done);
    let landed_v = fb.use_var(v_landed);
    let landed64 = fb.ins().uextend(I64, landed_v);
    let landed_hi = fb.ins().ishl_imm(landed64, 32);
    let pc_v = fb.use_var(v_pc);
    let pc64 = fb.ins().uextend(I64, pc_v);
    let ret = fb.ins().bor(landed_hi, pc64);
    fb.ins().return_(&[ret]);

    fb.finalize();
    module
        .define_function(ids.hlp_apply_br, &mut ctx)
        .map_err(|e| format!("apply_br: {e:?}"))?;
    module.clear_context(&mut ctx);
    Ok(())
}

// ---- Shared IR Lowering for Packet & SPLOOP Operations ----

struct EmitEnv {
    ptr_ty: Type,
    ctx_ptr: Value,
    cpu_ptr: Value,
    l2_ptr: Value,
    refs: FuncRefs,
    v_cyc: Variable,
    v_active: Variable,
    v_pkts: Option<Variable>,
    v_limit: Variable,
    v_wbm: Variable,
    v_brc: Option<Variable>,
}

impl EmitEnv {
    fn sync_to_cpu(&self, fb: &mut FunctionBuilder<'_>, pc_val: Option<Value>) {
        let cyc = fb.use_var(self.v_cyc);
        let active = fb.use_var(self.v_active);
        fb.ins()
            .store(MemFlags::trusted(), cyc, self.cpu_ptr, OFF_CPU_CYCLE);
        fb.ins()
            .store(MemFlags::trusted(), active, self.cpu_ptr, OFF_CPU_ACTIVE);
        if let Some(v_pkts) = self.v_pkts {
            let pkts = fb.use_var(v_pkts);
            fb.ins()
                .store(MemFlags::trusted(), pkts, self.cpu_ptr, OFF_CPU_PKTS);
        }
        if let Some(pc) = pc_val {
            fb.ins()
                .store(MemFlags::trusted(), pc, self.cpu_ptr, OFF_CPU_PC);
        }
    }

    fn reload_after_rt(&self, fb: &mut FunctionBuilder<'_>) {
        let lim = fb
            .ins()
            .load(I64, MemFlags::trusted(), self.cpu_ptr, OFF_CPU_RUN_LIMIT);
        fb.def_var(self.v_limit, lim);
        let wbm16 = fb
            .ins()
            .load(I16, MemFlags::trusted(), self.cpu_ptr, OFF_CPU_WB_MASK);
        let wbm32 = fb.ins().uextend(I32, wbm16);
        fb.def_var(self.v_wbm, wbm32);
        if let Some(v_brc) = self.v_brc {
            let brc8 = fb
                .ins()
                .load(I8, MemFlags::trusted(), self.cpu_ptr, OFF_CPU_BR_COUNT);
            let brc32 = fb.ins().uextend(I32, brc8);
            fb.def_var(v_brc, brc32);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_sched_gpr(
        &self,
        fb: &mut FunctionBuilder<'_>,
        delta: i64,
        slot: u8,
        val: Value,
        cur_pc: u32,
        port: u16,
        on_fault_exit: Block,
    ) {
        let cur_cyc = fb.use_var(self.v_cyc);
        let target_cyc = fb.ins().iadd_imm(cur_cyc, delta);
        let slot_v = fb.ins().iconst(I32, i64::from(slot));
        let pc_v = fb.ins().iconst(I32, i64::from(cur_pc));
        let port_v = fb.ins().iconst(I32, i64::from(port));
        let call = fb.ins().call(
            self.refs.hlp_sched_gpr,
            &[self.ctx_ptr, target_cyc, slot_v, val, pc_v, port_v],
        );
        let packed = fb.inst_results(call)[0];
        let new_wbm = fb.ins().band_imm(packed, 0xffff);
        fb.def_var(self.v_wbm, new_wbm);
        let fault_flag = fb.ins().ushr_imm(packed, 16);
        let is_fault = fb.ins().icmp_imm(IntCC::NotEqual, fault_flag, 0);
        let cont_blk = fb.create_block();
        fb.ins().brif(is_fault, on_fault_exit, &[], cont_blk, &[]);
        fb.switch_to_block(cont_blk);
        fb.seal_block(cont_blk);
    }

    fn emit_flush_e1_to_ring(
        &self,
        fb: &mut FunctionBuilder<'_>,
        e1: &[E1Pending],
        cur_pc: u32,
        on_fault_exit: Block,
    ) {
        for ent in e1 {
            if let Some(pred) = ent.pred {
                let then_blk = fb.create_block();
                let merge_blk = fb.create_block();
                fb.ins().brif(pred, then_blk, &[], merge_blk, &[]);
                fb.switch_to_block(then_blk);
                fb.seal_block(then_blk);
                self.emit_sched_gpr(fb, 1, ent.dst, ent.val, cur_pc, ent.port, on_fault_exit);
                fb.ins().jump(merge_blk, &[]);
                fb.switch_to_block(merge_blk);
                fb.seal_block(merge_blk);
            } else {
                self.emit_sched_gpr(fb, 1, ent.dst, ent.val, cur_pc, ent.port, on_fault_exit);
            }
        }
    }

    fn emit_commit_e1(
        &self,
        fb: &mut FunctionBuilder<'_>,
        e1: &[E1Pending],
        cur_pc: u32,
        on_fault_exit: Block,
    ) {
        if e1.is_empty() {
            return;
        }
        let mut possible_intra_conflict = false;
        for i in 0..e1.len() {
            for j in (i + 1)..e1.len() {
                if e1[i].dst == e1[j].dst || (e1[i].port != 0 && e1[i].port == e1[j].port) {
                    possible_intra_conflict = true;
                    break;
                }
            }
            if possible_intra_conflict {
                break;
            }
        }
        if possible_intra_conflict {
            self.emit_flush_e1_to_ring(fb, e1, cur_pc, on_fault_exit);
            return;
        }

        let cur_cyc = fb.use_var(self.v_cyc);
        let next_cyc = fb.ins().iadd_imm(cur_cyc, 1);
        let next_slot64 = fb.ins().band_imm(next_cyc, 15);
        let next_slot = fb.ins().ireduce(I32, next_slot64);
        let one32 = fb.ins().iconst(I32, 1);
        let bit = fb.ins().ishl(one32, next_slot);
        let cur_wbm = fb.use_var(self.v_wbm);
        let occupied = fb.ins().band(cur_wbm, bit);
        let is_empty = fb.ins().icmp_imm(IntCC::Equal, occupied, 0);

        let fast_blk = fb.create_block();
        let slow_blk = fb.create_block();
        let done_blk = fb.create_block();
        fb.ins().brif(is_empty, fast_blk, &[], slow_blk, &[]);

        fb.switch_to_block(fast_blk);
        fb.seal_block(fast_blk);
        for ent in e1 {
            if let Some(pred) = ent.pred {
                let then_blk = fb.create_block();
                let merge_blk = fb.create_block();
                fb.ins().brif(pred, then_blk, &[], merge_blk, &[]);
                fb.switch_to_block(then_blk);
                fb.seal_block(then_blk);
                store_gpr(fb, self.cpu_ptr, ent.dst, ent.val);
                fb.ins().jump(merge_blk, &[]);
                fb.switch_to_block(merge_blk);
                fb.seal_block(merge_blk);
            } else {
                store_gpr(fb, self.cpu_ptr, ent.dst, ent.val);
            }
        }
        fb.ins().jump(done_blk, &[]);

        fb.switch_to_block(slow_blk);
        fb.seal_block(slow_blk);
        self.emit_flush_e1_to_ring(fb, e1, cur_pc, on_fault_exit);
        fb.ins().jump(done_blk, &[]);

        fb.switch_to_block(done_blk);
        fb.seal_block(done_blk);
    }

    /// Emits inline `wb_mask` check and calls `hlp_wb_commit` if slot `cyc & 15` is non-empty.
    /// Branches to `on_slow_exit` if `jit_rt_commit_wb_slow` reports slow mode entered.
    fn emit_commit_wb_step(&self, fb: &mut FunctionBuilder<'_>, on_slow_exit: Block) {
        let cyc = fb.use_var(self.v_cyc);
        let ri64 = fb.ins().band_imm(cyc, 15);
        let ri = fb.ins().ireduce(I32, ri64);
        let one32 = fb.ins().iconst(I32, 1);
        let bit = fb.ins().ishl(one32, ri);
        let cur_wbm = fb.use_var(self.v_wbm);
        let hit = fb.ins().band(cur_wbm, bit);
        let nz = fb.ins().icmp_imm(IntCC::NotEqual, hit, 0);

        let commit_blk = fb.create_block();
        let after_blk = fb.create_block();
        fb.ins().brif(nz, commit_blk, &[], after_blk, &[]);

        fb.switch_to_block(commit_blk);
        fb.seal_block(commit_blk);
        let call = fb.ins().call(self.refs.hlp_wb_commit, &[self.ctx_ptr, cyc]);
        let packed = fb.inst_results(call)[0];
        let new_wbm = fb.ins().band_imm(packed, 0xffff);
        fb.def_var(self.v_wbm, new_wbm);
        let slow_flag = fb.ins().ushr_imm(packed, 16);
        let is_slow = fb.ins().icmp_imm(IntCC::NotEqual, slow_flag, 0);
        fb.ins().brif(is_slow, on_slow_exit, &[], after_blk, &[]);

        fb.switch_to_block(after_blk);
        fb.seal_block(after_blk);
    }
}

/// Lowers one E1 ALU/shift/bitfield/compare op into a 32-bit SSA value.
#[allow(clippy::too_many_lines)]
fn emit_e1_alu(fb: &mut FunctionBuilder<'_>, cpu_ptr: Value, op: &C674xOp) -> Value {
    match op.op {
        x if x == C674xOpKind::Mv as u8 => load_gpr(fb, cpu_ptr, op.src2),
        x if x == C674xOpKind::Mvk as u8 => fb.ins().iconst(I32, i64::from(op.imm)),
        x if x == C674xOpKind::Mvkh as u8 => {
            let cur = load_gpr(fb, cpu_ptr, op.dst);
            let lo = fb.ins().band_imm(cur, 0xffff);
            fb.ins().bor_imm(lo, i64::from(op.imm))
        }
        x if x == C674xOpKind::AddRr as u8 => {
            let a = load_gpr(fb, cpu_ptr, op.src1);
            let b = load_gpr(fb, cpu_ptr, op.src2);
            fb.ins().iadd(a, b)
        }
        x if x == C674xOpKind::AddRi as u8 => {
            let b = load_gpr(fb, cpu_ptr, op.src2);
            let imm = fb.ins().iconst(I32, i64::from(op.imm));
            fb.ins().iadd(b, imm)
        }
        x if x == C674xOpKind::SubRr as u8 => {
            let a = load_gpr(fb, cpu_ptr, op.src1);
            let b = load_gpr(fb, cpu_ptr, op.src2);
            fb.ins().isub(a, b)
        }
        x if x == C674xOpKind::SubIr as u8 => {
            let imm = fb.ins().iconst(I32, i64::from(op.imm));
            let b = load_gpr(fb, cpu_ptr, op.src2);
            fb.ins().isub(imm, b)
        }
        x if x == C674xOpKind::AndRr as u8 => {
            let a = load_gpr(fb, cpu_ptr, op.src1);
            let b = load_gpr(fb, cpu_ptr, op.src2);
            fb.ins().band(a, b)
        }
        x if x == C674xOpKind::AndRi as u8 => {
            let b = load_gpr(fb, cpu_ptr, op.src2);
            let imm = fb.ins().iconst(I32, i64::from(op.imm));
            fb.ins().band(b, imm)
        }
        x if x == C674xOpKind::AndnRr as u8 => {
            let a = load_gpr(fb, cpu_ptr, op.src1);
            let b = load_gpr(fb, cpu_ptr, op.src2);
            let nb = fb.ins().bnot(b);
            fb.ins().band(a, nb)
        }
        x if x == C674xOpKind::OrRr as u8 => {
            let a = load_gpr(fb, cpu_ptr, op.src1);
            let b = load_gpr(fb, cpu_ptr, op.src2);
            fb.ins().bor(a, b)
        }
        x if x == C674xOpKind::OrRi as u8 => {
            let b = load_gpr(fb, cpu_ptr, op.src2);
            let imm = fb.ins().iconst(I32, i64::from(op.imm));
            fb.ins().bor(b, imm)
        }
        x if x == C674xOpKind::XorRr as u8 => {
            let a = load_gpr(fb, cpu_ptr, op.src1);
            let b = load_gpr(fb, cpu_ptr, op.src2);
            fb.ins().bxor(a, b)
        }
        x if x == C674xOpKind::XorRi as u8 => {
            let b = load_gpr(fb, cpu_ptr, op.src2);
            let imm = fb.ins().iconst(I32, i64::from(op.imm));
            fb.ins().bxor(b, imm)
        }
        x if x == C674xOpKind::ShlRi as u8 => {
            let b = load_gpr(fb, cpu_ptr, op.src2);
            fb.ins().ishl_imm(b, i64::from(op.imm & 31))
        }
        x if x == C674xOpKind::ShlRr as u8 => {
            let s1 = load_gpr(fb, cpu_ptr, op.src1);
            let c = fb.ins().band_imm(s1, 63);
            let v = load_gpr(fb, cpu_ptr, op.src2);
            let ge32 = fb.ins().icmp_imm(IntCC::UnsignedGreaterThanOrEqual, c, 32);
            let sh = fb.ins().ishl(v, c);
            let zero = fb.ins().iconst(I32, 0);
            fb.ins().select(ge32, zero, sh)
        }
        x if x == C674xOpKind::ShrRi as u8 => {
            let b = load_gpr(fb, cpu_ptr, op.src2);
            fb.ins().sshr_imm(b, i64::from(op.imm & 31))
        }
        x if x == C674xOpKind::ShrRr as u8 => {
            let s1 = load_gpr(fb, cpu_ptr, op.src1);
            let c = fb.ins().band_imm(s1, 63);
            let v = load_gpr(fb, cpu_ptr, op.src2);
            let ge32 = fb.ins().icmp_imm(IntCC::UnsignedGreaterThanOrEqual, c, 32);
            let sign = fb.ins().sshr_imm(v, 31);
            let sh = fb.ins().sshr(v, c);
            fb.ins().select(ge32, sign, sh)
        }
        x if x == C674xOpKind::ShruRi as u8 => {
            let b = load_gpr(fb, cpu_ptr, op.src2);
            fb.ins().ushr_imm(b, i64::from(op.imm & 31))
        }
        x if x == C674xOpKind::ShruRr as u8 => {
            let s1 = load_gpr(fb, cpu_ptr, op.src1);
            let c = fb.ins().band_imm(s1, 63);
            let v = load_gpr(fb, cpu_ptr, op.src2);
            let ge32 = fb.ins().icmp_imm(IntCC::UnsignedGreaterThanOrEqual, c, 32);
            let sh = fb.ins().ushr(v, c);
            let zero = fb.ins().iconst(I32, 0);
            fb.ins().select(ge32, zero, sh)
        }
        x if x == C674xOpKind::ExtI as u8 => {
            let v = load_gpr(fb, cpu_ptr, op.src2);
            let l = fb.ins().ishl_imm(v, i64::from(op.src1 & 31));
            fb.ins().sshr_imm(l, i64::from(op.aux & 31))
        }
        x if x == C674xOpKind::ExtuI as u8 => {
            let v = load_gpr(fb, cpu_ptr, op.src2);
            let l = fb.ins().ishl_imm(v, i64::from(op.src1 & 31));
            fb.ins().ushr_imm(l, i64::from(op.aux & 31))
        }
        x if x == C674xOpKind::SetI as u8 => {
            let lo_bit = u32::from(op.src1);
            let hi_bit = u32::from(op.aux);
            let mask = if hi_bit < lo_bit {
                0u32
            } else {
                (0xffff_ffffu32 >> (31 - (hi_bit - lo_bit))) << lo_bit
            };
            let val = load_gpr(fb, cpu_ptr, op.src2);
            let mask_v = fb.ins().iconst(I32, i64::from(mask));
            fb.ins().bor(val, mask_v)
        }
        x if x == C674xOpKind::ClrI as u8 => {
            let lo_bit = u32::from(op.src1);
            let hi_bit = u32::from(op.aux);
            let mask = if hi_bit < lo_bit {
                0u32
            } else {
                (0xffff_ffffu32 >> (31 - (hi_bit - lo_bit))) << lo_bit
            };
            let val = load_gpr(fb, cpu_ptr, op.src2);
            let mask_v = fb.ins().iconst(I32, i64::from(!mask));
            fb.ins().band(val, mask_v)
        }
        x if x == C674xOpKind::CmpeqRr as u8 => {
            let a = load_gpr(fb, cpu_ptr, op.src1);
            let b = load_gpr(fb, cpu_ptr, op.src2);
            let c = fb.ins().icmp(IntCC::Equal, a, b);
            fb.ins().uextend(I32, c)
        }
        x if x == C674xOpKind::CmpeqRi as u8 => {
            let imm = fb.ins().iconst(I32, i64::from(op.imm));
            let b = load_gpr(fb, cpu_ptr, op.src2);
            let c = fb.ins().icmp(IntCC::Equal, imm, b);
            fb.ins().uextend(I32, c)
        }
        x if x == C674xOpKind::CmpltRr as u8 => {
            let a = load_gpr(fb, cpu_ptr, op.src1);
            let b = load_gpr(fb, cpu_ptr, op.src2);
            let c = fb.ins().icmp(IntCC::SignedLessThan, a, b);
            fb.ins().uextend(I32, c)
        }
        x if x == C674xOpKind::CmpltRi as u8 => {
            let imm = fb.ins().iconst(I32, i64::from(op.imm));
            let b = load_gpr(fb, cpu_ptr, op.src2);
            let c = fb.ins().icmp(IntCC::SignedLessThan, imm, b);
            fb.ins().uextend(I32, c)
        }
        x if x == C674xOpKind::CmpgtRr as u8 => {
            let a = load_gpr(fb, cpu_ptr, op.src1);
            let b = load_gpr(fb, cpu_ptr, op.src2);
            let c = fb.ins().icmp(IntCC::SignedGreaterThan, a, b);
            fb.ins().uextend(I32, c)
        }
        x if x == C674xOpKind::CmpgtRi as u8 => {
            let imm = fb.ins().iconst(I32, i64::from(op.imm));
            let b = load_gpr(fb, cpu_ptr, op.src2);
            let c = fb.ins().icmp(IntCC::SignedGreaterThan, imm, b);
            fb.ins().uextend(I32, c)
        }
        x if x == C674xOpKind::CmpltuRr as u8 => {
            let a = load_gpr(fb, cpu_ptr, op.src1);
            let b = load_gpr(fb, cpu_ptr, op.src2);
            let c = fb.ins().icmp(IntCC::UnsignedLessThan, a, b);
            fb.ins().uextend(I32, c)
        }
        x if x == C674xOpKind::CmpltuRi as u8 => {
            let imm = fb.ins().iconst(I32, i64::from(op.imm));
            let b = load_gpr(fb, cpu_ptr, op.src2);
            let c = fb.ins().icmp(IntCC::UnsignedLessThan, imm, b);
            fb.ins().uextend(I32, c)
        }
        x if x == C674xOpKind::CmpgtuRr as u8 => {
            let a = load_gpr(fb, cpu_ptr, op.src1);
            let b = load_gpr(fb, cpu_ptr, op.src2);
            let c = fb.ins().icmp(IntCC::UnsignedGreaterThan, a, b);
            fb.ins().uextend(I32, c)
        }
        x if x == C674xOpKind::CmpgtuRi as u8 => {
            let imm = fb.ins().iconst(I32, i64::from(op.imm));
            let b = load_gpr(fb, cpu_ptr, op.src2);
            let c = fb.ins().icmp(IntCC::UnsignedGreaterThan, imm, b);
            fb.ins().uextend(I32, c)
        }
        x if x == C674xOpKind::Add2 as u8 => {
            let a = load_gpr(fb, cpu_ptr, op.src1);
            let b = load_gpr(fb, cpu_ptr, op.src2);
            let sum = fb.ins().iadd(a, b);
            let lo = fb.ins().band_imm(sum, 0xffff);
            let hi_mask = fb.ins().iconst(I32, i64::from(0xffff_0000u32));
            let a_hi = fb.ins().band(a, hi_mask);
            let b_hi = fb.ins().band(b, hi_mask);
            let hi = fb.ins().iadd(a_hi, b_hi);
            fb.ins().bor(lo, hi)
        }
        x if x == C674xOpKind::Sub2 as u8 => {
            let a = load_gpr(fb, cpu_ptr, op.src1);
            let b = load_gpr(fb, cpu_ptr, op.src2);
            let diff = fb.ins().isub(a, b);
            let lo = fb.ins().band_imm(diff, 0xffff);
            let hi_mask = fb.ins().iconst(I32, i64::from(0xffff_0000u32));
            let a_hi = fb.ins().band(a, hi_mask);
            let b_hi = fb.ins().band(b, hi_mask);
            let hi = fb.ins().isub(a_hi, b_hi);
            fb.ins().bor(lo, hi)
        }
        x if x == C674xOpKind::LmbdI as u8 => {
            let v = load_gpr(fb, cpu_ptr, op.src2);
            let t = if op.imm != 0 { v } else { fb.ins().bnot(v) };
            fb.ins().clz(t)
        }
        x if x == C674xOpKind::LmbdR as u8 => {
            let s1 = load_gpr(fb, cpu_ptr, op.src1);
            let v = load_gpr(fb, cpu_ptr, op.src2);
            let bit = fb.ins().band_imm(s1, 1);
            let nz = fb.ins().icmp_imm(IntCC::NotEqual, bit, 0);
            let nv = fb.ins().bnot(v);
            let t = fb.ins().select(nz, v, nv);
            fb.ins().clz(t)
        }
        _ => fb.ins().iconst(I32, 0),
    }
}

/// Emits the inline L2 store fast-path check: returns I8 nonzero if the store
/// MUST take the slow path (out of L2, hits AOT or cache code page, or hits
/// watch-write range).
#[allow(clippy::too_many_lines, clippy::similar_names)]
fn emit_l2_store_needs_slow(
    fb: &mut FunctionBuilder<'_>,
    env: &EmitEnv,
    addr: Value,
    off: Value,
    sz: u32,
) -> Value {
    let l2_size = fb
        .ins()
        .load(I32, MemFlags::trusted(), env.ctx_ptr, OFF_CTX_L2_SIZE);
    let max_off = fb.ins().iadd_imm(l2_size, -i64::from(sz));
    let in_l2 = fb.ins().icmp(IntCC::UnsignedLessThanOrEqual, off, max_off);

    let check_masks_blk = fb.create_block();
    let result_blk = fb.create_block();
    fb.append_block_param(result_blk, I8);

    let one8 = fb.ins().iconst(I8, 1);
    fb.ins()
        .brif(in_l2, check_masks_blk, &[], result_blk, &[one8.into()]);

    fb.switch_to_block(check_masks_blk);
    fb.seal_block(check_masks_blk);

    let p0 = fb.ins().ushr_imm(off, 9);
    let p1 = if sz == 1 {
        p0
    } else {
        let end_off = fb.ins().iadd_imm(off, i64::from(sz - 1));
        fb.ins().ushr_imm(end_off, 9)
    };

    let w0_shr = fb.ins().ushr_imm(p0, 6);
    let w0_idx = fb.ins().uextend(env.ptr_ty, w0_shr);
    let w0_byte = fb.ins().ishl_imm(w0_idx, 3);
    let b0 = fb.ins().band_imm(p0, 63);

    let aot_pg_base = fb
        .ins()
        .iadd_imm(env.cpu_ptr, i64::from(OFF_CPU_AOT_CODE_PG));
    let aot_w0_addr = fb.ins().iadd(aot_pg_base, w0_byte);
    let aot_w0 = fb.ins().load(I64, MemFlags::trusted(), aot_w0_addr, 0);
    let aot_s0 = fb.ins().ushr(aot_w0, b0);
    let mut pg_hit = fb.ins().band_imm(aot_s0, 1);

    let (w1_byte_opt, b1_opt) = if sz > 1 {
        let w1_shr = fb.ins().ushr_imm(p1, 6);
        let w1_idx = fb.ins().uextend(env.ptr_ty, w1_shr);
        let w1_byte = fb.ins().ishl_imm(w1_idx, 3);
        let b1 = fb.ins().band_imm(p1, 63);
        let aot_w1_addr = fb.ins().iadd(aot_pg_base, w1_byte);
        let aot_w1 = fb.ins().load(I64, MemFlags::trusted(), aot_w1_addr, 0);
        let aot_s1 = fb.ins().ushr(aot_w1, b1);
        let hit1 = fb.ins().band_imm(aot_s1, 1);
        pg_hit = fb.ins().bor(pg_hit, hit1);
        (Some(w1_byte), Some(b1))
    } else {
        (None, None)
    };

    let cache_pg_ptr = fb.ins().load(
        env.ptr_ty,
        MemFlags::trusted(),
        env.ctx_ptr,
        OFF_CTX_CACHE_PG,
    );
    let has_cache_pg = fb.ins().icmp_imm(IntCC::NotEqual, cache_pg_ptr, 0);
    let check_cache_blk = fb.create_block();
    let check_watch_blk = fb.create_block();
    fb.append_block_param(check_watch_blk, I64);

    fb.ins().brif(
        has_cache_pg,
        check_cache_blk,
        &[],
        check_watch_blk,
        &[pg_hit.into()],
    );

    fb.switch_to_block(check_cache_blk);
    fb.seal_block(check_cache_blk);
    let ic_w0_addr = fb.ins().iadd(cache_pg_ptr, w0_byte);
    let ic_w0 = fb.ins().load(I64, MemFlags::trusted(), ic_w0_addr, 0);
    let ic_s0 = fb.ins().ushr(ic_w0, b0);
    let ic_b0 = fb.ins().band_imm(ic_s0, 1);
    let mut ic_hit = fb.ins().bor(pg_hit, ic_b0);
    if let (Some(w1_byte), Some(b1)) = (w1_byte_opt, b1_opt) {
        let ic_w1_addr = fb.ins().iadd(cache_pg_ptr, w1_byte);
        let ic_w1 = fb.ins().load(I64, MemFlags::trusted(), ic_w1_addr, 0);
        let ic_s1 = fb.ins().ushr(ic_w1, b1);
        let ic_b1 = fb.ins().band_imm(ic_s1, 1);
        ic_hit = fb.ins().bor(ic_hit, ic_b1);
    }
    fb.ins().jump(check_watch_blk, &[ic_hit.into()]);

    fb.switch_to_block(check_watch_blk);
    fb.seal_block(check_watch_blk);
    let total_pg_hit = fb.block_params(check_watch_blk)[0];
    let pg_nz = fb.ins().icmp_imm(IntCC::NotEqual, total_pg_hit, 0);

    let addr64 = fb.ins().uextend(I64, addr);
    let end64 = fb.ins().iadd_imm(addr64, i64::from(sz));

    let w1_lo = fb
        .ins()
        .load(I32, MemFlags::trusted(), env.ctx_ptr, OFF_CTX_W1_LO);
    let w1_hi = fb
        .ins()
        .load(I32, MemFlags::trusted(), env.ctx_ptr, OFF_CTX_W1_HI);
    let w1_lo64 = fb.ins().uextend(I64, w1_lo);
    let w1_lt = fb.ins().icmp(IntCC::UnsignedLessThan, addr, w1_hi);
    let w1_gt = fb.ins().icmp(IntCC::UnsignedGreaterThan, end64, w1_lo64);
    let w1_hit = fb.ins().band(w1_lt, w1_gt);

    let w2_lo = fb
        .ins()
        .load(I32, MemFlags::trusted(), env.ctx_ptr, OFF_CTX_W2_LO);
    let w2_hi = fb
        .ins()
        .load(I32, MemFlags::trusted(), env.ctx_ptr, OFF_CTX_W2_HI);
    let w2_lo64 = fb.ins().uextend(I64, w2_lo);
    let w2_lt = fb.ins().icmp(IntCC::UnsignedLessThan, addr, w2_hi);
    let w2_gt = fb.ins().icmp(IntCC::UnsignedGreaterThan, end64, w2_lo64);
    let w2_hit = fb.ins().band(w2_lt, w2_gt);

    let watch_hit = fb.ins().bor(w1_hit, w2_hit);
    let needs = fb.ins().bor(pg_nz, watch_hit);
    fb.ins().jump(result_blk, &[needs.into()]);

    fb.switch_to_block(result_blk);
    fb.seal_block(result_blk);
    fb.block_params(result_blk)[0]
}

/// Lowers a slice of parallel C674x ops (for one execute packet or one `SPLOOP` phase).
#[allow(clippy::too_many_lines)]
fn emit_ops_list(
    fb: &mut FunctionBuilder<'_>,
    vars: &mut VarAlloc,
    env: &EmitEnv,
    ops: &[C674xOp],
    cur_pc: u32,
    on_fault_exit: Block,
) -> (Vec<E1Pending>, Option<Variable>) {
    let mut e1: Vec<E1Pending> = Vec::with_capacity(8);
    let has_slow_capable = ops.iter().any(|op| {
        op.op == C674xOpKind::Cold32 as u8
            || op.op == C674xOpKind::Cold16 as u8
            || (op.op >= C674xOpKind::StwImm as u8 && op.op <= C674xOpKind::StdwImm as u8)
    });
    let v_slow_dirty = if has_slow_capable {
        let v = vars.declare(fb, I32);
        let z = fb.ins().iconst(I32, 0);
        fb.def_var(v, z);
        Some(v)
    } else {
        None
    };

    for op in ops {
        if op.op == C674xOpKind::Nop as u8 || op.op == C674xOpKind::End as u8 {
            continue;
        }

        let pred_val = if op.pred_reg == 0xff {
            None
        } else {
            let pr = load_gpr(fb, env.cpu_ptr, op.pred_reg);
            let cc = if op.pred_inv != 0 {
                IntCC::Equal
            } else {
                IntCC::NotEqual
            };
            Some(fb.ins().icmp_imm(cc, pr, 0))
        };

        // 1. Cold32 / Cold16
        if op.op == C674xOpKind::Cold32 as u8 || op.op == C674xOpKind::Cold16 as u8 {
            if !e1.is_empty() {
                env.emit_flush_e1_to_ring(fb, &e1, cur_pc, on_fault_exit);
                e1.clear();
            }

            let body_blk = fb.create_block();
            let merge_blk = fb.create_block();
            if let Some(pred) = pred_val {
                fb.ins().brif(pred, body_blk, &[], merge_blk, &[]);
            } else {
                fb.ins().jump(body_blk, &[]);
            }

            fb.switch_to_block(body_blk);
            fb.seal_block(body_blk);
            let pc_v = fb.ins().iconst(I32, i64::from(cur_pc));
            env.sync_to_cpu(fb, Some(pc_v));
            let is16_v = fb
                .ins()
                .iconst(I32, i64::from(op.op == C674xOpKind::Cold16 as u8));
            let idx_v = fb.ins().iconst(I32, i64::from(op.imm));
            let call = fb
                .ins()
                .call(env.refs.rt_exec_cold, &[env.ctx_ptr, is16_v, idx_v]);
            let flags = fb.inst_results(call)[0];
            env.reload_after_rt(fb);
            if let Some(vsd) = v_slow_dirty {
                let shifted = fb.ins().ushr_imm(flags, 1);
                let slow_bit = fb.ins().band_imm(shifted, 1);
                let cur_sd = fb.use_var(vsd);
                let next_sd = fb.ins().bor(cur_sd, slow_bit);
                fb.def_var(vsd, next_sd);
            }
            let fault_bit = fb.ins().band_imm(flags, 1);
            let is_fault = fb.ins().icmp_imm(IntCC::NotEqual, fault_bit, 0);
            fb.ins().brif(is_fault, on_fault_exit, &[], merge_blk, &[]);

            fb.switch_to_block(merge_blk);
            fb.seal_block(merge_blk);
            continue;
        }

        // 2. E1 ALU / shift / bitfield / compare
        if op.op >= C674xOpKind::Mv as u8 && op.op <= C674xOpKind::LmbdR as u8 {
            let val = emit_e1_alu(fb, env.cpu_ptr, op);
            e1.push(E1Pending {
                dst: op.dst,
                val,
                pred: pred_val,
                port: u16::from(op.unit_bit),
            });
            continue;
        }

        // 3. Loads & Stores
        if op.op >= C674xOpKind::LdwImm as u8 && op.op <= C674xOpKind::StdwImm as u8 {
            let amode = op.aux & 3;
            let is_store = op.op >= C674xOpKind::StwImm as u8;
            let sz: u32 = match op.op {
                x if x == C674xOpKind::LdhImm as u8
                    || x == C674xOpKind::LdhuImm as u8
                    || x == C674xOpKind::SthImm as u8 =>
                {
                    2
                }
                x if x == C674xOpKind::LdbImm as u8
                    || x == C674xOpKind::LdbuImm as u8
                    || x == C674xOpKind::StbImm as u8 =>
                {
                    1
                }
                x if x == C674xOpKind::LddwImm as u8 || x == C674xOpKind::StdwImm as u8 => 8,
                _ => 4,
            };

            let base = load_gpr(fb, env.cpu_ptr, op.src2);
            let imm_v = fb.ins().iconst(I32, i64::from(op.imm));
            let eff = fb.ins().iadd(base, imm_v);
            let raw_addr = if amode == 2 { base } else { eff };
            if amode != 0 {
                e1.push(E1Pending {
                    dst: op.src2,
                    val: eff,
                    pred: pred_val,
                    port: u16::from(op.unit_bit),
                });
            }

            let body_blk = fb.create_block();
            let merge_blk = fb.create_block();
            if let Some(pred) = pred_val {
                fb.ins().brif(pred, body_blk, &[], merge_blk, &[]);
            } else {
                fb.ins().jump(body_blk, &[]);
            }

            fb.switch_to_block(body_blk);
            fb.seal_block(body_blk);

            let addr = if op.op == C674xOpKind::LdwImm as u8 {
                fb.ins().band_imm(raw_addr, !3i64)
            } else {
                raw_addr
            };
            let l2_base = fb
                .ins()
                .load(I32, MemFlags::trusted(), env.ctx_ptr, OFF_CTX_L2_BASE);
            let off = fb.ins().isub(addr, l2_base);

            if is_store {
                let sv_u64 = if sz == 8 {
                    let lo32 = load_gpr(fb, env.cpu_ptr, op.dst);
                    let hi32 = load_gpr(fb, env.cpu_ptr, op.dst + 1);
                    let lo = fb.ins().uextend(I64, lo32);
                    let hi = fb.ins().uextend(I64, hi32);
                    let hi_sh = fb.ins().ishl_imm(hi, 32);
                    fb.ins().bor(lo, hi_sh)
                } else {
                    let raw = load_gpr(fb, env.cpu_ptr, op.dst);
                    let masked = match sz {
                        2 => fb.ins().band_imm(raw, 0xffff),
                        1 => fb.ins().band_imm(raw, 0xff),
                        _ => raw,
                    };
                    fb.ins().uextend(I64, masked)
                };

                let needs_slow = emit_l2_store_needs_slow(fb, env, addr, off, sz);
                let slow_blk = fb.create_block();
                let fast_blk = fb.create_block();
                fb.ins().brif(needs_slow, slow_blk, &[], fast_blk, &[]);

                fb.switch_to_block(fast_blk);
                fb.seal_block(fast_blk);
                let off_ext = fb.ins().uextend(env.ptr_ty, off);
                let ptr = fb.ins().iadd(env.l2_ptr, off_ext);
                let l2_flags = MemFlags::new().with_endianness(Endianness::Little);
                match sz {
                    8 => {
                        fb.ins().store(l2_flags, sv_u64, ptr, 0);
                    }
                    4 => {
                        let v32 = fb.ins().ireduce(I32, sv_u64);
                        fb.ins().store(l2_flags, v32, ptr, 0);
                    }
                    2 => {
                        let v16 = fb.ins().ireduce(I16, sv_u64);
                        fb.ins().store(l2_flags, v16, ptr, 0);
                    }
                    _ => {
                        let v8 = fb.ins().ireduce(I8, sv_u64);
                        fb.ins().store(l2_flags, v8, ptr, 0);
                    }
                }
                fb.ins().jump(merge_blk, &[]);

                fb.switch_to_block(slow_blk);
                fb.seal_block(slow_blk);
                let pc_v = fb.ins().iconst(I32, i64::from(cur_pc));
                env.sync_to_cpu(fb, Some(pc_v));
                let sz_v = fb.ins().iconst(I32, i64::from(sz));
                let call = fb
                    .ins()
                    .call(env.refs.rt_store_cold, &[env.ctx_ptr, addr, sz_v, sv_u64]);
                let flags = fb.inst_results(call)[0];
                let lim = fb
                    .ins()
                    .load(I64, MemFlags::trusted(), env.cpu_ptr, OFF_CPU_RUN_LIMIT);
                fb.def_var(env.v_limit, lim);
                if let Some(vsd) = v_slow_dirty {
                    let shifted = fb.ins().ushr_imm(flags, 1);
                    let slow_bit = fb.ins().band_imm(shifted, 1);
                    let cur_sd = fb.use_var(vsd);
                    let next_sd = fb.ins().bor(cur_sd, slow_bit);
                    fb.def_var(vsd, next_sd);
                }
                let fault_bit = fb.ins().band_imm(flags, 1);
                let is_fault = fb.ins().icmp_imm(IntCC::NotEqual, fault_bit, 0);
                fb.ins().brif(is_fault, on_fault_exit, &[], merge_blk, &[]);
            } else {
                let l2_size = fb
                    .ins()
                    .load(I32, MemFlags::trusted(), env.ctx_ptr, OFF_CTX_L2_SIZE);
                let max_off = fb.ins().iadd_imm(l2_size, -i64::from(sz));
                let in_l2 = fb.ins().icmp(IntCC::UnsignedLessThanOrEqual, off, max_off);

                let fast_blk = fb.create_block();
                let mmio_blk = fb.create_block();
                let got_blk = fb.create_block();
                let res_ty = if sz == 8 { I64 } else { I32 };
                fb.append_block_param(got_blk, res_ty);
                fb.ins().brif(in_l2, fast_blk, &[], mmio_blk, &[]);

                fb.switch_to_block(fast_blk);
                fb.seal_block(fast_blk);
                let off_ext = fb.ins().uextend(env.ptr_ty, off);
                let ptr = fb.ins().iadd(env.l2_ptr, off_ext);
                let l2_flags = MemFlags::new().with_endianness(Endianness::Little);
                let fast_val = match sz {
                    8 => fb.ins().load(I64, l2_flags, ptr, 0),
                    4 => fb.ins().load(I32, l2_flags, ptr, 0),
                    2 => {
                        let v16 = fb.ins().load(I16, l2_flags, ptr, 0);
                        fb.ins().uextend(I32, v16)
                    }
                    _ => {
                        let v8 = fb.ins().load(I8, l2_flags, ptr, 0);
                        fb.ins().uextend(I32, v8)
                    }
                };
                fb.ins().jump(got_blk, &[fast_val.into()]);

                fb.switch_to_block(mmio_blk);
                fb.seal_block(mmio_blk);
                let pc_v = fb.ins().iconst(I32, i64::from(cur_pc));
                env.sync_to_cpu(fb, Some(pc_v));
                let sz_v = fb.ins().iconst(I32, i64::from(sz));
                let call = fb
                    .ins()
                    .call(env.refs.rt_mmio_read, &[env.ctx_ptr, addr, sz_v]);
                let raw64 = fb.inst_results(call)[0];
                let lim = fb
                    .ins()
                    .load(I64, MemFlags::trusted(), env.cpu_ptr, OFF_CPU_RUN_LIMIT);
                fb.def_var(env.v_limit, lim);
                let mmio_val = if sz == 8 {
                    raw64
                } else {
                    fb.ins().ireduce(I32, raw64)
                };
                fb.ins().jump(got_blk, &[mmio_val.into()]);

                fb.switch_to_block(got_blk);
                fb.seal_block(got_blk);
                let loaded = fb.block_params(got_blk)[0];
                let ld_port = load_wb_port(op.dst);
                if sz == 8 {
                    let lo = fb.ins().ireduce(I32, loaded);
                    let hi64 = fb.ins().ushr_imm(loaded, 32);
                    let hi = fb.ins().ireduce(I32, hi64);
                    env.emit_sched_gpr(fb, 5, op.dst, lo, cur_pc, ld_port, on_fault_exit);
                    env.emit_sched_gpr(fb, 5, op.dst + 1, hi, cur_pc, 0, on_fault_exit);
                } else {
                    let final_v = if op.op == C674xOpKind::LdhImm as u8 {
                        let shifted = fb.ins().ishl_imm(loaded, 16);
                        fb.ins().sshr_imm(shifted, 16)
                    } else if op.op == C674xOpKind::LdbImm as u8 {
                        let shifted = fb.ins().ishl_imm(loaded, 24);
                        fb.ins().sshr_imm(shifted, 24)
                    } else {
                        loaded
                    };
                    env.emit_sched_gpr(fb, 5, op.dst, final_v, cur_pc, ld_port, on_fault_exit);
                }
                fb.ins().jump(merge_blk, &[]);
            }

            fb.switch_to_block(merge_blk);
            fb.seal_block(merge_blk);
            continue;
        }

        // 4. Integer multiplies
        if op.op >= C674xOpKind::Mpy32 as u8 && op.op <= C674xOpKind::Mpylh as u8 {
            let lat: i64 = if op.op == C674xOpKind::Mpy32 as u8 {
                4
            } else {
                2
            };
            let body_blk = fb.create_block();
            let merge_blk = fb.create_block();
            if let Some(pred) = pred_val {
                fb.ins().brif(pred, body_blk, &[], merge_blk, &[]);
            } else {
                fb.ins().jump(body_blk, &[]);
            }
            fb.switch_to_block(body_blk);
            fb.seal_block(body_blk);
            let s1 = load_gpr(fb, env.cpu_ptr, op.src1);
            let s2 = load_gpr(fb, env.cpu_ptr, op.src2);
            let prod = match op.op {
                x if x == C674xOpKind::Mpy32 as u8 => fb.ins().imul(s1, s2),
                x if x == C674xOpKind::Mpy as u8 => {
                    let s1_sh = fb.ins().ishl_imm(s1, 16);
                    let a = fb.ins().sshr_imm(s1_sh, 16);
                    let s2_sh = fb.ins().ishl_imm(s2, 16);
                    let b = fb.ins().sshr_imm(s2_sh, 16);
                    fb.ins().imul(a, b)
                }
                x if x == C674xOpKind::Mpyu as u8 => {
                    let a = fb.ins().band_imm(s1, 0xffff);
                    let b = fb.ins().band_imm(s2, 0xffff);
                    fb.ins().imul(a, b)
                }
                x if x == C674xOpKind::Mpyh as u8 => {
                    let a = fb.ins().sshr_imm(s1, 16);
                    let b = fb.ins().sshr_imm(s2, 16);
                    fb.ins().imul(a, b)
                }
                x if x == C674xOpKind::Mpyhl as u8 => {
                    let a = fb.ins().sshr_imm(s1, 16);
                    let s2_sh = fb.ins().ishl_imm(s2, 16);
                    let b = fb.ins().sshr_imm(s2_sh, 16);
                    fb.ins().imul(a, b)
                }
                x if x == C674xOpKind::Mpylh as u8 => {
                    let s1_sh = fb.ins().ishl_imm(s1, 16);
                    let a = fb.ins().sshr_imm(s1_sh, 16);
                    let b = fb.ins().sshr_imm(s2, 16);
                    fb.ins().imul(a, b)
                }
                _ => fb.ins().iconst(I32, 0),
            };
            env.emit_sched_gpr(
                fb,
                lat,
                op.dst,
                prod,
                cur_pc,
                u16::from(op.unit_bit),
                on_fault_exit,
            );
            fb.ins().jump(merge_blk, &[]);
            fb.switch_to_block(merge_blk);
            fb.seal_block(merge_blk);
        }

        // 5. IEEE-754 SP/DP Floating-Point
        if op.op >= C674xOpKind::Addsp as u8 && op.op <= C674xOpKind::Intdp as u8 {
            let body_blk = fb.create_block();
            let merge_blk = fb.create_block();
            if let Some(pred) = pred_val {
                fb.ins().brif(pred, body_blk, &[], merge_blk, &[]);
            } else {
                fb.ins().jump(body_blk, &[]);
            }
            fb.switch_to_block(body_blk);
            fb.seal_block(body_blk);

            emit_fp_op(fb, env, op, cur_pc, on_fault_exit);

            fb.ins().jump(merge_blk, &[]);
            fb.switch_to_block(merge_blk);
            fb.seal_block(merge_blk);
        }

        // 6. Delayed branches
        if op.op == C674xOpKind::BImm as u8
            || op.op == C674xOpKind::BReg as u8
            || op.op == C674xOpKind::Callp as u8
        {
            if op.op == C674xOpKind::Callp as u8 {
                let ret_addr = fb.ins().iconst(I32, i64::from(op.addr));
                e1.push(E1Pending {
                    dst: op.dst,
                    val: ret_addr,
                    pred: pred_val,
                    port: u16::from(op.unit_bit),
                });
            }
            let body_blk = fb.create_block();
            let merge_blk = fb.create_block();
            if let Some(pred) = pred_val {
                fb.ins().brif(pred, body_blk, &[], merge_blk, &[]);
            } else {
                fb.ins().jump(body_blk, &[]);
            }
            fb.switch_to_block(body_blk);
            fb.seal_block(body_blk);
            let target_pc = if op.op == C674xOpKind::BReg as u8 {
                load_gpr(fb, env.cpu_ptr, op.src2)
            } else {
                fb.ins().iconst(I32, i64::from(op.imm))
            };
            let cur_cyc = fb.use_var(env.v_cyc);
            let target_cyc = fb.ins().iadd_imm(cur_cyc, 6);
            let call = fb
                .ins()
                .call(env.refs.hlp_sched_br, &[env.ctx_ptr, target_cyc, target_pc]);
            if let Some(v_brc) = env.v_brc {
                let new_brc = fb.inst_results(call)[0];
                fb.def_var(v_brc, new_brc);
            }
            fb.ins().jump(merge_blk, &[]);
            fb.switch_to_block(merge_blk);
            fb.seal_block(merge_blk);
        }
    }

    (e1, v_slow_dirty)
}

/// Lowers one floating-point op (`ADDSP`..`INTDP`) with exact C674x flag/subnormal parity.
#[allow(clippy::too_many_lines, clippy::similar_names)]
fn emit_fp_op(
    fb: &mut FunctionBuilder<'_>,
    env: &EmitEnv,
    op: &C674xOp,
    cur_pc: u32,
    on_fault_exit: Block,
) {
    let unit_port = u16::from(op.unit_bit);
    match op.op {
        x if x == C674xOpKind::Addsp as u8
            || x == C674xOpKind::Subsp as u8
            || x == C674xOpKind::Mpysp as u8 =>
        {
            let fa = load_gpr(fb, env.cpu_ptr, op.src1);
            let fb_val = load_gpr(fb, env.cpu_ptr, op.src2);
            let fa_f32 = fb.ins().bitcast(F32, MemFlags::new(), fa);
            let fb_f32 = fb.ins().bitcast(F32, MemFlags::new(), fb_val);
            let da = fb.ins().fpromote(F64, fa_f32);
            let db = fb.ins().fpromote(F64, fb_f32);
            let fd = if x == C674xOpKind::Addsp as u8 {
                fb.ins().fadd(da, db)
            } else if x == C674xOpKind::Subsp as u8 {
                fb.ins().fsub(da, db)
            } else {
                fb.ins().fmul(da, db)
            };
            let fr_f32 = fb.ins().fdemote(F32, fd);
            let fr = fb.ins().bitcast(I32, MemFlags::new(), fr_f32);
            let fr_f64 = fb.ins().fpromote(F64, fr_f32);

            let bad_a = emit_sp_bad(fb, fa);
            let bad_b = emit_sp_bad(fb, fb_val);
            let bad_r = emit_sp_bad(fb, fr);
            let bad_ab = fb.ins().bor(bad_a, bad_b);
            let any_bad = fb.ins().bor(bad_ab, bad_r);
            let no_bad = fb.ins().icmp_imm(IntCC::Equal, any_bad, 0);

            let zero_f64 = fb.ins().f64const(0.0);
            let fr_abs = fb.ins().band_imm(fr, 0x7fff_ffff);
            let fr_nz = fb.ins().icmp_imm(IntCC::NotEqual, fr_abs, 0);
            let fd_z = fb.ins().fcmp(FloatCC::Equal, fd, zero_f64);
            let no_uf = fb.ins().bor(fr_nz, fd_z);

            let mut inexact = fb.ins().fcmp(FloatCC::NotEqual, fr_f64, fd);
            if x == C674xOpKind::Addsp as u8 || x == C674xOpKind::Subsp as u8 {
                let da_nz = fb.ins().fcmp(FloatCC::NotEqual, da, zero_f64);
                let db_nz = fb.ins().fcmp(FloatCC::NotEqual, db, zero_f64);
                let cmp_b = if x == C674xOpKind::Subsp as u8 {
                    fb.ins().fneg(db)
                } else {
                    db
                };
                let eq_a = fb.ins().fcmp(FloatCC::Equal, fd, da);
                let eq_b = fb.ins().fcmp(FloatCC::Equal, fd, cmp_b);
                let both_nz = fb.ins().band(da_nz, db_nz);
                let either_eq = fb.ins().bor(eq_a, eq_b);
                let sticky = fb.ins().band(both_nz, either_eq);
                inexact = fb.ins().bor(inexact, sticky);
            }

            let creg = if x == C674xOpKind::Mpysp as u8 {
                C674xCtrlReg::Fmcr
            } else {
                C674xCtrlReg::Fadcr
            };
            let needs_flag = emit_fp_needs_flag(fb, env.cpu_ptr, creg, op.aux);
            let flag_block = fb.ins().band(inexact, needs_flag);
            let flag_ok = fb.ins().icmp_imm(IntCC::Equal, flag_block, 0);
            let bad_and_uf = fb.ins().band(no_bad, no_uf);
            let fast_ok = fb.ins().band(bad_and_uf, flag_ok);

            let fast_blk = fb.create_block();
            let slow_blk = fb.create_block();
            let done_blk = fb.create_block();
            fb.ins().brif(fast_ok, fast_blk, &[], slow_blk, &[]);

            fb.switch_to_block(fast_blk);
            fb.seal_block(fast_blk);
            env.emit_sched_gpr(fb, 4, op.dst, fr, cur_pc, unit_port, on_fault_exit);
            fb.ins().jump(done_blk, &[]);

            fb.switch_to_block(slow_blk);
            fb.seal_block(slow_blk);
            let pc_v = fb.ins().iconst(I32, i64::from(cur_pc));
            env.sync_to_cpu(fb, Some(pc_v));
            let ok_v = fb.ins().iconst(I32, i64::from(op.op));
            let dst_v = fb.ins().iconst(I32, i64::from(op.dst));
            let aux_v = fb.ins().iconst(I32, i64::from(op.aux));
            let unit_v = fb.ins().iconst(I32, i64::from(op.unit_bit));
            let call = fb.ins().call(
                env.refs.rt_fp_slow_sp,
                &[env.ctx_ptr, ok_v, fa, fb_val, dst_v, aux_v, unit_v],
            );
            let fault = fb.inst_results(call)[0];
            env.reload_after_rt(fb);
            let is_fault = fb.ins().icmp_imm(IntCC::NotEqual, fault, 0);
            fb.ins().brif(is_fault, on_fault_exit, &[], done_blk, &[]);

            fb.switch_to_block(done_blk);
            fb.seal_block(done_blk);
        }
        x if x == C674xOpKind::Mpysp2dp as u8 => {
            let fa = load_gpr(fb, env.cpu_ptr, op.src1);
            let fb_val = load_gpr(fb, env.cpu_ptr, op.src2);
            let bad_a = emit_sp_bad(fb, fa);
            let bad_b = emit_sp_bad(fb, fb_val);
            let any_bad = fb.ins().bor(bad_a, bad_b);
            let fast_ok = fb.ins().icmp_imm(IntCC::Equal, any_bad, 0);

            let fast_blk = fb.create_block();
            let slow_blk = fb.create_block();
            let done_blk = fb.create_block();
            fb.ins().brif(fast_ok, fast_blk, &[], slow_blk, &[]);

            fb.switch_to_block(fast_blk);
            fb.seal_block(fast_blk);
            let fa_f32 = fb.ins().bitcast(F32, MemFlags::new(), fa);
            let fb_f32 = fb.ins().bitcast(F32, MemFlags::new(), fb_val);
            let da = fb.ins().fpromote(F64, fa_f32);
            let db = fb.ins().fpromote(F64, fb_f32);
            let prod = fb.ins().fmul(da, db);
            let bits = fb.ins().bitcast(I64, MemFlags::new(), prod);
            let lo = fb.ins().ireduce(I32, bits);
            let hi64 = fb.ins().ushr_imm(bits, 32);
            let hi = fb.ins().ireduce(I32, hi64);
            env.emit_sched_gpr(fb, 4, op.dst, lo, cur_pc, unit_port, on_fault_exit);
            env.emit_sched_gpr(fb, 5, op.dst + 1, hi, cur_pc, unit_port, on_fault_exit);
            fb.ins().jump(done_blk, &[]);

            fb.switch_to_block(slow_blk);
            fb.seal_block(slow_blk);
            let pc_v = fb.ins().iconst(I32, i64::from(cur_pc));
            env.sync_to_cpu(fb, Some(pc_v));
            let ok_v = fb.ins().iconst(I32, i64::from(op.op));
            let dst_v = fb.ins().iconst(I32, i64::from(op.dst));
            let aux_v = fb.ins().iconst(I32, i64::from(op.aux));
            let unit_v = fb.ins().iconst(I32, i64::from(op.unit_bit));
            let call = fb.ins().call(
                env.refs.rt_fp_slow_sp,
                &[env.ctx_ptr, ok_v, fa, fb_val, dst_v, aux_v, unit_v],
            );
            let fault = fb.inst_results(call)[0];
            env.reload_after_rt(fb);
            let is_fault = fb.ins().icmp_imm(IntCC::NotEqual, fault, 0);
            fb.ins().brif(is_fault, on_fault_exit, &[], done_blk, &[]);

            fb.switch_to_block(done_blk);
            fb.seal_block(done_blk);
        }
        x if x == C674xOpKind::Spdp as u8 => {
            let fb_val = load_gpr(fb, env.cpu_ptr, op.src2);
            let bad = emit_sp_bad(fb, fb_val);
            let fast_ok = fb.ins().icmp_imm(IntCC::Equal, bad, 0);

            let fast_blk = fb.create_block();
            let slow_blk = fb.create_block();
            let done_blk = fb.create_block();
            fb.ins().brif(fast_ok, fast_blk, &[], slow_blk, &[]);

            fb.switch_to_block(fast_blk);
            fb.seal_block(fast_blk);
            let fb_f32 = fb.ins().bitcast(F32, MemFlags::new(), fb_val);
            let d = fb.ins().fpromote(F64, fb_f32);
            let bits = fb.ins().bitcast(I64, MemFlags::new(), d);
            let lo = fb.ins().ireduce(I32, bits);
            let hi64 = fb.ins().ushr_imm(bits, 32);
            let hi = fb.ins().ireduce(I32, hi64);
            env.emit_sched_gpr(fb, 1, op.dst, lo, cur_pc, unit_port, on_fault_exit);
            env.emit_sched_gpr(fb, 2, op.dst + 1, hi, cur_pc, unit_port, on_fault_exit);
            fb.ins().jump(done_blk, &[]);

            fb.switch_to_block(slow_blk);
            fb.seal_block(slow_blk);
            let pc_v = fb.ins().iconst(I32, i64::from(cur_pc));
            env.sync_to_cpu(fb, Some(pc_v));
            let ok_v = fb.ins().iconst(I32, i64::from(op.op));
            let zero32 = fb.ins().iconst(I32, 0);
            let dst_v = fb.ins().iconst(I32, i64::from(op.dst));
            let aux_v = fb.ins().iconst(I32, i64::from(op.aux));
            let unit_v = fb.ins().iconst(I32, i64::from(op.unit_bit));
            let call = fb.ins().call(
                env.refs.rt_fp_slow_sp,
                &[env.ctx_ptr, ok_v, zero32, fb_val, dst_v, aux_v, unit_v],
            );
            let fault = fb.inst_results(call)[0];
            env.reload_after_rt(fb);
            let is_fault = fb.ins().icmp_imm(IntCC::NotEqual, fault, 0);
            fb.ins().brif(is_fault, on_fault_exit, &[], done_blk, &[]);

            fb.switch_to_block(done_blk);
            fb.seal_block(done_blk);
        }
        x if x == C674xOpKind::Dpsp as u8 => {
            let lo32 = load_gpr(fb, env.cpu_ptr, op.src2);
            let hi32 = load_gpr(fb, env.cpu_ptr, op.src2 + 1);
            let lo = fb.ins().uextend(I64, lo32);
            let hi = fb.ins().uextend(I64, hi32);
            let hi_sh = fb.ins().ishl_imm(hi, 32);
            let raw = fb.ins().bor(lo, hi_sh);
            let fd = fb.ins().bitcast(F64, MemFlags::new(), raw);
            let fr_f32 = fb.ins().fdemote(F32, fd);
            let fr = fb.ins().bitcast(I32, MemFlags::new(), fr_f32);
            let fr_f64 = fb.ins().fpromote(F64, fr_f32);

            let bad_raw = emit_dp_bad(fb, raw);
            let bad_fr = emit_sp_bad(fb, fr);
            let any_bad = fb.ins().bor(bad_raw, bad_fr);
            let no_bad = fb.ins().icmp_imm(IntCC::Equal, any_bad, 0);
            let zero_f64 = fb.ins().f64const(0.0);
            let fr_abs = fb.ins().band_imm(fr, 0x7fff_ffff);
            let fr_nz = fb.ins().icmp_imm(IntCC::NotEqual, fr_abs, 0);
            let fd_z = fb.ins().fcmp(FloatCC::Equal, fd, zero_f64);
            let no_uf = fb.ins().bor(fr_nz, fd_z);
            let inexact = fb.ins().fcmp(FloatCC::NotEqual, fr_f64, fd);
            let needs_flag = emit_fp_needs_flag(fb, env.cpu_ptr, C674xCtrlReg::Fadcr, op.aux);
            let flag_block = fb.ins().band(inexact, needs_flag);
            let flag_ok = fb.ins().icmp_imm(IntCC::Equal, flag_block, 0);
            let bad_and_uf = fb.ins().band(no_bad, no_uf);
            let fast_ok = fb.ins().band(bad_and_uf, flag_ok);

            let fast_blk = fb.create_block();
            let slow_blk = fb.create_block();
            let done_blk = fb.create_block();
            fb.ins().brif(fast_ok, fast_blk, &[], slow_blk, &[]);

            fb.switch_to_block(fast_blk);
            fb.seal_block(fast_blk);
            env.emit_sched_gpr(fb, 4, op.dst, fr, cur_pc, unit_port, on_fault_exit);
            fb.ins().jump(done_blk, &[]);

            fb.switch_to_block(slow_blk);
            fb.seal_block(slow_blk);
            let pc_v = fb.ins().iconst(I32, i64::from(cur_pc));
            env.sync_to_cpu(fb, Some(pc_v));
            let dst_v = fb.ins().iconst(I32, i64::from(op.dst));
            let aux_v = fb.ins().iconst(I32, i64::from(op.aux));
            let call = fb
                .ins()
                .call(env.refs.rt_fp_slow_dpsp, &[env.ctx_ptr, raw, dst_v, aux_v]);
            let fault = fb.inst_results(call)[0];
            env.reload_after_rt(fb);
            let is_fault = fb.ins().icmp_imm(IntCC::NotEqual, fault, 0);
            fb.ins().brif(is_fault, on_fault_exit, &[], done_blk, &[]);

            fb.switch_to_block(done_blk);
            fb.seal_block(done_blk);
        }
        x if x == C674xOpKind::Intsp as u8 => {
            let fb_val = load_gpr(fb, env.cpu_ptr, op.src2);
            let fd = fb.ins().fcvt_from_sint(F64, fb_val);
            let fr_f32 = fb.ins().fdemote(F32, fd);
            let fr = fb.ins().bitcast(I32, MemFlags::new(), fr_f32);
            let fr_f64 = fb.ins().fpromote(F64, fr_f32);
            let inexact = fb.ins().fcmp(FloatCC::NotEqual, fr_f64, fd);
            let needs_flag = emit_fp_needs_flag(fb, env.cpu_ptr, C674xCtrlReg::Fadcr, op.aux);
            let flag_block = fb.ins().band(inexact, needs_flag);
            let fast_ok = fb.ins().icmp_imm(IntCC::Equal, flag_block, 0);

            let fast_blk = fb.create_block();
            let slow_blk = fb.create_block();
            let done_blk = fb.create_block();
            fb.ins().brif(fast_ok, fast_blk, &[], slow_blk, &[]);

            fb.switch_to_block(fast_blk);
            fb.seal_block(fast_blk);
            env.emit_sched_gpr(fb, 4, op.dst, fr, cur_pc, unit_port, on_fault_exit);
            fb.ins().jump(done_blk, &[]);

            fb.switch_to_block(slow_blk);
            fb.seal_block(slow_blk);
            let pc_v = fb.ins().iconst(I32, i64::from(cur_pc));
            env.sync_to_cpu(fb, Some(pc_v));
            let ok_v = fb.ins().iconst(I32, i64::from(op.op));
            let zero32 = fb.ins().iconst(I32, 0);
            let dst_v = fb.ins().iconst(I32, i64::from(op.dst));
            let aux_v = fb.ins().iconst(I32, i64::from(op.aux));
            let unit_v = fb.ins().iconst(I32, i64::from(op.unit_bit));
            let call = fb.ins().call(
                env.refs.rt_fp_slow_sp,
                &[env.ctx_ptr, ok_v, zero32, fb_val, dst_v, aux_v, unit_v],
            );
            let fault = fb.inst_results(call)[0];
            env.reload_after_rt(fb);
            let is_fault = fb.ins().icmp_imm(IntCC::NotEqual, fault, 0);
            fb.ins().brif(is_fault, on_fault_exit, &[], done_blk, &[]);

            fb.switch_to_block(done_blk);
            fb.seal_block(done_blk);
        }
        x if x == C674xOpKind::Intdp as u8 => {
            let fb_val = load_gpr(fb, env.cpu_ptr, op.src2);
            let fd = fb.ins().fcvt_from_sint(F64, fb_val);
            let bits = fb.ins().bitcast(I64, MemFlags::new(), fd);
            let lo = fb.ins().ireduce(I32, bits);
            let hi64 = fb.ins().ushr_imm(bits, 32);
            let hi = fb.ins().ireduce(I32, hi64);
            env.emit_sched_gpr(fb, 4, op.dst, lo, cur_pc, unit_port, on_fault_exit);
            env.emit_sched_gpr(fb, 5, op.dst + 1, hi, cur_pc, unit_port, on_fault_exit);
        }
        _ => {}
    }
}

// ---- Chunk Function Compiler ----

/// Compiles one chunk (`chunks[chunk_id]`) of up to 64 discovered execute packets.
#[allow(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::similar_names
)]
fn compile_chunk(
    module: &mut JITModule,
    fb_ctx: &mut FunctionBuilderContext,
    ptr_ty: Type,
    ids: &RuntimeIds,
    chunk_id: usize,
    chunk: ChunkRange,
    pkts: &[DiscoveredPkt],
    cold_insns: &[C674xInsn],
) -> Result<FuncId, String> {
    let cc = module.isa().default_call_conv();
    let name = format!("c674x_chunk_{chunk_id}");
    let sig = make_sig(cc, &[ptr_ty, I32], &[I32]);
    let func_id = module
        .declare_function(&name, Linkage::Local, &sig)
        .map_err(|e| e.to_string())?;

    let mut ctx = module.make_context();
    ctx.func.signature = sig;

    let mut fb = FunctionBuilder::new(&mut ctx.func, fb_ctx);
    let mut vars = VarAlloc::new();
    let refs = ids.import_into(module, &mut fb);

    let slice = &pkts[chunk.start..chunk.end];
    let count = slice.len();

    let entry_blk = fb.create_block();
    fb.append_block_params_for_function_params(entry_blk);

    let ret_cont_blk = fb.create_block();
    let ret_fb_blk = fb.create_block();
    let ret_status_blk = fb.create_block();
    let nop_loop_blk = fb.create_block();
    let dispatch_pc_blk = fb.create_block();

    let pkt_entry_blks: Vec<Block> = (0..count).map(|_| fb.create_block()).collect();
    let pkt_body_blks: Vec<Block> = (0..count).map(|_| fb.create_block()).collect();

    fb.switch_to_block(entry_blk);
    fb.seal_block(entry_blk);

    let ctx_ptr = fb.block_params(entry_blk)[0];
    let entry_idx = fb.block_params(entry_blk)[1];
    let cpu_ptr = fb
        .ins()
        .load(ptr_ty, MemFlags::trusted(), ctx_ptr, OFF_CTX_CPU);
    let l2_ptr = fb
        .ins()
        .load(ptr_ty, MemFlags::trusted(), ctx_ptr, OFF_CTX_L2);

    let v_cyc = vars.declare(&mut fb, I64);
    let v_active = vars.declare(&mut fb, I64);
    let v_pkts = vars.declare(&mut fb, I64);
    let v_limit = vars.declare(&mut fb, I64);
    let v_wbm = vars.declare(&mut fb, I32);
    let v_brc = vars.declare(&mut fb, I32);
    let v_pc = vars.declare(&mut fb, I32);
    let v_nop = vars.declare(&mut fb, I32);

    let init_cyc = fb
        .ins()
        .load(I64, MemFlags::trusted(), cpu_ptr, OFF_CPU_CYCLE);
    let init_active = fb
        .ins()
        .load(I64, MemFlags::trusted(), cpu_ptr, OFF_CPU_ACTIVE);
    let init_pkts = fb
        .ins()
        .load(I64, MemFlags::trusted(), cpu_ptr, OFF_CPU_PKTS);
    let init_limit = fb
        .ins()
        .load(I64, MemFlags::trusted(), cpu_ptr, OFF_CPU_RUN_LIMIT);
    let init_wbm16 = fb
        .ins()
        .load(I16, MemFlags::trusted(), cpu_ptr, OFF_CPU_WB_MASK);
    let init_wbm = fb.ins().uextend(I32, init_wbm16);
    let init_brc8 = fb
        .ins()
        .load(I8, MemFlags::trusted(), cpu_ptr, OFF_CPU_BR_COUNT);
    let init_brc = fb.ins().uextend(I32, init_brc8);
    let init_pc = fb.ins().load(I32, MemFlags::trusted(), cpu_ptr, OFF_CPU_PC);
    let zero32 = fb.ins().iconst(I32, 0);

    fb.def_var(v_cyc, init_cyc);
    fb.def_var(v_active, init_active);
    fb.def_var(v_pkts, init_pkts);
    fb.def_var(v_limit, init_limit);
    fb.def_var(v_wbm, init_wbm);
    fb.def_var(v_brc, init_brc);
    fb.def_var(v_pc, init_pc);
    fb.def_var(v_nop, zero32);

    let env = EmitEnv {
        ptr_ty,
        ctx_ptr,
        cpu_ptr,
        l2_ptr,
        refs,
        v_cyc,
        v_active,
        v_pkts: Some(v_pkts),
        v_limit,
        v_wbm,
        v_brc: Some(v_brc),
    };

    let default_call = fb.func.dfg.block_call(ret_cont_blk, &[]);
    let body_calls: Vec<_> = pkt_body_blks
        .iter()
        .map(|&b| fb.func.dfg.block_call(b, &[]))
        .collect();
    let jt = fb.create_jump_table(JumpTableData::new(default_call, &body_calls));
    fb.ins().br_table(entry_idx, jt);

    for i in 0..count {
        let pkt = &slice[i];
        let pkt_pc = pkt.pc;

        // 1. Cycle header `pkt_entry_blks[i]`
        fb.switch_to_block(pkt_entry_blks[i]);
        let pc_const = fb.ins().iconst(I32, i64::from(pkt_pc));
        fb.def_var(v_pc, pc_const);

        let cur_cyc = fb.use_var(v_cyc);
        let cur_lim = fb.use_var(v_limit);
        let at_lim = fb
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, cur_cyc, cur_lim);
        let after_lim = fb.create_block();
        fb.ins().brif(at_lim, ret_cont_blk, &[], after_lim, &[]);
        fb.switch_to_block(after_lim);
        fb.seal_block(after_lim);

        env.emit_commit_wb_step(&mut fb, ret_fb_blk);

        let cur_brc = fb.use_var(v_brc);
        let has_br = fb.ins().icmp_imm(IntCC::NotEqual, cur_brc, 0);
        let check_br_blk = fb.create_block();
        let check_irq_blk = fb.create_block();
        fb.ins().brif(has_br, check_br_blk, &[], check_irq_blk, &[]);

        fb.switch_to_block(check_br_blk);
        fb.seal_block(check_br_blk);
        let cyc_br = fb.use_var(v_cyc);
        let br_call = fb.ins().call(env.refs.hlp_apply_br, &[env.ctx_ptr, cyc_br]);
        let br_res = fb.inst_results(br_call)[0];
        let brc8 = fb
            .ins()
            .load(I8, MemFlags::trusted(), env.cpu_ptr, OFF_CPU_BR_COUNT);
        let brc32 = fb.ins().uextend(I32, brc8);
        fb.def_var(v_brc, brc32);
        let landed_flag = fb.ins().ushr_imm(br_res, 32);
        let did_land = fb.ins().icmp_imm(IntCC::NotEqual, landed_flag, 0);
        let br_landed_blk = fb.create_block();
        fb.ins()
            .brif(did_land, br_landed_blk, &[], check_irq_blk, &[]);

        fb.switch_to_block(br_landed_blk);
        fb.seal_block(br_landed_blk);
        let landed_pc = fb.ins().ireduce(I32, br_res);
        fb.def_var(v_pc, landed_pc);
        fb.ins().jump(dispatch_pc_blk, &[]);

        fb.switch_to_block(check_irq_blk);
        fb.seal_block(check_irq_blk);
        let cur_brc2 = fb.use_var(v_brc);
        let brc_zero = fb.ins().icmp_imm(IntCC::Equal, cur_brc2, 0);
        let irq_test_blk = fb.create_block();
        fb.ins()
            .brif(brc_zero, irq_test_blk, &[], pkt_body_blks[i], &[]);

        fb.switch_to_block(irq_test_blk);
        fb.seal_block(irq_test_blk);
        let csr = load_ctrl(&mut fb, env.cpu_ptr, C674xCtrlReg::Csr);
        let ifr = load_ctrl(&mut fb, env.cpu_ptr, C674xCtrlReg::Ifr);
        let ier = load_ctrl(&mut fb, env.cpu_ptr, C674xCtrlReg::Ier);
        let gie = fb.ins().band_imm(csr, 1);
        let masked_irq = fb.ins().band(ifr, ier);
        let pend = fb.ins().band_imm(masked_irq, 0xfff0);
        let gie_nz = fb.ins().icmp_imm(IntCC::NotEqual, gie, 0);
        let pend_nz = fb.ins().icmp_imm(IntCC::NotEqual, pend, 0);
        let irq_rdy = fb.ins().band(gie_nz, pend_nz);
        fb.ins()
            .brif(irq_rdy, ret_cont_blk, &[], pkt_body_blks[i], &[]);

        // 2. Packet body `pkt_body_blks[i]`
        fb.switch_to_block(pkt_body_blks[i]);
        let body_pc = fb.ins().iconst(I32, i64::from(pkt_pc));
        fb.def_var(v_pc, body_pc);

        if pkt.has_ctrl != 0 {
            let cci = &cold_insns[pkt.ctrl_cold_idx as usize];
            if cci.pred_reg >= 0 && cci.loop_kind != 3 {
                fb.ins().jump(ret_fb_blk, &[]);
                continue;
            }
        }

        let cur_pkts = fb.use_var(v_pkts);
        let next_pkts = fb.ins().iadd_imm(cur_pkts, 1);
        fb.def_var(v_pkts, next_pkts);

        let (e1, v_slow_dirty) = emit_ops_list(
            &mut fb,
            &mut vars,
            &env,
            &pkt.ops[..usize::from(pkt.op_count)],
            pkt_pc,
            ret_status_blk,
        );
        env.emit_commit_e1(&mut fb, &e1, pkt_pc, ret_status_blk);

        if pkt.has_ctrl != 0 {
            env.sync_to_cpu(&mut fb, Some(body_pc));
            let hc_v = fb.ins().iconst(I32, i64::from(pkt.has_ctrl));
            let ci_v = fb.ins().iconst(I32, i64::from(pkt.ctrl_cold_idx));
            let npc_v = fb.ins().iconst(I32, i64::from(pkt.next_pc));
            let sp_v = fb.ins().iconst(I32, i64::from(pkt.span));
            let call = fb.ins().call(
                env.refs.rt_handle_ctrl,
                &[env.ctx_ptr, hc_v, ci_v, npc_v, sp_v],
            );
            let rc = fb.inst_results(call)[0];
            fb.ins().return_(&[rc]);
        } else {
            let cur_c = fb.use_var(v_cyc);
            let cur_a = fb.use_var(v_active);
            let next_cyc = fb.ins().iadd_imm(cur_c, 1);
            let next_act = fb.ins().iadd_imm(cur_a, 1);
            fb.def_var(v_cyc, next_cyc);
            fb.def_var(v_active, next_act);
            let next_pc_v = fb.ins().iconst(I32, i64::from(pkt.next_pc));
            fb.def_var(v_pc, next_pc_v);

            if pkt.span > 1 {
                let nop_v = fb.ins().iconst(I32, i64::from(pkt.span - 1));
                fb.def_var(v_nop, nop_v);
            }

            if let Some(vsd) = v_slow_dirty {
                let sd_v = fb.use_var(vsd);
                let sd_nz = fb.ins().icmp_imm(IntCC::NotEqual, sd_v, 0);
                let sd_exit_blk = fb.create_block();
                let cont_blk = fb.create_block();
                fb.ins().brif(sd_nz, sd_exit_blk, &[], cont_blk, &[]);

                fb.switch_to_block(sd_exit_blk);
                fb.seal_block(sd_exit_blk);
                if pkt.span > 1 {
                    let nop_val = fb.use_var(v_nop);
                    fb.ins()
                        .store(MemFlags::trusted(), nop_val, env.cpu_ptr, OFF_CPU_NOP);
                }
                fb.ins().jump(ret_fb_blk, &[]);

                fb.switch_to_block(cont_blk);
                fb.seal_block(cont_blk);
            }

            if pkt.span > 1 {
                fb.ins().jump(nop_loop_blk, &[]);
            } else if i + 1 < count && pkt.next_pc == slice[i + 1].pc {
                fb.ins().jump(pkt_entry_blks[i + 1], &[]);
            } else {
                fb.ins().jump(ret_cont_blk, &[]);
            }
        }
    }

    // Shared `nop_loop_blk`
    let nop_slow_exit = fb.create_block();
    let after_nop_blk = fb.create_block();

    fb.switch_to_block(nop_loop_blk);
    let nl_cyc = fb.use_var(v_cyc);
    let nl_lim = fb.use_var(v_limit);
    let nop_at_lim = fb
        .ins()
        .icmp(IntCC::UnsignedGreaterThanOrEqual, nl_cyc, nl_lim);
    let nop_lim_exit = fb.create_block();
    let nop_step_blk = fb.create_block();
    fb.ins()
        .brif(nop_at_lim, nop_lim_exit, &[], nop_step_blk, &[]);

    fb.switch_to_block(nop_lim_exit);
    fb.seal_block(nop_lim_exit);
    let cur_nop_l = fb.use_var(v_nop);
    fb.ins()
        .store(MemFlags::trusted(), cur_nop_l, env.cpu_ptr, OFF_CPU_NOP);
    fb.ins().jump(ret_cont_blk, &[]);

    fb.switch_to_block(nop_step_blk);
    fb.seal_block(nop_step_blk);
    env.emit_commit_wb_step(&mut fb, nop_slow_exit);

    let nl_brc = fb.use_var(v_brc);
    let nop_has_br = fb.ins().icmp_imm(IntCC::NotEqual, nl_brc, 0);
    let nop_br_blk = fb.create_block();
    let nop_adv_blk = fb.create_block();
    fb.ins().brif(nop_has_br, nop_br_blk, &[], nop_adv_blk, &[]);

    fb.switch_to_block(nop_br_blk);
    fb.seal_block(nop_br_blk);
    let nl_cyc_br = fb.use_var(v_cyc);
    let nl_brc_one = fb.ins().icmp_imm(IntCC::Equal, nl_brc, 1);
    let nop_br1_blk = fb.create_block();
    let nop_brm_blk = fb.create_block();
    let nop_landed_blk = fb.create_block();
    fb.append_block_param(nop_landed_blk, I32);
    fb.ins()
        .brif(nl_brc_one, nop_br1_blk, &[], nop_brm_blk, &[]);

    fb.switch_to_block(nop_br1_blk);
    fb.seal_block(nop_br1_blk);
    let nbr0_cyc = fb
        .ins()
        .load(I64, MemFlags::trusted(), env.cpu_ptr, OFF_CPU_BR_CYCLE);
    let nbr0_hit = fb.ins().icmp(IntCC::Equal, nbr0_cyc, nl_cyc_br);
    let nop_br1_hit = fb.create_block();
    fb.ins().brif(nbr0_hit, nop_br1_hit, &[], nop_adv_blk, &[]);

    fb.switch_to_block(nop_br1_hit);
    fb.seal_block(nop_br1_hit);
    let nbr0_tgt = fb
        .ins()
        .load(I32, MemFlags::trusted(), env.cpu_ptr, OFF_CPU_BR_TARGET);
    let zero8 = fb.ins().iconst(I8, 0);
    fb.ins()
        .store(MemFlags::trusted(), zero8, env.cpu_ptr, OFF_CPU_BR_COUNT);
    fb.def_var(v_brc, zero32);
    fb.ins().jump(nop_landed_blk, &[nbr0_tgt.into()]);

    fb.switch_to_block(nop_brm_blk);
    fb.seal_block(nop_brm_blk);
    let nbr_call = fb
        .ins()
        .call(env.refs.hlp_apply_br, &[env.ctx_ptr, nl_cyc_br]);
    let nbr_res = fb.inst_results(nbr_call)[0];
    let nbrc8 = fb
        .ins()
        .load(I8, MemFlags::trusted(), env.cpu_ptr, OFF_CPU_BR_COUNT);
    let nbrc32 = fb.ins().uextend(I32, nbrc8);
    fb.def_var(v_brc, nbrc32);
    let nlanded_flag = fb.ins().ushr_imm(nbr_res, 32);
    let ndid_land = fb.ins().icmp_imm(IntCC::NotEqual, nlanded_flag, 0);
    let nlanded_pc = fb.ins().ireduce(I32, nbr_res);
    fb.ins().brif(
        ndid_land,
        nop_landed_blk,
        &[nlanded_pc.into()],
        nop_adv_blk,
        &[],
    );

    fb.switch_to_block(nop_landed_blk);
    fb.seal_block(nop_landed_blk);
    let landed_pc_v = fb.block_params(nop_landed_blk)[0];
    fb.def_var(v_pc, landed_pc_v);
    fb.def_var(v_nop, zero32);
    fb.ins().jump(dispatch_pc_blk, &[]);

    fb.switch_to_block(nop_adv_blk);
    fb.seal_block(nop_adv_blk);
    let nl_wbm = fb.use_var(v_wbm);
    let nl_brc2 = fb.use_var(v_brc);
    let wbm_z = fb.ins().icmp_imm(IntCC::Equal, nl_wbm, 0);
    let brc_le1 = fb
        .ins()
        .icmp_imm(IntCC::UnsignedLessThanOrEqual, nl_brc2, 1);
    let can_fast_skip = fb.ins().band(wbm_z, brc_le1);
    let fast_skip_blk = fb.create_block();
    let one_skip_blk = fb.create_block();
    let nop_check_done = fb.create_block();
    fb.ins()
        .brif(can_fast_skip, fast_skip_blk, &[], one_skip_blk, &[]);

    fb.switch_to_block(fast_skip_blk);
    fb.seal_block(fast_skip_blk);
    let fs_lim = fb.use_var(v_limit);
    let fs_cyc = fb.use_var(v_cyc);
    let fs_act = fb.use_var(v_active);
    let fs_nop = fb.use_var(v_nop);
    let rem_cyc = fb.ins().isub(fs_lim, fs_cyc);
    let nop64 = fb.ins().uextend(I64, fs_nop);
    let skip_lt = fb.ins().icmp(IntCC::UnsignedLessThan, nop64, rem_cyc);
    let base_skip64 = fb.ins().select(skip_lt, nop64, rem_cyc);
    let fs_has_br1 = fb.ins().icmp_imm(IntCC::NotEqual, nl_brc2, 0);
    let fs_clamp_br_blk = fb.create_block();
    let fs_apply_blk = fb.create_block();
    fb.append_block_param(fs_apply_blk, I64);
    fb.ins().brif(
        fs_has_br1,
        fs_clamp_br_blk,
        &[],
        fs_apply_blk,
        &[base_skip64.into()],
    );

    fb.switch_to_block(fs_clamp_br_blk);
    fb.seal_block(fs_clamp_br_blk);
    let br0_c = fb
        .ins()
        .load(I64, MemFlags::trusted(), env.cpu_ptr, OFF_CPU_BR_CYCLE);
    let br0_future = fb.ins().icmp(IntCC::UnsignedGreaterThan, br0_c, fs_cyc);
    let dist_raw = fb.ins().isub(br0_c, fs_cyc);
    let one64 = fb.ins().iconst(I64, 1);
    let br_dist = fb.ins().select(br0_future, dist_raw, one64);
    let dist_lt = fb.ins().icmp(IntCC::UnsignedLessThan, br_dist, base_skip64);
    let clamped_skip = fb.ins().select(dist_lt, br_dist, base_skip64);
    fb.ins().jump(fs_apply_blk, &[clamped_skip.into()]);

    fb.switch_to_block(fs_apply_blk);
    fb.seal_block(fs_apply_blk);
    let skip64 = fb.block_params(fs_apply_blk)[0];
    let skip32 = fb.ins().ireduce(I32, skip64);
    let new_nop_f = fb.ins().isub(fs_nop, skip32);
    let new_cyc_f = fb.ins().iadd(fs_cyc, skip64);
    let new_act_f = fb.ins().iadd(fs_act, skip64);
    fb.def_var(v_nop, new_nop_f);
    fb.def_var(v_cyc, new_cyc_f);
    fb.def_var(v_active, new_act_f);
    fb.ins().jump(nop_check_done, &[]);

    fb.switch_to_block(one_skip_blk);
    fb.seal_block(one_skip_blk);
    let os_nop = fb.use_var(v_nop);
    let os_cyc = fb.use_var(v_cyc);
    let os_act = fb.use_var(v_active);
    let new_nop_1 = fb.ins().iadd_imm(os_nop, -1);
    let new_cyc_1 = fb.ins().iadd_imm(os_cyc, 1);
    let new_act_1 = fb.ins().iadd_imm(os_act, 1);
    fb.def_var(v_nop, new_nop_1);
    fb.def_var(v_cyc, new_cyc_1);
    fb.def_var(v_active, new_act_1);
    fb.ins().jump(nop_check_done, &[]);

    fb.switch_to_block(nop_check_done);
    fb.seal_block(nop_check_done);
    let ncd_nop = fb.use_var(v_nop);
    let more_nop = fb.ins().icmp_imm(IntCC::NotEqual, ncd_nop, 0);
    fb.ins()
        .brif(more_nop, nop_loop_blk, &[], after_nop_blk, &[]);

    fb.switch_to_block(nop_slow_exit);
    fb.seal_block(nop_slow_exit);
    let cur_nop_s = fb.use_var(v_nop);
    fb.ins()
        .store(MemFlags::trusted(), cur_nop_s, env.cpu_ptr, OFF_CPU_NOP);
    fb.ins().jump(ret_fb_blk, &[]);

    // `after_nop_blk`
    fb.switch_to_block(after_nop_blk);
    fb.seal_block(after_nop_blk);
    let an_cyc = fb.use_var(v_cyc);
    let an_lim_v = fb.use_var(v_limit);
    let an_lim = fb
        .ins()
        .icmp(IntCC::UnsignedGreaterThanOrEqual, an_cyc, an_lim_v);
    let an_wb_blk = fb.create_block();
    fb.ins().brif(an_lim, ret_cont_blk, &[], an_wb_blk, &[]);

    fb.switch_to_block(an_wb_blk);
    fb.seal_block(an_wb_blk);
    env.emit_commit_wb_step(&mut fb, ret_fb_blk);
    let an_brc = fb.use_var(v_brc);
    let an_has_br = fb.ins().icmp_imm(IntCC::NotEqual, an_brc, 0);
    let an_br_blk = fb.create_block();
    fb.ins()
        .brif(an_has_br, an_br_blk, &[], dispatch_pc_blk, &[]);

    fb.switch_to_block(an_br_blk);
    fb.seal_block(an_br_blk);
    let an_cyc_br = fb.use_var(v_cyc);
    let an_brc_one = fb.ins().icmp_imm(IntCC::Equal, an_brc, 1);
    let an_br1_blk = fb.create_block();
    let an_brm_blk = fb.create_block();
    let an_landed_blk = fb.create_block();
    fb.append_block_param(an_landed_blk, I32);
    fb.ins().brif(an_brc_one, an_br1_blk, &[], an_brm_blk, &[]);

    fb.switch_to_block(an_br1_blk);
    fb.seal_block(an_br1_blk);
    let abr0_cyc = fb
        .ins()
        .load(I64, MemFlags::trusted(), env.cpu_ptr, OFF_CPU_BR_CYCLE);
    let abr0_hit = fb.ins().icmp(IntCC::Equal, abr0_cyc, an_cyc_br);
    let an_br1_hit = fb.create_block();
    fb.ins()
        .brif(abr0_hit, an_br1_hit, &[], dispatch_pc_blk, &[]);

    fb.switch_to_block(an_br1_hit);
    fb.seal_block(an_br1_hit);
    let abr0_tgt = fb
        .ins()
        .load(I32, MemFlags::trusted(), env.cpu_ptr, OFF_CPU_BR_TARGET);
    let an_zero8 = fb.ins().iconst(I8, 0);
    fb.ins()
        .store(MemFlags::trusted(), an_zero8, env.cpu_ptr, OFF_CPU_BR_COUNT);
    fb.def_var(v_brc, zero32);
    fb.ins().jump(an_landed_blk, &[abr0_tgt.into()]);

    fb.switch_to_block(an_brm_blk);
    fb.seal_block(an_brm_blk);
    let abr_call = fb
        .ins()
        .call(env.refs.hlp_apply_br, &[env.ctx_ptr, an_cyc_br]);
    let abr_res = fb.inst_results(abr_call)[0];
    let abrc8 = fb
        .ins()
        .load(I8, MemFlags::trusted(), env.cpu_ptr, OFF_CPU_BR_COUNT);
    let abrc32 = fb.ins().uextend(I32, abrc8);
    fb.def_var(v_brc, abrc32);
    let alanded_flag = fb.ins().ushr_imm(abr_res, 32);
    let adid_land = fb.ins().icmp_imm(IntCC::NotEqual, alanded_flag, 0);
    let alanded_pc = fb.ins().ireduce(I32, abr_res);
    fb.ins().brif(
        adid_land,
        an_landed_blk,
        &[alanded_pc.into()],
        dispatch_pc_blk,
        &[],
    );

    fb.switch_to_block(an_landed_blk);
    fb.seal_block(an_landed_blk);
    let an_landed_pc_v = fb.block_params(an_landed_blk)[0];
    fb.def_var(v_pc, an_landed_pc_v);
    fb.ins().jump(dispatch_pc_blk, &[]);

    // `dispatch_pc_blk`
    fb.switch_to_block(dispatch_pc_blk);
    let d_brc = fb.use_var(v_brc);
    let d_brc_zero = fb.ins().icmp_imm(IntCC::Equal, d_brc, 0);
    let d_irq_blk = fb.create_block();
    let d_lookup_blk = fb.create_block();
    fb.ins().brif(d_brc_zero, d_irq_blk, &[], d_lookup_blk, &[]);

    fb.switch_to_block(d_irq_blk);
    fb.seal_block(d_irq_blk);
    let d_csr = load_ctrl(&mut fb, env.cpu_ptr, C674xCtrlReg::Csr);
    let d_ifr = load_ctrl(&mut fb, env.cpu_ptr, C674xCtrlReg::Ifr);
    let d_ier = load_ctrl(&mut fb, env.cpu_ptr, C674xCtrlReg::Ier);
    let d_gie = fb.ins().band_imm(d_csr, 1);
    let d_irq_m = fb.ins().band(d_ifr, d_ier);
    let d_pend = fb.ins().band_imm(d_irq_m, 0xfff0);
    let d_gie_nz = fb.ins().icmp_imm(IntCC::NotEqual, d_gie, 0);
    let d_pend_nz = fb.ins().icmp_imm(IntCC::NotEqual, d_pend, 0);
    let d_irq_rdy = fb.ins().band(d_gie_nz, d_pend_nz);
    fb.ins()
        .brif(d_irq_rdy, ret_cont_blk, &[], d_lookup_blk, &[]);

    fb.switch_to_block(d_lookup_blk);
    fb.seal_block(d_lookup_blk);
    let d_pc = fb.use_var(v_pc);
    let d_l2_base = fb
        .ins()
        .load(I32, MemFlags::trusted(), env.ctx_ptr, OFF_CTX_L2_BASE);
    let d_l2_size = fb
        .ins()
        .load(I32, MemFlags::trusted(), env.ctx_ptr, OFF_CTX_L2_SIZE);
    let d_off = fb.ins().isub(d_pc, d_l2_base);
    let d_lt = fb.ins().icmp(IntCC::UnsignedLessThan, d_off, d_l2_size);
    let d_odd = fb.ins().band_imm(d_off, 1);
    let d_even = fb.ins().icmp_imm(IntCC::Equal, d_odd, 0);
    let d_in_l2 = fb.ins().band(d_lt, d_even);
    let d_tab_blk = fb.create_block();
    fb.ins().brif(d_in_l2, d_tab_blk, &[], ret_cont_blk, &[]);

    fb.switch_to_block(d_tab_blk);
    fb.seal_block(d_tab_blk);
    let hw32 = fb.ins().ushr_imm(d_off, 1);
    let hw_idx = fb.ins().uextend(ptr_ty, hw32);
    let tab_ptr = fb.ins().load(
        ptr_ty,
        MemFlags::trusted(),
        env.ctx_ptr,
        OFF_CTX_PC_TO_CHUNK,
    );
    let tab_byte = fb.ins().ishl_imm(hw_idx, 2);
    let tab_addr = fb.ins().iadd(tab_ptr, tab_byte);
    let tab_entry = fb.ins().load(I32, MemFlags::trusted(), tab_addr, 0);
    let entry_cid = fb.ins().ushr_imm(tab_entry, 16);
    let same_chunk = fb.ins().icmp_imm(IntCC::Equal, entry_cid, chunk_id as i64);
    let d_jump_blk = fb.create_block();
    fb.ins()
        .brif(same_chunk, d_jump_blk, &[], ret_cont_blk, &[]);

    fb.switch_to_block(d_jump_blk);
    fb.seal_block(d_jump_blk);
    let local_idx = fb.ins().band_imm(tab_entry, 0xffff);
    let default_call2 = fb.func.dfg.block_call(ret_cont_blk, &[]);
    let body_calls2: Vec<_> = pkt_body_blks
        .iter()
        .map(|&b| fb.func.dfg.block_call(b, &[]))
        .collect();
    let jt2 = fb.create_jump_table(JumpTableData::new(default_call2, &body_calls2));
    fb.ins().br_table(local_idx, jt2);

    // Return blocks
    fb.switch_to_block(ret_cont_blk);
    let rc_pc = fb.use_var(v_pc);
    env.sync_to_cpu(&mut fb, Some(rc_pc));
    let rc_cont = fb.ins().iconst(I32, i64::from(RET_CONTINUE));
    fb.ins().return_(&[rc_cont]);

    fb.switch_to_block(ret_fb_blk);
    let rf_pc = fb.use_var(v_pc);
    env.sync_to_cpu(&mut fb, Some(rf_pc));
    let rc_fb = fb.ins().iconst(I32, i64::from(RET_FALLBACK));
    fb.ins().return_(&[rc_fb]);

    fb.switch_to_block(ret_status_blk);
    let rs_pc = fb.use_var(v_pc);
    env.sync_to_cpu(&mut fb, Some(rs_pc));
    let rc_st = fb.ins().iconst(I32, i64::from(RET_STATUS));
    fb.ins().return_(&[rc_st]);

    fb.seal_all_blocks();
    fb.finalize();

    module
        .define_function(func_id, &mut ctx)
        .map_err(|e| format!("fn: {e:?}"))?;
    module.clear_context(&mut ctx);
    Ok(func_id)
}

// ---- Steady-State SPLOOP Kernel Compiler ----

/// Compiles one discovered steady-state `SPLOOP` / `SPLOOPD` / `SPLOOPW` kernel.
#[allow(clippy::too_many_lines)]
fn compile_sploop(
    module: &mut JITModule,
    fb_ctx: &mut FunctionBuilderContext,
    ptr_ty: Type,
    ids: &RuntimeIds,
    sploop_idx: usize,
    sl: &DiscoveredSploop,
) -> Result<FuncId, String> {
    let cc = module.isa().default_call_conv();
    let name = format!("c674x_sploop_{sploop_idx}");
    let sig = make_sig(cc, &[ptr_ty], &[I32]);
    let func_id = module
        .declare_function(&name, Linkage::Local, &sig)
        .map_err(|e| e.to_string())?;

    let mut ctx = module.make_context();
    ctx.func.signature = sig;

    let mut fb = FunctionBuilder::new(&mut ctx.func, fb_ctx);
    let mut vars = VarAlloc::new();
    let refs = ids.import_into(module, &mut fb);

    let ii = usize::from(sl.ii);
    let entry_blk = fb.create_block();
    fb.append_block_params_for_function_params(entry_blk);

    let ret_cont_blk = fb.create_block();
    let ret_fb_blk = fb.create_block();
    let ret_status_blk = fb.create_block();
    let ph_blks: Vec<Block> = (0..ii).map(|_| fb.create_block()).collect();

    fb.switch_to_block(entry_blk);
    fb.seal_block(entry_blk);

    let ctx_ptr = fb.block_params(entry_blk)[0];
    let cpu_ptr = fb
        .ins()
        .load(ptr_ty, MemFlags::trusted(), ctx_ptr, OFF_CTX_CPU);
    let l2_ptr = fb
        .ins()
        .load(ptr_ty, MemFlags::trusted(), ctx_ptr, OFF_CTX_L2);

    let v_cyc = vars.declare(&mut fb, I64);
    let v_active = vars.declare(&mut fb, I64);
    let v_limit = vars.declare(&mut fb, I64);
    let v_wbm = vars.declare(&mut fb, I32);
    let v_t = vars.declare(&mut fb, I32);
    let v_ilc = vars.declare(&mut fb, I32);
    let v_ph = vars.declare(&mut fb, I32);

    let init_cyc = fb
        .ins()
        .load(I64, MemFlags::trusted(), cpu_ptr, OFF_CPU_CYCLE);
    let init_active = fb
        .ins()
        .load(I64, MemFlags::trusted(), cpu_ptr, OFF_CPU_ACTIVE);
    let init_limit = fb
        .ins()
        .load(I64, MemFlags::trusted(), cpu_ptr, OFF_CPU_RUN_LIMIT);
    let init_wbm16 = fb
        .ins()
        .load(I16, MemFlags::trusted(), cpu_ptr, OFF_CPU_WB_MASK);
    let init_wbm = fb.ins().uextend(I32, init_wbm16);
    let init_t = fb.ins().load(I32, MemFlags::trusted(), cpu_ptr, OFF_LOOP_T);
    let init_ilc = fb
        .ins()
        .load(I32, MemFlags::trusted(), cpu_ptr, OFF_LOOP_ILC);
    let init_ph8 = fb.ins().load(I8, MemFlags::trusted(), cpu_ptr, OFF_LOOP_PH);
    let init_ph = fb.ins().uextend(I32, init_ph8);
    let kind8 = fb
        .ins()
        .load(I8, MemFlags::trusted(), cpu_ptr, OFF_LOOP_KIND);
    let kind32 = fb.ins().uextend(I32, kind8);

    fb.def_var(v_cyc, init_cyc);
    fb.def_var(v_active, init_active);
    fb.def_var(v_limit, init_limit);
    fb.def_var(v_wbm, init_wbm);
    fb.def_var(v_t, init_t);
    fb.def_var(v_ilc, init_ilc);
    fb.def_var(v_ph, init_ph);

    let env = EmitEnv {
        ptr_ty,
        ctx_ptr,
        cpu_ptr,
        l2_ptr,
        refs,
        v_cyc,
        v_active,
        v_pkts: None,
        v_limit,
        v_wbm,
        v_brc: None,
    };

    let default_call = fb.func.dfg.block_call(ret_fb_blk, &[]);
    let ph_calls: Vec<_> = ph_blks
        .iter()
        .map(|&b| fb.func.dfg.block_call(b, &[]))
        .collect();
    let jt = fb.create_jump_table(JumpTableData::new(default_call, &ph_calls));
    fb.ins().br_table(init_ph, jt);

    for ph in 0..ii {
        let is_last = ph + 1 == ii;
        let next_ph = if is_last { 0 } else { ph + 1 };

        fb.switch_to_block(ph_blks[ph]);
        let ph_c = fb.ins().iconst(I32, ph as i64);
        fb.def_var(v_ph, ph_c);

        let ph_cyc = fb.use_var(v_cyc);
        let ph_lim = fb.use_var(v_limit);
        let at_lim = fb
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, ph_cyc, ph_lim);
        let after_lim = fb.create_block();
        fb.ins().brif(at_lim, ret_cont_blk, &[], after_lim, &[]);
        fb.switch_to_block(after_lim);
        fb.seal_block(after_lim);

        env.emit_commit_wb_step(&mut fb, ret_fb_blk);

        if sl.has_cold {
            let brc = fb
                .ins()
                .load(I8, MemFlags::trusted(), env.cpu_ptr, OFF_CPU_BR_COUNT);
            let brc_nz = fb.ins().icmp_imm(IntCC::NotEqual, brc, 0);
            let no_br = fb.create_block();
            fb.ins().brif(brc_nz, ret_fb_blk, &[], no_br, &[]);
            fb.switch_to_block(no_br);
            fb.seal_block(no_br);
        }

        let op_cnt = usize::from(sl.phase_counts[ph]);
        let (e1, v_slow_dirty) = emit_ops_list(
            &mut fb,
            &mut vars,
            &env,
            &sl.phase_ops[ph][..op_cnt],
            sl.body_start_pc,
            ret_status_blk,
        );

        if is_last {
            let is_kind3 = fb.ins().icmp_imm(IntCC::Equal, kind32, 3);
            let v_spw_ok = vars.declare(&mut fb, I32);
            let one32 = fb.ins().iconst(I32, 1);
            fb.def_var(v_spw_ok, one32);

            let eval_spw_blk = fb.create_block();
            let after_spw_eval = fb.create_block();
            fb.ins()
                .brif(is_kind3, eval_spw_blk, &[], after_spw_eval, &[]);

            fb.switch_to_block(eval_spw_blk);
            fb.seal_block(eval_spw_blk);
            let pr8 = fb
                .ins()
                .load(I8, MemFlags::trusted(), env.cpu_ptr, OFF_LOOP_PRED_REG);
            let pr_neg = fb.ins().icmp_imm(IntCC::SignedLessThan, pr8, 0);
            let read_pr_blk = fb.create_block();
            fb.ins().brif(pr_neg, after_spw_eval, &[], read_pr_blk, &[]);

            fb.switch_to_block(read_pr_blk);
            fb.seal_block(read_pr_blk);
            let pr_idx = fb.ins().uextend(ptr_ty, pr8);
            let gpr_base = fb.ins().iadd_imm(env.cpu_ptr, i64::from(OFF_CPU_GPR));
            let pr_off = fb.ins().ishl_imm(pr_idx, 2);
            let gpr_addr = fb.ins().iadd(gpr_base, pr_off);
            let pr_val = fb.ins().load(I32, MemFlags::trusted(), gpr_addr, 0);
            let pr_nz_b = fb.ins().icmp_imm(IntCC::NotEqual, pr_val, 0);
            let pr_nz = fb.ins().uextend(I32, pr_nz_b);
            let pinv8 = fb
                .ins()
                .load(I8, MemFlags::trusted(), env.cpu_ptr, OFF_LOOP_PRED_INV);
            let pinv = fb.ins().uextend(I32, pinv8);
            let cond_val = fb.ins().bxor(pr_nz, pinv);
            fb.def_var(v_spw_ok, cond_val);
            fb.ins().jump(after_spw_eval, &[]);

            fb.switch_to_block(after_spw_eval);
            fb.seal_block(after_spw_eval);

            env.emit_commit_e1(&mut fb, &e1, sl.body_start_pc, ret_status_blk);

            let term_blk = fb.create_block();
            let keep_going_blk = fb.create_block();

            let spw_term_chk = fb.create_block();
            let ilc_chk = fb.create_block();
            fb.ins().brif(is_kind3, spw_term_chk, &[], ilc_chk, &[]);

            fb.switch_to_block(spw_term_chk);
            fb.seal_block(spw_term_chk);
            let spw_v = fb.use_var(v_spw_ok);
            let spw_false = fb.ins().icmp_imm(IntCC::Equal, spw_v, 0);
            fb.ins().brif(spw_false, term_blk, &[], keep_going_blk, &[]);

            fb.switch_to_block(ilc_chk);
            fb.seal_block(ilc_chk);
            let is_kind1 = fb.ins().icmp_imm(IntCC::Equal, kind32, 1);
            let is_kind2 = fb.ins().icmp_imm(IntCC::Equal, kind32, 2);
            let cur_t = fb.use_var(v_t);
            let t_ge3 = fb.ins().icmp_imm(IntCC::SignedGreaterThanOrEqual, cur_t, 3);
            let k2_and_t = fb.ins().band(is_kind2, t_ge3);
            let do_ilc = fb.ins().bor(is_kind1, k2_and_t);
            let ilc_body_blk = fb.create_block();
            fb.ins()
                .brif(do_ilc, ilc_body_blk, &[], keep_going_blk, &[]);

            fb.switch_to_block(ilc_body_blk);
            fb.seal_block(ilc_body_blk);
            let t_lt_3pii = fb
                .ins()
                .icmp_imm(IntCC::SignedLessThan, cur_t, 3 + ii as i64);
            let reload_ilc_cond = fb.ins().band(is_kind2, t_lt_3pii);
            let reload_ilc_blk = fb.create_block();
            let dec_ilc_blk = fb.create_block();
            fb.ins()
                .brif(reload_ilc_cond, reload_ilc_blk, &[], dec_ilc_blk, &[]);

            fb.switch_to_block(reload_ilc_blk);
            fb.seal_block(reload_ilc_blk);
            let pipe_ilc = fb
                .ins()
                .load(I32, MemFlags::trusted(), env.cpu_ptr, OFF_CPU_PIPE_ILC);
            fb.def_var(v_ilc, pipe_ilc);
            fb.ins().jump(dec_ilc_blk, &[]);

            fb.switch_to_block(dec_ilc_blk);
            fb.seal_block(dec_ilc_blk);
            let ilc_val = fb.use_var(v_ilc);
            let ilc_gt0 = fb.ins().icmp_imm(IntCC::UnsignedGreaterThan, ilc_val, 0);
            let ilc_dec_blk = fb.create_block();
            fb.ins().brif(ilc_gt0, ilc_dec_blk, &[], term_blk, &[]);

            fb.switch_to_block(ilc_dec_blk);
            fb.seal_block(ilc_dec_blk);
            let dec_ilc = fb.ins().iadd_imm(ilc_val, -1);
            fb.def_var(v_ilc, dec_ilc);
            fb.ins().store(
                MemFlags::trusted(),
                dec_ilc,
                env.cpu_ptr,
                ctrl_off(C674xCtrlReg::Ilc),
            );
            fb.ins()
                .store(MemFlags::trusted(), dec_ilc, env.cpu_ptr, OFF_CPU_PIPE_ILC);
            fb.ins().jump(keep_going_blk, &[]);

            // Termination detected on last phase
            fb.switch_to_block(term_blk);
            fb.seal_block(term_blk);
            let term_t = fb.use_var(v_t);
            let ii_v = fb.ins().iconst(I32, ii as i64);
            let fi = fb.ins().sdiv(term_t, ii_v);
            let fi_mul = fb.ins().imul_imm(fi, ii as i64);
            let de_cand = fb.ins().iadd_imm(fi_mul, i64::from(sl.dynlen) - 1);
            let de_gt = fb.ins().icmp(IntCC::SignedGreaterThan, de_cand, term_t);
            let de_counted = fb.ins().select(de_gt, de_cand, term_t);
            // SPLOOPW (kind == 3) has no hardware epilog: drain_end = term_t.
            let de = fb.ins().select(is_kind3, term_t, de_counted);
            let first_post_counted = fb.ins().iadd_imm(term_t, 1 + i64::from(sl.fetch_delay));
            let first_post_spw = fb.ins().iadd_imm(term_t, 1);
            let first_post = fb
                .ins()
                .select(is_kind3, first_post_spw, first_post_counted);
            fb.ins()
                .store(MemFlags::trusted(), fi, env.cpu_ptr, OFF_LOOP_FINAL_ITER);
            fb.ins()
                .store(MemFlags::trusted(), de, env.cpu_ptr, OFF_LOOP_DRAIN_END);
            fb.ins().store(
                MemFlags::trusted(),
                first_post,
                env.cpu_ptr,
                OFF_LOOP_FIRST_POST,
            );

            let zero32 = fb.ins().iconst(I32, 0);
            let t_next = fb.ins().iadd_imm(term_t, 1);
            let tc = fb.use_var(v_cyc);
            let ta = fb.use_var(v_active);
            let cyc_next = fb.ins().iadd_imm(tc, 1);
            let act_next = fb.ins().iadd_imm(ta, 1);
            fb.def_var(v_ph, zero32);
            fb.def_var(v_t, t_next);
            fb.def_var(v_cyc, cyc_next);
            fb.def_var(v_active, act_next);

            let done_now = fb.ins().icmp(IntCC::SignedGreaterThanOrEqual, term_t, de);
            let finish_loop_blk = fb.create_block();
            fb.ins()
                .brif(done_now, finish_loop_blk, &[], ret_fb_blk, &[]);

            fb.switch_to_block(finish_loop_blk);
            fb.seal_block(finish_loop_blk);
            let post_pc = fb.ins().iconst(I32, i64::from(sl.post_body_pc));
            fb.ins()
                .store(MemFlags::trusted(), post_pc, env.cpu_ptr, OFF_CPU_PC);
            let zero8 = fb.ins().iconst(I8, 0);
            fb.ins()
                .store(MemFlags::trusted(), zero8, env.cpu_ptr, OFF_LOOP_ACTIVE);
            let zero_ptr = fb.ins().iconst(ptr_ty, 0);
            fb.ins()
                .store(MemFlags::trusted(), zero_ptr, env.cpu_ptr, OFF_LOOP_TPL_PTR);
            fb.ins().jump(ret_cont_blk, &[]);

            fb.switch_to_block(keep_going_blk);
            fb.seal_block(keep_going_blk);
        } else {
            env.emit_commit_e1(&mut fb, &e1, sl.body_start_pc, ret_status_blk);
        }

        let bt = fb.use_var(v_t);
        let bc = fb.use_var(v_cyc);
        let ba = fb.use_var(v_active);
        let next_t = fb.ins().iadd_imm(bt, 1);
        let next_cyc = fb.ins().iadd_imm(bc, 1);
        let next_act = fb.ins().iadd_imm(ba, 1);
        let next_ph_v = fb.ins().iconst(I32, next_ph as i64);
        fb.def_var(v_t, next_t);
        fb.def_var(v_cyc, next_cyc);
        fb.def_var(v_active, next_act);
        fb.def_var(v_ph, next_ph_v);

        if let Some(vsd) = v_slow_dirty {
            let sd_v = fb.use_var(vsd);
            let sd_nz = fb.ins().icmp_imm(IntCC::NotEqual, sd_v, 0);
            fb.ins().brif(sd_nz, ret_fb_blk, &[], ph_blks[next_ph], &[]);
        } else {
            fb.ins().jump(ph_blks[next_ph], &[]);
        }
    }

    for &(blk, rc_const) in &[
        (ret_cont_blk, RET_CONTINUE),
        (ret_fb_blk, RET_FALLBACK),
        (ret_status_blk, RET_STATUS),
    ] {
        fb.switch_to_block(blk);
        let ph_v = fb.use_var(v_ph);
        let ph8 = fb.ins().ireduce(I8, ph_v);
        fb.ins()
            .store(MemFlags::trusted(), ph8, env.cpu_ptr, OFF_LOOP_PH);
        let t_v = fb.use_var(v_t);
        fb.ins()
            .store(MemFlags::trusted(), t_v, env.cpu_ptr, OFF_LOOP_T);
        let ilc_v = fb.use_var(v_ilc);
        fb.ins()
            .store(MemFlags::trusted(), ilc_v, env.cpu_ptr, OFF_LOOP_ILC);
        env.sync_to_cpu(&mut fb, None);
        let rc = fb.ins().iconst(I32, i64::from(rc_const));
        fb.ins().return_(&[rc]);
    }

    fb.seal_all_blocks();
    fb.finalize();

    module
        .define_function(func_id, &mut ctx)
        .map_err(|e| format!("fn: {e:?}"))?;
    module.clear_context(&mut ctx);
    Ok(func_id)
}

/// Compiles all discovered chunks and steady-state `SPLOOP` kernels into native
/// host machine code using Cranelift.
#[allow(clippy::too_many_lines)]
pub(crate) fn compile_image(disc: &DiscoveredImage) -> Result<CompiledModule, String> {
    let mut flag_builder = settings::builder();
    flag_builder
        .set("opt_level", "speed")
        .map_err(|e| e.to_string())?;
    let isa_builder = cranelift_native::builder().map_err(std::string::ToString::to_string)?;
    let isa = isa_builder
        .finish(settings::Flags::new(flag_builder))
        .map_err(|e| e.to_string())?;

    let mut jit_builder = JITBuilder::with_isa(isa, cranelift_module::default_libcall_names());
    jit_builder.symbol("jit_rt_commit_wb_slow", jit_rt_commit_wb_slow as *const u8);
    jit_builder.symbol("jit_rt_exec_cold", jit_rt_exec_cold as *const u8);
    jit_builder.symbol("jit_rt_handle_ctrl", jit_rt_handle_ctrl as *const u8);
    jit_builder.symbol("jit_rt_mmio_read", jit_rt_mmio_read as *const u8);
    jit_builder.symbol("jit_rt_store_cold", jit_rt_store_cold as *const u8);
    jit_builder.symbol("jit_rt_fp_slow_sp", jit_rt_fp_slow_sp as *const u8);
    jit_builder.symbol("jit_rt_fp_slow_dpsp", jit_rt_fp_slow_dpsp as *const u8);
    jit_builder.symbol("jit_rt_pipe_fault", jit_rt_pipe_fault as *const u8);

    let mut module = JITModule::new(jit_builder);
    let ptr_ty = module.target_config().pointer_type();
    let cc = module.isa().default_call_conv();

    let ids = RuntimeIds {
        rt_commit_wb_slow: module
            .declare_function(
                "jit_rt_commit_wb_slow",
                Linkage::Import,
                &make_sig(cc, &[ptr_ty], &[I32]),
            )
            .map_err(|e| e.to_string())?,
        rt_exec_cold: module
            .declare_function(
                "jit_rt_exec_cold",
                Linkage::Import,
                &make_sig(cc, &[ptr_ty, I32, I32], &[I32]),
            )
            .map_err(|e| e.to_string())?,
        rt_handle_ctrl: module
            .declare_function(
                "jit_rt_handle_ctrl",
                Linkage::Import,
                &make_sig(cc, &[ptr_ty, I32, I32, I32, I32], &[I32]),
            )
            .map_err(|e| e.to_string())?,
        rt_mmio_read: module
            .declare_function(
                "jit_rt_mmio_read",
                Linkage::Import,
                &make_sig(cc, &[ptr_ty, I32, I32], &[I64]),
            )
            .map_err(|e| e.to_string())?,
        rt_store_cold: module
            .declare_function(
                "jit_rt_store_cold",
                Linkage::Import,
                &make_sig(cc, &[ptr_ty, I32, I32, I64], &[I32]),
            )
            .map_err(|e| e.to_string())?,
        rt_fp_slow_sp: module
            .declare_function(
                "jit_rt_fp_slow_sp",
                Linkage::Import,
                &make_sig(cc, &[ptr_ty, I32, I32, I32, I32, I32, I32], &[I32]),
            )
            .map_err(|e| e.to_string())?,
        rt_fp_slow_dpsp: module
            .declare_function(
                "jit_rt_fp_slow_dpsp",
                Linkage::Import,
                &make_sig(cc, &[ptr_ty, I64, I32, I32], &[I32]),
            )
            .map_err(|e| e.to_string())?,
        rt_pipe_fault: module
            .declare_function(
                "jit_rt_pipe_fault",
                Linkage::Import,
                &make_sig(cc, &[ptr_ty, I32], &[]),
            )
            .map_err(|e| e.to_string())?,
        hlp_wb_commit: module
            .declare_function(
                "c674x_hlp_wb_commit",
                Linkage::Local,
                &make_sig(cc, &[ptr_ty, I64], &[I32]),
            )
            .map_err(|e| e.to_string())?,
        hlp_sched_gpr: module
            .declare_function(
                "c674x_hlp_sched_gpr",
                Linkage::Local,
                &make_sig(cc, &[ptr_ty, I64, I32, I32, I32, I32], &[I32]),
            )
            .map_err(|e| e.to_string())?,
        hlp_sched_br: module
            .declare_function(
                "c674x_hlp_sched_br",
                Linkage::Local,
                &make_sig(cc, &[ptr_ty, I64, I32], &[I32]),
            )
            .map_err(|e| e.to_string())?,
        hlp_apply_br: module
            .declare_function(
                "c674x_hlp_apply_br",
                Linkage::Local,
                &make_sig(cc, &[ptr_ty, I64], &[I64]),
            )
            .map_err(|e| e.to_string())?,
    };

    let mut fb_ctx = FunctionBuilderContext::new();
    compile_hlp_wb_commit(&mut module, &mut fb_ctx, ptr_ty, &ids)?;
    compile_hlp_sched_gpr(&mut module, &mut fb_ctx, ptr_ty, &ids)?;
    compile_hlp_sched_br(&mut module, &mut fb_ctx, ptr_ty, &ids)?;
    compile_hlp_apply_br(&mut module, &mut fb_ctx, ptr_ty, &ids)?;

    let mut chunk_ids = Vec::with_capacity(disc.chunks.len());
    for (cid, &range) in disc.chunks.iter().enumerate() {
        let fid = compile_chunk(
            &mut module,
            &mut fb_ctx,
            ptr_ty,
            &ids,
            cid,
            range,
            &disc.pkts,
            &disc.cold_insns,
        )?;
        chunk_ids.push(fid);
    }

    let mut sploop_ids = Vec::with_capacity(disc.sploops.len());
    for (sid, sl) in disc.sploops.iter().enumerate() {
        let fid = compile_sploop(&mut module, &mut fb_ctx, ptr_ty, &ids, sid, sl)?;
        sploop_ids.push(fid);
    }

    module.finalize_definitions().map_err(|e| e.to_string())?;

    let mut chunk_fns = Vec::with_capacity(chunk_ids.len());
    for fid in chunk_ids {
        let ptr = module.get_finalized_function(fid);
        // SAFETY: `fid` was compiled with signature `ChunkFn` and finalized above.
        let func: ChunkFn = unsafe { core::mem::transmute(ptr) };
        chunk_fns.push(func);
    }

    let mut sploop_fns = Vec::with_capacity(sploop_ids.len());
    for fid in sploop_ids {
        let ptr = module.get_finalized_function(fid);
        // SAFETY: `fid` was compiled with signature `SploopFn` and finalized above.
        let func: SploopFn = unsafe { core::mem::transmute(ptr) };
        sploop_fns.push(func);
    }

    Ok(CompiledModule {
        module: Some(module),
        chunk_fns,
        sploop_fns,
    })
}
