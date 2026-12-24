//! Clean-room freestanding Rust port of `sim/wasm/wasm_dsp_jit_bridge.c`.
//!
//! Exports packet/SPLOOP discovery, double-buffered SMC invalidation tables,
//! `__indirect_function_table` slot access, exact `#[repr(C)]` struct offsets
//! for `site/web/c674x_wasm_jit.js`, and all 18 direct WASM-to-WASM `rt_*`
//! runtime helpers.

use core::cell::{Cell, UnsafeCell};
use core::mem::{offset_of, size_of};

use ft891_sim_core::c674x::{
    C674xBus, C674xCpu, C674xCtrlReg, C674xDecodedPkt, C674xInsn, C674xLoopCycle, C674xOp,
    C674xOpKind, C674xSploopTpl, C674xStatus, C674xWbSlot, CODE_PG_WORDS, COLD_POOL_CAP,
    L2_HW_COUNT, LOOP_COLD_CAP, LOOP_MAX_CYC, LOOP_MAX_II, LOOP_MAX_OPS, LOOP_STEADY_CAP,
    OP_POOL_CAP, PKT_POOL_CAP, SPLOOP_CACHE_CAP, reg_b,
};
use ft891_sim_core::dsp_board::{
    C674xAotHook, DSP_L2_BASE, DSP_L2_END, DSP_L2_SIZE, DspBoardState, DspBus,
};

use crate::dsp_board_mut;

const DISC_MAX_PKTS: usize = PKT_POOL_CAP;
const DISC_MAX_OPS: usize = OP_POOL_CAP;
const DISC_MAX_COLD: usize = COLD_POOL_CAP;
const DISC_MAX_SPLOOPS: usize = SPLOOP_CACHE_CAP;
const DISC_Q_CAP: usize = 8192;
const DISC_HW_MASK_W: usize = L2_HW_COUNT / 64;

/// Compact discovered execute-packet record read directly from linear memory by
/// `site/web/c674x_wasm_jit.js` (exact 20-byte `#[repr(C)]` layout).
#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct JitPktRec {
    pc: u32,
    next_pc: u32,
    op_start: u32,
    ctrl_cold_idx: u32,
    op_count: u8,
    span: u8,
    has_ctrl: u8,
    _pad: u8,
}

impl JitPktRec {
    const ZERO: Self = Self {
        pc: 0,
        next_pc: 0,
        op_start: 0,
        ctrl_cold_idx: 0,
        op_count: 0,
        span: 0,
        has_ctrl: 0,
        _pad: 0,
    };
}

#[derive(Clone, Copy)]
struct JitWorkItem {
    pc: u32,
    delay_rem: i8,
}

impl JitWorkItem {
    const ZERO: Self = Self {
        pc: 0,
        delay_rem: 0,
    };
}

const ZERO_OP: C674xOp = C674xOp {
    op: 0,
    pred_reg: 0,
    pred_inv: 0,
    dst: 0,
    src1: 0,
    src2: 0,
    aux: 0,
    unit_bit: 0,
    imm: 0,
    addr: 0,
};

const ZERO_INSN: C674xInsn = C674xInsn {
    addr: 0,
    raw: 0,
    packet_next: 0,
    length: 0,
    is16: 0,
    unit_bit: 0,
    span: 0,
    flags: 0,
    hdr_rs: 0,
    hdr_dsz: 0,
    hdr_br_sat: 0,
    loop_kind: 0,
    loop_ii: 0,
    spkernel_kfstg: 0,
    spmask_bits: 0,
    pred_reg: 0,
    pred_inv: 0,
    ready_cycles: 0,
    late_count: 0,
    late_regs: [0; 4],
};

const ZERO_LOOP_CYCLE: C674xLoopCycle = C674xLoopCycle {
    ops: [ZERO_INSN; LOOP_MAX_OPS],
    compiled: [ZERO_OP; LOOP_MAX_OPS],
    count: 0,
    mask: 0,
};

#[allow(clippy::large_const_arrays)]
const ZERO_SPLOOP_TPL: C674xSploopTpl = C674xSploopTpl {
    body_start_pc: 0,
    post_body_pc: 0,
    fetch_delay: 0,
    valid: 0,
    ii: 0,
    immediate_reload: 0,
    dynlen: 0,
    steady_ready: 0,
    loop_cold_count: 0,
    steady_count: [0; LOOP_MAX_II],
    steady_ops: [[ZERO_OP; LOOP_STEADY_CAP]; LOOP_MAX_II],
    loop_cold: [ZERO_INSN; LOOP_COLD_CAP],
    cycles: [ZERO_LOOP_CYCLE; LOOP_MAX_CYC],
};

/// Function signature installed into `__indirect_function_table` by `c674x_wasm_jit.js`.
type AotRunFn = extern "C" fn(*mut C674xCpu, u64) -> i32;

extern "C" fn aot_stub_fn(_cpu: *mut C674xCpu, _cycle_limit: u64) -> i32 {
    -1
}

/// Static `.bss` discovery tables and double-buffered SMC bank state.
///
/// Every field is zero-initialized so the entire structure lives in `.bss` with
/// zero binary size overhead in `ft891sim.wasm`.
struct JitBridgeState {
    disc_pkts: [JitPktRec; DISC_MAX_PKTS],
    disc_ops: [C674xOp; DISC_MAX_OPS],
    disc_sploops: [C674xSploopTpl; DISC_MAX_SPLOOPS],
    disc_sploop_cold_base: [u32; DISC_MAX_SPLOOPS],
    disc_pkt_count: u32,
    disc_op_count: u32,
    disc_cold_count: u32,
    disc_sploop_count: u32,

    disc_cold: [[C674xInsn; DISC_MAX_COLD]; 2],
    pkt_hw_mask: [[u64; DISC_HW_MASK_W]; 2],
    code_hw_mask: [[u64; DISC_HW_MASK_W]; 2],
    code_page_mask: [[u64; CODE_PG_WORDS]; 2],
    pc_to_chunk: [[i32; L2_HW_COUNT]; 2],
    pc_to_sploop: [[i32; L2_HW_COUNT]; 2],
    is_target: [u8; L2_HW_COUNT],
    active_bank: usize,
    stage_bank: usize,
    stage_armed: bool,

    vis: [u8; L2_HW_COUNT],
    rec: [u8; L2_HW_COUNT],
    queue: [JitWorkItem; DISC_Q_CAP],
    q_head: usize,
    q_tail: usize,

    aot_code_gen: u32,
    max_code_off: u32,
    aot_run: Option<AotRunFn>,
}

impl JitBridgeState {
    #[allow(clippy::large_stack_arrays)]
    const ZERO: Self = Self {
        disc_pkts: [JitPktRec::ZERO; DISC_MAX_PKTS],
        disc_ops: [ZERO_OP; DISC_MAX_OPS],
        disc_sploops: [ZERO_SPLOOP_TPL; DISC_MAX_SPLOOPS],
        disc_sploop_cold_base: [0; DISC_MAX_SPLOOPS],
        disc_pkt_count: 0,
        disc_op_count: 0,
        disc_cold_count: 0,
        disc_sploop_count: 0,
        disc_cold: [[ZERO_INSN; DISC_MAX_COLD]; 2],
        pkt_hw_mask: [[0; DISC_HW_MASK_W]; 2],
        code_hw_mask: [[0; DISC_HW_MASK_W]; 2],
        code_page_mask: [[0; CODE_PG_WORDS]; 2],
        pc_to_chunk: [[0; L2_HW_COUNT]; 2],
        pc_to_sploop: [[0; L2_HW_COUNT]; 2],
        is_target: [0; L2_HW_COUNT],
        active_bank: 0,
        stage_bank: 0,
        stage_armed: false,
        vis: [0; L2_HW_COUNT],
        rec: [0; L2_HW_COUNT],
        queue: [JitWorkItem::ZERO; DISC_Q_CAP],
        q_head: 0,
        q_tail: 0,
        aot_code_gen: 0,
        max_code_off: 0,
        aot_run: None,
    };
}

struct BridgeCell(UnsafeCell<JitBridgeState>);

// SAFETY: `ft891sim.wasm` executes inside a single-threaded WASM instance.
unsafe impl Sync for BridgeCell {}

static BRIDGE: BridgeCell = BridgeCell(UnsafeCell::new(JitBridgeState::ZERO));

/// Pointer to the active [`DspBoardState`] while JIT `aot_run` is on the call stack,
/// allowing `rt_*` helpers called directly from JIT-compiled WASM to borrow `state`
/// disjointly from `cpu` without aliasing the outer `Board` borrow.
struct ActiveStateCell(Cell<*mut DspBoardState>);

// SAFETY: `ft891sim.wasm` executes inside a single-threaded WASM instance.
unsafe impl Sync for ActiveStateCell {}

static ACTIVE_DSP_STATE: ActiveStateCell = ActiveStateCell(Cell::new(core::ptr::null_mut()));

#[inline]
unsafe fn bridge_mut() -> &'static mut JitBridgeState {
    // SAFETY: single-threaded WASM runtime; callers ensure non-overlapping access.
    unsafe { &mut *BRIDGE.0.get() }
}

#[inline]
unsafe fn bridge_ref() -> &'static JitBridgeState {
    // SAFETY: single-threaded WASM runtime.
    unsafe { &*BRIDGE.0.get() }
}

fn update_max_code_off(bridge: &mut JitBridgeState, cpu: &C674xCpu) {
    let mut max_off = 0u32;
    for (w, &bits) in cpu.aot_code_page_mask.iter().enumerate() {
        if bits != 0 {
            let b = bits.ilog2();
            let end_off = ((w as u32 * 64 + b) + 1) * 512;
            if end_off > max_off {
                max_off = end_off;
            }
        }
    }
    bridge.max_code_off = max_off;
}

pub(crate) fn aot_invalidate_cpu(cpu: &mut C674xCpu) {
    // SAFETY: single-threaded WASM runtime.
    let bridge = unsafe { bridge_mut() };
    bridge.aot_code_gen = bridge.aot_code_gen.wrapping_add(1);
    bridge.stage_armed = false;
    bridge.aot_run = None;
    cpu.aot_active = 0;
    cpu.aot_code_page_mask = [0; CODE_PG_WORDS];
    bridge.max_code_off = 0;
}

/// Invalidates AOT state if either active or staged SMC watch is armed (used on
/// DSP image reload to mirror C `c674x_cache_invalidate`).
pub(crate) fn aot_invalidate_if_armed(cpu: &mut C674xCpu) {
    // SAFETY: single-threaded WASM runtime.
    let armed = unsafe {
        let b = bridge_ref();
        b.aot_run.is_some() || b.stage_armed || cpu.aot_active != 0
    };
    if armed {
        aot_invalidate_cpu(cpu);
    }
}

fn aot_check_l2_write_cpu(cpu: &mut C674xCpu, off: u32, size: u32) {
    // SAFETY: single-threaded WASM runtime.
    let bridge = unsafe { bridge_mut() };
    let mut cur = off & !1u32;
    let end = off.saturating_add(size).min(DSP_L2_SIZE as u32);
    let mut hit_active = false;
    let mut hit_stage = false;
    let aot_live = bridge.aot_run.is_some() && cpu.aot_active != 0;
    let stage_armed = bridge.stage_armed;
    let active_bank = bridge.active_bank;
    let stage_bank = bridge.stage_bank;

    while cur < end {
        let hw = (cur >> 1) as usize;
        let bit = 1u64 << (hw & 63);
        if aot_live && (bridge.code_hw_mask[active_bank][hw >> 6] & bit) != 0 {
            hit_active = true;
        }
        if stage_armed && (bridge.code_hw_mask[stage_bank][hw >> 6] & bit) != 0 {
            hit_stage = true;
        }
        if hit_active && (!stage_armed || hit_stage) {
            break;
        }
        cur += 2;
    }

    if hit_active {
        aot_invalidate_cpu(cpu);
    } else if hit_stage {
        bridge.aot_code_gen = bridge.aot_code_gen.wrapping_add(1);
        bridge.stage_armed = false;
        if aot_live {
            cpu.aot_code_page_mask = bridge.code_page_mask[active_bank];
        } else {
            cpu.aot_code_page_mask = [0; CODE_PG_WORDS];
        }
        update_max_code_off(bridge, cpu);
    }
}

fn arm_aot_smc_watch(bridge: &mut JitBridgeState, cpu: &mut C674xCpu) {
    bridge.stage_armed = true;
    let active_bank = bridge.active_bank;
    let stage_bank = bridge.stage_bank;
    if bridge.aot_run.is_some() && cpu.aot_active != 0 {
        for i in 0..CODE_PG_WORDS {
            cpu.aot_code_page_mask[i] =
                bridge.code_page_mask[active_bank][i] | bridge.code_page_mask[stage_bank][i];
        }
    } else {
        cpu.aot_code_page_mask = bridge.code_page_mask[stage_bank];
    }
    update_max_code_off(bridge, cpu);
}

/// Zero-sized [`C674xAotHook`] wiring `ft891-sim-core`'s DSP execution loop to
/// the `__indirect_function_table` WASM JIT slot and SMC watch tables.
pub(crate) struct WasmAotHook;

impl C674xAotHook for WasmAotHook {
    fn pkt_hw_mask(&self) -> Option<&[u64]> {
        // SAFETY: single-threaded WASM runtime; `active_bank` is only mutated on
        // `wasm_enable_aot`, never during `run_cycles`.
        unsafe {
            let bridge = bridge_ref();
            if bridge.aot_run.is_some() {
                Some(&bridge.pkt_hw_mask[bridge.active_bank])
            } else {
                None
            }
        }
    }

    fn run(&mut self, cpu: &mut C674xCpu, state: &mut DspBoardState, cycle_limit: u64) -> i32 {
        // SAFETY: single-threaded WASM runtime.
        let func = unsafe { bridge_ref().aot_run };
        let Some(f) = func else {
            return -1;
        };
        let prev = ACTIVE_DSP_STATE.0.replace(core::ptr::from_mut(state));
        let rc = f(core::ptr::from_mut(cpu), cycle_limit);
        ACTIVE_DSP_STATE.0.set(prev);
        rc
    }

    fn invalidate(&mut self, cpu: &mut C674xCpu) {
        aot_invalidate_cpu(cpu);
    }

    fn check_l2_write(&mut self, cpu: &mut C674xCpu, off: u32, size: u32) {
        aot_check_l2_write_cpu(cpu, off, size);
    }
}

fn pc_is_guarded(cpu: &C674xCpu, pc: u32) -> bool {
    if cpu.guard_pc_count == 0 || pc < cpu.guard_pc_min || pc > cpu.guard_pc_max {
        return false;
    }
    cpu.guard_pcs[..usize::from(cpu.guard_pc_count)].contains(&pc)
}

fn disc_read_u32(l2: &[u8], addr: u32) -> u32 {
    let off = addr.wrapping_sub(DSP_L2_BASE) as usize;
    if off > l2.len().saturating_sub(4) {
        return 0;
    }
    u32::from_le_bytes([l2[off], l2[off + 1], l2[off + 2], l2[off + 3]])
}

fn disc_enqueue(bridge: &mut JitBridgeState, l2: &[u8], pc: u32, delay_rem: i8) {
    let off = pc.wrapping_sub(DSP_L2_BASE) as usize;
    if off >= l2.len() || (off & 1) != 0 {
        return;
    }
    if delay_rem < 0
        && pc.trailing_zeros() >= 2
        && disc_read_u32(l2, pc) == 0
        && disc_read_u32(l2, pc.wrapping_add(4)) == 0
    {
        return;
    }
    let hw = off >> 1;
    let want: u8 = if delay_rem < 0 { 2 } else { 1 };
    if bridge.vis[hw] >= want || bridge.q_tail >= DISC_Q_CAP {
        return;
    }
    bridge.vis[hw] = want;
    bridge.queue[bridge.q_tail] = JitWorkItem { pc, delay_rem };
    bridge.q_tail += 1;
}

fn disc_seed_istp(bridge: &mut JitBridgeState, l2: &[u8], istp: u32) {
    let base = istp & !0x3ffu32;
    for v in 0..16u32 {
        disc_enqueue(bridge, l2, base.wrapping_add(v * 32), -1);
    }
}

fn disc_mark_code_bytes(bridge: &mut JitBridgeState, addr: u32, len: u32) {
    let mut off = addr.wrapping_sub(DSP_L2_BASE);
    if off >= DSP_L2_SIZE as u32 {
        return;
    }
    let end = off.saturating_add(len).min(DSP_L2_SIZE as u32);
    off &= !1u32;
    let bank = bridge.stage_bank;
    while off < end {
        let hw = (off >> 1) as usize;
        let pg = (off >> 9) as usize;
        bridge.code_hw_mask[bank][hw >> 6] |= 1u64 << (hw & 63);
        bridge.code_page_mask[bank][pg >> 6] |= 1u64 << (pg & 63);
        off += 2;
    }
}

fn disc_add_cold(bridge: &mut JitBridgeState, ci: &C674xInsn) -> u32 {
    if (bridge.disc_cold_count as usize) >= DISC_MAX_COLD {
        return 0xffff_ffff;
    }
    let idx = bridge.disc_cold_count;
    bridge.disc_cold_count += 1;
    bridge.disc_cold[bridge.stage_bank][idx as usize] = *ci;
    idx
}

fn disc_has_sploop(bridge: &JitBridgeState, body_pc: u32, ii: u8) -> bool {
    bridge.disc_sploops[..(bridge.disc_sploop_count as usize)]
        .iter()
        .any(|t| t.body_start_pc == body_pc && t.ii == ii)
}

fn sort_disc_pkts(bridge: &mut JitBridgeState) {
    let n = bridge.disc_pkt_count as usize;
    let mut gap = n >> 1;
    while gap > 0 {
        for i in gap..n {
            let tmp = bridge.disc_pkts[i];
            let mut j = i;
            while j >= gap && bridge.disc_pkts[j - gap].pc > tmp.pc {
                bridge.disc_pkts[j] = bridge.disc_pkts[j - gap];
                j -= gap;
            }
            bridge.disc_pkts[j] = tmp;
        }
        gap >>= 1;
    }
}

fn disc_reset_tables(bridge: &mut JitBridgeState, cpu: &C674xCpu) {
    bridge.stage_bank = if bridge.aot_run.is_some() && cpu.aot_active != 0 {
        bridge.active_bank ^ 1
    } else {
        bridge.active_bank
    };
    let bank = bridge.stage_bank;
    bridge.stage_armed = false;
    bridge.disc_pkt_count = 0;
    bridge.disc_op_count = 0;
    bridge.disc_cold_count = 0;
    bridge.disc_sploop_count = 0;
    bridge.pc_to_chunk[bank].fill(-1);
    bridge.pc_to_sploop[bank].fill(-1);
    bridge.pkt_hw_mask[bank].fill(0);
    bridge.code_hw_mask[bank].fill(0);
    bridge.code_page_mask[bank].fill(0);
}

fn disc_record_sploop_tpl(bridge: &mut JitBridgeState, next_pc: u32, tpl: &C674xSploopTpl) {
    let mut ca = next_pc;
    while ca < tpl.post_body_pc {
        disc_mark_code_bytes(bridge, ca, 2);
        disc_mark_code_bytes(bridge, (ca & !31).wrapping_add(28), 4);
        ca = ca.wrapping_add(2);
    }
    let cold_needed = usize::from(tpl.loop_cold_count);
    if tpl.steady_ready != 0
        && (bridge.disc_sploop_count as usize) < DISC_MAX_SPLOOPS
        && (bridge.disc_cold_count as usize) + cold_needed <= DISC_MAX_COLD
        && !disc_has_sploop(bridge, tpl.body_start_pc, tpl.ii)
    {
        let sidx = bridge.disc_sploop_count as usize;
        bridge.disc_sploop_count += 1;
        let soff = tpl.body_start_pc.wrapping_sub(DSP_L2_BASE);
        bridge.disc_sploop_cold_base[sidx] = bridge.disc_cold_count;
        for ci in &tpl.loop_cold[..usize::from(tpl.loop_cold_count)] {
            let _ = disc_add_cold(bridge, ci);
        }
        bridge.disc_sploops[sidx] = *tpl;
        if (soff as usize) < DSP_L2_SIZE && (soff & 1) == 0 {
            let bank = bridge.stage_bank;
            bridge.pc_to_sploop[bank][(soff >> 1) as usize] = sidx as i32;
        }
    }
}

fn disc_record_sploop(
    bridge: &mut JitBridgeState,
    cpu: &C674xCpu,
    bus: &DspBus<'_, '_, '_>,
    dpkt: &C674xDecodedPkt,
) -> Option<u32> {
    let mut tpl = ZERO_SPLOOP_TPL;
    if !cpu.decode_sploop_tpl(bus, &dpkt.ctrl_insn, dpkt.next_pc, &mut tpl) {
        return None;
    }
    let post_body_pc = tpl.post_body_pc;
    disc_record_sploop_tpl(bridge, dpkt.next_pc, &tpl);
    Some(post_body_pc)
}

fn record_decoded_pkt(bridge: &mut JitBridgeState, hw: usize, dpkt: &C674xDecodedPkt) -> bool {
    let cold_needed = usize::from(dpkt.cold_count) + usize::from(dpkt.has_ctrl != 0);
    if (bridge.disc_pkt_count as usize) >= DISC_MAX_PKTS
        || (bridge.disc_op_count as usize) + usize::from(dpkt.op_count) > DISC_MAX_OPS
        || (bridge.disc_cold_count as usize) + cold_needed > DISC_MAX_COLD
    {
        return false;
    }
    let cold_base = bridge.disc_cold_count;
    let mut ctrl_cold_idx = 0xffff_ffffu32;
    let op_start = bridge.disc_op_count;
    for ci in &dpkt.cold_insns[..usize::from(dpkt.cold_count)] {
        let idx = disc_add_cold(bridge, ci);
        debug_assert_ne!(idx, 0xffff_ffff);
    }
    if dpkt.has_ctrl != 0 {
        ctrl_cold_idx = disc_add_cold(bridge, &dpkt.ctrl_insn);
        debug_assert_ne!(ctrl_cold_idx, 0xffff_ffff);
    }
    for &raw_op in &dpkt.ops[..usize::from(dpkt.op_count)] {
        let mut op = raw_op;
        if op.op == C674xOpKind::Cold32 as u8 || op.op == C674xOpKind::Cold16 as u8 {
            op.imm = cold_base.wrapping_add(op.imm);
        }
        bridge.disc_ops[bridge.disc_op_count as usize] = op;
        bridge.disc_op_count += 1;
    }
    bridge.disc_pkts[bridge.disc_pkt_count as usize] = JitPktRec {
        pc: dpkt.pc,
        next_pc: dpkt.next_pc,
        op_start,
        ctrl_cold_idx,
        op_count: dpkt.op_count,
        span: dpkt.span,
        has_ctrl: dpkt.has_ctrl,
        _pad: 0,
    };
    bridge.disc_pkt_count += 1;
    let bank = bridge.stage_bank;
    bridge.pkt_hw_mask[bank][hw >> 6] |= 1u64 << (hw & 63);
    for &addr in &dpkt.insn_addrs[..usize::from(dpkt.raw_count)] {
        disc_mark_code_bytes(bridge, addr, 4);
        disc_mark_code_bytes(bridge, (addr & !31).wrapping_add(28), 4);
    }
    true
}

/// Harvests execute packets and `SPLOOP` templates from the warmed C674x packet cache
/// into the staged discovery bank, arming SMC watches on the discovered pages.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_aot_discover_from_cache() -> u32 {
    // SAFETY: single-threaded WASM runtime.
    let (dsp, bridge) = unsafe { (dsp_board_mut(), bridge_mut()) };
    let (cpu, bus) = dsp.split_bus();

    disc_reset_tables(bridge, cpu);
    let Some(cache) = cpu.cache.as_deref() else {
        return 0;
    };

    for hw in 0..L2_HW_COUNT {
        if cache.pkt_idx[hw] == 0xffff {
            continue;
        }
        let pc = DSP_L2_BASE.wrapping_add((hw as u32) << 1);
        if pc_is_guarded(cpu, pc) {
            continue;
        }
        let mut dpkt = C674xDecodedPkt::default();
        if !cpu.decode_packet_ops(&bus, pc, &mut dpkt) {
            continue;
        }
        if !record_decoded_pkt(bridge, hw, &dpkt) {
            break;
        }
        if (dpkt.has_ctrl & 2) != 0 {
            let _ = disc_record_sploop(bridge, cpu, &bus, &dpkt);
        }
    }

    if bridge.disc_pkt_count > 0 {
        arm_aot_smc_watch(bridge, cpu);
    }
    bridge.disc_pkt_count
}

/// Statically discovers reachable L2 execute packets and `SPLOOP` templates starting
/// from `entry_pc` and the current `ISTP` vector table, arming SMC watches on them.
#[allow(clippy::too_many_lines)]
#[unsafe(no_mangle)]
pub extern "C" fn wasm_aot_discover(entry_pc: u32) -> u32 {
    // SAFETY: single-threaded WASM runtime.
    let (dsp, bridge) = unsafe { (dsp_board_mut(), bridge_mut()) };
    let (cpu, bus) = dsp.split_bus();

    disc_reset_tables(bridge, cpu);
    bridge.q_head = 0;
    bridge.q_tail = 0;
    bridge.vis.fill(0);
    bridge.rec.fill(0);

    let istp = cpu.ctrl[C674xCtrlReg::Istp.idx()];
    disc_enqueue(bridge, bus.l2_ram(), entry_pc, -1);
    disc_seed_istp(bridge, bus.l2_ram(), istp);

    while bridge.q_head < bridge.q_tail {
        let item = bridge.queue[bridge.q_head];
        bridge.q_head += 1;
        let mut pc = item.pc;
        let mut delay_rem = item.delay_rem;
        let mut cval = [0u32; 64];
        let mut cvalid = [0u8; 64];
        let mut steps = 0u32;
        let mut zero_run = 0u32;

        while steps < 2048 {
            let off = pc.wrapping_sub(DSP_L2_BASE) as usize;
            if off >= DSP_L2_SIZE || (off & 1) != 0 {
                break;
            }
            if pc_is_guarded(cpu, pc) {
                break;
            }
            let hw = off >> 1;

            if pc.trailing_zeros() >= 2 && disc_read_u32(bus.l2_ram(), pc) == 0 {
                zero_run += 1;
                if zero_run >= 8 {
                    break;
                }
            } else {
                zero_run = 0;
            }

            if steps > 0 {
                let want: u8 = if delay_rem < 0 { 2 } else { 1 };
                if bridge.vis[hw] >= want {
                    break;
                }
                bridge.vis[hw] = want;
            }
            steps += 1;

            let mut dpkt = C674xDecodedPkt::default();
            if !cpu.decode_packet_ops(&bus, pc, &mut dpkt) {
                break;
            }

            if bridge.rec[hw] == 0 {
                if !record_decoded_pkt(bridge, hw, &dpkt) {
                    break;
                }
                bridge.rec[hw] = 1;
            }

            let mut uncond_term = false;
            let l2 = bus.l2_ram();
            for k in 0..usize::from(dpkt.op_count) {
                let op = &dpkt.ops[k];
                let kind = op.op;
                if kind == C674xOpKind::Mvk as u8 {
                    if op.pred_reg == 0xff {
                        cval[usize::from(op.dst)] = op.imm;
                        cvalid[usize::from(op.dst)] = 1;
                    } else {
                        cvalid[usize::from(op.dst)] = 0;
                    }
                    if op.imm >= DSP_L2_BASE && op.imm < DSP_L2_END && (op.imm & 1) == 0 {
                        disc_enqueue(bridge, l2, op.imm, -1);
                    }
                } else if kind == C674xOpKind::Mvkh as u8 && op.pred_reg == 0xff {
                    let dst = usize::from(op.dst);
                    if cvalid[dst] != 0 {
                        cval[dst] = (cval[dst] & 0xffff) | op.imm;
                        if op.dst == reg_b(3)
                            && cval[dst] >= DSP_L2_BASE
                            && cval[dst] < DSP_L2_END
                            && (cval[dst] & 1) == 0
                        {
                            disc_enqueue(bridge, l2, cval[dst], -1);
                        }
                    }
                } else if kind == C674xOpKind::Mv as u8 && op.pred_reg == 0xff {
                    let dst = usize::from(op.dst);
                    let src2 = usize::from(op.src2);
                    if cvalid[src2] != 0 {
                        cval[dst] = cval[src2];
                        cvalid[dst] = 1;
                    } else {
                        cvalid[dst] = 0;
                    }
                } else if kind == C674xOpKind::BImm as u8 {
                    disc_enqueue(bridge, l2, op.imm, -1);
                    if op.pred_reg == 0xff {
                        uncond_term = true;
                    }
                } else if kind == C674xOpKind::Callp as u8 {
                    disc_enqueue(bridge, l2, op.imm, -1);
                    disc_enqueue(bridge, l2, dpkt.next_pc, -1);
                    cvalid[usize::from(op.dst)] = 0;
                } else if kind == C674xOpKind::BReg as u8 {
                    let src2 = usize::from(op.src2);
                    if op.src2 != reg_b(3)
                        && cvalid[src2] != 0
                        && cval[src2] >= DSP_L2_BASE
                        && cval[src2] < DSP_L2_END
                    {
                        disc_enqueue(bridge, l2, cval[src2], -1);
                    }
                    if op.pred_reg == 0xff {
                        uncond_term = true;
                    }
                } else if kind == C674xOpKind::Cold32 as u8 {
                    let ci = &dpkt.cold_insns[op.imm as usize];
                    let w = ci.raw;
                    if (w & 0x0000_0ffe) == 0x0000_03a2 {
                        let crf = (w >> 23) & 31;
                        let crhi = (w >> 13) & 31;
                        let xbit = (w >> 12) & 1;
                        let s2x = (if xbit != 0 { 0 } else { 32 } + ((w >> 18) & 31)) as usize;
                        if crf == 5 && (crhi & 16) == 0 && cvalid[s2x] != 0 {
                            disc_seed_istp(bridge, l2, cval[s2x]);
                        }
                    }
                    if (w & 0x0000_1ffc) == 0x0000_1020 || (w & 0x0000_1ffc) == 0x0000_0020 {
                        let raw10 = (w >> 13) & 0x3ff;
                        let delta = ((raw10 << 22) as i32) >> 22;
                        let target = (ci.addr & !31u32).wrapping_add((delta as u32) << 2);
                        disc_enqueue(bridge, l2, target, -1);
                    }
                    if ((w & 0x0fff_ffff) == 0x0018_00e2
                        || (w & 0x0fff_ffff) == 0x0018_00e3
                        || (w & 0x0fff_ffff) == 0x001c_00e2
                        || (w & 0x0fff_ffff) == 0x001c_00e3)
                        && ci.pred_reg < 0
                    {
                        uncond_term = true;
                    }
                    if op.dst < 64 {
                        cvalid[usize::from(op.dst)] = 0;
                    }
                } else if kind == C674xOpKind::Cold16 as u8 {
                    let ci = &dpkt.cold_insns[op.imm as usize];
                    let hw16 = ci.raw as u16;
                    let low2 = (hw16 >> 1) & 3;
                    let j3 = (hw16 >> 3) & 1;
                    let j4 = (hw16 >> 4) & 1;
                    let j5 = (hw16 >> 5) & 1;
                    let br = ci.hdr_br_sat & 1;
                    if low2 == 1 && j3 == 1 && br != 0 {
                        let pce1 = ci.addr & !31u32;
                        if j5 == 0 && j4 == 1 {
                            let delta = (((u32::from(hw16 >> 6) & 0x3ff) << 22) as i32) >> 22;
                            disc_enqueue(bridge, l2, pce1.wrapping_add((delta as u32) << 2), -1);
                            disc_enqueue(bridge, l2, ci.packet_next, -1);
                        } else if (hw16 & 0xc000) == 0xc000 {
                            let delta = u32::from((hw16 >> 6) & 0xff);
                            disc_enqueue(bridge, l2, pce1.wrapping_add(delta << 1), -1);
                            if j5 == 0 {
                                uncond_term = true;
                            }
                        } else {
                            let delta = (((u32::from(hw16 >> 6) & 0x7f) << 25) as i32) >> 25;
                            disc_enqueue(bridge, l2, pce1.wrapping_add((delta as u32) << 1), -1);
                            if j5 == 0 {
                                uncond_term = true;
                            }
                        }
                    } else if (hw16 & 0x187e) == 0x006e {
                        uncond_term = true;
                    }
                    if op.dst < 64 {
                        cvalid[usize::from(op.dst)] = 0;
                    }
                } else if op.dst < 64
                    && !(kind >= C674xOpKind::StwImm as u8 && kind <= C674xOpKind::StdwImm as u8)
                {
                    cvalid[usize::from(op.dst)] = 0;
                }
            }

            if (dpkt.has_ctrl & 2) != 0
                && let Some(post_body_pc) = disc_record_sploop(bridge, cpu, &bus, &dpkt)
            {
                pc = post_body_pc;
                delay_rem = -1;
                continue;
            }

            if delay_rem >= 0 {
                let rem = i32::from(delay_rem) - i32::from(dpkt.span);
                if rem <= 0 {
                    break;
                }
                delay_rem = rem as i8;
                pc = dpkt.next_pc;
            } else if uncond_term {
                let rem = 6 - i32::from(dpkt.span);
                if rem <= 0 {
                    break;
                }
                delay_rem = rem as i8;
                pc = dpkt.next_pc;
            } else {
                pc = dpkt.next_pc;
            }
        }
    }

    sort_disc_pkts(bridge);
    if bridge.disc_pkt_count > 0 {
        arm_aot_smc_watch(bridge, cpu);
    }
    bridge.disc_pkt_count
}

fn mark_target_pc(bridge: &mut JitBridgeState, pc: u32) {
    let off = pc.wrapping_sub(DSP_L2_BASE) as usize;
    if off < DSP_L2_SIZE && (off & 1) == 0 {
        bridge.is_target[off >> 1] = 1;
    }
}

/// Computes branch/call/vector target markers (`is_target`) over discovered packets
/// so `c674x_wasm_jit.js` does not fold superblocks across control-flow merge points.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_compute_targets(entry_pc: u32) {
    // SAFETY: single-threaded WASM runtime.
    let (dsp, bridge) = unsafe { (dsp_board_mut(), bridge_mut()) };
    let istp = dsp.cpu.ctrl[C674xCtrlReg::Istp.idx()] & !0x3ffu32;

    bridge.is_target.fill(0);
    mark_target_pc(bridge, entry_pc);
    for v in 0..16u32 {
        mark_target_pc(bridge, istp.wrapping_add(v * 32));
        mark_target_pc(bridge, 0x1181_6c00u32.wrapping_add(v * 32));
        mark_target_pc(bridge, 0x1181_6e00u32.wrapping_add(v * 32));
    }
    for i in 0..(bridge.disc_sploop_count as usize) {
        let post_pc = bridge.disc_sploops[i].post_body_pc;
        mark_target_pc(bridge, post_pc);
    }

    let stage_bank = bridge.stage_bank;
    let pkt_count = bridge.disc_pkt_count as usize;
    for i in 0..pkt_count {
        let r = bridge.disc_pkts[i];
        if r.has_ctrl != 0 {
            mark_target_pc(bridge, r.next_pc);
        }
        for k in 0..usize::from(r.op_count) {
            let op = bridge.disc_ops[r.op_start as usize + k];
            let kind = op.op;
            if kind == C674xOpKind::BImm as u8 {
                mark_target_pc(bridge, op.imm);
            } else if kind == C674xOpKind::Callp as u8 {
                mark_target_pc(bridge, op.imm);
                mark_target_pc(bridge, r.next_pc);
            } else if kind == C674xOpKind::Mvk as u8 {
                if op.imm >= DSP_L2_BASE && op.imm < DSP_L2_END && (op.imm & 1) == 0 {
                    mark_target_pc(bridge, op.imm);
                }
            } else if kind == C674xOpKind::Cold32 as u8 {
                let ci = bridge.disc_cold[stage_bank][op.imm as usize];
                let w = ci.raw;
                if (w & 0x0000_1ffc) == 0x0000_1020 || (w & 0x0000_1ffc) == 0x0000_0020 {
                    let raw10 = (w >> 13) & 0x3ff;
                    let delta = ((raw10 << 22) as i32) >> 22;
                    mark_target_pc(bridge, (ci.addr & !31u32).wrapping_add((delta as u32) << 2));
                }
                mark_target_pc(bridge, r.next_pc);
            } else if kind == C674xOpKind::Cold16 as u8 {
                let ci = bridge.disc_cold[stage_bank][op.imm as usize];
                let hw16 = ci.raw as u16;
                let low2 = (hw16 >> 1) & 3;
                let j3 = (hw16 >> 3) & 1;
                let j4 = (hw16 >> 4) & 1;
                let j5 = (hw16 >> 5) & 1;
                let br = ci.hdr_br_sat & 1;
                if low2 == 1 && j3 == 1 && br != 0 {
                    let pce1 = ci.addr & !31u32;
                    if j5 == 0 && j4 == 1 {
                        let delta = (((u32::from(hw16 >> 6) & 0x3ff) << 22) as i32) >> 22;
                        mark_target_pc(bridge, pce1.wrapping_add((delta as u32) << 2));
                        mark_target_pc(bridge, ci.packet_next);
                    } else if (hw16 & 0xc000) == 0xc000 {
                        let delta = u32::from((hw16 >> 6) & 0xff);
                        mark_target_pc(bridge, pce1.wrapping_add(delta << 1));
                    } else {
                        let delta = (((u32::from(hw16 >> 6) & 0x7f) << 25) as i32) >> 25;
                        mark_target_pc(bridge, pce1.wrapping_add((delta as u32) << 1));
                    }
                }
                mark_target_pc(bridge, r.next_pc);
            }
        }
    }

    let mut cval = [0u32; 64];
    let mut cvalid = [0u8; 64];
    for i in 0..pkt_count {
        let r = bridge.disc_pkts[i];
        if i > 0 && bridge.disc_pkts[i - 1].next_pc != r.pc {
            cvalid.fill(0);
        }
        for k in 0..usize::from(r.op_count) {
            let op = bridge.disc_ops[r.op_start as usize + k];
            let dst = usize::from(op.dst);
            if op.op == C674xOpKind::Mvk as u8 && op.pred_reg == 0xff {
                cval[dst] = op.imm;
                cvalid[dst] = 1;
            } else if op.op == C674xOpKind::Mvkh as u8 && op.pred_reg == 0xff && cvalid[dst] != 0 {
                cval[dst] = (cval[dst] & 0xffff) | op.imm;
                if cval[dst] >= DSP_L2_BASE && cval[dst] < DSP_L2_END && (cval[dst] & 1) == 0 {
                    mark_target_pc(bridge, cval[dst]);
                }
            }
        }
    }
}

/// Returns a pointer to the shared `C674xCpu` struct in linear memory.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_cpu_ptr() -> *mut C674xCpu {
    // SAFETY: single-threaded WASM runtime; pointer stays stable across slot moves.
    unsafe { core::ptr::from_mut(&mut dsp_board_mut().cpu) }
}

/// Returns the number of discovered execute packets in the staged bank.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_disc_pkt_count() -> u32 {
    // SAFETY: single-threaded WASM runtime.
    unsafe { bridge_ref().disc_pkt_count }
}

/// Returns the number of discovered dense operations in the staged bank.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_disc_op_count() -> u32 {
    // SAFETY: single-threaded WASM runtime.
    unsafe { bridge_ref().disc_op_count }
}

/// Returns the number of discovered cold instruction descriptors in the staged bank.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_disc_cold_count() -> u32 {
    // SAFETY: single-threaded WASM runtime.
    unsafe { bridge_ref().disc_cold_count }
}

/// Returns the number of discovered `SPLOOP` templates in the staged bank.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_disc_sploop_count() -> u32 {
    // SAFETY: single-threaded WASM runtime.
    unsafe { bridge_ref().disc_sploop_count }
}

/// Returns a pointer to the discovered packet table (`JitPktRec[]`).
#[unsafe(no_mangle)]
pub extern "C" fn wasm_disc_pkts_ptr() -> *const core::ffi::c_void {
    // SAFETY: single-threaded WASM runtime.
    unsafe { bridge_ref().disc_pkts.as_ptr().cast() }
}

/// Returns a pointer to the discovered operation pool (`C674xOp[]`).
#[unsafe(no_mangle)]
pub extern "C" fn wasm_disc_ops_ptr() -> *const core::ffi::c_void {
    // SAFETY: single-threaded WASM runtime.
    unsafe { bridge_ref().disc_ops.as_ptr().cast() }
}

/// Returns a pointer to the staged bank's cold instruction pool (`C674xInsn[]`).
#[unsafe(no_mangle)]
pub extern "C" fn wasm_disc_cold_ptr() -> *const core::ffi::c_void {
    // SAFETY: single-threaded WASM runtime.
    unsafe {
        let b = bridge_ref();
        b.disc_cold[b.stage_bank].as_ptr().cast()
    }
}

/// Returns a pointer to the discovered `SPLOOP` templates (`C674xSploopTpl[]`).
#[unsafe(no_mangle)]
pub extern "C" fn wasm_disc_sploops_ptr() -> *const core::ffi::c_void {
    // SAFETY: single-threaded WASM runtime.
    unsafe { bridge_ref().disc_sploops.as_ptr().cast() }
}

/// Returns a pointer to the per-`SPLOOP` cold-pool base index array (`u32[]`).
#[unsafe(no_mangle)]
pub extern "C" fn wasm_disc_sploop_cold_base_ptr() -> *const core::ffi::c_void {
    // SAFETY: single-threaded WASM runtime.
    unsafe { bridge_ref().disc_sploop_cold_base.as_ptr().cast() }
}

/// Returns a pointer to the staged bank's halfword-indexed `pc_to_chunk` dispatch table.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_pc_to_chunk_ptr() -> *const core::ffi::c_void {
    // SAFETY: single-threaded WASM runtime.
    unsafe {
        let b = bridge_ref();
        b.pc_to_chunk[b.stage_bank].as_ptr().cast()
    }
}

/// Returns a pointer to the staged bank's halfword-indexed `pc_to_sploop` dispatch table.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_pc_to_sploop_ptr() -> *const core::ffi::c_void {
    // SAFETY: single-threaded WASM runtime.
    unsafe {
        let b = bridge_ref();
        b.pc_to_sploop[b.stage_bank].as_ptr().cast()
    }
}

/// Returns a pointer to the staged bank's 512-byte code page bitmask (`u64[8]`).
#[unsafe(no_mangle)]
pub extern "C" fn wasm_code_page_mask_ptr() -> *const core::ffi::c_void {
    // SAFETY: single-threaded WASM runtime.
    unsafe {
        let b = bridge_ref();
        b.code_page_mask[b.stage_bank].as_ptr().cast()
    }
}

/// Returns a pointer to the live CPU SMC watch bitmask (`cpu.aot_code_page_mask`).
#[unsafe(no_mangle)]
pub extern "C" fn wasm_code_page_mask_watch_ptr() -> *const core::ffi::c_void {
    // SAFETY: single-threaded WASM runtime.
    unsafe { dsp_board_mut().cpu.aot_code_page_mask.as_ptr().cast() }
}

/// Returns a pointer to the live maximum watched L2 code offset (`u32`).
#[unsafe(no_mangle)]
pub extern "C" fn wasm_max_code_off_ptr() -> *const u32 {
    // SAFETY: single-threaded WASM runtime.
    unsafe { &raw const bridge_ref().max_code_off }
}

/// Returns a pointer to the branch-target marker array (`u8[131072]`).
#[unsafe(no_mangle)]
pub extern "C" fn wasm_is_target_ptr() -> *const u8 {
    // SAFETY: single-threaded WASM runtime.
    unsafe { bridge_ref().is_target.as_ptr() }
}

/// Returns the `__indirect_function_table` slot index of `aot_stub_fn`.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_get_aot_slot() -> u32 {
    let f: AotRunFn = aot_stub_fn;
    f as usize as u32
}

/// Returns `1` if the WASM JIT is currently active on the shared DSP CPU, else `0`.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_get_aot_active() -> u32 {
    // SAFETY: single-threaded WASM runtime.
    unsafe { u32::from(dsp_board_mut().cpu.aot_active != 0) }
}

/// Returns the monotonic SMC invalidation generation counter.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_get_aot_code_gen() -> u32 {
    // SAFETY: single-threaded WASM runtime.
    unsafe { bridge_ref().aot_code_gen }
}

/// Cancels an aborted or empty staged JIT compilation while preserving any live active bank.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_cancel_staged_aot() {
    // SAFETY: single-threaded WASM runtime.
    let (dsp, bridge) = unsafe { (dsp_board_mut(), bridge_mut()) };
    let cpu = &mut dsp.cpu;
    bridge.stage_armed = false;
    if bridge.aot_run.is_some() && cpu.aot_active != 0 {
        cpu.aot_code_page_mask = bridge.code_page_mask[bridge.active_bank];
        update_max_code_off(bridge, cpu);
    } else {
        cpu.aot_code_page_mask = [0; CODE_PG_WORDS];
        bridge.max_code_off = 0;
    }
}

/// Activates (`enable != 0`, promoting the staged bank) or deactivates (`enable == 0`) the WASM JIT.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_enable_aot(enable: i32) {
    // SAFETY: single-threaded WASM runtime.
    let (dsp, bridge) = unsafe { (dsp_board_mut(), bridge_mut()) };
    let cpu = &mut dsp.cpu;
    if enable != 0 {
        bridge.active_bank = bridge.stage_bank;
        bridge.stage_armed = false;
        cpu.aot_code_page_mask = bridge.code_page_mask[bridge.active_bank];
        update_max_code_off(bridge, cpu);
        bridge.aot_run = Some(aot_stub_fn);
        cpu.aot_active = 1;
    } else {
        bridge.stage_armed = false;
        cpu.aot_code_page_mask = [0; CODE_PG_WORDS];
        bridge.max_code_off = 0;
        bridge.aot_run = None;
        cpu.aot_active = 0;
    }
}

/// Phase 0 indirect-table smoke hook preserved for `tests/wasm_table_spike.mjs`.
///
/// Returns `-2` when AOT is disabled, `-1` when hitting the unpatched stub, or
/// the patched JIT function's return value once `__indirect_function_table` is updated.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_call_aot_spike(cycle_limit: u64) -> i32 {
    // SAFETY: single-threaded WASM runtime.
    let func = unsafe { bridge_ref().aot_run };
    match func {
        Some(f) => f(core::ptr::null_mut(), cycle_limit),
        None => -2,
    }
}

// ---- 18 Direct WASM-to-WASM Runtime Helpers ----

#[inline]
unsafe fn active_cpu_and_state<'a>(
    cpu_ptr: *mut C674xCpu,
) -> (&'a mut C674xCpu, &'a mut DspBoardState) {
    // SAFETY: `cpu_ptr` comes from `WasmAotHook::run` (or direct unit test) and
    // `ACTIVE_DSP_STATE` holds the disjoint `&mut DspBoardState` passed alongside it.
    unsafe {
        let state_ptr = ACTIVE_DSP_STATE.0.get();
        if state_ptr.is_null() {
            let dsp = dsp_board_mut();
            let cpu = if cpu_ptr.is_null() {
                &mut dsp.cpu
            } else {
                &mut *cpu_ptr
            };
            (cpu, &mut dsp.state)
        } else {
            (&mut *cpu_ptr, &mut *state_ptr)
        }
    }
}

/// Runtime helper: executes a cold 32-bit instruction descriptor from the active bank.
///
/// # Safety
/// `cpu_ptr` must be a valid pointer to the active [`C674xCpu`] (provided by `aot_run`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rt_exec_cold32(cpu_ptr: *mut C674xCpu, cold_idx: u32) {
    if (cold_idx as usize) >= DISC_MAX_COLD {
        return;
    }
    // SAFETY: single-threaded WASM runtime; `ci` is copied before invoking core helpers.
    unsafe {
        let b = bridge_ref();
        let ci = b.disc_cold[b.active_bank][cold_idx as usize];
        let (cpu, state) = active_cpu_and_state(cpu_ptr);
        let mut hook = WasmAotHook;
        let mut bus = DspBus {
            state,
            aot: Some(&mut hook),
        };
        cpu.rt_exec_cold32(&mut bus, &ci);
    }
}

/// Runtime helper: executes a cold 16-bit compact instruction descriptor from the active bank.
///
/// # Safety
/// `cpu_ptr` must be a valid pointer to the active [`C674xCpu`] (provided by `aot_run`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rt_exec_cold16(cpu_ptr: *mut C674xCpu, cold_idx: u32) {
    if (cold_idx as usize) >= DISC_MAX_COLD {
        return;
    }
    // SAFETY: single-threaded WASM runtime.
    unsafe {
        let b = bridge_ref();
        let ci = b.disc_cold[b.active_bank][cold_idx as usize];
        let (cpu, state) = active_cpu_and_state(cpu_ptr);
        let mut hook = WasmAotHook;
        let mut bus = DspBus {
            state,
            aot: Some(&mut hook),
        };
        cpu.rt_exec_cold16(&mut bus, &ci);
    }
}

/// Runtime helper: handles `IDLE` / `SPLOOP*` packet-tail control transitions.
///
/// # Safety
/// `cpu_ptr` must be a valid pointer to the active [`C674xCpu`] (provided by `aot_run`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rt_handle_ctrl(
    cpu_ptr: *mut C674xCpu,
    has_ctrl: u32,
    ctrl_cold_idx: u32,
    next_pc: u32,
    span: u32,
) -> i32 {
    if (ctrl_cold_idx as usize) >= DISC_MAX_COLD {
        return C674xStatus::FaultDecode as i32;
    }
    // SAFETY: single-threaded WASM runtime.
    unsafe {
        let b = bridge_ref();
        let ci = b.disc_cold[b.active_bank][ctrl_cold_idx as usize];
        let (cpu, state) = active_cpu_and_state(cpu_ptr);
        let mut hook = WasmAotHook;
        let mut bus = DspBus {
            state,
            aot: Some(&mut hook),
        };
        cpu.rt_handle_ctrl(&mut bus, has_ctrl as u8, &ci, next_pc, span as u8) as i32
    }
}

/// Runtime helper: accepts maskable interrupt `irq_num` (`4..=15`).
///
/// # Safety
/// `cpu_ptr` must be a valid pointer to the active [`C674xCpu`] (provided by `aot_run`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rt_accept_irq(cpu_ptr: *mut C674xCpu, irq_num: u32) {
    // SAFETY: single-threaded WASM runtime.
    unsafe {
        let (cpu, state) = active_cpu_and_state(cpu_ptr);
        let mut hook = WasmAotHook;
        let mut bus = DspBus {
            state,
            aot: Some(&mut hook),
        };
        cpu.rt_accept_irq(&mut bus, irq_num);
    }
}

/// Runtime helper: 32-bit peripheral MMIO read.
///
/// # Safety
/// `cpu_ptr` must be a valid pointer to the active [`C674xCpu`] (provided by `aot_run`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rt_mmio_read32(cpu_ptr: *mut C674xCpu, addr: u32) -> u32 {
    // SAFETY: single-threaded WASM runtime.
    unsafe {
        let (cpu, state) = active_cpu_and_state(cpu_ptr);
        let mut bus = DspBus { state, aot: None };
        bus.mmio_read(cpu, addr, 4) as u32
    }
}

/// Runtime helper: 16-bit peripheral MMIO read.
///
/// # Safety
/// `cpu_ptr` must be a valid pointer to the active [`C674xCpu`] (provided by `aot_run`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rt_mmio_read16(cpu_ptr: *mut C674xCpu, addr: u32) -> u32 {
    // SAFETY: single-threaded WASM runtime.
    unsafe {
        let (cpu, state) = active_cpu_and_state(cpu_ptr);
        let mut bus = DspBus { state, aot: None };
        bus.mmio_read(cpu, addr, 2) as u32
    }
}

/// Runtime helper: 8-bit peripheral MMIO read.
///
/// # Safety
/// `cpu_ptr` must be a valid pointer to the active [`C674xCpu`] (provided by `aot_run`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rt_mmio_read8(cpu_ptr: *mut C674xCpu, addr: u32) -> u32 {
    // SAFETY: single-threaded WASM runtime.
    unsafe {
        let (cpu, state) = active_cpu_and_state(cpu_ptr);
        let mut bus = DspBus { state, aot: None };
        bus.mmio_read(cpu, addr, 1) as u32
    }
}

/// Runtime helper: 64-bit peripheral MMIO read.
///
/// # Safety
/// `cpu_ptr` must be a valid pointer to the active [`C674xCpu`] (provided by `aot_run`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rt_mmio_read64(cpu_ptr: *mut C674xCpu, addr: u32) -> u64 {
    // SAFETY: single-threaded WASM runtime.
    unsafe {
        let (cpu, state) = active_cpu_and_state(cpu_ptr);
        let mut bus = DspBus { state, aot: None };
        bus.mmio_read(cpu, addr, 8)
    }
}

/// Runtime helper: 32-bit peripheral MMIO write.
///
/// # Safety
/// `cpu_ptr` must be a valid pointer to the active [`C674xCpu`] (provided by `aot_run`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rt_mmio_write32(cpu_ptr: *mut C674xCpu, addr: u32, val: u32) {
    // SAFETY: single-threaded WASM runtime.
    unsafe {
        let (cpu, state) = active_cpu_and_state(cpu_ptr);
        let mut bus = DspBus { state, aot: None };
        bus.mmio_write(cpu, addr, 4, u64::from(val));
    }
}

/// Runtime helper: 16-bit peripheral MMIO write.
///
/// # Safety
/// `cpu_ptr` must be a valid pointer to the active [`C674xCpu`] (provided by `aot_run`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rt_mmio_write16(cpu_ptr: *mut C674xCpu, addr: u32, val: u32) {
    // SAFETY: single-threaded WASM runtime.
    unsafe {
        let (cpu, state) = active_cpu_and_state(cpu_ptr);
        let mut bus = DspBus { state, aot: None };
        bus.mmio_write(cpu, addr, 2, u64::from(val));
    }
}

/// Runtime helper: 8-bit peripheral MMIO write.
///
/// # Safety
/// `cpu_ptr` must be a valid pointer to the active [`C674xCpu`] (provided by `aot_run`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rt_mmio_write8(cpu_ptr: *mut C674xCpu, addr: u32, val: u32) {
    // SAFETY: single-threaded WASM runtime.
    unsafe {
        let (cpu, state) = active_cpu_and_state(cpu_ptr);
        let mut bus = DspBus { state, aot: None };
        bus.mmio_write(cpu, addr, 1, u64::from(val));
    }
}

/// Runtime helper: 64-bit peripheral MMIO write.
///
/// # Safety
/// `cpu_ptr` must be a valid pointer to the active [`C674xCpu`] (provided by `aot_run`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rt_mmio_write64(cpu_ptr: *mut C674xCpu, addr: u32, val: u64) {
    // SAFETY: single-threaded WASM runtime.
    unsafe {
        let (cpu, state) = active_cpu_and_state(cpu_ptr);
        let mut bus = DspBus { state, aot: None };
        bus.mmio_write(cpu, addr, 8, val);
    }
}

/// Runtime helper: watched L2 RAM write observer (audio/TX state + DVS state guard).
///
/// # Safety
/// `cpu_ptr` must be a valid pointer to the active [`C674xCpu`] (provided by `aot_run`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rt_on_l2_write(cpu_ptr: *mut C674xCpu, addr: u32, size: u32, val: u64) {
    // SAFETY: single-threaded WASM runtime.
    unsafe {
        let (cpu, state) = active_cpu_and_state(cpu_ptr);
        let mut bus = DspBus { state, aot: None };
        bus.on_l2_write(cpu, addr, size, val);
    }
}

/// Runtime helper: IEEE-754 slow path for single-precision FP ops (`ADDSP`/`SUBSP`/`MPYSP`/`MPYSP2DP`/`SPDP`/`INTSP`).
///
/// # Safety
/// `cpu_ptr` must be a valid pointer to the active [`C674xCpu`] (provided by `aot_run`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rt_fp_slow_sp(
    cpu_ptr: *mut C674xCpu,
    op_kind: u32,
    a: u32,
    b: u32,
    dst: u32,
    aux: u32,
) {
    if cpu_ptr.is_null() {
        return;
    }
    // SAFETY: single-threaded WASM runtime; `cpu_ptr` is valid for the duration of `aot_run`.
    unsafe {
        (*cpu_ptr).rt_fp_slow_sp(op_kind as u8, a, b, dst as u8, aux as u8);
    }
}

/// Runtime helper: IEEE-754 slow path for `DPSP` conversion.
///
/// # Safety
/// `cpu_ptr` must be a valid pointer to the active [`C674xCpu`] (provided by `aot_run`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rt_fp_slow_dpsp(cpu_ptr: *mut C674xCpu, raw: u64, dst: u32, aux: u32) {
    if cpu_ptr.is_null() {
        return;
    }
    // SAFETY: single-threaded WASM runtime.
    unsafe {
        (*cpu_ptr).rt_fp_slow_dpsp(raw, dst as u8, aux as u8);
    }
}

/// Runtime helper: commits slow/control-register writebacks scheduled for `cpu.cycle`.
///
/// # Safety
/// `cpu_ptr` must be a valid pointer to the active [`C674xCpu`] (provided by `aot_run`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rt_commit_wb_slow(cpu_ptr: *mut C674xCpu) {
    if cpu_ptr.is_null() {
        return;
    }
    // SAFETY: single-threaded WASM runtime.
    unsafe {
        (*cpu_ptr).commit_writebacks();
    }
}

/// Runtime helper: checks whether an L2 store invalidated cached packets or active/staged JIT pages.
///
/// # Safety
/// `cpu_ptr` must be a valid pointer to the active [`C674xCpu`] (provided by `aot_run`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rt_check_l2_write(cpu_ptr: *mut C674xCpu, off: u32, size: u32) {
    // SAFETY: single-threaded WASM runtime.
    unsafe {
        let (cpu, state) = active_cpu_and_state(cpu_ptr);
        let mut hook = WasmAotHook;
        let mut bus = DspBus {
            state,
            aot: Some(&mut hook),
        };
        cpu.rt_check_l2_write(&mut bus, off, size);
    }
}

/// Runtime helper: records a fail-closed CPU fault (`C674xStatus`).
///
/// # Safety
/// `cpu_ptr` must be a valid pointer to the active [`C674xCpu`] (provided by `aot_run`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rt_set_fault(cpu_ptr: *mut C674xCpu, st: u32, addr: u32) {
    if cpu_ptr.is_null() {
        return;
    }
    // SAFETY: single-threaded WASM runtime.
    unsafe {
        (*cpu_ptr).set_fault(C674xStatus::from_u8(st as u8), addr);
    }
}

// ---- Exact Struct Offset / Capacity Export for JS Bytecode Emitter ----

/// Returns exact byte offsets, struct sizes, and capacities queried by
/// `site/web/c674x_wasm_jit.js`'s `readOffsets()` (`id` `0..=71`).
#[unsafe(no_mangle)]
pub extern "C" fn wasm_offset(id: u32) -> u32 {
    let val: usize = match id {
        0 => offset_of!(C674xCpu, gpr),
        1 => offset_of!(C674xCpu, ctrl),
        2 => offset_of!(C674xCpu, pipe_ilc),
        3 => offset_of!(C674xCpu, pc),
        4 => offset_of!(C674xCpu, cycle),
        5 => offset_of!(C674xCpu, active_cycles),
        6 => offset_of!(C674xCpu, packets_executed),
        7 => offset_of!(C674xCpu, nop_remaining),
        8 => offset_of!(C674xCpu, status),
        9 => offset_of!(C674xCpu, watch_pc),
        10 => offset_of!(C674xCpu, watch_pc_cycle),
        11 => offset_of!(C674xCpu, watch_pc_hit),
        12 => offset_of!(C674xCpu, stop_on_breakpoint),
        13 => offset_of!(C674xCpu, breakpoint_pc),
        14 => offset_of!(C674xCpu, run_limit),
        15 => offset_of!(C674xCpu, wb),
        16 => size_of::<C674xWbSlot>(),
        17 => offset_of!(C674xWbSlot, reg),
        18 => offset_of!(C674xWbSlot, val),
        19 => offset_of!(C674xWbSlot, mask),
        20 => offset_of!(C674xWbSlot, count),
        21 => offset_of!(C674xWbSlot, has_slow),
        22 => offset_of!(C674xCpu, wb_mask),
        23 => offset_of!(C674xCpu, wb_slow_mask),
        24 => offset_of!(C674xCpu, total_pending_wb),
        25 => offset_of!(C674xCpu, deferred_count),
        26 => offset_of!(C674xCpu, br_cycle),
        27 => offset_of!(C674xCpu, br_target),
        28 => offset_of!(C674xCpu, br_count),
        29 => offset_of!(C674xCpu, loop_state.active),
        30 => offset_of!(C674xCpu, loop_state.kind),
        31 => offset_of!(C674xCpu, loop_state.ii),
        32 => offset_of!(C674xCpu, loop_state.initially_zero),
        33 => offset_of!(C674xCpu, loop_state.post_body_started),
        34 => offset_of!(C674xCpu, loop_state.dynlen),
        35 => offset_of!(C674xCpu, loop_state.steady_ready),
        36 => offset_of!(C674xCpu, loop_state.ph),
        37 => offset_of!(C674xCpu, loop_state.t),
        38 => offset_of!(C674xCpu, loop_state.ilc),
        39 => offset_of!(C674xCpu, loop_state.final_iteration),
        40 => offset_of!(C674xCpu, loop_state.tpl_ptr),
        41 => offset_of!(C674xSploopTpl, body_start_pc),
        42 => offset_of!(C674xSploopTpl, ii),
        43 => offset_of!(C674xSploopTpl, dynlen),
        44 => offset_of!(C674xSploopTpl, steady_count),
        45 => offset_of!(C674xSploopTpl, steady_ops),
        46 => size_of::<C674xSploopTpl>(),
        47 => size_of::<JitPktRec>(),
        48 => size_of::<C674xOp>(),
        49 => offset_of!(C674xCpu, bus_watch_write_lo),
        50 => offset_of!(C674xCpu, bus_watch_write_hi),
        51 => offset_of!(C674xCpu, bus_has_on_l2_write),
        52 => offset_of!(C674xCpu, aot_active),
        53 => offset_of!(C674xSploopTpl, cycles),
        54 => size_of::<C674xLoopCycle>(),
        55 => offset_of!(C674xLoopCycle, ops),
        56 => offset_of!(C674xLoopCycle, compiled),
        57 => offset_of!(C674xLoopCycle, count),
        58 => offset_of!(C674xLoopCycle, mask),
        59 => size_of::<C674xInsn>(),
        60 => offset_of!(C674xInsn, unit_bit),
        61 => offset_of!(C674xInsn, flags),
        62 => offset_of!(C674xCpu, loop_state.post_body_pc),
        63 => offset_of!(C674xCpu, loop_state.drain_end),
        64 => offset_of!(C674xCpu, loop_state.first_post_body_cycle),
        65 => offset_of!(C674xCpu, loop_state.fetch_delay),
        66 => offset_of!(C674xCpu, loop_state.post_body_nop_remaining),
        67 => offset_of!(C674xSploopTpl, post_body_pc),
        68 => offset_of!(C674xSploopTpl, fetch_delay),
        69 => LOOP_STEADY_CAP,
        70 => offset_of!(C674xCpu, bus_watch_write2_lo),
        71 => offset_of!(C674xCpu, bus_watch_write2_hi),
        _ => 0,
    };
    val as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static BRIDGE_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn record_decoded_pkt_rejects_when_cold_pool_full() {
        let _guard = BRIDGE_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // SAFETY: serialized by BRIDGE_TEST_LOCK.
        let bridge = unsafe { bridge_mut() };
        bridge.disc_pkt_count = 0;
        bridge.disc_op_count = 0;
        bridge.disc_cold_count = (DISC_MAX_COLD - 1) as u32;
        bridge.stage_bank = 0;
        bridge.pkt_hw_mask[0].fill(0);

        let dpkt = C674xDecodedPkt {
            pc: DSP_L2_BASE,
            next_pc: DSP_L2_BASE + 4,
            op_count: 1,
            cold_count: 1,
            has_ctrl: 1, // needs 2 cold slots, only 1 left
            ..C674xDecodedPkt::default()
        };

        assert!(!record_decoded_pkt(bridge, 0, &dpkt));
        assert_eq!(bridge.disc_pkt_count, 0);
        assert_eq!(bridge.disc_op_count, 0);
        assert_eq!(bridge.disc_cold_count, (DISC_MAX_COLD - 1) as u32);
        assert_eq!(bridge.pkt_hw_mask[0][0], 0);
    }

    #[test]
    fn record_decoded_pkt_watches_fetch_packet_header_word() {
        let _guard = BRIDGE_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // SAFETY: serialized by BRIDGE_TEST_LOCK.
        let bridge = unsafe { bridge_mut() };
        bridge.disc_pkt_count = 0;
        bridge.disc_op_count = 0;
        bridge.disc_cold_count = 0;
        bridge.stage_bank = 0;
        bridge.pkt_hw_mask[0].fill(0);
        bridge.code_hw_mask[0].fill(0);
        bridge.code_page_mask[0].fill(0);

        let mut dpkt = C674xDecodedPkt {
            pc: DSP_L2_BASE + 0x40,
            next_pc: DSP_L2_BASE + 0x44,
            op_count: 1,
            raw_count: 1,
            ..C674xDecodedPkt::default()
        };
        dpkt.insn_addrs[0] = DSP_L2_BASE + 0x40;

        assert!(record_decoded_pkt(bridge, 0x20, &dpkt));
        // Fetch-packet header word at offset 0x40 + 28 = 0x5c (halfwords 0x2e and 0x2f)
        let hdr_hw0 = 0x5cusize >> 1;
        let hdr_hw1 = 0x5eusize >> 1;
        assert_ne!(
            bridge.code_hw_mask[0][hdr_hw0 >> 6] & (1u64 << (hdr_hw0 & 63)),
            0
        );
        assert_ne!(
            bridge.code_hw_mask[0][hdr_hw1 >> 6] & (1u64 << (hdr_hw1 & 63)),
            0
        );
    }
}
