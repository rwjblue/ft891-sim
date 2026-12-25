//! Cycle-accurate `TMS320C674x` execution engine: writeback ring, memory/AMR
//! accessors, 16-bit compact and 32-bit standard instruction executors,
//! deferred DP hazard evaluation, and pre-decoded fast-op dispatch.

#![allow(clippy::float_cmp, clippy::inline_always, clippy::verbose_bit_mask)]

use crate::c674x::C674xBus;
use crate::c674x::decode::{
    cache_lookup_or_compile, creg_pair2, creg3, fetch_packet, in_l2_slice, mvc_ctrl_read_idx,
    mvc_ctrl_write_idx,
};
use crate::c674x::fp::{
    bits_u32, clamp_s16, clamp_u8, clamp_u16, fp_addsub_dp, fp_addsub_sp, fp_compare_dp,
    fp_compare_sp, fp_dp_to_int, fp_mpydp, fp_mpydp_phased, fp_mpysp, fp_mpysp2dp, fp_mpyspdp,
    fp_recip_dp, fp_recip_sp, fp_round_dp_to_sp, fp_sp_to_int, sat_s32, sat_s40, sext32, sext40,
    smpy16_op,
};
use crate::c674x::sploop::{active_tpl, launch_sploop};
use crate::c674x::types::{
    BR_QUEUE_CAP, C674xCpu, C674xCtrlReg, C674xDeferredEval, C674xInsn, C674xOp, C674xOpKind,
    C674xPacket, C674xStatus, DEFERRED_CAP, IF_IDLE, IF_SPKERNEL, IF_SPKERNELR, IF_SPMASK,
    REG_PIPE_ILC, REG_PIPE_RILC, UNIT_D1, UNIT_D2, WB_RING_MASK, WB_SLOT_CAP, load_wb_port, reg_a,
    reg_b,
};

/// Selects which cold instruction descriptor pool `Cold32`/`Cold16` ops index into.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ColdPoolSource {
    /// Index into `cpu.cache.cold_insns`.
    Cache,
    /// Index into the currently active `SPLOOP` template's `loop_cold`.
    LoopTpl,
}

// ---- Writeback Ring & Branch Queue ----

/// Queues a write to unified slot `slot` with bitmask `mask` at `cycle + delta`
/// claiming functional-unit / load write-port bitmask `port` (for GPR `slot < 64`).
pub(crate) fn schedule_write_port(
    cpu: &mut C674xCpu,
    delta: u32,
    slot: u8,
    val: u32,
    mask: u32,
    port: u16,
) {
    if delta == 0 {
        cpu.write_reg32(slot, val, mask);
        return;
    }
    let ring_idx = (cpu.cycle.wrapping_add(u64::from(delta)) & WB_RING_MASK) as usize;
    let s = &mut cpu.wb[ring_idx];
    let cnt = usize::from(s.count);
    if cnt == 0 {
        s.port_mask = 0;
    }
    if slot < 64 {
        if port != 0 && (s.port_mask & port) != 0 {
            cpu.set_fault(C674xStatus::FaultPipeline, cpu.pc);
            return;
        }
        for &existing in &s.reg[..cnt] {
            if existing == slot {
                cpu.set_fault(C674xStatus::FaultPipeline, cpu.pc);
                return;
            }
        }
    }
    if cnt >= WB_SLOT_CAP {
        cpu.set_fault(C674xStatus::FaultPipeline, cpu.pc);
        return;
    }
    if slot >= 64 || mask != 0xffff_ffff {
        if s.has_slow == 0 {
            s.mask[..cnt].fill(0xffff_ffff);
            s.has_slow = 1;
        }
        if slot == C674xCtrlReg::Csr.slot()
            || slot == C674xCtrlReg::Ier.slot()
            || slot == C674xCtrlReg::Ifr.slot()
            || slot == C674xCtrlReg::Amr.slot()
            || (slot == C674xCtrlReg::Fadcr.slot() && (mask & 0x0600_0600) != 0)
            || (slot == C674xCtrlReg::Fmcr.slot() && (mask & 0x0600_0600) != 0)
        {
            cpu.wb_slow_mask |= 1u16 << ring_idx;
        }
    }
    if slot < 64 {
        s.port_mask |= port;
    }
    s.reg[cnt] = slot;
    s.val[cnt] = val;
    if s.has_slow != 0 {
        s.mask[cnt] = mask;
    }
    s.count += 1;
    cpu.wb_mask |= 1u16 << ring_idx;
    cpu.total_pending_wb += 1;
}

/// Queues a write without claiming a functional-unit write port (used for control registers/tests).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn schedule_write(cpu: &mut C674xCpu, delta: u32, slot: u8, val: u32, mask: u32) {
    schedule_write_port(cpu, delta, slot, val, mask, 0);
}

/// Queues a same-cycle 64-bit / 40-bit GPR pair write claiming `port` once on `cycle + delta`.
#[inline]
fn schedule_gpr_pair_same_cycle(
    cpu: &mut C674xCpu,
    delta: u32,
    even_slot: u8,
    val: u64,
    port: u16,
) {
    let odd_slot = even_slot + 1;
    let ring_idx = (cpu.cycle.wrapping_add(u64::from(delta)) & WB_RING_MASK) as usize;
    let s = &mut cpu.wb[ring_idx];
    let cnt = usize::from(s.count);
    if cnt == 0 {
        s.port_mask = 0;
    }
    if port != 0 && (s.port_mask & port) != 0 {
        cpu.set_fault(C674xStatus::FaultPipeline, cpu.pc);
        return;
    }
    for &existing in &s.reg[..cnt] {
        if existing == even_slot || existing == odd_slot {
            cpu.set_fault(C674xStatus::FaultPipeline, cpu.pc);
            return;
        }
    }
    if cnt + 2 > WB_SLOT_CAP {
        cpu.set_fault(C674xStatus::FaultPipeline, cpu.pc);
        return;
    }
    s.port_mask |= port;
    s.reg[cnt] = even_slot;
    s.val[cnt] = val as u32;
    s.reg[cnt + 1] = odd_slot;
    s.val[cnt + 1] = (val >> 32) as u32;
    if s.has_slow != 0 {
        s.mask[cnt] = 0xffff_ffff;
        s.mask[cnt + 1] = 0xffff_ffff;
    }
    s.count = (cnt + 2) as u8;
    cpu.wb_mask |= 1u16 << ring_idx;
    cpu.total_pending_wb += 2;
}

/// Queues a split or simultaneous 64-bit register-pair write (`even_slot`, `even_slot + 1`).
///
/// Same-cycle pairs (`delay_lo == delay_hi`, e.g., `LDDW`, 64-bit `MPY32`, 40-bit long ops)
/// claim `port` once on that cycle; split-cycle DP pairs (`delay_lo != delay_hi`, e.g.,
/// `SPDP`, `INTDP`, `ADDDP`, `MPYDP`) claim `port` on both retire cycles.
#[inline]
pub(crate) fn schedule_write_pair_port(
    cpu: &mut C674xCpu,
    delay_lo: u32,
    delay_hi: u32,
    even_slot: u8,
    val: u64,
    port: u16,
) {
    if delay_lo == delay_hi && delay_lo > 0 {
        schedule_gpr_pair_same_cycle(cpu, delay_lo, even_slot, val, port);
        return;
    }
    schedule_write_port(cpu, delay_lo, even_slot, val as u32, 0xffff_ffff, port);
    if cpu.status != C674xStatus::Ok as u8 {
        return;
    }
    schedule_write_port(
        cpu,
        delay_hi,
        even_slot + 1,
        (val >> 32) as u32,
        0xffff_ffff,
        port,
    );
}

/// Queues a memory load writeback claiming the destination register file's load port (`T1`/`T2`).
#[inline]
fn schedule_load_write(cpu: &mut C674xCpu, delta: u32, dst_slot: u8, val: u32) {
    schedule_gpr_write(cpu, delta, dst_slot, val, load_wb_port(dst_slot));
}

/// Queues a 64-bit doubleword memory load writeback claiming `T1`/`T2` once on `cycle + delta`.
#[inline]
fn schedule_load_pair(cpu: &mut C674xCpu, delta: u32, even_slot: u8, val: u64) {
    schedule_gpr_pair_same_cycle(cpu, delta, even_slot, val, load_wb_port(even_slot));
}

/// Queues a bit-set (OR) update to a control register at `cycle + delta`.
#[inline]
pub(crate) fn schedule_or_ctrl(cpu: &mut C674xCpu, delta: u32, ctrl_reg: C674xCtrlReg, bits: u32) {
    if bits == 0 {
        return;
    }
    schedule_write_port(cpu, delta, ctrl_reg.slot(), bits, bits, 0);
}

/// Fast path to queue a full 32-bit GPR write (`slot < 64`) at `cycle + delta` claiming `port`.
#[inline(always)]
pub(crate) fn schedule_gpr_write(cpu: &mut C674xCpu, delta: u32, slot: u8, val: u32, port: u16) {
    let ring_idx = (cpu.cycle.wrapping_add(u64::from(delta)) & WB_RING_MASK) as usize;
    let s = &mut cpu.wb[ring_idx];
    let cnt = usize::from(s.count);
    if cnt == 0 {
        s.port_mask = 0;
    } else {
        if port != 0 && (s.port_mask & port) != 0 {
            cpu.set_fault(C674xStatus::FaultPipeline, cpu.pc);
            return;
        }
        for &existing in &s.reg[..cnt] {
            if existing == slot {
                cpu.set_fault(C674xStatus::FaultPipeline, cpu.pc);
                return;
            }
        }
    }
    if cnt >= WB_SLOT_CAP {
        cpu.set_fault(C674xStatus::FaultPipeline, cpu.pc);
        return;
    }
    s.port_mask |= port;
    s.reg[cnt] = slot;
    s.val[cnt] = val;
    if s.has_slow != 0 {
        s.mask[cnt] = 0xffff_ffff;
    }
    s.count = (cnt + 1) as u8;
    cpu.wb_mask |= 1u16 << ring_idx;
    cpu.total_pending_wb += 1;
}

#[cold]
#[inline(never)]
fn commit_wb_slow_slot(cpu: &mut C674xCpu, ring_idx: usize, bit: u16, n: usize) {
    for i in 0..n {
        let r = cpu.wb[ring_idx].reg[i];
        let v = cpu.wb[ring_idx].val[i];
        let m = cpu.wb[ring_idx].mask[i];
        if r < 64 && m == 0xffff_ffff {
            cpu.gpr[usize::from(r & 63)] = v;
        } else {
            cpu.write_reg32(r, v, m);
        }
    }
    cpu.wb[ring_idx].has_slow = 0;
    cpu.wb_slow_mask &= !bit;
}

/// Commits all writebacks scheduled for `cpu.cycle`.
#[inline(always)]
pub(crate) fn commit_wb_fast(cpu: &mut C674xCpu) {
    let ring_idx = (cpu.cycle & WB_RING_MASK) as usize;
    let bit = 1u16 << ring_idx;
    if (cpu.wb_mask & bit) == 0 {
        return;
    }
    let n = usize::from(cpu.wb[ring_idx].count).min(WB_SLOT_CAP);
    if cpu.wb[ring_idx].has_slow == 0 {
        for i in 0..n {
            let r = usize::from(cpu.wb[ring_idx].reg[i] & 63);
            let v = cpu.wb[ring_idx].val[i];
            cpu.gpr[r] = v;
        }
    } else {
        commit_wb_slow_slot(cpu, ring_idx, bit, n);
    }
    cpu.wb[ring_idx].count = 0;
    cpu.wb[ring_idx].port_mask = 0;
    cpu.wb_mask &= !bit;
    cpu.total_pending_wb -= n as u32;
}

fn has_pending_write_to(cpu: &C674xCpu, slot: u8, max_delta: u32) -> bool {
    if cpu.total_pending_wb == 0 {
        return false;
    }
    for d in 1..=max_delta {
        let ring_idx = (cpu.cycle.wrapping_add(u64::from(d)) & WB_RING_MASK) as usize;
        let s = &cpu.wb[ring_idx];
        for &r in &s.reg[..usize::from(s.count)] {
            if r == slot {
                return true;
            }
        }
    }
    false
}

/// Queues a delayed branch landing at `cycle + 6` (5 delay slots).
#[inline]
pub(crate) fn schedule_branch(cpu: &mut C674xCpu, target_pc: u32) {
    let cnt = usize::from(cpu.br_count);
    if cnt >= BR_QUEUE_CAP {
        cpu.set_fault(C674xStatus::FaultPipeline, target_pc);
        return;
    }
    cpu.br_cycle[cnt] = cpu.cycle.wrapping_add(6);
    cpu.br_target[cnt] = target_pc;
    cpu.br_count += 1;
}

/// Applies all branches whose landing cycle equals `cpu.cycle`.
#[inline]
pub(crate) fn apply_branch_landings(cpu: &mut C674xCpu) {
    let mut k = 0usize;
    while k < usize::from(cpu.br_count) {
        if cpu.br_cycle[k] == cpu.cycle {
            cpu.pc = cpu.br_target[k];
            cpu.nop_remaining = 0;
            cpu.br_count -= 1;
            let last = usize::from(cpu.br_count);
            cpu.br_cycle[k] = cpu.br_cycle[last];
            cpu.br_target[k] = cpu.br_target[last];
        } else {
            k += 1;
        }
    }
}

// ---- Memory Access & AMR Circular Addressing ----

/// Checks whether an L2 write at `(off, size)` touched a cached or AOT-compiled
/// 512-byte code page, invalidating caches as required.
#[inline]
pub(crate) fn cache_check_l2_write<B: C674xBus + ?Sized>(
    cpu: &mut C674xCpu,
    bus: &mut B,
    off: u32,
    size: u32,
) {
    let pg0 = off >> 9;
    let pg1 = off.wrapping_add(size.saturating_sub(1)) >> 9;
    if let Some(cache) = cpu.cache.as_mut() {
        let hit0 =
            pg0 < 512 && (cache.code_page_mask[(pg0 >> 6) as usize] & (1u64 << (pg0 & 63))) != 0;
        let hit1 = pg1 != pg0
            && pg1 < 512
            && (cache.code_page_mask[(pg1 >> 6) as usize] & (1u64 << (pg1 & 63))) != 0;
        if hit0 || hit1 {
            cache.invalidate();
        }
    }
    let hit0 =
        pg0 < 512 && (cpu.aot_code_page_mask[(pg0 >> 6) as usize] & (1u64 << (pg0 & 63))) != 0;
    let hit1 = pg1 != pg0
        && pg1 < 512
        && (cpu.aot_code_page_mask[(pg1 >> 6) as usize] & (1u64 << (pg1 & 63))) != 0;
    if hit0 || hit1 {
        bus.aot_check_l2_write(cpu, off, size);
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

fn mem_read<B: C674xBus + ?Sized>(cpu: &mut C674xCpu, bus: &mut B, addr: u32, size: u32) -> u64 {
    let l2_base = bus.l2_base();
    let l2 = bus.l2_ram();
    if in_l2_slice(l2, l2_base, addr, size) {
        let off = (addr - l2_base) as usize;
        return match size {
            4 => u64::from(u32::from_le_bytes([
                l2[off],
                l2[off + 1],
                l2[off + 2],
                l2[off + 3],
            ])),
            2 => u64::from(u16::from_le_bytes([l2[off], l2[off + 1]])),
            1 => u64::from(l2[off]),
            8 => u64::from_le_bytes([
                l2[off],
                l2[off + 1],
                l2[off + 2],
                l2[off + 3],
                l2[off + 4],
                l2[off + 5],
                l2[off + 6],
                l2[off + 7],
            ]),
            _ => 0,
        };
    }
    bus.mmio_read(cpu, addr, size)
}

fn mem_write<B: C674xBus + ?Sized>(
    cpu: &mut C674xCpu,
    bus: &mut B,
    addr: u32,
    size: u32,
    val: u64,
) {
    let l2_base = bus.l2_base();
    if in_l2_slice(bus.l2_ram(), l2_base, addr, size) {
        let off = addr - l2_base;
        if bus.has_on_l2_write() && l2_write_watched(cpu, addr, size) {
            bus.on_l2_write(cpu, addr, size, val);
            if cpu.status != C674xStatus::Ok as u8 {
                return;
            }
        }
        cache_check_l2_write(cpu, bus, off, size);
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

#[inline]
fn circular_mask(cpu: &C674xCpu, base_idx: u32, side: u32) -> u32 {
    if !(4..=7).contains(&base_idx) {
        return 0xffff_ffff;
    }
    let amr = cpu.ctrl[C674xCtrlReg::Amr.idx()];
    let shift = ((base_idx - 4) << 1) + (side << 3);
    let mode = (amr >> shift) & 3;
    if mode == 0 || mode == 3 {
        return 0xffff_ffff;
    }
    let block_bits = if mode == 2 {
        ((amr >> 21) & 31) + 1
    } else {
        ((amr >> 16) & 31) + 1
    };
    if block_bits >= 32 {
        return 0xffff_ffff;
    }
    (1u32 << block_bits) - 1
}

#[inline]
fn wrap_address(cpu: &C674xCpu, base: u32, delta: u32, base_idx: u32, side: u32) -> u32 {
    let mask = circular_mask(cpu, base_idx, side);
    (base & !mask) | (base.wrapping_add(delta) & mask)
}

fn mem_read_nonalign32<B: C674xBus + ?Sized>(
    cpu: &mut C674xCpu,
    bus: &mut B,
    addr: u32,
    base_idx: u32,
    side: u32,
) -> u32 {
    let mask = circular_mask(cpu, base_idx, side);
    let fixed = addr & !mask;
    let b0 = mem_read(cpu, bus, fixed | (addr & mask), 1) as u32;
    let b1 = mem_read(cpu, bus, fixed | (addr.wrapping_add(1) & mask), 1) as u32;
    let b2 = mem_read(cpu, bus, fixed | (addr.wrapping_add(2) & mask), 1) as u32;
    let b3 = mem_read(cpu, bus, fixed | (addr.wrapping_add(3) & mask), 1) as u32;
    b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
}

fn mem_read_nonalign64<B: C674xBus + ?Sized>(
    cpu: &mut C674xCpu,
    bus: &mut B,
    addr: u32,
    base_idx: u32,
    side: u32,
) -> u64 {
    let mask = circular_mask(cpu, base_idx, side);
    let fixed = addr & !mask;
    let mut out = 0u64;
    for i in 0..8u32 {
        out |= (mem_read(cpu, bus, fixed | (addr.wrapping_add(i) & mask), 1) & 0xff) << (i * 8);
    }
    out
}

fn mem_write_nonalign32<B: C674xBus + ?Sized>(
    cpu: &mut C674xCpu,
    bus: &mut B,
    addr: u32,
    val: u32,
    base_idx: u32,
    side: u32,
) {
    let mask = circular_mask(cpu, base_idx, side);
    let fixed = addr & !mask;
    for i in 0..4u32 {
        mem_write(
            cpu,
            bus,
            fixed | (addr.wrapping_add(i) & mask),
            1,
            u64::from((val >> (i * 8)) & 0xff),
        );
    }
}

fn mem_write_nonalign64<B: C674xBus + ?Sized>(
    cpu: &mut C674xCpu,
    bus: &mut B,
    addr: u32,
    val: u64,
    base_idx: u32,
    side: u32,
) {
    let mask = circular_mask(cpu, base_idx, side);
    let fixed = addr & !mask;
    for i in 0..8u32 {
        mem_write(
            cpu,
            bus,
            fixed | (addr.wrapping_add(i) & mask),
            1,
            (val >> (i * 8)) & 0xff,
        );
    }
}

#[inline]
fn l2_read32_fast<B: C674xBus + ?Sized>(cpu: &mut C674xCpu, bus: &mut B, addr: u32) -> u32 {
    let a = addr & !3;
    let l2_base = bus.l2_base();
    let l2 = bus.l2_ram();
    if in_l2_slice(l2, l2_base, a, 4) {
        let o = (a - l2_base) as usize;
        return u32::from_le_bytes([l2[o], l2[o + 1], l2[o + 2], l2[o + 3]]);
    }
    mem_read(cpu, bus, a, 4) as u32
}

#[inline]
fn l2_read64_fast<B: C674xBus + ?Sized>(cpu: &mut C674xCpu, bus: &mut B, addr: u32) -> u64 {
    let l2_base = bus.l2_base();
    let l2 = bus.l2_ram();
    if in_l2_slice(l2, l2_base, addr, 8) {
        let o = (addr - l2_base) as usize;
        return u64::from_le_bytes([
            l2[o],
            l2[o + 1],
            l2[o + 2],
            l2[o + 3],
            l2[o + 4],
            l2[o + 5],
            l2[o + 6],
            l2[o + 7],
        ]);
    }
    mem_read(cpu, bus, addr, 8)
}

#[inline]
fn l2_read16_fast<B: C674xBus + ?Sized>(cpu: &mut C674xCpu, bus: &mut B, addr: u32) -> u32 {
    let l2_base = bus.l2_base();
    let l2 = bus.l2_ram();
    if in_l2_slice(l2, l2_base, addr, 2) {
        let o = (addr - l2_base) as usize;
        return u32::from(u16::from_le_bytes([l2[o], l2[o + 1]]));
    }
    mem_read(cpu, bus, addr, 2) as u32
}

#[inline]
fn l2_read8_fast<B: C674xBus + ?Sized>(cpu: &mut C674xCpu, bus: &mut B, addr: u32) -> u32 {
    let l2_base = bus.l2_base();
    let l2 = bus.l2_ram();
    if in_l2_slice(l2, l2_base, addr, 1) {
        return u32::from(l2[(addr - l2_base) as usize]);
    }
    mem_read(cpu, bus, addr, 1) as u32
}

#[inline]
fn l2_write32_fast<B: C674xBus + ?Sized>(cpu: &mut C674xCpu, bus: &mut B, addr: u32, val: u32) {
    let l2_base = bus.l2_base();
    if in_l2_slice(bus.l2_ram(), l2_base, addr, 4) {
        let off = addr - l2_base;
        if bus.has_on_l2_write() && l2_write_watched(cpu, addr, 4) {
            bus.on_l2_write(cpu, addr, 4, u64::from(val));
            if cpu.status != C674xStatus::Ok as u8 {
                return;
            }
        }
        cache_check_l2_write(cpu, bus, off, 4);
        let o = off as usize;
        bus.l2_ram_mut()[o..o + 4].copy_from_slice(&val.to_le_bytes());
        return;
    }
    mem_write(cpu, bus, addr, 4, u64::from(val));
}

#[inline]
fn l2_write64_fast<B: C674xBus + ?Sized>(cpu: &mut C674xCpu, bus: &mut B, addr: u32, val: u64) {
    let l2_base = bus.l2_base();
    if in_l2_slice(bus.l2_ram(), l2_base, addr, 8) {
        let off = addr - l2_base;
        if bus.has_on_l2_write() && l2_write_watched(cpu, addr, 8) {
            bus.on_l2_write(cpu, addr, 8, val);
            if cpu.status != C674xStatus::Ok as u8 {
                return;
            }
        }
        cache_check_l2_write(cpu, bus, off, 8);
        let o = off as usize;
        bus.l2_ram_mut()[o..o + 8].copy_from_slice(&val.to_le_bytes());
        return;
    }
    mem_write(cpu, bus, addr, 8, val);
}

#[inline]
fn l2_write16_fast<B: C674xBus + ?Sized>(cpu: &mut C674xCpu, bus: &mut B, addr: u32, val: u32) {
    let l2_base = bus.l2_base();
    if in_l2_slice(bus.l2_ram(), l2_base, addr, 2) {
        let off = addr - l2_base;
        if bus.has_on_l2_write() && l2_write_watched(cpu, addr, 2) {
            bus.on_l2_write(cpu, addr, 2, u64::from(val & 0xffff));
            if cpu.status != C674xStatus::Ok as u8 {
                return;
            }
        }
        cache_check_l2_write(cpu, bus, off, 2);
        let o = off as usize;
        bus.l2_ram_mut()[o..o + 2].copy_from_slice(&(val as u16).to_le_bytes());
        return;
    }
    mem_write(cpu, bus, addr, 2, u64::from(val & 0xffff));
}

#[inline]
fn l2_write8_fast<B: C674xBus + ?Sized>(cpu: &mut C674xCpu, bus: &mut B, addr: u32, val: u32) {
    let l2_base = bus.l2_base();
    if in_l2_slice(bus.l2_ram(), l2_base, addr, 1) {
        let off = addr - l2_base;
        if bus.has_on_l2_write() && l2_write_watched(cpu, addr, 1) {
            bus.on_l2_write(cpu, addr, 1, u64::from(val & 0xff));
            if cpu.status != C674xStatus::Ok as u8 {
                return;
            }
        }
        cache_check_l2_write(cpu, bus, off, 1);
        bus.l2_ram_mut()[off as usize] = val as u8;
        return;
    }
    mem_write(cpu, bus, addr, 1, u64::from(val & 0xff));
}

// ---- Predicate & Register Snapshot Helpers ----

/// Evaluates a C674x predicate (`pred_reg < 0` is unconditional).
#[inline]
pub(crate) fn eval_pred(
    cpu: &C674xCpu,
    pred_reg: i8,
    pred_inv: u8,
    reg_override: Option<&[u32; 64]>,
) -> bool {
    if pred_reg < 0 {
        return true;
    }
    let idx = pred_reg as usize;
    let v = match reg_override {
        Some(ov) => ov[idx],
        None => cpu.gpr[idx],
    };
    if pred_inv != 0 { v == 0 } else { v != 0 }
}

#[inline]
fn read_gpr32(cpu: &C674xCpu, slot: u8, reg_override: Option<&[u32; 64]>) -> u32 {
    match reg_override {
        Some(ov) => ov[usize::from(slot)],
        None => cpu.gpr[usize::from(slot)],
    }
}

#[inline]
fn read_gpr64(cpu: &C674xCpu, even_slot: u8, reg_override: Option<&[u32; 64]>) -> u64 {
    // Low word from E1 snapshot (if deferred), high word live.
    let lo = match reg_override {
        Some(ov) => ov[usize::from(even_slot)],
        None => cpu.gpr[usize::from(even_slot)],
    };
    let hi = cpu.gpr[usize::from(even_slot + 1)];
    (u64::from(hi) << 32) | u64::from(lo)
}

// ---- Compact 16-bit Instruction Execution ----

fn exec_compact_ldst<B: C674xBus + ?Sized>(
    cpu: &mut C674xCpu,
    bus: &mut B,
    ci: &C674xInsn,
    hw: u16,
) {
    let h = u32::from(hw);
    let s = h & 1;
    let ldst = (h >> 3) & 1;
    let sz = (h >> 9) & 1;
    let t = (h >> 12) & 1;
    let j10 = (h >> 10) & 1;
    let j11 = (h >> 11) & 1;
    let dsz = u32::from(ci.hdr_dsz);
    let rs = u32::from(ci.hdr_rs);
    let ptr_idx = 4 + ((h >> 7) & 3);
    let ptr_slot = ((if s != 0 { 32 } else { 0 }) + ptr_idx) as u8;
    let ptr_val = cpu.gpr[usize::from(ptr_slot)];

    let is_dw = sz == 0 && dsz >= 4;
    let (kind, scale): (u32, u32) = if is_dw {
        let na = (h >> 4) & 1;
        (
            if na != 0 { 7 } else { 6 },
            if na != 0 && !(j10 != 0 && j11 != 0) {
                0
            } else {
                3
            },
        )
    } else if sz == 0 {
        (0, 2)
    } else {
        match dsz {
            0 => (1, 0),
            1 | 5 => (2, 0),
            2 => (3, 1),
            4 => (0, 2),
            6 => (5, 2),
            _ => (4, 1),
        }
    };

    let (eff, xfer_addr, update_ptr) = if j10 == 0 {
        let ucst4 = (j11 << 3) | ((h >> 13) & 7);
        let delta = ucst4 << scale;
        let e = wrap_address(cpu, ptr_val, delta, ptr_idx, s);
        (e, e, false)
    } else if j11 == 0 {
        let off_slot = creg3(s, rs, (h >> 13) & 7);
        let delta = cpu.gpr[usize::from(off_slot)].wrapping_shl(scale);
        let e = wrap_address(cpu, ptr_val, delta, ptr_idx, s);
        (e, e, false)
    } else {
        let ucst2 = ((h >> 13) & 1) + 1;
        let j14 = (h >> 14) & 1;
        let delta = ucst2 << scale;
        if j14 != 0 {
            let e = wrap_address(cpu, ptr_val, 0u32.wrapping_sub(delta), ptr_idx, s);
            (e, e, true)
        } else {
            let e = wrap_address(cpu, ptr_val, delta, ptr_idx, s);
            (e, ptr_val, true)
        }
    };

    if update_ptr {
        schedule_write_port(cpu, 1, ptr_slot, eff, 0xffff_ffff, u16::from(ci.unit_bit));
    }

    if is_dw {
        let pair = creg_pair2(t, rs, (h >> 5) & 3);
        if ldst != 0 {
            let val = if kind == 7 {
                mem_read_nonalign64(cpu, bus, xfer_addr, ptr_idx, s)
            } else {
                mem_read(cpu, bus, xfer_addr, 8)
            };
            schedule_load_pair(cpu, 5, pair, val);
        } else {
            let val = (u64::from(cpu.gpr[usize::from(pair + 1)]) << 32)
                | u64::from(cpu.gpr[usize::from(pair)]);
            if kind == 7 {
                mem_write_nonalign64(cpu, bus, xfer_addr, val, ptr_idx, s);
            } else {
                mem_write(cpu, bus, xfer_addr, 8, val);
            }
        }
    } else {
        let dslot = creg3(t, rs, (h >> 4) & 7);
        if ldst != 0 {
            let val = match kind {
                0 => mem_read(cpu, bus, xfer_addr & !3, 4) as u32,
                1 => mem_read(cpu, bus, xfer_addr, 1) as u32,
                2 => sext32(mem_read(cpu, bus, xfer_addr, 1) as u32, 8) as u32,
                3 => mem_read(cpu, bus, xfer_addr, 2) as u32,
                4 => sext32(mem_read(cpu, bus, xfer_addr, 2) as u32, 16) as u32,
                _ => mem_read_nonalign32(cpu, bus, xfer_addr, ptr_idx, s),
            };
            schedule_load_write(cpu, 5, dslot, val);
        } else {
            let val = cpu.gpr[usize::from(dslot)];
            match kind {
                0 => mem_write(cpu, bus, xfer_addr, 4, u64::from(val)),
                1 | 2 => mem_write(cpu, bus, xfer_addr, 1, u64::from(val & 0xff)),
                3 | 4 => mem_write(cpu, bus, xfer_addr, 2, u64::from(val & 0xffff)),
                _ => mem_write_nonalign32(cpu, bus, xfer_addr, val, ptr_idx, s),
            }
        }
    }
}

/// Executes a single 16-bit compact instruction.
#[allow(clippy::too_many_lines, clippy::many_single_char_names)]
pub(crate) fn exec_insn16<B: C674xBus + ?Sized>(cpu: &mut C674xCpu, bus: &mut B, ci: &C674xInsn) {
    let unit_port = u16::from(ci.unit_bit);
    let schedule_write = |cpu: &mut C674xCpu, delta: u32, slot: u8, val: u32, mask: u32| {
        schedule_write_port(cpu, delta, slot, val, mask, unit_port);
    };
    let hw = ci.raw as u16;
    let h = u32::from(hw);
    let s = h & 1;
    let low2 = (h >> 1) & 3;
    let rs = u32::from(ci.hdr_rs);
    let br = u32::from(ci.hdr_br_sat & 1);
    let sat = u32::from((ci.hdr_br_sat >> 1) & 1);
    let t = (h >> 12) & 1;
    let xside = s ^ t;

    if ci.loop_kind != 0
        || (ci.flags & (IF_SPKERNEL | IF_SPKERNELR | IF_SPMASK)) != 0
        || (h & 0x1fff) == 0x0c6e
    {
        return;
    }

    if low2 == 2 {
        if (h & 0x8c07) == 0x8c05 {
            let ucst5 = (((h >> 7) & 7) << 2) | ((h >> 13) & 3);
            let addr = cpu.gpr[usize::from(reg_b(15))].wrapping_add(ucst5 << 2);
            let dslot = creg3(t, rs, (h >> 4) & 7);
            if ((h >> 3) & 1) != 0 {
                let val = mem_read(cpu, bus, addr & !3, 4) as u32;
                schedule_load_write(cpu, 5, dslot, val);
            } else {
                let val = cpu.gpr[usize::from(dslot)];
                mem_write(cpu, bus, addr, 4, u64::from(val));
            }
            return;
        }
        exec_compact_ldst(cpu, bus, ci, hw);
        return;
    }

    if low2 == 0 {
        let j3 = (h >> 3) & 1;
        let j10 = (h >> 10) & 1;
        let j11 = (h >> 11) & 1;
        if j3 == 0 && j10 == 0 {
            let a = cpu.gpr[usize::from(creg3(s, rs, (h >> 13) & 7))];
            let b = cpu.gpr[usize::from(creg3(xside, rs, (h >> 7) & 7))];
            let dst = creg3(s, rs, (h >> 4) & 7);
            if sat == 0 {
                let r = if j11 != 0 {
                    a.wrapping_sub(b)
                } else {
                    a.wrapping_add(b)
                };
                schedule_write(cpu, 1, dst, r, 0xffff_ffff);
            } else {
                let mut sflag = false;
                let wide = if j11 != 0 {
                    i64::from(a as i32) - i64::from(b as i32)
                } else {
                    i64::from(a as i32) + i64::from(b as i32)
                };
                let r = sat_s32(wide, &mut sflag);
                schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                if sflag {
                    schedule_or_ctrl(cpu, 1, C674xCtrlReg::Csr, 0x200);
                }
            }
            return;
        }
        if j3 == 0 && j10 == 1 {
            const IMM_TBL: [i32; 16] = [8, 1, 2, 3, 4, 5, 6, 7, -8, -7, -6, -5, -4, -3, -2, -1];
            let imm = IMM_TBL[((j11 << 3) | ((h >> 13) & 7)) as usize] as u32;
            let b = cpu.gpr[usize::from(creg3(xside, rs, (h >> 7) & 7))];
            let dst = creg3(s, rs, (h >> 4) & 7);
            schedule_write(cpu, 1, dst, b.wrapping_add(imm), 0xffff_ffff);
            return;
        }
        if j3 == 1 && j10 == 1 {
            let a = cpu.gpr[usize::from(creg3(s, rs, (h >> 13) & 7))];
            let b = cpu.gpr[usize::from(creg3(xside, rs, (h >> 7) & 7))];
            let dst = ((if s != 0 { 32 } else { 0 }) + ((h >> 4) & 1)) as u8;
            let op = (j11 << 2) | ((h >> 5) & 3);
            let r = match op {
                0 => a & b,
                1 => a | b,
                2 => a ^ b,
                3 => u32::from(a == b),
                4 => u32::from((a as i32) < (b as i32)),
                5 => u32::from((a as i32) > (b as i32)),
                6 => u32::from(a < b),
                _ => u32::from(a > b),
            };
            schedule_write(cpu, 1, dst, r, 0xffff_ffff);
            return;
        }
        cpu.fault_insn(C674xStatus::FaultUnimpl, ci.addr, h, ci.addr);
        return;
    }

    if low2 == 1 {
        let j3 = (h >> 3) & 1;
        let j4 = (h >> 4) & 1;
        let j5 = (h >> 5) & 1;
        let j6 = (h >> 6) & 1;
        let j10 = (h >> 10) & 1;
        let j11 = (h >> 11) & 1;
        if j3 == 1 && br != 0 {
            let pce1 = ci.addr & !31;
            if j5 == 0 && j4 == 1 {
                let disp = sext32((h >> 6) & 0x3ff, 10);
                let target = pce1.wrapping_add((disp as u32) << 2);
                let link = if s != 0 { reg_b(3) } else { reg_a(3) };
                schedule_write(cpu, 1, link, ci.packet_next, 0xffff_ffff);
                schedule_branch(cpu, target);
                return;
            }
            if j5 == 1 && !eval_pred(cpu, ci.pred_reg, ci.pred_inv, None) {
                return;
            }
            if (h & 0xc000) == 0xc000 {
                let disp = (h >> 6) & 0xff;
                schedule_branch(cpu, pce1.wrapping_add(disp << 1));
            } else {
                let disp = sext32((h >> 6) & 0x7f, 7);
                schedule_branch(cpu, pce1.wrapping_add((disp as u32) << 1));
            }
            return;
        }
        if j3 == 1 && br == 0 {
            if j10 == 0 {
                let a = cpu.gpr[usize::from(creg3(s, rs, (h >> 13) & 7))];
                let b = cpu.gpr[usize::from(creg3(xside, rs, (h >> 7) & 7))];
                let dst = creg3(s, rs, (h >> 4) & 7);
                if j11 == 0 && sat != 0 {
                    let mut sflag = false;
                    let r = sat_s32(i64::from(a as i32) + i64::from(b as i32), &mut sflag);
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    if sflag {
                        schedule_or_ctrl(cpu, 1, C674xCtrlReg::Csr, 0x200);
                    }
                } else {
                    let r = if j11 != 0 {
                        a.wrapping_sub(b)
                    } else {
                        a.wrapping_add(b)
                    };
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                }
                return;
            }
            let sh_tbl: [u32; 8] = [16, 1, 2, 3, 4, 5, 6, 8];
            let sh = sh_tbl[((h >> 13) & 7) as usize];
            let b = cpu.gpr[usize::from(creg3(xside, rs, (h >> 7) & 7))];
            let dst = creg3(s, rs, (h >> 4) & 7);
            let r = if j11 != 0 {
                ((b as i32) >> sh) as u32
            } else {
                b << sh
            };
            schedule_write(cpu, 1, dst, r, 0xffff_ffff);
            return;
        }
        if j4 == 1 {
            let ucst8 = (((h >> 5) & 3) << 5)
                | (((h >> 10) & 1) << 7)
                | (((h >> 11) & 3) << 3)
                | ((h >> 13) & 7);
            let dst = creg3(s, rs, (h >> 7) & 7);
            schedule_write(cpu, 1, dst, ucst8, 0xffff_ffff);
            return;
        }
        if j10 == 1 {
            let r97 = creg3(s, rs, (h >> 7) & 7);
            let v = cpu.gpr[usize::from(r97)];
            let op = (j6 << 1) | j5;
            if op == 3 {
                let c = cpu.gpr[usize::from(creg3(s, rs, (h >> 13) & 7))] & 63;
                let sub = (t << 1) | j11;
                let r = if sub == 0 {
                    if c >= 32 { 0 } else { v << c }
                } else if sub == 1 {
                    if c >= 32 {
                        if (v as i32) < 0 { 0xffff_ffff } else { 0 }
                    } else {
                        ((v as i32) >> c) as u32
                    }
                } else if sub == 2 {
                    if c >= 32 { 0 } else { v >> c }
                } else {
                    let mut sflag = false;
                    let rv = if c > 31 {
                        if v == 0 {
                            0
                        } else {
                            sflag = true;
                            if (v as i32) < 0 {
                                0x8000_0000
                            } else {
                                0x7fff_ffff
                            }
                        }
                    } else {
                        sat_s32(i64::from(v as i32) << c, &mut sflag)
                    };
                    if sflag {
                        schedule_or_ctrl(cpu, 1, C674xCtrlReg::Csr, 0x200);
                    }
                    rv
                };
                schedule_write(cpu, 1, r97, r, 0xffff_ffff);
                return;
            }
            let sh = (((h >> 11) & 3) << 3) | ((h >> 13) & 7);
            let r = if op == 0 {
                v << sh
            } else if op == 1 {
                ((v as i32) >> sh) as u32
            } else if sat == 0 {
                v >> sh
            } else {
                let mut sflag = false;
                let rv = sat_s32(i64::from(v as i32) << sh, &mut sflag);
                if sflag {
                    schedule_or_ctrl(cpu, 1, C674xCtrlReg::Csr, 0x200);
                }
                rv
            };
            schedule_write(cpu, 1, r97, r, 0xffff_ffff);
            return;
        }
        let r97 = creg3(s, rs, (h >> 7) & 7);
        let v = cpu.gpr[usize::from(r97)];
        let op = (j6 << 1) | j5;
        if op == 3 {
            let dst = creg3(s, rs, (h >> 13) & 7);
            let sub = (t << 1) | j11;
            let r = match sub {
                0 => sext32(v, 16) as u32,
                1 => sext32(v, 8) as u32,
                2 => v & 0xffff,
                _ => v & 0xff,
            };
            schedule_write(cpu, 1, dst, r, 0xffff_ffff);
            return;
        }
        let bit = (((h >> 11) & 3) << 3) | ((h >> 13) & 7);
        if op == 0 {
            let acc = if s != 0 { reg_b(0) } else { reg_a(0) };
            schedule_write(cpu, 1, acc, (v << bit) >> 31, 0xffff_ffff);
        } else if op == 1 {
            schedule_write(cpu, 1, r97, v | (1u32 << bit), 0xffff_ffff);
        } else {
            schedule_write(cpu, 1, r97, v & !(1u32 << bit), 0xffff_ffff);
        }
        return;
    }

    // low2 == 3
    if (h & 0x001e) == 0x001e {
        let a = cpu.gpr[usize::from(creg3(s, rs, (h >> 13) & 7))];
        let b = cpu.gpr[usize::from(creg3(xside, rs, (h >> 7) & 7))];
        let dst = creg_pair2(s, rs, (h >> 10) & 3);
        let op = (h >> 5) & 3;
        let (x, y) = match op {
            0 => (sext32(a, 16), sext32(b, 16)),
            1 => ((a as i32) >> 16, (b as i32) >> 16),
            2 => (sext32(a, 16), (b as i32) >> 16),
            _ => ((a as i32) >> 16, sext32(b, 16)),
        };
        if sat == 0 {
            schedule_write(cpu, 2, dst, x.wrapping_mul(y) as u32, 0xffff_ffff);
        } else {
            let mut sflag = false;
            let r = smpy16_op(x, y, &mut sflag);
            schedule_write(cpu, 2, dst, r, 0xffff_ffff);
            if sflag {
                schedule_or_ctrl(cpu, 2, C674xCtrlReg::Csr, 0x200);
            }
        }
        return;
    }

    if (h & 0x087f) == 0x0077 {
        let ucst2 = ((h >> 13) & 1) + 1;
        let sp = cpu.gpr[usize::from(reg_b(15))];
        let r4 = (h >> 7) & 0xf;
        let j15 = (h >> 15) & 1;
        let j14 = (h >> 14) & 1;
        if j15 == 0 {
            let dslot = ((if t != 0 { 32 } else { 0 }) + r4) as u8;
            if j14 == 0 {
                let val = cpu.gpr[usize::from(dslot)];
                mem_write(cpu, bus, sp, 4, u64::from(val));
                schedule_write(cpu, 1, reg_b(15), sp.wrapping_sub(ucst2 << 2), 0xffff_ffff);
            } else {
                let nsp = sp.wrapping_add(ucst2 << 2);
                schedule_write(cpu, 1, reg_b(15), nsp, 0xffff_ffff);
                let val = mem_read(cpu, bus, nsp & !3, 4) as u32;
                schedule_load_write(cpu, 5, dslot, val);
            }
        } else {
            let pair = ((if t != 0 { 32 } else { 0 }) + (r4 & 0x0e)) as u8;
            if j14 == 0 {
                let val = (u64::from(cpu.gpr[usize::from(pair + 1)]) << 32)
                    | u64::from(cpu.gpr[usize::from(pair)]);
                mem_write(cpu, bus, sp, 8, val);
                schedule_write(cpu, 1, reg_b(15), sp.wrapping_sub(ucst2 << 3), 0xffff_ffff);
            } else {
                let nsp = sp.wrapping_add(ucst2 << 3);
                schedule_write(cpu, 1, reg_b(15), nsp, 0xffff_ffff);
                let val = mem_read(cpu, bus, nsp, 8);
                schedule_load_pair(cpu, 5, pair, val);
            }
        }
        return;
    }

    if (h & 0x187e) == 0x006e {
        let r = (32 + ((h >> 7) & 0xf)) as u8;
        schedule_branch(cpu, cpu.gpr[usize::from(r)]);
        return;
    }

    if (h & 0x1c7e) == 0x0c76 {
        let ucst5 = (((h >> 8) & 3) << 3) | ((h >> 13) & 7);
        let sp = cpu.gpr[usize::from(reg_b(15))];
        let r = if ((h >> 7) & 1) != 0 {
            sp.wrapping_sub(ucst5 << 2)
        } else {
            sp.wrapping_add(ucst5 << 2)
        };
        schedule_write(cpu, 1, reg_b(15), r, 0xffff_ffff);
        return;
    }

    if ((h >> 5) & 1) == 0 {
        if ((h >> 6) & 1) == 0 {
            let src = ((if xside != 0 { 32 } else { 0 }) + ((h >> 7) & 31)) as u8;
            let dst = creg3(s, rs, (h >> 13) & 7);
            schedule_write(cpu, 1, dst, cpu.gpr[usize::from(src)], 0xffff_ffff);
        } else {
            let src = creg3(xside, rs, (h >> 7) & 7);
            let dst_idx = (((h >> 10) & 3) << 3) | ((h >> 13) & 7);
            let dst = ((if s != 0 { 32 } else { 0 }) + dst_idx) as u8;
            schedule_write(cpu, 1, dst, cpu.gpr[usize::from(src)], 0xffff_ffff);
        }
        return;
    }

    let j6 = (h >> 6) & 1;
    let u = (h >> 3) & 3;
    let j10 = (h >> 10) & 1;
    let j11 = (h >> 11) & 1;

    if j6 == 0 {
        if u == 2 {
            if j10 == 0 {
                let r15 = creg3(s, rs, (h >> 13) & 7);
                let a = cpu.gpr[usize::from(r15)];
                let b = cpu.gpr[usize::from(creg3(xside, rs, (h >> 7) & 7))];
                let r = if j11 != 0 {
                    a.wrapping_sub(b)
                } else {
                    a.wrapping_add(b)
                };
                schedule_write(cpu, 1, r15, r, 0xffff_ffff);
            } else {
                let ucst5 = (((h >> 11) & 3) << 3) | ((h >> 13) & 7);
                let dst = creg3(s, rs, (h >> 7) & 7);
                let r = cpu.gpr[usize::from(reg_b(15))].wrapping_add(ucst5 << 2);
                schedule_write(cpu, 1, dst, r, 0xffff_ffff);
            }
            return;
        }
        if u == 0 {
            if j10 == 1 {
                let raw5 = (t << 4) | (j11 << 3) | ((h >> 13) & 7);
                let imm = sext32(raw5, 5) as u32;
                let dst = creg3(s, rs, (h >> 7) & 7);
                schedule_write(cpu, 1, dst, imm, 0xffff_ffff);
            } else if t == 0 {
                let imm = (h >> 13) & 7;
                let v = cpu.gpr[usize::from(creg3(s, rs, (h >> 7) & 7))];
                let dst = ((if s != 0 { 32 } else { 0 }) + j11) as u8;
                schedule_write(cpu, 1, dst, u32::from(imm == v), 0xffff_ffff);
            } else {
                let imm = (h >> 13) & 1;
                let v = cpu.gpr[usize::from(creg3(s, rs, (h >> 7) & 7))];
                let dst = ((if s != 0 { 32 } else { 0 }) + j11) as u8;
                let op = (h >> 14) & 3;
                let r = match op {
                    0 => u32::from((imm as i32) < (v as i32)),
                    1 => u32::from((imm as i32) > (v as i32)),
                    2 => u32::from(imm < v),
                    _ => u32::from(imm > v),
                };
                schedule_write(cpu, 1, dst, r, 0xffff_ffff);
            }
            return;
        }
        if u == 1 {
            if j10 == 0 {
                let r15 = creg3(s, rs, (h >> 13) & 7);
                let a = cpu.gpr[usize::from(r15)];
                let b = cpu.gpr[usize::from(creg3(xside, rs, (h >> 7) & 7))];
                let r = if j11 != 0 {
                    a.wrapping_sub(b)
                } else {
                    a.wrapping_add(b)
                };
                schedule_write(cpu, 1, r15, r, 0xffff_ffff);
            } else {
                let ucst5 = (((h >> 11) & 3) << 3) | ((h >> 13) & 7);
                let r97 = creg3(s, rs, (h >> 7) & 7);
                let r = cpu.gpr[usize::from(r97)].wrapping_add(ucst5);
                schedule_write(cpu, 1, r97, r, 0xffff_ffff);
            }
            return;
        }
    } else {
        if t == 0 && j11 == 1 && j10 == 0 {
            if eval_pred(cpu, ci.pred_reg, ci.pred_inv, None) {
                let dst = creg3(s, rs, (h >> 7) & 7);
                schedule_write(cpu, 1, dst, (h >> 13) & 1, 0xffff_ffff);
            }
            return;
        }
        if t == 1 && j11 == 1 && j10 == 0 {
            let op = (h >> 13) & 7;
            let r97 = creg3(s, rs, (h >> 7) & 7);
            let v = cpu.gpr[usize::from(r97)];
            match op {
                0 => {
                    schedule_write(cpu, 1, r97, 0, 0xffff_ffff);
                    return;
                }
                1 => {
                    schedule_write(cpu, 1, r97, 1, 0xffff_ffff);
                    return;
                }
                2 if u == 0 || u == 1 => {
                    schedule_write(cpu, 1, r97, 0u32.wrapping_sub(v), 0xffff_ffff);
                    return;
                }
                3 => {
                    schedule_write(cpu, 1, r97, v.wrapping_sub(1), 0xffff_ffff);
                    return;
                }
                5 => {
                    schedule_write(cpu, 1, r97, v.wrapping_add(1), 0xffff_ffff);
                    return;
                }
                6 if u == 1 && s == 1 => {
                    schedule_write(cpu, 1, C674xCtrlReg::Ilc.slot(), v, 0xffff_ffff);
                    schedule_write(cpu, 4, REG_PIPE_ILC, v, 0xffff_ffff);
                    return;
                }
                7 => {
                    schedule_write(cpu, 1, r97, v ^ 1, 0xffff_ffff);
                    return;
                }
                _ => {}
            }
        }
    }

    cpu.fault_insn(C674xStatus::FaultUnimpl, ci.addr, h, ci.addr);
}

// ---- Standard 32-bit Instruction Execution ----

#[allow(clippy::too_many_lines)]
fn exec_ldst32_short<B: C674xBus + ?Sized>(cpu: &mut C674xCpu, bus: &mut B, w: u32, low3: u32) {
    let s = (w >> 1) & 1;
    let y = (w >> 7) & 1;
    let bit8 = (w >> 8) & 1;
    let op = (w >> 4) & 7;
    let mode = (w >> 9) & 0xf;
    let base_idx = bits_u32(w, 18, 5);
    let base_slot = ((if y != 0 { 32 } else { 0 }) + base_idx) as u8;
    let base_val = cpu.gpr[usize::from(base_slot)];
    let off_raw = bits_u32(w, 13, 5);
    let dst_raw = bits_u32(w, 23, 5);
    let data_slot = ((if s != 0 { 32 } else { 0 }) + dst_raw) as u8;
    let pair_slot = ((if s != 0 { 32 } else { 0 }) + (dst_raw & 0x1e)) as u8;
    let off_val = if (mode & 4) != 0 {
        cpu.gpr[((if y != 0 { 32 } else { 0 }) + off_raw) as usize]
    } else {
        off_raw
    };

    let scale = if low3 == 1 {
        if bit8 != 0 {
            if op == 2 {
                if ((w >> 23) & 1) != 0 { 3 } else { 0 }
            } else {
                3
            }
        } else if op == 2 {
            0
        } else if op == 6 {
            2
        } else {
            1
        }
    } else if bit8 != 0 {
        if op == 7 {
            if ((w >> 23) & 1) != 0 { 3 } else { 0 }
        } else {
            2
        }
    } else if op == 7 {
        2
    } else {
        u32::from(op == 5)
    };

    let mut delta = off_val.wrapping_shl(scale);
    if (mode & 1) == 0 {
        delta = 0u32.wrapping_sub(delta);
    }
    let eff = wrap_address(cpu, base_val, delta, base_idx, y);

    let d_port = u16::from(if y != 0 { UNIT_D2 } else { UNIT_D1 });
    let xfer_addr = if (mode & 8) == 0 {
        eff
    } else if (mode & 2) == 0 {
        schedule_write_port(cpu, 1, base_slot, eff, 0xffff_ffff, d_port);
        eff
    } else {
        schedule_write_port(cpu, 1, base_slot, eff, 0xffff_ffff, d_port);
        base_val
    };

    if low3 == 1 {
        if bit8 == 0 {
            match op {
                0 => {
                    let v = mem_read(cpu, bus, xfer_addr, 2) as u32;
                    schedule_load_write(cpu, 5, data_slot, v);
                }
                2 => {
                    let v = sext32(mem_read(cpu, bus, xfer_addr, 1) as u32, 8) as u32;
                    schedule_load_write(cpu, 5, data_slot, v);
                }
                4 => {
                    let v = sext32(mem_read(cpu, bus, xfer_addr, 2) as u32, 16) as u32;
                    schedule_load_write(cpu, 5, data_slot, v);
                }
                6 => {
                    let v = mem_read(cpu, bus, xfer_addr & !3, 4) as u32;
                    schedule_load_write(cpu, 5, data_slot, v);
                }
                _ => cpu.fault_insn(C674xStatus::FaultUnimpl, cpu.pc, w, cpu.pc),
            }
        } else {
            match op {
                2 => {
                    let v = mem_read_nonalign64(cpu, bus, xfer_addr, base_idx, y);
                    schedule_load_pair(cpu, 5, pair_slot, v);
                }
                4 => {
                    let v = (u64::from(cpu.gpr[usize::from(pair_slot + 1)]) << 32)
                        | u64::from(cpu.gpr[usize::from(pair_slot)]);
                    mem_write(cpu, bus, xfer_addr, 8, v);
                }
                6 => {
                    let v = mem_read(cpu, bus, xfer_addr, 8);
                    schedule_load_pair(cpu, 5, pair_slot, v);
                }
                _ => cpu.fault_insn(C674xStatus::FaultUnimpl, cpu.pc, w, cpu.pc),
            }
        }
    } else if bit8 == 0 {
        match op {
            1 => {
                let v = mem_read(cpu, bus, xfer_addr, 1) as u32;
                schedule_load_write(cpu, 5, data_slot, v);
            }
            3 => {
                let v = u64::from(cpu.gpr[usize::from(data_slot)] & 0xff);
                mem_write(cpu, bus, xfer_addr, 1, v);
            }
            5 => {
                let v = u64::from(cpu.gpr[usize::from(data_slot)] & 0xffff);
                mem_write(cpu, bus, xfer_addr, 2, v);
            }
            7 => {
                let v = u64::from(cpu.gpr[usize::from(data_slot)]);
                mem_write(cpu, bus, xfer_addr, 4, v);
            }
            _ => cpu.fault_insn(C674xStatus::FaultUnimpl, cpu.pc, w, cpu.pc),
        }
    } else {
        match op {
            3 => {
                let v = mem_read_nonalign32(cpu, bus, xfer_addr, base_idx, y);
                schedule_load_write(cpu, 5, data_slot, v);
            }
            5 => {
                let v = cpu.gpr[usize::from(data_slot)];
                mem_write_nonalign32(cpu, bus, xfer_addr, v, base_idx, y);
            }
            7 => {
                let v = (u64::from(cpu.gpr[usize::from(pair_slot + 1)]) << 32)
                    | u64::from(cpu.gpr[usize::from(pair_slot)]);
                mem_write_nonalign64(cpu, bus, xfer_addr, v, base_idx, y);
            }
            _ => cpu.fault_insn(C674xStatus::FaultUnimpl, cpu.pc, w, cpu.pc),
        }
    }
}

/// Executes a single standard 32-bit instruction.
#[allow(
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::similar_names
)]
fn exec_insn32<B: C674xBus + ?Sized>(
    cpu: &mut C674xCpu,
    bus: &mut B,
    ci: &C674xInsn,
    deferred: Option<&C674xDeferredEval>,
    delay_adj: u32,
) {
    let unit_port = u16::from(ci.unit_bit);
    let schedule_write = |cpu: &mut C674xCpu, delta: u32, slot: u8, val: u32, mask: u32| {
        schedule_write_port(cpu, delta, slot, val, mask, unit_port);
    };
    let schedule_write_pair =
        |cpu: &mut C674xCpu, delay_lo: u32, delay_hi: u32, even_slot: u8, val: u64| {
            schedule_write_pair_port(cpu, delay_lo, delay_hi, even_slot, val, unit_port);
        };
    let reg_override = deferred.map(|de| &de.snap_gpr);
    let w = ci.raw;
    let creg = (w >> 29) & 7;
    let z = (w >> 28) & 1;
    let s = (w >> 1) & 1;
    let x = (w >> 12) & 1;
    let low3 = (w >> 2) & 7;
    let r1_idx = bits_u32(w, 13, 5);
    let r2_idx = bits_u32(w, 18, 5);
    let rd_idx = bits_u32(w, 23, 5);
    let s1_loc = ((if s != 0 { 32 } else { 0 }) + r1_idx) as u8;
    let s1_x = ((if (s ^ x) != 0 { 32 } else { 0 }) + r1_idx) as u8;
    let s2_loc = ((if s != 0 { 32 } else { 0 }) + r2_idx) as u8;
    let s2_x = ((if (s ^ x) != 0 { 32 } else { 0 }) + r2_idx) as u8;
    let dst = ((if s != 0 { 32 } else { 0 }) + rd_idx) as u8;
    let p1_loc = ((if s != 0 { 32 } else { 0 }) + (r1_idx & 0x1e)) as u8;
    let p1_x = ((if (s ^ x) != 0 { 32 } else { 0 }) + (r1_idx & 0x1e)) as u8;
    let p2_loc = ((if s != 0 { 32 } else { 0 }) + (r2_idx & 0x1e)) as u8;
    let p2_x = ((if (s ^ x) != 0 { 32 } else { 0 }) + (r2_idx & 0x1e)) as u8;
    let pdst = ((if s != 0 { 32 } else { 0 }) + (rd_idx & 0x1e)) as u8;
    let scst5 = sext32(r1_idx, 5);
    let ucst5 = r1_idx;
    let fp_side = if s != 0 { 16u32 } else { 0u32 };
    let ssr_l = if s != 0 { 2u32 } else { 1u32 };
    let ssr_s = if s != 0 { 8u32 } else { 4u32 };
    let ssr_m = if s != 0 { 32u32 } else { 16u32 };
    let unpred_ext = creg == 0 && z == 1;

    if ci.loop_kind != 0
        || (ci.flags & (IF_IDLE | IF_SPKERNEL | IF_SPKERNELR | IF_SPMASK)) != 0
        || (w & 0xfffe_1ffc) == 0
    {
        return;
    }

    if !unpred_ext && !eval_pred(cpu, ci.pred_reg, ci.pred_inv, reg_override) {
        return;
    }

    match low3 {
        1 | 5 => {
            exec_ldst32_short(cpu, bus, w, low3);
            return;
        }
        3 | 7 => {
            let base = cpu.gpr[usize::from(if ((w >> 7) & 1) != 0 {
                reg_b(15)
            } else {
                reg_b(14)
            })];
            let off15 = bits_u32(w, 8, 15);
            let op = (w >> 4) & 7;
            if low3 == 7 && unpred_ext {
                let sh = if op == 3 {
                    0
                } else if op == 5 {
                    1
                } else {
                    2
                };
                schedule_write(cpu, 1, dst, base.wrapping_add(off15 << sh), 0xffff_ffff);
                return;
            }
            if low3 == 3 {
                match op {
                    0 => {
                        let v = mem_read(cpu, bus, base.wrapping_add(off15 << 1), 2) as u32;
                        schedule_load_write(cpu, 5, dst, v);
                    }
                    2 => {
                        let v = sext32(mem_read(cpu, bus, base.wrapping_add(off15), 1) as u32, 8)
                            as u32;
                        schedule_load_write(cpu, 5, dst, v);
                    }
                    4 => {
                        let v = sext32(
                            mem_read(cpu, bus, base.wrapping_add(off15 << 1), 2) as u32,
                            16,
                        ) as u32;
                        schedule_load_write(cpu, 5, dst, v);
                    }
                    6 => {
                        let v = mem_read(cpu, bus, base.wrapping_add(off15 << 2) & !3, 4) as u32;
                        schedule_load_write(cpu, 5, dst, v);
                    }
                    _ => cpu.fault_insn(C674xStatus::FaultUnimpl, ci.addr, w, ci.addr),
                }
            } else {
                match op {
                    1 => {
                        let v = mem_read(cpu, bus, base.wrapping_add(off15), 1) as u32;
                        schedule_load_write(cpu, 5, dst, v);
                    }
                    3 => {
                        let v = u64::from(cpu.gpr[usize::from(dst)] & 0xff);
                        mem_write(cpu, bus, base.wrapping_add(off15), 1, v);
                    }
                    5 => {
                        let v = u64::from(cpu.gpr[usize::from(dst)] & 0xffff);
                        mem_write(cpu, bus, base.wrapping_add(off15 << 1), 2, v);
                    }
                    7 => {
                        let v = u64::from(cpu.gpr[usize::from(dst)]);
                        mem_write(cpu, bus, base.wrapping_add(off15 << 2), 4, v);
                    }
                    _ => cpu.fault_insn(C674xStatus::FaultUnimpl, ci.addr, w, ci.addr),
                }
            }
            return;
        }
        2 => {
            let op7 = w & 0x0000_007c;
            if op7 == 0x28 {
                schedule_write(
                    cpu,
                    1,
                    dst,
                    sext32(bits_u32(w, 7, 16), 16) as u32,
                    0xffff_ffff,
                );
                return;
            }
            if op7 == 0x68 {
                let hi = bits_u32(w, 7, 16) << 16;
                let v = (cpu.gpr[usize::from(dst)] & 0xffff) | hi;
                schedule_write(cpu, 1, dst, v, 0xffff_ffff);
                return;
            }
            let op8 = w & 0x0000_00fc;
            let v = cpu.gpr[usize::from(s2_loc)];
            let a = bits_u32(w, 13, 5);
            let b = bits_u32(w, 8, 5);
            let r = match op8 {
                0x08 => (v << a) >> b,
                0x48 => (((v << a) as i32) >> b) as u32,
                0x88 => {
                    if b < a {
                        v
                    } else {
                        v | ((0xffff_ffffu32 >> (31 - (b - a))) << a)
                    }
                }
                0xc8 => {
                    if b < a {
                        v
                    } else {
                        v & !((0xffff_ffffu32 >> (31 - (b - a))) << a)
                    }
                }
                _ => {
                    cpu.fault_insn(C674xStatus::FaultUnimpl, ci.addr, w, ci.addr);
                    return;
                }
            };
            schedule_write(cpu, 1, dst, r, 0xffff_ffff);
            return;
        }
        4 => {
            if (w & 0x0000_007c) == 0x0000_0010 {
                let disp = sext32(bits_u32(w, 7, 21), 21);
                let target = (ci.addr & !31).wrapping_add((disp as u32) << 2);
                if unpred_ext {
                    schedule_write(
                        cpu,
                        1,
                        if s != 0 { reg_b(3) } else { reg_a(3) },
                        ci.packet_next,
                        0xffff_ffff,
                    );
                }
                schedule_branch(cpu, target);
                return;
            }
            if (w & 0x0000_007c) == 0x0000_0050 {
                let imm = sext32(bits_u32(w, 7, 16), 16) as u32;
                let v = cpu.gpr[usize::from(dst)].wrapping_add(imm);
                schedule_write(cpu, 1, dst, v, 0xffff_ffff);
                return;
            }
            if (w & 0x0000_0ffc) == 0x0000_0d70 {
                let v = cpu.gpr[usize::from(s2_x)].wrapping_sub(cpu.gpr[usize::from(s1_loc)]);
                schedule_write(cpu, 1, dst, v, 0xffff_ffff);
                return;
            }
            let op = w & 0x0000_0ffc;
            let v1 = read_gpr32(cpu, s1_loc, reg_override);
            let v2 = read_gpr32(cpu, s2_x, reg_override);
            match op {
                // .M extended
                0x0030 => {
                    let lo = sext32(v1, 16).wrapping_mul(sext32(v2, 16)) as u32;
                    let hi = ((v1 as i32) >> 16).wrapping_mul((v2 as i32) >> 16) as u32;
                    schedule_write_pair(cpu, 4, 4, pdst, (u64::from(hi) << 32) | u64::from(lo));
                    return;
                }
                0x0070 => {
                    let mut sf = false;
                    let lo = smpy16_op(sext32(v1, 16), sext32(v2, 16), &mut sf);
                    let hi = smpy16_op((v1 as i32) >> 16, (v2 as i32) >> 16, &mut sf);
                    schedule_write_pair(cpu, 2, 2, pdst, (u64::from(hi) << 32) | u64::from(lo));
                    if sf {
                        schedule_or_ctrl(cpu, 2, C674xCtrlReg::Csr, 0x200);
                    }
                    return;
                }
                0x00b0 => {
                    let r = sext32(v1, 8)
                        .wrapping_mul((v2 & 0xff) as i32)
                        .wrapping_add(sext32(v1 >> 8, 8).wrapping_mul(((v2 >> 8) & 0xff) as i32))
                        .wrapping_add(sext32(v1 >> 16, 8).wrapping_mul(((v2 >> 16) & 0xff) as i32))
                        .wrapping_add(((v1 as i32) >> 24).wrapping_mul((v2 >> 24) as i32));
                    schedule_write(cpu, 4, dst, r as u32, 0xffff_ffff);
                    return;
                }
                0x00f0 => match r1_idx {
                    0x1a => {
                        schedule_write(cpu, 4, dst, v2, 0xffff_ffff);
                        return;
                    }
                    0x1e => {
                        let mut t = v2;
                        t = (t & 0x5555_5555) + ((t >> 1) & 0x5555_5555);
                        t = (t & 0x3333_3333) + ((t >> 2) & 0x3333_3333);
                        t = (t & 0x0f0f_0f0f) + ((t >> 4) & 0x0f0f_0f0f);
                        schedule_write(cpu, 1, dst, t, 0xffff_ffff);
                        return;
                    }
                    0x1f => {
                        schedule_write(cpu, 1, dst, v2.reverse_bits(), 0xffff_ffff);
                        return;
                    }
                    0x18 => {
                        let r = (0u32.wrapping_sub(v2 & 1) & 0xff)
                            | ((0u32.wrapping_sub((v2 >> 1) & 1) & 0xff) << 8)
                            | ((0u32.wrapping_sub((v2 >> 2) & 1) & 0xff) << 16)
                            | ((0u32.wrapping_sub((v2 >> 3) & 1) & 0xff) << 24);
                        schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                        return;
                    }
                    0x19 => {
                        let r = (0u32.wrapping_sub(v2 & 1) & 0xffff)
                            | ((0u32.wrapping_sub((v2 >> 1) & 1) & 0xffff) << 16);
                        schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                        return;
                    }
                    _ => {}
                },
                0x01b0 => {
                    let r = (v1 & 0xff)
                        .wrapping_mul(v2 & 0xff)
                        .wrapping_add(((v1 >> 8) & 0xff).wrapping_mul((v2 >> 8) & 0xff))
                        .wrapping_add(((v1 >> 16) & 0xff).wrapping_mul((v2 >> 16) & 0xff))
                        .wrapping_add((v1 >> 24).wrapping_mul(v2 >> 24));
                    schedule_write(cpu, 4, dst, r, 0xffff_ffff);
                    return;
                }
                0x0270 => {
                    let r = ((v1 as i32) >> 16)
                        .wrapping_mul((v2 as i32) >> 16)
                        .wrapping_sub(sext32(v1, 16).wrapping_mul(sext32(v2, 16)));
                    schedule_write(cpu, 4, dst, r as u32, 0xffff_ffff);
                    return;
                }
                0x02f0 if !unpred_ext => {
                    let r = i64::from((v1 as i32) >> 16) * i64::from((v2 as i32) >> 16)
                        + i64::from(sext32(v1, 16)) * i64::from(sext32(v2, 16));
                    schedule_write_pair(cpu, 4, 4, pdst, r as u64);
                    return;
                }
                0x0330 if !unpred_ext => {
                    let r = ((v1 as i32) >> 16)
                        .wrapping_mul((v2 as i32) >> 16)
                        .wrapping_add(sext32(v1, 16).wrapping_mul(sext32(v2, 16)));
                    schedule_write(cpu, 4, dst, r as u32, 0xffff_ffff);
                    return;
                }
                0x03b0 => {
                    let r = (i64::from(sext32(v1, 16)) * i64::from(v2 as i32) + 0x4000) >> 15;
                    schedule_write(cpu, 4, dst, r as u32, 0xffff_ffff);
                    return;
                }
                0x0430 => {
                    let r = (i64::from((v1 as i32) >> 16) * i64::from(v2 as i32) + 0x4000) >> 15;
                    schedule_write(cpu, 4, dst, r as u32, 0xffff_ffff);
                    return;
                }
                0x04b0 => {
                    let b0 = ((v1 & 0xff) + (v2 & 0xff) + 1) >> 1;
                    let b1 = (((v1 >> 8) & 0xff) + ((v2 >> 8) & 0xff) + 1) >> 1;
                    let b2 = (((v1 >> 16) & 0xff) + ((v2 >> 16) & 0xff) + 1) >> 1;
                    let b3 = ((v1 >> 24) + (v2 >> 24) + 1) >> 1;
                    schedule_write(
                        cpu,
                        1,
                        dst,
                        b0 | (b1 << 8) | (b2 << 16) | (b3 << 24),
                        0xffff_ffff,
                    );
                    return;
                }
                0x04f0 => {
                    let lo = ((sext32(v1, 16) + sext32(v2, 16) + 1) >> 1) as u32 & 0xffff;
                    let hi = ((((v1 as i32) >> 16) + ((v2 as i32) >> 16) + 1) >> 1) as u32 & 0xffff;
                    schedule_write(cpu, 1, dst, lo | (hi << 16), 0xffff_ffff);
                    return;
                }
                0x0530 if !unpred_ext => {
                    let r = i64::from((v1 as i32) >> 16) * i64::from(v2 as i32);
                    schedule_write_pair(cpu, 4, 4, pdst, r as u64);
                    return;
                }
                0x0570 if !unpred_ext => {
                    let r = i64::from(sext32(v1, 16)) * i64::from(v2 as i32);
                    schedule_write_pair(cpu, 4, 4, pdst, r as u64);
                    return;
                }
                0x05b0 if !unpred_ext => {
                    let rm = (cpu.ctrl[C674xCtrlReg::Fmcr.idx()] >> (9 + fp_side)) & 3;
                    let mut fl = 0u32;
                    let r = fp_mpyspdp(v1, read_gpr64(cpu, p2_x, reg_override), rm, &mut fl);
                    let d = if 6 > delay_adj { 6 - delay_adj } else { 1 };
                    schedule_write_pair(cpu, d, d + 1, pdst, r);
                    schedule_or_ctrl(cpu, d, C674xCtrlReg::Fmcr, fl << fp_side);
                    return;
                }
                0x05f0 if !unpred_ext => {
                    let mut fl = 0u32;
                    let r = fp_mpysp2dp(v1, v2, &mut fl);
                    schedule_write_pair(cpu, 4, 5, pdst, r);
                    schedule_or_ctrl(cpu, 4, C674xCtrlReg::Fmcr, fl << fp_side);
                    return;
                }
                0x0630 if !unpred_ext => {
                    schedule_write_pair(cpu, 4, 4, pdst, u64::from(v1) * u64::from(v2));
                    return;
                }
                0x0670 => {
                    if !unpred_ext {
                        let r = (u64::from(v1) as i64).wrapping_mul(i64::from(v2 as i32));
                        schedule_write_pair(cpu, 4, 4, pdst, r as u64);
                    } else if v1 == 0x8000_0000 && v2 == 0x8000_0000 {
                        schedule_write(cpu, 4, dst, 0x7fff_ffff, 0xffff_ffff);
                        schedule_or_ctrl(cpu, 4, C674xCtrlReg::Csr, 0x200);
                        schedule_or_ctrl(cpu, 4, C674xCtrlReg::Ssr, ssr_m);
                    } else {
                        let p = i64::from(v1 as i32) * i64::from(v2 as i32);
                        schedule_write(cpu, 4, dst, (((p as u64) << 1) >> 32) as u32, 0xffff_ffff);
                    }
                    return;
                }
                0x06b0 => {
                    let c = v1 as i32;
                    let r = if c < 0 {
                        let mut sf = false;
                        let sh = if c < -31 { 31u32 } else { (-c) as u32 };
                        let rv = sat_s32(i64::from(v2 as i32) << sh, &mut sf);
                        if sf {
                            schedule_or_ctrl(cpu, 2, C674xCtrlReg::Csr, 0x200);
                        }
                        rv
                    } else {
                        let sh = if c > 31 { 31u32 } else { c as u32 };
                        ((v2 as i32) >> sh) as u32
                    };
                    schedule_write(cpu, 2, dst, r, 0xffff_ffff);
                    return;
                }
                0x0730 => {
                    let c = v1 as i32;
                    let r = if c < 0 {
                        let sh = if c < -31 { 31u32 } else { (-c) as u32 };
                        ((v2 as i32) >> sh) as u32
                    } else {
                        let mut sf = false;
                        let sh = if c > 31 { 31u32 } else { c as u32 };
                        let rv = sat_s32(i64::from(v2 as i32) << sh, &mut sf);
                        if sf {
                            schedule_or_ctrl(cpu, 2, C674xCtrlReg::Csr, 0x200);
                        }
                        rv
                    };
                    schedule_write(cpu, 2, dst, r, 0xffff_ffff);
                    return;
                }
                0x0770 => {
                    schedule_write(cpu, 2, dst, v2.rotate_left(v1 & 31), 0xffff_ffff);
                    return;
                }
                0x07b0 => {
                    schedule_write(cpu, 2, dst, v2.rotate_left(ucst5 & 31), 0xffff_ffff);
                    return;
                }
                // .D extended (0x0830) & .S extended (0x0db0): ANDN
                0x0830 | 0x0db0 => {
                    schedule_write(cpu, 1, dst, v1 & !v2, 0xffff_ffff);
                    return;
                }
                0x08b0 => {
                    schedule_write(cpu, 1, dst, v1 | v2, 0xffff_ffff);
                    return;
                }
                0x08f0 => {
                    schedule_write(cpu, 1, dst, (scst5 as u32) | v2, 0xffff_ffff);
                    return;
                }
                0x0930 => {
                    let r = (((v1 & 0xffff).wrapping_add(v2 & 0xffff)) & 0xffff)
                        | ((v1 >> 16).wrapping_add(v2 >> 16) << 16);
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    return;
                }
                0x0970 => {
                    let r = (((v1 & 0xffff).wrapping_sub(v2 & 0xffff)) & 0xffff)
                        | ((v1 >> 16).wrapping_sub(v2 >> 16) << 16);
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    return;
                }
                0x09b0 => {
                    schedule_write(cpu, 1, dst, v1 & v2, 0xffff_ffff);
                    return;
                }
                0x09f0 => {
                    schedule_write(cpu, 1, dst, (scst5 as u32) & v2, 0xffff_ffff);
                    return;
                }
                0x0ab0 => {
                    schedule_write(cpu, 1, dst, v1.wrapping_add(v2), 0xffff_ffff);
                    return;
                }
                0x0af0 => {
                    schedule_write(cpu, 1, dst, v2.wrapping_add(scst5 as u32), 0xffff_ffff);
                    return;
                }
                0x0b30 => {
                    schedule_write(cpu, 1, dst, v1.wrapping_sub(v2), 0xffff_ffff);
                    return;
                }
                0x0bb0 => {
                    schedule_write(cpu, 1, dst, v1 ^ v2, 0xffff_ffff);
                    return;
                }
                0x0bf0 => {
                    schedule_write(cpu, 1, dst, (scst5 as u32) ^ v2, 0xffff_ffff);
                    return;
                }
                // .S extended
                0x0c30 => {
                    let hi = (clamp_s16(((v1 as i32) >> 16) + ((v2 as i32) >> 16)) as u32) & 0xffff;
                    let lo = (clamp_s16(sext32(v1, 16) + sext32(v2, 16)) as u32) & 0xffff;
                    schedule_write(cpu, 1, dst, (hi << 16) | lo, 0xffff_ffff);
                    return;
                }
                0x0c70 => {
                    let hi = clamp_u16(((v1 >> 16) as i32) + ((v2 as i32) >> 16));
                    let lo = clamp_u16(((v1 & 0xffff) as i32) + sext32(v2, 16));
                    schedule_write(cpu, 1, dst, (hi << 16) | lo, 0xffff_ffff);
                    return;
                }
                0x0cb0 => {
                    let hi = (clamp_s16(v1 as i32) as u32) & 0xffff;
                    let lo = (clamp_s16(v2 as i32) as u32) & 0xffff;
                    schedule_write(cpu, 1, dst, (hi << 16) | lo, 0xffff_ffff);
                    return;
                }
                0x0cf0 => {
                    let r0 = clamp_u8(((v1 & 0xff) as i32) + ((v2 & 0xff) as i32));
                    let r1 = clamp_u8((((v1 >> 8) & 0xff) as i32) + (((v2 >> 8) & 0xff) as i32));
                    let r2 = clamp_u8((((v1 >> 16) & 0xff) as i32) + (((v2 >> 16) & 0xff) as i32));
                    let r3 = clamp_u8(((v1 >> 24) as i32) + ((v2 >> 24) as i32));
                    schedule_write(
                        cpu,
                        1,
                        dst,
                        r0 | (r1 << 8) | (r2 << 16) | (r3 << 24),
                        0xffff_ffff,
                    );
                    return;
                }
                0x0d30 => {
                    let r3 = clamp_u8((v1 as i32) >> 16);
                    let r2 = clamp_u8(sext32(v1, 16));
                    let r1 = clamp_u8((v2 as i32) >> 16);
                    let r0 = clamp_u8(sext32(v2, 16));
                    schedule_write(
                        cpu,
                        1,
                        dst,
                        (r3 << 24) | (r2 << 16) | (r1 << 8) | r0,
                        0xffff_ffff,
                    );
                    return;
                }
                0x0df0 => {
                    let mut c = v1 & 31;
                    if c >= 16 {
                        c = 15;
                    }
                    let lo = ((sext32(v2, 16) >> c) as u32) & 0xffff;
                    let hi = ((((v2 as i32) >> 16) >> c) as u32) & 0xffff;
                    schedule_write(cpu, 1, dst, lo | (hi << 16), 0xffff_ffff);
                    return;
                }
                0x0e30 => {
                    let c = v1 & 31;
                    let r = if c >= 16 {
                        0
                    } else {
                        ((v2 & 0xffff) >> c) | (((v2 >> 16) >> c) << 16)
                    };
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    return;
                }
                0x0e70 => {
                    schedule_write(cpu, 1, dst, (v2 << 8) | (v1 >> 24), 0xffff_ffff);
                    return;
                }
                0x0eb0 => {
                    schedule_write(cpu, 1, dst, (v2 >> 8) | (v1 << 24), 0xffff_ffff);
                    return;
                }
                0x0ef0 => {
                    if unpred_ext {
                        let mut sf = false;
                        let sx = sat_s32(i64::from(v1 as i32) << 1, &mut sf);
                        let sy = sat_s32(i64::from(v2 as i32) << 1, &mut sf);
                        schedule_write(cpu, 1, dst, (sx & 0xffff_0000) | (sy >> 16), 0xffff_ffff);
                        if sf {
                            schedule_or_ctrl(cpu, 1, C674xCtrlReg::Csr, 0x200);
                            schedule_or_ctrl(cpu, 1, C674xCtrlReg::Ssr, ssr_s);
                        }
                    } else {
                        schedule_write_pair(cpu, 1, 1, pdst, (u64::from(v1) << 32) | u64::from(v2));
                    }
                    return;
                }
                0x0f30 => {
                    let lo = if sext32(v1, 16) < sext32(v2, 16) {
                        v1 & 0xffff
                    } else {
                        v2 & 0xffff
                    };
                    let hi = if ((v1 as i32) >> 16) < ((v2 as i32) >> 16) {
                        v1 & 0xffff_0000
                    } else {
                        v2 & 0xffff_0000
                    };
                    schedule_write(cpu, 1, dst, hi | lo, 0xffff_ffff);
                    return;
                }
                0x0f70 => {
                    let lo = if sext32(v1, 16) > sext32(v2, 16) {
                        v1 & 0xffff
                    } else {
                        v2 & 0xffff
                    };
                    let hi = if ((v1 as i32) >> 16) > ((v2 as i32) >> 16) {
                        v1 & 0xffff_0000
                    } else {
                        v2 & 0xffff_0000
                    };
                    schedule_write(cpu, 1, dst, hi | lo, 0xffff_ffff);
                    return;
                }
                0x0ff0 => {
                    schedule_write(
                        cpu,
                        1,
                        dst,
                        ((v1 & 0xffff) << 16) | (v2 & 0xffff),
                        0xffff_ffff,
                    );
                    return;
                }
                _ => {}
            }
        }
        6 => {
            let op = w & 0x0000_0ffc;
            let v1 = read_gpr32(cpu, s1_loc, reg_override);
            let v2 = read_gpr32(cpu, s2_x, reg_override);
            let rm = (cpu.ctrl[C674xCtrlReg::Fadcr.idx()] >> (9 + fp_side)) & 3;
            match op {
                0x0018 => {
                    schedule_write(
                        cpu,
                        1,
                        dst,
                        ((v1 & 0xffff) << 16) | (v2 & 0xffff),
                        0xffff_ffff,
                    );
                    return;
                }
                0x0038 => {
                    let mut fl = 0u32;
                    let r = fp_dp_to_int(read_gpr64(cpu, p2_x, reg_override), rm, true, &mut fl);
                    schedule_write(cpu, 4, dst, r, 0xffff_ffff);
                    schedule_or_ctrl(cpu, 4, C674xCtrlReg::Fadcr, fl << fp_side);
                    return;
                }
                0x0058 => {
                    schedule_write(cpu, 1, dst, (scst5 as u32).wrapping_add(v2), 0xffff_ffff);
                    return;
                }
                0x0078 => {
                    schedule_write(cpu, 1, dst, v1.wrapping_add(v2), 0xffff_ffff);
                    return;
                }
                0x0098 => {
                    let r = (((v1 & 0xffff).wrapping_sub(v2 & 0xffff)) & 0xffff)
                        | ((v1 >> 16).wrapping_sub(v2 >> 16) << 16);
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    return;
                }
                0x00b8 => {
                    let r = (((v1 & 0xffff).wrapping_add(v2 & 0xffff)) & 0xffff)
                        | ((v1 >> 16).wrapping_add(v2 >> 16) << 16);
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    return;
                }
                0x00d8 => {
                    schedule_write(cpu, 1, dst, (scst5 as u32).wrapping_sub(v2), 0xffff_ffff);
                    return;
                }
                0x00f8 => {
                    schedule_write(cpu, 1, dst, v1.wrapping_sub(v2), 0xffff_ffff);
                    return;
                }
                0x0118 => {
                    let mut fl = 0u32;
                    let r = fp_dp_to_int(read_gpr64(cpu, p2_x, reg_override), rm, false, &mut fl);
                    schedule_write(cpu, 4, dst, r, 0xffff_ffff);
                    schedule_or_ctrl(cpu, 4, C674xCtrlReg::Fadcr, fl << fp_side);
                    return;
                }
                0x0138 => {
                    let raw = read_gpr64(cpu, p2_x, reg_override);
                    let exp = ((raw >> 52) & 0x7ff) as u32;
                    let frac = raw & 0x000f_ffff_ffff_ffff;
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
                    schedule_write(cpu, 4, dst, r, 0xffff_ffff);
                    schedule_or_ctrl(cpu, 4, C674xCtrlReg::Fadcr, fl << fp_side);
                    return;
                }
                0x0158 => {
                    let mut fl = 0u32;
                    let r = fp_sp_to_int(v2, rm, false, &mut fl);
                    schedule_write(cpu, 4, dst, r, 0xffff_ffff);
                    schedule_or_ctrl(cpu, 4, C674xCtrlReg::Fadcr, fl << fp_side);
                    return;
                }
                0x0178 => {
                    let mut fl = 0u32;
                    let r = fp_sp_to_int(v2, rm, true, &mut fl);
                    schedule_write(cpu, 4, dst, r, 0xffff_ffff);
                    schedule_or_ctrl(cpu, 4, C674xCtrlReg::Fadcr, fl << fp_side);
                    return;
                }
                0x0198 if unpred_ext => {
                    let val =
                        (u64::from(v1.wrapping_add(v2)) << 32) | u64::from(v1.wrapping_sub(v2));
                    schedule_write_pair(cpu, 1, 1, pdst, val);
                    return;
                }
                0x01d8 if !unpred_ext => {
                    let mut sf = false;
                    let r = sat_s32(i64::from(scst5) - i64::from(v2 as i32), &mut sf);
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    if sf {
                        schedule_or_ctrl(cpu, 1, C674xCtrlReg::Csr, 0x200);
                    }
                    return;
                }
                0x01f8 if !unpred_ext => {
                    let mut sf = false;
                    let r = sat_s32(i64::from(v1 as i32) - i64::from(v2 as i32), &mut sf);
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    if sf {
                        schedule_or_ctrl(cpu, 1, C674xCtrlReg::Csr, 0x200);
                    }
                    return;
                }
                0x0218 | 0x0e18 => {
                    let mut fl = 0u32;
                    let r = fp_addsub_sp(v1, v2, rm, false, false, &mut fl);
                    schedule_write(cpu, 4, dst, r, 0xffff_ffff);
                    schedule_or_ctrl(cpu, 4, C674xCtrlReg::Fadcr, fl << fp_side);
                    return;
                }
                0x0238 | 0x0e38 => {
                    let mut fl = 0u32;
                    let r = fp_addsub_sp(v1, v2, rm, true, false, &mut fl);
                    schedule_write(cpu, 4, dst, r, 0xffff_ffff);
                    schedule_or_ctrl(cpu, 4, C674xCtrlReg::Fadcr, fl << fp_side);
                    return;
                }
                0x02b8 => {
                    let mut fl = 0u32;
                    let r = fp_addsub_sp(
                        read_gpr32(cpu, s1_x, reg_override),
                        read_gpr32(cpu, s2_loc, reg_override),
                        rm,
                        true,
                        false,
                        &mut fl,
                    );
                    schedule_write(cpu, 4, dst, r, 0xffff_ffff);
                    schedule_or_ctrl(cpu, 4, C674xCtrlReg::Fadcr, fl << fp_side);
                    return;
                }
                0x0eb8 => {
                    let mut fl = 0u32;
                    let r = fp_addsub_sp(v1, v2, rm, true, true, &mut fl);
                    schedule_write(cpu, 4, dst, r, 0xffff_ffff);
                    schedule_or_ctrl(cpu, 4, C674xCtrlReg::Fadcr, fl << fp_side);
                    return;
                }
                0x0258 => {
                    let mut sf = false;
                    let r = sat_s32(i64::from(scst5) + i64::from(v2 as i32), &mut sf);
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    if sf {
                        schedule_or_ctrl(cpu, 1, C674xCtrlReg::Csr, 0x200);
                    }
                    return;
                }
                0x0278 => {
                    let mut sf = false;
                    let r = sat_s32(i64::from(v1 as i32) + i64::from(v2 as i32), &mut sf);
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    if sf {
                        schedule_or_ctrl(cpu, 1, C674xCtrlReg::Csr, 0x200);
                    }
                    return;
                }
                0x02f8 => {
                    let r = cpu.gpr[usize::from(s1_x)].wrapping_sub(cpu.gpr[usize::from(s2_loc)]);
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    return;
                }
                0x0318 | 0x0e58 => {
                    let mut fl = 0u32;
                    let r = fp_addsub_dp(
                        read_gpr64(cpu, p1_loc, reg_override),
                        read_gpr64(cpu, p2_x, reg_override),
                        rm,
                        false,
                        false,
                        &mut fl,
                    );
                    let d = if 6 > delay_adj { 6 - delay_adj } else { 1 };
                    schedule_write_pair(cpu, d, d + 1, pdst, r);
                    schedule_or_ctrl(cpu, d, C674xCtrlReg::Fadcr, fl << fp_side);
                    return;
                }
                0x0338 | 0x0e78 => {
                    let mut fl = 0u32;
                    let r = fp_addsub_dp(
                        read_gpr64(cpu, p1_loc, reg_override),
                        read_gpr64(cpu, p2_x, reg_override),
                        rm,
                        true,
                        false,
                        &mut fl,
                    );
                    let d = if 6 > delay_adj { 6 - delay_adj } else { 1 };
                    schedule_write_pair(cpu, d, d + 1, pdst, r);
                    schedule_or_ctrl(cpu, d, C674xCtrlReg::Fadcr, fl << fp_side);
                    return;
                }
                0x03b8 => {
                    let mut fl = 0u32;
                    let r = fp_addsub_dp(
                        read_gpr64(cpu, p1_x, reg_override),
                        read_gpr64(cpu, p2_loc, reg_override),
                        rm,
                        true,
                        false,
                        &mut fl,
                    );
                    let d = if 6 > delay_adj { 6 - delay_adj } else { 1 };
                    schedule_write_pair(cpu, d, d + 1, pdst, r);
                    schedule_or_ctrl(cpu, d, C674xCtrlReg::Fadcr, fl << fp_side);
                    return;
                }
                0x0ef8 => {
                    let mut fl = 0u32;
                    let r = fp_addsub_dp(
                        read_gpr64(cpu, p1_loc, reg_override),
                        read_gpr64(cpu, p2_x, reg_override),
                        rm,
                        true,
                        true,
                        &mut fl,
                    );
                    let d = if 6 > delay_adj { 6 - delay_adj } else { 1 };
                    schedule_write_pair(cpu, d, d + 1, pdst, r);
                    schedule_or_ctrl(cpu, d, C674xCtrlReg::Fadcr, fl << fp_side);
                    return;
                }
                0x0358 => match r1_idx {
                    0 => {
                        if v2 == 0x8000_0000 {
                            schedule_write(cpu, 1, dst, 0x7fff_ffff, 0xffff_ffff);
                            schedule_or_ctrl(cpu, 1, C674xCtrlReg::Csr, 0x200);
                            schedule_or_ctrl(cpu, 1, C674xCtrlReg::Ssr, ssr_l);
                        } else {
                            let r = if (v2 as i32) < 0 {
                                0u32.wrapping_sub(v2)
                            } else {
                                v2
                            };
                            schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                        }
                        return;
                    }
                    1 => {
                        let r = ((v2 & 0x00ff_00ff) << 8) | ((v2 >> 8) & 0x00ff_00ff);
                        schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                        return;
                    }
                    2 => {
                        let r = ((v2 & 0xff00) << 8) | (v2 & 0xff);
                        schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                        return;
                    }
                    3 => {
                        let r = ((v2 >> 8) & 0x00ff_0000) | ((v2 >> 16) & 0xff);
                        schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                        return;
                    }
                    4 => {
                        let lo = match (v2 & 0xffff).cmp(&0x8000) {
                            core::cmp::Ordering::Equal => 0x7fff,
                            core::cmp::Ordering::Greater => 0x1_0000 - (v2 & 0xffff),
                            core::cmp::Ordering::Less => v2 & 0xffff,
                        };
                        let hi = match ((v2 >> 16) & 0xffff).cmp(&0x8000) {
                            core::cmp::Ordering::Equal => 0x7fff,
                            core::cmp::Ordering::Greater => 0x1_0000 - ((v2 >> 16) & 0xffff),
                            core::cmp::Ordering::Less => (v2 >> 16) & 0xffff,
                        };
                        schedule_write(cpu, 1, dst, (hi << 16) | lo, 0xffff_ffff);
                        return;
                    }
                    5 => {
                        schedule_write(cpu, 1, dst, sext32(r2_idx, 5) as u32, 0xffff_ffff);
                        return;
                    }
                    _ => {}
                },
                0x0378 => {
                    schedule_write(cpu, 1, dst, (v1 << 16) | (v2 >> 16), 0xffff_ffff);
                    return;
                }
                0x0398 => {
                    schedule_write(cpu, 1, dst, (v1 & 0xffff_0000) | (v2 & 0xffff), 0xffff_ffff);
                    return;
                }
                0x03d8 => {
                    schedule_write(cpu, 1, dst, (v1 & 0xffff_0000) | (v2 >> 16), 0xffff_ffff);
                    return;
                }
                0x03f8 => {
                    let mut sf = false;
                    let r = sat_s32(
                        i64::from(cpu.gpr[usize::from(s1_x)] as i32)
                            - i64::from(cpu.gpr[usize::from(s2_loc)] as i32),
                        &mut sf,
                    );
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    if sf {
                        schedule_or_ctrl(cpu, 1, C674xCtrlReg::Csr, 0x200);
                    }
                    return;
                }
                // 40-bit long arithmetic
                0x0418 if x == 0 => {
                    let p = read_gpr64(cpu, p2_loc, None) & 0x00ff_ffff_ffff;
                    schedule_write_pair(
                        cpu,
                        1,
                        1,
                        pdst,
                        (i64::from(scst5) as u64).wrapping_add(p) & 0x00ff_ffff_ffff,
                    );
                    return;
                }
                0x0438 => {
                    let p = read_gpr64(cpu, p2_loc, None) & 0x00ff_ffff_ffff;
                    let s1v = i64::from(cpu.gpr[usize::from(s1_x)] as i32) as u64;
                    schedule_write_pair(cpu, 1, 1, pdst, s1v.wrapping_add(p) & 0x00ff_ffff_ffff);
                    return;
                }
                0x0478 => {
                    let r =
                        ((i64::from(v1 as i32) + i64::from(v2 as i32)) as u64) & 0x00ff_ffff_ffff;
                    schedule_write_pair(cpu, 1, 1, pdst, r);
                    return;
                }
                0x0498 if x == 0 => {
                    let p = read_gpr64(cpu, p2_loc, None) & 0x00ff_ffff_ffff;
                    schedule_write_pair(
                        cpu,
                        1,
                        1,
                        pdst,
                        (i64::from(scst5) as u64).wrapping_sub(p) & 0x00ff_ffff_ffff,
                    );
                    return;
                }
                0x04f8 => {
                    let r =
                        ((i64::from(v1 as i32) - i64::from(v2 as i32)) as u64) & 0x00ff_ffff_ffff;
                    schedule_write_pair(cpu, 1, 1, pdst, r);
                    return;
                }
                0x0538 => {
                    let p = read_gpr64(cpu, p2_loc, None) & 0x00ff_ffff_ffff;
                    let r =
                        u64::from(cpu.gpr[usize::from(s1_x)]).wrapping_add(p) & 0x00ff_ffff_ffff;
                    schedule_write_pair(cpu, 1, 1, pdst, r);
                    return;
                }
                0x0578 => {
                    schedule_write_pair(
                        cpu,
                        1,
                        1,
                        pdst,
                        (u64::from(v1) + u64::from(v2)) & 0x00ff_ffff_ffff,
                    );
                    return;
                }
                0x0598 if x == 0 => {
                    let mut sf = false;
                    let r = sat_s40(
                        i64::from(scst5) - sext40(read_gpr64(cpu, p2_loc, None)),
                        &mut sf,
                    );
                    schedule_write_pair(cpu, 1, 1, pdst, r);
                    if sf {
                        schedule_or_ctrl(cpu, 1, C674xCtrlReg::Csr, 0x200);
                    }
                    return;
                }
                0x05f8 => {
                    schedule_write_pair(
                        cpu,
                        1,
                        1,
                        pdst,
                        u64::from(v1).wrapping_sub(u64::from(v2)) & 0x00ff_ffff_ffff,
                    );
                    return;
                }
                0x0618 if x == 0 => {
                    let mut sf = false;
                    let r = sat_s40(
                        i64::from(scst5) + sext40(read_gpr64(cpu, p2_loc, None)),
                        &mut sf,
                    );
                    schedule_write_pair(cpu, 1, 1, pdst, r);
                    if sf {
                        schedule_or_ctrl(cpu, 1, C674xCtrlReg::Csr, 0x200);
                    }
                    return;
                }
                0x0638 => {
                    let mut sf = false;
                    let r = sat_s40(
                        i64::from(cpu.gpr[usize::from(s1_x)] as i32)
                            + sext40(read_gpr64(cpu, p2_loc, None)),
                        &mut sf,
                    );
                    schedule_write_pair(cpu, 1, 1, pdst, r);
                    if sf {
                        schedule_or_ctrl(cpu, 1, C674xCtrlReg::Csr, 0x200);
                    }
                    return;
                }
                0x06f8 => {
                    let r = ((i64::from(cpu.gpr[usize::from(s1_x)] as i32)
                        - i64::from(cpu.gpr[usize::from(s2_loc)] as i32))
                        as u64)
                        & 0x00ff_ffff_ffff;
                    schedule_write_pair(cpu, 1, 1, pdst, r);
                    return;
                }
                0x0718 if x == 0 && r1_idx == 0 => {
                    let val = sext40(read_gpr64(cpu, p2_loc, None));
                    if val == -0x0080_0000_0000 {
                        schedule_write_pair(cpu, 1, 1, pdst, 0x007f_ffff_ffff);
                        schedule_or_ctrl(cpu, 1, C674xCtrlReg::Csr, 0x200);
                        schedule_or_ctrl(cpu, 1, C674xCtrlReg::Ssr, ssr_l);
                    } else {
                        let abs = if val < 0 { -val } else { val };
                        schedule_write_pair(cpu, 1, 1, pdst, (abs as u64) & 0x00ff_ffff_ffff);
                    }
                    return;
                }
                0x0738 => {
                    schedule_write_pair(cpu, 4, 5, pdst, f64::from(v2 as i32).to_bits());
                    return;
                }
                0x0778 => {
                    schedule_write_pair(cpu, 4, 5, pdst, f64::from(v2).to_bits());
                    return;
                }
                0x07f8 => {
                    let r = u64::from(cpu.gpr[usize::from(s1_x)])
                        .wrapping_sub(u64::from(cpu.gpr[usize::from(s2_loc)]))
                        & 0x00ff_ffff_ffff;
                    schedule_write_pair(cpu, 1, 1, pdst, r);
                    return;
                }
                0x0818 if x == 0 && r1_idx == 0 => {
                    let mut sf = false;
                    let r = sat_s32(sext40(read_gpr64(cpu, p2_loc, None)), &mut sf);
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    if sf {
                        schedule_or_ctrl(cpu, 2, C674xCtrlReg::Csr, 0x200);
                        schedule_or_ctrl(cpu, 2, C674xCtrlReg::Ssr, ssr_l);
                    }
                    return;
                }
                0x0838 => {
                    let lo = if sext32(v1, 16) < sext32(v2, 16) {
                        v1 & 0xffff
                    } else {
                        v2 & 0xffff
                    };
                    let hi = if ((v1 as i32) >> 16) < ((v2 as i32) >> 16) {
                        v1 & 0xffff_0000
                    } else {
                        v2 & 0xffff_0000
                    };
                    schedule_write(cpu, 1, dst, hi | lo, 0xffff_ffff);
                    return;
                }
                0x0858 => {
                    let lo = if sext32(v1, 16) > sext32(v2, 16) {
                        v1 & 0xffff
                    } else {
                        v2 & 0xffff
                    };
                    let hi = if ((v1 as i32) >> 16) > ((v2 as i32) >> 16) {
                        v1 & 0xffff_0000
                    } else {
                        v2 & 0xffff_0000
                    };
                    schedule_write(cpu, 1, dst, hi | lo, 0xffff_ffff);
                    return;
                }
                0x0878 => {
                    let r0 = (v1 & 0xff).max(v2 & 0xff);
                    let r1 = ((v1 >> 8) & 0xff).max((v2 >> 8) & 0xff);
                    let r2 = ((v1 >> 16) & 0xff).max((v2 >> 16) & 0xff);
                    let r3 = (v1 >> 24).max(v2 >> 24);
                    schedule_write(
                        cpu,
                        1,
                        dst,
                        r0 | (r1 << 8) | (r2 << 16) | (r3 << 24),
                        0xffff_ffff,
                    );
                    return;
                }
                0x0898 if x == 0 => {
                    let r = u32::from(i64::from(scst5) > sext40(read_gpr64(cpu, p2_loc, None)));
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    return;
                }
                0x08b8 => {
                    let r = u32::from(
                        i64::from(cpu.gpr[usize::from(s1_x)] as i32)
                            > sext40(read_gpr64(cpu, p2_loc, None)),
                    );
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    return;
                }
                0x08d8 => {
                    schedule_write(cpu, 1, dst, u32::from(scst5 > (v2 as i32)), 0xffff_ffff);
                    return;
                }
                0x08f8 => {
                    schedule_write(
                        cpu,
                        1,
                        dst,
                        u32::from((v1 as i32) > (v2 as i32)),
                        0xffff_ffff,
                    );
                    return;
                }
                0x0918 => {
                    let r0 = (v1 & 0xff).min(v2 & 0xff);
                    let r1 = ((v1 >> 8) & 0xff).min((v2 >> 8) & 0xff);
                    let r2 = ((v1 >> 16) & 0xff).min((v2 >> 16) & 0xff);
                    let r3 = (v1 >> 24).min(v2 >> 24);
                    schedule_write(
                        cpu,
                        1,
                        dst,
                        r0 | (r1 << 8) | (r2 << 16) | (r3 << 24),
                        0xffff_ffff,
                    );
                    return;
                }
                0x0938 => {
                    let mut fl = 0u32;
                    let r = fp_round_dp_to_sp(f64::from(v2), rm, &mut fl);
                    schedule_write(cpu, 4, dst, r, 0xffff_ffff);
                    schedule_or_ctrl(cpu, 4, C674xCtrlReg::Fadcr, fl << fp_side);
                    return;
                }
                0x0958 => {
                    let mut fl = 0u32;
                    let r = fp_round_dp_to_sp(f64::from(v2 as i32), rm, &mut fl);
                    schedule_write(cpu, 4, dst, r, 0xffff_ffff);
                    schedule_or_ctrl(cpu, 4, C674xCtrlReg::Fadcr, fl << fp_side);
                    return;
                }
                0x0978 => {
                    let r = if v1 >= v2 {
                        (v1.wrapping_sub(v2) << 1).wrapping_add(1)
                    } else {
                        v1 << 1
                    };
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    return;
                }
                0x0998 if x == 0 => {
                    let r = u32::from(
                        u64::from(ucst5) > (read_gpr64(cpu, p2_loc, None) & 0x00ff_ffff_ffff),
                    );
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    return;
                }
                0x09b8 => {
                    let r = u32::from(
                        u64::from(cpu.gpr[usize::from(s1_x)])
                            > (read_gpr64(cpu, p2_loc, None) & 0x00ff_ffff_ffff),
                    );
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    return;
                }
                0x09d8 => {
                    schedule_write(cpu, 1, dst, u32::from(ucst5 > v2), 0xffff_ffff);
                    return;
                }
                0x09f8 => {
                    schedule_write(cpu, 1, dst, u32::from(v1 > v2), 0xffff_ffff);
                    return;
                }
                0x0a18 if x == 0 => {
                    let lhs = (i64::from(scst5) as u64) & 0x00ff_ffff_ffff;
                    let rhs = read_gpr64(cpu, p2_loc, None) & 0x00ff_ffff_ffff;
                    schedule_write(cpu, 1, dst, u32::from(lhs == rhs), 0xffff_ffff);
                    return;
                }
                0x0a38 => {
                    let lhs =
                        (i64::from(cpu.gpr[usize::from(s1_x)] as i32) as u64) & 0x00ff_ffff_ffff;
                    let rhs = read_gpr64(cpu, p2_loc, None) & 0x00ff_ffff_ffff;
                    schedule_write(cpu, 1, dst, u32::from(lhs == rhs), 0xffff_ffff);
                    return;
                }
                0x0a58 => {
                    schedule_write(cpu, 1, dst, u32::from((scst5 as u32) == v2), 0xffff_ffff);
                    return;
                }
                0x0a78 => {
                    schedule_write(cpu, 1, dst, u32::from(v1 == v2), 0xffff_ffff);
                    return;
                }
                0x0a98 if x == 0 => {
                    let r = u32::from(i64::from(scst5) < sext40(read_gpr64(cpu, p2_loc, None)));
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    return;
                }
                0x0ab8 => {
                    let r = u32::from(
                        i64::from(cpu.gpr[usize::from(s1_x)] as i32)
                            < sext40(read_gpr64(cpu, p2_loc, None)),
                    );
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    return;
                }
                0x0ad8 => {
                    schedule_write(cpu, 1, dst, u32::from(scst5 < (v2 as i32)), 0xffff_ffff);
                    return;
                }
                0x0af8 => {
                    schedule_write(
                        cpu,
                        1,
                        dst,
                        u32::from((v1 as i32) < (v2 as i32)),
                        0xffff_ffff,
                    );
                    return;
                }
                0x0b98 if x == 0 => {
                    let r = u32::from(
                        u64::from(ucst5) < (read_gpr64(cpu, p2_loc, None) & 0x00ff_ffff_ffff),
                    );
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    return;
                }
                0x0bb8 => {
                    let r = u32::from(
                        u64::from(cpu.gpr[usize::from(s1_x)])
                            < (read_gpr64(cpu, p2_loc, None) & 0x00ff_ffff_ffff),
                    );
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    return;
                }
                0x0bd8 => {
                    schedule_write(cpu, 1, dst, u32::from(ucst5 < v2), 0xffff_ffff);
                    return;
                }
                0x0bf8 => {
                    schedule_write(cpu, 1, dst, u32::from(v1 < v2), 0xffff_ffff);
                    return;
                }
                0x0c18 => {
                    let mut bits = read_gpr64(cpu, p2_x, None) & 0x00ff_ffff_ffff;
                    if (bits & 0x0080_0000_0000) != 0 {
                        bits = (!bits) & 0x00ff_ffff_ffff;
                    }
                    let hi = (bits >> 32) as u32;
                    let lo = bits as u32;
                    let r = if hi != 0 {
                        hi.leading_zeros() - 25
                    } else {
                        lo.leading_zeros() + 7
                    };
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    return;
                }
                0x0c38 => {
                    schedule_write(cpu, 1, dst, (v2 << 8) | (v1 >> 24), 0xffff_ffff);
                    return;
                }
                0x0c58 => {
                    schedule_write(cpu, 1, dst, (v2 >> 8) | (v1 << 24), 0xffff_ffff);
                    return;
                }
                0x0c78 => {
                    let r = if (v2 as i32) < 0 {
                        (!v2).leading_zeros() - 1
                    } else {
                        v2.leading_zeros() - 1
                    };
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    return;
                }
                0x0c98 => {
                    let hi = (clamp_s16(((v1 as i32) >> 16) - ((v2 as i32) >> 16)) as u32) & 0xffff;
                    let lo = (clamp_s16(sext32(v1, 16) - sext32(v2, 16)) as u32) & 0xffff;
                    schedule_write(cpu, 1, dst, (hi << 16) | lo, 0xffff_ffff);
                    return;
                }
                0x0cb8 => {
                    let b0 = (v1 & 0xff).wrapping_add(v2 & 0xff) & 0xff;
                    let b1 = ((v1 >> 8) & 0xff).wrapping_add((v2 >> 8) & 0xff) & 0xff;
                    let b2 = ((v1 >> 16) & 0xff).wrapping_add((v2 >> 16) & 0xff) & 0xff;
                    let b3 = (v1 >> 24).wrapping_add(v2 >> 24) & 0xff;
                    schedule_write(
                        cpu,
                        1,
                        dst,
                        b0 | (b1 << 8) | (b2 << 16) | (b3 << 24),
                        0xffff_ffff,
                    );
                    return;
                }
                0x0cd8 => {
                    let b0 = (v1 & 0xff).wrapping_sub(v2 & 0xff) & 0xff;
                    let b1 = ((v1 >> 8) & 0xff).wrapping_sub((v2 >> 8) & 0xff) & 0xff;
                    let b2 = ((v1 >> 16) & 0xff).wrapping_sub((v2 >> 16) & 0xff) & 0xff;
                    let b3 = (v1 >> 24).wrapping_sub(v2 >> 24) & 0xff;
                    schedule_write(
                        cpu,
                        1,
                        dst,
                        b0 | (b1 << 8) | (b2 << 16) | (b3 << 24),
                        0xffff_ffff,
                    );
                    return;
                }
                0x0d18 => {
                    let r = ((v1 & 0x00ff_0000) << 8)
                        | ((v1 & 0xff) << 16)
                        | ((v2 & 0x00ff_0000) >> 8)
                        | (v2 & 0xff);
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    return;
                }
                0x0d38 => {
                    let r = (v1 & 0xff00_0000)
                        | ((v1 & 0xff00) << 8)
                        | ((v2 >> 16) & 0xff00)
                        | ((v2 >> 8) & 0xff);
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    return;
                }
                0x0d58 => {
                    let r = if (ucst5 & 1) != 0 {
                        v2.leading_zeros()
                    } else {
                        (!v2).leading_zeros()
                    };
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    return;
                }
                0x0d78 => {
                    let r = if (v1 & 1) != 0 {
                        v2.leading_zeros()
                    } else {
                        (!v2).leading_zeros()
                    };
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    return;
                }
                0x0dd8 => {
                    schedule_write(cpu, 1, dst, (scst5 as u32) ^ v2, 0xffff_ffff);
                    return;
                }
                0x0df8 => {
                    schedule_write(cpu, 1, dst, v1 ^ v2, 0xffff_ffff);
                    return;
                }
                0x0f58 => {
                    schedule_write(cpu, 1, dst, (scst5 as u32) & v2, 0xffff_ffff);
                    return;
                }
                0x0f78 => {
                    schedule_write(cpu, 1, dst, v1 & v2, 0xffff_ffff);
                    return;
                }
                0x0f98 => {
                    schedule_write(cpu, 1, dst, v1 & !v2, 0xffff_ffff);
                    return;
                }
                0x0fd8 => {
                    schedule_write(cpu, 1, dst, (scst5 as u32) | v2, 0xffff_ffff);
                    return;
                }
                0x0ff8 => {
                    schedule_write(cpu, 1, dst, v1 | v2, 0xffff_ffff);
                    return;
                }
                _ => {}
            }
        }
        0 => {
            // DINT / RINT
            if (w & 0xffff_fffc) == 0x1000_4000 {
                let gie = cpu.ctrl[C674xCtrlReg::Tsr.idx()] & 1;
                schedule_write(cpu, 1, C674xCtrlReg::Tsr.slot(), gie << 1, 3);
                schedule_write(cpu, 1, C674xCtrlReg::Csr.slot(), 0, 1);
                return;
            }
            if (w & 0xffff_fffc) == 0x1000_6000 {
                let sgie = (cpu.ctrl[C674xCtrlReg::Tsr.idx()] >> 1) & 1;
                schedule_write(cpu, 1, C674xCtrlReg::Tsr.slot(), sgie, 3);
                schedule_write(cpu, 1, C674xCtrlReg::Csr.slot(), sgie, 1);
                return;
            }
            // B.S2 IRP / NRP
            if (w & 0x0fff_ffff) == 0x0018_00e2 || (w & 0x0fff_ffff) == 0x0018_00e3 {
                let pgie = (cpu.ctrl[C674xCtrlReg::Csr.idx()] >> 1) & 1;
                let restored_tsr = (cpu.ctrl[C674xCtrlReg::Itsr.idx()] & !1) | pgie;
                let restored_csr = (cpu.ctrl[C674xCtrlReg::Csr.idx()] & !1) | pgie;
                schedule_write(cpu, 1, C674xCtrlReg::Csr.slot(), restored_csr, 0xffff_ffff);
                schedule_write(cpu, 1, C674xCtrlReg::Tsr.slot(), restored_tsr, 0xffff_ffff);
                let irp = cpu.ctrl[C674xCtrlReg::Irp.idx()];
                schedule_branch(cpu, irp);
                bus.on_irq_return(cpu);
                return;
            }
            if (w & 0x0fff_ffff) == 0x001c_00e2 || (w & 0x0fff_ffff) == 0x001c_00e3 {
                schedule_or_ctrl(cpu, 1, C674xCtrlReg::Ier, 2);
                let nrp = cpu.ctrl[C674xCtrlReg::Nrp.idx()];
                schedule_branch(cpu, nrp);
                return;
            }
            // B.S2 Src2
            if (w & 0x0f83_effe) == 0x0000_0362 {
                schedule_branch(cpu, cpu.gpr[usize::from(s2_x)]);
                return;
            }
            // BNOP disp
            if (w & 0x0000_1ffc) == 0x0000_0120 {
                let disp = sext32(bits_u32(w, 16, 12), 12);
                let sh = if (ci.hdr_br_sat & 8) != 0 { 1 } else { 2 };
                schedule_branch(cpu, (ci.addr & !31).wrapping_add((disp as u32) << sh));
                return;
            }
            // BNOP.S2 Src2
            if (w & 0x0f83_0ffe) == 0x0080_0362 {
                schedule_branch(cpu, cpu.gpr[usize::from(s2_x)]);
                return;
            }
            // ADDKPC.S2
            if (w & 0x0000_1ffe) == 0x0000_0162 {
                let disp = sext32(bits_u32(w, 16, 7), 7);
                schedule_write(
                    cpu,
                    1,
                    dst,
                    (ci.addr & !31).wrapping_add((disp as u32) << 2),
                    0xffff_ffff,
                );
                return;
            }
            // MVC.S2 write control reg
            if (w & 0x0000_0ffe) == 0x0000_03a2 {
                let Some(cidx) = mvc_ctrl_write_idx(rd_idx, r1_idx) else {
                    cpu.fault_insn(C674xStatus::FaultUnimpl, ci.addr, w, ci.addr);
                    return;
                };
                let val = cpu.gpr[usize::from(s2_x)];
                if cidx == C674xCtrlReg::Tscl {
                    cpu.tsc_enabled = 1;
                    return;
                }
                if cidx == C674xCtrlReg::Csr {
                    let csr = cpu.ctrl[C674xCtrlReg::Csr.idx()];
                    let next = (csr & (val | 0xffff_fdff) & 0xffff_0300) | (val & 0xfcff);
                    schedule_write(cpu, 1, C674xCtrlReg::Csr.slot(), next, 0xffff_ffff);
                    return;
                }
                schedule_write(cpu, 1, cidx.slot(), val, 0xffff_ffff);
                if cidx == C674xCtrlReg::Ilc {
                    schedule_write(cpu, 4, REG_PIPE_ILC, val, 0xffff_ffff);
                } else if cidx == C674xCtrlReg::Rilc {
                    schedule_write(cpu, 4, REG_PIPE_RILC, val, 0xffff_ffff);
                }
                return;
            }
            // MVC.S2 read control reg
            if (w & 0x0000_1ffe) == 0x0000_03e2 {
                let Some(cidx) = mvc_ctrl_read_idx(r2_idx, r1_idx) else {
                    cpu.fault_insn(C674xStatus::FaultUnimpl, ci.addr, w, ci.addr);
                    return;
                };
                let val = if cidx == C674xCtrlReg::Tscl {
                    let cur = if cpu.tsc_enabled != 0 { cpu.cycle } else { 0 };
                    cpu.tsc_high_latch = (cur >> 32) as u32;
                    cur as u32
                } else if cidx == C674xCtrlReg::Tsch {
                    cpu.tsc_high_latch
                } else {
                    cpu.read_reg32(cidx.slot())
                };
                schedule_write(cpu, 1, dst, val, 0xffff_ffff);
                return;
            }
            // LL / SL / CMTL (.D2T2)
            if (w & 0x0003_fffe) == 0x0000_0642 {
                let a = cpu.gpr[usize::from(s2_loc)];
                cpu.link_addr = a;
                cpu.link_valid = 1;
                let v = mem_read(cpu, bus, a, 4) as u32;
                schedule_load_write(cpu, 5, dst, v);
                return;
            }
            if (w & 0x0003_fffe) == 0x0000_06c2 {
                let a = cpu.gpr[usize::from(s2_loc)];
                if a != cpu.link_addr {
                    cpu.link_valid = 0;
                }
                let v = u64::from(cpu.gpr[usize::from(dst)]);
                mem_write(cpu, bus, a, 4, v);
                return;
            }
            if (w & 0x0003_fffe) == 0x0000_0742 {
                let a = cpu.gpr[usize::from(s2_loc)];
                let ok = u32::from(cpu.link_valid != 0 && a == cpu.link_addr);
                cpu.link_valid = 0;
                schedule_write(cpu, 1, dst, ok, 0xffff_ffff);
                return;
            }
            // BDEC / BPOS
            if (w & 0x0000_1ffc) == 0x0000_1020 || (w & 0x0000_1ffc) == 0x0000_0020 {
                let v = cpu.gpr[usize::from(dst)] as i32;
                if v >= 0 {
                    let disp = sext32(bits_u32(w, 13, 10), 10);
                    if x != 0 {
                        schedule_write(cpu, 1, dst, v.wrapping_sub(1) as u32, 0xffff_ffff);
                    }
                    schedule_branch(cpu, (ci.addr & !31).wrapping_add((disp as u32) << 2));
                }
                return;
            }
            // MVK.D
            if (w & 0x007c_1ffc) == 0x0000_0040 {
                schedule_write(cpu, 1, dst, scst5 as u32, 0xffff_ffff);
                return;
            }

            let op = w & 0x0000_0ffc;
            let v1 = read_gpr32(cpu, s1_loc, reg_override);
            let v2 = read_gpr32(cpu, s2_x, reg_override);
            let v2_loc = cpu.gpr[usize::from(s2_loc)];
            match op {
                // .D address arithmetic
                0x0840 => {
                    let r = if x != 0 {
                        wrap_address(cpu, v2_loc, v1, r2_idx, s)
                    } else {
                        v2_loc.wrapping_add(v1)
                    };
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    return;
                }
                0x08c0 => {
                    let r = if x != 0 {
                        wrap_address(cpu, v2_loc, 0u32.wrapping_sub(v1), r2_idx, s)
                    } else {
                        v2_loc.wrapping_sub(v1)
                    };
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    return;
                }
                0x0940 => {
                    let r = if x != 0 {
                        wrap_address(cpu, v2_loc, ucst5, r2_idx, s)
                    } else {
                        v2_loc.wrapping_add(ucst5)
                    };
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    return;
                }
                0x09c0 => {
                    let r = if x != 0 {
                        wrap_address(cpu, v2_loc, 0u32.wrapping_sub(ucst5), r2_idx, s)
                    } else {
                        v2_loc.wrapping_sub(ucst5)
                    };
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    return;
                }
                0x0a40 if x != 0 => {
                    schedule_write(
                        cpu,
                        1,
                        dst,
                        wrap_address(cpu, v2_loc, v1 << 1, r2_idx, s),
                        0xffff_ffff,
                    );
                    return;
                }
                0x0ac0 if x != 0 => {
                    schedule_write(
                        cpu,
                        1,
                        dst,
                        wrap_address(cpu, v2_loc, 0u32.wrapping_sub(v1 << 1), r2_idx, s),
                        0xffff_ffff,
                    );
                    return;
                }
                0x0b40 if x != 0 => {
                    schedule_write(
                        cpu,
                        1,
                        dst,
                        wrap_address(cpu, v2_loc, ucst5 << 1, r2_idx, s),
                        0xffff_ffff,
                    );
                    return;
                }
                0x0bc0 if x != 0 => {
                    schedule_write(
                        cpu,
                        1,
                        dst,
                        wrap_address(cpu, v2_loc, 0u32.wrapping_sub(ucst5 << 1), r2_idx, s),
                        0xffff_ffff,
                    );
                    return;
                }
                0x0c40 if x != 0 => {
                    schedule_write(
                        cpu,
                        1,
                        dst,
                        wrap_address(cpu, v2_loc, v1 << 2, r2_idx, s),
                        0xffff_ffff,
                    );
                    return;
                }
                0x0cc0 if x != 0 => {
                    schedule_write(
                        cpu,
                        1,
                        dst,
                        wrap_address(cpu, v2_loc, 0u32.wrapping_sub(v1 << 2), r2_idx, s),
                        0xffff_ffff,
                    );
                    return;
                }
                0x0d40 if x != 0 => {
                    schedule_write(
                        cpu,
                        1,
                        dst,
                        wrap_address(cpu, v2_loc, ucst5 << 2, r2_idx, s),
                        0xffff_ffff,
                    );
                    return;
                }
                0x0dc0 if x != 0 => {
                    schedule_write(
                        cpu,
                        1,
                        dst,
                        wrap_address(cpu, v2_loc, 0u32.wrapping_sub(ucst5 << 2), r2_idx, s),
                        0xffff_ffff,
                    );
                    return;
                }
                0x0e40 if x != 0 => {
                    schedule_write(
                        cpu,
                        1,
                        dst,
                        wrap_address(cpu, v2_loc, v1 << 3, r2_idx, s),
                        0xffff_ffff,
                    );
                    return;
                }
                0x0ec0 if x != 0 => {
                    schedule_write(
                        cpu,
                        1,
                        dst,
                        wrap_address(cpu, v2_loc, ucst5 << 3, r2_idx, s),
                        0xffff_ffff,
                    );
                    return;
                }
                // .M base multiplies
                0x0080 => {
                    schedule_write(
                        cpu,
                        2,
                        dst,
                        ((v1 as i32) >> 16).wrapping_mul((v2 as i32) >> 16) as u32,
                        0xffff_ffff,
                    );
                    return;
                }
                0x0100 => {
                    let mut sf = false;
                    let r = smpy16_op((v1 as i32) >> 16, (v2 as i32) >> 16, &mut sf);
                    schedule_write(cpu, 2, dst, r, 0xffff_ffff);
                    if sf {
                        schedule_or_ctrl(cpu, 2, C674xCtrlReg::Csr, 0x200);
                    }
                    return;
                }
                0x0180 => {
                    schedule_write(
                        cpu,
                        2,
                        dst,
                        ((v1 as i32) >> 16).wrapping_mul((v2 >> 16) as i32) as u32,
                        0xffff_ffff,
                    );
                    return;
                }
                0x0200 | 0x0800 => {
                    schedule_write(cpu, 4, dst, v1.wrapping_mul(v2), 0xffff_ffff);
                    return;
                }
                0x0280 => {
                    schedule_write(
                        cpu,
                        2,
                        dst,
                        ((v1 >> 16) as i32).wrapping_mul((v2 as i32) >> 16) as u32,
                        0xffff_ffff,
                    );
                    return;
                }
                0x0300 => {
                    schedule_write(cpu, 4, dst, (scst5 as u32).wrapping_mul(v2), 0xffff_ffff);
                    return;
                }
                0x0380 => {
                    schedule_write(cpu, 2, dst, (v1 >> 16).wrapping_mul(v2 >> 16), 0xffff_ffff);
                    return;
                }
                0x0400 | 0x0a00 => {
                    schedule_write_pair(
                        cpu,
                        4,
                        4,
                        pdst,
                        (i64::from(v1 as i32) * i64::from(v2 as i32)) as u64,
                    );
                    return;
                }
                0x0480 => {
                    schedule_write(
                        cpu,
                        2,
                        dst,
                        ((v1 as i32) >> 16).wrapping_mul(sext32(v2, 16)) as u32,
                        0xffff_ffff,
                    );
                    return;
                }
                0x0500 => {
                    let mut sf = false;
                    let r = smpy16_op((v1 as i32) >> 16, sext32(v2, 16), &mut sf);
                    schedule_write(cpu, 2, dst, r, 0xffff_ffff);
                    if sf {
                        schedule_or_ctrl(cpu, 2, C674xCtrlReg::Csr, 0x200);
                    }
                    return;
                }
                0x0580 => {
                    schedule_write(
                        cpu,
                        2,
                        dst,
                        ((v1 as i32) >> 16).wrapping_mul((v2 & 0xffff) as i32) as u32,
                        0xffff_ffff,
                    );
                    return;
                }
                0x0600 => {
                    schedule_write_pair(
                        cpu,
                        4,
                        4,
                        pdst,
                        (i64::from(scst5) * i64::from(v2 as i32)) as u64,
                    );
                    return;
                }
                0x0680 => {
                    schedule_write(
                        cpu,
                        2,
                        dst,
                        ((v1 >> 16) as i32).wrapping_mul(sext32(v2, 16)) as u32,
                        0xffff_ffff,
                    );
                    return;
                }
                0x0700 => {
                    let rm = (cpu.ctrl[C674xCtrlReg::Fmcr.idx()] >> (9 + fp_side)) & 3;
                    let mut fl = 0u32;
                    let r = if let Some(de) = deferred {
                        fp_mpydp_phased(
                            de.snap_gpr[usize::from(p1_loc)],
                            de.mpydp_e2_s1_lo,
                            de.mpydp_e3_s1_hi,
                            cpu.gpr[usize::from(p1_loc) + 1],
                            de.snap_gpr[usize::from(p2_x)],
                            de.mpydp_e2_s2_hi,
                            de.mpydp_e3_s2_lo,
                            cpu.gpr[usize::from(p2_x) + 1],
                            rm,
                            &mut fl,
                        )
                    } else {
                        fp_mpydp(
                            read_gpr64(cpu, p1_loc, None),
                            read_gpr64(cpu, p2_x, None),
                            rm,
                            &mut fl,
                        )
                    };
                    let d = if 9 > delay_adj { 9 - delay_adj } else { 1 };
                    schedule_write_pair(cpu, d, d + 1, pdst, r);
                    schedule_or_ctrl(cpu, d, C674xCtrlReg::Fmcr, fl << fp_side);
                    return;
                }
                0x0780 => {
                    schedule_write(
                        cpu,
                        2,
                        dst,
                        (v1 >> 16).wrapping_mul(v2 & 0xffff),
                        0xffff_ffff,
                    );
                    return;
                }
                0x0880 => {
                    schedule_write(
                        cpu,
                        2,
                        dst,
                        sext32(v1, 16).wrapping_mul((v2 as i32) >> 16) as u32,
                        0xffff_ffff,
                    );
                    return;
                }
                0x0900 => {
                    let mut sf = false;
                    let r = smpy16_op(sext32(v1, 16), (v2 as i32) >> 16, &mut sf);
                    schedule_write(cpu, 2, dst, r, 0xffff_ffff);
                    if sf {
                        schedule_or_ctrl(cpu, 2, C674xCtrlReg::Csr, 0x200);
                    }
                    return;
                }
                0x0980 => {
                    schedule_write(
                        cpu,
                        2,
                        dst,
                        sext32(v1, 16).wrapping_mul((v2 >> 16) as i32) as u32,
                        0xffff_ffff,
                    );
                    return;
                }
                0x0a80 => {
                    schedule_write(
                        cpu,
                        2,
                        dst,
                        ((v1 & 0xffff) as i32).wrapping_mul((v2 as i32) >> 16) as u32,
                        0xffff_ffff,
                    );
                    return;
                }
                0x0b00 => {
                    let r = i64::from(v1 as i32).wrapping_mul(u64::from(v2) as i64);
                    schedule_write_pair(cpu, 4, 4, pdst, r as u64);
                    return;
                }
                0x0b80 => {
                    schedule_write(
                        cpu,
                        2,
                        dst,
                        (v1 & 0xffff).wrapping_mul(v2 >> 16),
                        0xffff_ffff,
                    );
                    return;
                }
                0x0c00 => {
                    schedule_write(
                        cpu,
                        2,
                        dst,
                        scst5.wrapping_mul(sext32(v2, 16)) as u32,
                        0xffff_ffff,
                    );
                    return;
                }
                0x0c80 => {
                    schedule_write(
                        cpu,
                        2,
                        dst,
                        sext32(v1, 16).wrapping_mul(sext32(v2, 16)) as u32,
                        0xffff_ffff,
                    );
                    return;
                }
                0x0d00 => {
                    let mut sf = false;
                    let r = smpy16_op(sext32(v1, 16), sext32(v2, 16), &mut sf);
                    schedule_write(cpu, 2, dst, r, 0xffff_ffff);
                    if sf {
                        schedule_or_ctrl(cpu, 2, C674xCtrlReg::Csr, 0x200);
                    }
                    return;
                }
                0x0d80 => {
                    schedule_write(
                        cpu,
                        2,
                        dst,
                        sext32(v1, 16).wrapping_mul((v2 & 0xffff) as i32) as u32,
                        0xffff_ffff,
                    );
                    return;
                }
                0x0e00 => {
                    let rm = (cpu.ctrl[C674xCtrlReg::Fmcr.idx()] >> (9 + fp_side)) & 3;
                    let mut fl = 0u32;
                    let r = fp_mpysp(v1, v2, rm, &mut fl);
                    schedule_write(cpu, 4, dst, r, 0xffff_ffff);
                    schedule_or_ctrl(cpu, 4, C674xCtrlReg::Fmcr, fl << fp_side);
                    return;
                }
                0x0e80 => {
                    schedule_write(
                        cpu,
                        2,
                        dst,
                        ((v1 & 0xffff) as i32).wrapping_mul(sext32(v2, 16)) as u32,
                        0xffff_ffff,
                    );
                    return;
                }
                0x0f00 => {
                    schedule_write(
                        cpu,
                        2,
                        dst,
                        scst5.wrapping_mul((v2 & 0xffff) as i32) as u32,
                        0xffff_ffff,
                    );
                    return;
                }
                0x0f80 => {
                    schedule_write(
                        cpu,
                        2,
                        dst,
                        (v1 & 0xffff).wrapping_mul(v2 & 0xffff),
                        0xffff_ffff,
                    );
                    return;
                }
                // .S base ALU / shifts / FP
                0x0060 => {
                    let r = (((v1 & 0xffff).wrapping_add(v2 & 0xffff)) & 0xffff)
                        | ((v1 >> 16).wrapping_add(v2 >> 16) << 16);
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    return;
                }
                0x00a0 => {
                    let sign = v2 & 0x8000_0000;
                    let exp = (v2 >> 23) & 0xff;
                    let frac = v2 & 0x7f_ffff;
                    let mut fl = 0u32;
                    let r = if exp == 255 {
                        if frac != 0 {
                            fl = if (frac & 0x40_0000) != 0 { 2 } else { 0x12 };
                            0x7fff_ffff_ffff_ffff
                        } else {
                            fl = 0x20;
                            (u64::from(sign) << 32) | 0x7ff0_0000_0000_0000
                        }
                    } else if exp == 0 && frac != 0 {
                        fl = 0x88;
                        u64::from(sign) << 32
                    } else {
                        f64::from(f32::from_bits(v2)).to_bits()
                    };
                    schedule_write_pair(cpu, 1, 2, pdst, r);
                    schedule_or_ctrl(cpu, 1, C674xCtrlReg::Faucr, fl << fp_side);
                    return;
                }
                0x01a0 => {
                    schedule_write(cpu, 1, dst, (scst5 as u32).wrapping_add(v2), 0xffff_ffff);
                    return;
                }
                0x01e0 => {
                    schedule_write(cpu, 1, dst, v1.wrapping_add(v2), 0xffff_ffff);
                    return;
                }
                0x0220 => {
                    schedule_write(cpu, 1, dst, (v1 & 0xffff_0000) | (v2 & 0xffff), 0xffff_ffff);
                    return;
                }
                0x0260 => {
                    schedule_write(cpu, 1, dst, (v1 & 0xffff_0000) | (v2 >> 16), 0xffff_ffff);
                    return;
                }
                0x02a0 => {
                    schedule_write(cpu, 1, dst, (scst5 as u32) ^ v2, 0xffff_ffff);
                    return;
                }
                0x02e0 => {
                    schedule_write(cpu, 1, dst, v1 ^ v2, 0xffff_ffff);
                    return;
                }
                0x0420 => {
                    schedule_write(cpu, 1, dst, (v1 << 16) | (v2 >> 16), 0xffff_ffff);
                    return;
                }
                0x0460 => {
                    let r = (((v1 & 0xffff).wrapping_sub(v2 & 0xffff)) & 0xffff)
                        | ((v1 >> 16).wrapping_sub(v2 >> 16) << 16);
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    return;
                }
                0x04a0 => {
                    let c = ucst5 & 63;
                    let r = if c >= 40 {
                        0
                    } else {
                        (u64::from(v2) << c) & 0x00ff_ffff_ffff
                    };
                    schedule_write_pair(cpu, 1, 1, pdst, r);
                    return;
                }
                0x04e0 => {
                    let c = v1 & 63;
                    let r = if c >= 40 {
                        0
                    } else {
                        (u64::from(v2) << c) & 0x00ff_ffff_ffff
                    };
                    schedule_write_pair(cpu, 1, 1, pdst, r);
                    return;
                }
                0x0520 => {
                    let lo = u32::from(sext32(v1, 16) > sext32(v2, 16));
                    let hi = u32::from(((v1 as i32) >> 16) > ((v2 as i32) >> 16));
                    schedule_write(cpu, 1, dst, lo | (hi << 1), 0xffff_ffff);
                    return;
                }
                0x0560 => {
                    let c0 = u32::from((v1 & 0xff) > (v2 & 0xff));
                    let c1 = u32::from(((v1 >> 8) & 0xff) > ((v2 >> 8) & 0xff));
                    let c2 = u32::from(((v1 >> 16) & 0xff) > ((v2 >> 16) & 0xff));
                    let c3 = u32::from((v1 >> 24) > (v2 >> 24));
                    schedule_write(
                        cpu,
                        1,
                        dst,
                        c0 | (c1 << 1) | (c2 << 2) | (c3 << 3),
                        0xffff_ffff,
                    );
                    return;
                }
                0x05a0 => {
                    schedule_write(cpu, 1, dst, (scst5 as u32).wrapping_sub(v2), 0xffff_ffff);
                    return;
                }
                0x05e0 => {
                    schedule_write(cpu, 1, dst, v1.wrapping_sub(v2), 0xffff_ffff);
                    return;
                }
                0x0620 => {
                    let c = if ucst5 >= 16 { 15 } else { ucst5 };
                    let lo = ((sext32(v2, 16) >> c) as u32) & 0xffff;
                    let hi = ((((v2 as i32) >> 16) >> c) as u32) & 0xffff;
                    schedule_write(cpu, 1, dst, lo | (hi << 16), 0xffff_ffff);
                    return;
                }
                0x0660 => {
                    let r = if ucst5 >= 16 {
                        0
                    } else {
                        ((v2 & 0xffff) >> ucst5) | (((v2 >> 16) >> ucst5) << 16)
                    };
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    return;
                }
                0x06a0 => {
                    schedule_write(cpu, 1, dst, (scst5 as u32) | v2, 0xffff_ffff);
                    return;
                }
                0x06e0 => {
                    schedule_write(cpu, 1, dst, v1 | v2, 0xffff_ffff);
                    return;
                }
                0x0720 => {
                    let c0 = u32::from((v1 & 0xff) == (v2 & 0xff));
                    let c1 = u32::from(((v1 >> 8) & 0xff) == ((v2 >> 8) & 0xff));
                    let c2 = u32::from(((v1 >> 16) & 0xff) == ((v2 >> 16) & 0xff));
                    let c3 = u32::from((v1 >> 24) == (v2 >> 24));
                    schedule_write(
                        cpu,
                        1,
                        dst,
                        c0 | (c1 << 1) | (c2 << 2) | (c3 << 3),
                        0xffff_ffff,
                    );
                    return;
                }
                0x0760 => {
                    let lo = u32::from((v1 & 0xffff) == (v2 & 0xffff));
                    let hi = u32::from((v1 >> 16) == (v2 >> 16));
                    schedule_write(cpu, 1, dst, lo | (hi << 1), 0xffff_ffff);
                    return;
                }
                0x07a0 => {
                    schedule_write(cpu, 1, dst, (scst5 as u32) & v2, 0xffff_ffff);
                    return;
                }
                0x07e0 => {
                    schedule_write(cpu, 1, dst, v1 & v2, 0xffff_ffff);
                    return;
                }
                0x0820 => {
                    let mut sf = false;
                    let r = sat_s32(i64::from(v1 as i32) + i64::from(v2 as i32), &mut sf);
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    if sf {
                        schedule_or_ctrl(cpu, 1, C674xCtrlReg::Csr, 0x200);
                    }
                    return;
                }
                0x08a0 => {
                    let mut sf = false;
                    let r = sat_s32(i64::from(v2 as i32) << ucst5, &mut sf);
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    if sf {
                        schedule_or_ctrl(cpu, 1, C674xCtrlReg::Csr, 0x200);
                    }
                    return;
                }
                0x08e0 => {
                    let c = v1 & 63;
                    let mut sf = false;
                    let r = if c > 31 {
                        if v2 == 0 {
                            0
                        } else {
                            sf = true;
                            if (v2 as i32) < 0 {
                                0x8000_0000
                            } else {
                                0x7fff_ffff
                            }
                        }
                    } else {
                        sat_s32(i64::from(v2 as i32) << c, &mut sf)
                    };
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    if sf {
                        schedule_or_ctrl(cpu, 1, C674xCtrlReg::Csr, 0x200);
                    }
                    return;
                }
                0x0920 if x == 0 => {
                    let p = read_gpr64(cpu, p2_loc, None) & 0x00ff_ffff_ffff;
                    schedule_write_pair(cpu, 1, 1, pdst, p >> ucst5);
                    return;
                }
                0x0960 if x == 0 => {
                    let p = read_gpr64(cpu, p2_loc, None) & 0x00ff_ffff_ffff;
                    let c = v1 & 63;
                    schedule_write_pair(cpu, 1, 1, pdst, if c >= 40 { 0 } else { p >> c });
                    return;
                }
                0x09a0 => {
                    schedule_write(cpu, 1, dst, v2 >> ucst5, 0xffff_ffff);
                    return;
                }
                0x09e0 => {
                    let c = v1 & 63;
                    schedule_write(cpu, 1, dst, if c >= 32 { 0 } else { v2 >> c }, 0xffff_ffff);
                    return;
                }
                0x0a20 | 0x0a60 | 0x0aa0 => {
                    let kind = if op == 0x0a20 {
                        0
                    } else if op == 0x0a60 {
                        1
                    } else {
                        2
                    };
                    let mut fl = 0u32;
                    let r = fp_compare_dp(
                        read_gpr64(cpu, p1_loc, reg_override),
                        read_gpr64(cpu, p2_x, reg_override),
                        kind,
                        &mut fl,
                    );
                    let d = if 2 > delay_adj { 2 - delay_adj } else { 1 };
                    schedule_write(cpu, d, dst, r, 0xffff_ffff);
                    schedule_or_ctrl(cpu, d, C674xCtrlReg::Faucr, fl << fp_side);
                    return;
                }
                0x0ae0 => {
                    let a = (v1 >> 5) & 31;
                    let b = v1 & 31;
                    schedule_write(cpu, 1, dst, (v2 << a) >> b, 0xffff_ffff);
                    return;
                }
                0x0b20 => {
                    let raw = read_gpr64(cpu, p2_x, None);
                    let exp = ((raw >> 52) & 0x7ff) as u32;
                    let frac = raw & 0x000f_ffff_ffff_ffff;
                    let mut fl = 0u32;
                    let r = if exp == 2047 {
                        if frac != 0 {
                            fl = if (frac & 0x0008_0000_0000_0000) != 0 {
                                2
                            } else {
                                0x12
                            };
                            0x7fff_ffff_ffff_ffff
                        } else {
                            fl = 0x20;
                            0x7ff0_0000_0000_0000
                        }
                    } else if exp == 0 && frac != 0 {
                        fl = 0x88;
                        0
                    } else {
                        raw & 0x7fff_ffff_ffff_ffff
                    };
                    schedule_write_pair(cpu, 1, 2, pdst, r);
                    schedule_or_ctrl(cpu, 1, C674xCtrlReg::Faucr, fl << fp_side);
                    return;
                }
                0x0b60 => {
                    let mut fl = 0u32;
                    let r = fp_recip_dp(read_gpr64(cpu, p2_x, None), false, &mut fl);
                    schedule_write_pair(cpu, 1, 2, pdst, r);
                    schedule_or_ctrl(cpu, 1, C674xCtrlReg::Faucr, fl << fp_side);
                    return;
                }
                0x0ba0 => {
                    let mut fl = 0u32;
                    let r = fp_recip_dp(read_gpr64(cpu, p2_x, None), true, &mut fl);
                    schedule_write_pair(cpu, 1, 2, pdst, r);
                    schedule_or_ctrl(cpu, 1, C674xCtrlReg::Faucr, fl << fp_side);
                    return;
                }
                0x0be0 => {
                    let a = (v1 >> 5) & 31;
                    let b = v1 & 31;
                    schedule_write(cpu, 1, dst, (((v2 << a) as i32) >> b) as u32, 0xffff_ffff);
                    return;
                }
                0x0c20 if x == 0 => {
                    let p = read_gpr64(cpu, p2_loc, None) & 0x00ff_ffff_ffff;
                    schedule_write_pair(cpu, 1, 1, pdst, (p << ucst5) & 0x00ff_ffff_ffff);
                    return;
                }
                0x0c60 if x == 0 => {
                    let p = read_gpr64(cpu, p2_loc, None) & 0x00ff_ffff_ffff;
                    let c = v1 & 63;
                    schedule_write_pair(
                        cpu,
                        1,
                        1,
                        pdst,
                        if c >= 40 {
                            0
                        } else {
                            (p << c) & 0x00ff_ffff_ffff
                        },
                    );
                    return;
                }
                0x0ca0 => {
                    schedule_write(cpu, 1, dst, v2 << ucst5, 0xffff_ffff);
                    return;
                }
                0x0ce0 => {
                    let c = v1 & 63;
                    schedule_write(cpu, 1, dst, if c >= 32 { 0 } else { v2 << c }, 0xffff_ffff);
                    return;
                }
                0x0d20 if x == 0 => {
                    let p = sext40(read_gpr64(cpu, p2_loc, None));
                    schedule_write_pair(cpu, 1, 1, pdst, ((p >> ucst5) as u64) & 0x00ff_ffff_ffff);
                    return;
                }
                0x0d60 if x == 0 => {
                    let p = sext40(read_gpr64(cpu, p2_loc, None));
                    let mut c = v1 & 63;
                    if c >= 40 {
                        c = 40;
                    }
                    schedule_write_pair(cpu, 1, 1, pdst, ((p >> c) as u64) & 0x00ff_ffff_ffff);
                    return;
                }
                0x0da0 => {
                    schedule_write(cpu, 1, dst, ((v2 as i32) >> ucst5) as u32, 0xffff_ffff);
                    return;
                }
                0x0de0 => {
                    let c = v1 & 63;
                    let r = if c >= 32 {
                        if (v2 as i32) < 0 { 0xffff_ffff } else { 0 }
                    } else {
                        ((v2 as i32) >> c) as u32
                    };
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    return;
                }
                0x0e20 | 0x0e60 | 0x0ea0 => {
                    let kind = if op == 0x0e20 {
                        0
                    } else if op == 0x0e60 {
                        1
                    } else {
                        2
                    };
                    let mut fl = 0u32;
                    let r = fp_compare_sp(v1, v2, kind, &mut fl);
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    schedule_or_ctrl(cpu, 1, C674xCtrlReg::Faucr, fl << fp_side);
                    return;
                }
                0x0ee0 => {
                    let a = (v1 >> 5) & 31;
                    let b = v1 & 31;
                    let r = if b < a {
                        v2
                    } else {
                        v2 | ((0xffff_ffffu32 >> (31 - (b - a))) << a)
                    };
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    return;
                }
                0x0f20 => {
                    if r1_idx == 0 {
                        let exp = (v2 >> 23) & 0xff;
                        let frac = v2 & 0x7f_ffff;
                        let mut fl = 0u32;
                        let r = if exp == 255 {
                            if frac != 0 {
                                fl = if (frac & 0x40_0000) != 0 { 2 } else { 0x12 };
                                0x7fff_ffff
                            } else {
                                fl = 0x20;
                                0x7f80_0000
                            }
                        } else if exp == 0 && frac != 0 {
                            fl = 0x88;
                            0
                        } else {
                            v2 & 0x7fff_ffff
                        };
                        schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                        schedule_or_ctrl(cpu, 1, C674xCtrlReg::Faucr, fl << fp_side);
                        return;
                    }
                    if r1_idx == 2 {
                        schedule_write(
                            cpu,
                            1,
                            dst,
                            ((v2 & 0xff00) << 8) | (v2 & 0xff),
                            0xffff_ffff,
                        );
                        return;
                    }
                    if r1_idx == 3 {
                        schedule_write(
                            cpu,
                            1,
                            dst,
                            ((v2 >> 8) & 0x00ff_0000) | ((v2 >> 16) & 0xff),
                            0xffff_ffff,
                        );
                        return;
                    }
                }
                0x0f60 if r1_idx == 0 => {
                    let mut fl = 0u32;
                    let r = fp_recip_sp(v2, false, &mut fl);
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    schedule_or_ctrl(cpu, 1, C674xCtrlReg::Faucr, fl << fp_side);
                    return;
                }
                0x0fa0 if r1_idx == 0 => {
                    let mut fl = 0u32;
                    let r = fp_recip_sp(v2, true, &mut fl);
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    schedule_or_ctrl(cpu, 1, C674xCtrlReg::Faucr, fl << fp_side);
                    return;
                }
                0x0fe0 => {
                    let a = (v1 >> 5) & 31;
                    let b = v1 & 31;
                    let r = if b < a {
                        v2
                    } else {
                        v2 & !((0xffff_ffffu32 >> (31 - (b - a))) << a)
                    };
                    schedule_write(cpu, 1, dst, r, 0xffff_ffff);
                    return;
                }
                _ => {}
            }
        }
        _ => {}
    }

    cpu.fault_insn(C674xStatus::FaultUnimpl, ci.addr, w, ci.addr);
}

// ---- Instruction Execution with Deferred DP Hazard Handling ----

/// Executes a decoded instruction (16-bit or 32-bit), deferring double-precision
/// operations with late-read hazards until their operands commit.
fn execute_insn_deferred<B: C674xBus + ?Sized>(
    cpu: &mut C674xCpu,
    bus: &mut B,
    ci: &C674xInsn,
    deferred: Option<&C674xDeferredEval>,
    issue_cycle: u64,
) {
    if cpu.status != C674xStatus::Ok as u8 {
        return;
    }

    if deferred.is_none() && ci.ready_cycles > 1 && ci.late_count > 0 {
        let mut hazard = false;
        for i in 0..usize::from(ci.late_count) {
            if has_pending_write_to(cpu, ci.late_regs[i], u32::from(ci.ready_cycles) - 1) {
                hazard = true;
                break;
            }
        }
        if hazard {
            for slot_idx in 0..DEFERRED_CAP {
                if cpu.deferred[slot_idx].active == 0 {
                    let snap = cpu.gpr;
                    let de = &mut cpu.deferred[slot_idx];
                    de.insn = *ci;
                    de.issue_cycle = cpu.cycle;
                    de.eval_cycle = cpu.cycle + u64::from(ci.ready_cycles) - 1;
                    de.snap_gpr = snap;
                    de.mpydp_e2_s1_lo = if ci.late_count >= 1 {
                        snap[usize::from(ci.late_regs[0])]
                    } else {
                        0
                    };
                    de.mpydp_e2_s2_hi = if ci.late_count >= 4 {
                        snap[usize::from(ci.late_regs[3])]
                    } else {
                        0
                    };
                    de.mpydp_e3_s1_hi = if ci.late_count >= 2 {
                        snap[usize::from(ci.late_regs[1])]
                    } else {
                        0
                    };
                    de.mpydp_e3_s2_lo = if ci.late_count >= 3 {
                        snap[usize::from(ci.late_regs[2])]
                    } else {
                        0
                    };
                    de.active = 1;
                    cpu.deferred_count += 1;
                    return;
                }
            }
            cpu.set_fault(C674xStatus::FaultPipeline, ci.addr);
            return;
        }
    }

    if ci.is16 != 0 {
        exec_insn16(cpu, bus, ci);
    } else {
        let delay_adj = if deferred.is_some() {
            (cpu.cycle.wrapping_sub(issue_cycle)) as u32
        } else {
            0
        };
        exec_insn32(cpu, bus, ci, deferred, delay_adj);
    }
}

/// Executes a decoded instruction (16-bit or 32-bit), deferring double-precision
/// operations with late-read hazards until their operands commit.
pub(crate) fn execute_insn<B: C674xBus + ?Sized>(
    cpu: &mut C674xCpu,
    bus: &mut B,
    ci: &C674xInsn,
    _reg_override: Option<&[u32; 64]>,
    issue_cycle: u64,
) {
    execute_insn_deferred(cpu, bus, ci, None, issue_cycle);
}

/// Evaluates all deferred DP instructions scheduled for `cpu.cycle`.
pub(crate) fn run_deferred_evals<B: C674xBus + ?Sized>(cpu: &mut C674xCpu, bus: &mut B) {
    if cpu.deferred_count == 0 {
        return;
    }
    for i in 0..DEFERRED_CAP {
        if cpu.deferred[i].active == 0 {
            continue;
        }
        if cpu.deferred[i].insn.ready_cycles == 4 && cpu.deferred[i].insn.late_count == 4 {
            if cpu.cycle == cpu.deferred[i].issue_cycle + 1 {
                let r0 = usize::from(cpu.deferred[i].insn.late_regs[0]);
                let r3 = usize::from(cpu.deferred[i].insn.late_regs[3]);
                cpu.deferred[i].mpydp_e2_s1_lo = cpu.gpr[r0];
                cpu.deferred[i].mpydp_e2_s2_hi = cpu.gpr[r3];
            } else if cpu.cycle == cpu.deferred[i].issue_cycle + 2 {
                let r1 = usize::from(cpu.deferred[i].insn.late_regs[1]);
                let r2 = usize::from(cpu.deferred[i].insn.late_regs[2]);
                cpu.deferred[i].mpydp_e3_s1_hi = cpu.gpr[r1];
                cpu.deferred[i].mpydp_e3_s2_lo = cpu.gpr[r2];
            }
        }
        if cpu.deferred[i].eval_cycle == cpu.cycle {
            let copy = cpu.deferred[i];
            cpu.deferred[i].active = 0;
            cpu.deferred_count -= 1;
            execute_insn_deferred(cpu, bus, &copy.insn, Some(&copy), copy.issue_cycle);
        }
    }
}

// ---- Pre-Decoded Fast Operation Executor ----

#[inline(always)]
fn calc_ldst_addr(
    cpu: &C674xCpu,
    op: &C674xOp,
    e1_reg: &mut [u8; 32],
    e1_val: &mut [u32; 32],
    e1_port: &mut [u16; 32],
    e1_n: &mut usize,
) -> u32 {
    let base = cpu.gpr[usize::from(op.src2 & 63)];
    let mode = op.aux & 3;
    let eff = if (op.aux & 4) != 0 && cpu.ctrl[C674xCtrlReg::Amr.idx()] != 0 {
        wrap_address(
            cpu,
            base,
            op.imm,
            u32::from(op.src2 & 31),
            u32::from(op.src2 >> 5),
        )
    } else {
        base.wrapping_add(op.imm)
    };
    if mode == 0 {
        return eff;
    }
    e1_reg[*e1_n] = op.src2;
    e1_val[*e1_n] = eff;
    e1_port[*e1_n] = u16::from(op.unit_bit);
    *e1_n += 1;
    if mode == 1 { eff } else { base }
}

/// Commits buffered single-cycle E1 register writes, bypassing the ring when
/// the next cycle's writeback slot is empty.
#[cold]
#[inline(never)]
fn commit_e1_writes_slow(
    cpu: &mut C674xCpu,
    e1_reg: &[u8; 32],
    e1_val: &[u32; 32],
    e1_port: &[u16; 32],
    e1_n: usize,
) {
    let n = e1_n.min(32);
    for k in 0..n {
        schedule_gpr_write(cpu, 1, e1_reg[k], e1_val[k], e1_port[k]);
        if cpu.status != C674xStatus::Ok as u8 {
            return;
        }
    }
}

#[inline(always)]
pub(crate) fn commit_e1_writes(
    cpu: &mut C674xCpu,
    e1_reg: &[u8; 32],
    e1_val: &[u32; 32],
    e1_port: &[u16; 32],
    e1_n: usize,
) {
    let next_slot = (cpu.cycle.wrapping_add(1) & WB_RING_MASK) as usize;
    if (cpu.wb_mask & (1u16 << next_slot)) == 0 {
        let n = e1_n.min(32);
        if n > 1 {
            let mut used_ports = 0u16;
            let mut used_regs = 0u64;
            for k in 0..n {
                let p = e1_port[k];
                let rbit = 1u64 << (e1_reg[k] & 63);
                if (p != 0 && (used_ports & p) != 0) || (used_regs & rbit) != 0 {
                    cpu.set_fault(C674xStatus::FaultPipeline, cpu.pc);
                    return;
                }
                used_ports |= p;
                used_regs |= rbit;
            }
        }
        for k in 0..n {
            cpu.gpr[usize::from(e1_reg[k] & 63)] = e1_val[k];
        }
    } else {
        commit_e1_writes_slow(cpu, e1_reg, e1_val, e1_port, e1_n);
    }
}

#[inline]
fn fetch_cold_insn(cpu: &C674xCpu, source: ColdPoolSource, idx: u32) -> C674xInsn {
    match source {
        ColdPoolSource::Cache => {
            cpu.cache
                .as_ref()
                .expect("Cache cold pool requires attached cache")
                .cold_insns[idx as usize]
        }
        ColdPoolSource::LoopTpl => active_tpl(cpu).loop_cold[idx as usize],
    }
}

/// Executes one pre-decoded dense operation; returns `false` on fault.
#[inline(always)]
#[allow(
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::too_many_arguments
)]
fn exec_single_op<B: C674xBus + ?Sized>(
    cpu: &mut C674xCpu,
    bus: &mut B,
    op: &C674xOp,
    cold_source: ColdPoolSource,
    e1_reg: &mut [u8; 32],
    e1_val: &mut [u32; 32],
    e1_port: &mut [u16; 32],
    e1_n: &mut usize,
) -> bool {
    let unit_port = u16::from(op.unit_bit);
    macro_rules! push_e1 {
        ($reg:expr, $val:expr) => {{
            let slot = *e1_n & 31;
            e1_reg[slot] = $reg;
            e1_val[slot] = $val;
            e1_port[slot] = unit_port;
            *e1_n = slot + 1;
        }};
    }

    match op.op {
        x if x == C674xOpKind::Nop as u8 => {}
        x if x == C674xOpKind::Cold32 as u8 => {
            if *e1_n > 0 {
                for k in 0..*e1_n {
                    schedule_gpr_write(cpu, 1, e1_reg[k], e1_val[k], e1_port[k]);
                }
                *e1_n = 0;
                if cpu.status != C674xStatus::Ok as u8 {
                    return false;
                }
            }
            let ci = fetch_cold_insn(cpu, cold_source, op.imm);
            execute_insn(cpu, bus, &ci, None, cpu.cycle);
            if cpu.status != C674xStatus::Ok as u8 {
                return false;
            }
        }
        x if x == C674xOpKind::Cold16 as u8 => {
            if *e1_n > 0 {
                for k in 0..*e1_n {
                    schedule_gpr_write(cpu, 1, e1_reg[k], e1_val[k], e1_port[k]);
                }
                *e1_n = 0;
                if cpu.status != C674xStatus::Ok as u8 {
                    return false;
                }
            }
            let ci = fetch_cold_insn(cpu, cold_source, op.imm);
            exec_insn16(cpu, bus, &ci);
            if cpu.status != C674xStatus::Ok as u8 {
                return false;
            }
        }
        x if x == C674xOpKind::Mv as u8 => push_e1!(op.dst, cpu.gpr[usize::from(op.src2 & 63)]),
        x if x == C674xOpKind::Mvk as u8 => push_e1!(op.dst, op.imm),
        x if x == C674xOpKind::Mvkh as u8 => {
            push_e1!(
                op.dst,
                (cpu.gpr[usize::from(op.dst & 63)] & 0xffff) | op.imm
            );
        }
        x if x == C674xOpKind::AddRr as u8 => {
            push_e1!(
                op.dst,
                cpu.gpr[usize::from(op.src1 & 63)].wrapping_add(cpu.gpr[usize::from(op.src2 & 63)])
            );
        }
        x if x == C674xOpKind::AddRi as u8 => {
            push_e1!(
                op.dst,
                cpu.gpr[usize::from(op.src2 & 63)].wrapping_add(op.imm)
            );
        }
        x if x == C674xOpKind::SubRr as u8 => {
            push_e1!(
                op.dst,
                cpu.gpr[usize::from(op.src1 & 63)].wrapping_sub(cpu.gpr[usize::from(op.src2 & 63)])
            );
        }
        x if x == C674xOpKind::SubIr as u8 => {
            push_e1!(
                op.dst,
                op.imm.wrapping_sub(cpu.gpr[usize::from(op.src2 & 63)])
            );
        }
        x if x == C674xOpKind::AndRr as u8 => {
            push_e1!(
                op.dst,
                cpu.gpr[usize::from(op.src1 & 63)] & cpu.gpr[usize::from(op.src2 & 63)]
            );
        }
        x if x == C674xOpKind::AndRi as u8 => {
            push_e1!(op.dst, cpu.gpr[usize::from(op.src2 & 63)] & op.imm);
        }
        x if x == C674xOpKind::AndnRr as u8 => {
            push_e1!(
                op.dst,
                cpu.gpr[usize::from(op.src1 & 63)] & !cpu.gpr[usize::from(op.src2 & 63)]
            );
        }
        x if x == C674xOpKind::OrRr as u8 => {
            push_e1!(
                op.dst,
                cpu.gpr[usize::from(op.src1 & 63)] | cpu.gpr[usize::from(op.src2 & 63)]
            );
        }
        x if x == C674xOpKind::OrRi as u8 => {
            push_e1!(op.dst, cpu.gpr[usize::from(op.src2 & 63)] | op.imm);
        }
        x if x == C674xOpKind::XorRr as u8 => {
            push_e1!(
                op.dst,
                cpu.gpr[usize::from(op.src1 & 63)] ^ cpu.gpr[usize::from(op.src2 & 63)]
            );
        }
        x if x == C674xOpKind::XorRi as u8 => {
            push_e1!(op.dst, cpu.gpr[usize::from(op.src2 & 63)] ^ op.imm);
        }
        x if x == C674xOpKind::ShlRi as u8 => {
            push_e1!(op.dst, cpu.gpr[usize::from(op.src2 & 63)] << op.imm);
        }
        x if x == C674xOpKind::ShlRr as u8 => {
            let c = cpu.gpr[usize::from(op.src1 & 63)] & 63;
            let r = if c >= 32 {
                0
            } else {
                cpu.gpr[usize::from(op.src2 & 63)] << c
            };
            push_e1!(op.dst, r);
        }
        x if x == C674xOpKind::ShrRi as u8 => {
            push_e1!(
                op.dst,
                ((cpu.gpr[usize::from(op.src2 & 63)] as i32) >> op.imm) as u32
            );
        }
        x if x == C674xOpKind::ShrRr as u8 => {
            let c = cpu.gpr[usize::from(op.src1 & 63)] & 63;
            let v = cpu.gpr[usize::from(op.src2 & 63)];
            let r = if c >= 32 {
                if (v as i32) < 0 { 0xffff_ffff } else { 0 }
            } else {
                ((v as i32) >> c) as u32
            };
            push_e1!(op.dst, r);
        }
        x if x == C674xOpKind::ShruRi as u8 => {
            push_e1!(op.dst, cpu.gpr[usize::from(op.src2 & 63)] >> op.imm);
        }
        x if x == C674xOpKind::ShruRr as u8 => {
            let c = cpu.gpr[usize::from(op.src1 & 63)] & 63;
            let r = if c >= 32 {
                0
            } else {
                cpu.gpr[usize::from(op.src2 & 63)] >> c
            };
            push_e1!(op.dst, r);
        }
        x if x == C674xOpKind::ExtI as u8 => {
            push_e1!(
                op.dst,
                (((cpu.gpr[usize::from(op.src2 & 63)] << op.src1) as i32) >> op.aux) as u32
            );
        }
        x if x == C674xOpKind::ExtuI as u8 => {
            push_e1!(
                op.dst,
                (cpu.gpr[usize::from(op.src2 & 63)] << op.src1) >> op.aux
            );
        }
        x if x == C674xOpKind::SetI as u8 => {
            let v = cpu.gpr[usize::from(op.src2 & 63)];
            let a = u32::from(op.src1);
            let b = u32::from(op.aux);
            let r = if b < a {
                v
            } else {
                v | ((0xffff_ffffu32 >> (31 - (b - a))) << a)
            };
            push_e1!(op.dst, r);
        }
        x if x == C674xOpKind::ClrI as u8 => {
            let v = cpu.gpr[usize::from(op.src2 & 63)];
            let a = u32::from(op.src1);
            let b = u32::from(op.aux);
            let r = if b < a {
                v
            } else {
                v & !((0xffff_ffffu32 >> (31 - (b - a))) << a)
            };
            push_e1!(op.dst, r);
        }
        x if x == C674xOpKind::CmpeqRr as u8 => {
            push_e1!(
                op.dst,
                u32::from(cpu.gpr[usize::from(op.src1 & 63)] == cpu.gpr[usize::from(op.src2 & 63)])
            );
        }
        x if x == C674xOpKind::CmpeqRi as u8 => {
            push_e1!(
                op.dst,
                u32::from(op.imm == cpu.gpr[usize::from(op.src2 & 63)])
            );
        }
        x if x == C674xOpKind::CmpltRr as u8 => {
            push_e1!(
                op.dst,
                u32::from(
                    (cpu.gpr[usize::from(op.src1 & 63)] as i32)
                        < (cpu.gpr[usize::from(op.src2 & 63)] as i32)
                )
            );
        }
        x if x == C674xOpKind::CmpltRi as u8 => {
            push_e1!(
                op.dst,
                u32::from((op.imm as i32) < (cpu.gpr[usize::from(op.src2 & 63)] as i32))
            );
        }
        x if x == C674xOpKind::CmpgtRr as u8 => {
            push_e1!(
                op.dst,
                u32::from(
                    (cpu.gpr[usize::from(op.src1 & 63)] as i32)
                        > (cpu.gpr[usize::from(op.src2 & 63)] as i32)
                )
            );
        }
        x if x == C674xOpKind::CmpgtRi as u8 => {
            push_e1!(
                op.dst,
                u32::from((op.imm as i32) > (cpu.gpr[usize::from(op.src2 & 63)] as i32))
            );
        }
        x if x == C674xOpKind::CmpltuRr as u8 => {
            push_e1!(
                op.dst,
                u32::from(cpu.gpr[usize::from(op.src1 & 63)] < cpu.gpr[usize::from(op.src2 & 63)])
            );
        }
        x if x == C674xOpKind::CmpltuRi as u8 => {
            push_e1!(
                op.dst,
                u32::from(op.imm < cpu.gpr[usize::from(op.src2 & 63)])
            );
        }
        x if x == C674xOpKind::CmpgtuRr as u8 => {
            push_e1!(
                op.dst,
                u32::from(cpu.gpr[usize::from(op.src1 & 63)] > cpu.gpr[usize::from(op.src2 & 63)])
            );
        }
        x if x == C674xOpKind::CmpgtuRi as u8 => {
            push_e1!(
                op.dst,
                u32::from(op.imm > cpu.gpr[usize::from(op.src2 & 63)])
            );
        }
        x if x == C674xOpKind::Add2 as u8 => {
            let a = cpu.gpr[usize::from(op.src1 & 63)];
            let b = cpu.gpr[usize::from(op.src2 & 63)];
            push_e1!(
                op.dst,
                (((a & 0xffff).wrapping_add(b & 0xffff)) & 0xffff)
                    | ((a >> 16).wrapping_add(b >> 16) << 16)
            );
        }
        x if x == C674xOpKind::Sub2 as u8 => {
            let a = cpu.gpr[usize::from(op.src1 & 63)];
            let b = cpu.gpr[usize::from(op.src2 & 63)];
            push_e1!(
                op.dst,
                (((a & 0xffff).wrapping_sub(b & 0xffff)) & 0xffff)
                    | ((a >> 16).wrapping_sub(b >> 16) << 16)
            );
        }
        x if x == C674xOpKind::LmbdI as u8 => {
            let v = cpu.gpr[usize::from(op.src2 & 63)];
            push_e1!(
                op.dst,
                if op.imm != 0 {
                    v.leading_zeros()
                } else {
                    (!v).leading_zeros()
                }
            );
        }
        x if x == C674xOpKind::LmbdR as u8 => {
            let v = cpu.gpr[usize::from(op.src2 & 63)];
            push_e1!(
                op.dst,
                if (cpu.gpr[usize::from(op.src1 & 63)] & 1) != 0 {
                    v.leading_zeros()
                } else {
                    (!v).leading_zeros()
                }
            );
        }
        x if x == C674xOpKind::LdwImm as u8 => {
            let a = calc_ldst_addr(cpu, op, e1_reg, e1_val, e1_port, e1_n);
            let v = l2_read32_fast(cpu, bus, a);
            schedule_load_write(cpu, 5, op.dst, v);
        }
        x if x == C674xOpKind::LdhImm as u8 => {
            let a = calc_ldst_addr(cpu, op, e1_reg, e1_val, e1_port, e1_n);
            let v = sext32(l2_read16_fast(cpu, bus, a), 16) as u32;
            schedule_load_write(cpu, 5, op.dst, v);
        }
        x if x == C674xOpKind::LdhuImm as u8 => {
            let a = calc_ldst_addr(cpu, op, e1_reg, e1_val, e1_port, e1_n);
            let v = l2_read16_fast(cpu, bus, a);
            schedule_load_write(cpu, 5, op.dst, v);
        }
        x if x == C674xOpKind::LdbImm as u8 => {
            let a = calc_ldst_addr(cpu, op, e1_reg, e1_val, e1_port, e1_n);
            let v = sext32(l2_read8_fast(cpu, bus, a), 8) as u32;
            schedule_load_write(cpu, 5, op.dst, v);
        }
        x if x == C674xOpKind::LdbuImm as u8 => {
            let a = calc_ldst_addr(cpu, op, e1_reg, e1_val, e1_port, e1_n);
            let v = l2_read8_fast(cpu, bus, a);
            schedule_load_write(cpu, 5, op.dst, v);
        }
        x if x == C674xOpKind::LddwImm as u8 => {
            let a = calc_ldst_addr(cpu, op, e1_reg, e1_val, e1_port, e1_n);
            let dv = l2_read64_fast(cpu, bus, a);
            schedule_load_pair(cpu, 5, op.dst, dv);
        }
        x if x == C674xOpKind::StwImm as u8 => {
            let a = calc_ldst_addr(cpu, op, e1_reg, e1_val, e1_port, e1_n);
            let v = cpu.gpr[usize::from(op.dst & 63)];
            l2_write32_fast(cpu, bus, a, v);
            if cpu.status != C674xStatus::Ok as u8 {
                return false;
            }
        }
        x if x == C674xOpKind::SthImm as u8 => {
            let a = calc_ldst_addr(cpu, op, e1_reg, e1_val, e1_port, e1_n);
            let v = cpu.gpr[usize::from(op.dst & 63)];
            l2_write16_fast(cpu, bus, a, v);
            if cpu.status != C674xStatus::Ok as u8 {
                return false;
            }
        }
        x if x == C674xOpKind::StbImm as u8 => {
            let a = calc_ldst_addr(cpu, op, e1_reg, e1_val, e1_port, e1_n);
            let v = cpu.gpr[usize::from(op.dst & 63)];
            l2_write8_fast(cpu, bus, a, v);
            if cpu.status != C674xStatus::Ok as u8 {
                return false;
            }
        }
        x if x == C674xOpKind::StdwImm as u8 => {
            let a = calc_ldst_addr(cpu, op, e1_reg, e1_val, e1_port, e1_n);
            let val = (u64::from(cpu.gpr[usize::from(op.dst + 1)]) << 32)
                | u64::from(cpu.gpr[usize::from(op.dst & 63)]);
            l2_write64_fast(cpu, bus, a, val);
            if cpu.status != C674xStatus::Ok as u8 {
                return false;
            }
        }
        x if x == C674xOpKind::Mpy32 as u8 => {
            schedule_gpr_write(
                cpu,
                4,
                op.dst,
                cpu.gpr[usize::from(op.src1 & 63)].wrapping_mul(cpu.gpr[usize::from(op.src2 & 63)]),
                unit_port,
            );
        }
        x if x == C674xOpKind::Mpy as u8 => {
            let r = sext32(cpu.gpr[usize::from(op.src1 & 63)], 16)
                .wrapping_mul(sext32(cpu.gpr[usize::from(op.src2 & 63)], 16))
                as u32;
            schedule_gpr_write(cpu, 2, op.dst, r, unit_port);
        }
        x if x == C674xOpKind::Mpyu as u8 => {
            let r = (cpu.gpr[usize::from(op.src1 & 63)] & 0xffff)
                .wrapping_mul(cpu.gpr[usize::from(op.src2 & 63)] & 0xffff);
            schedule_gpr_write(cpu, 2, op.dst, r, unit_port);
        }
        x if x == C674xOpKind::Mpyh as u8 => {
            let r = ((cpu.gpr[usize::from(op.src1 & 63)] as i32) >> 16)
                .wrapping_mul((cpu.gpr[usize::from(op.src2 & 63)] as i32) >> 16)
                as u32;
            schedule_gpr_write(cpu, 2, op.dst, r, unit_port);
        }
        x if x == C674xOpKind::Mpyhl as u8 => {
            let r = ((cpu.gpr[usize::from(op.src1 & 63)] as i32) >> 16)
                .wrapping_mul(sext32(cpu.gpr[usize::from(op.src2 & 63)], 16))
                as u32;
            schedule_gpr_write(cpu, 2, op.dst, r, unit_port);
        }
        x if x == C674xOpKind::Mpylh as u8 => {
            let r = sext32(cpu.gpr[usize::from(op.src1 & 63)], 16)
                .wrapping_mul((cpu.gpr[usize::from(op.src2 & 63)] as i32) >> 16)
                as u32;
            schedule_gpr_write(cpu, 2, op.dst, r, unit_port);
        }
        x if x == C674xOpKind::Addsp as u8 => {
            let a = cpu.gpr[usize::from(op.src1 & 63)];
            let b = cpu.gpr[usize::from(op.src2 & 63)];
            let ae = (a >> 23) & 0xff;
            let be = (b >> 23) & 0xff;
            let fast_ok = ((cpu.ctrl[C674xCtrlReg::Fadcr.idx()]
                | cpu.ctrl[C674xCtrlReg::Fmcr.idx()])
                & 0x0600_0600)
                == 0
                && (ae != 0 || (a & 0x7f_ffff) == 0)
                && ae != 255
                && (be != 0 || (b & 0x7f_ffff) == 0)
                && be != 255;
            if fast_ok {
                let da = f64::from(f32::from_bits(a));
                let db = f64::from(f32::from_bits(b));
                let sum = da + db;
                let r = (sum as f32).to_bits();
                let re = (r >> 23) & 0xff;
                if (re != 0 || ((r & 0x7f_ffff) == 0 && sum == 0.0)) && re != 255 {
                    schedule_gpr_write(cpu, 4, op.dst, r, unit_port);
                    if f64::from(f32::from_bits(r)) != sum
                        || (da != 0.0 && db != 0.0 && (sum == da || sum == db))
                    {
                        schedule_or_ctrl(cpu, 4, C674xCtrlReg::Fadcr, 0x80u32 << op.aux);
                    }
                    return cpu.status == C674xStatus::Ok as u8;
                }
            }
            let rm = (cpu.ctrl[C674xCtrlReg::Fadcr.idx()] >> (9 + u32::from(op.aux))) & 3;
            let mut fl = 0u32;
            let r = fp_addsub_sp(a, b, rm, false, false, &mut fl);
            schedule_gpr_write(cpu, 4, op.dst, r, unit_port);
            schedule_or_ctrl(cpu, 4, C674xCtrlReg::Fadcr, fl << op.aux);
        }
        x if x == C674xOpKind::Subsp as u8 => {
            let a = cpu.gpr[usize::from(op.src1 & 63)];
            let b = cpu.gpr[usize::from(op.src2 & 63)];
            let ae = (a >> 23) & 0xff;
            let be = (b >> 23) & 0xff;
            let fast_ok = ((cpu.ctrl[C674xCtrlReg::Fadcr.idx()]
                | cpu.ctrl[C674xCtrlReg::Fmcr.idx()])
                & 0x0600_0600)
                == 0
                && (ae != 0 || (a & 0x7f_ffff) == 0)
                && ae != 255
                && (be != 0 || (b & 0x7f_ffff) == 0)
                && be != 255;
            if fast_ok {
                let da = f64::from(f32::from_bits(a));
                let db = f64::from(f32::from_bits(b));
                let sum = da - db;
                let r = (sum as f32).to_bits();
                let re = (r >> 23) & 0xff;
                if (re != 0 || ((r & 0x7f_ffff) == 0 && sum == 0.0)) && re != 255 {
                    schedule_gpr_write(cpu, 4, op.dst, r, unit_port);
                    if f64::from(f32::from_bits(r)) != sum
                        || (da != 0.0 && db != 0.0 && (sum == da || sum == -db))
                    {
                        schedule_or_ctrl(cpu, 4, C674xCtrlReg::Fadcr, 0x80u32 << op.aux);
                    }
                    return cpu.status == C674xStatus::Ok as u8;
                }
            }
            let rm = (cpu.ctrl[C674xCtrlReg::Fadcr.idx()] >> (9 + u32::from(op.aux))) & 3;
            let mut fl = 0u32;
            let r = fp_addsub_sp(a, b, rm, true, false, &mut fl);
            schedule_gpr_write(cpu, 4, op.dst, r, unit_port);
            schedule_or_ctrl(cpu, 4, C674xCtrlReg::Fadcr, fl << op.aux);
        }
        x if x == C674xOpKind::Mpysp as u8 => {
            let a = cpu.gpr[usize::from(op.src1 & 63)];
            let b = cpu.gpr[usize::from(op.src2 & 63)];
            let ae = (a >> 23) & 0xff;
            let be = (b >> 23) & 0xff;
            let fast_ok = ((cpu.ctrl[C674xCtrlReg::Fadcr.idx()]
                | cpu.ctrl[C674xCtrlReg::Fmcr.idx()])
                & 0x0600_0600)
                == 0
                && (ae != 0 || (a & 0x7f_ffff) == 0)
                && ae != 255
                && (be != 0 || (b & 0x7f_ffff) == 0)
                && be != 255;
            if fast_ok {
                let prod = f64::from(f32::from_bits(a)) * f64::from(f32::from_bits(b));
                let r = (prod as f32).to_bits();
                let re = (r >> 23) & 0xff;
                if (re != 0 || ((r & 0x7f_ffff) == 0 && prod == 0.0)) && re != 255 {
                    schedule_gpr_write(cpu, 4, op.dst, r, unit_port);
                    if f64::from(f32::from_bits(r)) != prod {
                        schedule_or_ctrl(cpu, 4, C674xCtrlReg::Fmcr, 0x80u32 << op.aux);
                    }
                    return cpu.status == C674xStatus::Ok as u8;
                }
            }
            let rm = (cpu.ctrl[C674xCtrlReg::Fmcr.idx()] >> (9 + u32::from(op.aux))) & 3;
            let mut fl = 0u32;
            let r = fp_mpysp(a, b, rm, &mut fl);
            schedule_gpr_write(cpu, 4, op.dst, r, unit_port);
            schedule_or_ctrl(cpu, 4, C674xCtrlReg::Fmcr, fl << op.aux);
        }
        x if x == C674xOpKind::Mpysp2dp as u8 => {
            let a = cpu.gpr[usize::from(op.src1 & 63)];
            let b = cpu.gpr[usize::from(op.src2 & 63)];
            let ae = (a >> 23) & 0xff;
            let be = (b >> 23) & 0xff;
            if (ae != 0 || (a & 0x7f_ffff) == 0)
                && ae != 255
                && (be != 0 || (b & 0x7f_ffff) == 0)
                && be != 255
            {
                let r = (f64::from(f32::from_bits(a)) * f64::from(f32::from_bits(b))).to_bits();
                schedule_write_pair_port(cpu, 4, 5, op.dst, r, unit_port);
            } else {
                let mut fl = 0u32;
                let r = fp_mpysp2dp(a, b, &mut fl);
                schedule_write_pair_port(cpu, 4, 5, op.dst, r, unit_port);
                schedule_or_ctrl(cpu, 4, C674xCtrlReg::Fmcr, fl << op.aux);
            }
        }
        x if x == C674xOpKind::Spdp as u8 => {
            let v2 = cpu.gpr[usize::from(op.src2 & 63)];
            let exp = (v2 >> 23) & 0xff;
            let frac = v2 & 0x7f_ffff;
            if (exp != 0 || frac == 0) && exp != 255 {
                let r = f64::from(f32::from_bits(v2)).to_bits();
                schedule_write_pair_port(cpu, 1, 2, op.dst, r, unit_port);
            } else {
                let sign = v2 & 0x8000_0000;
                let (r, fl) = if exp == 255 {
                    if frac != 0 {
                        (
                            0x7fff_ffff_ffff_ffffu64,
                            if (frac & 0x40_0000) != 0 {
                                2u32
                            } else {
                                0x12u32
                            },
                        )
                    } else {
                        ((u64::from(sign) << 32) | 0x7ff0_0000_0000_0000, 0x20u32)
                    }
                } else {
                    (u64::from(sign) << 32, 0x88u32)
                };
                schedule_write_pair_port(cpu, 1, 2, op.dst, r, unit_port);
                schedule_or_ctrl(cpu, 1, C674xCtrlReg::Faucr, fl << op.aux);
            }
        }
        x if x == C674xOpKind::Dpsp as u8 => {
            let raw = (u64::from(cpu.gpr[usize::from(op.src2 + 1)]) << 32)
                | u64::from(cpu.gpr[usize::from(op.src2 & 63)]);
            let exp = ((raw >> 52) & 0x7ff) as u32;
            let frac = raw & 0x000f_ffff_ffff_ffff;
            let fast_ok = ((cpu.ctrl[C674xCtrlReg::Fadcr.idx()]
                | cpu.ctrl[C674xCtrlReg::Fmcr.idx()])
                & 0x0600_0600)
                == 0
                && (exp != 0 || frac == 0)
                && exp != 2047;
            if fast_ok {
                let d = f64::from_bits(raw);
                let r = (d as f32).to_bits();
                let re = (r >> 23) & 0xff;
                if (re != 0 || ((r & 0x7f_ffff) == 0 && d == 0.0)) && re != 255 {
                    schedule_gpr_write(cpu, 4, op.dst, r, unit_port);
                    if f64::from(f32::from_bits(r)) != d {
                        schedule_or_ctrl(cpu, 4, C674xCtrlReg::Fadcr, 0x80u32 << op.aux);
                    }
                    return cpu.status == C674xStatus::Ok as u8;
                }
            }
            let rm = (cpu.ctrl[C674xCtrlReg::Fadcr.idx()] >> (9 + u32::from(op.aux))) & 3;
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
            schedule_gpr_write(cpu, 4, op.dst, r, unit_port);
            schedule_or_ctrl(cpu, 4, C674xCtrlReg::Fadcr, fl << op.aux);
        }
        x if x == C674xOpKind::Intsp as u8 => {
            let v2 = cpu.gpr[usize::from(op.src2 & 63)];
            if ((cpu.ctrl[C674xCtrlReg::Fadcr.idx()] | cpu.ctrl[C674xCtrlReg::Fmcr.idx()])
                & 0x0600_0600)
                == 0
            {
                let d = f64::from(v2 as i32);
                let r = (d as f32).to_bits();
                schedule_gpr_write(cpu, 4, op.dst, r, unit_port);
                if f64::from(f32::from_bits(r)) != d {
                    schedule_or_ctrl(cpu, 4, C674xCtrlReg::Fadcr, 0x80u32 << op.aux);
                }
            } else {
                let rm = (cpu.ctrl[C674xCtrlReg::Fadcr.idx()] >> (9 + u32::from(op.aux))) & 3;
                let mut fl = 0u32;
                let r = fp_round_dp_to_sp(f64::from(v2 as i32), rm, &mut fl);
                schedule_gpr_write(cpu, 4, op.dst, r, unit_port);
                schedule_or_ctrl(cpu, 4, C674xCtrlReg::Fadcr, fl << op.aux);
            }
        }
        x if x == C674xOpKind::Intdp as u8 => {
            let r = f64::from(cpu.gpr[usize::from(op.src2 & 63)] as i32).to_bits();
            schedule_write_pair_port(cpu, 4, 5, op.dst, r, unit_port);
        }
        x if x == C674xOpKind::BImm as u8 => schedule_branch(cpu, op.imm),
        x if x == C674xOpKind::BReg as u8 => {
            schedule_branch(cpu, cpu.gpr[usize::from(op.src2 & 63)]);
        }
        x if x == C674xOpKind::Callp as u8 => {
            push_e1!(op.dst, op.addr);
            schedule_branch(cpu, op.imm);
        }
        _ => {}
    }
    cpu.status == C674xStatus::Ok as u8
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn exec_single_op_outline<B: C674xBus + ?Sized>(
    cpu: &mut C674xCpu,
    bus: &mut B,
    op: &C674xOp,
    cold_source: ColdPoolSource,
    e1_reg: &mut [u8; 32],
    e1_val: &mut [u32; 32],
    e1_port: &mut [u16; 32],
    e1_n: &mut usize,
) -> bool {
    exec_single_op(cpu, bus, op, cold_source, e1_reg, e1_val, e1_port, e1_n)
}

/// Executes a slice of pre-decoded operations (e.g., from `step_loop_cycle_slow`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_op_list<B: C674xBus + ?Sized>(
    cpu: &mut C674xCpu,
    bus: &mut B,
    ops: &[C674xOp],
    cold_source: ColdPoolSource,
    e1_reg: &mut [u8; 32],
    e1_val: &mut [u32; 32],
    e1_port: &mut [u16; 32],
    e1_n: &mut usize,
) {
    let mut idx = 0usize;
    while idx < ops.len() {
        let op = &ops[idx];
        if op.op == C674xOpKind::End as u8 {
            break;
        }
        if op.op == C674xOpKind::SkipIfFalse as u8 {
            let cond = u8::from(cpu.gpr[usize::from(op.pred_reg & 63)] != 0) ^ op.pred_inv;
            idx += if cond == 0 { 2 } else { 1 };
            continue;
        }
        if op.pred_reg != 0xff {
            let cond = u8::from(cpu.gpr[usize::from(op.pred_reg & 63)] != 0) ^ op.pred_inv;
            if cond == 0 {
                idx += 1;
                continue;
            }
        }
        if !exec_single_op_outline(cpu, bus, op, cold_source, e1_reg, e1_val, e1_port, e1_n) {
            return;
        }
        idx += 1;
    }
}

/// Executes pre-decoded ops directly out of `cpu.cache.ops[op_start .. op_start + count]`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_cached_op_range<B: C674xBus + ?Sized>(
    cpu: &mut C674xCpu,
    bus: &mut B,
    op_start: usize,
    count: usize,
    e1_reg: &mut [u8; 32],
    e1_val: &mut [u32; 32],
    e1_port: &mut [u16; 32],
    e1_n: &mut usize,
) {
    let mut idx = op_start;
    let end = op_start + count;
    while idx < end {
        let op = cpu.cache.as_ref().expect("cache attached").ops[idx];
        if op.op == C674xOpKind::End as u8 {
            break;
        }
        if op.op == C674xOpKind::SkipIfFalse as u8 {
            let cond = u8::from(cpu.gpr[usize::from(op.pred_reg & 63)] != 0) ^ op.pred_inv;
            idx += if cond == 0 { 2 } else { 1 };
            continue;
        }
        if !exec_single_op(
            cpu,
            bus,
            &op,
            ColdPoolSource::Cache,
            e1_reg,
            e1_val,
            e1_port,
            e1_n,
        ) {
            return;
        }
        idx += 1;
    }
}

/// Executes flattened steady-state `SPLOOP` ops for phase `ph`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_loop_steady_ops<B: C674xBus + ?Sized>(
    cpu: &mut C674xCpu,
    bus: &mut B,
    ph: usize,
    count: usize,
    e1_reg: &mut [u8; 32],
    e1_val: &mut [u32; 32],
    e1_port: &mut [u16; 32],
    e1_n: &mut usize,
) {
    let mut idx = 0usize;
    while idx < count {
        let op = active_tpl(cpu).steady_ops[ph][idx];
        if op.op == C674xOpKind::End as u8 {
            break;
        }
        if op.op == C674xOpKind::SkipIfFalse as u8 {
            let cond = u8::from(cpu.gpr[usize::from(op.pred_reg & 63)] != 0) ^ op.pred_inv;
            idx += if cond == 0 { 2 } else { 1 };
            continue;
        }
        if !exec_single_op_outline(
            cpu,
            bus,
            &op,
            ColdPoolSource::LoopTpl,
            e1_reg,
            e1_val,
            e1_port,
            e1_n,
        ) {
            return;
        }
        idx += 1;
    }
}

// ---- Interrupt Acceptance & Packet Execution ----

/// Accepts maskable interrupt `n` (`4..=15`) at an execute-packet boundary.
pub(crate) fn accept_interrupt<B: C674xBus + ?Sized>(cpu: &mut C674xCpu, bus: &mut B, n: u32) {
    cpu.drain_pipeline(bus);
    cpu.ctrl[C674xCtrlReg::Ifr.idx()] &= !(1u32 << n);
    cpu.ctrl[C674xCtrlReg::Itsr.idx()] = cpu.ctrl[C674xCtrlReg::Tsr.idx()];
    let gie = cpu.ctrl[C674xCtrlReg::Csr.idx()] & 1;
    cpu.ctrl[C674xCtrlReg::Csr.idx()] = (cpu.ctrl[C674xCtrlReg::Csr.idx()] & !3) | (gie << 1);
    cpu.ctrl[C674xCtrlReg::Tsr.idx()] &= !1;
    cpu.ctrl[C674xCtrlReg::Irp.idx()] = cpu.pc;
    cpu.pc = (cpu.ctrl[C674xCtrlReg::Istp.idx()] & 0xffff_fc00) | (n << 5);
    bus.on_irq_accept(cpu, n);
}

/// Checks whether `cpu.pc` matches an installed guarded-PC trap address.
#[inline]
pub(crate) fn check_guard_pc<B: C674xBus + ?Sized>(cpu: &mut C674xCpu, bus: &mut B) -> bool {
    let pc = cpu.pc;
    if cpu.guard_pc_count == 0 || pc < cpu.guard_pc_min || pc > cpu.guard_pc_max {
        return false;
    }
    for i in 0..usize::from(cpu.guard_pc_count) {
        if cpu.guard_pcs[i] == pc {
            bus.on_guard_pc(cpu, pc);
            return true;
        }
    }
    false
}

/// Uncached fallback execute-packet fetch and execution.
#[inline(never)]
pub(crate) fn execute_packet_uncached<B: C674xBus + ?Sized>(
    cpu: &mut C674xCpu,
    bus: &mut B,
) -> C674xStatus {
    let mut pkt = C674xPacket::default();
    if !fetch_packet(cpu, bus, cpu.pc, &mut pkt) {
        return C674xStatus::from_u8(cpu.status);
    }
    cpu.packets_executed += 1;
    for insn in &pkt.insns[..usize::from(pkt.count)] {
        execute_insn(cpu, bus, insn, None, cpu.cycle);
        if cpu.status != C674xStatus::Ok as u8 {
            return C674xStatus::from_u8(cpu.status);
        }
    }
    if pkt.idle_idx >= 0 {
        let idle_ci = pkt.insns[pkt.idle_idx as usize];
        if eval_pred(cpu, idle_ci.pred_reg, idle_ci.pred_inv, None) {
            cpu.drain_pipeline(bus);
            if (cpu.ctrl[C674xCtrlReg::Csr.idx()] & 1) == 0
                || (cpu.ctrl[C674xCtrlReg::Ier.idx()] & 0xfff0) == 0
            {
                cpu.fault_insn(C674xStatus::FaultIdleDeadlock, cpu.pc, idle_ci.raw, cpu.pc);
                return C674xStatus::from_u8(cpu.status);
            }
            cpu.pc = pkt.next_pc;
            cpu.in_idle = 1;
            cpu.status = C674xStatus::Idle as u8;
            return C674xStatus::Idle;
        }
    }
    if pkt.sploop_idx >= 0 {
        let sl = pkt.insns[pkt.sploop_idx as usize];
        if sl.loop_kind == 3 || eval_pred(cpu, sl.pred_reg, sl.pred_inv, None) {
            if !launch_sploop(cpu, bus, &sl, pkt.next_pc) {
                return C674xStatus::from_u8(cpu.status);
            }
            cpu.pc = pkt.next_pc;
            cpu.cycle += 1;
            cpu.active_cycles += 1;
            return C674xStatus::Ok;
        }
    }
    cpu.pc = pkt.next_pc;
    if pkt.span > 1 {
        cpu.nop_remaining = u32::from(pkt.span) - 1;
    }
    cpu.cycle += 1;
    cpu.active_cycles += 1;
    C674xStatus::Ok
}

/// Handles `IDLE` and `SPLOOP*` control descriptors attached to a cached packet.
#[inline(never)]
pub(crate) fn handle_cached_ctrl<B: C674xBus + ?Sized>(
    cpu: &mut C674xCpu,
    bus: &mut B,
    has_ctrl: u8,
    ctrl_ci: C674xInsn,
    next_pc: u32,
    span: u8,
    ctrl_pred_ok: bool,
) -> C674xStatus {
    if (has_ctrl & 1) != 0 && ctrl_pred_ok {
        cpu.drain_pipeline(bus);
        if (cpu.ctrl[C674xCtrlReg::Csr.idx()] & 1) == 0
            || (cpu.ctrl[C674xCtrlReg::Ier.idx()] & 0xfff0) == 0
        {
            cpu.fault_insn(C674xStatus::FaultIdleDeadlock, cpu.pc, ctrl_ci.raw, cpu.pc);
            return C674xStatus::from_u8(cpu.status);
        }
        cpu.pc = next_pc;
        cpu.in_idle = 1;
        cpu.status = C674xStatus::Idle as u8;
        return C674xStatus::Idle;
    }
    if (has_ctrl & 2) != 0 && (ctrl_ci.loop_kind == 3 || ctrl_pred_ok) {
        if !launch_sploop(cpu, bus, &ctrl_ci, next_pc) {
            return C674xStatus::from_u8(cpu.status);
        }
        cpu.pc = next_pc;
        cpu.cycle += 1;
        cpu.active_cycles += 1;
        return C674xStatus::Ok;
    }
    cpu.pc = next_pc;
    if span > 1 {
        cpu.nop_remaining = u32::from(span) - 1;
    }
    cpu.cycle += 1;
    cpu.active_cycles += 1;
    C674xStatus::Ok
}

/// Executes one execute packet at `cpu.pc` (cached fast path or uncached fallback).
#[inline]
pub(crate) fn execute_packet_at_pc<B: C674xBus + ?Sized>(
    cpu: &mut C674xCpu,
    bus: &mut B,
) -> C674xStatus {
    if cpu.watch_pc_hit == 0 && cpu.watch_pc != 0 && cpu.pc == cpu.watch_pc {
        cpu.watch_pc_hit = 1;
        cpu.watch_pc_cycle = cpu.cycle as i64;
    }
    if check_guard_pc(cpu, bus) {
        return C674xStatus::from_u8(cpu.status);
    }

    if cpu.cache.is_some() {
        if let Some(cp) = cache_lookup_or_compile(cpu, bus, cpu.pc) {
            let mut e1_reg = [0u8; 32];
            let mut e1_val = [0u32; 32];
            let mut e1_port = [0u16; 32];
            let mut e1_n = 0usize;

            cpu.packets_executed += 1;
            if cp.count > 0 {
                exec_cached_op_range(
                    cpu,
                    bus,
                    cp.op_start as usize,
                    usize::from(cp.count),
                    &mut e1_reg,
                    &mut e1_val,
                    &mut e1_port,
                    &mut e1_n,
                );
                if cpu.status != C674xStatus::Ok as u8 {
                    return C674xStatus::from_u8(cpu.status);
                }
            }
            if cp.has_ctrl != 0 {
                let cci = cpu.cache.as_ref().expect("cache attached").cold_insns
                    [usize::from(cp.cold_ctrl_idx)];
                let ctrl_pred_ok = eval_pred(cpu, cci.pred_reg, cci.pred_inv, None);
                if e1_n > 0 {
                    commit_e1_writes(cpu, &e1_reg, &e1_val, &e1_port, e1_n);
                    if cpu.status != C674xStatus::Ok as u8 {
                        return C674xStatus::from_u8(cpu.status);
                    }
                }
                return handle_cached_ctrl(
                    cpu,
                    bus,
                    cp.has_ctrl,
                    cci,
                    cp.next_pc,
                    cp.span,
                    ctrl_pred_ok,
                );
            }
            if e1_n > 0 {
                commit_e1_writes(cpu, &e1_reg, &e1_val, &e1_port, e1_n);
                if cpu.status != C674xStatus::Ok as u8 {
                    return C674xStatus::from_u8(cpu.status);
                }
            }
            cpu.pc = cp.next_pc;
            if cp.span > 1 {
                cpu.nop_remaining = u32::from(cp.span) - 1;
            }
            cpu.cycle += 1;
            cpu.active_cycles += 1;
            return C674xStatus::Ok;
        }
        if cpu.status != C674xStatus::Ok as u8 {
            return C674xStatus::from_u8(cpu.status);
        }
    }

    execute_packet_uncached(cpu, bus)
}
