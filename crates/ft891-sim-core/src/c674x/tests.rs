//! Unit tests for the clean-room `#![no_std]` `TMS320C674x` CPU core.
//!
//! Covers core VLIW packet execution, pipeline writebacks, interrupts,
//! `#[repr(C)]` layout/offset verification for `wasm_offset(0..=71)`, and
//! extended ISA semantics (AMR circular addressing, deferred DP hazards,
//! `SPLOOPW`/`SPMASK`, speculative AOT decode, and runtime helpers).

use alloc::boxed::Box;
use core::mem::{offset_of, size_of};

use crate::alloc_byte_array;
use crate::c674x::{
    C674xActiveLoop, C674xBus, C674xCpu, C674xCtrlReg, C674xDecodedPkt, C674xInsn, C674xLoopCycle,
    C674xOp, C674xOpKind, C674xPktCache, C674xSploopTpl, C674xStatus, C674xWbSlot, CTRL_BASE,
    LOOP_STEADY_CAP, SPLOOP_CACHE_CAP, reg_a, reg_b,
};

const L2_BASE: u32 = 0x1180_0000;
const L2_SIZE: usize = 256 * 1024;

struct TestBus {
    l2: Box<[u8; L2_SIZE]>,
    irq_accepts: u32,
    irq_returns: u32,
    last_irq: u32,
    watch_writes: bool,
    block_watch_writes: bool,
    watched_write_count: u32,
    last_watched_addr: u32,
    guard_hits: u32,
    last_guard_pc: u32,
    mmio_last_addr: u32,
    mmio_last_val: u64,
    aot_invalidations: u32,
    aot_l2_checks: u32,
}

impl TestBus {
    fn new() -> Self {
        Self {
            l2: alloc_byte_array(0),
            irq_accepts: 0,
            irq_returns: 0,
            last_irq: 0,
            watch_writes: false,
            block_watch_writes: false,
            watched_write_count: 0,
            last_watched_addr: 0,
            guard_hits: 0,
            last_guard_pc: 0,
            mmio_last_addr: 0,
            mmio_last_val: 0,
            aot_invalidations: 0,
            aot_l2_checks: 0,
        }
    }

    fn put_u32(&mut self, off: u32, val: u32) {
        let o = off as usize;
        self.l2[o..o + 4].copy_from_slice(&val.to_le_bytes());
    }

    fn put_u16(&mut self, off: u32, val: u16) {
        let o = off as usize;
        self.l2[o..o + 2].copy_from_slice(&val.to_le_bytes());
    }
}

impl C674xBus for TestBus {
    fn l2_ram(&self) -> &[u8] {
        self.l2.as_slice()
    }

    fn l2_ram_mut(&mut self) -> &mut [u8] {
        self.l2.as_mut_slice()
    }

    fn l2_base(&self) -> u32 {
        L2_BASE
    }

    fn mmio_read(&mut self, _cpu: &mut C674xCpu, addr: u32, _size: u32) -> u64 {
        self.mmio_last_addr = addr;
        self.mmio_last_val
    }

    fn mmio_write(&mut self, _cpu: &mut C674xCpu, addr: u32, _size: u32, val: u64) {
        self.mmio_last_addr = addr;
        self.mmio_last_val = val;
    }

    fn has_on_l2_write(&self) -> bool {
        self.watch_writes
    }

    fn on_l2_write(&mut self, cpu: &mut C674xCpu, addr: u32, _size: u32, _val: u64) {
        self.watched_write_count += 1;
        self.last_watched_addr = addr;
        if self.block_watch_writes {
            cpu.set_fault(C674xStatus::FaultFlashWrite, addr);
        }
    }

    fn on_irq_accept(&mut self, _cpu: &mut C674xCpu, irq_num: u32) {
        self.irq_accepts += 1;
        self.last_irq = irq_num;
    }

    fn on_irq_return(&mut self, _cpu: &mut C674xCpu) {
        self.irq_returns += 1;
    }

    fn on_guard_pc(&mut self, cpu: &mut C674xCpu, pc: u32) {
        self.guard_hits += 1;
        self.last_guard_pc = pc;
        cpu.set_fault(C674xStatus::FaultFlashWrite, pc);
    }

    fn aot_invalidate(&mut self, _cpu: &mut C674xCpu) {
        self.aot_invalidations += 1;
    }

    fn aot_check_l2_write(&mut self, _cpu: &mut C674xCpu, _off: u32, _size: u32) {
        self.aot_l2_checks += 1;
    }
}

fn new_cpu_and_bus(cached: bool) -> (C674xCpu, TestBus) {
    let bus = TestBus::new();
    let mut cpu = C674xCpu::new(L2_BASE);
    if cached {
        cpu.attach_cache(C674xPktCache::new_boxed());
    }
    (cpu, bus)
}

// ---- Minimal C674x 32-bit Instruction Encoders ----

fn enc_nop(count: u32, p: bool) -> u32 {
    (((count - 1) & 0xf) << 13) | u32::from(p)
}

fn enc_idle() -> u32 {
    0x0001_e000
}

fn enc_dint() -> u32 {
    0x1000_4000
}

fn enc_rint() -> u32 {
    0x1000_6000
}

fn enc_mvk_s(imm16: i16, dst: u32, side: u32, p: bool) -> u32 {
    ((dst & 31) << 23) | (u32::from(imm16 as u16) << 7) | 0x28 | ((side & 1) << 1) | u32::from(p)
}

fn enc_mvkh_s(hi16: u16, dst: u32, side: u32, p: bool) -> u32 {
    ((dst & 31) << 23) | (u32::from(hi16) << 7) | 0x68 | ((side & 1) << 1) | u32::from(p)
}

fn enc_add_l_rr(src1: u32, src2: u32, dst: u32, side: u32, x: u32, p: bool) -> u32 {
    ((dst & 31) << 23)
        | ((src2 & 31) << 18)
        | ((src1 & 31) << 13)
        | ((x & 1) << 12)
        | 0x0078
        | ((side & 1) << 1)
        | u32::from(p)
}

fn enc_mv_l(src2: u32, dst: u32, side: u32, x: u32, p: bool) -> u32 {
    ((dst & 31) << 23)
        | ((src2 & 31) << 18)
        | ((x & 1) << 12)
        | 0x0058
        | ((side & 1) << 1)
        | u32::from(p)
}

fn enc_mpy_m(src1: u32, src2: u32, dst: u32, side: u32, x: u32, p: bool) -> u32 {
    ((dst & 31) << 23)
        | ((src2 & 31) << 18)
        | ((src1 & 31) << 13)
        | ((x & 1) << 12)
        | 0x0c80
        | ((side & 1) << 1)
        | u32::from(p)
}

fn enc_mpy32_m(src1: u32, src2: u32, dst: u32, side: u32, x: u32, p: bool) -> u32 {
    ((dst & 31) << 23)
        | ((src2 & 31) << 18)
        | ((src1 & 31) << 13)
        | ((x & 1) << 12)
        | 0x0800
        | ((side & 1) << 1)
        | u32::from(p)
}

fn enc_stw_d(src: u32, base: u32, ucst5: u32, y: u32, s: u32, p: bool) -> u32 {
    ((src & 31) << 23)
        | ((base & 31) << 18)
        | ((ucst5 & 31) << 13)
        | (1 << 9)
        | ((y & 1) << 7)
        | 0x74
        | ((s & 1) << 1)
        | u32::from(p)
}

fn enc_ldw_d(base: u32, ucst5: u32, dst: u32, y: u32, s: u32, p: bool) -> u32 {
    ((dst & 31) << 23)
        | ((base & 31) << 18)
        | ((ucst5 & 31) << 13)
        | (1 << 9)
        | ((y & 1) << 7)
        | 0x64
        | ((s & 1) << 1)
        | u32::from(p)
}

fn enc_mvc_to_ctrl(src2_b: u32, crf_dst: u32, crhi: u32, p: bool) -> u32 {
    ((crf_dst & 31) << 23) | ((src2_b & 31) << 18) | ((crhi & 31) << 13) | 0x03a2 | u32::from(p)
}

fn enc_mvc_from_ctrl(crf_src: u32, crhi: u32, dst_b: u32, p: bool) -> u32 {
    ((dst_b & 31) << 23) | ((crf_src & 31) << 18) | ((crhi & 31) << 13) | 0x03e2 | u32::from(p)
}

fn enc_b_irp(p: bool) -> u32 {
    0x0018_00e2 | u32::from(p)
}

fn enc_sploop(ii: u32, p: bool) -> u32 {
    (((ii - 1) & 31) << 23) | 0x0003_8000 | u32::from(p)
}

fn enc_sploopw(ii: u32, creg: u32, z: u32, p: bool) -> u32 {
    ((creg & 7) << 29) | ((z & 1) << 28) | (((ii - 1) & 31) << 23) | 0x0003_e000 | u32::from(p)
}

fn enc_spkernel(kfstg: u32, p: bool) -> u32 {
    ((kfstg & 63) << 22) | 0x0003_4000 | u32::from(p)
}

fn enc_spmask(mask8: u32, p: bool) -> u32 {
    ((mask8 & 0xff) << 18) | 0x0003_0000 | u32::from(p)
}

fn enc_fp_op(op10: u32, src1: u32, src2: u32, dst: u32, side: u32, x: u32, p: bool) -> u32 {
    ((dst & 31) << 23)
        | ((src2 & 31) << 18)
        | ((src1 & 31) << 13)
        | ((x & 1) << 12)
        | op10
        | ((side & 1) << 1)
        | u32::from(p)
}

// ---- Test 1: Parallel VLIW Packet Semantics & E1..E5 Pipeline Latencies ----
#[test]
fn test_vliw_and_latencies() {
    let (mut cpu, mut bus) = new_cpu_and_bus(true);
    let mut pc = 0u32;

    // Parallel A0 <-> A1 swap using .L1 (A0->A1) || .S1 (A1->A0)
    bus.put_u32(pc, enc_mv_l(0, 1, 0, 0, true));
    pc += 4;
    bus.put_u32(pc, (1 << 18) | 0x01a0); // MV.S1 A1, A0
    pc += 4;
    // MPY A0, A1, A2 (latency 2)
    bus.put_u32(pc, enc_mpy_m(0, 1, 2, 0, 0, false));
    pc += 4;
    // MPY32 A0, A1, A3 (latency 4)
    bus.put_u32(pc, enc_mpy32_m(0, 1, 3, 0, 0, false));
    pc += 4;
    // STW A0, *+B4[0]; LDW *+B4[0], A5 (latency 5)
    bus.put_u32(pc, enc_stw_d(0, 4, 0, 1, 0, false));
    pc += 4;
    bus.put_u32(pc, enc_ldw_d(4, 0, 5, 1, 0, false));
    pc += 4;
    // MVK + MVKH builds 0x12345678 in A6
    bus.put_u32(pc, enc_mvk_s(0x5678, 6, 0, false));
    pc += 4;
    bus.put_u32(pc, enc_mvkh_s(0x1234, 6, 0, false));
    pc += 4;
    // NOP 6
    bus.put_u32(pc, enc_nop(6, false));

    cpu.cache_invalidate();
    cpu.pc = L2_BASE;
    cpu.gpr[usize::from(reg_a(0))] = 7;
    cpu.gpr[usize::from(reg_a(1))] = 11;
    cpu.gpr[usize::from(reg_b(4))] = L2_BASE + 0x1000;

    // Cycle 0: parallel swap
    assert_eq!(cpu.step_cycle(&mut bus), C674xStatus::Ok);
    cpu.commit_writebacks();
    assert_eq!(cpu.gpr[usize::from(reg_a(0))], 11);
    assert_eq!(cpu.gpr[usize::from(reg_a(1))], 7);

    // Cycle 1: MPY A0, A1, A2 (latency 2 -> commits on cycle 3)
    assert_eq!(cpu.step_cycle(&mut bus), C674xStatus::Ok);
    assert_eq!(cpu.gpr[usize::from(reg_a(2))], 0);

    // Cycle 2: MPY32 A0, A1, A3 (latency 4 -> commits on cycle 6)
    assert_eq!(cpu.step_cycle(&mut bus), C674xStatus::Ok);
    assert_eq!(cpu.gpr[usize::from(reg_a(2))], 0);

    // Cycle 3: STW; at start of cycle 3 MPY commits
    assert_eq!(cpu.step_cycle(&mut bus), C674xStatus::Ok);
    assert_eq!(cpu.gpr[usize::from(reg_a(2))], 77);
    assert_eq!(cpu.gpr[usize::from(reg_a(3))], 0);

    // Cycle 4: LDW *+B4[0], A5 (latency 5 -> commits on cycle 9)
    assert_eq!(cpu.step_cycle(&mut bus), C674xStatus::Ok);
    assert_eq!(cpu.gpr[usize::from(reg_a(5))], 0);

    // Run cycles 5..14 via batch run_cycles (exercises O(1) NOP skip stopping for wb)
    assert_eq!(cpu.run_cycles(&mut bus, 14), C674xStatus::Ok);
    assert_eq!(cpu.gpr[usize::from(reg_a(3))], 77);
    assert_eq!(cpu.gpr[usize::from(reg_a(5))], 11);
    assert_eq!(cpu.gpr[usize::from(reg_a(6))], 0x1234_5678);
}

// ---- Test 2: Compact 16-bit Fetch Packet (CPKT) Expansion & Execution ----
#[test]
fn test_compact_16bit_packet() {
    let (mut cpu, mut bus) = new_cpu_and_bus(true);
    let hw_push_a4 = (4u16 << 7) | 0x0077;
    let hw_pop_a5 = (1u16 << 14) | (5u16 << 7) | 0x0077;
    let hw_add3 = (3u16 << 13) | (1u16 << 10) | (4u16 << 7) | (6u16 << 4);
    let hw_nop6 = (5u16 << 13) | 0x0c6e;

    bus.put_u16(0x00, hw_push_a4);
    bus.put_u16(0x02, hw_pop_a5);
    bus.put_u16(0x04, hw_add3);
    bus.put_u16(0x06, hw_nop6);
    bus.put_u32(0x1c, 0xe060_0000);

    cpu.cache_invalidate();
    cpu.pc = L2_BASE;
    cpu.gpr[usize::from(reg_a(4))] = 0x1234_5678;
    cpu.gpr[usize::from(reg_b(15))] = L2_BASE + 0x2000;

    assert_eq!(cpu.run_cycles(&mut bus, 10), C674xStatus::Ok);
    assert_eq!(cpu.gpr[usize::from(reg_a(5))], 0x1234_5678);
    assert_eq!(cpu.gpr[usize::from(reg_a(6))], 0x1234_567b);
    assert_eq!(cpu.gpr[usize::from(reg_b(15))], L2_BASE + 0x2000);
}

// ---- Test 3: SPLOOP + SPKERNEL + MVC -> ILC 4-Cycle Pipeline ----
#[test]
fn test_sploop() {
    let (mut cpu, mut bus) = new_cpu_and_bus(true);
    let mut pc = 0u32;

    bus.put_u32(pc, enc_mvk_s(10, 0, 1, false));
    pc += 4;
    bus.put_u32(pc, enc_mvc_to_ctrl(0, 13, 0, false));
    pc += 4;
    bus.put_u32(pc, enc_nop(3, false));
    pc += 4;
    bus.put_u32(pc, enc_sploop(1, false));
    pc += 4;
    bus.put_u32(pc, enc_add_l_rr(1, 2, 2, 0, 0, true));
    pc += 4;
    bus.put_u32(pc, enc_spkernel(0, false));
    pc += 4;
    bus.put_u32(pc, enc_nop(2, false));

    cpu.cache_invalidate();
    cpu.pc = L2_BASE;
    cpu.gpr[usize::from(reg_a(1))] = 5;
    cpu.gpr[usize::from(reg_a(2))] = 0;

    assert_eq!(cpu.run_cycles(&mut bus, 25), C674xStatus::Ok);
    assert_eq!(cpu.gpr[usize::from(reg_a(2))], 50);
    assert_eq!(cpu.loop_state.active, 0);
    assert_eq!(cpu.loop_state.tpl_ptr, 0);

    // False-predicated [A1] SPLOOP 1 with A1 == 0 must NOT launch or decrement ILC
    {
        let (mut cpu_p, mut bus_p) = new_cpu_and_bus(true);
        let mut p = 0u32;
        bus_p.put_u32(p, enc_sploop(1, false) | (4 << 29));
        p += 4;
        bus_p.put_u32(p, enc_add_l_rr(3, 2, 2, 0, 0, true));
        p += 4;
        bus_p.put_u32(p, enc_spkernel(0, false));
        p += 4;
        bus_p.put_u32(p, enc_nop(2, false));
        cpu_p.cache_invalidate();
        cpu_p.pc = L2_BASE;
        cpu_p.gpr[usize::from(reg_a(1))] = 0;
        cpu_p.gpr[usize::from(reg_a(3))] = 5;
        cpu_p.gpr[usize::from(reg_a(2))] = 10;
        cpu_p.ctrl[C674xCtrlReg::Ilc.idx()] = 7;
        cpu_p.pipe_ilc = 7;
        assert_eq!(cpu_p.run_cycles(&mut bus_p, 6), C674xStatus::Ok);
        assert_eq!(cpu_p.gpr[usize::from(reg_a(2))], 15);
        assert_eq!(cpu_p.ctrl[C674xCtrlReg::Ilc.idx()], 7);
        assert_eq!(cpu_p.loop_state.active, 0);
    }

    // Parallel packet [A1] SPLOOP 1 || MVK 1, A1 starting with A1 == 0 must skip launch
    // in BOTH cached and uncached execution!
    for use_cache in [false, true] {
        let (mut cpu_p, mut bus_p) = new_cpu_and_bus(use_cache);
        let mut p = 0u32;
        bus_p.put_u32(p, enc_sploop(1, true) | (4 << 29));
        p += 4;
        bus_p.put_u32(p, enc_mvk_s(1, 1, 0, false));
        p += 4;
        bus_p.put_u32(p, enc_add_l_rr(3, 2, 2, 0, 0, true));
        p += 4;
        bus_p.put_u32(p, enc_spkernel(0, false));
        p += 4;
        bus_p.put_u32(p, enc_nop(2, false));
        cpu_p.cache_invalidate();
        cpu_p.pc = L2_BASE;
        cpu_p.gpr[usize::from(reg_a(1))] = 0;
        cpu_p.gpr[usize::from(reg_a(3))] = 5;
        cpu_p.gpr[usize::from(reg_a(2))] = 10;
        cpu_p.ctrl[C674xCtrlReg::Ilc.idx()] = 7;
        cpu_p.pipe_ilc = 7;
        assert_eq!(cpu_p.run_cycles(&mut bus_p, 6), C674xStatus::Ok);
        assert_eq!(cpu_p.gpr[usize::from(reg_a(1))], 1);
        assert_eq!(cpu_p.gpr[usize::from(reg_a(2))], 15);
        assert_eq!(cpu_p.ctrl[C674xCtrlReg::Ilc.idx()], 7);
        assert_eq!(cpu_p.loop_state.active, 0);
    }
}

// ---- Test 4: IEEE-754 SP & DP Floating-Point Operations & Latencies ----
#[test]
#[allow(clippy::too_many_lines)]
fn test_floating_point() {
    let (mut cpu, mut bus) = new_cpu_and_bus(true);
    let mut pc = 0u32;

    bus.put_u32(pc, enc_fp_op(0x0218, 0, 1, 2, 0, 0, false));
    pc += 4;
    bus.put_u32(pc, enc_fp_op(0x0238, 1, 0, 3, 0, 0, false));
    pc += 4;
    bus.put_u32(pc, enc_fp_op(0x0e00, 0, 1, 4, 0, 0, false));
    pc += 4;
    bus.put_u32(pc, enc_fp_op(0x00a0, 0, 0, 6, 0, 0, false));
    pc += 4;
    bus.put_u32(pc, enc_fp_op(0x0738, 0, 10, 8, 0, 0, false));
    pc += 4;
    bus.put_u32(pc, enc_nop(5, false));
    pc += 4;
    bus.put_u32(pc, enc_fp_op(0x0318, 6, 8, 12, 0, 0, false));
    pc += 4;
    bus.put_u32(pc, enc_fp_op(0x0700, 6, 8, 14, 0, 0, false));
    pc += 4;
    bus.put_u32(pc, enc_nop(9, false));
    pc += 4;
    bus.put_u32(pc, enc_fp_op(0x0138, 0, 12, 16, 0, 0, false));
    pc += 4;
    bus.put_u32(pc, enc_fp_op(0x0158, 0, 2, 17, 0, 0, false));
    pc += 4;
    bus.put_u32(pc, enc_nop(6, false));

    cpu.cache_invalidate();
    cpu.pc = L2_BASE;
    cpu.gpr[usize::from(reg_a(0))] = 1.5f32.to_bits();
    cpu.gpr[usize::from(reg_a(1))] = 2.25f32.to_bits();
    cpu.gpr[usize::from(reg_a(10))] = (-42i32) as u32;

    assert_eq!(cpu.run_cycles(&mut bus, 40), C674xStatus::Ok);
    assert_eq!(cpu.gpr[usize::from(reg_a(2))], 3.75f32.to_bits());
    assert_eq!(cpu.gpr[usize::from(reg_a(3))], 0.75f32.to_bits());
    assert_eq!(cpu.gpr[usize::from(reg_a(4))], 3.375f32.to_bits());
    let a76 = (u64::from(cpu.gpr[usize::from(reg_a(7))]) << 32)
        | u64::from(cpu.gpr[usize::from(reg_a(6))]);
    let a98 = (u64::from(cpu.gpr[usize::from(reg_a(9))]) << 32)
        | u64::from(cpu.gpr[usize::from(reg_a(8))]);
    let a1312 = (u64::from(cpu.gpr[usize::from(reg_a(13))]) << 32)
        | u64::from(cpu.gpr[usize::from(reg_a(12))]);
    let a1514 = (u64::from(cpu.gpr[usize::from(reg_a(15))]) << 32)
        | u64::from(cpu.gpr[usize::from(reg_a(14))]);
    assert_eq!(a76, 1.5f64.to_bits());
    assert_eq!(a98, (-42.0f64).to_bits());
    assert_eq!(a1312, (-40.5f64).to_bits());
    assert_eq!(a1514, (-63.0f64).to_bits());
    assert_eq!(cpu.gpr[usize::from(reg_a(16))], (-40.5f32).to_bits());
    assert_eq!(cpu.gpr[usize::from(reg_a(17))], 4);

    // Cached fast paths must preserve INEXACT status flags identically to uncached
    let mut fadcr_add = [0u32; 2];
    let mut fadcr_sub = [0u32; 2];
    let mut fmcr_mpy = [0u32; 2];
    let mut fadcr_dpsp = [0u32; 2];
    let mut fadcr_intsp = [0u32; 2];
    for (i, use_cache) in [false, true].into_iter().enumerate() {
        let (mut cpu_fp, mut bus_fp) = new_cpu_and_bus(use_cache);
        bus_fp.put_u32(0x00, enc_fp_op(0x0218, 0, 1, 2, 0, 0, false));
        bus_fp.put_u32(0x04, enc_nop(5, false));
        cpu_fp.cache_invalidate();
        cpu_fp.pc = L2_BASE;
        cpu_fp.gpr[usize::from(reg_a(0))] = 0x3f80_0000;
        cpu_fp.gpr[usize::from(reg_a(1))] = 0x3380_0000;
        assert_eq!(cpu_fp.run_cycles(&mut bus_fp, 6), C674xStatus::Ok);
        assert_eq!(cpu_fp.gpr[usize::from(reg_a(2))], 0x3f80_0000);
        fadcr_add[i] = cpu_fp.ctrl[C674xCtrlReg::Fadcr.idx()];

        cpu_fp.ctrl[C674xCtrlReg::Fadcr.idx()] = 0;
        bus_fp.put_u32(0x00, enc_fp_op(0x0238, 0, 1, 2, 0, 0, false));
        cpu_fp.cache_invalidate();
        cpu_fp.pc = L2_BASE;
        cpu_fp.gpr[usize::from(reg_a(1))] = 0x3300_0000;
        let next = cpu_fp.cycle + 6;
        assert_eq!(cpu_fp.run_cycles(&mut bus_fp, next), C674xStatus::Ok);
        fadcr_sub[i] = cpu_fp.ctrl[C674xCtrlReg::Fadcr.idx()];

        cpu_fp.ctrl[C674xCtrlReg::Fmcr.idx()] = 0;
        bus_fp.put_u32(0x00, enc_fp_op(0x0e00, 0, 1, 2, 0, 0, false));
        cpu_fp.cache_invalidate();
        cpu_fp.pc = L2_BASE;
        cpu_fp.gpr[usize::from(reg_a(0))] = 0x3f80_0001;
        cpu_fp.gpr[usize::from(reg_a(1))] = 0x3f80_0001;
        let next = cpu_fp.cycle + 6;
        assert_eq!(cpu_fp.run_cycles(&mut bus_fp, next), C674xStatus::Ok);
        fmcr_mpy[i] = cpu_fp.ctrl[C674xCtrlReg::Fmcr.idx()];

        cpu_fp.ctrl[C674xCtrlReg::Fadcr.idx()] = 0;
        bus_fp.put_u32(0x00, enc_fp_op(0x0138, 0, 6, 2, 0, 0, false));
        cpu_fp.cache_invalidate();
        cpu_fp.pc = L2_BASE;
        cpu_fp.gpr[usize::from(reg_a(6))] = 0x0000_0001;
        cpu_fp.gpr[usize::from(reg_a(7))] = 0x3ff0_0000;
        let next = cpu_fp.cycle + 6;
        assert_eq!(cpu_fp.run_cycles(&mut bus_fp, next), C674xStatus::Ok);
        fadcr_dpsp[i] = cpu_fp.ctrl[C674xCtrlReg::Fadcr.idx()];

        cpu_fp.ctrl[C674xCtrlReg::Fadcr.idx()] = 0;
        bus_fp.put_u32(0x00, enc_fp_op(0x0958, 0, 0, 2, 0, 0, false));
        cpu_fp.cache_invalidate();
        cpu_fp.pc = L2_BASE;
        cpu_fp.gpr[usize::from(reg_a(0))] = 0x0100_0001;
        let next = cpu_fp.cycle + 6;
        assert_eq!(cpu_fp.run_cycles(&mut bus_fp, next), C674xStatus::Ok);
        fadcr_intsp[i] = cpu_fp.ctrl[C674xCtrlReg::Fadcr.idx()];
    }
    assert_eq!(fadcr_add, [0x80, 0x80]);
    assert_eq!(fadcr_sub, [0x80, 0x80]);
    assert_eq!(fmcr_mpy, [0x80, 0x80]);
    assert_eq!(fadcr_dpsp, [0x80, 0x80]);
    assert_eq!(fadcr_intsp, [0x80, 0x80]);

    // Reverse SUBSP.S (0x0eb8) must preserve original src1/src2 NaN FADCR flags
    let mut fadcr_rev = [0u32; 2];
    for (i, use_cache) in [false, true].into_iter().enumerate() {
        let (mut cpu_rev, mut bus_rev) = new_cpu_and_bus(use_cache);
        bus_rev.put_u32(0x00, enc_fp_op(0x0eb8, 0, 1, 2, 0, 0, false));
        bus_rev.put_u32(0x04, enc_nop(5, false));
        cpu_rev.cache_invalidate();
        cpu_rev.pc = L2_BASE;
        cpu_rev.gpr[usize::from(reg_a(0))] = 0x7fc0_0000;
        cpu_rev.gpr[usize::from(reg_a(1))] = 0x3f80_0000;
        assert_eq!(cpu_rev.run_cycles(&mut bus_rev, 6), C674xStatus::Ok);
        fadcr_rev[i] = cpu_rev.ctrl[C674xCtrlReg::Fadcr.idx()];
    }
    assert_eq!(fadcr_rev, [0x1, 0x1]);

    // Directed rounding mode (+inf) on finite DP ADDDP and MPYDP
    {
        let (mut cpu_dp, mut bus_dp) = new_cpu_and_bus(true);
        bus_dp.put_u32(0x00, enc_fp_op(0x0318, 6, 8, 12, 0, 0, false));
        bus_dp.put_u32(0x04, enc_nop(8, false));
        cpu_dp.cache_invalidate();
        cpu_dp.pc = L2_BASE;
        cpu_dp.ctrl[C674xCtrlReg::Fadcr.idx()] = 2 << 9;
        cpu_dp.gpr[usize::from(reg_a(6))] = 0x0000_0000;
        cpu_dp.gpr[usize::from(reg_a(7))] = 0x3ff0_0000;
        cpu_dp.gpr[usize::from(reg_a(8))] = 0x0000_0000;
        cpu_dp.gpr[usize::from(reg_a(9))] = 0x3ca0_0000;
        assert_eq!(cpu_dp.run_cycles(&mut bus_dp, 10), C674xStatus::Ok);
        let r_add = (u64::from(cpu_dp.gpr[usize::from(reg_a(13))]) << 32)
            | u64::from(cpu_dp.gpr[usize::from(reg_a(12))]);
        assert_eq!(r_add, 0x3ff0_0000_0000_0001);
        assert_eq!(cpu_dp.ctrl[C674xCtrlReg::Fadcr.idx()] & 0x80, 0x80);

        bus_dp.put_u32(0x00, enc_fp_op(0x0700, 6, 8, 14, 0, 0, false));
        bus_dp.put_u32(0x04, enc_nop(10, false));
        cpu_dp.cache_invalidate();
        cpu_dp.pc = L2_BASE;
        cpu_dp.ctrl[C674xCtrlReg::Fmcr.idx()] = 2 << 9;
        cpu_dp.gpr[usize::from(reg_a(6))] = 0x0000_0001;
        cpu_dp.gpr[usize::from(reg_a(7))] = 0x3ff0_0000;
        cpu_dp.gpr[usize::from(reg_a(8))] = 0x0000_0001;
        cpu_dp.gpr[usize::from(reg_a(9))] = 0x3ff0_0000;
        let next = cpu_dp.cycle + 12;
        assert_eq!(cpu_dp.run_cycles(&mut bus_dp, next), C674xStatus::Ok);
        let r_mpy = (u64::from(cpu_dp.gpr[usize::from(reg_a(15))]) << 32)
            | u64::from(cpu_dp.gpr[usize::from(reg_a(14))]);
        assert_eq!(r_mpy, 0x3ff0_0000_0000_0003);
        assert_eq!(cpu_dp.ctrl[C674xCtrlReg::Fmcr.idx()] & 0x80, 0x80);
    }
}

// ---- Test 5: DINT / RINT & CSR.GIE <-> TSR.GIE Mirroring ----
#[test]
fn test_dint_rint_and_gie_mirror() {
    let (mut cpu, mut bus) = new_cpu_and_bus(true);
    let mut pc = 0u32;

    bus.put_u32(pc, enc_mvk_s(1, 0, 1, false));
    pc += 4;
    bus.put_u32(pc, enc_mvc_to_ctrl(0, 1, 0, false));
    pc += 4;
    bus.put_u32(pc, enc_mvc_from_ctrl(26, 0, 1, false));
    pc += 4;
    bus.put_u32(pc, enc_dint());
    pc += 4;
    bus.put_u32(pc, enc_mvc_from_ctrl(1, 0, 2, false));
    pc += 4;
    bus.put_u32(pc, enc_mvc_from_ctrl(26, 0, 3, false));
    pc += 4;
    bus.put_u32(pc, enc_rint());
    pc += 4;
    bus.put_u32(pc, enc_mvc_from_ctrl(1, 0, 4, false));
    pc += 4;
    bus.put_u32(pc, enc_mvc_from_ctrl(26, 0, 5, false));
    pc += 4;
    bus.put_u32(pc, enc_nop(2, false));

    cpu.cache_invalidate();
    cpu.pc = L2_BASE;

    assert_eq!(cpu.run_cycles(&mut bus, 15), C674xStatus::Ok);
    assert_eq!(cpu.gpr[usize::from(reg_b(1))] & 1, 1);
    assert_eq!(cpu.gpr[usize::from(reg_b(2))] & 1, 0);
    assert_eq!(cpu.gpr[usize::from(reg_b(3))] & 3, 2);
    assert_eq!(cpu.gpr[usize::from(reg_b(4))] & 1, 1);
    assert_eq!(cpu.gpr[usize::from(reg_b(5))] & 1, 1);
    assert_eq!(cpu.gie_enabled_cycle, 2);
}

// ---- Test 6: Interrupt Delivery (INT5) & B.S2 IRP Return ----
#[test]
fn test_interrupt_and_b_irp() {
    let (mut cpu, mut bus) = new_cpu_and_bus(true);

    bus.put_u32(0x400, enc_nop(1, false));
    bus.put_u32(0x404, enc_mvk_s(99, 1, 0, false));
    bus.put_u32(0x408, enc_nop(2, false));

    bus.put_u32(0x0a0, enc_mvk_s(42, 0, 0, false));
    bus.put_u32(0x0a4, enc_b_irp(false));
    bus.put_u32(0x0a8, enc_nop(5, false));

    cpu.cache_invalidate();
    cpu.pc = L2_BASE + 0x400;
    cpu.ctrl[C674xCtrlReg::Istp.idx()] = L2_BASE;
    cpu.ctrl[C674xCtrlReg::Ier.idx()] = 1 | (1 << 5);
    cpu.write_reg32(CTRL_BASE + C674xCtrlReg::Csr as u8, 0x101, 0xffff_ffff);
    cpu.irq(5);

    assert_eq!(cpu.run_cycles(&mut bus, 15), C674xStatus::Ok);
    assert_eq!(cpu.gpr[usize::from(reg_a(0))], 42);
    assert_eq!(cpu.gpr[usize::from(reg_a(1))], 99);
    assert_eq!(cpu.ctrl[C674xCtrlReg::Csr.idx()] & 1, 1);
    assert_eq!(cpu.ctrl[C674xCtrlReg::Tsr.idx()] & 1, 1);
    assert_eq!(bus.irq_accepts, 1);
    assert_eq!(bus.last_irq, 5);
    assert_eq!(bus.irq_returns, 1);
}

// ---- Test 7: IDLE Deadlock Fault & Wakeup ----
#[test]
fn test_idle_deadlock_and_wakeup() {
    // IDLE with GIE == 0 must fail closed with FaultIdleDeadlock
    {
        let (mut cpu, mut bus) = new_cpu_and_bus(true);
        bus.put_u32(0x00, enc_idle());
        cpu.cache_invalidate();
        cpu.pc = L2_BASE;
        cpu.ctrl[C674xCtrlReg::Ier.idx()] = 1 | (1 << 4);
        assert_eq!(cpu.step_cycle(&mut bus), C674xStatus::FaultIdleDeadlock);
    }

    // IDLE with GIE == 1 halts cleanly, counts idle_cycles, and wakes on c674x_irq
    {
        let (mut cpu, mut bus) = new_cpu_and_bus(true);
        bus.put_u32(0x400, enc_idle());
        bus.put_u32(0x404, enc_mvk_s(77, 1, 0, false));
        bus.put_u32(0x408, enc_nop(2, false));
        bus.put_u32(0x080, enc_b_irp(false));
        bus.put_u32(0x084, enc_nop(5, false));
        cpu.cache_invalidate();
        cpu.pc = L2_BASE + 0x400;
        cpu.ctrl[C674xCtrlReg::Istp.idx()] = L2_BASE;
        cpu.ctrl[C674xCtrlReg::Ier.idx()] = 1 | (1 << 4);
        cpu.write_reg32(C674xCtrlReg::Csr.slot(), 0x101, 0xffff_ffff);

        assert_eq!(cpu.step_cycle(&mut bus), C674xStatus::Idle);
        assert_eq!(cpu.in_idle, 1);
        assert_eq!(cpu.step_cycle(&mut bus), C674xStatus::Idle);
        assert_eq!(cpu.idle_cycles, 1);

        cpu.irq(4);
        assert_eq!(cpu.in_idle, 0);
        let limit = cpu.cycle + 12;
        assert_eq!(cpu.run_cycles(&mut bus, limit), C674xStatus::Ok);
        assert_eq!(cpu.gpr[usize::from(reg_a(1))], 77);
        assert_eq!(bus.irq_accepts, 1);
        assert_eq!(bus.irq_returns, 1);
    }
}

// ---- Test 10: Fail-Closed Unimplemented Opcode & Cache Invalidation on SMC ----
#[test]
fn test_unimpl_and_cache_invalidation() {
    // 10a: Unimplemented opcode faults with FaultUnimpl + exact PC & raw word
    {
        let (mut cpu, mut bus) = new_cpu_and_bus(true);
        let bad_word = 0x0000_0f38u32;
        bus.put_u32(0x00, bad_word);
        cpu.cache_invalidate();
        cpu.pc = L2_BASE;
        assert_eq!(cpu.run_cycles(&mut bus, 5), C674xStatus::FaultUnimpl);
        assert_eq!(cpu.fault_pc, L2_BASE);
        assert_eq!(cpu.fault_opcode, bad_word);
    }

    // 10b: Self-modifying code in L2 RAM invalidates the halfword-indexed packet cache
    {
        let (mut cpu, mut bus) = new_cpu_and_bus(true);
        bus.put_u32(0x00, enc_mvk_s(1, 4, 0, false));
        bus.put_u32(0x04, enc_stw_d(5, 4, 0, 1, 0, false));
        bus.put_u32(0x08, enc_nop(1, false));

        cpu.cache_invalidate();
        cpu.pc = L2_BASE;
        cpu.gpr[usize::from(reg_a(5))] = enc_mvk_s(2, 4, 0, false);
        cpu.gpr[usize::from(reg_b(4))] = L2_BASE;

        assert_eq!(cpu.run_cycles(&mut bus, 2), C674xStatus::Ok);
        assert_eq!(cpu.gpr[usize::from(reg_a(4))], 1);
        assert_eq!(cpu.cache.as_ref().expect("cache").pkt_count, 0);

        cpu.pc = L2_BASE;
        assert_eq!(cpu.run_cycles(&mut bus, 3), C674xStatus::Ok);
        assert_eq!(cpu.gpr[usize::from(reg_a(4))], 2);
    }
}

// ---- Test: Guarded PCs & L2 Write Watchpoints ----
#[test]
fn test_guard_pcs_and_l2_write_watch() {
    let (mut cpu, mut bus) = new_cpu_and_bus(true);
    let guard_addr = L2_BASE + 0x500;
    bus.put_u32(0x500, enc_nop(1, false));
    cpu.set_guard_pcs(&[guard_addr]);
    cpu.pc = guard_addr;
    assert_eq!(cpu.run_cycles(&mut bus, 5), C674xStatus::FaultFlashWrite);
    assert_eq!(bus.guard_hits, 1);
    assert_eq!(bus.last_guard_pc, guard_addr);

    // L2 write watch blocking store without mutating L2
    let (mut cpu2, mut bus2) = new_cpu_and_bus(true);
    bus2.watch_writes = true;
    bus2.block_watch_writes = true;
    bus2.put_u32(0x00, enc_stw_d(5, 4, 0, 1, 0, false));
    bus2.put_u32(0x04, enc_nop(1, false));
    bus2.put_u32(0x3000, 0x1122_3344);
    cpu2.bus_watch_write_lo = L2_BASE + 0x3000;
    cpu2.bus_watch_write_hi = L2_BASE + 0x3020;
    cpu2.gpr[usize::from(reg_a(5))] = 0xdead_beef;
    cpu2.gpr[usize::from(reg_b(4))] = L2_BASE + 0x3000;
    assert_eq!(cpu2.run_cycles(&mut bus2, 4), C674xStatus::FaultFlashWrite);
    assert_eq!(bus2.watched_write_count, 1);
    assert_eq!(bus2.last_watched_addr, L2_BASE + 0x3000);
    assert_eq!(bus2.l2[0x3000], 0x44); // Unmodified
}

// ---- Test: AMR Circular Addressing ----
#[test]
fn test_amr_circular_addressing() {
    let (mut cpu, mut bus) = new_cpu_and_bus(true);
    // Configure AMR: B4 uses BK0 (bits 9:8 = 01), BK0 = 3 -> block size = 2^(3+1) = 16 bytes
    let amr = (1u32 << 8) | (3u32 << 16);
    cpu.ctrl[C674xCtrlReg::Amr.idx()] = amr;

    // STW A0, *B4++[1] (post-inc mode = 0xb -> bits 12:9 = 0b1011)
    let stw_postinc = (4 << 18) | (1 << 13) | (0xb << 9) | (1 << 7) | 0x74;
    bus.put_u32(0x00, stw_postinc);
    bus.put_u32(0x04, enc_nop(2, false));

    cpu.pc = L2_BASE;
    cpu.gpr[usize::from(reg_a(0))] = 0xCAFE_BABE;
    cpu.gpr[usize::from(reg_b(4))] = L2_BASE + 0x200c; // Last word in 16-byte circular buffer

    assert_eq!(cpu.run_cycles(&mut bus, 3), C674xStatus::Ok);
    // Must wrap from +0x200c + 4 -> +0x2000 (not +0x2010)!
    assert_eq!(cpu.gpr[usize::from(reg_b(4))], L2_BASE + 0x2000);
    assert_eq!(
        u32::from_le_bytes([
            bus.l2[0x200c],
            bus.l2[0x200d],
            bus.l2[0x200e],
            bus.l2[0x200f]
        ]),
        0xCAFE_BABE
    );
}

// ---- Test: Deferred DP Evaluation Hazard ----
#[test]
fn test_deferred_dp_hazard() {
    let (mut cpu, mut bus) = new_cpu_and_bus(true);
    // Cycle 0: SPDP A0, A7:A6 (split 1/2: A6 commits on cycle 1, A7 commits on cycle 2)
    // Cycle 1: ADDDP A7:A6, A9:A8, A13:A12 (ready_cycles=2, sees A7 pending -> deferred to cycle 2!)
    // Cycle 2..9: NOP 8
    bus.put_u32(0x00, enc_fp_op(0x00a0, 0, 0, 6, 0, 0, false));
    bus.put_u32(0x04, enc_fp_op(0x0318, 6, 8, 12, 0, 0, false));
    bus.put_u32(0x08, enc_nop(9, false));

    cpu.pc = L2_BASE;
    cpu.gpr[usize::from(reg_a(0))] = 3.5f32.to_bits();
    let two = 2.0f64.to_bits();
    cpu.gpr[usize::from(reg_a(8))] = two as u32;
    cpu.gpr[usize::from(reg_a(9))] = (two >> 32) as u32;

    assert_eq!(cpu.run_cycles(&mut bus, 12), C674xStatus::Ok);
    let res = (u64::from(cpu.gpr[usize::from(reg_a(13))]) << 32)
        | u64::from(cpu.gpr[usize::from(reg_a(12))]);
    assert_eq!(res, 5.5f64.to_bits());
}

// ---- Test: SPLOOPW + SPMASK + Active tpl_ptr ----
#[test]
fn test_sploopw_and_spmask() {
    let (mut cpu, mut bus) = new_cpu_and_bus(true);
    let mut pc = 0u32;

    // [A0] SPLOOPW 1
    bus.put_u32(pc, enc_sploopw(1, 6, 0, false));
    pc += 4;
    // Loop body: ADD -1, A0, A0 (op=0x0058, scst5=-1) || ADD A1, A2, A2 (on .S1 = 0x01e0) || SPKERNEL 0
    bus.put_u32(pc, (0x1f << 13) | 0x0058 | 1);
    pc += 4;
    bus.put_u32(pc, (2 << 23) | (2 << 18) | (1 << 13) | 0x01e0 | 1);
    pc += 4;
    bus.put_u32(pc, enc_spmask(0x00, true));
    pc += 4;
    bus.put_u32(pc, enc_spkernel(0, false));
    pc += 4;
    bus.put_u32(pc, enc_nop(2, false));

    cpu.pc = L2_BASE;
    // SPLOOPW checks [A0] before the parallel E1 decrement commits, so A0=3 runs 4 iterations (3->2->1->0->-1).
    cpu.gpr[usize::from(reg_a(0))] = 3;
    cpu.gpr[usize::from(reg_a(1))] = 3;
    cpu.gpr[usize::from(reg_a(2))] = 0;

    // Step 1 cycle to launch SPLOOPW and verify tpl_ptr is non-zero while active
    assert_eq!(cpu.step_cycle(&mut bus), C674xStatus::Ok);
    assert_eq!(cpu.loop_state.active, 1);
    assert_ne!(cpu.loop_state.tpl_ptr, 0);

    // Run to completion
    assert_eq!(cpu.run_cycles(&mut bus, 15), C674xStatus::Ok);
    assert_eq!(cpu.loop_state.active, 0);
    assert_eq!(cpu.loop_state.tpl_ptr, 0);
    assert_eq!(cpu.gpr[usize::from(reg_a(0))], 0xffff_ffff);
    assert_eq!(cpu.gpr[usize::from(reg_a(2))], 12);
}

// ---- Test: Speculative AOT Decode & Runtime Helpers ----
#[test]
fn test_speculative_decode_and_rt_helpers() {
    let (mut cpu, mut bus) = new_cpu_and_bus(true);
    bus.put_u32(0x00, enc_sploop(1, false));
    bus.put_u32(0x04, enc_add_l_rr(1, 2, 2, 0, 0, true));
    bus.put_u32(0x08, enc_spkernel(0, false));
    bus.put_u32(0x0c, enc_nop(1, false));

    let mut dpkt = C674xDecodedPkt::default();
    assert!(cpu.decode_packet_ops(&bus, L2_BASE, &mut dpkt));
    assert_eq!(dpkt.has_ctrl, 2);
    assert_eq!(dpkt.next_pc, L2_BASE + 4);

    let mut tpl = Box::new(C674xSploopTpl::default());
    assert!(cpu.decode_sploop_tpl(&bus, &dpkt.ctrl_insn, dpkt.next_pc, &mut tpl));
    assert_eq!(tpl.valid, 1);
    assert_eq!(tpl.ii, 1);
    assert_eq!(tpl.dynlen, 1);
    assert_eq!(tpl.steady_ready, 1);
    assert_eq!(tpl.post_body_pc, L2_BASE + 0x0c);

    // Speculative decode of out-of-range PC returns false without faulting cpu
    assert!(!cpu.decode_packet_ops(&bus, 0xffff_ff00, &mut dpkt));
    assert_eq!(cpu.status_enum(), C674xStatus::Ok);

    // Runtime FP slow helpers
    cpu.rt_fp_slow_sp(
        C674xOpKind::Addsp as u8,
        1.5f32.to_bits(),
        2.5f32.to_bits(),
        reg_a(3),
        0,
    );
    cpu.rt_fp_slow_dpsp(7.25f64.to_bits(), reg_a(4), 0);
    cpu.drain_pipeline(&mut bus);
    assert_eq!(cpu.gpr[usize::from(reg_a(3))], 4.0f32.to_bits());
    assert_eq!(cpu.gpr[usize::from(reg_a(4))], 7.25f32.to_bits());

    // Runtime L2 write check triggers AOT callback when page bit is set
    cpu.aot_active = 1;
    cpu.aot_code_page_mask[0] = 1;
    cpu.rt_check_l2_write(&mut bus, 0, 4);
    assert_eq!(bus.aot_l2_checks, 1);
}

// ---- Test: FP Reciprocal/RSQRT, Compares, Saturating & Misc ISA ----
#[test]
fn test_fp_recip_and_misc_isa() {
    let (mut cpu, mut bus) = new_cpu_and_bus(true);
    let mut pc = 0u32;

    // RCPSP A0, A1 (op=0x0f60, r1=0)
    bus.put_u32(pc, enc_fp_op(0x0f60, 0, 0, 1, 0, 0, false));
    pc += 4;
    // RSQRSP A2, A3 (op=0x0fa0, r1=0)
    bus.put_u32(pc, enc_fp_op(0x0fa0, 0, 2, 3, 0, 0, false));
    pc += 4;
    // CMPLTSP A0, A2, A4 (op=0x0ea0)
    bus.put_u32(pc, enc_fp_op(0x0ea0, 0, 2, 4, 0, 0, false));
    pc += 4;
    // SADD.L1 A5, A6, A7 (op=0x0278) -> saturates 0x7fffffff + 1 = 0x7fffffff + CSR.SAT
    bus.put_u32(pc, enc_fp_op(0x0278, 5, 6, 7, 0, 0, false));
    pc += 4;
    // BITR A8, A9 (.M unary op=0x00f0, r1=0x1f)
    bus.put_u32(pc, enc_fp_op(0x00f0, 0x1f, 8, 9, 0, 0, false));
    pc += 4;
    // NOP 4
    bus.put_u32(pc, enc_nop(4, false));

    cpu.pc = L2_BASE;
    cpu.gpr[usize::from(reg_a(0))] = 2.0f32.to_bits();
    cpu.gpr[usize::from(reg_a(2))] = 4.0f32.to_bits();
    cpu.gpr[usize::from(reg_a(5))] = 0x7fff_ffff;
    cpu.gpr[usize::from(reg_a(6))] = 1;
    cpu.gpr[usize::from(reg_a(8))] = 0x8000_0001;

    assert_eq!(cpu.run_cycles(&mut bus, 10), C674xStatus::Ok);
    assert_eq!(cpu.gpr[usize::from(reg_a(1))], 0.5f32.to_bits());
    assert_eq!(cpu.gpr[usize::from(reg_a(3))], 0.5f32.to_bits());
    assert_eq!(cpu.gpr[usize::from(reg_a(4))], 1);
    assert_eq!(cpu.gpr[usize::from(reg_a(7))], 0x7fff_ffff);
    assert_eq!(cpu.ctrl[C674xCtrlReg::Csr.idx()] & 0x200, 0x200);
    assert_eq!(cpu.gpr[usize::from(reg_a(9))], 0x8000_0001);
}

// ---- Test: JIT-Visible #[repr(C)] Struct Layout & wasm_offset(0..=71) Contract ----
#[test]
#[allow(clippy::too_many_lines)]
fn test_jit_repr_c_layout_and_wasm_offsets() {
    assert_eq!(size_of::<C674xOp>(), 16);
    assert_eq!(offset_of!(C674xOp, op), 0);
    assert_eq!(offset_of!(C674xOp, pred_reg), 1);
    assert_eq!(offset_of!(C674xOp, pred_inv), 2);
    assert_eq!(offset_of!(C674xOp, dst), 3);
    assert_eq!(offset_of!(C674xOp, src1), 4);
    assert_eq!(offset_of!(C674xOp, src2), 5);
    assert_eq!(offset_of!(C674xOp, aux), 6);
    assert_eq!(offset_of!(C674xOp, unit_bit), 7);
    assert_eq!(offset_of!(C674xOp, imm), 8);
    assert_eq!(offset_of!(C674xOp, addr), 12);

    // Verify all wasm_offset(0..=71) fields exist with exact #[repr(C)] offsets
    assert_eq!(offset_of!(C674xCpu, gpr), 0);
    assert_eq!(offset_of!(C674xCpu, ctrl), 256);
    assert!(offset_of!(C674xCpu, pipe_ilc) > offset_of!(C674xCpu, ctrl));
    assert!(offset_of!(C674xCpu, pc) > offset_of!(C674xCpu, pipe_ilc));
    assert!(offset_of!(C674xCpu, cycle) > offset_of!(C674xCpu, pc));
    assert!(offset_of!(C674xCpu, active_cycles) > offset_of!(C674xCpu, cycle));
    assert!(offset_of!(C674xCpu, packets_executed) > offset_of!(C674xCpu, active_cycles));
    assert!(offset_of!(C674xCpu, nop_remaining) > offset_of!(C674xCpu, packets_executed));
    assert!(offset_of!(C674xCpu, status) > offset_of!(C674xCpu, nop_remaining));
    assert!(offset_of!(C674xCpu, watch_pc) > offset_of!(C674xCpu, status));
    assert!(offset_of!(C674xCpu, watch_pc_cycle) > offset_of!(C674xCpu, watch_pc));
    assert!(offset_of!(C674xCpu, watch_pc_hit) > offset_of!(C674xCpu, watch_pc_cycle));
    assert!(offset_of!(C674xCpu, stop_on_breakpoint) > offset_of!(C674xCpu, watch_pc_hit));
    assert!(offset_of!(C674xCpu, breakpoint_pc) > offset_of!(C674xCpu, stop_on_breakpoint));
    assert!(offset_of!(C674xCpu, run_limit) > offset_of!(C674xCpu, breakpoint_pc));
    assert!(offset_of!(C674xCpu, wb) > offset_of!(C674xCpu, run_limit));
    assert_eq!(size_of::<C674xWbSlot>(), 220);
    assert_eq!(offset_of!(C674xWbSlot, reg), 0);
    assert!(offset_of!(C674xWbSlot, val) >= 24);
    assert!(offset_of!(C674xWbSlot, mask) > offset_of!(C674xWbSlot, val));
    assert!(offset_of!(C674xWbSlot, count) > offset_of!(C674xWbSlot, mask));
    assert!(offset_of!(C674xWbSlot, has_slow) > offset_of!(C674xWbSlot, count));
    assert!(offset_of!(C674xWbSlot, port_mask) > offset_of!(C674xWbSlot, has_slow));
    assert!(offset_of!(C674xCpu, wb_mask) > offset_of!(C674xCpu, wb));
    assert!(offset_of!(C674xCpu, wb_slow_mask) > offset_of!(C674xCpu, wb_mask));
    assert!(offset_of!(C674xCpu, total_pending_wb) > offset_of!(C674xCpu, wb_slow_mask));
    assert!(offset_of!(C674xCpu, deferred_count) > offset_of!(C674xCpu, total_pending_wb));
    assert!(offset_of!(C674xCpu, br_cycle) > offset_of!(C674xCpu, deferred_count));
    assert!(offset_of!(C674xCpu, br_target) > offset_of!(C674xCpu, br_cycle));
    assert!(offset_of!(C674xCpu, br_count) > offset_of!(C674xCpu, br_target));
    assert!(offset_of!(C674xCpu, loop_state.active) > offset_of!(C674xCpu, br_count));
    assert!(offset_of!(C674xCpu, loop_state.kind) > offset_of!(C674xCpu, loop_state.active));
    assert!(offset_of!(C674xCpu, loop_state.ii) > offset_of!(C674xCpu, loop_state.kind));
    assert!(offset_of!(C674xCpu, loop_state.initially_zero) > offset_of!(C674xCpu, loop_state.ii));
    assert!(
        offset_of!(C674xCpu, loop_state.post_body_started)
            > offset_of!(C674xCpu, loop_state.initially_zero)
    );
    assert!(
        offset_of!(C674xCpu, loop_state.dynlen)
            > offset_of!(C674xCpu, loop_state.post_body_started)
    );
    assert!(
        offset_of!(C674xCpu, loop_state.steady_ready) > offset_of!(C674xCpu, loop_state.dynlen)
    );
    assert!(offset_of!(C674xCpu, loop_state.ph) > offset_of!(C674xCpu, loop_state.steady_ready));
    assert!(offset_of!(C674xCpu, loop_state.post_body_pc) > offset_of!(C674xCpu, loop_state.ph));
    assert!(
        offset_of!(C674xCpu, loop_state.fetch_delay)
            > offset_of!(C674xCpu, loop_state.post_body_pc)
    );
    assert!(offset_of!(C674xCpu, loop_state.t) > offset_of!(C674xCpu, loop_state.fetch_delay));
    assert!(offset_of!(C674xCpu, loop_state.ilc) > offset_of!(C674xCpu, loop_state.t));
    assert!(
        offset_of!(C674xCpu, loop_state.final_iteration) > offset_of!(C674xCpu, loop_state.ilc)
    );
    assert!(
        offset_of!(C674xCpu, loop_state.drain_end)
            > offset_of!(C674xCpu, loop_state.final_iteration)
    );
    assert!(
        offset_of!(C674xCpu, loop_state.first_post_body_cycle)
            > offset_of!(C674xCpu, loop_state.drain_end)
    );
    assert!(
        offset_of!(C674xCpu, loop_state.post_body_nop_remaining)
            > offset_of!(C674xCpu, loop_state.first_post_body_cycle)
    );
    assert!(
        offset_of!(C674xCpu, loop_state.tpl_ptr)
            > offset_of!(C674xCpu, loop_state.post_body_nop_remaining)
    );
    assert!(offset_of!(C674xCpu, bus_watch_write_lo) > offset_of!(C674xCpu, loop_state.tpl_ptr));
    assert!(offset_of!(C674xCpu, bus_watch_write_hi) > offset_of!(C674xCpu, bus_watch_write_lo));
    assert!(offset_of!(C674xCpu, bus_watch_write2_lo) > offset_of!(C674xCpu, bus_watch_write_hi));
    assert!(offset_of!(C674xCpu, bus_watch_write2_hi) > offset_of!(C674xCpu, bus_watch_write2_lo));
    assert!(offset_of!(C674xCpu, bus_has_on_l2_write) > offset_of!(C674xCpu, bus_watch_write2_hi));
    assert!(offset_of!(C674xCpu, aot_code_page_mask) > offset_of!(C674xCpu, bus_has_on_l2_write));
    assert!(offset_of!(C674xCpu, aot_active) > offset_of!(C674xCpu, aot_code_page_mask));

    // Verify SPLOOP template, loop cycle, and insn offsets
    assert_eq!(offset_of!(C674xSploopTpl, body_start_pc), 0);
    assert_eq!(offset_of!(C674xSploopTpl, post_body_pc), 4);
    assert_eq!(offset_of!(C674xSploopTpl, fetch_delay), 8);
    assert!(offset_of!(C674xSploopTpl, ii) > offset_of!(C674xSploopTpl, fetch_delay));
    assert!(offset_of!(C674xSploopTpl, dynlen) > offset_of!(C674xSploopTpl, ii));
    assert!(offset_of!(C674xSploopTpl, steady_count) > offset_of!(C674xSploopTpl, dynlen));
    assert!(offset_of!(C674xSploopTpl, steady_ops) > offset_of!(C674xSploopTpl, steady_count));
    assert!(offset_of!(C674xSploopTpl, cycles) > offset_of!(C674xSploopTpl, steady_ops));
    assert_eq!(offset_of!(C674xLoopCycle, ops), 0);
    assert!(offset_of!(C674xLoopCycle, compiled) > offset_of!(C674xLoopCycle, ops));
    assert!(offset_of!(C674xLoopCycle, count) > offset_of!(C674xLoopCycle, compiled));
    assert!(offset_of!(C674xLoopCycle, mask) > offset_of!(C674xLoopCycle, count));
    assert!(offset_of!(C674xInsn, unit_bit) > 0);
    assert!(offset_of!(C674xInsn, flags) > offset_of!(C674xInsn, unit_bit));
    assert!(size_of::<C674xActiveLoop>() < 256);
    // Keep C674xCpu small on the stack (< 16 KiB) since inline_tpl is boxed
    assert!(size_of::<C674xCpu>() < 16_384);

    #[cfg(feature = "wasm-slim")]
    {
        assert_eq!(LOOP_STEADY_CAP, 24);
        assert_eq!(SPLOOP_CACHE_CAP, 96);
    }
    #[cfg(not(feature = "wasm-slim"))]
    {
        assert_eq!(LOOP_STEADY_CAP, 48);
        assert_eq!(SPLOOP_CACHE_CAP, 192);
    }
}

// ---- Test: SPRUFE8B §4.2.14 4-Phase MPYDP Operand Reads (INTDP -> 3 cycles -> MPYDP) ----
#[test]
fn test_mpydp_phased_reads() {
    // INTDP.L1 A6, A9:A8 (op=0x0738, side=0): writes A8 at E4 (+4), A9 at E5 (+5).
    // MPYDP.M1X A9:A8, B5:B4, A11:A10 (op=0x0700, side=0, x=1):
    //   issued 3 cycles after INTDP (E1=+3, E2=+4, E3=+5, E4=+6).
    // At E1, A8 still holds stale incoming scratch; at E2, INTDP has committed A8;
    // at E3/E4, INTDP has committed A9.
    let insn_intdp = (8u32 << 23) | (6u32 << 18) | 0x0738;
    let insn_mpydp = (10u32 << 23) | (4u32 << 18) | (8u32 << 13) | (1u32 << 12) | 0x0700;
    // log10(2) = 0x3fd34413_509f79ff
    let b4_lo = 0x509f_79ffu32;
    let b5_hi = 0x3fd3_4413u32;
    let poisons = [0x0000_0000u32, 0xdead_beef, 0xffff_ffff];
    let mut results = [0u64; 3];

    for (p, &poison) in poisons.iter().enumerate() {
        let (mut cpu, mut bus) = new_cpu_and_bus(true);
        let pc = L2_BASE + 0x400;
        bus.put_u32(0x400, insn_intdp); // cycle 0
        bus.put_u32(0x404, enc_nop(2, false)); // cycles 1, 2
        bus.put_u32(0x408, insn_mpydp); // cycle 3 (3 cycles after INTDP)
        bus.put_u32(0x40c, enc_nop(9, false));
        bus.put_u32(0x410, enc_nop(4, false));

        cpu.cache_invalidate();
        cpu.pc = pc;
        cpu.gpr[usize::from(reg_a(6))] = 3;
        cpu.gpr[usize::from(reg_a(8))] = poison;
        cpu.gpr[usize::from(reg_a(9))] = poison;
        cpu.gpr[usize::from(reg_b(4))] = b4_lo;
        cpu.gpr[usize::from(reg_b(5))] = b5_hi;
        cpu.ctrl[C674xCtrlReg::Fmcr.idx()] = 0;

        assert_eq!(cpu.run_cycles(&mut bus, 20), C674xStatus::Ok);
        cpu.drain_pipeline(&mut bus);
        results[p] = (u64::from(cpu.gpr[usize::from(reg_a(11))]) << 32)
            | u64::from(cpu.gpr[usize::from(reg_a(10))]);
    }

    // Clean A8=0 must match exact 3.0 * log10(2) = 0x3fece61c_f8ef36fe
    assert_eq!(results[0], 0x3fec_e61c_f8ef_36fe);
    // Under 4-phase partial products, stale E1 A8 affects only p_ll (<= 2^-40, top 40 bits identical)
    assert_eq!(results[1] >> 12, results[0] >> 12);
    assert_eq!(results[2] >> 12, results[0] >> 12);

    // INTDP(0) -> 3 cycles -> MPYDP with poisoned A8 must return exact +0.0 and zero FMCR
    let (mut cpu, mut bus) = new_cpu_and_bus(true);
    bus.put_u32(0x400, insn_intdp);
    bus.put_u32(0x404, enc_nop(2, false));
    bus.put_u32(0x408, insn_mpydp);
    bus.put_u32(0x40c, enc_nop(9, false));
    bus.put_u32(0x410, enc_nop(4, false));

    cpu.cache_invalidate();
    cpu.pc = L2_BASE + 0x400;
    cpu.gpr[usize::from(reg_a(6))] = 0;
    cpu.gpr[usize::from(reg_a(8))] = 0xffff_ffff;
    cpu.gpr[usize::from(reg_a(9))] = 0xffff_ffff;
    cpu.gpr[usize::from(reg_b(4))] = b4_lo;
    cpu.gpr[usize::from(reg_b(5))] = b5_hi;
    cpu.ctrl[C674xCtrlReg::Fmcr.idx()] = 0;

    assert_eq!(cpu.run_cycles(&mut bus, 20), C674xStatus::Ok);
    cpu.drain_pipeline(&mut bus);
    assert_eq!(cpu.gpr[usize::from(reg_a(10))], 0);
    assert_eq!(cpu.gpr[usize::from(reg_a(11))], 0);
    assert_eq!(cpu.ctrl[C674xCtrlReg::Fmcr.idx()], 0);
}

#[test]
fn test_compact_fast_op_decode_parity() {
    use super::decode::compile_op;

    // Exercise each newly pre-decoded compact 16-bit class and confirm:
    //  1) `compile_op` produces a fast op (not `Cold16`), and
    //  2) cached fast execution matches uncached `exec_insn16` bit-for-bit.
    //
    // Fetch-packet header word at +0x1c:
    //   bits 31..28 = 0xE (compact header), bits 21..19 = dsz (4 = LDDW/STDW),
    //   bit 17 = rs (0), bit 16 = br (0), bit 15 = sat (0), bit 0..13 = layout/p.
    let cases: &[(u16, u8)] = &[
        // low2=2, sz=0, dsz=4, na=0, ldst=1, j10=1, j11=1, j14=0 (LDDW *A4++[1], A1:A0)
        (0x0c0c, 4),
        // low2=2, sz=0, dsz=4, na=0, ldst=0, j10=1, j11=1, j14=0 (STDW A1:A0, *A4++[1])
        (0x0c04, 4),
        // low2=3, j5=1, j6=0, u=0, j10=0, t=1: CMPLT 0, A4, A0 (0x5226)
        (0x5226, 0),
        // low2=1, j3=0, j4=1: MVK ucst8 -> A2 (0x7512)
        (0x7512, 0),
        // low2=1, j3=0, j4=0, j10=0, op=3: zext16/sext16 (0x70f3)
        (0x70f3, 0),
        // low2=1, j3=1, br=0, j10=1, j11=0: SHL by table (src=A4, dst=A1, sh=1)
        (0x261a, 0),
        // low2=1, j3=0, j4=0, j10=1, op=2, sat=0: SHRU imm
        (0x4442, 0),
        // low2=1, j3=0, j4=0, j10=0, op=1: bit set on A4
        (0x0222, 0),
    ];

    for &(hw, dsz) in cases {
        let ci = C674xInsn {
            addr: L2_BASE + 0x400,
            raw: u32::from(hw),
            packet_next: L2_BASE + 0x402,
            length: 2,
            is16: 1,
            hdr_dsz: dsz,
            pred_reg: -1,
            ..C674xInsn::default()
        };
        let mut compiled = C674xOp::default();
        let mut cold_pool = [C674xInsn::default(); 4];
        let mut cold_cnt = 0u32;
        assert!(compile_op(
            &ci,
            &mut compiled,
            &mut cold_pool,
            &mut cold_cnt,
            4
        ));
        assert_ne!(
            compiled.op,
            C674xOpKind::Cold16 as u8,
            "expected compact hw=0x{hw:04x} (dsz={dsz}) to compile to a fast op"
        );
        assert_eq!(cold_cnt, 0);

        // Build a 32-byte compact fetch packet containing `hw` at +0x400 and NOPs after.
        // Header bits: [31:28]=0xE, [27:21]=layout (all 7 words compact), [18:16]=dsz, [13:0]=p=0.
        let hdr = 0xe000_0000u32 | (0x7fu32 << 21) | (u32::from(dsz) << 16);
        let run_one = |cached: bool| -> ([u32; 64], [u8; 32]) {
            let (mut cpu, mut bus) = new_cpu_and_bus(cached);
            bus.put_u32(0x400, u32::from(hw) | (0x0c6eu32 << 16));
            for off in (0x404..0x41c).step_by(4) {
                bus.put_u32(off, 0x0c6e_0c6e);
            }
            bus.put_u32(0x41c, hdr);
            bus.put_u32(0x420, enc_nop(8, false));
            // Seed L2 data at 0x800 for LDDW/STDW
            bus.put_u32(0x800, 0x1122_3344);
            bus.put_u32(0x804, 0x5566_7788);
            cpu.cache_invalidate();
            cpu.pc = L2_BASE + 0x400;
            cpu.gpr[usize::from(reg_a(0))] = 0xdead_beef;
            cpu.gpr[usize::from(reg_a(1))] = 0xcafe_babe;
            cpu.gpr[usize::from(reg_a(2))] = 0x0000_8001;
            cpu.gpr[usize::from(reg_a(3))] = 0xffff_ff80;
            cpu.gpr[usize::from(reg_a(4))] = L2_BASE + 0x800;
            cpu.gpr[usize::from(reg_b(0))] = 0x8765_4321;
            cpu.gpr[usize::from(reg_b(4))] = L2_BASE + 0x800;
            assert_eq!(cpu.run_cycles(&mut bus, 10), C674xStatus::Ok);
            cpu.drain_pipeline(&mut bus);
            let mut mem_snap = [0u8; 32];
            mem_snap.copy_from_slice(&bus.l2[0x800..0x820]);
            (cpu.gpr, mem_snap)
        };

        let (g_uncached, m_uncached) = run_one(false);
        let (g_cached, m_cached) = run_one(true);
        assert_eq!(
            g_cached, g_uncached,
            "GPR parity mismatch for hw=0x{hw:04x}"
        );
        assert_eq!(m_cached, m_uncached, "L2 parity mismatch for hw=0x{hw:04x}");
    }
}

#[test]
fn test_schedule_or_ctrl_preserves_delayed_sticky_flag_across_subsequent_mvc_clear() {
    use super::exec::{schedule_or_ctrl, schedule_write};

    // An FP op at cycle 0 schedules FADCR |= 0x80 at cycle 4 even when INEX is already set.
    // A subsequent MVC -> FADCR = 0 at cycle 1 commits at cycle 2, and the delayed OR must
    // still restore INEX at cycle 4.
    let (mut cpu, _bus) = new_cpu_and_bus(false);
    cpu.ctrl[C674xCtrlReg::Fadcr.idx()] = 0x80;
    schedule_or_ctrl(&mut cpu, 4, C674xCtrlReg::Fadcr, 0x80);
    cpu.cycle = 1;
    schedule_write(&mut cpu, 1, C674xCtrlReg::Fadcr.slot(), 0, 0xffff_ffff);
    cpu.cycle = 2;
    cpu.commit_writebacks();
    assert_eq!(cpu.ctrl[C674xCtrlReg::Fadcr.idx()], 0);
    cpu.cycle = 4;
    cpu.commit_writebacks();
    assert_eq!(cpu.ctrl[C674xCtrlReg::Fadcr.idx()], 0x80);
}

// ---- Tests: SPRUFE8B Functional-Unit Write-Port & WAW Structural Hazards ----

fn enc_add_l_ri(scst5: i32, src2: u32, dst: u32, side: u32, x: u32, p: bool) -> u32 {
    ((dst & 31) << 23)
        | ((src2 & 31) << 18)
        | (((scst5 as u32) & 31) << 13)
        | ((x & 1) << 12)
        | 0x0058
        | ((side & 1) << 1)
        | u32::from(p)
}

fn enc_add_s_ri(scst5: i32, src2: u32, dst: u32, side: u32, x: u32, p: bool) -> u32 {
    ((dst & 31) << 23)
        | ((src2 & 31) << 18)
        | (((scst5 as u32) & 31) << 13)
        | ((x & 1) << 12)
        | 0x01a0
        | ((side & 1) << 1)
        | u32::from(p)
}

fn enc_add_d_ri(ucst5: u32, src2: u32, dst: u32, side: u32, p: bool) -> u32 {
    ((dst & 31) << 23)
        | ((src2 & 31) << 18)
        | ((ucst5 & 31) << 13)
        | 0x0940
        | ((side & 1) << 1)
        | u32::from(p)
}

fn enc_intsp_l(src2: u32, dst: u32, side: u32, x: u32, p: bool) -> u32 {
    ((dst & 31) << 23)
        | ((src2 & 31) << 18)
        | ((x & 1) << 12)
        | 0x0958
        | ((side & 1) << 1)
        | u32::from(p)
}

fn enc_cmpeq_l_rr(src1: u32, src2: u32, dst: u32, side: u32, x: u32, p: bool) -> u32 {
    ((dst & 31) << 23)
        | ((src2 & 31) << 18)
        | ((src1 & 31) << 13)
        | ((x & 1) << 12)
        | 0x0a78
        | ((side & 1) << 1)
        | u32::from(p)
}

fn enc_mpysp_m(src1: u32, src2: u32, dst: u32, side: u32, x: u32, p: bool) -> u32 {
    ((dst & 31) << 23)
        | ((src2 & 31) << 18)
        | ((src1 & 31) << 13)
        | ((x & 1) << 12)
        | 0x0e00
        | ((side & 1) << 1)
        | u32::from(p)
}

fn enc_lddw_d(base: u32, ucst5: u32, dst: u32, y: u32, s: u32, p: bool) -> u32 {
    ((dst & 31) << 23)
        | ((base & 31) << 18)
        | ((ucst5 & 31) << 13)
        | (1 << 9)
        | (1 << 8)
        | ((y & 1) << 7)
        | 0x64
        | ((s & 1) << 1)
        | u32::from(p)
}

#[test]
fn test_write_port_hazard_l_unit_intsp_collisions() {
    for cached in [false, true] {
        // 1) .L2 4-cycle INTSP at i+0 + i+3 1-cycle ADD.L2 targeting different regs -> FaultPipeline
        let (mut cpu, mut bus) = new_cpu_and_bus(cached);
        bus.put_u32(0x00, enc_intsp_l(4, 5, 1, 0, false)); // i+0: INTSP.L2 B4, B5 (retires i+4)
        bus.put_u32(0x04, enc_nop(2, false)); // i+1, i+2
        bus.put_u32(0x08, enc_add_l_ri(1, 6, 7, 1, 0, false)); // i+3: ADD.L2 1, B6, B7 (retires i+4)
        bus.put_u32(0x0c, enc_nop(5, false));
        cpu.pc = L2_BASE;
        cpu.gpr[usize::from(reg_b(4))] = 42;
        cpu.gpr[usize::from(reg_b(6))] = 10;
        assert_eq!(cpu.run_cycles(&mut bus, 12), C674xStatus::FaultPipeline);

        // 2) .L1 4-cycle INTSP at i+0 + i+3 1-cycle CMPEQ.L1 targeting different regs -> FaultPipeline
        let (mut cpu, mut bus) = new_cpu_and_bus(cached);
        bus.put_u32(0x00, enc_intsp_l(4, 5, 0, 0, false)); // i+0: INTSP.L1 A4, A5 (retires i+4)
        bus.put_u32(0x04, enc_nop(2, false)); // i+1, i+2
        bus.put_u32(0x08, enc_cmpeq_l_rr(6, 7, 0, 0, 0, false)); // i+3: CMPEQ.L1 A6, A7, A0 (retires i+4)
        bus.put_u32(0x0c, enc_nop(5, false));
        cpu.pc = L2_BASE;
        cpu.gpr[usize::from(reg_a(4))] = 7;
        cpu.gpr[usize::from(reg_a(6))] = 3;
        cpu.gpr[usize::from(reg_a(7))] = 3;
        assert_eq!(cpu.run_cycles(&mut bus, 12), C674xStatus::FaultPipeline);

        // 3) .L2 4-cycle INTSP at i+0 + i+3 1-cycle ADD.L1 (different unit) -> succeeds
        let (mut cpu, mut bus) = new_cpu_and_bus(cached);
        bus.put_u32(0x00, enc_intsp_l(4, 5, 1, 0, false)); // i+0: INTSP.L2 B4, B5 (retires i+4 on .L2)
        bus.put_u32(0x04, enc_nop(2, false)); // i+1, i+2
        bus.put_u32(0x08, enc_add_l_ri(1, 6, 7, 0, 0, false)); // i+3: ADD.L1 1, A6, A7 (retires i+4 on .L1)
        bus.put_u32(0x0c, enc_nop(5, false));
        cpu.pc = L2_BASE;
        cpu.gpr[usize::from(reg_b(4))] = 42;
        cpu.gpr[usize::from(reg_a(6))] = 10;
        assert_eq!(cpu.run_cycles(&mut bus, 10), C674xStatus::Ok);
        cpu.drain_pipeline(&mut bus);
        assert_eq!(cpu.gpr[usize::from(reg_b(5))], 42.0f32.to_bits());
        assert_eq!(cpu.gpr[usize::from(reg_a(7))], 11);

        // 4) .L2 4-cycle INTSP at i+0 + i+1 & i+2 1-cycle ADD.L2 -> succeeds (retire i+2, i+3 vs i+4)
        let (mut cpu, mut bus) = new_cpu_and_bus(cached);
        bus.put_u32(0x00, enc_intsp_l(4, 5, 1, 0, false)); // i+0: retires i+4
        bus.put_u32(0x04, enc_add_l_ri(1, 6, 6, 1, 0, false)); // i+1: retires i+2
        bus.put_u32(0x08, enc_add_l_ri(2, 6, 7, 1, 0, false)); // i+2: retires i+3
        bus.put_u32(0x0c, enc_nop(5, false));
        cpu.pc = L2_BASE;
        cpu.gpr[usize::from(reg_b(4))] = 12;
        cpu.gpr[usize::from(reg_b(6))] = 10;
        assert_eq!(cpu.run_cycles(&mut bus, 10), C674xStatus::Ok);
        cpu.drain_pipeline(&mut bus);
        assert_eq!(cpu.gpr[usize::from(reg_b(5))], 12.0f32.to_bits());
        assert_eq!(cpu.gpr[usize::from(reg_b(6))], 11);
        assert_eq!(cpu.gpr[usize::from(reg_b(7))], 13);
    }
}

#[test]
fn test_write_port_hazard_m_unit_mpysp_and_mpy() {
    for cached in [false, true] {
        // .M1 4-cycle MPYSP at i+0 + i+2 2-cycle MPY on same .M1 -> FaultPipeline
        let (mut cpu, mut bus) = new_cpu_and_bus(cached);
        bus.put_u32(0x00, enc_mpysp_m(4, 5, 6, 0, 0, false)); // i+0: retires i+4 on .M1
        bus.put_u32(0x04, enc_nop(1, false)); // i+1
        bus.put_u32(0x08, enc_mpy_m(7, 8, 9, 0, 0, false)); // i+2: retires i+4 on .M1
        bus.put_u32(0x0c, enc_nop(5, false));
        cpu.pc = L2_BASE;
        cpu.gpr[usize::from(reg_a(4))] = 2.0f32.to_bits();
        cpu.gpr[usize::from(reg_a(5))] = 3.0f32.to_bits();
        cpu.gpr[usize::from(reg_a(7))] = 5;
        cpu.gpr[usize::from(reg_a(8))] = 6;
        assert_eq!(cpu.run_cycles(&mut bus, 12), C674xStatus::FaultPipeline);

        // .M1 4-cycle MPYSP at i+0 + i+2 2-cycle MPY on .M2 (different unit) -> succeeds
        let (mut cpu, mut bus) = new_cpu_and_bus(cached);
        bus.put_u32(0x00, enc_mpysp_m(4, 5, 6, 0, 0, false)); // i+0: retires i+4 on .M1
        bus.put_u32(0x04, enc_nop(1, false)); // i+1
        bus.put_u32(0x08, enc_mpy_m(7, 8, 9, 1, 0, false)); // i+2: retires i+4 on .M2
        bus.put_u32(0x0c, enc_nop(5, false));
        cpu.pc = L2_BASE;
        cpu.gpr[usize::from(reg_a(4))] = 2.0f32.to_bits();
        cpu.gpr[usize::from(reg_a(5))] = 3.0f32.to_bits();
        cpu.gpr[usize::from(reg_b(7))] = 5;
        cpu.gpr[usize::from(reg_b(8))] = 6;
        assert_eq!(cpu.run_cycles(&mut bus, 10), C674xStatus::Ok);
        cpu.drain_pipeline(&mut bus);
        assert_eq!(cpu.gpr[usize::from(reg_a(6))], 6.0f32.to_bits());
        assert_eq!(cpu.gpr[usize::from(reg_b(9))], 30);
    }
}

#[test]
fn test_write_port_load_t1_t2_separate_from_d_alu() {
    for cached in [false, true] {
        // 1) LDW.D1T1 at i+0 (retires i+5 on T1) + i+4 1-cycle ADD.D1 (retires i+5 on .D1) -> succeeds
        let (mut cpu, mut bus) = new_cpu_and_bus(cached);
        bus.put_u32(0x200, 0x1234_5678);
        bus.put_u32(0x00, enc_ldw_d(4, 0, 5, 0, 0, false)); // i+0: LDW.D1T1 *A4[0], A5
        bus.put_u32(0x04, enc_nop(3, false)); // i+1, i+2, i+3
        bus.put_u32(0x08, enc_add_d_ri(7, 6, 8, 0, false)); // i+4: ADD.D1 A6, 7, A8
        bus.put_u32(0x0c, enc_nop(5, false));
        cpu.pc = L2_BASE;
        cpu.gpr[usize::from(reg_a(4))] = L2_BASE + 0x200;
        cpu.gpr[usize::from(reg_a(6))] = 100;
        assert_eq!(cpu.run_cycles(&mut bus, 12), C674xStatus::Ok);
        cpu.drain_pipeline(&mut bus);
        assert_eq!(cpu.gpr[usize::from(reg_a(5))], 0x1234_5678);
        assert_eq!(cpu.gpr[usize::from(reg_a(8))], 107);

        // 2) LDDW.D1T1 64-bit pair at i+0 (retires i+5 on T1) + i+4 ADD.D1 -> succeeds
        let (mut cpu, mut bus) = new_cpu_and_bus(cached);
        bus.put_u32(0x200, 0xaaaa_0001);
        bus.put_u32(0x204, 0xbbbb_0002);
        bus.put_u32(0x00, enc_lddw_d(4, 0, 6, 0, 0, false)); // i+0: LDDW.D1T1 *A4[0], A7:A6
        bus.put_u32(0x04, enc_nop(3, false)); // i+1..i+3
        bus.put_u32(0x08, enc_add_d_ri(3, 8, 9, 0, false)); // i+4: ADD.D1 A8, 3, A9
        bus.put_u32(0x0c, enc_nop(5, false));
        cpu.pc = L2_BASE;
        cpu.gpr[usize::from(reg_a(4))] = L2_BASE + 0x200;
        cpu.gpr[usize::from(reg_a(8))] = 20;
        assert_eq!(cpu.run_cycles(&mut bus, 12), C674xStatus::Ok);
        cpu.drain_pipeline(&mut bus);
        assert_eq!(cpu.gpr[usize::from(reg_a(6))], 0xaaaa_0001);
        assert_eq!(cpu.gpr[usize::from(reg_a(7))], 0xbbbb_0002);
        assert_eq!(cpu.gpr[usize::from(reg_a(9))], 23);

        // 3) Parallel LDW.D1T1 -> A5 || LDW.D2T2 -> B5 (T1 + T2) -> succeeds
        let (mut cpu, mut bus) = new_cpu_and_bus(cached);
        bus.put_u32(0x200, 0x1111_2222);
        bus.put_u32(0x204, 0x3333_4444);
        bus.put_u32(0x00, enc_ldw_d(4, 0, 5, 0, 0, true)); // LDW.D1T1 *A4[0], A5 ||
        bus.put_u32(0x04, enc_ldw_d(4, 1, 5, 1, 1, false)); // LDW.D2T2 *B4[1], B5
        bus.put_u32(0x08, enc_nop(6, false));
        cpu.pc = L2_BASE;
        cpu.gpr[usize::from(reg_a(4))] = L2_BASE + 0x200;
        cpu.gpr[usize::from(reg_b(4))] = L2_BASE + 0x200;
        assert_eq!(cpu.run_cycles(&mut bus, 10), C674xStatus::Ok);
        cpu.drain_pipeline(&mut bus);
        assert_eq!(cpu.gpr[usize::from(reg_a(5))], 0x1111_2222);
        assert_eq!(cpu.gpr[usize::from(reg_b(5))], 0x3333_4444);

        // 4) Parallel LDW.D1T1 -> A5 || LDW.D2T1 -> A6 (both T1) -> FaultPipeline
        let (mut cpu, mut bus) = new_cpu_and_bus(cached);
        bus.put_u32(0x200, 0x1111_2222);
        bus.put_u32(0x204, 0x3333_4444);
        bus.put_u32(0x00, enc_ldw_d(4, 0, 5, 0, 0, true)); // LDW.D1T1 *A4[0], A5 ||
        bus.put_u32(0x04, enc_ldw_d(4, 1, 6, 1, 0, false)); // LDW.D2T1 *B4[1], A6
        bus.put_u32(0x08, enc_nop(6, false));
        cpu.pc = L2_BASE;
        cpu.gpr[usize::from(reg_a(4))] = L2_BASE + 0x200;
        cpu.gpr[usize::from(reg_b(4))] = L2_BASE + 0x200;
        assert_eq!(cpu.run_cycles(&mut bus, 10), C674xStatus::FaultPipeline);
    }
}

#[test]
fn test_write_port_dp_split_cycle_and_waw() {
    let adddp_l1 = (4 << 23) | (2 << 18) | 0x0318; // ADDDP.L1 A1:A0, A3:A2, A5:A4 (retires +6, +7 on .L1)

    for cached in [false, true] {
        // 1) ADDDP.L1 at i+0 + ADD.L1 at i+5 (collides with lo write at i+6) -> FaultPipeline
        let (mut cpu, mut bus) = new_cpu_and_bus(cached);
        bus.put_u32(0x00, adddp_l1);
        bus.put_u32(0x04, enc_nop(4, false)); // i+1..i+4
        bus.put_u32(0x08, enc_add_l_ri(1, 6, 7, 0, 0, false)); // i+5 -> retires i+6 on .L1
        bus.put_u32(0x0c, enc_nop(4, false));
        cpu.pc = L2_BASE;
        cpu.gpr[usize::from(reg_a(1))] = 0x3ff8_0000;
        cpu.gpr[usize::from(reg_a(3))] = 0x4002_0000;
        assert_eq!(cpu.run_cycles(&mut bus, 12), C674xStatus::FaultPipeline);

        // 2) ADDDP.L1 at i+0 + ADD.L1 at i+6 (collides with hi write at i+7) -> FaultPipeline
        let (mut cpu, mut bus) = new_cpu_and_bus(cached);
        bus.put_u32(0x00, adddp_l1);
        bus.put_u32(0x04, enc_nop(5, false)); // i+1..i+5
        bus.put_u32(0x08, enc_add_l_ri(1, 6, 7, 0, 0, false)); // i+6 -> retires i+7 on .L1
        bus.put_u32(0x0c, enc_nop(4, false));
        cpu.pc = L2_BASE;
        cpu.gpr[usize::from(reg_a(1))] = 0x3ff8_0000;
        cpu.gpr[usize::from(reg_a(3))] = 0x4002_0000;
        assert_eq!(cpu.run_cycles(&mut bus, 12), C674xStatus::FaultPipeline);

        // 3) ADDDP.L1 at i+0 + ADD.S1 at i+5 and i+6 (different unit) -> succeeds
        let (mut cpu, mut bus) = new_cpu_and_bus(cached);
        bus.put_u32(0x00, adddp_l1);
        bus.put_u32(0x04, enc_nop(4, false)); // i+1..i+4
        bus.put_u32(0x08, enc_add_s_ri(1, 6, 6, 0, 0, false)); // i+5 on .S1
        bus.put_u32(0x0c, enc_add_s_ri(2, 6, 7, 0, 0, false)); // i+6 on .S1
        bus.put_u32(0x10, enc_nop(4, false));
        cpu.pc = L2_BASE;
        cpu.gpr[usize::from(reg_a(1))] = 0x3ff8_0000; // 1.5
        cpu.gpr[usize::from(reg_a(3))] = 0x4002_0000; // 2.25 -> sum = 3.75 (0x400e_0000)
        cpu.gpr[usize::from(reg_a(6))] = 10;
        assert_eq!(cpu.run_cycles(&mut bus, 12), C674xStatus::Ok);
        cpu.drain_pipeline(&mut bus);
        assert_eq!(cpu.gpr[usize::from(reg_a(5))], 0x400e_0000);
        assert_eq!(cpu.gpr[usize::from(reg_a(6))], 11);
        assert_eq!(cpu.gpr[usize::from(reg_a(7))], 13);

        // 4) Cross-unit same-cycle WAW: INTSP.L1 -> A5 at i+0 + ADD.S1 -> A5 at i+3 -> FaultPipeline
        let (mut cpu, mut bus) = new_cpu_and_bus(cached);
        bus.put_u32(0x00, enc_intsp_l(4, 5, 0, 0, false)); // retires i+4 -> A5
        bus.put_u32(0x04, enc_nop(2, false));
        bus.put_u32(0x08, enc_add_s_ri(1, 6, 5, 0, 0, false)); // retires i+4 -> A5
        bus.put_u32(0x0c, enc_nop(4, false));
        cpu.pc = L2_BASE;
        cpu.gpr[usize::from(reg_a(4))] = 5;
        cpu.gpr[usize::from(reg_a(6))] = 9;
        assert_eq!(cpu.run_cycles(&mut bus, 10), C674xStatus::FaultPipeline);

        // 5) Same-packet E1 WAW: ADD.L1 -> A5 || ADD.S1 -> A5 -> FaultPipeline
        let (mut cpu, mut bus) = new_cpu_and_bus(cached);
        bus.put_u32(0x00, enc_add_l_ri(1, 4, 5, 0, 0, true));
        bus.put_u32(0x04, enc_add_s_ri(2, 4, 5, 0, 0, false));
        bus.put_u32(0x08, enc_nop(4, false));
        cpu.pc = L2_BASE;
        assert_eq!(cpu.run_cycles(&mut bus, 6), C674xStatus::FaultPipeline);

        // 6) Same-packet mutually-exclusive predicated E1 writes to A5 -> succeeds
        let (mut cpu, mut bus) = new_cpu_and_bus(cached);
        // [A1] (creg=4, z=0) ADD.L1 1, A4, A5 || [!A1] (creg=4, z=1) ADD.S1 2, A4, A5
        bus.put_u32(0x00, (4 << 29) | enc_add_l_ri(1, 4, 5, 0, 0, true));
        bus.put_u32(
            0x04,
            (4 << 29) | (1 << 28) | enc_add_s_ri(2, 4, 5, 0, 0, false),
        );
        bus.put_u32(0x08, enc_nop(4, false));
        cpu.pc = L2_BASE;
        cpu.gpr[usize::from(reg_a(1))] = 0;
        cpu.gpr[usize::from(reg_a(4))] = 10;
        assert_eq!(cpu.run_cycles(&mut bus, 6), C674xStatus::Ok);
        assert_eq!(cpu.gpr[usize::from(reg_a(5))], 12);
    }
}

#[test]
fn test_sploopw_two_stage_terminates_without_epilog() {
    // 2-stage SPLOOPW (ii=2, dynlen=4):
    //   Stage 0 (cycles 0..1): [A0] ADD.S1 1, A1, A1 ; NOP
    //   Stage 1 (cycles 2..3): ADD.L1 -1, A0, A0 ; ADD.D1 A2, 10, A2 || SPKERNEL 0, 0
    // Post-loop immediately executes ADD.L1 1, A3, A3 (uses .L1 right away!).
    // With A0=2:
    //   t=0..1 (iter0 stg0): A1=1, A0 still 2 (checked at t=1 -> true)
    //   t=2..3 (iter0 stg1, iter1 stg0): A1=2, A0=1, A2=10 (checked at t=3 -> true)
    //   t=4..5 (iter1 stg1, iter2 stg0): A1=3, A0=0, A2=20 (checked at t=5 -> false, exits!)
    // Because SPLOOPW has no epilog, iter2 MUST NOT run Stage 1 (A2 stays 20, not 30),
    // and post-loop ADD.L1 runs at t=6 with zero write-port collision.
    for cached in [false, true] {
        let (mut cpu, mut bus) = new_cpu_and_bus(cached);
        let mut pc = 0u32;
        bus.put_u32(pc, enc_sploopw(2, 6, 0, false)); // [A0] SPLOOPW 2
        pc += 4;
        bus.put_u32(pc, (6 << 29) | enc_add_s_ri(1, 1, 1, 0, 0, false)); // cycle 0: [A0] ADD.S1 1, A1, A1
        pc += 4;
        bus.put_u32(pc, enc_nop(1, false)); // cycle 1
        pc += 4;
        bus.put_u32(pc, enc_add_l_ri(-1, 0, 0, 0, 0, false)); // cycle 2: ADD.L1 -1, A0, A0
        pc += 4;
        bus.put_u32(pc, enc_add_d_ri(10, 2, 2, 0, true)); // cycle 3: ADD.D1 A2, 10, A2 ||
        pc += 4;
        bus.put_u32(pc, enc_spkernel(0, false)); // SPKERNEL 0, 0
        pc += 4;
        bus.put_u32(pc, enc_add_l_ri(1, 3, 3, 0, 0, false)); // post-loop: ADD.L1 1, A3, A3
        pc += 4;
        bus.put_u32(pc, enc_nop(4, false));

        cpu.pc = L2_BASE;
        cpu.gpr[usize::from(reg_a(0))] = 2;
        cpu.gpr[usize::from(reg_a(1))] = 0;
        cpu.gpr[usize::from(reg_a(2))] = 0;
        cpu.gpr[usize::from(reg_a(3))] = 7;

        assert_eq!(cpu.run_cycles(&mut bus, 12), C674xStatus::Ok);
        assert_eq!(cpu.loop_state.active, 0);
        assert_eq!(cpu.gpr[usize::from(reg_a(0))], 0);
        assert_eq!(cpu.gpr[usize::from(reg_a(1))], 3);
        assert_eq!(cpu.gpr[usize::from(reg_a(2))], 20);
        assert_eq!(cpu.gpr[usize::from(reg_a(3))], 8);
    }
}
