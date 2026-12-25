//! Offline unit, differential parity, and throughput tests for the Cranelift
//! C674x JIT accelerator (9 test suites).
//!
//! 100% synthetic machine code — zero stock firmware. Every scenario runs on
//! both the Rust interpreter and the Cranelift JIT and asserts bit-exact
//! registers, control registers, L2 RAM, and cycle counters.

use std::time::Instant;

use ft891_sim_core::c674x::{
    C674xBus, C674xCpu, C674xCtrlReg, C674xPktCache, C674xStatus, reg_a, reg_b,
};
use ft891_sim_core::dsp_board::{
    DSP_INTC_BASE, DSP_L2_BASE, DSP_L2_SIZE, DSP_PDCCMD_ADDR, DSP_TIMER2_BASE, DspBoard,
};

use crate::{C674xJit, JitBusWrapper, JitOptions, JitStats, jit_supported};

const L2_BASE: u32 = DSP_L2_BASE;
const L2_SIZE: usize = DSP_L2_SIZE;

// ---- Minimal C674x 32-bit Instruction Encoders ----

const fn enc_nop(count: u32, p: bool) -> u32 {
    (((count - 1) & 0xf) << 13) | if p { 1 } else { 0 }
}

const fn enc_idle() -> u32 {
    0x0001_e000
}

const fn enc_dint() -> u32 {
    0x1000_4000
}

const fn enc_rint() -> u32 {
    0x1000_6000
}

const fn enc_mvk_s(imm16: i16, dst: u32, side: u32, p: bool) -> u32 {
    ((dst & 31) << 23)
        | (((imm16 as u16) as u32) << 7)
        | 0x28
        | ((side & 1) << 1)
        | if p { 1 } else { 0 }
}

const fn enc_mvkh_s(hi16: u16, dst: u32, side: u32, p: bool) -> u32 {
    ((dst & 31) << 23) | ((hi16 as u32) << 7) | 0x68 | ((side & 1) << 1) | if p { 1 } else { 0 }
}

const fn enc_add_l_ri(scst5: i32, src2: u32, dst: u32, side: u32, x: u32, p: bool) -> u32 {
    ((dst & 31) << 23)
        | ((src2 & 31) << 18)
        | (((scst5 as u32) & 31) << 13)
        | ((x & 1) << 12)
        | 0x0058
        | ((side & 1) << 1)
        | if p { 1 } else { 0 }
}

const fn enc_mv_l(src2: u32, dst: u32, side: u32, x: u32, p: bool) -> u32 {
    enc_add_l_ri(0, src2, dst, side, x, p)
}

const fn enc_mpy_m(src1: u32, src2: u32, dst: u32, side: u32, x: u32, p: bool) -> u32 {
    ((dst & 31) << 23)
        | ((src2 & 31) << 18)
        | ((src1 & 31) << 13)
        | ((x & 1) << 12)
        | 0x0c80
        | ((side & 1) << 1)
        | if p { 1 } else { 0 }
}

const fn enc_mpy32_m(src1: u32, src2: u32, dst: u32, side: u32, x: u32, p: bool) -> u32 {
    ((dst & 31) << 23)
        | ((src2 & 31) << 18)
        | ((src1 & 31) << 13)
        | ((x & 1) << 12)
        | 0x0800
        | ((side & 1) << 1)
        | if p { 1 } else { 0 }
}

const fn enc_stw_d(src: u32, base: u32, ucst5: u32, y: u32, s: u32, p: bool) -> u32 {
    ((src & 31) << 23)
        | ((base & 31) << 18)
        | ((ucst5 & 31) << 13)
        | (1 << 9)
        | ((y & 1) << 7)
        | 0x74
        | ((s & 1) << 1)
        | if p { 1 } else { 0 }
}

const fn enc_ldw_d(base: u32, ucst5: u32, dst: u32, y: u32, s: u32, p: bool) -> u32 {
    ((dst & 31) << 23)
        | ((base & 31) << 18)
        | ((ucst5 & 31) << 13)
        | (1 << 9)
        | ((y & 1) << 7)
        | 0x64
        | ((s & 1) << 1)
        | if p { 1 } else { 0 }
}

const fn enc_ldw_d_postinc(base: u32, ucst5: u32, dst: u32, y: u32, s: u32, p: bool) -> u32 {
    ((dst & 31) << 23)
        | ((base & 31) << 18)
        | ((ucst5 & 31) << 13)
        | (0xb << 9)
        | ((y & 1) << 7)
        | 0x64
        | ((s & 1) << 1)
        | if p { 1 } else { 0 }
}

const fn enc_stw_d_postinc(src: u32, base: u32, ucst5: u32, y: u32, s: u32, p: bool) -> u32 {
    ((src & 31) << 23)
        | ((base & 31) << 18)
        | ((ucst5 & 31) << 13)
        | (0xb << 9)
        | ((y & 1) << 7)
        | 0x74
        | ((s & 1) << 1)
        | if p { 1 } else { 0 }
}

const fn enc_callp(insn_addr: u32, target_addr: u32, side: u32, p: bool) -> u32 {
    let disp = (target_addr.wrapping_sub(insn_addr & !31u32) as i32) >> 2;
    (((disp as u32) & 0x001f_ffff) << 7) | 0x10 | ((side & 1) << 1) | if p { 1 } else { 0 }
}

const fn enc_bnop_disp(
    creg: u32,
    z: u32,
    insn_addr: u32,
    target_addr: u32,
    cnt: u32,
    side: u32,
    p: bool,
) -> u32 {
    let disp = (target_addr.wrapping_sub(insn_addr & !31u32) as i32) >> 2;
    ((creg & 7) << 29)
        | ((z & 1) << 28)
        | (((disp as u32) & 0xfff) << 16)
        | ((cnt & 7) << 13)
        | 0x0120
        | ((side & 1) << 1)
        | if p { 1 } else { 0 }
}

const fn enc_b_reg(src2_b: u32, p: bool) -> u32 {
    ((src2_b & 31) << 18) | 0x0362 | if p { 1 } else { 0 }
}

const fn enc_b_irp(p: bool) -> u32 {
    0x0018_00e2 | if p { 1 } else { 0 }
}

const fn enc_mvc_to_ctrl(src2_b: u32, crf_dst: u32, crhi: u32, p: bool) -> u32 {
    ((crf_dst & 31) << 23)
        | ((src2_b & 31) << 18)
        | ((crhi & 31) << 13)
        | 0x03a2
        | if p { 1 } else { 0 }
}

const fn enc_sploop(ii: u32, p: bool) -> u32 {
    (((ii - 1) & 31) << 23) | 0x0003_8000 | if p { 1 } else { 0 }
}

const fn enc_spkernel(kfstg: u32, p: bool) -> u32 {
    ((kfstg & 63) << 22) | 0x0003_4000 | if p { 1 } else { 0 }
}

const fn enc_fp_op(op10: u32, src1: u32, src2: u32, dst: u32, side: u32, x: u32, p: bool) -> u32 {
    ((dst & 31) << 23)
        | ((src2 & 31) << 18)
        | ((src1 & 31) << 13)
        | ((x & 1) << 12)
        | op10
        | ((side & 1) << 1)
        | if p { 1 } else { 0 }
}

fn put_u32(buf: &mut [u8], off: u32, val: u32) {
    let o = off as usize;
    buf[o..o + 4].copy_from_slice(&val.to_le_bytes());
}

fn get_u32(buf: &[u8], off: u32) -> u32 {
    let o = off as usize;
    u32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]])
}

// ---- Minimal Standalone L2 Bus ----

struct SimpleL2Bus {
    l2: Box<[u8; L2_SIZE]>,
}

impl SimpleL2Bus {
    fn from_slice(src: &[u8]) -> Self {
        let mut l2 = vec![0u8; L2_SIZE].into_boxed_slice();
        l2[..src.len()].copy_from_slice(src);
        let l2: Box<[u8; L2_SIZE]> = l2.try_into().expect("L2_SIZE");
        Self { l2 }
    }
}

impl C674xBus for SimpleL2Bus {
    fn l2_ram(&self) -> &[u8] {
        &self.l2[..]
    }

    fn l2_ram_mut(&mut self) -> &mut [u8] {
        &mut self.l2[..]
    }

    fn l2_base(&self) -> u32 {
        L2_BASE
    }

    fn mmio_read(&mut self, _cpu: &mut C674xCpu, _addr: u32, _size: u32) -> u64 {
        0
    }

    fn mmio_write(&mut self, _cpu: &mut C674xCpu, _addr: u32, _size: u32, _val: u64) {}
}

struct CompareResult {
    cpu: Box<C674xCpu>,
    l2: Box<[u8; L2_SIZE]>,
    stats: JitStats,
}

fn run_and_compare_cpu(l2_init: &[u8], entry_pc: u32, cycles: u64) -> CompareResult {
    let mut ref_bus = SimpleL2Bus::from_slice(l2_init);
    let mut ref_cpu = Box::new(C674xCpu::new(L2_BASE));
    ref_cpu.attach_cache(C674xPktCache::new_boxed());
    ref_cpu.pc = entry_pc;
    let ref_rc = ref_cpu.run_cycles(&mut ref_bus, cycles);

    let mut jit_bus = SimpleL2Bus::from_slice(l2_init);
    let mut jit_cpu = Box::new(C674xCpu::new(L2_BASE));
    jit_cpu.attach_cache(C674xPktCache::new_boxed());
    jit_cpu.pc = entry_pc;

    let opts = JitOptions {
        entry_pc,
        verbose: false,
    };
    let mut jit = C674xJit::compile_for_bus(&mut jit_cpu, &jit_bus, &opts)
        .expect("Cranelift JIT compile should succeed");
    let jit_rc = {
        let mut wrapped = JitBusWrapper {
            inner: &mut jit_bus,
            jit: &mut jit,
        };
        jit_cpu.run_cycles(&mut wrapped, cycles)
    };

    assert_eq!(jit_rc, ref_rc, "status mismatch");
    assert_eq!(jit_cpu.status, ref_cpu.status, "cpu.status mismatch");
    assert_eq!(jit_cpu.pc, ref_cpu.pc, "cpu.pc mismatch");
    assert_eq!(jit_cpu.cycle, ref_cpu.cycle, "cpu.cycle mismatch");
    assert_eq!(
        jit_cpu.active_cycles, ref_cpu.active_cycles,
        "cpu.active_cycles mismatch"
    );
    assert_eq!(
        jit_cpu.packets_executed, ref_cpu.packets_executed,
        "cpu.packets_executed mismatch"
    );
    assert_eq!(jit_cpu.gpr, ref_cpu.gpr, "cpu.gpr mismatch");
    assert_eq!(jit_cpu.ctrl, ref_cpu.ctrl, "cpu.ctrl mismatch");
    assert_eq!(jit_bus.l2, ref_bus.l2, "L2 RAM mismatch");

    let stats = jit.stats().clone();
    jit.detach_from_cpu(&mut jit_cpu);
    CompareResult {
        cpu: jit_cpu,
        l2: jit_bus.l2,
        stats,
    }
}

/// 1. Cold compile -> warm in-memory cache hit + SHA-256 key isolation on L2 modification.
#[test]
fn test_jit_cache_and_key_isolation() {
    assert!(jit_supported());
    let mut l2 = vec![0u8; L2_SIZE];
    // Unique marker value so this test image never collides with other tests in the cache.
    put_u32(&mut l2, 0x00, enc_mvk_s(42, 4, 0, false));
    put_u32(&mut l2, 0x04, enc_add_l_ri(8, 4, 5, 0, 0, false));
    put_u32(&mut l2, 0x08, enc_nop(5, false));
    put_u32(&mut l2, 0x100, 0x1357_2468);

    let r1 = run_and_compare_cpu(&l2, L2_BASE, 7);
    assert!(!r1.stats.cache_hit);
    assert!(!r1.stats.dirty);
    assert!(r1.stats.packets_compiled >= 3);
    assert_eq!(r1.cpu.gpr[usize::from(reg_a(5))], 50);

    // Second attach with identical L2 must be a warm cache hit with identical SHA-256 key.
    let r2 = run_and_compare_cpu(&l2, L2_BASE, 7);
    assert!(r2.stats.cache_hit);
    assert_eq!(r1.stats.cache_key, r2.stats.cache_key);
    assert_eq!(r2.cpu.gpr[usize::from(reg_a(5))], 50);

    // Change immediate 42 -> 99: cache key must change and recompile cleanly.
    put_u32(&mut l2, 0x00, enc_mvk_s(99, 4, 0, false));
    let r3 = run_and_compare_cpu(&l2, L2_BASE, 7);
    assert!(!r3.stats.cache_hit);
    assert_ne!(r1.stats.cache_key, r3.stats.cache_key);
    assert_eq!(r3.cpu.gpr[usize::from(reg_a(5))], 107);
}

/// 2. Superblock, VLIW parallel swap, E1/E2/E4/E5 latencies, and hot CALLP + B B3 leaf stub.
#[test]
fn test_jit_superblock_vliw_and_leaf() {
    let mut l2 = vec![0u8; L2_SIZE];
    let mut pc = 0u32;
    let leaf_off = 0x200u32;

    // Leaf subroutine at L2_BASE + 0x200: A4 = A4 + 7; B B3; NOP 5
    put_u32(&mut l2, leaf_off, enc_b_reg(3, true));
    put_u32(&mut l2, leaf_off + 0x04, enc_add_l_ri(7, 4, 4, 0, 0, false));
    put_u32(&mut l2, leaf_off + 0x08, enc_nop(5, false));

    // Setup A1=10, B2=20
    put_u32(&mut l2, pc, enc_mvk_s(10, 1, 0, true));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvk_s(20, 2, 1, false));
    pc += 4;
    // Parallel swap A1 <-> B2 (reads old values simultaneously!)
    put_u32(&mut l2, pc, enc_mv_l(2, 1, 0, 1, true));
    pc += 4;
    put_u32(&mut l2, pc, enc_mv_l(1, 2, 1, 1, false));
    pc += 4;
    // E2 MPY, E4 MPY32, E5 LDW/STW
    put_u32(&mut l2, pc, enc_mvk_s(1, 4, 0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mpy_m(1, 2, 6, 0, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mpy32_m(1, 2, 7, 0, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvk_s(0x1000, 4, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvkh_s(0x1180, 4, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_stw_d(6, 4, 0, 1, 0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_ldw_d(4, 0, 8, 1, 0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_nop(5, false));
    pc += 4;

    for _ in 0..5 {
        put_u32(
            &mut l2,
            pc,
            enc_callp(L2_BASE + pc, L2_BASE + leaf_off, 1, false),
        );
        pc += 4;
    }
    put_u32(&mut l2, pc, enc_nop(5, false));

    let res = run_and_compare_cpu(&l2, L2_BASE, 90);
    assert!(!res.stats.dirty);
    assert_eq!(res.cpu.gpr[usize::from(reg_a(1))], 20);
    assert_eq!(res.cpu.gpr[usize::from(reg_b(2))], 10);
    assert_eq!(res.cpu.gpr[usize::from(reg_a(6))], 200);
    assert_eq!(res.cpu.gpr[usize::from(reg_a(7))], 200);
    assert_eq!(res.cpu.gpr[usize::from(reg_a(8))], 200);
    assert_eq!(res.cpu.gpr[usize::from(reg_a(4))], 1 + 5 * 7);
    assert_eq!(get_u32(&res.l2[..], 0x1000), 200);
}

/// 3. SPLOOP (ii=6 scalar pipeline + FP normal & subnormal bailout).
#[test]
fn test_jit_sploop_fp_and_subnormal() {
    let mut l2 = vec![0u8; L2_SIZE];
    for i in 0..8u32 {
        #[allow(clippy::cast_precision_loss)]
        let f = ((i + 1) as f32) * 1.5f32;
        put_u32(&mut l2, 0x1000 + i * 4, f.to_bits());
    }

    let mut pc = 0u32;
    put_u32(&mut l2, pc, enc_mvk_s(8, 0, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvc_to_ctrl(0, 13, 0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvk_s(0x1000, 4, 0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvkh_s(0x1180, 4, 0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvk_s(0x1100, 4, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvkh_s(0x1180, 4, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvk_s(0, 5, 0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvkh_s(0x4000, 5, 0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_sploop(6, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_ldw_d_postinc(4, 1, 6, 0, 0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_nop(4, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_fp_op(0x0e00, 6, 5, 7, 0, 0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_nop(3, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_stw_d_postinc(7, 4, 1, 1, 0, true));
    pc += 4;
    put_u32(&mut l2, pc, enc_spkernel(0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_nop(5, false));

    let res = run_and_compare_cpu(&l2, L2_BASE, 120);
    assert!(res.stats.sploops_compiled >= 1);
    assert!(!res.stats.dirty);
    for i in 0..8u32 {
        #[allow(clippy::cast_precision_loss)]
        let expected = (((i + 1) as f32) * 3.0f32).to_bits();
        assert_eq!(get_u32(&res.l2[..], 0x1100 + i * 4), expected);
    }

    // Inject a subnormal SP input (0x0000_0001) at index 4 to exercise FP slow-path bailout.
    put_u32(&mut l2, 0x1000 + 4 * 4, 0x0000_0001);
    let res2 = run_and_compare_cpu(&l2, L2_BASE, 120);
    assert!(!res2.stats.dirty);
    assert_eq!(get_u32(&res2.l2[..], 0x1100 + 4 * 4), 0);
}

/// 4. Non-default FADCR rounding mode fallback (RTZ vs RNE).
#[test]
fn test_jit_fp_rounding_fallback() {
    let mut l2 = vec![0u8; L2_SIZE];
    let mut pc = 0u32;

    put_u32(&mut l2, pc, enc_mvk_s(0, 4, 0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvkh_s(0x3f80, 4, 0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvk_s(0, 5, 0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvkh_s(0x33c0, 5, 0, false));
    pc += 4;
    // FADCR (crf=18, crhi=0) = 0x0200 (round toward zero on side 1)
    put_u32(&mut l2, pc, enc_mvk_s(0x0200, 1, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvc_to_ctrl(1, 18, 0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_nop(2, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_fp_op(0x0218, 4, 5, 6, 0, 0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_nop(5, false));

    let res = run_and_compare_cpu(&l2, L2_BASE, 25);
    assert_eq!(res.cpu.gpr[usize::from(reg_a(6))], 0x3f80_0000);
}

/// 5. IDLE + PDCCMD Supervisor MEGPD + `Timer64P2` INT4 wakeup + B IRP + DINT/RINT.
#[test]
fn test_jit_idle_int4_and_birp() {
    let mut l2 = vec![0u8; L2_SIZE];
    // INT4 vector at L2_BASE + 0x0080: increment A10, B IRP, NOP 5
    put_u32(&mut l2, 0x0080, enc_add_l_ri(1, 10, 10, 0, 0, false));
    put_u32(&mut l2, 0x0084, enc_b_irp(false));
    put_u32(&mut l2, 0x0088, enc_nop(5, false));

    let mut pc = 0x400u32;
    put_u32(&mut l2, pc, enc_mvk_s(0x0012, 1, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvc_to_ctrl(1, 4, 0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvk_s(1, 1, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvc_to_ctrl(1, 1, 0, false));
    pc += 4;
    put_u32(
        &mut l2,
        pc,
        enc_mvk_s((DSP_PDCCMD_ADDR & 0xffff) as i16, 4, 1, false),
    );
    pc += 4;
    put_u32(
        &mut l2,
        pc,
        enc_mvkh_s((DSP_PDCCMD_ADDR >> 16) as u16, 4, 1, false),
    );
    pc += 4;
    put_u32(&mut l2, pc, enc_mvk_s(0, 5, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvkh_s(0x0001, 5, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_stw_d(5, 4, 0, 1, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_idle());
    pc += 4;
    put_u32(&mut l2, pc, enc_dint());
    pc += 4;
    put_u32(&mut l2, pc, enc_add_l_ri(5, 11, 11, 0, 0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_rint());
    pc += 4;
    let stop_pc = L2_BASE + pc;
    put_u32(&mut l2, pc, enc_nop(5, false));

    let setup_board = |b: &mut DspBoard| {
        b.load_l2(&l2);
        b.mmio_write(DSP_INTC_BASE + 0x104, 4, 0x0000_0019);
        b.state.timer2_prescale = 1;
        b.mmio_write(DSP_TIMER2_BASE + 0x18, 4, 500);
        b.mmio_write(DSP_TIMER2_BASE + 0x24, 4, 1);
        b.mmio_write(DSP_TIMER2_BASE + 0x44, 4, 1);
        b.mmio_write(DSP_TIMER2_BASE + 0x20, 4, 0x80);
        b.cpu.pc = L2_BASE + 0x400;
        b.cpu.ctrl[C674xCtrlReg::Istp.idx()] = L2_BASE;
        b.state.target_min_int5 = 0;
        b.state.max_cycles = 2000;
        b.state.stop_on_breakpoint = true;
        b.state.breakpoint_pc = stop_pc;
    };

    let mut ref_b = DspBoard::new_boxed();
    setup_board(&mut ref_b);
    ref_b.run();

    let mut jit_b = DspBoard::new_boxed();
    setup_board(&mut jit_b);
    let opts = JitOptions {
        entry_pc: L2_BASE + 0x400,
        verbose: false,
    };
    let mut jit = C674xJit::attach_dsp_board(&mut jit_b, &opts).expect("attach jit");
    jit_b.run_with_aot(Some(&mut jit));

    assert_eq!(jit_b.cpu.gpr[usize::from(reg_a(10))], 1);
    assert_eq!(jit_b.cpu.gpr[usize::from(reg_a(11))], 5);
    assert!(jit_b.state.megpd_sleep_cycles > 0);
    assert_eq!(
        jit_b.state.megpd_sleep_cycles,
        ref_b.state.megpd_sleep_cycles
    );
    assert_eq!(jit_b.cpu.cycle, ref_b.cpu.cycle);
    assert_eq!(jit_b.cpu.active_cycles, ref_b.cpu.active_cycles);
    assert_eq!(
        jit_b.cpu.gpr[usize::from(reg_a(10))],
        ref_b.cpu.gpr[usize::from(reg_a(10))]
    );
    assert_eq!(
        jit_b.cpu.gpr[usize::from(reg_a(11))],
        ref_b.cpu.gpr[usize::from(reg_a(11))]
    );
}

/// 6. EMIFA CS2 write-guard fault inside JIT.
#[test]
fn test_jit_emifa_write_guard() {
    let mut l2 = vec![0u8; L2_SIZE];
    let mut pc = 0u32;
    put_u32(&mut l2, pc, enc_mvk_s(0, 4, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvkh_s(0x6000, 4, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvk_s(0x1234, 5, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_stw_d(5, 4, 0, 1, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_nop(5, false));

    let mut ref_b = DspBoard::new_boxed();
    ref_b.load_l2(&l2);
    ref_b.cpu.pc = L2_BASE;
    ref_b.state.target_min_int5 = 0;
    ref_b.state.max_cycles = 50;
    ref_b.run();

    let mut jit_b = DspBoard::new_boxed();
    jit_b.load_l2(&l2);
    jit_b.cpu.pc = L2_BASE;
    jit_b.state.target_min_int5 = 0;
    jit_b.state.max_cycles = 50;
    let opts = JitOptions {
        entry_pc: L2_BASE,
        verbose: false,
    };
    let mut jit = C674xJit::attach_dsp_board(&mut jit_b, &opts).expect("attach jit");
    jit_b.run_with_aot(Some(&mut jit));

    assert_eq!(ref_b.cpu.status, C674xStatus::FaultFlashWrite as u8);
    assert_eq!(jit_b.cpu.status, ref_b.cpu.status);
    assert_eq!(jit_b.state.emifa_sbl_faults, 1);
    assert_eq!(jit_b.cpu.cycle, ref_b.cpu.cycle);
    assert_eq!(jit_b.cpu.fault_addr, ref_b.cpu.fault_addr);
}

/// 7. Adjacent .bss write (no false invalidation), true SMC overwrite,
///    interpreter-only SMC cache invalidation, fetch-packet word-7 header SMC,
///    and cacheless CPU E1 writeback preservation (Parts A–E).
#[test]
#[allow(clippy::too_many_lines)]
fn test_jit_smc_and_adjacent_bss() {
    let mut l2 = vec![0u8; L2_SIZE];

    // Part A: write to adjacent .bss word in same 512-byte page -> dirty MUST stay false!
    let bss_off = 0x100u32;
    let mut pc = 0u32;
    put_u32(&mut l2, pc, enc_mvk_s(bss_off as i16, 4, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvkh_s(0x1180, 4, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvk_s(0x5a5a, 5, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_stw_d(5, 4, 0, 1, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_nop(5, false));

    let res_a = run_and_compare_cpu(&l2, L2_BASE, 10);
    assert!(!res_a.stats.dirty);
    assert_eq!(get_u32(&res_a.l2[..], bss_off), 0x5a5a);

    // Part B: overwrite a compiled instruction word ahead of PC -> dirty MUST become true
    // and newly written MVK 77, A9 MUST execute via fallback!
    l2.fill(0);
    pc = 0;
    let smc_off = 0x20u32;
    let new_insn = enc_mvk_s(77, 9, 0, false);
    put_u32(&mut l2, pc, enc_mvk_s(smc_off as i16, 4, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvkh_s(0x1180, 4, 1, false));
    pc += 4;
    put_u32(
        &mut l2,
        pc,
        enc_mvk_s((new_insn & 0xffff) as i16, 5, 1, false),
    );
    pc += 4;
    put_u32(
        &mut l2,
        pc,
        enc_mvkh_s((new_insn >> 16) as u16, 5, 1, false),
    );
    pc += 4;
    put_u32(&mut l2, pc, enc_stw_d(5, 4, 0, 1, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_nop(3, false));
    pc += 4;
    assert!(pc <= smc_off);
    while pc < smc_off {
        put_u32(&mut l2, pc, enc_nop(1, false));
        pc += 4;
    }
    put_u32(&mut l2, smc_off, enc_mvk_s(11, 9, 0, false));
    put_u32(&mut l2, smc_off + 4, enc_nop(5, false));

    let res_b = run_and_compare_cpu(&l2, L2_BASE, 20);
    assert!(res_b.stats.dirty);
    assert_eq!(res_b.cpu.gpr[usize::from(reg_a(9))], 77);

    // Part C: JIT store overwriting code previously executed ONLY via interpreter fallback
    // (outside static discovery) MUST invalidate the interpreter packet cache!
    l2.fill(0);
    let dyn_off = 0x2000u32;
    let ret1_off = 0x40u32;
    let ret2_off = 0x60u32;
    let ptr_off = 0x1000u32;
    put_u32(&mut l2, ptr_off, L2_BASE + dyn_off);
    put_u32(&mut l2, dyn_off, enc_mvk_s(11, 9, 0, false));
    put_u32(&mut l2, dyn_off + 0x04, enc_b_reg(3, false));
    put_u32(&mut l2, dyn_off + 0x08, enc_nop(5, false));

    pc = 0;
    put_u32(&mut l2, pc, enc_mvk_s(ptr_off as i16, 4, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvkh_s(0x1180, 4, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_ldw_d(4, 0, 0, 1, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvk_s(ret1_off as i16, 3, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvkh_s(0x1180, 3, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_nop(4, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_b_reg(0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_nop(5, false));
    pc += 4;
    assert!(pc <= ret1_off);

    pc = ret1_off;
    put_u32(
        &mut l2,
        pc,
        enc_mvk_s((new_insn & 0xffff) as i16, 5, 1, false),
    );
    pc += 4;
    put_u32(
        &mut l2,
        pc,
        enc_mvkh_s((new_insn >> 16) as u16, 5, 1, false),
    );
    pc += 4;
    put_u32(&mut l2, pc, enc_stw_d(5, 0, 0, 1, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvk_s(ret2_off as i16, 3, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvkh_s(0x1180, 3, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_b_reg(0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_nop(5, false));
    pc += 4;
    assert!(pc <= ret2_off);
    put_u32(&mut l2, ret2_off, enc_nop(5, false));

    let res_c = run_and_compare_cpu(&l2, L2_BASE, 60);
    assert_eq!(res_c.cpu.gpr[usize::from(reg_a(9))], 77);

    // Part D: turning word 7 (offset 28) of a discovered fetch packet from an ordinary word
    // into a compact-packet header (0xe040_0000) MUST invalidate JIT!
    l2.fill(0);
    put_u32(&mut l2, 0x00, enc_callp(0x00, 0x20, 0, false));
    put_u32(&mut l2, 0x04, enc_mvk_s(42, 9, 0, false));
    pc = 0x20;
    put_u32(&mut l2, pc, enc_mvk_s(0x001c, 4, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvkh_s(0x1180, 4, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvk_s(0x0000, 5, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvkh_s(0xe040, 5, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_stw_d(5, 4, 0, 1, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvk_s(0, 9, 0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_nop(4, false));

    let res_d = run_and_compare_cpu(&l2, L2_BASE, 25);
    assert!(res_d.stats.dirty);

    // Part E: cacheless CPU (cpu.cache == None) preserves pending E1 writebacks identically.
    l2.fill(0);
    put_u32(&mut l2, 0x00, enc_mvk_s(8, 0, 1, false));
    put_u32(&mut l2, 0x04, enc_mvc_to_ctrl(0, 13, 0, false));
    put_u32(&mut l2, 0x08, enc_nop(4, false));

    let mut ref_nc_bus = SimpleL2Bus::from_slice(&l2);
    let mut ref_nc = Box::new(C674xCpu::new(L2_BASE));
    ref_nc.pc = L2_BASE;
    assert_eq!(ref_nc.run_cycles(&mut ref_nc_bus, 1), C674xStatus::Ok);

    let mut jit_nc_bus = SimpleL2Bus::from_slice(&l2);
    let mut jit_nc = Box::new(C674xCpu::new(L2_BASE));
    jit_nc.pc = L2_BASE;
    let opts = JitOptions {
        entry_pc: L2_BASE,
        verbose: false,
    };
    let mut jit = C674xJit::compile_for_bus(&mut jit_nc, &jit_nc_bus, &opts).expect("compile");
    let rc_nc = {
        let mut wrapped = JitBusWrapper {
            inner: &mut jit_nc_bus,
            jit: &mut jit,
        };
        jit_nc.run_cycles(&mut wrapped, 1)
    };
    assert_eq!(rc_nc, C674xStatus::Ok);
    assert_eq!(ref_nc.gpr[usize::from(reg_b(0))], 0);
    assert_eq!(jit_nc.gpr[usize::from(reg_b(0))], 0);
    assert_eq!(jit_nc.gpr, ref_nc.gpr);
}

/// 8. AMR != 0 circular addressing fallback & clean re-entry into JIT.
#[test]
fn test_jit_amr_circular_fallback() {
    let mut l2 = vec![0u8; L2_SIZE];
    put_u32(&mut l2, 0x1000, 101);
    put_u32(&mut l2, 0x1004, 102);
    put_u32(&mut l2, 0x1008, 103);
    put_u32(&mut l2, 0x100c, 104);

    let mut pc = 0u32;
    put_u32(&mut l2, pc, enc_mvk_s(0x0001, 1, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvkh_s(0x0003, 1, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvc_to_ctrl(1, 0, 0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvk_s(0x100c, 4, 0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvkh_s(0x1180, 4, 0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_ldw_d_postinc(4, 1, 6, 0, 0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_ldw_d_postinc(4, 1, 7, 0, 0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvk_s(0, 1, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvc_to_ctrl(1, 0, 0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_nop(5, false));

    let res = run_and_compare_cpu(&l2, L2_BASE, 20);
    assert!(!res.stats.dirty);
    assert_eq!(res.cpu.gpr[usize::from(reg_a(6))], 104);
    assert_eq!(res.cpu.gpr[usize::from(reg_a(7))], 101);
    assert_eq!(res.cpu.gpr[usize::from(reg_a(4))], 0x1180_1004);
}

/// 9. Double-precision (6/7-cycle split latency) writeback landing inside straight-line superblock.
#[test]
fn test_jit_dp_latency_into_superblock() {
    let mut l2 = vec![0u8; L2_SIZE];
    let mut pc = 0u32;

    put_u32(&mut l2, pc, enc_mvk_s(0, 0, 0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvk_s(0, 1, 0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvkh_s(0x3ff8, 1, 0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvk_s(0, 2, 0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvk_s(0, 3, 0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvkh_s(0x4002, 3, 0, false));
    pc += 4;
    // ADDDP.L1 A1:A0, A3:A2, A5:A4 (COLD32, split latency 6/7)
    put_u32(&mut l2, pc, (4 << 23) | (2 << 18) | 0x0318);
    pc += 4;
    put_u32(&mut l2, pc, enc_mvk_s(1, 6, 0, false));
    pc += 4;
    for _ in 0..6 {
        // Use .S1 so the 6-cycle filler does not collide with ADDDP.L1's .L1 writeback on E6/E7.
        put_u32(&mut l2, pc, (6 << 23) | (6 << 18) | (1 << 13) | 0x01a0);
        pc += 4;
    }
    // ADD.L1 A5, A6, A7 -> 0x400e_0000 + 7 = 0x400e_0007
    put_u32(&mut l2, pc, (7 << 23) | (6 << 18) | (5 << 13) | 0x0078);
    pc += 4;
    put_u32(&mut l2, pc, enc_nop(5, false));

    let res = run_and_compare_cpu(&l2, L2_BASE, 25);
    assert!(!res.stats.dirty);
    assert_eq!(res.cpu.gpr[usize::from(reg_a(5))], 0x400e_0000);
    assert_eq!(res.cpu.gpr[usize::from(reg_a(7))], 0x400e_0007);
}

/// 10. Guarded PC trap fires identically in interpreter and Cranelift JIT.
#[test]
fn test_jit_guarded_pc_trap() {
    let mut l2 = vec![0u8; L2_SIZE];
    let mut pc = 0u32;
    put_u32(&mut l2, pc, enc_mvk_s(1, 4, 0, false));
    pc += 4;
    let guarded_pc = L2_BASE + pc;
    put_u32(&mut l2, pc, enc_add_l_ri(2, 4, 4, 0, 0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_nop(5, false));

    let mut ref_b = DspBoard::new_boxed();
    ref_b.load_l2(&l2);
    ref_b.cpu.pc = L2_BASE;
    ref_b.set_dvs_writer_pcs(&[guarded_pc]);
    ref_b.state.target_min_int5 = 0;
    ref_b.state.max_cycles = 50;
    let ref_st = ref_b.run();

    let mut jit_b = DspBoard::new_boxed();
    jit_b.load_l2(&l2);
    jit_b.cpu.pc = L2_BASE;
    jit_b.set_dvs_writer_pcs(&[guarded_pc]);
    jit_b.state.target_min_int5 = 0;
    jit_b.state.max_cycles = 50;
    let opts = JitOptions {
        entry_pc: L2_BASE,
        verbose: false,
    };
    let mut jit = C674xJit::attach_dsp_board(&mut jit_b, &opts).expect("attach jit");
    let jit_st = jit_b.run_with_aot(Some(&mut jit));

    assert_eq!(ref_st, C674xStatus::FaultFlashWrite);
    assert_eq!(jit_st, ref_st);
    assert_eq!(jit_b.cpu.cycle, ref_b.cpu.cycle);
    assert_eq!(jit_b.state.dvs_guard_trip, ref_b.state.dvs_guard_trip);
    assert_eq!(jit_b.state.dvs_guard_pc, guarded_pc);
}

/// 11. Tight loop + SPLOOP differential parity and interpreter-vs-Cranelift throughput measurement.
#[test]
#[allow(clippy::too_many_lines)]
fn test_jit_tight_loop_and_sploop_parity_and_throughput() {
    let mut l2 = vec![0u8; L2_SIZE];
    let mut pc = 0u32;

    // A1 = 30_000 loop iterations; B2 = 0 accumulator; loop adds 3 each iteration using BNOP 5.
    put_u32(&mut l2, pc, enc_mvk_s(30_000, 1, 0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvk_s(0, 2, 1, false));
    pc += 4;
    let loop_pc = L2_BASE + pc;
    // [A1] BNOP loop_pc, 5  || ADD -1, A1, A1 || ADD 3, B2, B2
    // creg=4 => A1, z=0 => [A1]
    put_u32(&mut l2, pc, enc_add_l_ri(-1, 1, 1, 0, 0, true));
    pc += 4;
    put_u32(&mut l2, pc, enc_add_l_ri(3, 2, 2, 1, 0, true));
    pc += 4;
    put_u32(
        &mut l2,
        pc,
        enc_bnop_disp(4, 0, L2_BASE + pc, loop_pc, 5, 1, false),
    );
    pc += 4;
    put_u32(&mut l2, pc, enc_nop(5, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_idle());

    let cycles = 200_000u64;

    let mut ref_bus = SimpleL2Bus::from_slice(&l2);
    let mut ref_cpu = Box::new(C674xCpu::new(L2_BASE));
    ref_cpu.attach_cache(C674xPktCache::new_boxed());
    ref_cpu.pc = L2_BASE;
    let t0 = Instant::now();
    let ref_rc = ref_cpu.run_cycles(&mut ref_bus, cycles);
    let interp_dt = t0.elapsed();

    let mut jit_bus = SimpleL2Bus::from_slice(&l2);
    let mut jit_cpu = Box::new(C674xCpu::new(L2_BASE));
    jit_cpu.attach_cache(C674xPktCache::new_boxed());
    jit_cpu.pc = L2_BASE;
    let opts = JitOptions {
        entry_pc: L2_BASE,
        verbose: false,
    };
    let mut jit = C674xJit::compile_for_bus(&mut jit_cpu, &jit_bus, &opts).expect("compile");
    let t1 = Instant::now();
    let jit_rc = {
        let mut wrapped = JitBusWrapper {
            inner: &mut jit_bus,
            jit: &mut jit,
        };
        jit_cpu.run_cycles(&mut wrapped, cycles)
    };
    let jit_dt = t1.elapsed();

    assert_eq!(ref_rc, C674xStatus::FaultIdleDeadlock);
    assert_eq!(jit_rc, ref_rc);
    assert_eq!(jit_cpu.pc, ref_cpu.pc);
    assert_eq!(jit_cpu.cycle, ref_cpu.cycle);
    assert_eq!(jit_cpu.active_cycles, ref_cpu.active_cycles);
    assert_eq!(jit_cpu.packets_executed, ref_cpu.packets_executed);
    assert_eq!(jit_cpu.gpr, ref_cpu.gpr);
    assert_eq!(jit_cpu.gpr[usize::from(reg_b(2))], 30_001 * 3);
    assert!(jit.stats().jit_entries >= 1);
    assert!(!jit.stats().dirty);

    eprintln!(
        "c674x_jit BNOP loop ({} cycles): interp={interp_dt:?} jit={jit_dt:?} entries={} fallbacks={}",
        jit_cpu.cycle,
        jit.stats().jit_entries,
        jit.stats().fallbacks
    );

    // Also benchmark a 50,000-iteration SPLOOP 4 FP/ALU kernel (~200k cycles)
    l2.fill(0);
    pc = 0;
    // B0 = 50_000 (0xc350) -> MVC B0, ILC
    put_u32(&mut l2, pc, enc_mvk_s(0xc350u16 as i16, 0, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvkh_s(0x0000, 0, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvc_to_ctrl(0, 13, 0, false));
    pc += 4;
    // A5 = 1.0f (0x3f80_0000), A6 = 1.0f
    put_u32(&mut l2, pc, enc_mvk_s(0, 5, 0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvkh_s(0x3f80, 5, 0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mv_l(5, 6, 0, 0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_sploop(4, false));
    pc += 4;
    // ADDSP A6, A5, A6 (lat 4) || ADD 1, A4, A4
    put_u32(&mut l2, pc, enc_fp_op(0x0218, 6, 5, 6, 0, 0, true));
    pc += 4;
    put_u32(&mut l2, pc, enc_add_l_ri(1, 4, 4, 1, 1, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_nop(3, true));
    pc += 4;
    put_u32(&mut l2, pc, enc_spkernel(0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_nop(5, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_idle());

    let sl_cycles = 210_000u64;
    let mut ref_sl_bus = SimpleL2Bus::from_slice(&l2);
    let mut ref_sl_cpu = Box::new(C674xCpu::new(L2_BASE));
    ref_sl_cpu.attach_cache(C674xPktCache::new_boxed());
    ref_sl_cpu.pc = L2_BASE;
    let t2 = Instant::now();
    let ref_sl_rc = ref_sl_cpu.run_cycles(&mut ref_sl_bus, sl_cycles);
    let interp_sl_dt = t2.elapsed();

    let mut jit_sl_bus = SimpleL2Bus::from_slice(&l2);
    let mut jit_sl_cpu = Box::new(C674xCpu::new(L2_BASE));
    jit_sl_cpu.attach_cache(C674xPktCache::new_boxed());
    jit_sl_cpu.pc = L2_BASE;
    let mut jit_sl = C674xJit::compile_for_bus(&mut jit_sl_cpu, &jit_sl_bus, &opts).expect("sl");
    let t3 = Instant::now();
    let jit_sl_rc = {
        let mut wrapped = JitBusWrapper {
            inner: &mut jit_sl_bus,
            jit: &mut jit_sl,
        };
        jit_sl_cpu.run_cycles(&mut wrapped, sl_cycles)
    };
    let jit_sl_dt = t3.elapsed();

    assert_eq!(ref_sl_rc, C674xStatus::FaultIdleDeadlock);
    assert_eq!(jit_sl_rc, ref_sl_rc);
    assert_eq!(jit_sl_cpu.pc, ref_sl_cpu.pc);
    assert_eq!(jit_sl_cpu.cycle, ref_sl_cpu.cycle);
    assert_eq!(jit_sl_cpu.gpr, ref_sl_cpu.gpr);
    assert_eq!(jit_sl_cpu.ctrl, ref_sl_cpu.ctrl);
    assert_eq!(jit_sl_cpu.gpr[usize::from(reg_a(6))], 50_001.0f32.to_bits());
    assert!(jit_sl.stats().sploops_compiled >= 1);
    assert!(!jit_sl.stats().dirty);
    eprintln!(
        "c674x_jit SPLOOP 4 ({} cycles): interp={interp_sl_dt:?} jit={jit_sl_dt:?} entries={} fallbacks={}",
        jit_sl_cpu.cycle,
        jit_sl.stats().jit_entries,
        jit_sl.stats().fallbacks
    );
}

#[test]
fn test_jit_mmio_read_reloads_run_limit() {
    struct LimitLoweringBus {
        l2: Vec<u8>,
        reads: u32,
    }

    impl C674xBus for LimitLoweringBus {
        fn l2_ram(&self) -> &[u8] {
            &self.l2
        }

        fn l2_ram_mut(&mut self) -> &mut [u8] {
            &mut self.l2
        }

        fn l2_base(&self) -> u32 {
            L2_BASE
        }

        fn mmio_read(&mut self, cpu: &mut C674xCpu, _addr: u32, _size: u32) -> u64 {
            self.reads += 1;
            // Shorten run_limit just like DspBoardState::uart0_read arming a deferred timed cmd.
            cpu.run_limit = cpu.cycle + 1;
            0x0000_005au64
        }

        fn mmio_write(&mut self, _cpu: &mut C674xCpu, _addr: u32, _size: u32, _val: u64) {}
    }

    if !jit_supported() {
        return;
    }

    // Program: MVKL/MVKH A4 = 0x01c4_2000; LDW *A4[0], A5; NOP 5; NOP 5; NOP 5; IDLE
    let mut l2 = vec![0u8; 4096];
    let mut pc = 0u32;
    put_u32(&mut l2, pc, enc_mvk_s(0x2000, 4, 0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_mvkh_s(0x01c4, 4, 0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_ldw_d(4, 0, 5, 0, 0, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_nop(5, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_nop(5, false));
    pc += 4;
    put_u32(&mut l2, pc, enc_idle());

    let mut ref_bus = LimitLoweringBus {
        l2: l2.clone(),
        reads: 0,
    };
    let mut ref_cpu = Box::new(C674xCpu::new(L2_BASE));
    ref_cpu.attach_cache(C674xPktCache::new_boxed());
    ref_cpu.pc = L2_BASE;
    let ref_rc = ref_cpu.run_cycles(&mut ref_bus, 100);

    let mut jit_bus = LimitLoweringBus { l2, reads: 0 };
    let mut jit_cpu = Box::new(C674xCpu::new(L2_BASE));
    jit_cpu.attach_cache(C674xPktCache::new_boxed());
    jit_cpu.pc = L2_BASE;
    let opts = JitOptions {
        entry_pc: L2_BASE,
        verbose: false,
    };
    let mut jit = C674xJit::compile_for_bus(&mut jit_cpu, &jit_bus, &opts).expect("compile");
    let jit_rc = {
        let mut wrapped = JitBusWrapper {
            inner: &mut jit_bus,
            jit: &mut jit,
        };
        jit_cpu.run_cycles(&mut wrapped, 100)
    };

    assert_eq!(ref_rc, C674xStatus::Ok);
    assert_eq!(jit_rc, ref_rc);
    assert_eq!(jit_bus.reads, 1);
    assert_eq!(ref_bus.reads, 1);
    assert_eq!(jit_cpu.cycle, ref_cpu.cycle);
    assert_eq!(jit_cpu.pc, ref_cpu.pc);
    assert!(jit_cpu.cycle < 10);
}

const fn enc_intsp_l(src2: u32, dst: u32, side: u32, p: bool) -> u32 {
    ((dst & 31) << 23) | ((src2 & 31) << 18) | 0x0958 | ((side & 1) << 1) | if p { 1 } else { 0 }
}

const fn enc_mpysp_m(src1: u32, src2: u32, dst: u32, side: u32, p: bool) -> u32 {
    ((dst & 31) << 23)
        | ((src2 & 31) << 18)
        | ((src1 & 31) << 13)
        | 0x0e00
        | ((side & 1) << 1)
        | if p { 1 } else { 0 }
}

const fn enc_add_s_imm(scst5: i32, src2: u32, dst: u32, side: u32, p: bool) -> u32 {
    ((dst & 31) << 23)
        | ((src2 & 31) << 18)
        | (((scst5 as u32) & 31) << 13)
        | 0x01a0
        | ((side & 1) << 1)
        | if p { 1 } else { 0 }
}

const fn enc_add_d_imm(ucst5: u32, src2: u32, dst: u32, side: u32, p: bool) -> u32 {
    ((dst & 31) << 23)
        | ((src2 & 31) << 18)
        | ((ucst5 & 31) << 13)
        | 0x0940
        | ((side & 1) << 1)
        | if p { 1 } else { 0 }
}

/// 11. Functional-unit write-port & WAW structural hazards match between interpreter and JIT.
#[test]
fn test_jit_write_port_hazards() {
    if !jit_supported() {
        return;
    }

    // 1) INTSP.L2 at i+0 + ADD.L2 at i+3 -> FaultPipeline in both interpreter and JIT
    {
        let mut l2 = vec![0u8; L2_SIZE];
        let mut pc = 0u32;
        put_u32(&mut l2, pc, enc_mvk_s(42, 4, 1, false));
        pc += 4;
        put_u32(&mut l2, pc, enc_mvk_s(10, 6, 1, false));
        pc += 4;
        put_u32(&mut l2, pc, enc_intsp_l(4, 5, 1, false));
        pc += 4;
        put_u32(&mut l2, pc, enc_nop(2, false));
        pc += 4;
        put_u32(&mut l2, pc, enc_add_l_ri(1, 6, 7, 1, 0, false));
        pc += 4;
        put_u32(&mut l2, pc, enc_nop(5, false));
        let res = run_and_compare_cpu(&l2, L2_BASE, 20);
        assert_eq!(res.cpu.status_enum(), C674xStatus::FaultPipeline);
    }

    // 2) MPYSP.M1 at i+0 + MPY.M1 at i+2 -> FaultPipeline in both interpreter and JIT
    {
        let mut l2 = vec![0u8; L2_SIZE];
        let mut pc = 0u32;
        put_u32(&mut l2, pc, enc_mvkh_s(0x4000, 4, 0, false));
        pc += 4;
        put_u32(&mut l2, pc, enc_mvkh_s(0x4040, 5, 0, false));
        pc += 4;
        put_u32(&mut l2, pc, enc_mpysp_m(4, 5, 6, 0, false));
        pc += 4;
        put_u32(&mut l2, pc, enc_nop(1, false));
        pc += 4;
        put_u32(&mut l2, pc, enc_mpy_m(7, 8, 9, 0, 0, false));
        pc += 4;
        put_u32(&mut l2, pc, enc_nop(5, false));
        let res = run_and_compare_cpu(&l2, L2_BASE, 20);
        assert_eq!(res.cpu.status_enum(), C674xStatus::FaultPipeline);
    }

    // 3) LDW.D1T1 at i+0 + ADD.D1 at i+4 -> Ok in both interpreter and JIT (separate T1 port)
    {
        let mut l2 = vec![0u8; L2_SIZE];
        put_u32(&mut l2, 0x1000, 0x1234_5678);
        let mut pc = 0u32;
        put_u32(&mut l2, pc, enc_mvk_s(0x1000, 4, 0, false));
        pc += 4;
        put_u32(&mut l2, pc, enc_mvkh_s(0x1180, 4, 0, false));
        pc += 4;
        put_u32(&mut l2, pc, enc_mvk_s(100, 6, 0, false));
        pc += 4;
        put_u32(&mut l2, pc, enc_ldw_d(4, 0, 5, 0, 0, false));
        pc += 4;
        put_u32(&mut l2, pc, enc_nop(3, false));
        pc += 4;
        put_u32(&mut l2, pc, enc_add_d_imm(7, 6, 8, 0, false));
        pc += 4;
        put_u32(&mut l2, pc, enc_nop(5, false));
        let res = run_and_compare_cpu(&l2, L2_BASE, 20);
        assert_eq!(res.cpu.status_enum(), C674xStatus::Ok);
        assert_eq!(res.cpu.gpr[usize::from(reg_a(5))], 0x1234_5678);
        assert_eq!(res.cpu.gpr[usize::from(reg_a(8))], 107);
    }

    // 4) Cross-unit same-cycle WAW: INTSP.L1 -> A5 at i+0 + ADD.S1 -> A5 at i+3 -> FaultPipeline
    {
        let mut l2 = vec![0u8; L2_SIZE];
        let mut pc = 0u32;
        put_u32(&mut l2, pc, enc_mvk_s(5, 4, 0, false));
        pc += 4;
        put_u32(&mut l2, pc, enc_mvk_s(9, 6, 0, false));
        pc += 4;
        put_u32(&mut l2, pc, enc_intsp_l(4, 5, 0, false));
        pc += 4;
        put_u32(&mut l2, pc, enc_nop(2, false));
        pc += 4;
        put_u32(&mut l2, pc, enc_add_s_imm(1, 6, 5, 0, false));
        pc += 4;
        put_u32(&mut l2, pc, enc_nop(5, false));
        let res = run_and_compare_cpu(&l2, L2_BASE, 20);
        assert_eq!(res.cpu.status_enum(), C674xStatus::FaultPipeline);
    }

    // 5) Same-packet E1 WAW: ADD.L1 -> A5 || ADD.S1 -> A5 -> FaultPipeline
    {
        let mut l2 = vec![0u8; L2_SIZE];
        let mut pc = 0u32;
        put_u32(&mut l2, pc, enc_mvk_s(10, 4, 0, false));
        pc += 4;
        put_u32(&mut l2, pc, enc_add_l_ri(1, 4, 5, 0, 0, true));
        pc += 4;
        put_u32(&mut l2, pc, enc_add_s_imm(2, 4, 5, 0, false));
        pc += 4;
        put_u32(&mut l2, pc, enc_nop(5, false));
        let res = run_and_compare_cpu(&l2, L2_BASE, 12);
        assert_eq!(res.cpu.status_enum(), C674xStatus::FaultPipeline);
    }
}
