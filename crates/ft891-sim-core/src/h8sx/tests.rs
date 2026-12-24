//! Unit tests for the `H8SX/1653` CPU core, covering base H8/300H and H8SX
//! instruction semantics, `DAS`, [`H8sxCpu::clone()`], and streaming [`ObsSink`].

extern crate std;

use std::boxed::Box;
use std::vec;

use super::{
    ADDR_MASK, CCR_C, CCR_H, CCR_N, CCR_V, CCR_Z, H8sxBus, H8sxCpu, H8sxStatus, read8, read16,
    read32, write8, write32,
};

#[cfg(feature = "observer")]
use super::{
    H8sxObserver, OBS_FLAG_DELAY_SLOT, OBS_WATCH_CONTROL, OBS_WATCH_CONTROL_ALL, OBS_WATCH_DEST,
    OBS_WATCH_EXC, OBS_WATCH_READ, OBS_WATCH_VECTOR, OBS_WATCH_WRITE, ObsBoard, ObsEvent,
    ObsEventKind, ObsRule,
};

const MEM_SIZE: usize = 0x10000;

struct FlatMem {
    low: Box<[u8]>,  // 0x000000..0x00ffff
    high: Box<[u8]>, // 0xff0000..0xffffff
    use_fast16: bool,
    use_fast_slices: bool,
}

impl FlatMem {
    fn new() -> Self {
        Self {
            low: vec![0; MEM_SIZE].into_boxed_slice(),
            high: vec![0; MEM_SIZE].into_boxed_slice(),
            use_fast16: false,
            use_fast_slices: false,
        }
    }

    fn load_code(&mut self, addr: u32, bytes: &[u8]) {
        for (i, &b) in bytes.iter().enumerate() {
            self.write8(addr + i as u32, b);
        }
    }
}

impl H8sxBus for FlatMem {
    fn read8(&mut self, addr: u32) -> u8 {
        let addr = addr & ADDR_MASK;
        if (addr as usize) < MEM_SIZE {
            self.low[addr as usize]
        } else if addr >= 0x00ff_0000 {
            self.high[(addr - 0x00ff_0000) as usize]
        } else {
            0xff
        }
    }

    fn write8(&mut self, addr: u32, val: u8) {
        let addr = addr & ADDR_MASK;
        if (addr as usize) < MEM_SIZE {
            self.low[addr as usize] = val;
        } else if addr >= 0x00ff_0000 {
            self.high[(addr - 0x00ff_0000) as usize] = val;
        }
    }

    fn read16(&mut self, addr: u32) -> u16 {
        if self.use_fast16 {
            let hi = u16::from(self.read8(addr));
            let lo = u16::from(self.read8(addr.wrapping_add(1) & ADDR_MASK));
            (hi << 8) | lo
        } else {
            let hi = u16::from(self.read8(addr & ADDR_MASK));
            let lo = u16::from(self.read8(addr.wrapping_add(1) & ADDR_MASK));
            (hi << 8) | lo
        }
    }

    fn write16(&mut self, addr: u32, val: u16) {
        if self.use_fast16 {
            self.write8(addr, (val >> 8) as u8);
            self.write8(addr.wrapping_add(1) & ADDR_MASK, (val & 0xff) as u8);
        } else {
            self.write8(addr & ADDR_MASK, (val >> 8) as u8);
            self.write8(addr.wrapping_add(1) & ADDR_MASK, (val & 0xff) as u8);
        }
    }

    fn fast_flash(&self) -> Option<&[u8]> {
        if self.use_fast_slices {
            Some(&self.low)
        } else {
            None
        }
    }

    fn fast_ram(&mut self) -> Option<(u32, &mut [u8], u32, u32)> {
        if self.use_fast_slices {
            Some((0x00ff_2000, &mut self.high[0x2000..0xc000], 0, 0))
        } else {
            None
        }
    }
}

fn setup(start_pc: u32) -> (H8sxCpu, FlatMem) {
    let mut m = FlatMem::new();
    let mut c = H8sxCpu::new();
    write32(&mut m, 0, start_pc);
    c.reset(&mut m);
    c.er[7] = 0x0000_fff0;
    (c, m)
}

#[test]
fn test_alu_and_flags() {
    let prog: &[u8] = &[
        0xf8, 0x7f, // mov.b #0x7f, r0l
        0x88, 0x01, // add.b #0x01, r0l -> 0x80 (H=1,N=1,V=1,C=0,Z=0)
        0x0c, 0x89, // mov.b r0l, r1l
        0xf9, 0x99, // mov.b #0x99, r1l
        0x89, 0x01, // add.b #0x01, r1l -> 0x9a
        0x0f, 0x09, // daa r1l -> 0x00, C=1, Z=1
        0x01, 0x80, // sleep
    ];
    let (mut c, mut m) = setup(0x0100);
    m.load_code(0x0100, prog);

    assert_eq!(c.step(&mut m), H8sxStatus::Ok);
    assert_eq!(c.get_r8(8), 0x7f);

    assert_eq!(c.step(&mut m), H8sxStatus::Ok);
    assert_eq!(c.get_r8(8), 0x80);
    assert_eq!(
        c.ccr & (CCR_H | CCR_N | CCR_Z | CCR_V | CCR_C),
        CCR_H | CCR_N | CCR_V
    );

    assert_eq!(c.run(&mut m, 10), 5);
    assert_eq!(c.status, H8sxStatus::Sleep);
    assert_eq!(c.get_r8(9), 0x00);
    assert_eq!(c.ccr & (CCR_Z | CCR_C), CCR_Z | CCR_C);
}

#[test]
fn test_daa_all_bcd_pairs() {
    let prog: &[u8] = &[
        0x08, 0x98, // add.b r1l, r0l
        0x0f, 0x08, // daa r0l
        0x01, 0x80, // sleep
    ];
    let (mut c, mut m) = setup(0x0100);
    m.load_code(0x0100, prog);
    for a in 0u32..100 {
        for b in 0u32..100 {
            let ba = (((a / 10) << 4) | (a % 10)) as u8;
            let bb = (((b / 10) << 4) | (b % 10)) as u8;
            let sum = a + b;
            let exp = ((((sum % 100) / 10) << 4) | (sum % 10)) as u8;
            c.reset(&mut m);
            c.er[7] = 0x0000_fff0;
            c.set_r8(8, ba);
            c.set_r8(9, bb);
            c.run(&mut m, 10);
            assert_eq!(c.get_r8(8), exp, "a={a} b={b}");
            assert_eq!((c.ccr & CCR_C) != 0, sum >= 100, "carry a={a} b={b}");
        }
    }
}

#[test]
fn test_das_all_bcd_pairs() {
    let prog: &[u8] = &[
        0x18, 0x98, // sub.b r1l, r0l
        0x1f, 0x08, // das r0l
        0x01, 0x80, // sleep
    ];
    let (mut c, mut m) = setup(0x0100);
    m.load_code(0x0100, prog);
    for a in 0u32..100 {
        for b in 0u32..100 {
            let ba = (((a / 10) << 4) | (a % 10)) as u8;
            let bb = (((b / 10) << 4) | (b % 10)) as u8;
            let diff = (a + 100 - b) % 100;
            let exp = (((diff / 10) << 4) | (diff % 10)) as u8;
            c.reset(&mut m);
            c.er[7] = 0x0000_fff0;
            c.set_r8(8, ba);
            c.set_r8(9, bb);
            c.run(&mut m, 10);
            assert_eq!(c.get_r8(8), exp, "a={a} b={b}");
            assert_eq!((c.ccr & CCR_C) != 0, a < b, "borrow a={a} b={b}");
        }
    }
}

#[test]
fn test_mul_div_shifts_and_bitops() {
    let prog: &[u8] = &[
        0xf8, 0x0a, // mov.b #10, r0l
        0xf0, 0x23, // mov.b #35, r0h
        0x50, 0x00, // mulxu.b r0h, r0 -> r0 = 350 (0x015e)
        0xf9, 0x0a, // mov.b #10, r1l
        0x51, 0x90, // divxu.b r1l, r0 -> q=35(0x23) in r0l, rem=0 in r0h
        0x10, 0x48, // shll.b #2, r0l -> 0x8c
        0x70, 0x08, // bset #0, r0l -> 0x8d
        0x72, 0x78, // bclr #7, r0l -> 0x0d
        0x73, 0x28, // btst #2, r0l -> bit 2 is 1 -> Z=0
        0x77, 0x38, // bld #3, r0l -> bit 3 is 1 -> C=1
        0x01, 0x80, // sleep
    ];
    let (mut c, mut m) = setup(0x0100);
    m.load_code(0x0100, prog);
    c.run(&mut m, 32);
    assert_eq!(c.status, H8sxStatus::Sleep);
    assert_eq!(c.get_r8(8), 0x0d);
    assert_eq!(c.ccr & CCR_Z, 0);
    assert_eq!(c.ccr & CCR_C, CCR_C);
}

#[test]
fn test_h8sx_extensions_and_stack() {
    let prog: &[u8] = &[
        // 0x0100: mov.b #0x12, @0xff2000:32
        0x01, 0x7d, 0x48, 0x12, 0x00, 0xff, 0x20, 0x00,
        // 0x0108: bset #3, @0xff2000:32 -> 0x1a
        0x6a, 0x38, 0x00, 0xff, 0x20, 0x00, 0x70, 0x30,
        // 0x0110: mov.w #0xabcd, @0xff2002:32
        0x79, 0x74, 0xab, 0xcd, 0x48, 0x00, 0x00, 0xff, 0x20, 0x02,
        // 0x011a: mov.l #0x11223344, @0xff2004:32
        0x7a, 0x74, 0x11, 0x22, 0x33, 0x44, 0x48, 0x00, 0x00, 0xff, 0x20, 0x04,
        // 0x0126: mov.b #5, r0l; mova/w.l @(0x1000:16, r0.w), er1 -> 0x100a
        0xf0, 0x00, 0xf8, 0x05, 0x78, 0x09, 0x7a, 0xb9, 0x10, 0x00,
        // 0x0130: jsr @0x000200:24
        0x5e, 0x00, 0x02, 0x00,
        // 0x0134: bra/s +4 (delay slot sets r2l=0x55, skips mov.b #0x99,r2l)
        0x40, 0x05, 0xfa, 0x55, 0xfa, 0x99, // 0x013a: sleep
        0x01, 0x80,
    ];
    let sub: &[u8] = &[
        0x01, 0x10, 0x6d, 0xf4, // stm.l er4-er5, @-sp
        0x7a, 0x04, 0xde, 0xad, 0xbe, 0xef, 0x7a, 0x05, 0xba, 0xad, 0xf0, 0x0d, 0x54,
        0x15, // rts/l er4-er5
    ];
    let (mut c, mut m) = setup(0x0100);
    c.er[4] = 0x1234_5678;
    c.er[5] = 0x9abc_def0;
    m.load_code(0x0100, prog);
    m.load_code(0x0200, sub);

    c.run(&mut m, 64);
    assert_eq!(c.status, H8sxStatus::Sleep);
    assert_eq!(read8(&mut m, 0x00ff_2000), 0x1a);
    assert_eq!(read16(&mut m, 0x00ff_2002), 0xabcd);
    assert_eq!(read32(&mut m, 0x00ff_2004), 0x1122_3344);
    assert_eq!(c.er[1], 0x100a);
    assert_eq!(c.er[4], 0x1234_5678);
    assert_eq!(c.er[5], 0x9abc_def0);
    assert_eq!(c.er[7], 0x0000_fff0);
    assert_eq!(c.get_r8(10), 0x55);
}

#[test]
fn test_h8sx_short_imms_shifts_and_disp32() {
    let prog: &[u8] = &[
        // mov.l #3, er0; add.l #4, er0 (-> 7); sub.l #2, er0 (-> 5); cmp.l #5, er0 (Z=1)
        0x0f, 0xb8, 0x0a, 0xc8, 0x1a, 0xa8, 0x1f, 0xd8,
        // mov.l #0x1234:16, er1; sub.l #0x0034:16, er1 (-> 0x1200)
        0x7a, 0x09, 0x12, 0x34, 0x7a, 0x39, 0x00, 0x34,
        // shll.w #4, r1 (-> 0x2000); shlr.w #8, r1 (-> 0x0020)
        0x10, 0x21, 0x11, 0x61, // mov.b #1, r2l; shll.b #3, r2l (03 83 10 0a -> 8)
        0xfa, 0x01, 0x03, 0x83, 0x10, 0x0a,
        // mov.l #0x00ff2000, er3; mov.l er1, @er3+; mov.b #0x77, @(3:2, er3)
        0x7a, 0x03, 0x00, 0xff, 0x20, 0x00, 0x01, 0x03, 0x6d, 0xb1, 0x01, 0x7d, 0x33, 0x77,
        // mov.b @(0x00ff2007:32, er4), @er3
        0x7a, 0x04, 0x00, 0x00, 0x00, 0x00, 0x01, 0x78, 0xcc, 0x03, 0x00, 0xff, 0x20, 0x07,
        // mov.l @(0x00ff2000:32, er4), er5
        0x78, 0xc0, 0x6b, 0x25, 0x00, 0xff, 0x20, 0x00, 0x01, 0x80,
    ];
    let (mut c, mut m) = setup(0x0100);
    m.load_code(0x0100, prog);
    c.run(&mut m, 64);
    assert_eq!(c.status, H8sxStatus::Sleep);
    assert_eq!(c.er[0], 5);
    assert_eq!(c.er[1], 0x0000_0020);
    assert_eq!(c.get_r8(10), 8);
    assert_eq!(c.er[3], 0x00ff_2004);
    assert_eq!(read32(&mut m, 0x00ff_2000), 0x0000_0020);
    assert_eq!(read8(&mut m, 0x00ff_2007), 0x77);
    assert_eq!(read8(&mut m, 0x00ff_2004), 0x77);
    assert_eq!(c.er[5], 0x0000_0020);

    // Regression: DIVXS signed N/Z flags, 0x80000000 / -1 without UB, and post-inc wrap.
    let ub_prog: &[u8] = &[
        0x01, 0xd0, 0x53, 0x10, // divxs.w r1, er0
        0x01, 0x7d, 0x82, 0x55, // mov.b #0x55, @er2+
        0x01, 0x80,
    ];
    // -10 / 2 -> q=-5 (0xfffb), r=0, N=1, Z=0
    let (mut c, mut m) = setup(0x0100);
    c.er[0] = (-10i32) as u32;
    c.set_r16(1, 2);
    m.load_code(0x0100, ub_prog);
    assert_eq!(c.step(&mut m), H8sxStatus::Ok);
    assert_eq!(c.er[0], 0x0000_fffb);
    assert_eq!(c.ccr & (CCR_N | CCR_Z), CCR_N);

    // -10 / -2 -> q=+5, r=0, N=0, Z=0
    let (mut c, mut m) = setup(0x0100);
    c.er[0] = (-10i32) as u32;
    c.set_r16(1, (-2i16) as u16);
    m.load_code(0x0100, ub_prog);
    assert_eq!(c.step(&mut m), H8sxStatus::Ok);
    assert_eq!(c.er[0], 0x0000_0005);
    assert_eq!(c.ccr & (CCR_N | CCR_Z), 0);

    // -10 / 0 -> N=0, Z=1
    let (mut c, mut m) = setup(0x0100);
    c.er[0] = (-10i32) as u32;
    c.set_r16(1, 0);
    m.load_code(0x0100, ub_prog);
    assert_eq!(c.step(&mut m), H8sxStatus::Ok);
    assert_eq!(c.ccr & (CCR_N | CCR_Z), CCR_Z);

    // 0x80000000 / -1 and post-inc across 0x7fffffff -> no UB / panic
    let (mut c, mut m) = setup(0x0100);
    c.er[0] = 0x8000_0000;
    c.set_r16(1, 0xffff);
    c.er[2] = 0x7fff_ffff;
    m.load_code(0x0100, ub_prog);
    assert_eq!(c.step(&mut m), H8sxStatus::Ok);
    c.run(&mut m, 16);
    assert_eq!(c.status, H8sxStatus::Sleep);
    assert_eq!(c.er[2], 0x8000_0000);

    // Nested BRA/S in a delay slot must fault cleanly instead of recursing.
    let nested_bras: &[u8] = &[0x40, 0x01, 0x40, 0x01];
    let (mut c, mut m) = setup(0x0100);
    m.load_code(0x0100, nested_bras);
    assert_eq!(c.step(&mut m), H8sxStatus::FaultUnimpl);
    assert_eq!(c.fault_pc, 0x0102);

    // JSR @ER7 must capture target before push32 decrements ER7.
    let jsr_sp: &[u8] = &[0x5d, 0x70];
    let (mut c, mut m) = setup(0x0100);
    c.er[7] = 0x0200;
    m.load_code(0x0100, jsr_sp);
    assert_eq!(c.step(&mut m), H8sxStatus::Ok);
    assert_eq!(c.pc, 0x0200);
    assert_eq!(c.er[7], 0x01fc);
    assert_eq!(read32(&mut m, 0x01fc), 0x0102);
}

#[test]
fn test_irq_mode0_and_mode2() {
    let main_prog: &[u8] = &[
        0x06, 0x7f, // andc #0x7f, ccr
        0x01, 0x80, // sleep
        0xf8, 0x77, // mov.b #0x77, r0l
        0x01, 0x80, // sleep
    ];
    let isr: &[u8] = &[
        0x01, 0x10, 0x6d, 0xf0, // stm.l er0-er1, @-sp
        0x01, 0x7d, 0x48, 0x42, 0x00, 0xff, 0x20, 0x10, // mov.b #0x42, @0xff2010:32
        0x56, 0x11, // rte/l er0-er1
    ];

    // Mode 0
    let (mut c, mut m) = setup(0x0100);
    c.intm = 0;
    write32(&mut m, 88 * 4, 0x0300);
    m.load_code(0x0100, main_prog);
    m.load_code(0x0300, isr);

    assert!(!c.irq(&mut m, 88, 1));
    c.run(&mut m, 10);
    assert_eq!(c.status, H8sxStatus::Sleep);
    assert!(c.irq(&mut m, 88, 1));
    c.run(&mut m, 20);
    assert_eq!(c.status, H8sxStatus::Sleep);
    assert_eq!(read8(&mut m, 0x00ff_2010), 0x42);
    assert_eq!(c.get_r8(8), 0x77);
    assert_eq!(c.er[7], 0x0000_fff0);

    // Mode 2 (EXR priority mask)
    let (mut c, mut m) = setup(0x0100);
    c.intm = 2;
    c.exr = 3;
    write32(&mut m, 88 * 4, 0x0300);
    m.load_code(0x0100, main_prog);
    m.load_code(0x0300, isr);
    c.run(&mut m, 10);
    assert!(!c.irq(&mut m, 88, 3));
    assert!(c.irq(&mut m, 88, 4));
    assert_eq!(c.exr & 7, 4);
    c.run(&mut m, 20);
    assert_eq!(c.status, H8sxStatus::Sleep);
    assert_eq!(c.exr & 7, 3);
    assert_eq!(read8(&mut m, 0x00ff_2010), 0x42);
    assert_eq!(c.get_r8(8), 0x77);
    assert_eq!(c.er[7], 0x0000_fff0);
}

#[test]
fn test_overlapping_ea_and_post_updates() {
    // 01 78 80 80: mov.b @ER0+, @ER0+
    {
        let code: &[u8] = &[0x01, 0x78, 0x80, 0x80, 0x01, 0x80];
        let (mut c, mut m) = setup(0x0100);
        m.load_code(0x0100, code);
        c.er[0] = 0x0000_0200;
        write8(&mut m, 0x0200, 0x5a);
        write8(&mut m, 0x0201, 0x00);
        c.run(&mut m, 10);
        assert_eq!(c.status, H8sxStatus::Sleep);
        assert_eq!(c.er[0], 0x0000_0202);
        assert_eq!(read8(&mut m, 0x0200), 0x5a);
        assert_eq!(read8(&mut m, 0x0201), 0x5a);
    }

    // 01 53 6d 80: mov.w R0, @ER0+
    {
        let code: &[u8] = &[0x01, 0x53, 0x6d, 0x80, 0x01, 0x80];
        let (mut c, mut m) = setup(0x0100);
        m.load_code(0x0100, code);
        c.er[0] = 0x0000_0200;
        c.run(&mut m, 10);
        assert_eq!(c.status, H8sxStatus::Sleep);
        assert_eq!(c.er[0], 0x0000_0202);
        assert_eq!(read16(&mut m, 0x0200), 0x0202);
    }

    // 01 73 6c 88: mov.b R0L, @ER0+
    {
        let code: &[u8] = &[0x01, 0x73, 0x6c, 0x88, 0x01, 0x80];
        let (mut c, mut m) = setup(0x0100);
        m.load_code(0x0100, code);
        c.er[0] = 0x0000_0200;
        c.run(&mut m, 10);
        assert_eq!(c.status, H8sxStatus::Sleep);
        assert_eq!(c.er[0], 0x0000_0201);
        assert_eq!(read8(&mut m, 0x0200), 0x01);
    }

    // 01 03 6d 80: mov.l ER0, @ER0+
    {
        let code: &[u8] = &[0x01, 0x03, 0x6d, 0x80, 0x01, 0x80];
        let (mut c, mut m) = setup(0x0100);
        m.load_code(0x0100, code);
        c.er[0] = 0x0000_0200;
        c.run(&mut m, 10);
        assert_eq!(c.status, H8sxStatus::Sleep);
        assert_eq!(c.er[0], 0x0000_0204);
        assert_eq!(read32(&mut m, 0x0200), 0x0000_0204);
    }

    // 01 00 6d 80: mov.l ER0, @-ER0
    {
        let code: &[u8] = &[0x01, 0x00, 0x6d, 0x80, 0x01, 0x80];
        let (mut c, mut m) = setup(0x0100);
        m.load_code(0x0100, code);
        c.er[0] = 0x0000_0200;
        c.run(&mut m, 10);
        assert_eq!(c.status, H8sxStatus::Sleep);
        assert_eq!(c.er[0], 0x0000_01fc);
        assert_eq!(read32(&mut m, 0x01fc), 0x0000_01fc);
    }
}

#[test]
fn test_vbr_sbr_mem_alu_and_h8sx_muldiv() {
    let code: &[u8] = &[
        0x03, 0x60, // ldc er0, vbr
        0x03, 0x71, // ldc er1, sbr
        0x02, 0x62, // stc vbr, er2
        0x02, 0x73, // stc sbr, er3
        0x6a, 0x35, 0x00, 0x00, 0x02, 0x00, 0x48, 0x10, // add.b @0x200:32, @0x201:32
        0x00, 0x00, 0x02, 0x01, 0x6a, 0x35, 0x00, 0x00, 0x02, 0x00, 0x48,
        0x20, // cmp.b @0x200:32, @0x202:32
        0x00, 0x00, 0x02, 0x02, 0x01, 0xcc, 0x50, 0xa4, // mulxu.b #10, r4
        0x01, 0xca, 0x52, 0x56, // mulu.l er5, er6
        0x01, 0xde, 0x53, 0x56, // divu.l #5, er6
        0x6a, 0xf5, 0x00, 0x00, 0x02, 0x10, // mov.b #5, @0x210:32
        0x6b, 0xfa, 0x00, 0x00, 0x02, 0x12, // mov.w #10, @0x212:32
        0x01, 0x80, // sleep
    ];
    let (mut c, mut m) = setup(0x0100);
    m.load_code(0x0100, code);
    c.er[0] = 0x0001_0000;
    c.er[1] = 0x00ff_0000;
    write8(&mut m, 0x0200, 0x12);
    write8(&mut m, 0x0201, 0x23);
    write8(&mut m, 0x0202, 0x12);
    c.er[4] = 0x0000_0007;
    c.er[5] = 1000;
    c.er[6] = 2500;

    c.run(&mut m, 30);
    assert_eq!(c.status, H8sxStatus::Sleep);
    assert_eq!(c.vbr, 0x0001_0000);
    assert_eq!(c.er[2], 0x0001_0000);
    assert_eq!(c.sbr, 0x00ff_0000);
    assert_eq!(c.er[3], 0x00ff_0000);
    assert_eq!(read8(&mut m, 0x0201), 0x35);
    assert_eq!(c.er[4] & 0xffff, 70);
    assert_eq!(c.er[6], 500_000);
    assert_eq!(read8(&mut m, 0x0210), 5);
    assert_eq!(read16(&mut m, 0x0212), 10);
}

#[test]
fn test_h8sx_0104_mem32_alu() {
    let code: &[u8] = &[
        0x01, 0x04, 0x6b, 0x2c, 0x00, 0x00, 0x02, 0x00, 0x82, 0x20, // cmp.l @0x200, @er2+
        0x45, 0x02, // bcs +2
        0x01, 0x80, // sleep (skipped)
        0x01, 0x04, 0x6b, 0x2c, 0x00, 0x00, 0x02, 0x00, 0x82, 0x20, // cmp.l @0x200, @er2+
        0x44, 0x02, // bcc +2
        0x01, 0x80, // sleep (skipped)
        0x01, 0x04, 0x6d, 0x1c, 0x83, 0x10, // add.l @er1+, @er3+
        0x01, 0x04, 0x69, 0x1c, 0x03, 0x30, // sub.l @er1, @er3
        0x01, 0x80, // sleep
    ];
    let (mut c, mut m) = setup(0x0100);
    m.load_code(0x0100, code);
    write32(&mut m, 0x0200, 7_000_000);
    write32(&mut m, 0x0210, 5_000_000);
    write32(&mut m, 0x0214, 7_000_000);
    write32(&mut m, 0x0220, 100);
    write32(&mut m, 0x0224, 25);
    write32(&mut m, 0x0230, 1000);
    write32(&mut m, 0x0234, 500);
    c.er[1] = 0x0220;
    c.er[2] = 0x0210;
    c.er[3] = 0x0230;

    c.run(&mut m, 20);
    assert_eq!(c.status, H8sxStatus::Sleep);
    assert_eq!(c.er[2], 0x0218);
    assert_eq!(c.er[1], 0x0224);
    assert_eq!(c.er[3], 0x0234);
    assert_eq!(read32(&mut m, 0x0230), 1100);
    assert_eq!(read32(&mut m, 0x0234), 475);

    // Faulted CPU must refuse IRQ delivery and preserve its fault status.
    c.status = H8sxStatus::FaultUnimpl;
    c.exr = 0;
    assert!(!c.irq(&mut m, 88, 7));
    assert_eq!(c.status, H8sxStatus::FaultUnimpl);
}

#[test]
fn test_extended_alu() {
    let prog: &[u8] = &[
        1, 14, 0xd1, 0x10, 0x02, 0x00, 0xff, 0xff, 1, 14, 0xe1, 0x20, 0xfe, 0x00, 0xff, 0xff, 1,
        14, 0xd9, 0x38, 0, 0, 2, 0, 0, 0, 0xff, 0xfe, 1, 14, 0x02, 0x30, 0, 1,
    ];
    let (mut c, mut m) = setup(0x0100);
    m.load_code(c.pc, prog);
    c.er[1] = 0xabcd_0102;
    c.er[2] = 0x208;
    assert_eq!(c.step(&mut m), H8sxStatus::Ok);
    assert_eq!(c.pc, 0x108);
    assert_eq!(read32(&mut m, 0x208), 65535);
    assert_eq!(c.step(&mut m), H8sxStatus::Ok);
    assert_eq!(c.pc, 0x110);
    assert_ne!(c.ccr & CCR_Z, 0);
    assert_eq!(c.step(&mut m), H8sxStatus::Ok);
    assert_eq!(c.pc, 0x11c);
    assert_eq!(read32(&mut m, 0x208), 1);
    assert_eq!(c.step(&mut m), H8sxStatus::Ok);
    assert_eq!(c.pc, 0x122);
    assert_eq!(read32(&mut m, 0x208), 0);

    let indexed: &[u8] = &[
        0x01, 0x71, 0x68, 0xa9, // byte store at ER2 + 1
        0x78, 0x11, 0x6b, 0x20, 0, 0, 2, 4, // word load at 0x204 + R1L * 2
    ];
    m.load_code(c.pc, indexed);
    assert_eq!(c.step(&mut m), H8sxStatus::Ok);
    assert_eq!(read8(&mut m, 0x209), 2);
    assert_eq!(c.step(&mut m), H8sxStatus::Ok);
    assert_eq!(c.get_r16(0), 2);

    for i in 0u8..4 {
        let div = [
            1,
            if (i & 1) != 0 { 0xd2 } else { 0xd0 },
            if (i & 2) != 0 { 0x53 } else { 0x51 },
            0x10,
        ];
        let (mut c, mut m) = setup(0x0100);
        m.load_code(c.pc, &div);
        c.er[0] = 0xffff_ffff;
        c.er[1] = if i != 0 { 2 } else { 0x200 };
        assert_eq!(c.step(&mut m), H8sxStatus::Ok);
        assert_eq!(c.er[0] & 0xff, 0);
        assert_eq!(c.ccr & (CCR_N | CCR_Z), CCR_N);
    }
}

#[test]
fn test_cpu_clone_snapshot_restore() {
    let prog: &[u8] = &[
        0xf8, 0x10, // mov.b #0x10, r0l
        0x88, 0x05, // add.b #0x05, r0l
        0x88, 0x03, // add.b #0x03, r0l
        0x01, 0x80, // sleep
    ];
    let (mut c, mut m) = setup(0x0100);
    m.load_code(0x0100, prog);
    assert_eq!(c.step(&mut m), H8sxStatus::Ok);
    let snap = c.clone();
    assert_eq!(c.run(&mut m, 10), 3);
    assert_eq!(c.get_r8(8), 0x18);

    let mut restored = snap;
    assert_eq!(restored.get_r8(8), 0x10);
    assert_eq!(restored.run(&mut m, 10), 3);
    assert_eq!(restored.get_r8(8), 0x18);
    assert_eq!(restored.insns, c.insns);
    assert_eq!(restored.cycles, c.cycles);
}

#[cfg(feature = "observer")]
struct MmioMem {
    base: FlatMem,
    mmio_reads: u32,
    mmio_writes: u32,
    mmio_next: u8,
}

#[cfg(feature = "observer")]
impl MmioMem {
    fn new(mmio_next: u8) -> Self {
        Self {
            base: FlatMem::new(),
            mmio_reads: 0,
            mmio_writes: 0,
            mmio_next,
        }
    }
}

#[cfg(feature = "observer")]
impl H8sxBus for MmioMem {
    fn read8(&mut self, addr: u32) -> u8 {
        let addr = addr & ADDR_MASK;
        if addr == 0x00ff_ff40 {
            self.mmio_reads += 1;
            let v = self.mmio_next;
            self.mmio_next = self.mmio_next.wrapping_add(1);
            return v;
        }
        self.base.read8(addr)
    }

    fn write8(&mut self, addr: u32, val: u8) {
        let addr = addr & ADDR_MASK;
        if addr == 0x00ff_ff40 {
            self.mmio_writes += 1;
            self.base.high[(addr - 0x00ff_0000) as usize] = val;
            return;
        }
        self.base.write8(addr, val);
    }
}

#[cfg(feature = "observer")]
#[test]
#[allow(clippy::too_many_lines)]
fn test_observer_paths_and_bounds() {
    use alloc::vec;
    use alloc::vec::Vec;

    let prog: &[u8] = &[
        // 0x0100: mov.l #0x11223344, er0
        0x7a, 0x00, 0x11, 0x22, 0x33, 0x44, // 0x0106: mov.l er0, @0xff3000:32
        0x01, 0x00, 0x6b, 0xa0, 0x00, 0xff, 0x30, 0x00,
        // 0x010e: mov.l @0xff3004:32, er1
        0x01, 0x00, 0x6b, 0x21, 0x00, 0xff, 0x30, 0x04, // 0x0116: mov.w #0xabcd, r2
        0x79, 0x02, 0xab, 0xcd, // 0x011a: mov.w r2, @0xff3005:32
        0x6b, 0xa2, 0x00, 0xff, 0x30, 0x05, // 0x0120: mov.l #0x00ff3003, er3
        0x7a, 0x03, 0x00, 0xff, 0x30, 0x03, // 0x0126: bset #7, @er3
        0x7d, 0x30, 0x70, 0x70, // 0x012a: mov.w r2, @0xffffff:32
        0x6b, 0xa2, 0x00, 0xff, 0xff, 0xff,
        // 0x0130: bra/s +6 (-> 0x0138); delay slot at 0x0132
        0x40, 0x07, // 0x0132: mov.b r2l, @0xff3002:32
        0x6a, 0xaa, 0x00, 0xff, 0x30, 0x02, // 0x0138: sleep
        0x01, 0x80,
    ];
    let rules = vec![
        ObsRule {
            lo: 0x00ff_3002,
            hi: 0x00ff_3006,
            flags: OBS_WATCH_DEST | OBS_WATCH_READ | OBS_WATCH_WRITE,
        },
        ObsRule {
            lo: 0x0000_0000,
            hi: 0x0000_0001,
            flags: OBS_WATCH_DEST | OBS_WATCH_WRITE,
        },
        ObsRule {
            lo: 0x0000_0100,
            hi: 0x0000_0200,
            flags: OBS_WATCH_CONTROL,
        },
    ];

    let mut ref_events: Vec<ObsEvent> = Vec::new();
    for mode in 0..3 {
        let mut m = FlatMem::new();
        m.load_code(0x0100, prog);
        m.write8(0x00ff_3004, 0x55);
        m.write8(0x00ff_3005, 0x66);
        m.write8(0x00ff_3006, 0x77);
        m.write8(0x00ff_3007, 0x88);
        m.use_fast16 = mode >= 1;
        m.use_fast_slices = mode == 2;

        let mut c = H8sxCpu::new();
        write32(&mut m, 0, 0x0100);
        c.reset(&mut m);
        c.er[7] = 0x0000_fff0;

        let mut obs = H8sxObserver::new(ObsBoard::Main, rules.clone(), 32, 32);
        assert_eq!(c.run_observed(&mut m, 64, Some(&mut obs), None), 10);
        assert_eq!(c.status, H8sxStatus::Sleep);
        assert_eq!(c.er[1], 0x5566_7788);
        assert_eq!(m.read8(0x00ff_3003), 0xc4);
        assert_eq!(m.read8(0x00ff_3002), 0xcd);
        assert_eq!(obs.dropped, 0);
        assert_eq!(obs.events.len(), 8);

        let ev = &obs.events;
        assert_eq!(ev[0].pc, 0x0106);
        assert_eq!(ev[0].kind, ObsEventKind::DataWrite);
        assert_eq!(ev[0].addr, 0x00ff_3000);
        assert_eq!(ev[0].width, 4);
        assert_eq!(ev[0].value, 0x1122_3344);

        assert_eq!(ev[1].pc, 0x010e);
        assert_eq!(ev[1].kind, ObsEventKind::DataRead);
        assert_eq!(ev[1].addr, 0x00ff_3004);
        assert_eq!(ev[1].width, 4);
        assert_eq!(ev[1].value, 0x5566_7788);

        assert_eq!(ev[2].pc, 0x011a);
        assert_eq!(ev[2].kind, ObsEventKind::DataWrite);
        assert_eq!(ev[2].addr, 0x00ff_3005);
        assert_eq!(ev[2].width, 2);
        assert_eq!(ev[2].value, 0xabcd);

        assert_eq!(ev[3].pc, 0x0126);
        assert_eq!(ev[3].kind, ObsEventKind::DataRead);
        assert_eq!(ev[3].addr, 0x00ff_3003);
        assert_eq!(ev[3].width, 1);
        assert_eq!(ev[3].value, 0x44);

        assert_eq!(ev[4].pc, 0x0126);
        assert_eq!(ev[4].kind, ObsEventKind::DataWrite);
        assert_eq!(ev[4].addr, 0x00ff_3003);
        assert_eq!(ev[4].width, 1);
        assert_eq!(ev[4].value, 0xc4);
        assert_eq!(ev[4].insn, ev[3].insn);

        assert_eq!(ev[5].pc, 0x012a);
        assert_eq!(ev[5].kind, ObsEventKind::DataWrite);
        assert_eq!(ev[5].addr, 0x00ff_ffff);
        assert_eq!(ev[5].width, 2);
        assert_eq!(ev[5].value, 0xabcd);

        assert_eq!(ev[6].pc, 0x0132);
        assert_eq!(ev[6].kind, ObsEventKind::DataWrite);
        assert_eq!(ev[6].addr, 0x00ff_3002);
        assert_eq!(ev[6].width, 1);
        assert_eq!(ev[6].value, 0xcd);
        assert_ne!(ev[6].flags & OBS_FLAG_DELAY_SLOT, 0);

        assert_eq!(ev[7].pc, 0x0130);
        assert_eq!(ev[7].kind, ObsEventKind::EdgeBraS);
        assert_eq!(ev[7].addr, 0x0138);
        assert_eq!(ev[7].value, 0x0132);
        assert_eq!(ev[7].flags & OBS_FLAG_DELAY_SLOT, 0);

        if mode == 0 {
            ref_events.clone_from(&obs.events);
        } else {
            assert_eq!(obs.events.len(), ref_events.len());
            for (got, want) in obs.events.iter().zip(&ref_events) {
                assert_eq!(got.seq, want.seq);
                assert_eq!(got.insn, want.insn);
                assert_eq!(got.pc, want.pc);
                assert_eq!(got.kind, want.kind);
                assert_eq!(got.addr, want.addr);
                assert_eq!(got.width, want.width);
                assert_eq!(got.value, want.value);
                assert_eq!(got.flags, want.flags);
            }
        }
    }
}

#[cfg(feature = "observer")]
#[test]
#[allow(clippy::too_many_lines)]
fn test_observer_mmio_and_system_separation() {
    use alloc::vec;
    use alloc::vec::Vec;

    // 1) Never reread MMIO and preserve exact guest state off vs on.
    let mmio_prog: &[u8] = &[
        0x6a, 0x28, 0x00, 0xff, 0xff, 0x40, // mov.b @0xffff40:32, r0l
        0x6a, 0xa8, 0x00, 0xff, 0xff, 0x40, // mov.b r0l, @0xffff40:32
        0x01, 0x80, // sleep
    ];
    let mmio_rule = vec![ObsRule {
        lo: 0x00ff_ff40,
        hi: 0x00ff_ff41,
        flags: OBS_WATCH_DEST | OBS_WATCH_READ | OBS_WATCH_WRITE,
    }];
    let mut m_off = MmioMem::new(0x42);
    let mut m_on = MmioMem::new(0x42);
    m_off.base.load_code(0x0100, mmio_prog);
    m_on.base.load_code(0x0100, mmio_prog);

    let mut c_off = H8sxCpu::new();
    write32(&mut m_off, 0, 0x0100);
    c_off.reset(&mut m_off);

    let mut c_on = H8sxCpu::new();
    write32(&mut m_on, 0, 0x0100);
    c_on.reset(&mut m_on);
    let mut obs = H8sxObserver::new(ObsBoard::Main, mmio_rule, 8, 8);

    assert_eq!(c_off.run(&mut m_off, 16), 3);
    assert_eq!(c_on.run_observed(&mut m_on, 16, Some(&mut obs), None), 3);
    assert_eq!(m_off.mmio_reads, 1);
    assert_eq!(m_on.mmio_reads, 1);
    assert_eq!(m_off.mmio_writes, 1);
    assert_eq!(m_on.mmio_writes, 1);
    assert_eq!(c_off.er[0], c_on.er[0]);
    assert_eq!(c_on.get_r8(8), 0x42);
    assert_eq!(c_off.insns, c_on.insns);
    assert_eq!(c_off.cycles, c_on.cycles);
    assert_eq!(obs.events.len(), 2);
    assert_eq!(obs.events[0].kind, ObsEventKind::DataRead);
    assert_eq!(obs.events[0].value, 0x42);
    assert_eq!(obs.events[1].kind, ObsEventKind::DataWrite);
    assert_eq!(obs.events[1].value, 0x42);

    // 2) Distinguish data accesses from fetches, vectors, and exception frames.
    let trap_prog: &[u8] = &[
        0x57, 0x00, // trapa #0
        0x01, 0x80, // sleep
    ];
    let trap_handler: &[u8] = &[
        0xf8, 0x5a, // mov.b #0x5a, r0l
        0x6a, 0xa8, 0x00, 0xff, 0x30, 0x10, // mov.b r0l, @0xff3010:32
        0x56, 0x70, // rte
    ];
    let data_only = vec![ObsRule {
        lo: 0x0000_0000,
        hi: 0x0100_0000,
        flags: OBS_WATCH_DEST | OBS_WATCH_READ | OBS_WATCH_WRITE,
    }];
    let with_sys = vec![
        ObsRule {
            lo: 0x0000_0000,
            hi: 0x0100_0000,
            flags: OBS_WATCH_DEST
                | OBS_WATCH_READ
                | OBS_WATCH_WRITE
                | OBS_WATCH_VECTOR
                | OBS_WATCH_EXC,
        },
        ObsRule {
            lo: 0,
            hi: 0,
            flags: OBS_WATCH_CONTROL_ALL,
        },
    ];

    let (mut fc, mut fm) = setup(0x0100);
    fm.load_code(0x0100, trap_prog);
    fm.load_code(0x0200, trap_handler);
    write32(&mut fm, 8 * 4, 0x0200);
    let mut obs = H8sxObserver::new(ObsBoard::Elf, data_only, 8, 8);
    assert_eq!(fc.run_observed(&mut fm, 16, Some(&mut obs), None), 5);
    assert_eq!(fc.status, H8sxStatus::Sleep);
    assert_eq!(obs.events.len(), 1);
    assert_eq!(obs.events[0].kind, ObsEventKind::DataWrite);
    assert_eq!(obs.events[0].pc, 0x0202);
    assert_eq!(obs.events[0].addr, 0x00ff_3010);

    // Enable vector + exception + control watches and check exact order.
    let (mut fc, mut fm) = setup(0x0100);
    fm.load_code(0x0100, trap_prog);
    fm.load_code(0x0200, trap_handler);
    write32(&mut fm, 8 * 4, 0x0200);
    let mut obs = H8sxObserver::new(ObsBoard::Elf, with_sys.clone(), 8, 8);
    assert_eq!(fc.run_observed(&mut fm, 16, Some(&mut obs), None), 5);
    assert_eq!(obs.events.len(), 6);
    assert_eq!(obs.events[0].kind, ObsEventKind::ExcWrite);
    assert_eq!(obs.events[0].pc, 0x0100);
    assert_eq!(obs.events[0].width, 4);
    assert_eq!(obs.events[1].kind, ObsEventKind::VectorRead);
    assert_eq!(obs.events[1].pc, 0x0100);
    assert_eq!(obs.events[1].addr, 32);
    assert_eq!(obs.events[2].kind, ObsEventKind::EdgeTrap);
    assert_eq!(obs.events[2].pc, 0x0100);
    assert_eq!(obs.events[2].addr, 0x0200);
    assert_eq!(obs.events[3].kind, ObsEventKind::DataWrite);
    assert_eq!(obs.events[3].pc, 0x0202);
    assert_eq!(obs.events[3].addr, 0x00ff_3010);
    assert_eq!(obs.events[4].kind, ObsEventKind::ExcRead);
    assert_eq!(obs.events[4].pc, 0x0208);
    assert_eq!(obs.events[4].width, 4);
    assert_eq!(obs.events[5].kind, ObsEventKind::EdgeRte);
    assert_eq!(obs.events[5].pc, 0x0208);
    assert_eq!(obs.events[5].addr, 0x0102);

    // 3) Capacity overflow drops deterministically and counts exact drops.
    let (mut fc, mut fm) = setup(0x0100);
    fm.load_code(0x0100, trap_prog);
    fm.load_code(0x0200, trap_handler);
    write32(&mut fm, 8 * 4, 0x0200);
    let mut obs = H8sxObserver::new(ObsBoard::Elf, with_sys.clone(), 2, 2);
    assert_eq!(fc.run_observed(&mut fm, 16, Some(&mut obs), None), 5);
    assert_eq!(obs.events.len(), 2);
    assert_eq!(obs.emitted, 2);
    assert_eq!(obs.total_matched, 6);
    assert_eq!(obs.dropped, 4);

    // 4) Unbuffered streaming via ObsSink closure + obs_record_syscall.
    let (mut fc, mut fm) = setup(0x0100);
    fm.load_code(0x0100, trap_prog);
    fm.load_code(0x0200, trap_handler);
    write32(&mut fm, 8 * 4, 0x0200);
    let mut obs = H8sxObserver::new_streaming(ObsBoard::Main, with_sys, 16);
    let mut streamed: Vec<ObsEvent> = Vec::new();
    {
        let mut sink = |ev: ObsEvent| streamed.push(ev);
        assert_eq!(
            fc.run_observed(&mut fm, 16, Some(&mut obs), Some(&mut sink)),
            5
        );
        fc.obs_record_syscall(&mut obs, Some(&mut sink), 0x0102, 0x0104, 1);
    }
    assert_eq!(obs.events.len(), 0);
    assert_eq!(streamed.len(), 7);
    assert_eq!(streamed[6].kind, ObsEventKind::EdgeSyscall);
    assert_eq!(streamed[6].pc, 0x0102);
    assert_eq!(streamed[6].addr, 0x0104);
    assert_eq!(streamed[6].aux, 1);
    assert_eq!(streamed[6].board, ObsBoard::Main);
}
