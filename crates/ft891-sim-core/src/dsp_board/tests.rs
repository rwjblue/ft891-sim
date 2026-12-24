extern crate std;

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use std::sync::{Arc, Mutex};

use super::*;
use crate::c674x::{CTRL_BASE, reg_a, reg_b};

fn put_u32(mem: &mut [u8], off: usize, v: u32) {
    mem[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

const fn enc_nop(count: u32, p: u32) -> u32 {
    (((count - 1) & 0xf) << 13) | (p & 1)
}

const fn enc_mvk_s(imm16: i16, dst: u32, s: u32, p: u32) -> u32 {
    ((dst & 31) << 23) | (((imm16 as u16) as u32) << 7) | 0x28 | ((s & 1) << 1) | (p & 1)
}

const fn enc_stw_d(src: u32, base: u32, ucst5: u32, y: u32, s: u32, p: u32) -> u32 {
    ((src & 31) << 23)
        | ((base & 31) << 18)
        | ((ucst5 & 31) << 13)
        | (1 << 9)
        | ((y & 1) << 7)
        | 0x74
        | ((s & 1) << 1)
        | (p & 1)
}

const fn enc_ldw_d(base: u32, ucst5: u32, dst: u32, y: u32, s: u32, p: u32) -> u32 {
    ((dst & 31) << 23)
        | ((base & 31) << 18)
        | ((ucst5 & 31) << 13)
        | (1 << 9)
        | ((y & 1) << 7)
        | 0x64
        | ((s & 1) << 1)
        | (p & 1)
}

const fn enc_b_irp(p: u32) -> u32 {
    0x0018_00e2 | (p & 1)
}

const fn enc_idle() -> u32 {
    0x0001_e000
}

// ---- Test 7: IDLE Deadlock Fault, PDCCMD Privilege Fault, & MEGPD Sleep ----

#[test]
fn test_idle_and_pdccmd() {
    // 7a: IDLE with GIE == 0 must fail closed with FaultIdleDeadlock
    {
        let mut b = DspBoard::new_boxed();
        put_u32(b.l2_ram_mut(), 0x00, enc_idle());
        b.cpu.cache_invalidate();
        b.cpu.pc = DSP_L2_BASE;
        b.cpu.ctrl[C674xCtrlReg::Ier.idx()] = 1 | (1 << 4);
        assert_eq!(b.step_one_cycle(), C674xStatus::FaultIdleDeadlock);
    }

    // 7b: PDCCMD write in User mode (TSR.CXM == 1) must fail closed with FaultPrivilege
    {
        let mut b = DspBoard::new_boxed();
        b.cpu.ctrl[C674xCtrlReg::Tsr.idx()] = 1 << 6; // CXM = 1 (User)
        b.mmio_write(DSP_PDCCMD_ADDR, 4, 0x0001_0000);
        assert_eq!(b.cpu.status_enum(), C674xStatus::FaultPrivilege);
        assert_eq!(b.cpu.fault_addr, DSP_PDCCMD_ADDR);
    }

    // 7c: Supervisor PDCCMD MEGPD + IDLE + Timer64P2 INT4 wakeup accounting
    {
        let mut b = DspBoard::new_boxed();
        // Map Timer64P2 event 0x19 (T64P2_ALL) -> INT4 (INTMUX1 byte 0)
        b.mmio_write(DSP_INTC_BASE + 0x104, 4, 0x0000_0019);
        // Configure Timer64P2 period = 500, continuous mode (TGCR=1, TCR=0x80, INTCTLSTAT=1)
        b.state.timer2_prescale = 1;
        b.mmio_write(DSP_TIMER2_BASE + 0x18, 4, 500);
        b.mmio_write(DSP_TIMER2_BASE + 0x24, 4, 1);
        b.mmio_write(DSP_TIMER2_BASE + 0x44, 4, 1);
        b.mmio_write(DSP_TIMER2_BASE + 0x20, 4, 0x80);

        // Arm PDCCMD MEGPD (bit 16) in Supervisor mode
        b.mmio_write(DSP_PDCCMD_ADDR, 4, 0x0001_0000);
        assert_eq!(b.cpu.status_enum(), C674xStatus::Ok);

        // Program at 0x400: IDLE; NOP 1; NOP 1 (breakpoint at 0x408 after INT4 returns)
        put_u32(b.l2_ram_mut(), 0x400, enc_idle());
        put_u32(b.l2_ram_mut(), 0x404, enc_nop(1, 0));
        put_u32(b.l2_ram_mut(), 0x408, enc_nop(1, 0));
        // INT4 vector at 0x080: B.S2 IRP; NOP 5
        put_u32(b.l2_ram_mut(), 0x080, enc_b_irp(0));
        put_u32(b.l2_ram_mut(), 0x084, enc_nop(5, 0));

        b.cpu.cache_invalidate();
        b.cpu.pc = DSP_L2_BASE + 0x400;
        b.cpu.ctrl[C674xCtrlReg::Istp.idx()] = DSP_L2_BASE;
        b.cpu.ctrl[C674xCtrlReg::Ier.idx()] = 1 | (1 << 4);
        b.cpu
            .write_reg32(CTRL_BASE + C674xCtrlReg::Csr as u8, 0x101, 0xffff_ffff);
        b.state.stop_on_breakpoint = true;
        b.state.breakpoint_pc = DSP_L2_BASE + 0x408;
        b.state.max_cycles = 2_000;

        assert_eq!(b.run(), C674xStatus::Ok);
        assert_eq!(b.state.idle_entries, 1);
        assert_eq!(b.state.megpd_idle_entries, 1);
        assert_eq!(b.cpu.idle_cycles, 1_000);
        assert_eq!(b.state.megpd_sleep_cycles, 1_000);
        assert_eq!(b.state.wakeups[4], 1);
        assert_eq!(b.state.pdccmd & (1 << 16), 0); // One-shot cleared on wake
    }
}

// ---- Test 8: SPI1 Dynamic Timing from SPIFMT0 + ADC101S021 + INT7 ----

#[test]
fn test_spi1_dynamic_timing() {
    let mut b = DspBoard::new_boxed();

    // Map SPI1 event 0x2b (43) -> INT7 (INTMUX1 byte 3)
    b.mmio_write(DSP_INTC_BASE + 0x104, 4, 0x2b << 24);
    // SPIFMT0 (0x50): CHARLEN = 16, PRESCALE = 45 -> 2 * 16 * 46 = 1472 cycles
    b.mmio_write(DSP_SPI1_BASE + 0x50, 4, (45 << 8) | 16);
    // Enable SPI1 RXINT in SPIINT0 (0x08 bit 8)
    b.mmio_write(DSP_SPI1_BASE + 0x08, 4, 1 << 8);
    b.state.mock_adc_sample = 0x03a5;

    // Trigger transfer via SPIDAT0 (0x38) at cycle 100
    b.cpu.cycle = 100;
    b.mmio_write(DSP_SPI1_BASE + 0x38, 4, 0);
    assert_eq!(b.state.next_spi1_cycle, 100 + 1_472);

    // Advance to completion cycle and service peripherals
    b.cpu.cycle = 1_572;
    b.service_peripherals();
    assert_eq!(b.state.spi1_transfers, 1);
    assert_ne!(b.cpu.ctrl[C674xCtrlReg::Ifr.idx()] & (1 << 7), 0);
    let buf_val = b.mmio_read(DSP_SPI1_BASE + 0x40, 4) as u32;
    assert_eq!(buf_val & 0xffff, 0x03a5 << 2);
    // Second read reports RXEMPTY (bit 31)
    let buf_val2 = b.mmio_read(DSP_SPI1_BASE + 0x40, 4) as u32;
    assert_ne!(buf_val2 & 0x8000_0000, 0);
}

// ---- Test 9: EMIFA CS2 NOR Flash Write-Guard ----

#[test]
fn test_emifa_write_guard() {
    // 9a: Default dvs_flash_guard == true faults immediately on ANY EMIFA NOR write
    {
        let mut b = DspBoard::new_boxed();
        assert!(b.state.dvs_flash_guard);
        // Pre-GIE EMIFA controller config write (e.g. AWCC 0x68000004) is permitted
        b.mmio_write(0x6800_0004, 4, 0x80);
        assert_eq!(b.cpu.status_enum(), C674xStatus::Ok);
        assert_eq!(b.state.emifa_writes, 0);

        // Writing DVS region [0x60180000, 0x60400000) under default guard MUST fault!
        b.cpu.pc = 0x1180_1234;
        b.mmio_write(0x6018_0010, 4, 0xdead_beef);
        assert_eq!(b.cpu.status_enum(), C674xStatus::FaultFlashWrite);
        assert_eq!(b.state.dvs_guard_trip, DspGuardTrip::EmifaNor);
        assert_eq!(b.state.dvs_guard_pc, 0x1180_1234);
        assert_eq!(b.state.dvs_guard_addr, 0x6018_0010);
        assert_eq!(b.state.emifa_writes, 1);
        assert_eq!(b.state.emifa_sbl_faults, 0);
    }

    // 9b: Post-GIE write to EMIFA config range (0x68000004) trips guard
    {
        let mut b = DspBoard::new_boxed();
        b.cpu.gie_enabled_cycle = 100;
        b.cpu.pc = 0x1180_1240;
        b.mmio_write(0x6800_0004, 4, 0x80);
        assert_eq!(b.cpu.status_enum(), C674xStatus::FaultFlashWrite);
        assert_eq!(b.state.dvs_guard_trip, DspGuardTrip::EmifaNor);
        assert_eq!(b.state.dvs_guard_addr, 0x6800_0004);
    }

    // 9c: Opt-out (--allow-dvs-flash) permits DVS region, while SBL stays permanently guarded
    {
        let mut b = DspBoard::new_boxed();
        b.set_dvs_flash_guard(false);
        assert!(!b.state.dvs_flash_guard);

        b.mmio_write(0x6018_0010, 4, 0xdead_beef);
        assert_eq!(b.cpu.status_enum(), C674xStatus::Ok);
        assert_eq!(b.state.emifa_writes, 1);
        assert_eq!(b.state.emifa_sbl_faults, 0);
        assert_eq!(b.mmio_read(0x6018_0010, 4) as u32, 0xdead_beef);

        // Writing SBL protected region [0x60000000, 0x60180000) MUST still fault fail-closed!
        b.mmio_write(0x6000_0000, 4, 0x1234_5678);
        assert_eq!(b.cpu.status_enum(), C674xStatus::FaultFlashWrite);
        assert_eq!(b.state.dvs_guard_trip, DspGuardTrip::EmifaSbl);
        assert_eq!(b.cpu.fault_addr, 0x6000_0000);
        assert_eq!(b.state.emifa_writes, 2);
        assert_eq!(b.state.emifa_sbl_faults, 1);
    }
}

// ---- Test 10: Fail-Closed Unimplemented Opcode & Cache Invalidation on SMC ----

#[test]
fn test_unimpl_and_cache_invalidation() {
    // 10a: Unimplemented opcode faults with FaultUnimpl + exact PC & raw word
    {
        let mut b = DspBoard::new_boxed();
        let bad_word = 0x0000_0f38u32;
        put_u32(b.l2_ram_mut(), 0x00, bad_word);
        b.cpu.cache_invalidate();
        b.cpu.pc = DSP_L2_BASE;
        let st = {
            let (cpu, mut bus) = b.split_bus();
            cpu.run_cycles(&mut bus, 5)
        };
        assert_eq!(st, C674xStatus::FaultUnimpl);
        assert_eq!(b.cpu.fault_pc, DSP_L2_BASE);
        assert_eq!(b.cpu.fault_opcode, bad_word);
    }

    // 10b: Self-modifying code in L2 RAM invalidates the halfword-indexed packet cache
    {
        let mut b = DspBoard::new_boxed();
        put_u32(b.l2_ram_mut(), 0x00, enc_mvk_s(1, 4, 0, 0));
        put_u32(b.l2_ram_mut(), 0x04, enc_stw_d(5, 4, 0, 1, 0, 0));
        put_u32(b.l2_ram_mut(), 0x08, enc_nop(1, 0));

        b.cpu.cache_invalidate();
        b.cpu.pc = DSP_L2_BASE;
        b.cpu.gpr[usize::from(reg_a(5))] = enc_mvk_s(2, 4, 0, 0);
        b.cpu.gpr[usize::from(reg_b(4))] = DSP_L2_BASE;

        let st1 = {
            let (cpu, mut bus) = b.split_bus();
            cpu.run_cycles(&mut bus, 2)
        };
        assert_eq!(st1, C674xStatus::Ok);
        assert_eq!(b.cpu.gpr[usize::from(reg_a(4))], 1);
        assert_eq!(b.cpu.cache.as_deref().map(|c| c.pkt_count), Some(0));

        b.cpu.pc = DSP_L2_BASE;
        let st2 = {
            let (cpu, mut bus) = b.split_bus();
            cpu.run_cycles(&mut bus, 3)
        };
        assert_eq!(st2, C674xStatus::Ok);
        assert_eq!(b.cpu.gpr[usize::from(reg_a(4))], 2);
    }
}

// ---- Test 11: Freestanding Audio Callback Roundtrip & Timed UART0 Command Injection ----

struct TestAudioState {
    rx_s0: [i32; 128],
    rx_s1: [i32; 128],
    rx_idx: usize,
    tx_s0: [i32; 128],
    tx_s1: [i32; 128],
    tx_idx: usize,
}

impl Default for TestAudioState {
    fn default() -> Self {
        Self {
            rx_s0: [0; 128],
            rx_s1: [0; 128],
            rx_idx: 0,
            tx_s0: [0; 128],
            tx_s1: [0; 128],
            tx_idx: 0,
        }
    }
}

struct SharedAudioHandler(Arc<Mutex<TestAudioState>>);

impl DspAudioHandler for SharedAudioHandler {
    fn has_rx(&self) -> bool {
        true
    }

    fn read_rx_frame(&mut self) -> (i32, i32) {
        let mut st = self.0.lock().expect("lock poisoned");
        if st.rx_idx < 128 {
            let idx = st.rx_idx;
            st.rx_idx += 1;
            (st.rx_s0[idx], st.rx_s1[idx])
        } else {
            (0, 0)
        }
    }

    fn has_tx(&self) -> bool {
        true
    }

    fn write_tx_frame(&mut self, slot0: i32, slot1: i32) {
        let mut st = self.0.lock().expect("lock poisoned");
        if st.tx_idx < 128 {
            let idx = st.tx_idx;
            st.tx_s0[idx] = slot0;
            st.tx_s1[idx] = slot1;
            st.tx_idx += 1;
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_audio_callbacks_and_timed_cmds() {
    {
        let mut b = DspBoard::new_boxed();
        let st = Arc::new(Mutex::new(TestAudioState::default()));
        {
            let mut guard = st.lock().expect("lock");
            for i in 0..64 {
                guard.rx_s0[i] = (i as i32) * 1_000 - 32_000;
                guard.rx_s1[i] = -((i as i32) * 500);
            }
        }

        // PaRAM 0 (RX -> 0x11820000, 16 bytes = 2 stereo frames) and PaRAM 1 (TX <- 0x11820000)
        b.mmio_write(DSP_EDMA_BASE + 0x4000, 4, 1 << 20);
        b.mmio_write(DSP_EDMA_BASE + 0x4000 + 0x08, 4, 0x0001_0010);
        b.mmio_write(DSP_EDMA_BASE + 0x4000 + 0x0c, 4, 0x1182_0000);
        b.mmio_write(DSP_EDMA_BASE + 0x4000 + 0x14, 4, 0x0000_ffff);

        b.mmio_write(DSP_EDMA_BASE + 0x4020 + 0x04, 4, 0x1182_0000);
        b.mmio_write(DSP_EDMA_BASE + 0x4020 + 0x08, 4, 0x0001_0010);
        b.mmio_write(DSP_EDMA_BASE + 0x4020 + 0x14, 4, 0x0000_ffff);

        b.set_audio_handler(Some(Box::new(SharedAudioHandler(Arc::clone(&st)))));
        b.mmio_write(DSP_EDMA_BASE + 0x2230, 4, 3);
        b.mmio_write(DSP_MCASP0_BASE + 0x44, 4, 0x1c1c);
        assert!(b.state.audio_stream_started);
        assert_eq!(b.state.next_audio_cycle, DSP_AUDIO_PERIOD);

        // Schedule two timed UART0 commands out of order -> must sort and inject at exact cycles
        assert!(b.add_timed_uart_cmd(50_000, &[0x45, 0x05, 0x00]));
        assert!(b.add_timed_uart_cmd(10_000, &[0x31, 0x00, 0x00]));
        assert_eq!(b.state.timed_cmd_count, 2);
        assert_eq!(b.state.next_timed_cmd_cycle, 10_000);

        // Advance to cycle 10000: only early command injected
        b.cpu.cycle = 10_000;
        b.service_peripherals();
        assert_eq!(b.state.timed_cmds_injected, 1);
        assert_eq!(b.state.uart_rx_count, 3);
        assert_eq!(b.mmio_read(DSP_UART0_BASE, 4), 0x31);
        assert_eq!(b.mmio_read(DSP_UART0_BASE, 4), 0x00);
        assert_eq!(b.mmio_read(DSP_UART0_BASE, 4), 0x00);

        // Advance to cycle 50000: late command injected
        b.cpu.cycle = 50_000;
        b.service_peripherals();
        assert_eq!(b.state.timed_cmds_injected, 2);
        assert_eq!(b.state.uart_rx_count, 6);
        assert_eq!(b.mmio_read(DSP_UART0_BASE, 4), 0x45);
        assert_eq!(b.mmio_read(DSP_UART0_BASE, 4), 0x05);
        assert_eq!(b.mmio_read(DSP_UART0_BASE, 4), 0x00);

        // Advance to first McASP0 DMA period: RX fills 0x11820000, TX captures exact loopback
        b.cpu.cycle = DSP_AUDIO_PERIOD;
        b.service_peripherals();
        let guard = st.lock().expect("lock");
        assert_eq!(guard.rx_idx, 2);
        assert_eq!(guard.tx_idx, 2);
        assert_eq!(guard.tx_s0[0], guard.rx_s0[0]);
        assert_eq!(guard.tx_s1[0], guard.rx_s1[0]);
        assert_eq!(guard.tx_s0[1], guard.rx_s0[1]);
        assert_eq!(guard.tx_s1[1], guard.rx_s1[1]);
    }

    // Late timed command after target_min_int5 must be drained and observed for >= 4 ms
    {
        let mut b2 = DspBoard::new_boxed();
        let st2 = Arc::new(Mutex::new(TestAudioState::default()));
        let trigger = 2 * DSP_AUDIO_PERIOD;

        // Map EDMA event 0x08 -> INT5, UART0 event 0x26 -> INT6
        b2.mmio_write(DSP_INTC_BASE + 0x104, 4, (0x08 << 8) | (0x26 << 16));
        b2.mmio_write(DSP_UART0_BASE + 0x04, 4, 1); // UART0 IER: ERBI
        b2.mmio_write(DSP_EDMA_BASE + 0x4000, 4, 1 << 20);
        b2.mmio_write(DSP_EDMA_BASE + 0x4000 + 0x08, 4, 0x0001_0010);
        b2.mmio_write(DSP_EDMA_BASE + 0x4000 + 0x0c, 4, 0x1182_0000);
        b2.mmio_write(DSP_EDMA_BASE + 0x4000 + 0x14, 4, 0x0000_ffff);
        b2.mmio_write(DSP_EDMA_BASE + 0x4020 + 0x04, 4, 0x1182_0000);
        b2.mmio_write(DSP_EDMA_BASE + 0x4020 + 0x08, 4, 0x0001_0010);
        b2.mmio_write(DSP_EDMA_BASE + 0x4020 + 0x14, 4, 0x0000_ffff);
        b2.mmio_write(DSP_EDMA_BASE + 0x2260, 4, 1); // IESR bit 0

        // Main loop at 0x400: IDLE; B.S2 B4; NOP 5
        put_u32(b2.l2_ram_mut(), 0x400, enc_idle());
        put_u32(b2.l2_ram_mut(), 0x404, 0x0010_0362); // B.S2 B4
        put_u32(b2.l2_ram_mut(), 0x408, enc_nop(5, 0));

        // INT5 at 0x0a0: B IRP; NOP 5
        put_u32(b2.l2_ram_mut(), 0x0a0, enc_b_irp(0));
        put_u32(b2.l2_ram_mut(), 0x0a4, enc_nop(5, 0));

        // INT6 (UART0 RX) at 0x0c0: LDW *+B5[0], A0; NOP 4; STW A0, *+B6[0]; B IRP; NOP 5
        put_u32(b2.l2_ram_mut(), 0x0c0, enc_ldw_d(5, 0, 0, 1, 0, 0));
        put_u32(b2.l2_ram_mut(), 0x0c4, enc_nop(4, 0));
        put_u32(b2.l2_ram_mut(), 0x0c8, enc_stw_d(0, 6, 0, 1, 0, 0));
        put_u32(b2.l2_ram_mut(), 0x0cc, enc_b_irp(0));
        put_u32(b2.l2_ram_mut(), 0x0d0, enc_nop(5, 0));

        b2.cpu.cache_invalidate();
        b2.cpu.pc = DSP_L2_BASE + 0x400;
        b2.cpu.gpr[usize::from(reg_b(4))] = DSP_L2_BASE + 0x400;
        b2.cpu.gpr[usize::from(reg_b(5))] = DSP_UART0_BASE;
        b2.cpu.gpr[usize::from(reg_b(6))] = DSP_L2_BASE + 0x21000;
        b2.cpu.ctrl[C674xCtrlReg::Istp.idx()] = DSP_L2_BASE;
        b2.cpu.ctrl[C674xCtrlReg::Ier.idx()] = 1 | (1 << 5) | (1 << 6);
        b2.cpu
            .write_reg32(CTRL_BASE + C674xCtrlReg::Csr as u8, 0x101, 0xffff_ffff);

        b2.set_audio_handler(Some(Box::new(SharedAudioHandler(Arc::clone(&st2)))));
        b2.mmio_write(DSP_EDMA_BASE + 0x2230, 4, 3);
        b2.mmio_write(DSP_MCASP0_BASE + 0x44, 4, 0x1c1c);
        assert!(b2.add_timed_uart_cmd(trigger, &[0x5a]));

        b2.state.target_min_int5 = 1;
        b2.state.max_cycles = 20 * DSP_AUDIO_PERIOD;
        assert_eq!(b2.run(), C674xStatus::Ok);
        assert!(b2.target_reached());
        assert_eq!(b2.state.timed_cmds_injected, 1);
        assert_eq!(b2.state.uart_rx.count, 0);
        assert_eq!(b2.state.l2_ram[0x21000], 0x5a);
        assert!(b2.cpu.cycle >= trigger + DSP_FRAME4MS_BUDGET_CYCLES);
        assert!(b2.cpu.cycle < b2.state.max_cycles);
        assert!(b2.state.int5_frames >= 13);
        assert!(b2.state.profile.dma_tick_count >= 14);
        assert!(st2.lock().expect("lock").tx_idx >= 28);

        // Same late command with insufficient max_cycles must report target_reached == false
        b2.reset();
        b2.mmio_write(DSP_INTC_BASE + 0x104, 4, (0x08 << 8) | (0x26 << 16));
        b2.mmio_write(DSP_UART0_BASE + 0x04, 4, 1);
        b2.mmio_write(DSP_EDMA_BASE + 0x4000, 4, 1 << 20);
        b2.mmio_write(DSP_EDMA_BASE + 0x4000 + 0x08, 4, 0x0001_0010);
        b2.mmio_write(DSP_EDMA_BASE + 0x4000 + 0x0c, 4, 0x1182_0000);
        b2.mmio_write(DSP_EDMA_BASE + 0x4000 + 0x14, 4, 0x0000_ffff);
        b2.mmio_write(DSP_EDMA_BASE + 0x2260, 4, 1);
        b2.cpu.pc = DSP_L2_BASE + 0x400;
        b2.cpu.gpr[usize::from(reg_b(4))] = DSP_L2_BASE + 0x400;
        b2.cpu.gpr[usize::from(reg_b(5))] = DSP_UART0_BASE;
        b2.cpu.gpr[usize::from(reg_b(6))] = DSP_L2_BASE + 0x21000;
        b2.cpu.ctrl[C674xCtrlReg::Istp.idx()] = DSP_L2_BASE;
        b2.cpu.ctrl[C674xCtrlReg::Ier.idx()] = 1 | (1 << 5) | (1 << 6);
        b2.cpu
            .write_reg32(CTRL_BASE + C674xCtrlReg::Csr as u8, 0x101, 0xffff_ffff);
        b2.mmio_write(DSP_EDMA_BASE + 0x2230, 4, 1);
        b2.mmio_write(DSP_MCASP0_BASE + 0x44, 4, 0x1c1c);
        assert!(b2.add_timed_uart_cmd(trigger, &[0x5a]));
        b2.state.target_min_int5 = 1;
        b2.state.max_cycles = 3 * DSP_AUDIO_PERIOD;
        assert_eq!(b2.run(), C674xStatus::Ok);
        assert!(b2.state.int5_frames >= 1);
        assert!(!b2.target_reached());
    }

    // Same-timestamp timed commands totaling > 16 bytes must backpressure without RX FIFO loss
    {
        let mut b3 = DspBoard::new_boxed();
        let mut cmd16 = [0u8; 16];
        for (k, slot) in cmd16.iter_mut().enumerate() {
            *slot = 0x10 + k as u8;
        }
        let cmd3 = [0xa1u8, 0xb2, 0xc3];

        assert!(b3.add_timed_uart_cmd(10_000, &cmd16));
        assert!(b3.add_timed_uart_cmd(10_000, &cmd3));

        b3.cpu.cycle = 10_000;
        b3.service_peripherals();
        assert_eq!(b3.state.timed_cmds_injected, 1);
        assert_eq!(b3.state.timed_cmd_next, 1);
        assert_eq!(b3.state.uart_rx.count, 16);
        assert_eq!(b3.state.next_timed_cmd_cycle, u64::MAX);

        // Reading 3 bytes preserves cmd16[0..3] and re-arms cmd3 injection
        for &expected in &cmd16[..3] {
            assert_eq!(b3.mmio_read(DSP_UART0_BASE, 4), u64::from(expected));
        }
        assert_eq!(b3.state.next_timed_cmd_cycle, 10_000);
        b3.service_peripherals();
        assert_eq!(b3.state.timed_cmds_injected, 2);
        assert_eq!(b3.state.timed_cmd_next, 2);
        assert_eq!(b3.state.uart_rx.count, 16);

        for &expected in &cmd16[3..] {
            assert_eq!(b3.mmio_read(DSP_UART0_BASE, 4), u64::from(expected));
        }
        for &expected in &cmd3 {
            assert_eq!(b3.mmio_read(DSP_UART0_BASE, 4), u64::from(expected));
        }
        assert_eq!(b3.state.uart_rx.count, 0);
    }
}

// ---- Test 12: Built-In 368.64 MHz CPU-Budget Profiler & Overrun Detection ----

#[test]
fn test_cpu_budget_profiler() {
    // 12a: Normal within-budget INT5 ISR (toggles GP1[0]) + 12-tick 4 ms frame
    {
        let mut b = DspBoard::new_boxed();
        b.mmio_write(DSP_INTC_BASE + 0x104, 4, 0x08 << 8);
        b.mmio_write(DSP_EDMA_BASE + 0x4000, 4, 1 << 20);
        b.mmio_write(DSP_EDMA_BASE + 0x4000 + 0x08, 4, 0x0001_0008);
        b.mmio_write(DSP_EDMA_BASE + 0x4000 + 0x0c, 4, 0x1182_0000);
        b.mmio_write(DSP_EDMA_BASE + 0x4000 + 0x14, 4, 0x0000_ffff);
        b.mmio_write(DSP_EDMA_BASE + 0x2260, 4, 1);

        put_u32(b.l2_ram_mut(), 0x400, enc_idle());
        put_u32(b.l2_ram_mut(), 0x404, 0x0010_0362); // B.S2 B4
        put_u32(b.l2_ram_mut(), 0x408, enc_nop(5, 0));

        // INT5 vector at 0x0a0: STW A0, *+B5[0] (SET GP1[0]); NOP 9; STW A0, *+B6[0] (CLR GP1[0]); B IRP; NOP 5
        put_u32(b.l2_ram_mut(), 0x0a0, enc_stw_d(0, 5, 0, 1, 0, 0));
        put_u32(b.l2_ram_mut(), 0x0a4, enc_nop(9, 0));
        put_u32(b.l2_ram_mut(), 0x0a8, enc_stw_d(0, 6, 0, 1, 0, 0));
        put_u32(b.l2_ram_mut(), 0x0ac, enc_b_irp(0));
        put_u32(b.l2_ram_mut(), 0x0b0, enc_nop(5, 0));

        b.cpu.cache_invalidate();
        b.cpu.pc = DSP_L2_BASE + 0x400;
        b.cpu.gpr[usize::from(reg_a(0))] = 1 << 16;
        b.cpu.gpr[usize::from(reg_b(4))] = DSP_L2_BASE + 0x400;
        b.cpu.gpr[usize::from(reg_b(5))] = DSP_GPIO_BASE + 0x18; // SET_DATA01
        b.cpu.gpr[usize::from(reg_b(6))] = DSP_GPIO_BASE + 0x1c; // CLR_DATA01
        b.cpu.ctrl[C674xCtrlReg::Istp.idx()] = DSP_L2_BASE;
        b.cpu.ctrl[C674xCtrlReg::Ier.idx()] = 1 | (1 << 5);
        b.cpu
            .write_reg32(CTRL_BASE + C674xCtrlReg::Csr as u8, 0x101, 0xffff_ffff);

        b.mmio_write(DSP_EDMA_BASE + 0x2230, 4, 1);
        b.mmio_write(DSP_MCASP0_BASE + 0x44, 4, 0x1c1c);

        b.state.max_cycles = 12 * DSP_AUDIO_PERIOD + 50;
        assert_eq!(b.run(), C674xStatus::Ok);
        assert_eq!(b.state.profile.int5_count, 12);
        assert_eq!(b.state.profile.int5_cycles_min, 17);
        assert_eq!(b.state.profile.int5_cycles_max, 17);
        assert_eq!(b.state.profile.int5_overruns, 0);
        assert_eq!(b.state.profile.frame4ms_count, 1);
        assert!(b.state.profile.frame4ms_active_max < 1_000);
        assert_eq!(b.state.profile.frame4ms_overruns, 0);
        assert_eq!(b.state.profile.gp1_0_pulse_count, 12);
        assert_eq!(b.state.profile.gp1_0_cycles_min, 10);
        assert_eq!(b.state.profile.gp1_0_high_cycles, 120);
    }

    // 12b: Over-budget INT5 ISR (> 122,880 cycles) must record int5_overruns == 1
    {
        let mut b = DspBoard::new_boxed();
        put_u32(b.l2_ram_mut(), 0x400, 0x0010_0362); // B.S2 B4
        put_u32(b.l2_ram_mut(), 0x404, enc_nop(5, 0));
        // [A1] ADD.L1 -1, A1, A1
        put_u32(
            b.l2_ram_mut(),
            0x0a0,
            (4 << 29) | (1 << 23) | (1 << 18) | (0x1f << 13) | 0x0058,
        );
        // [A1] B.S2 B5
        put_u32(b.l2_ram_mut(), 0x0a4, (4 << 29) | (5 << 18) | 0x0000_0362);
        put_u32(b.l2_ram_mut(), 0x0a8, enc_nop(5, 0));
        put_u32(b.l2_ram_mut(), 0x0ac, enc_b_irp(0));
        put_u32(b.l2_ram_mut(), 0x0b0, enc_nop(5, 0));

        b.cpu.cache_invalidate();
        b.cpu.pc = DSP_L2_BASE + 0x400;
        b.cpu.gpr[usize::from(reg_a(1))] = 20_000; // 20000 * 7 = 140,000 cycles > 122,880
        b.cpu.gpr[usize::from(reg_b(4))] = DSP_L2_BASE + 0x400;
        b.cpu.gpr[usize::from(reg_b(5))] = DSP_L2_BASE + 0x0a0;
        b.cpu.ctrl[C674xCtrlReg::Istp.idx()] = DSP_L2_BASE;
        b.cpu.ctrl[C674xCtrlReg::Ier.idx()] = 1 | (1 << 5);
        b.cpu
            .write_reg32(CTRL_BASE + C674xCtrlReg::Csr as u8, 0x101, 0xffff_ffff);
        b.cpu.irq(5);

        b.state.max_cycles = 160_000;
        assert_eq!(b.run(), C674xStatus::Ok);
        assert_eq!(b.state.profile.int5_count, 1);
        assert!(b.state.profile.int5_cycles_max > DSP_INT5_BUDGET_CYCLES);
        assert_eq!(b.state.profile.int5_overruns, 1);
    }

    // 12c: Over-budget GP1[1] 4 ms AF-task pulse (> 1,474,560 cycles) records frame4ms_overruns
    {
        let mut b = DspBoard::new_boxed();
        b.cpu.cycle = 1_000;
        b.mmio_write(DSP_GPIO_BASE + 0x18, 4, 1 << 17);
        b.cpu.cycle = 1_000 + DSP_FRAME4MS_BUDGET_CYCLES + 100;
        b.mmio_write(DSP_GPIO_BASE + 0x1c, 4, 1 << 17);
        assert_eq!(b.state.profile.gp1_1_pulse_count, 1);
        assert_eq!(
            b.state.profile.gp1_1_cycles_max,
            DSP_FRAME4MS_BUDGET_CYCLES + 100
        );
        assert_eq!(b.state.profile.frame4ms_overruns, 1);
    }
}

// ---- Test 13: Fail-Loudly DVS Writer PC & dsp_dvs_state Guards ----

#[test]
fn test_dvs_writer_and_state_guards() {
    // 13a: Executing any of the three stock DVS NOR writer entrypoints trips guard
    let writers = [
        DSP_ADDR_DVS_FLASH_ERASE,
        DSP_ADDR_DVS_RECORD_APPEND,
        DSP_ADDR_DVS_RECORD_FLUSH,
    ];
    for &writer_pc in &writers {
        let mut b = DspBoard::new_boxed();
        let off = (writer_pc - DSP_L2_BASE) as usize;
        put_u32(b.l2_ram_mut(), off, enc_nop(1, 0));
        put_u32(b.l2_ram_mut(), off + 4, enc_nop(1, 0));
        b.cpu.cache_invalidate();
        b.cpu.pc = writer_pc;
        b.state.max_cycles = 10;

        assert_eq!(b.run(), C674xStatus::FaultFlashWrite);
        assert_eq!(b.state.dvs_guard_trip, DspGuardTrip::DvsWriterPc);
        assert_eq!(b.state.dvs_guard_pc, writer_pc);

        // Opting out (--allow-dvs-flash) lets the same PC execute cleanly
        b.reset();
        b.set_dvs_flash_guard(false);
        b.cpu.pc = writer_pc;
        b.state.max_cycles = 2;
        assert_eq!(b.run(), C674xStatus::Ok);
        assert_eq!(b.state.dvs_guard_trip, DspGuardTrip::None);
    }

    // 13b: dsp_dvs_state (0x11833300..0x11833327) allows pre-GIE dsp_dvs_init, blocks unexpected writes
    {
        let mut b = DspBoard::new_boxed();
        let init_off = (DSP_ADDR_DVS_INIT_LO - DSP_L2_BASE) as usize;

        put_u32(b.l2_ram_mut(), init_off, enc_stw_d(5, 4, 0, 1, 0, 0));
        put_u32(b.l2_ram_mut(), init_off + 4, enc_nop(1, 0));
        b.cpu.cache_invalidate();
        b.cpu.pc = DSP_ADDR_DVS_INIT_LO;
        b.cpu.gpr[usize::from(reg_a(5))] = 0x1122_3344;
        b.cpu.gpr[usize::from(reg_b(4))] = DSP_ADDR_DVS_STATE_LO;
        b.state.max_cycles = 2;
        assert_eq!(b.run(), C674xStatus::Ok);
        assert_eq!(b.state.dvs_state_init_writes, 1);
        assert_eq!(b.state.dvs_state_unexpected_writes, 0);

        // Unexpected write from outside dsp_dvs_init (0x11800400) MUST trip guard & NOT mutate L2!
        put_u32(b.l2_ram_mut(), 0x400, enc_stw_d(5, 4, 0, 1, 0, 0));
        put_u32(b.l2_ram_mut(), 0x404, enc_nop(1, 0));
        b.cpu.cache_invalidate();
        b.cpu.pc = DSP_L2_BASE + 0x400;
        b.cpu.gpr[usize::from(reg_a(5))] = 0xdead_beef;
        b.cpu.gpr[usize::from(reg_b(4))] = DSP_ADDR_DVS_STATE_LO;
        b.state.max_cycles = b.cpu.cycle + 4;
        assert_eq!(b.run(), C674xStatus::FaultFlashWrite);
        assert_eq!(b.state.dvs_guard_trip, DspGuardTrip::DvsStateWrite);
        assert_eq!(b.state.dvs_guard_pc, DSP_L2_BASE + 0x400);
        assert_eq!(b.state.dvs_guard_addr, DSP_ADDR_DVS_STATE_LO);
        assert_eq!(b.state.dvs_state_unexpected_writes, 1);
        // Original init value must still be intact (blocked write did not corrupt L2)
        assert_eq!(
            b.state.l2_ram[(DSP_ADDR_DVS_STATE_LO - DSP_L2_BASE) as usize],
            0x44
        );

        // With --allow-dvs-flash, unexpected write is permitted
        b.reset();
        b.set_dvs_flash_guard(false);
        b.cpu.pc = DSP_L2_BASE + 0x400;
        b.cpu.gpr[usize::from(reg_a(5))] = 0xdead_beef;
        b.cpu.gpr[usize::from(reg_b(4))] = DSP_ADDR_DVS_STATE_LO;
        b.state.max_cycles = 2;
        assert_eq!(b.run(), C674xStatus::Ok);
        assert_eq!(
            b.state.l2_ram[(DSP_ADDR_DVS_STATE_LO - DSP_L2_BASE) as usize],
            0xef
        );
    }
}

// ---- Test 14: JEDEC CFI NOR Flash State Machine & SBL Protection ----

#[test]
#[allow(clippy::too_many_lines)]
fn test_dvs_cfi_nor_flash() {
    // 14a: Write-buffer programming (16 halfwords), real NOR old&new ANDing, and 64 KiB sector erase
    {
        let mut b = DspBoard::new_boxed();
        let base0 = 0x6018_0000u32; // CH1 sector 0
        let base1 = 0x6019_0000u32; // CH1 sector 1

        b.attach_dvs_nor(vec![0xffu8; DSP_DVS_NOR_SIZE].into_boxed_slice());
        b.set_dvs_flash_guard(false);
        b.set_dvs_cfi(true);

        // Erased flash reads 0xFFFF
        assert_eq!(b.mmio_read(base0, 2), 0xffff);

        // 16-word write-buffer burst at base0 using odd unlock address 0x60000555
        b.mmio_write(0x6000_0aaa, 2, 0x00aa);
        b.mmio_write(0x6000_0555, 2, 0x0055);
        b.mmio_write(base0, 2, 0x0025);
        b.mmio_write(base0, 2, 0x000f); // 16 words
        for i in 0u32..16 {
            b.mmio_write(base0 + i * 2, 2, u64::from(0x55a0u16 + i as u16));
        }
        // Data must NOT be committed until 0x29 confirm
        assert_eq!(b.mmio_read(base0, 2), 0xffff);
        b.mmio_write(base0, 2, 0x0029);
        assert_eq!(b.cpu.status_enum(), C674xStatus::Ok);
        assert_eq!(b.state.emifa_sbl_faults, 0);
        assert_eq!(b.state.dvs_cfi_wbuf_programs, 1);
        assert_eq!(b.state.dvs_cfi_state, DspCfiState::Idle);
        for i in 0u32..16 {
            assert_eq!(
                b.mmio_read(base0 + i * 2, 2),
                u64::from(0x55a0u16 + i as u16)
            );
        }

        // Real NOR AND-programming: programming 0x0FF0 over 0x55A0 yields 0x05A0
        b.mmio_write(0x6000_0aaa, 2, 0x00aa);
        b.mmio_write(0x6000_0554, 2, 0x0055);
        b.mmio_write(base0, 2, 0x0025);
        b.mmio_write(base0, 2, 0x0000); // 1 word
        b.mmio_write(base0, 2, 0x0ff0);
        b.mmio_write(base0, 2, 0x0029);
        assert_eq!(b.cpu.status_enum(), C674xStatus::Ok);
        assert_eq!(b.state.dvs_cfi_wbuf_programs, 2);
        assert_eq!(b.mmio_read(base0, 2), 0x05a0);

        // Also program 1 word in adjacent sector 1 to verify sector erase isolation
        b.mmio_write(0x6000_0aaa, 2, 0x00aa);
        b.mmio_write(0x6000_0554, 2, 0x0055);
        b.mmio_write(base1, 2, 0x0025);
        b.mmio_write(base1, 2, 0x0000);
        b.mmio_write(base1, 2, 0x1234);
        b.mmio_write(base1, 2, 0x0029);
        let mut out = [0u8; 4];
        assert_eq!(b.read_dvs_nor(base1, &mut out[..2]), 2);
        assert_eq!(out[0], 0x34);
        assert_eq!(out[1], 0x12);

        // 17-word burst (count=16 > MX29GL640E 16-word max) must abort without programming
        b.mmio_write(0x6000_0aaa, 2, 0x00aa);
        b.mmio_write(0x6000_0554, 2, 0x0055);
        b.mmio_write(base0 + 0x40, 2, 0x0025);
        b.mmio_write(base0 + 0x40, 2, 0x0010); // 17 words
        assert_eq!(b.state.dvs_cfi_state, DspCfiState::Idle);

        // Burst crossing a 32-byte write-buffer page (0x6018005E -> 0x60180060) must abort
        b.mmio_write(0x6000_0aaa, 2, 0x00aa);
        b.mmio_write(0x6000_0554, 2, 0x0055);
        b.mmio_write(base0 + 0x5e, 2, 0x0025);
        b.mmio_write(base0 + 0x5e, 2, 0x0001); // 2 words
        b.mmio_write(base0 + 0x5e, 2, 0x1111);
        b.mmio_write(base0 + 0x60, 2, 0x2222);
        b.mmio_write(base0 + 0x5e, 2, 0x0029);
        assert_eq!(b.state.dvs_cfi_state, DspCfiState::Idle);
        assert_eq!(b.state.dvs_cfi_wbuf_programs, 3);
        assert_eq!(b.mmio_read(base0 + 0x5e, 2), 0xffff);
        assert_eq!(b.mmio_read(base0 + 0x60, 2), 0xffff);

        // 6-cycle JEDEC sector erase on sector 0 clears base0 back to 0xFFFF, keeps base1 intact
        b.mmio_write(0x6000_0aaa, 2, 0x00aa);
        b.mmio_write(0x6000_0555, 2, 0x0055);
        b.mmio_write(0x6000_0aaa, 2, 0x0080);
        b.mmio_write(0x6000_0aaa, 2, 0x00aa);
        b.mmio_write(0x6000_0555, 2, 0x0055);
        b.mmio_write(base0, 2, 0x0030);
        assert_eq!(b.cpu.status_enum(), C674xStatus::Ok);
        assert_eq!(b.state.emifa_sbl_faults, 0);
        assert_eq!(b.state.dvs_cfi_sectors_erased, 1);
        assert_eq!(b.mmio_read(base0, 2), 0xffff);
        assert_eq!(b.mmio_read(base1, 2), 0x1234);

        // Reset clears CFI FSM state while preserving NOR flash contents
        b.mmio_write(0x6000_0aaa, 2, 0x00aa);
        assert_eq!(b.state.dvs_cfi_state, DspCfiState::Unlock1);
        b.reset();
        assert_eq!(b.state.dvs_cfi_state, DspCfiState::Idle);
        assert!(b.state.dvs_nor_buf.is_some());
        assert_eq!(b.mmio_read(base1, 2), 0x1234);
    }

    // 14b: Unlock followed by SBL sector erase (< 0x60180000) MUST hard-fault
    {
        let mut b = DspBoard::new_boxed();
        b.set_dvs_flash_guard(false);
        b.set_dvs_cfi(true);
        b.mmio_write(0x6000_0aaa, 2, 0x00aa);
        b.mmio_write(0x6000_0554, 2, 0x0055);
        b.mmio_write(0x6000_0aaa, 2, 0x0080);
        b.mmio_write(0x6000_0aaa, 2, 0x00aa);
        b.mmio_write(0x6000_0554, 2, 0x0055);
        b.mmio_write(0x6017_0000, 2, 0x0030);
        assert_eq!(b.cpu.status_enum(), C674xStatus::FaultFlashWrite);
        assert_eq!(b.state.dvs_guard_trip, DspGuardTrip::EmifaSbl);
        assert_eq!(b.state.emifa_sbl_faults, 1);
        assert_eq!(b.state.dvs_cfi_sectors_erased, 0);
    }

    // 14c: Unlock followed by SBL write-buffer setup (< 0x60180000) MUST hard-fault
    {
        let mut b = DspBoard::new_boxed();
        b.set_dvs_flash_guard(false);
        b.set_dvs_cfi(true);
        b.mmio_write(0x6000_0aaa, 2, 0x00aa);
        b.mmio_write(0x6000_0554, 2, 0x0055);
        b.mmio_write(0x6000_0000, 2, 0x0025);
        assert_eq!(b.cpu.status_enum(), C674xStatus::FaultFlashWrite);
        assert_eq!(b.state.dvs_guard_trip, DspGuardTrip::EmifaSbl);
        assert_eq!(b.state.emifa_sbl_faults, 1);
    }

    // 14d: Non-unlock write to SBL or unlock write while dvs_flash_guard == true MUST hard-fault
    {
        let mut b = DspBoard::new_boxed();
        b.set_dvs_cfi(true);
        b.mmio_write(0x6000_0aaa, 2, 0x00aa);
        assert_eq!(b.cpu.status_enum(), C674xStatus::FaultFlashWrite);
        assert_eq!(b.state.dvs_guard_trip, DspGuardTrip::EmifaSbl);
        assert_eq!(b.state.emifa_sbl_faults, 1);

        b.reset();
        b.set_dvs_flash_guard(false);
        b.set_dvs_cfi(true);
        b.mmio_write(0x6000_0aaa, 2, 0x1234);
        assert_eq!(b.cpu.status_enum(), C674xStatus::FaultFlashWrite);
        assert_eq!(b.state.dvs_guard_trip, DspGuardTrip::EmifaSbl);
        assert_eq!(b.state.emifa_sbl_faults, 1);
    }
}

// ---- Additional Unit Tests: .dat Loader, Guard Trip Names, & Slice-Crossing IDLE ----

fn build_dat(entry: u32, sections: &[(u32, &[u8])]) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&entry.to_le_bytes());
    for &(addr, bytes) in sections {
        body.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        body.extend_from_slice(&addr.to_le_bytes());
        body.extend_from_slice(bytes);
    }
    body.extend_from_slice(&0u32.to_le_bytes()); // terminator
    let total_len = (8 + body.len()) as u32;
    let sum: u32 = body
        .iter()
        .fold(0u32, |acc, &b| acc.wrapping_add(u32::from(b)));
    let mut out = Vec::with_capacity(total_len as usize);
    out.extend_from_slice(&total_len.to_le_bytes());
    out.extend_from_slice(&sum.to_le_bytes());
    out.extend_from_slice(&body);
    out
}

#[test]
fn test_dat_loader_validation_and_guard_names() {
    let mut b = DspBoard::new_boxed();
    let code = [0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
    let data = [0xaau8, 0xbb, 0xcc, 0xdd];
    let valid = build_dat(
        DSP_L2_BASE + 0x400,
        &[(DSP_L2_BASE + 0x400, &code), (DSP_L2_BASE + 0x800, &data)],
    );
    assert_eq!(b.load_dat(&valid), Some(DSP_L2_BASE + 0x400));
    assert_eq!(b.read_l2(DSP_L2_BASE + 0x400), 0x11);
    assert_eq!(b.read_l2(DSP_L2_BASE + 0x803), 0xdd);
    assert_eq!(b.read_l2(0), 0);

    // Corrupt checksum rejected without mutating L2
    let mut bad_sum = valid.clone();
    bad_sum[12] ^= 1;
    assert_eq!(b.load_dat(&bad_sum), None);
    assert_eq!(b.read_l2(DSP_L2_BASE + 0x400), 0x11);

    // Overlapping sections rejected
    let overlap = build_dat(
        DSP_L2_BASE + 0x400,
        &[(DSP_L2_BASE + 0x400, &code), (DSP_L2_BASE + 0x404, &data)],
    );
    assert_eq!(b.load_dat(&overlap), None);

    // Entry point outside loaded sections rejected
    let bad_entry = build_dat(DSP_L2_BASE + 0x100, &[(DSP_L2_BASE + 0x400, &code)]);
    assert_eq!(b.load_dat(&bad_entry), None);

    // Unaligned address rejected
    let unaligned = build_dat(DSP_L2_BASE + 0x402, &[(DSP_L2_BASE + 0x402, &code)]);
    assert_eq!(b.load_dat(&unaligned), None);

    // Misaligned entry point inside a word-aligned section rejected without mutating L2
    let unaligned_entry = build_dat(DSP_L2_BASE + 0x401, &[(DSP_L2_BASE + 0x400, &code)]);
    assert_eq!(b.load_dat(&unaligned_entry), None);
    assert_eq!(b.read_l2(DSP_L2_BASE + 0x400), 0x11);

    // Out-of-bounds L2 section rejected
    let oob = build_dat(DSP_L2_END - 4, &[(DSP_L2_END - 4, &code)]);
    assert_eq!(b.load_dat(&oob), None);

    // Guard trip names
    assert_eq!(dsp_guard_trip_name(0), "none");
    assert_eq!(dsp_guard_trip_name(1), "emifa_sbl_write");
    assert_eq!(dsp_guard_trip_name(2), "emifa_nor_write");
    assert_eq!(dsp_guard_trip_name(3), "dvs_writer_entry");
    assert_eq!(dsp_guard_trip_name(4), "dvs_state_unexpected_write");
    assert_eq!(dsp_guard_trip_name(99), "unknown");
}

#[test]
fn test_step_cycles_preserves_idle_and_wakes_on_uart() {
    let mut b = DspBoard::new_boxed();
    // Map UART0 event 0x26 -> INT6
    b.mmio_write(DSP_INTC_BASE + 0x104, 4, 0x26 << 16);
    b.mmio_write(DSP_UART0_BASE + 0x04, 4, 1); // ERBI

    // Program at 0x400: IDLE; NOP 1; NOP 1
    put_u32(b.l2_ram_mut(), 0x400, enc_idle());
    put_u32(b.l2_ram_mut(), 0x404, enc_nop(1, 0));
    put_u32(b.l2_ram_mut(), 0x408, enc_nop(1, 0));
    // INT6 at 0x0c0: LDW *+B5[0], A0; NOP 4; STW A0, *+B5[0] (echo); B IRP; NOP 5
    put_u32(b.l2_ram_mut(), 0x0c0, enc_ldw_d(5, 0, 0, 1, 0, 0));
    put_u32(b.l2_ram_mut(), 0x0c4, enc_nop(4, 0));
    put_u32(b.l2_ram_mut(), 0x0c8, enc_stw_d(0, 5, 0, 1, 0, 0));
    put_u32(b.l2_ram_mut(), 0x0cc, enc_b_irp(0));
    put_u32(b.l2_ram_mut(), 0x0d0, enc_nop(5, 0));

    b.cpu.cache_invalidate();
    b.cpu.pc = DSP_L2_BASE + 0x400;
    b.cpu.gpr[usize::from(reg_b(5))] = DSP_UART0_BASE;
    b.cpu.ctrl[C674xCtrlReg::Istp.idx()] = DSP_L2_BASE;
    b.cpu.ctrl[C674xCtrlReg::Ier.idx()] = 1 | (1 << 6);
    b.cpu
        .write_reg32(CTRL_BASE + C674xCtrlReg::Csr as u8, 0x101, 0xffff_ffff);

    // Step 100 cycles with no events -> stays cleanly in IDLE (allow_external_wake = true)
    assert_eq!(b.step_cycles(100), C674xStatus::Ok);
    assert_eq!(b.cpu.in_idle, 1);
    assert_eq!(b.cpu.cycle, 100);

    // Push a UART0 RX byte -> wakes from IDLE on next slice and echoes it back
    b.uart_push_rx(0x42);
    assert_eq!(b.step_cycles(50), C674xStatus::Ok);
    assert_eq!(b.cpu.in_idle, 0);
    assert_eq!(b.uart_pop_tx(), Some(0x42));
    assert_eq!(b.uart_pop_tx(), None);
}
