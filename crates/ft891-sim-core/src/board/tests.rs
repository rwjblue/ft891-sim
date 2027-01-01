//! Dual-MCU and Tri-MCU [`Board`] unit tests.

extern crate std;

use std::boxed::Box;
use std::vec;

use super::*;

fn put_be32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_be_bytes());
}

fn new_test_board() -> Box<Board> {
    Board::new_boxed()
}

#[test]
fn synthetic_dual_mcu_board() {
    let mut b = new_test_board();
    let mut main_rom = vec![0xffu8; 0x1000];
    let mut panel_rom = vec![0xffu8; 0x1000];

    put_be32(&mut main_rom, 0, 0x0000_0400);
    put_be32(&mut main_rom, 88 * 4, 0x0000_0500);
    put_be32(&mut panel_rom, 0, 0x0000_0400);
    put_be32(&mut panel_rom, 101 * 4, 0x0000_0500);

    let mcode: &[u8] = &[
        0x7a, 0x07, 0x00, 0xff, 0xbf, 0x00, // mov.l #0xffbf00, er7
        0x01, 0x7d, 0x48, 0x20, 0x00, 0xff, 0xff, 0x32, // io_intcr = 0x20
        0x01, 0x7d, 0x48, 0x50, 0x00, 0xff, 0xfd, 0x4b, // io_iprf = 0x50
        0x01, 0x7d, 0x48, 0x01, 0x00, 0xff, 0xff, 0xc4, // io_tier_0 = 1
        0x01, 0x7d, 0x48, 0x01, 0x00, 0xff, 0xff, 0xbc, // io_tstr = 1
        0x01, 0x7d, 0x48, 0x30, 0x00, 0xff, 0xff, 0x62, // io_scr_2 = 0x30
        0x01, 0x7d, 0x48, 0x30, 0x00, 0xff, 0xfe, 0x92, // io_scr_4 = 0x30
        0x01, 0x7d, 0x48, 0x30, 0x00, 0xff, 0xf6, 0x02, // io_scr_5 = 0x30
        0x01, 0x7d, 0x48, 0xf0, 0x00, 0xff, 0xff, 0x63, // TDR2=0xf0
        0x01, 0x7d, 0x48, 0x00, 0x00, 0xff, 0xff, 0x64, // SSR2=0
        0x01, 0x7d, 0x48, 0x5a, 0x00, 0xff, 0xf6, 0x03, // TDR5=0x5a
        0x01, 0x7d, 0x48, 0x00, 0x00, 0xff, 0xf6, 0x04, // SSR5=0
        0x01, 0x7d, 0x48, 0x24, 0x00, 0xff, 0xff, 0xa0, // ADCSR = 0x24
        0x6a, 0x28, 0x00, 0xff, 0xff, 0x98, // mov.b @0xffff98:32, r0l
        0x6a, 0xa8, 0x00, 0xff, 0x21, 0x01, // mov.b r0l, @0xff2101:32
        0x01, 0x41, 0x07, 0x00, // ldc #0, exr
        0x6a, 0x28, 0x00, 0xff, 0xf6, 0x04, // mov.b @io_ssr_5:32, r0l
        0x73, 0x68, // btst #6, r0l
        0x47, 0x14, // beq skip_sci5
        0x6a, 0x28, 0x00, 0xff, 0xf6, 0x05, // mov.b @io_rdr_5:32, r0l
        0x6a, 0xa8, 0x00, 0xff, 0x21, 0x02, // mov.b r0l, @0xff2102:32
        0x01, 0x7d, 0x48, 0x80, 0x00, 0xff, 0xf6, 0x04, // clear RDRF
        0x6a, 0x28, 0x00, 0xff, 0xfe, 0x94, // mov.b @io_ssr_4:32, r0l
        0x73, 0x68, // btst #6, r0l
        0x47, 0x1e, // beq skip_cat
        0x6a, 0x28, 0x00, 0xff, 0xfe, 0x95, // mov.b @io_rdr_4:32, r0l
        0x01, 0x7d, 0x48, 0x80, 0x00, 0xff, 0xfe, 0x94, // clear RDRF
        0x0a, 0x08, // inc.b r0l
        0x6a, 0xa8, 0x00, 0xff, 0xfe, 0x93, // mov.b r0l, @io_tdr_4:32
        0x01, 0x7d, 0x48, 0x00, 0x00, 0xff, 0xfe, 0x94, // clear TDRE -> tx
        0x01, 0x80, // sleep
        0x5a, 0x00, 0x04, 0x76, // jmp @0x000476
    ];
    let misr: [u8; 24] = [
        0x01, 0x00, 0x6d, 0xf0, 0x6a, 0x28, 0x00, 0xff, 0x21, 0x00, 0x0a, 0x08, 0x6a, 0xa8, 0x00,
        0xff, 0x21, 0x00, 0x01, 0x00, 0x6d, 0x70, 0x56, 0x70,
    ];
    main_rom[0x0400..0x0400 + mcode.len()].copy_from_slice(mcode);
    main_rom[0x0500..0x0500 + misr.len()].copy_from_slice(&misr);

    let pcode: [u8; 136] = [
        0x7a, 0x07, 0x00, 0xff, 0xbf, 0x00, 0x01, 0x7d, 0x48, 0x20, 0x00, 0xff, 0xff, 0x32, 0x01,
        0x7d, 0x48, 0x03, 0x00, 0xff, 0xfd, 0x4c, 0x01, 0x7d, 0x48, 0x01, 0x00, 0xff, 0xff, 0xf4,
        0x01, 0x7d, 0x48, 0x08, 0x00, 0xff, 0xff, 0xbc, 0x01, 0x7d, 0x48, 0x30, 0x00, 0xff, 0xfe,
        0x92, 0x01, 0x7d, 0x48, 0xaa, 0x00, 0xff, 0x24, 0xf6, 0x01, 0x7d, 0x48, 0x40, 0x00, 0xff,
        0xfb, 0xa6, 0x01, 0x41, 0x07, 0x00, 0x6a, 0x28, 0x00, 0xff, 0xfb, 0xa3, 0x6a, 0xa8, 0x00,
        0xff, 0x21, 0x01, 0x6a, 0x28, 0x00, 0xff, 0xff, 0xd7, 0x6a, 0xa8, 0x00, 0xff, 0x21, 0x02,
        0x6a, 0x28, 0x00, 0xff, 0xfe, 0x94, 0x73, 0x68, 0x47, 0x1e, 0x6a, 0x28, 0x00, 0xff, 0xfe,
        0x95, 0x01, 0x7d, 0x48, 0x80, 0x00, 0xff, 0xfe, 0x94, 0x17, 0x08, 0x6a, 0xa8, 0x00, 0xff,
        0xfe, 0x93, 0x01, 0x7d, 0x48, 0x00, 0x00, 0xff, 0xfe, 0x94, 0x01, 0x80, 0x5a, 0x00, 0x04,
        0x42,
    ];
    panel_rom[0x0400..0x0400 + pcode.len()].copy_from_slice(&pcode);
    panel_rom[0x0500..0x0500 + misr.len()].copy_from_slice(&misr);

    b.load_main_flash(&main_rom);
    b.load_panel_flash(&panel_rom);
    b.reset();

    b.set_key(KeyId::F as u32, true);
    b.turn_main_dial(7);
    b.set_meters(0x33, 0x99, 0x80, 0x10, 0x20, 0x30, 0x40);
    assert_eq!(b.cat_write(b"AB"), 2);

    assert!(b.step_ms(10).is_ok());
    assert_eq!(b.sim_ms, 10);
    assert!(b.read_main_ram(0x00ff_2100) >= 8);
    assert!(b.read_panel_ram(0x00ff_2100) >= 8);
    assert_eq!(b.read_main_ram(0x00ff_2101), 0x99);
    assert!(b.dsp_mock.state.link_ready);
    assert_eq!(b.read_main_ram(0x00ff_2102), 0xa5);
    assert_eq!(b.read_panel_ram(0x00ff_2101), 0xfd);
    assert_eq!(b.read_panel_ram(0x00ff_2102), 7);
    assert_eq!(b.lcd_framebuffer()[0], 0xaa);
    assert!(b.lcd_write_count >= 1);
    assert_eq!(b.panel_leds(), 0x40);

    let mut cat_out = [0u8; 8];
    let n = b.cat_read(&mut cat_out);
    assert_eq!(&cat_out[..n], b"BC");
}

#[test]
fn tx_adc_select_and_masked_timer_latch() {
    let mut b = new_test_board();
    let mut main_rom = vec![0xffu8; 0x1000];
    let mut panel_rom = vec![0xffu8; 0x1000];
    put_be32(&mut main_rom, 0, 0x0000_0400);
    put_be32(&mut main_rom, 88 * 4, 0x0000_0500);
    put_be32(&mut panel_rom, 0, 0x0000_0400);

    let mcode: [u8; 102] = [
        0x7a, 0x07, 0x00, 0xff, 0xbf, 0x00, 0x01, 0x7d, 0x48, 0x20, 0x00, 0xff, 0xff, 0x32, 0x01,
        0x7d, 0x48, 0x50, 0x00, 0xff, 0xfd, 0x4b, 0x01, 0x7d, 0x48, 0x01, 0x00, 0xff, 0xff, 0xc4,
        0x01, 0x7d, 0x48, 0x01, 0x00, 0xff, 0xff, 0xbc, 0x01, 0x7d, 0x48, 0x00, 0x00, 0xff, 0x20,
        0x11, 0x01, 0x7d, 0x48, 0x22, 0x00, 0xff, 0xff, 0xa0, 0x6a, 0x28, 0x00, 0xff, 0xff, 0x94,
        0x6a, 0xa8, 0x00, 0xff, 0x21, 0x10, 0x01, 0x7d, 0x48, 0x80, 0x00, 0xff, 0x20, 0x11, 0x01,
        0x7d, 0x48, 0x22, 0x00, 0xff, 0xff, 0xa0, 0x6a, 0x28, 0x00, 0xff, 0xff, 0x94, 0x6a, 0xa8,
        0x00, 0xff, 0x21, 0x11, 0x01, 0x41, 0x07, 0x00, 0x01, 0x80, 0x01, 0x80,
    ];
    let misr: [u8; 10] = [0x01, 0x7d, 0x48, 0x55, 0x00, 0xff, 0x21, 0x12, 0x56, 0x70];
    main_rom[0x0400..0x0400 + mcode.len()].copy_from_slice(&mcode);
    main_rom[0x0500..0x0500 + misr.len()].copy_from_slice(&misr);
    panel_rom[0x0400..0x0402].copy_from_slice(&[0x01, 0x80]);

    b.load_main_flash(&main_rom);
    b.load_panel_flash(&panel_rom);
    b.reset();
    b.set_meters(0x33, 0x8a, 0x88, 0x10, 0x20, 0x30, 0x40);
    b.main_insns_per_slice = 2;
    assert!(b.step_ms(2).is_ok());
    assert_eq!(b.read_main_ram(0x00ff_2110), 0x33);
    assert_eq!(b.read_main_ram(0x00ff_2111), 0x88);
    assert_eq!(b.read_main_ram(0x00ff_2112), 0x55);
}

#[test]
fn critical_section_loop_cannot_starve_timer_irq() {
    let mut b = new_test_board();
    let mut main_rom = vec![0xffu8; 0x1000];
    let mut panel_rom = vec![0xffu8; 0x1000];
    put_be32(&mut main_rom, 0, 0x0000_0400);
    put_be32(&mut panel_rom, 0, 0x0000_0400);
    put_be32(&mut panel_rom, 101 * 4, 0x0000_0500);

    main_rom[0x0400..0x0402].copy_from_slice(&[0x01, 0x80]);
    let pcode: [u8; 56] = [
        0x7a, 0x07, 0x00, 0xff, 0xbf, 0x00, 0x01, 0x7d, 0x48, 0x20, 0x00, 0xff, 0xff, 0x32, 0x01,
        0x7d, 0x48, 0x03, 0x00, 0xff, 0xfd, 0x4c, 0x01, 0x7d, 0x48, 0x01, 0x00, 0xff, 0xff, 0xf4,
        0x01, 0x7d, 0x48, 0x08, 0x00, 0xff, 0xff, 0xbc, 0x01, 0x41, 0x07, 0x00, 0x00, 0x00, 0x01,
        0x41, 0x07, 0x7f, 0x00, 0x00, 0x01, 0x41, 0x07, 0x78, 0x40, 0xf4,
    ];
    let pisr: [u8; 24] = [
        0x01, 0x00, 0x6d, 0xf0, 0x6a, 0x28, 0x00, 0xff, 0x21, 0x20, 0x0a, 0x08, 0x6a, 0xa8, 0x00,
        0xff, 0x21, 0x20, 0x01, 0x00, 0x6d, 0x70, 0x56, 0x70,
    ];
    panel_rom[0x0400..0x0400 + pcode.len()].copy_from_slice(&pcode);
    panel_rom[0x0500..0x0500 + pisr.len()].copy_from_slice(&pisr);

    b.load_main_flash(&main_rom);
    b.load_panel_flash(&panel_rom);
    b.reset();
    b.panel_insns_per_slice = 2_000;
    assert!(b.step_ms(5).is_ok());
    assert!(b.read_panel_ram(0x00ff_2120) >= 4);
}

#[test]
#[allow(clippy::too_many_lines)]
fn wdt_cw_enc3_and_fc50() {
    let mut b = new_test_board();
    let mut main_rom = vec![0xffu8; 0x1000];
    let mut panel_rom = vec![0xffu8; 0x1000];
    put_be32(&mut main_rom, 0, 0x0000_0400);
    put_be32(&mut main_rom, 88 * 4, 0x0000_0500);
    put_be32(&mut panel_rom, 0, 0x0000_0400);
    put_be32(&mut panel_rom, 101 * 4, 0x0000_0500);

    let mcode: &[u8] = &[
        0x7a, 0x07, 0x00, 0xff, 0xbf, 0x00, 0x01, 0x7d, 0x48, 0x20, 0x00, 0xff, 0xff, 0x32, 0x01,
        0x7d, 0x48, 0x50, 0x00, 0xff, 0xfd, 0x4b, 0x01, 0x7d, 0x48, 0x01, 0x00, 0xff, 0xff, 0xc4,
        0x01, 0x7d, 0x48, 0x01, 0x00, 0xff, 0xff, 0xbc, 0x79, 0x00, 0xa5, 0x26, 0x6b, 0xa0, 0x00,
        0xff, 0xff, 0xa4, 0x79, 0x00, 0x5a, 0x00, 0x6b, 0xa0, 0x00, 0xff, 0xff, 0xa4, 0x01, 0x7d,
        0x48, 0x30, 0x00, 0xff, 0xf6, 0x12, 0x01, 0x7d, 0x48, 0xff, 0x00, 0xff, 0xf6, 0x13, 0x01,
        0x7d, 0x48, 0x00, 0x00, 0xff, 0xf6, 0x14, 0x01, 0x7d, 0x48, 0xf0, 0x00, 0xff, 0xf6, 0x13,
        0x01, 0x7d, 0x48, 0x00, 0x00, 0xff, 0xf6, 0x14, 0x01, 0x7d, 0x48, 0x12, 0x00, 0xff, 0xf6,
        0x13, 0x01, 0x7d, 0x48, 0x00, 0x00, 0xff, 0xf6, 0x14, 0x01, 0x7d, 0x48, 0x34, 0x00, 0xff,
        0xf6, 0x13, 0x01, 0x7d, 0x48, 0x00, 0x00, 0xff, 0xf6, 0x14, 0x01, 0x41, 0x07, 0x00, 0x6a,
        0x28, 0x00, 0xff, 0xff, 0x41, 0x6a, 0xa8, 0x00, 0xff, 0x21, 0x30, 0x6a, 0x28, 0x00, 0xff,
        0xfb, 0xa1, 0x6a, 0xa8, 0x00, 0xff, 0x21, 0x31, 0x6a, 0x28, 0x00, 0xff, 0xf6, 0x14, 0x73,
        0x68, 0x47, 0x20, 0x6a, 0x28, 0x00, 0xff, 0xf6, 0x15, 0x01, 0x7d, 0x48, 0x80, 0x00, 0xff,
        0xf6, 0x14, 0x6a, 0xa8, 0x00, 0xff, 0x21, 0x34, 0x6a, 0x28, 0x00, 0xff, 0x21, 0x32, 0x0a,
        0x08, 0x6a, 0xa8, 0x00, 0xff, 0x21, 0x32, 0x6a, 0x28, 0x00, 0xff, 0x21, 0x33, 0x46, 0x0a,
        0x79, 0x00, 0x5a, 0x00, 0x6b, 0xa0, 0x00, 0xff, 0xff, 0xa4, 0x01, 0x80, 0x5a, 0x00, 0x04,
        0x86,
    ];
    let pcode: [u8; 100] = [
        0x7a, 0x07, 0x00, 0xff, 0xbf, 0x00, 0x01, 0x7d, 0x48, 0x20, 0x00, 0xff, 0xff, 0x32, 0x01,
        0x7d, 0x48, 0x03, 0x00, 0xff, 0xfd, 0x4c, 0x01, 0x7d, 0x48, 0x01, 0x00, 0xff, 0xff, 0xf4,
        0x01, 0x7d, 0x48, 0x08, 0x00, 0xff, 0xff, 0xbc, 0x79, 0x00, 0xa5, 0x26, 0x6b, 0xa0, 0x00,
        0xff, 0xff, 0xa4, 0x01, 0x41, 0x07, 0x00, 0x79, 0x00, 0x5a, 0x00, 0x6b, 0xa0, 0x00, 0xff,
        0xff, 0xa4, 0x6a, 0x28, 0x00, 0xff, 0xfb, 0x27, 0x6a, 0xa8, 0x00, 0xff, 0x21, 0x30, 0x01,
        0x7d, 0x48, 0x20, 0x00, 0xff, 0xff, 0xa0, 0x6a, 0x28, 0x00, 0xff, 0xff, 0x90, 0x6a, 0xa8,
        0x00, 0xff, 0x21, 0x31, 0x01, 0x80, 0x5a, 0x00, 0x04, 0x34,
    ];
    main_rom[0x0400..0x0400 + mcode.len()].copy_from_slice(mcode);
    main_rom[0x0500..0x0502].copy_from_slice(&[0x56, 0x70]);
    panel_rom[0x0400..0x0400 + pcode.len()].copy_from_slice(&pcode);
    panel_rom[0x0500..0x0502].copy_from_slice(&[0x56, 0x70]);

    b.load_main_flash(&main_rom);
    b.load_panel_flash(&panel_rom);
    b.set_fc50(true, 10);
    b.set_wdt_timeout(5, 5);
    b.reset();

    assert!(b.step_ms(3).is_ok());
    assert!(b.main_mcu.wdt.kick_count >= 3);
    assert!(b.panel_mcu.wdt.kick_count >= 3);
    assert!(b.main_mcu.wdt.max_gap_ms <= 1);
    assert_eq!(b.main_mcu.wdt.overflow_count, 0);
    assert_eq!(b.read_main_ram(0x00ff_2131), 0xf9);
    assert!(b.fc50.announced);
    assert_eq!(b.fc50.cmd_count, 1);
    assert!(b.fc50.wait_active);
    assert_eq!(b.read_main_ram(0x00ff_2132), 2);
    assert_eq!(b.read_main_ram(0x00ff_2134), 0xa0);

    b.set_cw_key(true, false, false);
    assert!(b.step_ms(2).is_ok());
    assert_eq!(b.read_main_ram(0x00ff_2130), !0x08u8);

    b.set_cw_key(false, true, true);
    assert!(b.step_ms(2).is_ok());
    assert_eq!(b.read_main_ram(0x00ff_2130), !(0x04u8 | 0x40u8));

    b.turn_enc3(7);
    b.set_af_pot(0xc3);
    assert!(b.step_ms(2).is_ok());
    assert_eq!(b.read_panel_ram(0x00ff_2130), 7);
    assert_eq!(b.read_panel_ram(0x00ff_2131), 0xc3);

    assert!(b.step_ms(6).is_ok());
    assert!(!b.fc50.wait_active);
    assert_eq!(b.read_main_ram(0x00ff_2132), 3);
    assert_eq!(b.read_main_ram(0x00ff_2134), 0xa1);

    // Sidetone decoding
    assert_eq!(b.sidetone_hz(), 0);
    b.main_mcu.io[0x0ff4] = 0x01;
    b.main_mcu.ram[(0x00ff_2462 - RAM_BASE) as usize] = 0x14;
    b.main_mcu.ram[(0x00ff_2463 - RAM_BASE) as usize] = 0xc8;
    b.main_mcu.ram[(0x00ff_2471 - RAM_BASE) as usize] = 0x00;
    assert_eq!(b.sidetone_hz(), 0);
    b.main_mcu.io[0x0fbc] |= 0x08;
    assert_eq!(b.sidetone_hz(), 880);
    b.main_mcu.ram[(0x00ff_2462 - RAM_BASE) as usize] = 0x10;
    b.main_mcu.ram[(0x00ff_2463 - RAM_BASE) as usize] = 0x88;
    assert_eq!(b.sidetone_hz(), 700);
    b.main_mcu.ram[(0x00ff_2471 - RAM_BASE) as usize] = 0x02;
    assert_eq!(b.sidetone_hz(), 0);
    b.main_mcu.io[0x0fbc] &= !0x08;
    b.main_mcu.io[0x0ff4] = 0x00;

    // Synthetic RF scope on MAIN AN3
    assert!(b.rf_scope_enabled);
    b.main_mcu.ram[(0x00ff_8a57 - RAM_BASE) as usize] = 0x01;
    put_be32(
        &mut *b.main_mcu.ram,
        (0x00ff_8a3c - RAM_BASE) as usize,
        14_074_000,
    );
    b.main_bus_write8(0x00ff_ffa0, 0x23);
    assert!(b.main_mcu.io[0x0f96] > 0x70);
    put_be32(
        &mut *b.main_mcu.ram,
        (0x00ff_8a3c - RAM_BASE) as usize,
        14_115_000,
    );
    b.main_bus_write8(0x00ff_ffa0, 0x23);
    assert!(b.main_mcu.io[0x0f96] < 0x30);
    b.set_rf_scope(false);
    put_be32(
        &mut *b.main_mcu.ram,
        (0x00ff_8a3c - RAM_BASE) as usize,
        14_074_000,
    );
    b.main_bus_write8(0x00ff_ffa0, 0x23);
    assert_eq!(b.main_mcu.io[0x0f96], b.adc_id_current);
    b.main_mcu.ram[(0x00ff_8a57 - RAM_BASE) as usize] = 0x00;

    // Detach FC-50
    b.set_fc50(false, 0);
    assert!(b.step_ms(2).is_ok());
    assert_eq!(b.read_main_ram(0x00ff_2131), 0xfd);

    // Inhibit WDT kicks -> FaultWdt at timeout_ms = 5
    b.main_mcu.ram[(0x00ff_2133 - RAM_BASE) as usize] = 1;
    assert!(b.step_ms(10).is_err());
    assert_eq!(b.main_cpu.status, H8sxStatus::FaultWdt);
    assert_eq!(b.main_mcu.wdt.overflow_count, 1);
    assert!(b.main_mcu.wdt.max_gap_ms >= 5);
}

fn sci6_send_frame(b: &mut Board, b0: u8, b1: u8, b2: u8) {
    for byte in [b0, b1, b2] {
        b.main_bus_write8(0x00ff_f613, byte);
        b.main_bus_write8(0x00ff_f614, 0x00);
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn virtual_atas_and_fc50_load() {
    let mut b = new_test_board();
    let mut rom = vec![0xffu8; 0x0500];
    put_be32(&mut rom, 0, 0x0000_0400);
    rom[0x0400] = 0x40;
    rom[0x0401] = 0xfe;
    b.load_main_flash(&rom);
    b.load_panel_flash(&rom);
    b.reset();

    let pos_40m = atas_resonant_pos_um(7_100_000);
    let pos_20m = atas_resonant_pos_um(14_200_000);
    let pos_6m = atas_resonant_pos_um(50_100_000);
    assert!(pos_40m > pos_20m && pos_20m > pos_6m);
    assert_eq!(atas_compute_swr10(pos_40m, 7_100_000, 12), 12);
    assert_eq!(atas_compute_swr10(pos_20m, 14_200_000, 15), 15);
    assert!(atas_compute_swr10(pos_40m + 1500, 7_100_000, 12) > 50);
    assert!(atas_compute_swr10(pos_20m + 1500, 14_200_000, 12) < 20);

    b.set_atas(true, pos_40m - 5_000, 12, 45, false);
    put_be32(
        &mut *b.main_mcu.ram,
        (0x00ff_23a6 - RAM_BASE) as usize,
        7_100_000,
    );
    b.main_mcu.ram[(0x00ff_245f - RAM_BASE) as usize] = 0xff;
    b.main_mcu.ram[(0x00ff_2054 - RAM_BASE) as usize] = 0x00;
    assert!(b.step_ms(20).is_ok());
    assert_eq!(b.atas.pos_um, pos_40m - 5_000);
    assert_eq!(b.atas.motor_dir, ATAS_MOTOR_STOP);
    assert_eq!(b.atas.move_ms, 0);

    b.main_mcu.ram[(0x00ff_2054 - RAM_BASE) as usize] = 0x01;
    assert!(b.step_ms(100).is_ok());
    assert_eq!(b.atas.motor_dir, ATAS_MOTOR_UP);
    assert!(b.atas.pos_um > pos_40m - 5_000);
    assert_eq!(b.atas.move_ms, 100);

    let pos_before_stop = b.atas.pos_um;
    b.main_mcu.ram[(0x00ff_245f - RAM_BASE) as usize] = 0x60;
    assert!(b.step_ms(60).is_ok());
    let pos_after_coast = b.atas.pos_um;
    assert_eq!(b.atas.motor_dir, ATAS_MOTOR_STOP);
    assert!(pos_after_coast > pos_before_stop);
    assert!(b.step_ms(20).is_ok());
    assert_eq!(b.atas.pos_um, pos_after_coast);

    b.main_mcu.ram[(0x00ff_245f - RAM_BASE) as usize] = 0x51;
    assert!(b.step_ms(100).is_ok());
    assert_eq!(b.atas.motor_dir, ATAS_MOTOR_DOWN);
    assert!(b.atas.pos_um < pos_after_coast);
    b.main_mcu.ram[(0x00ff_245f - RAM_BASE) as usize] = 0x00;
    b.main_mcu.ram[(0x00ff_2054 - RAM_BASE) as usize] = 0x00;
    assert!(b.step_ms(60).is_ok());

    assert_eq!(b.main_bus_read8(0x00ff_ff49) & 0x80, 0);
    b.set_atas(true, -1, 12, 45, true);
    assert_eq!(b.main_bus_read8(0x00ff_ff49) & 0x80, 0x80);
    b.set_atas(true, pos_40m, 12, 45, false);
    assert_eq!(b.main_bus_read8(0x00ff_ff49) & 0x80, 0);

    b.main_mcu.ram[(0x00ff_23af - RAM_BASE) as usize] = 0;
    b.main_mcu.ram[(0x00ff_8c77 - RAM_BASE) as usize] = 0x80;
    b.main_mcu.ram[(0x00ff_2011 - RAM_BASE) as usize] = 0x80;
    b.adc_fwd_power = 0x80;
    assert!(b.step_ms(1).is_ok());
    b.main_bus_write8(0x00ff_ffa0, 0x21);
    assert!((10..=14).contains(&b.main_mcu.io[0x0f92]));

    b.set_atas(true, pos_20m, 12, 45, false);
    assert!(b.step_ms(1).is_ok());
    b.main_bus_write8(0x00ff_ffa0, 0x21);
    assert!(b.main_mcu.io[0x0f92] > 95);

    b.adc_fwd_power = 7;
    b.main_bus_write8(0x00ff_ffa0, 0x21);
    assert_eq!(b.main_bus_read8(0x00ff_ff94), 7);
    assert!(b.main_bus_read8(0x00ff_ff92) < 7);
    b.adc_fwd_power = 128;

    // Non-unity reflected-power calibration inversion across all 3 band groups
    b.set_atas(true, pos_40m, 20, 45, false);
    assert!(b.step_ms(1).is_ok());
    b.main_mcu.ram[(0x00ff_8c77 - RAM_BASE) as usize] = 0x60;
    b.main_mcu.ram[(0x00ff_8c7b - RAM_BASE) as usize] = 0xa0;
    b.main_mcu.ram[(0x00ff_8c7f - RAM_BASE) as usize] = 0xff;
    for (grp, scale) in [(0u8, 0x60u32), (2u8, 0xa0u32), (4u8, 0xffu32)] {
        b.main_mcu.ram[(0x00ff_23af - RAM_BASE) as usize] = grp;
        b.main_bus_write8(0x00ff_ffa0, 0x21);
        let r_cal = (u32::from(b.main_mcu.io[0x0f92]) * scale) / 128;
        assert!((41..=44).contains(&r_cal));
    }
    b.main_mcu.ram[(0x00ff_23af - RAM_BASE) as usize] = 0;
    b.main_mcu.ram[(0x00ff_8c77 - RAM_BASE) as usize] = 0x80;

    // FC-50 relay tune, SWR interpolation, and memory recall
    b.set_atas(false, -1, 12, 45, false);
    b.set_fc50(true, 20);
    b.set_fc50_load(32, 11, 100);
    b.main_bus_write8(0x00ff_f612, 0x30);
    sci6_send_frame(&mut b, 0xf1, 0x00, 0x00);
    assert!(b.step_ms(1).is_ok());
    assert!(b.fc50.bypassed && !b.fc50.matched && b.fc50.swr10 == 32);
    b.main_bus_write8(0x00ff_ffa0, 0x21);
    assert!((64..=70).contains(&b.main_mcu.io[0x0f92]));

    sci6_send_frame(&mut b, 0xf2, 0x07, 0x07);
    assert!(b.step_ms(1).is_ok());
    assert!(b.fc50.wait_active && b.fc50.tuning);
    assert!(b.step_ms(50).is_ok());
    assert!(b.fc50.swr10 < 32 && b.fc50.swr10 > 11);
    assert!(b.step_ms(60).is_ok());
    assert!(!b.fc50.wait_active && !b.fc50.tuning && b.fc50.matched);
    assert_eq!(b.fc50.swr10, 11);
    assert_eq!(b.fc50.mem_count, 1);
    assert_eq!(b.fc50.tune_count, 1);
    b.main_bus_write8(0x00ff_ffa0, 0x21);
    assert!((4..=8).contains(&b.main_mcu.io[0x0f92]));

    sci6_send_frame(&mut b, 0xf0, 0x14, 0x07);
    assert!(b.step_ms(1).is_ok());
    assert!(!b.fc50.matched && b.fc50.swr10 == 32);
    assert!(b.step_ms(25).is_ok());
    sci6_send_frame(&mut b, 0xf0, 0x07, 0x07);
    assert!(b.step_ms(1).is_ok());
    assert!(b.fc50.matched && b.fc50.swr10 == 11);

    b.set_fc50_load(0, 11, 100);
    b.adc_rev_power = 0x3a;
    b.main_bus_write8(0x00ff_ffa0, 0x21);
    assert_eq!(b.main_mcu.io[0x0f92], 0x3a);
}

#[test]
fn memory_and_watchdog() {
    let mut b = new_test_board();
    put_be32(&mut *b.main_mcu.flash, 0, 0x100);
    b.main_mcu.flash[0x100] = 0x01;
    b.main_mcu.flash[0x101] = 0x80;
    put_be32(&mut *b.panel_mcu.flash, 0, 0x100);
    b.panel_mcu.flash[0x100] = 0x01;
    b.panel_mcu.flash[0x101] = 0x80;
    b.reset();

    for addr in [0x00ff_0000u32, 0x00ff_1fff, 0x0000_0100] {
        b.main_bus_write8(addr, 1);
        b.panel_bus_write8(addr, 1);
    }
    b.main_bus_write8(0x00ff_2000, 2);
    b.main_bus_write8(0x00ff_bfff, 3);
    b.panel_bus_write8(0x00ff_2000, 2);
    b.panel_bus_write8(0x00ff_bfff, 3);
    assert_eq!(b.main_mcu.invalid_writes, 3);
    assert_eq!(b.panel_mcu.invalid_writes, 3);
    assert_eq!(b.main_mcu.flash[0x100], 1);
    assert_eq!(b.main_mcu.ram[0], 2);
    assert_eq!(b.main_mcu.ram[40_959], 3);
    assert_eq!(b.panel_mcu.ram[0], 2);
    assert_eq!(b.panel_mcu.ram[40_959], 3);

    b.main_bus_write16(0x00ff_ffa4, 0xa526);
    assert!(b.step_ms(379).is_ok());
    assert_eq!(b.main_bus_read8(0x00ff_ffa5), 255);
    assert!(b.step_ms(1).is_err());
    assert_eq!(b.main_cpu.status, H8sxStatus::FaultWdt);

    b.reset();
    b.main_bus_write16(0x00ff_ffa4, 0xa527);
    b.main_bus_write16(0x00ff_ffa4, 0x5aff);
    assert!(b.step_ms(5).is_ok());
    assert!(b.step_ms(1).is_err());
    assert_eq!(b.main_cpu.status, H8sxStatus::FaultWdt);

    let reload: [u8; 12] = [
        0x79, 0x00, 0x5a, 0x00, 0x6b, 0xa0, 0x00, 0xff, 0xff, 0xa4, 0x40, 0xf8,
    ];
    b.main_mcu.flash[0x100..0x100 + reload.len()].copy_from_slice(&reload);
    for cks in 0..2u16 {
        b.reset();
        b.main_bus_write16(0x00ff_ffa4, 0xa520 | cks);
        assert!(b.step_ms(2).is_ok());
        assert!(b.main_mcu.wdt.kick_count > 1_000);
    }

    // Late reload faults inside the store; following sleep must not overwrite status.
    b.main_mcu.flash[0x100..0x100 + 16_400].fill(0);
    let late = 0x100 + 16_400;
    b.main_mcu.flash[late..late + 10].copy_from_slice(&reload[..10]);
    b.main_mcu.flash[late + 10] = 0x01;
    b.main_mcu.flash[late + 11] = 0x80;
    b.reset();
    b.slices_per_ms = 1;
    b.main_insns_per_slice = 16 * SLICE_INSNS;
    b.main_bus_write16(0x00ff_ffa4, 0xa521);
    assert!(b.step_ms(1).is_err());
    assert_eq!(b.main_cpu.status, H8sxStatus::FaultWdt);
    assert!(!b.main_cpu.sleeping);
    assert_eq!(b.main_mcu.wdt.overflow_count, 1);
}

#[test]
fn sci5_tx_burst_cannot_starve_sci4_rx() {
    let mut b = new_test_board();
    let mut main_rom = vec![0xffu8; 0x1000];
    let mut panel_rom = vec![0xffu8; 0x0200];
    put_be32(&mut main_rom, 0, 0x0400);
    put_be32(&mut main_rom, 221 * 4, 0x0500);
    put_be32(&mut main_rom, 161 * 4, 0x0540);
    put_be32(&mut panel_rom, 0, 0x0100);
    panel_rom[0x0100] = 0x01;
    panel_rom[0x0101] = 0x80;

    let mcode: [u8; 56] = [
        0x7a, 0x07, 0x00, 0xff, 0xbf, 0x00, 0x01, 0x7d, 0x48, 0x20, 0x00, 0xff, 0xff, 0x32, 0x01,
        0x7d, 0x48, 0x03, 0x00, 0xff, 0xfd, 0x61, 0x01, 0x7d, 0x48, 0x30, 0x00, 0xff, 0xfd, 0x57,
        0x01, 0x7d, 0x48, 0xa0, 0x00, 0xff, 0xf6, 0x02, 0x01, 0x7d, 0x48, 0x50, 0x00, 0xff, 0xfe,
        0x92, 0x01, 0x41, 0x07, 0x00, 0x01, 0x80, 0x5a, 0x00, 0x04, 0x32,
    ];
    let txi5: [u8; 38] = [
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x7d, 0x48, 0x55, 0x00, 0xff, 0xf6, 0x03, 0x01, 0x7d,
        0x48, 0x00, 0x00, 0xff, 0xf6, 0x04, 0x56, 0x70,
    ];
    let rxi4: [u8; 30] = [
        0x6a, 0x28, 0x00, 0xff, 0xfe, 0x95, 0x01, 0x7d, 0x48, 0x00, 0x00, 0xff, 0xfe, 0x94, 0x6a,
        0x28, 0x00, 0xff, 0x20, 0x00, 0x0a, 0x08, 0x6a, 0xa8, 0x00, 0xff, 0x20, 0x00, 0x56, 0x70,
    ];
    main_rom[0x0400..0x0400 + mcode.len()].copy_from_slice(&mcode);
    main_rom[0x0500..0x0500 + txi5.len()].copy_from_slice(&txi5);
    main_rom[0x0540..0x0540 + rxi4.len()].copy_from_slice(&rxi4);

    b.load_main_flash(&main_rom);
    b.load_panel_flash(&panel_rom);
    b.reset();

    assert_eq!(b.cat_write(b"AC;"), 3);
    assert!(b.step_ms(1).is_ok());
    assert_eq!(b.read_main_ram(0x00ff_2000), 3);
    assert!(b.main_sci5.tx_total >= 10);

    b.slices_per_ms = 1;
    b.main_insns_per_slice = 16 * SLICE_INSNS;
    assert_eq!(b.cat_write(b"ID;"), 3);
    assert!(b.step_ms(12).is_ok());
    assert_eq!(b.read_main_ram(0x00ff_2000), 6);
}

#[test]
fn board_dvs_gating_and_clone_snapshot_roundtrip() {
    let mut b = new_test_board();
    let mut rom = vec![0xffu8; 0x0500];
    put_be32(&mut rom, 0, 0x0000_0400);
    rom[0x0400] = 0x01;
    rom[0x0401] = 0x80;
    b.load_main_flash(&rom);
    b.load_panel_flash(&rom);
    b.set_dvs_playback(20, 0);
    b.reset();

    b.main_bus_write8(0x00ff_ff62, 0x30);
    for byte in [0x47u8, 0x64, 0x21] {
        b.main_bus_write8(0x00ff_ff63, byte);
        b.main_bus_write8(0x00ff_ff64, 0x00);
    }
    assert!(b.step_ms(5).is_ok());
    assert_ne!(b.main_sci2.ssr & 0x40, 0);
    assert_eq!(b.main_sci2.rdr, 0x06);
    b.main_bus_write8(0x00ff_ff64, 0x80);
    assert!(b.dsp_mock.dvs_active());
    assert_eq!(b.dsp_mock.dvs_state().remaining_ms, 15);

    let snap = b.clone();

    b.main_mcu.ram[(0x00ff_2d43 - RAM_BASE) as usize] = 1;
    assert!(b.step_ms(20).is_ok());
    assert!(b.dsp_mock.dvs_pending_valid());
    assert_eq!(b.main_sci2.ssr & 0x40, 0);

    b.main_mcu.ram[(0x00ff_2d43 - RAM_BASE) as usize] = 0;
    assert!(b.step_ms(1).is_ok());
    assert!(!b.dsp_mock.dvs_pending_valid());
    assert_ne!(b.main_sci2.ssr & 0x40, 0);
    assert_eq!(b.main_sci2.rdr, 0xc7);
    assert_eq!(b.main_sci2.rx_count, 1);
    assert_eq!(b.main_sci2.rx_fifo[usize::from(b.main_sci2.rx_head)], 0x21);

    // Restore from safe Rust Clone snapshot
    let mut restored = snap;
    assert!(restored.dsp_mock.dvs_active());
    assert_eq!(restored.dsp_mock.dvs_state().remaining_ms, 15);
    assert!(restored.step_ms(14).is_ok());
    assert_eq!(restored.main_sci2.ssr & 0x40, 0);
    assert!(restored.step_ms(2).is_ok());
    assert_ne!(restored.main_sci2.ssr & 0x40, 0);
    assert_eq!(restored.main_sci2.rdr, 0xc7);
    assert_eq!(restored.main_sci2.rx_count, 1);
    assert_eq!(
        restored.main_sci2.rx_fifo[usize::from(restored.main_sci2.rx_head)],
        0x21
    );
}

#[test]
fn fast_bus_equivalence() {
    let mut main_rom = vec![0xffu8; FLASH_SIZE];
    let mut panel_rom = vec![0xffu8; FLASH_SIZE];
    put_be32(&mut main_rom, 0, 0x0000_0100);
    put_be32(&mut panel_rom, 0, 0x0000_0100);
    main_rom[FLASH_SIZE - 2] = 0xde;
    main_rom[FLASH_SIZE - 1] = 0xad;
    panel_rom[FLASH_SIZE - 2] = 0xbe;
    panel_rom[FLASH_SIZE - 1] = 0xef;

    let prog: [u8; 68] = [
        0x7a, 0x07, 0x00, 0xff, 0xbf, 0x00, 0x7a, 0x00, 0x00, 0xff, 0x24, 0xf5, 0x79, 0x01, 0x12,
        0x34, 0x69, 0x81, 0x7a, 0x00, 0x00, 0xff, 0x28, 0xb5, 0x79, 0x02, 0x56, 0x78, 0x69, 0x82,
        0x7a, 0x00, 0x00, 0xff, 0x30, 0x00, 0x7a, 0x03, 0x11, 0x22, 0x33, 0x44, 0x01, 0x00, 0x69,
        0x83, 0x01, 0x00, 0x69, 0x04, 0x7a, 0x05, 0x00, 0x00, 0x01, 0x00, 0x69, 0xd1, 0x7a, 0x06,
        0x00, 0x05, 0xff, 0xff, 0x69, 0x65, 0x40, 0xfe,
    ];
    main_rom[0x100..0x100 + prog.len()].copy_from_slice(&prog);
    panel_rom[0x100..0x100 + prog.len()].copy_from_slice(&prog);

    let mut fast_b = new_test_board();
    fast_b.load_main_flash(&main_rom);
    fast_b.load_panel_flash(&panel_rom);
    fast_b.reset();

    let mut slow_b = new_test_board();
    slow_b.load_main_flash(&main_rom);
    slow_b.load_panel_flash(&panel_rom);
    slow_b.reset();
    slow_b.fast_bus_enabled = false;

    assert!(fast_b.step_ms(2).is_ok());
    assert!(slow_b.step_ms(2).is_ok());

    assert_eq!(fast_b.lcd_write_count, 2);
    assert_eq!(fast_b.lcd_write_count, slow_b.lcd_write_count);
    assert_eq!(fast_b.main_mcu.invalid_writes, 2);
    assert_eq!(fast_b.panel_mcu.invalid_writes, 2);
    assert_eq!(fast_b.main_cpu.er[4], 0x1122_3344);
    assert_eq!(fast_b.main_cpu.er[5] & 0xffff, 0xadff);
    assert_eq!(fast_b.panel_cpu.er[5] & 0xffff, 0xefff);
    assert_eq!(fast_b.main_cpu.er, slow_b.main_cpu.er);
    assert_eq!(fast_b.panel_cpu.er, slow_b.panel_cpu.er);
    assert_eq!(fast_b.main_cpu.pc, slow_b.main_cpu.pc);
    assert_eq!(fast_b.panel_cpu.pc, slow_b.panel_cpu.pc);
    assert_eq!(fast_b.main_cpu.insns, slow_b.main_cpu.insns);
    assert_eq!(fast_b.panel_cpu.insns, slow_b.panel_cpu.insns);
    assert_eq!(fast_b.main_mcu.ram, slow_b.main_mcu.ram);
    assert_eq!(fast_b.panel_mcu.ram, slow_b.panel_mcu.ram);

    let mut restored_b = fast_b.clone();
    assert!(restored_b.step_ms(1).is_ok());
}

#[test]
fn sckcr_clock_scaling() {
    let mut b = new_test_board();
    let mut main_rom = vec![0xffu8; 0x1000];
    let mut panel_rom = vec![0xffu8; 0x1000];
    put_be32(&mut main_rom, 0, 0x0000_0400);
    put_be32(&mut main_rom, 88 * 4, 0x0000_0500);
    put_be32(&mut panel_rom, 0, 0x0000_0400);

    let mcode: [u8; 44] = [
        0x7a, 0x07, 0x00, 0xff, 0xbf, 0x00, 0x01, 0x7d, 0x48, 0x20, 0x00, 0xff, 0xff, 0x32, 0x01,
        0x7d, 0x48, 0x50, 0x00, 0xff, 0xfd, 0x4b, 0x01, 0x7d, 0x48, 0x01, 0x00, 0xff, 0xff, 0xc4,
        0x01, 0x7d, 0x48, 0x01, 0x00, 0xff, 0xff, 0xbc, 0x01, 0x41, 0x07, 0x00, 0x40, 0xfe,
    ];
    let misr: [u8; 24] = [
        0x01, 0x00, 0x6d, 0xf0, 0x6a, 0x28, 0x00, 0xff, 0x21, 0x00, 0x0a, 0x08, 0x6a, 0xa8, 0x00,
        0xff, 0x21, 0x00, 0x01, 0x00, 0x6d, 0x70, 0x56, 0x70,
    ];
    main_rom[0x0400..0x0400 + mcode.len()].copy_from_slice(&mcode);
    main_rom[0x0500..0x0500 + misr.len()].copy_from_slice(&misr);
    panel_rom[0x0400..0x0402].copy_from_slice(&[0x40, 0xfe]);

    b.load_main_flash(&main_rom);
    b.load_panel_flash(&panel_rom);
    b.reset();

    assert_eq!(b.main_bus_read16(0x00ff_fdc4), 0x0010);
    assert_eq!(b.panel_bus_read16(0x00ff_fdc4), 0x0010);
    assert_eq!(b.main_mcu.eff_ick(), 0);
    assert_eq!(b.main_mcu.eff_pck(), 1);
    assert_eq!(b.main_mcu.eff_bck(), 0);

    b.main_bus_write16(0x00ff_fdc4, 0xff99);
    assert_eq!(b.main_bus_read16(0x00ff_fdc4), 0x0711);
    assert_eq!(b.main_mcu.eff_ick(), 4);
    assert_eq!(b.main_mcu.eff_pck(), 4);
    assert_eq!(b.main_mcu.eff_bck(), 4);

    b.main_bus_write16(0x00ff_fdc4, 0x0010);
    assert!(b.step_ms(1).is_ok());

    b.main_mcu.ram[(0x00ff_2100 - RAM_BASE) as usize] = 0;
    let m0 = b.main_cpu.insns;
    let p0 = b.panel_cpu.insns;
    assert!(b.step_ms(20).is_ok());
    let m_stock = b.main_cpu.insns - m0;
    let p_stock = b.panel_cpu.insns - p0;
    assert_eq!(b.read_main_ram(0x00ff_2100), 20);
    assert_eq!(m_stock, 20 * 16 * u64::from(SLICE_INSNS));
    assert_eq!(p_stock, 20 * 16 * u64::from(SLICE_INSNS));

    b.main_bus_write16(0x00ff_fdc4, 0x0112);
    assert_eq!(b.main_mcu.eff_ick(), 1);
    assert_eq!(b.main_mcu.eff_pck(), 1);
    assert_eq!(b.main_mcu.eff_bck(), 2);
    b.main_mcu.ram[(0x00ff_2100 - RAM_BASE) as usize] = 0;
    let m0 = b.main_cpu.insns;
    let p0 = b.panel_cpu.insns;
    assert!(b.step_ms(20).is_ok());
    assert_eq!(b.read_main_ram(0x00ff_2100), 20);
    assert_eq!(b.main_cpu.insns - m0, 20 * 16 * u64::from(SLICE_INSNS >> 1));
    assert_eq!(b.panel_cpu.insns - p0, p_stock);

    b.main_bus_write16(0x00ff_fdc4, 0x0210);
    assert_eq!(b.main_mcu.eff_ick(), 2);
    assert_eq!(b.main_mcu.eff_pck(), 2);
    assert_eq!(b.main_mcu.eff_bck(), 2);
    b.main_mcu.ram[(0x00ff_2100 - RAM_BASE) as usize] = 0;
    let m0 = b.main_cpu.insns;
    assert!(b.step_ms(20).is_ok());
    assert_eq!(b.read_main_ram(0x00ff_2100), 10);
    assert_eq!(b.main_cpu.insns - m0, 20 * 16 * u64::from(SLICE_INSNS >> 2));

    b.main_bus_write16(0x00ff_fdc4, 0x0000);
    assert_eq!(b.main_mcu.eff_pck(), 0);
    b.main_mcu.ram[(0x00ff_2100 - RAM_BASE) as usize] = 0;
    assert!(b.step_ms(20).is_ok());
    assert_eq!(b.read_main_ram(0x00ff_2100), 40);

    b.slices_per_ms = 1;
    b.main_insns_per_slice = 16 * SLICE_INSNS;
    b.panel_insns_per_slice = 16 * SLICE_INSNS;
    b.main_mcu.ram[(0x00ff_2100 - RAM_BASE) as usize] = 0;
    assert!(b.step_ms(20).is_ok());
    assert_eq!(b.read_main_ram(0x00ff_2100), 40);
    b.slices_per_ms = 16;
    b.main_insns_per_slice = SLICE_INSNS;
    b.panel_insns_per_slice = SLICE_INSNS;

    b.reset();
    b.main_bus_write16(0x00ff_fdc4, 0x0112);
    b.main_bus_write16(0x00ff_ffa4, 0xa526);
    assert!(b.step_ms(379).is_ok());
    assert_eq!(b.main_bus_read8(0x00ff_ffa5), 255);
    assert!(b.step_ms(1).is_err() && b.main_cpu.status == H8sxStatus::FaultWdt);

    b.reset();
    b.main_bus_write16(0x00ff_fdc4, 0x0210);
    b.main_bus_write16(0x00ff_ffa4, 0xa526);
    assert!(b.step_ms(758).is_ok());
    assert_eq!(b.main_bus_read8(0x00ff_ffa5), 255);
    assert!(b.step_ms(1).is_err() && b.main_cpu.status == H8sxStatus::FaultWdt);
}

#[test]
#[allow(clippy::too_many_lines)]
fn mstpcr_module_stop_gating() {
    let mut b = new_test_board();
    let mut main_rom = vec![0xffu8; 0x1000];
    let mut panel_rom = vec![0xffu8; 0x1000];
    put_be32(&mut main_rom, 0, 0x0000_0400);
    put_be32(&mut main_rom, 88 * 4, 0x0000_0500);
    put_be32(&mut panel_rom, 0, 0x0000_0400);

    let mcode: [u8; 46] = [
        0x7a, 0x07, 0x00, 0xff, 0xbf, 0x00, 0x01, 0x7d, 0x48, 0x20, 0x00, 0xff, 0xff, 0x32, 0x01,
        0x7d, 0x48, 0x50, 0x00, 0xff, 0xfd, 0x4b, 0x01, 0x7d, 0x48, 0x01, 0x00, 0xff, 0xff, 0xc4,
        0x01, 0x7d, 0x48, 0x09, 0x00, 0xff, 0xff, 0xbc, 0x01, 0x41, 0x07, 0x00, 0x01, 0x80, 0x40,
        0xfc,
    ];
    let misr: [u8; 24] = [
        0x01, 0x00, 0x6d, 0xf0, 0x6a, 0x28, 0x00, 0xff, 0x21, 0x00, 0x0a, 0x08, 0x6a, 0xa8, 0x00,
        0xff, 0x21, 0x00, 0x01, 0x00, 0x6d, 0x70, 0x56, 0x70,
    ];
    main_rom[0x0400..0x0400 + mcode.len()].copy_from_slice(&mcode);
    main_rom[0x0500..0x0500 + misr.len()].copy_from_slice(&misr);
    panel_rom[0x0400..0x0404].copy_from_slice(&[0x01, 0x80, 0x40, 0xfc]);

    b.load_main_flash(&main_rom);
    b.load_panel_flash(&panel_rom);
    b.reset();
    assert!(b.step_ms(5).is_ok());
    assert!(b.read_main_ram(0x00ff_2100) >= 4);

    // 1) SCI6
    b.set_fc50(true, 0);
    b.main_bus_write8(0x00ff_fdcc, 0x40);
    b.main_bus_write8(0x00ff_f612, 0x30);
    b.main_bus_write8(0x00ff_f613, 0xf1);
    b.main_bus_write8(0x00ff_f614, 0x00);
    b.main_bus_write8(0x00ff_f618, 0x55);
    assert_eq!(b.main_bus_read8(0x00ff_f612), 0);
    assert_eq!(b.main_bus_read8(0x00ff_f614), 0);
    assert_eq!(b.main_bus_read8(0x00ff_f618), 0);
    assert_eq!(b.main_sci6.scr, 0);
    assert!(b.step_ms(3).is_ok());
    assert!(!b.fc50.announced && b.fc50.cmd_count == 0);

    b.main_bus_write8(0x00ff_fdcc, 0x00);
    b.main_bus_write8(0x00ff_f612, 0x30);
    assert_eq!(b.main_bus_read8(0x00ff_f612), 0x30);
    assert!(b.step_ms(2).is_ok());
    assert!(b.fc50.announced);
    assert_ne!(b.main_bus_read8(0x00ff_f614) & 0x40, 0);
    assert_eq!(b.main_bus_read8(0x00ff_f615), 0xa1);
    b.main_bus_write8(0x00ff_f614, 0x80);
    sci6_send_frame(&mut b, 0xf1, 0x00, 0x00);
    assert!(b.step_ms(2).is_ok());
    assert!(b.fc50.cmd_count == 1 && b.fc50.bypassed);

    // 2) SCI4, SCI2, SCI5
    b.main_bus_write8(0x00ff_fdca, 0x14);
    b.main_bus_write8(0x00ff_fe92, 0x30);
    b.main_bus_write8(0x00ff_ff62, 0x30);
    b.main_bus_write8(0x00ff_fe84, 0xaa);
    assert_eq!(b.main_bus_read8(0x00ff_fe92), 0);
    assert_eq!(b.main_bus_read8(0x00ff_ff62), 0);
    assert_eq!(b.main_bus_read8(0x00ff_fe84), 0);
    assert_eq!(b.cat_write(b"ID;"), 3);
    assert_eq!(b.main_sci4.rx_count, 0);
    b.main_bus_write8(0x00ff_fdca, 0x00);
    b.main_bus_write8(0x00ff_fe92, 0x30);
    assert_eq!(b.cat_write(b"ID;"), 3);
    assert_eq!(b.main_sci4.rx_count, 3);

    b.main_bus_write8(0x00ff_fdcc, 0x80);
    b.main_bus_write8(0x00ff_f602, 0x30);
    b.main_bus_write8(0x00ff_f608, 0x11);
    b.main_bus_write8(0x00ff_f60c, 0x22);
    assert_eq!(b.main_bus_read8(0x00ff_f602), 0);
    assert_eq!(b.main_bus_read8(0x00ff_f608), 0);
    assert_eq!(b.main_bus_read8(0x00ff_f60c), 0);
    b.main_bus_write8(0x00ff_fdcc, 0x00);

    // 3) TPU
    b.main_bus_write8(0x00ff_fff4, 0x01);
    b.main_mcu.ram[(0x00ff_2462 - RAM_BASE) as usize] = 0x14;
    b.main_mcu.ram[(0x00ff_2463 - RAM_BASE) as usize] = 0xc8;
    b.main_mcu.ram[(0x00ff_2471 - RAM_BASE) as usize] = 0x00;
    assert_eq!(b.sidetone_hz(), 880);

    b.main_bus_write8(0x00ff_fdc9, 0x01);
    assert_eq!(b.sidetone_hz(), 0);
    assert_eq!(b.main_bus_read8(0x00ff_ffbc), 0);
    assert_eq!(b.main_bus_read8(0x00ff_ffc4), 0);
    b.main_bus_write8(0x00ff_ffc4, 0x00);
    let ticks_before = b.read_main_ram(0x00ff_2100);
    assert!(b.step_ms(5).is_ok());
    assert_eq!(b.read_main_ram(0x00ff_2100), ticks_before);

    b.main_bus_write8(0x00ff_fdc9, 0x00);
    assert_eq!(b.main_bus_read8(0x00ff_ffc4), 0x01);
    assert_eq!(b.sidetone_hz(), 880);
    assert!(b.step_ms(5).is_ok());
    assert_eq!(b.read_main_ram(0x00ff_2100), ticks_before.wrapping_add(5));

    b.turn_main_dial(12);
    b.turn_multi(3);
    b.turn_enc3(5);
    b.panel_bus_write8(0x00ff_fdc9, 0x01);
    assert_eq!(b.panel_bus_read16(0x00ff_ffd6), 0);
    assert_eq!(b.panel_bus_read16(0x00ff_ffe6), 0);
    b.panel_bus_write16(0x00ff_ffd6, 0x1234);
    b.turn_main_dial(5);
    b.turn_multi(1);
    b.turn_enc3(2);
    assert_eq!(b.enc1_count, 12);
    assert_eq!(b.enc2_count, 0u16.wrapping_sub(12));
    assert_eq!(b.panel_bus_read16(0x00ff_fb26), 7);
    b.panel_bus_write8(0x00ff_fdc9, 0x00);
    assert_eq!(b.panel_bus_read16(0x00ff_ffd6), 12);
    assert_eq!(b.panel_bus_read16(0x00ff_ffe6), 0u16.wrapping_sub(12));

    // 4) ADC & DAC
    b.adc_vdd = 0x8a;
    b.main_bus_write8(0x00ff_ffa0, 0x24);
    assert_eq!(b.main_bus_read8(0x00ff_ff98), 0x8a);
    b.main_bus_write8(0x00ff_ff68, 0x55);
    b.main_bus_write8(0x00ff_ff69, 0x7f);
    b.main_bus_write8(0x00ff_ff6a, 0xc0);

    b.main_bus_write8(0x00ff_fdc9, 0x28);
    b.adc_vdd = 0x42;
    b.main_bus_write8(0x00ff_ffa0, 0x24);
    b.main_bus_write8(0x00ff_ff68, 0x11);
    b.main_bus_write8(0x00ff_ff69, 0x22);
    b.main_bus_write8(0x00ff_ff6a, 0x00);
    assert_eq!(b.main_bus_read8(0x00ff_ff98), 0);
    assert_eq!(b.main_bus_read8(0x00ff_ffa0), 0);
    assert_eq!(b.main_bus_read8(0x00ff_ff68), 0);
    assert_eq!(b.main_bus_read8(0x00ff_ff69), 0);
    assert_eq!(b.main_bus_read8(0x00ff_ff6a), 0);

    b.main_bus_write8(0x00ff_fdc9, 0x00);
    assert_eq!(b.main_bus_read8(0x00ff_ff98), 0x8a);
    assert_eq!(b.main_bus_read8(0x00ff_ff68), 0x55);
    assert_eq!(b.main_bus_read8(0x00ff_ff69), 0x7f);
    assert_eq!(b.main_bus_read8(0x00ff_ff6a), 0xc0);
    b.main_bus_write8(0x00ff_ffa0, 0x24);
    assert_eq!(b.main_bus_read8(0x00ff_ff98), 0x42);

    // 5) TMR0..7 (io + io_ext) leaving adjacent CRC ungated
    b.main_bus_write8(0x00ff_ffb4, 0x11);
    b.main_bus_write8(0x00ff_fec4, 0x22);
    b.main_bus_write8(0x00ff_ea44, 0x33);
    b.main_bus_write8(0x00ff_ea4c, 0x77);
    b.main_bus_write8(0x00ff_ea54, 0x44);

    b.main_bus_write8(0x00ff_fdc8, 0x03);
    b.main_bus_write8(0x00ff_fdcc, 0x30);
    assert_eq!(b.main_bus_read8(0x00ff_ffb4), 0);
    assert_eq!(b.main_bus_read8(0x00ff_fec4), 0);
    assert_eq!(b.main_bus_read8(0x00ff_ea44), 0);
    assert_eq!(b.main_bus_read8(0x00ff_ea54), 0);
    assert_eq!(b.main_bus_read8(0x00ff_ea4c), 0x77);
    b.main_bus_write8(0x00ff_ffb4, 0xaa);
    b.main_bus_write8(0x00ff_fec4, 0xbb);
    b.main_bus_write8(0x00ff_ea44, 0xcc);
    b.main_bus_write8(0x00ff_ea54, 0xdd);
    let ticks_before = b.read_main_ram(0x00ff_2100);
    assert!(b.step_ms(4).is_ok());
    assert_eq!(b.read_main_ram(0x00ff_2100), ticks_before.wrapping_add(4));

    b.main_bus_write8(0x00ff_fdc8, 0x00);
    b.main_bus_write8(0x00ff_fdcc, 0x00);
    assert_eq!(b.main_bus_read8(0x00ff_ffb4), 0x11);
    assert_eq!(b.main_bus_read8(0x00ff_fec4), 0x22);
    assert_eq!(b.main_bus_read8(0x00ff_ea44), 0x33);
    assert_eq!(b.main_bus_read8(0x00ff_ea54), 0x44);
}

#[test]
fn reset_resets_dsp_mock_runtime_defaults() {
    let mut b = new_test_board();
    assert_eq!(b.adc_fm_smeter, 53);
    assert_eq!(b.dsp_mock.state.smeter_raw, smeter_strength_to_dsp_raw(53));

    // Board::reset() resets dsp_mock runtime state to its defaults
    // (smeter_raw = 0x20, tx_comp_raw = 0, zerobeat_status = 0) while
    // preserving host ADC meter inputs.
    b.reset();
    assert_eq!(b.dsp_mock.state.smeter_raw, 0x20);
    assert_eq!(b.dsp_mock.state.tx_comp_raw, 0);
    assert_eq!(b.dsp_mock.state.zerobeat_status, 0);
    assert_eq!(b.adc_fm_smeter, 53);

    b.set_meters(0x77, 0x8a, 0x80, 0x08, 0x40, 0x50, 0x2c);
    b.dsp_mock.state.zerobeat_status = 0x1234;
    assert_eq!(
        b.dsp_mock.state.smeter_raw,
        smeter_strength_to_dsp_raw(0x77)
    );
    assert_eq!(b.dsp_mock.state.tx_comp_raw, 0x2c);

    b.reset();
    assert_eq!(b.adc_fm_smeter, 0x77);
    assert_eq!(b.dsp_mock.state.smeter_raw, 0x20);
    assert_eq!(b.dsp_mock.state.tx_comp_raw, 0);
    assert_eq!(b.dsp_mock.state.zerobeat_status, 0);
}

fn put_le32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

const fn dsp_enc_nop(count: u32) -> u32 {
    ((count - 1) & 0xf) << 13
}

const fn dsp_enc_mvk_s(imm16: i16, dst: u32, side: u32) -> u32 {
    ((dst & 31) << 23) | (((imm16 as u16) as u32) << 7) | 0x28 | ((side & 1) << 1)
}

const fn dsp_enc_mvkh_s(hi16: u16, dst: u32, side: u32) -> u32 {
    ((dst & 31) << 23) | ((hi16 as u32) << 7) | 0x68 | ((side & 1) << 1)
}

const fn dsp_enc_ldw_d(base: u32, ucst5: u32, dst: u32, y: u32, s: u32) -> u32 {
    ((dst & 31) << 23)
        | ((base & 31) << 18)
        | ((ucst5 & 31) << 13)
        | (1 << 9)
        | ((y & 1) << 7)
        | 0x64
        | ((s & 1) << 1)
}

const fn dsp_enc_stw_d(src: u32, base: u32, ucst5: u32, y: u32, s: u32) -> u32 {
    ((src & 31) << 23)
        | ((base & 31) << 18)
        | ((ucst5 & 31) << 13)
        | (1 << 9)
        | ((y & 1) << 7)
        | 0x74
        | ((s & 1) << 1)
}

fn build_synthetic_dsp_uart_image(l2: &mut [u8]) {
    l2.fill(0);
    let mut off = 0x400usize;
    // B0 = 0x01c42000 (UART0 base)
    put_le32(l2, off, dsp_enc_mvk_s(0x2000, 0, 1));
    off += 4;
    put_le32(l2, off, dsp_enc_mvkh_s(0x01c4, 0, 1));
    off += 4;
    // B4 = 0x11800428 (poll loop address)
    put_le32(l2, off, dsp_enc_mvk_s(0x0428, 4, 1));
    off += 4;
    put_le32(l2, off, dsp_enc_mvkh_s(0x1180, 4, 1));
    off += 4;
    // B5 = 0x11801000 (L2 scratch marker address)
    put_le32(l2, off, dsp_enc_mvk_s(0x1000, 5, 1));
    off += 4;
    put_le32(l2, off, dsp_enc_mvkh_s(0x1180, 5, 1));
    off += 4;
    // A3 = 0x05 (minor version), A4 = 0x02 (major version)
    put_le32(l2, off, dsp_enc_mvk_s(0x0005, 3, 0));
    off += 4;
    put_le32(l2, off, dsp_enc_mvk_s(0x0002, 4, 0));
    off += 4;
    put_le32(l2, off, dsp_enc_nop(1));
    off += 4;
    put_le32(l2, off, dsp_enc_nop(1));
    off += 4;
    assert_eq!(off, 0x428);

    // poll_loop (0x11800428)
    put_le32(l2, off, dsp_enc_ldw_d(0, 0, 1, 1, 0));
    off += 4;
    put_le32(l2, off, dsp_enc_nop(4));
    off += 4;
    put_le32(l2, off, (4 << 29) | (1 << 28) | 0x0010_0362);
    off += 4;
    put_le32(l2, off, dsp_enc_nop(5));
    off += 4;
    put_le32(l2, off, dsp_enc_stw_d(1, 5, 0, 1, 0));
    off += 4;
    put_le32(l2, off, dsp_enc_stw_d(3, 0, 0, 1, 0));
    off += 4;
    put_le32(l2, off, dsp_enc_stw_d(4, 0, 0, 1, 0));
    off += 4;
    put_le32(l2, off, 0x0010_0362);
    off += 4;
    put_le32(l2, off, dsp_enc_nop(5));
}

#[test]
#[allow(clippy::too_many_lines)]
fn tri_mcu_dsp_attach_uart_clock_and_dvs_guard() {
    use crate::dsp_board::{DSP_L2_BASE, DspBoard, DspGuardTrip};

    let mut b = new_test_board();
    let mut main_rom = alloc::vec![0xffu8; 0x1000];
    let mut panel_rom = alloc::vec![0xffu8; 0x1000];
    let mut dsp_l2 = alloc::vec![0u8; 0x2000];

    put_be32(&mut main_rom, 0x0000, 0x0000_0400);
    put_be32(&mut panel_rom, 0x0000, 0x0000_0400);
    // MAIN: sleep forever (tests drive SCI2 and PI7 directly)
    main_rom[0x0400] = 0x01;
    main_rom[0x0401] = 0x80;
    main_rom[0x0402] = 0x5a;
    main_rom[0x0403] = 0x00;
    main_rom[0x0404] = 0x04;
    main_rom[0x0405] = 0x00;
    panel_rom[0x0400..0x0406].copy_from_slice(&main_rom[0x0400..0x0406]);

    build_synthetic_dsp_uart_image(&mut dsp_l2);

    // 1. Dual-MCU mode (dsp is None) stays untouched
    assert!(b.dsp.is_none());
    b.load_main_flash(&main_rom);
    b.load_panel_flash(&panel_rom);
    b.reset();
    b.main_bus_write8(0x00ff_ff62, 0x30); // SCR_2 TE|RE
    b.main_bus_write8(0x00ff_ff63, 0xf0); // TDR_2 = 0xf0
    b.main_bus_write8(0x00ff_ff64, 0x00); // clear TDRE
    assert!(b.step_ms(1).is_ok());
    assert!(b.dsp_mock.state.link_ready);

    // 2. Attach real C6746 DSP and load synthetic L2 binary
    b.attach_dsp(DspBoard::new_boxed());
    assert!(b.dsp.is_some());
    assert!(b.load_dsp_bin(&dsp_l2, DSP_L2_BASE + 0x400));
    b.reset();
    assert!(!b.dsp_mock.state.link_ready);
    assert_eq!(b.dsp.as_deref().unwrap().cpu.pc, DSP_L2_BASE + 0x400);

    // Step 10 ms at non-power-of-two slices_per_ms=7 and verify exact 368.64 MHz pacing
    b.slices_per_ms = 7;
    assert!(b.step_ms(10).is_ok());
    assert_eq!(b.sim_ms, 10);
    assert_eq!(b.dsp_target_cycles, 10 * 368_640);
    let dsp_cycle = b.dsp.as_deref().unwrap().cpu.cycle;
    assert!(dsp_cycle >= 10 * 368_640);
    assert!(dsp_cycle - (10 * 368_640) < 64);

    // 3. MAIN SCI2 -> real DSP UART0 -> MAIN SCI2 handshake
    b.main_bus_write8(0x00ff_ff62, 0x30); // SCR_2 TE|RE
    b.main_bus_write8(0x00ff_ff63, 0xf0); // TDR_2 = 0xf0
    b.main_bus_write8(0x00ff_ff64, 0x00); // clear TDRE
    assert!(b.step_ms(1).is_ok());
    assert_eq!(b.dsp.as_deref().unwrap().state.uart_rx_count, 1);
    assert_eq!(b.dsp.as_deref().unwrap().state.uart_tx_count, 2);
    assert_eq!(b.read_dsp_l2(DSP_L2_BASE + 0x1000), 0xf0);
    // MAIN SCI2 should have received [0x05, 0x02] from the real DSP
    assert_ne!(b.main_sci2.ssr & 0x40, 0);
    assert_eq!(b.main_sci2.rdr, 0x05);
    assert_eq!(b.main_sci2.rx_count, 1);
    assert_eq!(b.main_sci2.rx_fifo[usize::from(b.main_sci2.rx_head)], 0x02);
    assert!(b.dsp_mock.state.link_ready);
    assert_eq!(b.dsp_mock.state.version_minor, 0x05);
    assert_eq!(b.dsp_mock.state.version_major, 0x02);

    // 4. PI7 (DRST, 0xfffba5 bit 7) falling/rising edge holds and resets DSP
    b.main_mcu.io[(0x00ff_fba5 - IO_BASE) as usize] = 0x80; // start high
    b.main_bus_write8(0x00ff_fba5, 0x00); // assert DRST low
    assert!(b.dsp_in_reset);
    let cyc_held = b.dsp.as_deref().unwrap().cpu.cycle;
    assert!(b.step_ms(2).is_ok());
    assert_eq!(b.dsp.as_deref().unwrap().cpu.cycle, cyc_held);
    b.main_bus_write8(0x00ff_fba5, 0x80); // release DRST high
    assert!(!b.dsp_in_reset);
    assert_eq!(b.dsp.as_deref().unwrap().cpu.pc, DSP_L2_BASE + 0x400);
    assert_eq!(b.dsp.as_deref().unwrap().cpu.cycle, 0);

    // 5. Freestanding TI boot-table (.dat) loader: valid + corrupt rejection
    {
        let mut dat = [0u8; 32];
        put_le32(&mut dat, 0, 32); // file_length = 32 bytes
        put_le32(&mut dat, 8, DSP_L2_BASE + 0x400); // entry PC
        put_le32(&mut dat, 12, 8); // section size = 8 bytes
        put_le32(&mut dat, 16, DSP_L2_BASE + 0x400); // section addr
        put_le32(&mut dat, 20, dsp_enc_nop(1));
        put_le32(&mut dat, 24, 0x0001_e000); // IDLE
        put_le32(&mut dat, 28, 0); // terminator
        let sum: u32 = dat[8..32]
            .iter()
            .fold(0u32, |acc, &x| acc.wrapping_add(u32::from(x)));
        put_le32(&mut dat, 4, sum);
        assert!(b.load_dsp_dat(&dat));
        assert_eq!(b.dsp_entry_pc, DSP_L2_BASE + 0x400);
        assert_eq!(b.dsp.as_deref().unwrap().cpu.pc, DSP_L2_BASE + 0x400);
        // Corrupt .dat (bad checksum) must fail
        dat[20] ^= 0x01;
        assert!(!b.load_dsp_dat(&dat));
    }

    // 6. DVS NOR / EMIFA fail-loudly guard trips Board::step_ms == Err in Tri-MCU mode
    dsp_l2.fill(0);
    {
        let mut off = 0x400usize;
        // B0 = 0x62000000 (EMIFA CS3 DVS NOR); A0 = 0x00aa; STW A0, *+B0[0]
        put_le32(&mut dsp_l2, off, dsp_enc_mvk_s(0x0000, 0, 1));
        off += 4;
        put_le32(&mut dsp_l2, off, dsp_enc_mvkh_s(0x6200, 0, 1));
        off += 4;
        put_le32(&mut dsp_l2, off, dsp_enc_mvk_s(0x00aa, 0, 0));
        off += 4;
        put_le32(&mut dsp_l2, off, dsp_enc_stw_d(0, 0, 0, 1, 0));
        off += 4;
        put_le32(&mut dsp_l2, off, 0x0001_e000);
    }
    assert!(b.load_dsp_bin(&dsp_l2, DSP_L2_BASE + 0x400));
    b.reset();
    assert_eq!(
        b.step_ms(1),
        Err(BoardFault::DspFault {
            status: C674xStatus::FaultFlashWrite,
        })
    );
    assert_eq!(
        b.dsp.as_deref().unwrap().state.dvs_guard_trip,
        DspGuardTrip::EmifaNor
    );
    assert_eq!(b.dsp.as_deref().unwrap().state.emifa_writes, 1);

    // 7. Detach DSP returns board cleanly to dual-MCU mock mode
    let _detached = b.detach_dsp();
    assert!(b.dsp.is_none());
    b.reset();
    assert!(b.step_ms(1).is_ok());
}

#[test]
fn step_main_insn_executes_single_main_instruction_without_pumping_panel() {
    let mut b = new_test_board();
    // MAIN: 0x0400 -> NOP (0x0000), BRA -2 (0x40fe)
    let mut main_img = vec![0u8; 0x410];
    main_img[0..4].copy_from_slice(&0x0000_0400u32.to_be_bytes());
    main_img[0x400..0x404].copy_from_slice(&[0x00, 0x00, 0x40, 0xfe]);
    b.load_main_flash(&main_img);
    b.reset();

    let panel_before = b.panel_cpu.insns;
    assert_eq!(b.main_cpu.pc, 0x400);
    assert_eq!(b.step_main_insn(), H8sxStatus::Ok);
    assert_eq!(b.main_cpu.pc, 0x402);
    assert_eq!(b.main_cpu.insns, 1);
    assert_eq!(b.panel_cpu.insns, panel_before);
}

#[test]
fn main_wire_probe_helpers_p17_wdt_and_tpu0() {
    let mut b = new_test_board();
    // MAIN at 0x0400: MOV.B @0xffff40:16, R0L (0x6a 0x08 0xff 0x40), BRA -4 (0x40 0xfc)
    // Vector 88 (VEC_TGI0A) at 88*4 = 0x160 -> 0x0500
    let mut main_img = vec![0u8; 0x510];
    main_img[0..4].copy_from_slice(&0x0000_0400u32.to_be_bytes());
    main_img[0x160..0x164].copy_from_slice(&0x0000_0500u32.to_be_bytes());
    main_img[0x400..0x406].copy_from_slice(&[0x6a, 0x08, 0xff, 0x40, 0x40, 0xfa]);
    main_img[0x500..0x502].copy_from_slice(&[0x00, 0x00]);
    b.load_main_flash(&main_img);
    b.reset();

    // P17 override = Some(true) sets bit 7 and reports port1_read = true.
    let (st, seen) = b.step_main_insn_with_p17(Some(true));
    assert_eq!(st, H8sxStatus::Ok);
    assert!(seen);
    assert_eq!(b.main_cpu.er[0] & 0xff, 0xff);

    // Next instruction is BRA (does not touch IO_PORT1): port1_read = false.
    let (st, seen) = b.step_main_insn_with_p17(Some(true));
    assert_eq!(st, H8sxStatus::Ok);
    assert!(!seen);

    // P17 override = Some(false) clears bit 7 and reports port1_read = true.
    let (st, seen) = b.step_main_insn_with_p17(Some(false));
    assert_eq!(st, H8sxStatus::Ok);
    assert!(seen);
    assert_eq!(b.main_cpu.er[0] & 0xff, 0x7f);

    // WDT slice helpers track ms_since_kick / max_gap_ms when TME is enabled.
    b.main_mcu.wdt.tcsr = 0x20;
    b.wdt_begin_main_slice(1, 360);
    assert!(!b.wdt_end_main_slice(true));
    assert_eq!(b.main_mcu.wdt.ms_since_kick, 1);
    assert_eq!(b.main_mcu.wdt.max_gap_ms, 1);

    // TPU0 latch + IRQ delivery.
    b.main_mcu.io[(IO_TSTR - IO_BASE) as usize] = 0x01;
    b.main_mcu.io[(IO_TIER_0 - IO_BASE) as usize] = 0x01;
    b.main_mcu.io_ext[(IPR_OFF_TPU0) as usize] = 0x50;
    b.main_cpu.ccr = 0; // I=0 (interrupts unmasked)
    b.main_cpu.er[7] = 0x00ff_bfc0;
    b.latch_main_tpu0_1ms();
    assert!(b.main_tpu0_pending);
    assert!(b.try_main_tpu0_irq());
    assert!(!b.main_tpu0_pending);
    assert_eq!(b.main_cpu.pc, 0x0500);
}

#[test]
fn dsp_gp0_9_tx_carrier_gate_tracks_ph2_and_board_audio_helpers() {
    let mut b = new_test_board();
    let mut rom = vec![0xffu8; 0x0500];
    put_be32(&mut rom, 0, 0x0000_0400);
    rom[0x0400] = 0x40;
    rom[0x0401] = 0xfe;
    b.load_main_flash(&rom);
    b.load_panel_flash(&rom);

    let mut dsp_l2 = vec![0u8; 0x2000];
    build_synthetic_dsp_uart_image(&mut dsp_l2);
    b.attach_dsp(DspBoard::new_boxed());
    assert!(b.load_dsp_bin(&dsp_l2, crate::dsp_board::DSP_L2_BASE + 0x400));
    b.reset();

    // Board audio helper getters
    put_be32(
        &mut *b.main_mcu.ram,
        (0x00ff_23a6 - RAM_BASE) as usize,
        14_200_000,
    );
    assert_eq!(b.active_vfo_hz(), 14_200_000);
    b.main_mcu.ram[(0x00ff_244c - RAM_BASE) as usize] = 0x7f;
    assert_eq!(b.af_dac_value(), 0x7f);
    assert!(!b.scope_active());
    b.main_mcu.ram[(0x00ff_8a57 - RAM_BASE) as usize] = 1;
    assert!(b.scope_active());
    b.main_mcu.ram[(0x00ff_8a57 - RAM_BASE) as usize] = 0;

    // PH4 = 1 (mute) or PH5 = 0 (speaker relay open) => rx_hw_muted() == true
    let phdr_off = (0x00ff_fba4 - IO_BASE) as usize;
    b.main_mcu.io[phdr_off] = 0x20; // PH5=1, PH4=0 -> unmuted
    assert!(!b.rx_hw_muted());
    b.main_mcu.io[phdr_off] = 0x30; // PH5=1, PH4=1 -> muted
    assert!(b.rx_hw_muted());
    b.main_mcu.io[phdr_off] = 0x00; // PH5=0, PH4=0 -> relay open (muted)
    assert!(b.rx_hw_muted());

    // GP0[9] (bit 9 of gpio_in01): high in RX even if PH2=1; drops low only when tx_active && PH2=1
    b.main_mcu.io[phdr_off] = 0x24; // PH5=1, PH2=1
    b.dsp_mock.state.tx_active = 0;
    b.main_mcu.ram[(0x00ff_2011 - RAM_BASE) as usize] = 0x00;
    assert!(b.step_ms(1).is_ok());
    assert_ne!(
        b.dsp.as_deref().unwrap().state.gpio_in01 & (1 << 9),
        0,
        "GP0[9] must remain high during RX"
    );

    // Enter TX with PH2=0 -> GP0[9] stays high (TX mic hold active until carrier gate opens)
    b.main_mcu.io[phdr_off] = 0x20; // PH2=0
    b.dsp_mock.state.tx_active = 1;
    assert!(b.step_ms(1).is_ok());
    assert_ne!(
        b.dsp.as_deref().unwrap().state.gpio_in01 & (1 << 9),
        0,
        "GP0[9] must remain high during TX while PH2 is low"
    );

    // Assert PH2 (TX carrier/SND gate) during TX -> GP0[9] drops low to release DSP mic hold
    b.main_mcu.io[phdr_off] = 0x24; // PH2=1
    assert!(b.step_ms(1).is_ok());
    assert_eq!(
        b.dsp.as_deref().unwrap().state.gpio_in01 & (1 << 9),
        0,
        "GP0[9] must drop low during TX when PH2 is asserted"
    );
    assert_eq!(
        b.dsp.as_deref().unwrap().state.gpio_in01 & (1 << 28),
        0,
        "GP1[12] must also be low during TX"
    );

    // Live RF scope spectrum override from DspAudioEngine I/Q FFT drives MAIN AN3
    let mut eng = crate::dsp_audio::DspAudioEngine::new();
    eng.set_enabled(true);
    eng.set_rx_iq_config(14_030_000, 48_000, false);
    let mut iq = vec![0.0f32; 512 * 2];
    for n in 0..512u32 {
        let phase = core::f64::consts::TAU * 6_000.0 * f64::from(n) / 48_000.0;
        let idx = n as usize;
        iq[idx * 2] = (phase.cos() as f32) * 0.7;
        iq[idx * 2 + 1] = (phase.sin() as f32) * 0.7;
    }
    assert_eq!(eng.push_rx_iq_interleaved_f32(&iq), 512);
    b.dsp
        .as_deref_mut()
        .unwrap()
        .set_audio_handler(Some(alloc::boxed::Box::new(eng)));
    b.sync_dsp_audio_params();
    assert!(b.rf_scope_override.is_some());

    b.main_mcu.ram[(0x00ff_2011 - RAM_BASE) as usize] = 0x00; // RX
    b.main_mcu.ram[(0x00ff_8a57 - RAM_BASE) as usize] = 1; // scope active
    put_be32(
        &mut *b.main_mcu.ram,
        (0x00ff_8a3c - RAM_BASE) as usize,
        14_036_000,
    );
    b.main_bus_write8(0x00ff_ffa0, 0x23);
    let peak_an3 = b.main_mcu.io[0x0f96];
    put_be32(
        &mut *b.main_mcu.ram,
        (0x00ff_8a3c - RAM_BASE) as usize,
        14_020_000,
    );
    b.main_bus_write8(0x00ff_ffa0, 0x23);
    let floor_an3 = b.main_mcu.io[0x0f96];
    assert!(
        peak_an3 > floor_an3.saturating_add(60),
        "expected I/Q FFT peak on MAIN AN3 at 14.036 MHz (peak={peak_an3}, floor={floor_an3})"
    );
}

#[test]
fn cat_sci4_baud_accurate_pacing_and_snapshot_roundtrip() {
    // Verify exact FT-891 Menu 05-06 CAT RATE (8N2, SMR=0x08) baud rate math.
    let mut b = new_test_board();
    assert!(!b.cat_baud_accurate());
    b.main_sci4.smr = 0x08; // 8N2 (11 bits/frame), CKS=0
    assert_eq!(b.main_sci4.frame_bits(), 11);

    for &(brr, expected_bps) in &[(0x8e, 4833), (0x47, 9600), (0x23, 19200), (0x11, 38400)] {
        b.main_sci4.brr = brr;
        assert_eq!(b.cat_baud_rate_bps(), expected_bps, "BRR=0x{brr:02x}");
    }

    // Minimal MAIN loop: whenever SCI4 RDRF is set, read RDR -> write TDR -> clear RDRF & TDRE.
    // Even simpler: drive SCI4 directly through Board::step_ms with a trivial MAIN NOP loop and
    // verify RX delivery & TX completion timing at 4800 bps vs 38400 bps.
    let mut rom = vec![0xffu8; 0x0500];
    put_be32(&mut rom, 0, 0x0000_0400);
    // 0x0400: bra -2 (0x40 0xfe) — tight idle loop (no SCI4 ISR enabled, we poll RDRF/TDRE)
    rom[0x0400] = 0x40;
    rom[0x0401] = 0xfe;
    b.load_main_flash(&rom);
    b.load_panel_flash(&rom);
    b.set_cat_baud_accurate(true);
    b.reset();
    // Preserved across Board::reset()!
    assert!(b.cat_baud_accurate());

    // Enable SCI4 module clock, configure 8N2 @ 4800 bps (BRR=0x8e -> ~2.276 ms/byte), RE+TE on.
    b.main_bus_write8(0x00ff_fdca, 0x00); // MSTPCRB = 0
    b.main_bus_write8(0x00ff_fe90, 0x08); // SMR = 8N2
    b.main_bus_write8(0x00ff_fe91, 0x8e); // BRR = 4800 bps
    b.main_bus_write8(0x00ff_fe92, 0x30); // SCR = TE | RE (no IRQ)

    assert_eq!(b.cat_write(b"FA;"), 3);
    // After 1 ms (< 2.276 ms/byte), first byte must NOT have arrived in RDR yet.
    assert!(b.step_ms(1).is_ok());
    assert_eq!(b.main_sci4.rx_total, 0);
    // After 2 more ms (3 ms total > 2.276 ms), exactly 1 byte ('F') should have arrived.
    assert!(b.step_ms(2).is_ok());
    assert_eq!(b.main_sci4.rx_total, 1);
    assert_eq!(b.main_bus_read8(0x00ff_fe95), b'F');
    // Clear RDRF and verify byte 2 ('A') arrives around 4.55 ms total (2 ms later).
    b.main_bus_write8(0x00ff_fe94, 0x00);
    assert!(b.step_ms(1).is_ok());
    assert_eq!(b.main_sci4.rx_total, 1);
    assert!(b.step_ms(2).is_ok());
    assert_eq!(b.main_sci4.rx_total, 2);
    assert_eq!(b.main_bus_read8(0x00ff_fe95), b'A');
    b.main_bus_write8(0x00ff_fe94, 0x00);

    // TX pacing at 4800 bps: writing TDR + clearing TDRE holds BOTH tx_busy and
    // host-visible cat_read output for ~2.276 ms until the wire frame completes.
    b.main_bus_write8(0x00ff_fe93, b'?');
    b.main_bus_write8(0x00ff_fe94, 0x00); // clears TDRE -> tx_busy = true
    assert!(b.step_ms(1).is_ok());
    assert!(b.main_sci4.tx_busy);
    let mut tx_out = [0u8; 8];
    assert_eq!(
        b.cat_read(&mut tx_out),
        0,
        "byte must not appear in cat_read before 4800 bps frame completes"
    );
    assert!(b.step_ms(2).is_ok());
    assert!(!b.main_sci4.tx_busy);
    let n_tx = b.cat_read(&mut tx_out);
    assert_eq!(&tx_out[..n_tx], b"?");

    // The 3rd queued RX byte (';') arrived during that 3 ms window.
    assert_eq!(b.main_sci4.rx_total, 3);
    assert_eq!(b.main_bus_read8(0x00ff_fe95), b';');
    b.main_bus_write8(0x00ff_fe94, 0x00); // clear RDRF

    // Verify slices_per_ms = 0 (effective 16 slices/ms) uses the normalized slice count.
    b.slices_per_ms = 0;
    assert_eq!(b.cat_write(b"Z"), 1);
    assert!(b.step_ms(1).is_ok());
    assert_eq!(
        b.main_sci4.rx_total, 3,
        "slices_per_ms=0 must still pace at 4800 bps (not 16x fast)"
    );
    b.slices_per_ms = 16;

    // Switch to 38400 bps (BRR=0x11 -> ~0.286 ms/byte): 'Z' arrives within 1 ms!
    b.main_bus_write8(0x00ff_fe91, 0x11);
    assert!(b.step_ms(1).is_ok());
    assert_eq!(b.main_sci4.rx_total, 4);
    assert_eq!(b.main_bus_read8(0x00ff_fe95), b'Z');

    // Snapshot export/import preserves baud_accurate and accumulators.
    let mut snap = vec![0u8; crate::snapshot::SNAPSHOT_MAX_BYTES];
    let n = b.export_snapshot_into(&mut snap).unwrap();
    let mut b2 = new_test_board();
    b2.load_main_flash(&rom);
    b2.load_panel_flash(&rom);
    assert!(!b2.cat_baud_accurate());
    b2.import_snapshot(&snap[..n]).unwrap();
    assert!(b2.cat_baud_accurate());
    assert_eq!(b2.cat_baud_rate_bps(), 38400);

    // Toggling fast -> baud-accurate while tx_busy is set must NOT inject a duplicate/stale byte.
    b2.set_cat_baud_accurate(false);
    b2.main_bus_write8(0x00ff_fe93, b'!');
    b2.main_bus_write8(0x00ff_fe94, 0x00); // fast mode already enqueued '!' with tx_busy=true
    assert!(b2.main_sci4.tx_busy);
    b2.set_cat_baud_accurate(true);
    assert!(!b2.main_sci4.tx_busy);
    assert!(b2.step_ms(2).is_ok());
    let mut out = [0u8; 8];
    let got = b2.cat_read(&mut out);
    assert_eq!(&out[..got], b"!");
}

#[test]
fn rem_adc_an5_io_addrf_fast_slow_and_reset() {
    let mut b = new_test_board();
    // Default idle state: no FH-2 / REM button pressed.
    assert_eq!(b.rem_adc(), 0);
    assert_eq!(b.adc_rem, 0);

    // 1) Direct MainBus conversion: ch[5] (io_addrf = 0x00ff_ff9a..=0x00ff_ff9b) starts at 0.
    b.main_bus_write8(0x00ff_ffa0, 0x25); // ADCSR: ADST=1, CH=5 (AN5)
    assert_eq!(b.main_bus_read8(0x00ff_ff9a), 0x00);
    assert_eq!(b.main_bus_read8(0x00ff_ff9b), 0x00);
    assert_eq!(b.main_bus_read16(0x00ff_ff9a), 0x0000);
    assert_eq!(b.main_bus_read8(0x00ff_ffa0), 0x85); // ADF=1, ADST cleared

    // Setting REM ADC reflects in io_addrf high byte (low byte stays 0) like ch[0..4].
    b.set_rem_adc(0x6b);
    assert_eq!(b.rem_adc(), 0x6b);
    b.main_bus_write8(0x00ff_ffa0, 0x25);
    assert_eq!(b.main_bus_read8(0x00ff_ff9a), 0x6b);
    assert_eq!(b.main_bus_read8(0x00ff_ff9b), 0x00);
    assert_eq!(b.main_bus_read16(0x00ff_ff9a), 0x6b00);
    assert_eq!(b.clone().rem_adc(), 0x6b);

    // ADC module-stop gating (MSTPCRA_LO bit 3) still gates AN5 reads and triggers.
    b.main_bus_write8(0x00ff_fdc9, 0x08);
    b.set_rem_adc(0x91);
    b.main_bus_write8(0x00ff_ffa0, 0x25);
    assert_eq!(b.main_bus_read8(0x00ff_ff9a), 0x00);
    b.main_bus_write8(0x00ff_fdc9, 0x00);
    assert_eq!(b.main_bus_read8(0x00ff_ff9a), 0x6b); // previous latched sample preserved
    b.main_bus_write8(0x00ff_ffa0, 0x25);
    assert_eq!(b.main_bus_read8(0x00ff_ff9a), 0x91);

    // Clearing via set_rem_adc(0) clears io_addrf on the next conversion.
    b.set_rem_adc(0);
    assert_eq!(b.rem_adc(), 0);
    b.main_bus_write8(0x00ff_ffa0, 0x25);
    assert_eq!(b.main_bus_read16(0x00ff_ff9a), 0x0000);

    // 2) Firmware-driven conversion on MAIN exercising both MainSlowBus (step_ms, fast & slow)
    //    and MainBus (step_main_insn).
    let mut main_rom = vec![0xffu8; 0x0600];
    let mut panel_rom = vec![0xffu8; 0x0600];
    put_be32(&mut main_rom, 0, 0x0000_0400);
    put_be32(&mut panel_rom, 0, 0x0000_0400);
    // PANEL: bra -2
    panel_rom[0x0400..0x0402].copy_from_slice(&[0x40, 0xfe]);
    // MAIN loop @ 0x0400: trigger ADCSR=0x25, copy io_addrf hi (0xffff9a) -> 0xff2200
    // and io_addrf lo (0xffff9b) -> 0xff2201, then loop back to 0x0400.
    let mcode: &[u8] = &[
        0x01, 0x7d, 0x48, 0x25, 0x00, 0xff, 0xff, 0xa0, // mov.b #0x25, @0xffffa0:32
        0x6a, 0x28, 0x00, 0xff, 0xff, 0x9a, // mov.b @0xffff9a:32, r0l
        0x6a, 0xa8, 0x00, 0xff, 0x22, 0x00, // mov.b r0l, @0xff2200:32
        0x6a, 0x28, 0x00, 0xff, 0xff, 0x9b, // mov.b @0xffff9b:32, r0l
        0x6a, 0xa8, 0x00, 0xff, 0x22, 0x01, // mov.b r0l, @0xff2201:32
        0x5a, 0x00, 0x04, 0x00, // jmp @0x000400
    ];
    main_rom[0x0400..0x0400 + mcode.len()].copy_from_slice(mcode);

    b.load_main_flash(&main_rom);
    b.load_panel_flash(&panel_rom);

    // 2a) MainSlowBus with fast_bus_enabled = true
    b.fast_bus_enabled = true;
    b.set_rem_adc(0x47);
    b.reset();
    // Board::reset() clears IO registers while preserving host ADC inputs (like adc_vdd).
    assert_eq!(b.rem_adc(), 0x47);
    assert_eq!(b.main_io_shadow(0x00ff_ff9a), 0x00);
    assert!(b.step_ms(1).is_ok());
    assert_eq!(b.read_main_ram(0x00ff_2200), 0x47);
    assert_eq!(b.read_main_ram(0x00ff_2201), 0x00);

    // Release back to idle
    b.set_rem_adc(0x00);
    assert!(b.step_ms(1).is_ok());
    assert_eq!(b.read_main_ram(0x00ff_2200), 0x00);
    assert_eq!(b.read_main_ram(0x00ff_2201), 0x00);

    // 2b) MainSlowBus with fast_bus_enabled = false
    b.fast_bus_enabled = false;
    b.set_rem_adc(0xc4);
    assert!(b.step_ms(1).is_ok());
    assert_eq!(b.read_main_ram(0x00ff_2200), 0xc4);
    assert_eq!(b.read_main_ram(0x00ff_2201), 0x00);

    // 2c) MainBus via step_main_insn
    b.set_rem_adc(0x2e);
    b.reset();
    for _ in 0..8 {
        assert_eq!(b.step_main_insn(), H8sxStatus::Ok);
    }
    assert_eq!(b.read_main_ram(0x00ff_2200), 0x2e);
    assert_eq!(b.read_main_ram(0x00ff_2201), 0x00);

    // 3) Full board re-initialization resets adc_rem back to idle 0.
    b.init_in_place();
    assert_eq!(b.rem_adc(), 0);
}
