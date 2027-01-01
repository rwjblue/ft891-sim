use core::mem::{align_of, offset_of, size_of};
use std::ptr;

use ft891_sim_core::board::{FLASH_SIZE, LCD_FB_SIZE, RAM_BASE, RAM_SIZE};
use ft891_sim_core::dsp_mock::DSP_DVS_MODE_PLAYING;
use ft891_sim_core::fram::{FRAM_FLAG_BP_BLOCKED, FRAM_FLAG_COMMITTED, FRAM_SIZE};
use ft891_sim_core::h8sx::{
    OBS_WATCH_CONTROL, OBS_WATCH_CONTROL_ALL, OBS_WATCH_DEST, OBS_WATCH_EXC, OBS_WATCH_ORIGIN,
    OBS_WATCH_READ, OBS_WATCH_VECTOR, OBS_WATCH_WRITE,
};

use crate::snapshot::{
    MAIN_FLASH_OFFSET, MAIN_IO_EXT_OFFSET, MAIN_IO_OFFSET, MAIN_RAM_OFFSET, PANEL_FLASH_OFFSET,
};
use crate::*;

// --- Synthetic H8SX instruction encoders ---

fn mov_l_imm(reg: u8, val: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(6);
    out.extend_from_slice(&(0x7a00u16 | u16::from(reg & 7)).to_be_bytes());
    out.extend_from_slice(&val.to_be_bytes());
    out
}

fn mov_b_imm(reg: u8, val: u8) -> [u8; 2] {
    [0xf0 | (reg & 0x0f), val]
}

fn mov_b_store32(reg: u8, addr: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(6);
    out.extend_from_slice(&(0x6aa0u16 | u16::from(reg & 0x0f)).to_be_bytes());
    out.extend_from_slice(&(addr & 0x00ff_ffff).to_be_bytes());
    out
}

fn jsr24(addr: u32) -> [u8; 4] {
    (0x5e00_0000u32 | (addr & 0x00ff_ffff)).to_be_bytes()
}

fn rts() -> [u8; 2] {
    [0x54, 0x70]
}

fn sleep_insn() -> [u8; 2] {
    [0x01, 0x80]
}

fn make_flash(reset_pc: u32, chunks: &[(usize, &[u8])]) -> Vec<u8> {
    let mut img = vec![0xffu8; FLASH_SIZE];
    img[0..4].copy_from_slice(&reset_pc.to_be_bytes());
    for &(addr, data) in chunks {
        img[addr..addr + data.len()].copy_from_slice(data);
    }
    img
}

fn idle_flash() -> Vec<u8> {
    let mut prog = mov_l_imm(7, 0x00ff_c000);
    prog.extend_from_slice(&sleep_insn());
    make_flash(0x0000_0200, &[(0x0000_0200, &prog)])
}

fn emit_fram_cs(high: bool, wp_bit: u8) -> Vec<u8> {
    let val = u8::from(high) | 0x08 | wp_bit;
    let mut out = Vec::new();
    out.extend_from_slice(&mov_b_imm(8, val));
    out.extend_from_slice(&mov_b_store32(8, 0x00ff_ff5e));
    out
}

fn emit_fram_spi_byte(val: u8, wp_bit: u8) -> Vec<u8> {
    let mut out = Vec::new();
    for bit in (0..8).rev() {
        let mosi = if ((val >> bit) & 1) != 0 { 0x02 } else { 0x00 };
        out.extend_from_slice(&mov_b_imm(8, wp_bit | mosi));
        out.extend_from_slice(&mov_b_store32(8, 0x00ff_ff5e));
        out.extend_from_slice(&mov_b_imm(8, 0x08 | wp_bit | mosi));
        out.extend_from_slice(&mov_b_store32(8, 0x00ff_ff5e));
    }
    out
}

struct SimGuard(*mut Ft891Sim);

impl SimGuard {
    fn new() -> Self {
        let ptr = ft891_sim_create();
        assert!(!ptr.is_null());
        Self(ptr)
    }

    const fn as_ptr(&self) -> *mut Ft891Sim {
        self.0
    }
}

impl Drop for SimGuard {
    fn drop(&mut self) {
        ft891_sim_destroy(self.0);
    }
}

#[test]
fn c_abi_struct_sizes_alignments_and_offsets_match_header() {
    assert_eq!(ft891_sim_abi_version(), FT891_SIM_OBS_ABI_VERSION);

    // struct ft891_sim_status
    assert_eq!(size_of::<Ft891SimStatus>(), 136);
    assert_eq!(align_of::<Ft891SimStatus>(), 8);
    assert_eq!(offset_of!(Ft891SimStatus, sim_ms), 0);
    assert_eq!(offset_of!(Ft891SimStatus, main_pc), 8);
    assert_eq!(offset_of!(Ft891SimStatus, main_fault_word), 24);
    assert_eq!(offset_of!(Ft891SimStatus, main_status), 28);
    assert_eq!(offset_of!(Ft891SimStatus, lcd_write_count), 32);
    assert_eq!(offset_of!(Ft891SimStatus, main_insns), 56);
    assert_eq!(offset_of!(Ft891SimStatus, main_wdt_kicks), 72);
    assert_eq!(offset_of!(Ft891SimStatus, main_wdt_enabled), 100);
    assert_eq!(offset_of!(Ft891SimStatus, sidetone_hz), 104);
    assert_eq!(offset_of!(Ft891SimStatus, rf_scope_enabled), 106);
    assert_eq!(offset_of!(Ft891SimStatus, _pad_tail), 115);
    assert_eq!(offset_of!(Ft891SimStatus, fc50_tune_count), 116);
    assert_eq!(offset_of!(Ft891SimStatus, atas_pos_um), 120);
    assert_eq!(offset_of!(Ft891SimStatus, atas_move_ms), 128);

    // struct ft891_sim_dsp_summary
    assert_eq!(size_of::<Ft891SimDspSummary>(), 56);
    assert_eq!(align_of::<Ft891SimDspSummary>(), 4);
    assert_eq!(offset_of!(Ft891SimDspSummary, version_major), 0);
    assert_eq!(offset_of!(Ft891SimDspSummary, width_code), 8);
    assert_eq!(offset_of!(Ft891SimDspSummary, rx_if_shift), 22);
    assert_eq!(offset_of!(Ft891SimDspSummary, tx_proc_level), 46);
    assert_eq!(offset_of!(Ft891SimDspSummary, cmd_count), 48);
    assert_eq!(offset_of!(Ft891SimDspSummary, poll_count), 52);

    // struct ft891_sim_rx_filter
    assert_eq!(size_of::<Ft891SimRxFilter>(), 8);
    assert_eq!(align_of::<Ft891SimRxFilter>(), 4);
    assert_eq!(offset_of!(Ft891SimRxFilter, rebuilds), 0);
    assert_eq!(offset_of!(Ft891SimRxFilter, width_op), 4);
    assert_eq!(offset_of!(Ft891SimRxFilter, width_code), 6);

    // struct ft891_sim_dvs_state
    assert_eq!(size_of::<Ft891SimDvsState>(), 36);
    assert_eq!(align_of::<Ft891SimDvsState>(), 4);
    assert_eq!(offset_of!(Ft891SimDvsState, mode), 0);
    assert_eq!(offset_of!(Ft891SimDvsState, elapsed_ms), 4);
    assert_eq!(offset_of!(Ft891SimDvsState, duration_ms), 16);

    // struct ft891_sim_dsp_cmd
    assert_eq!(size_of::<Ft891SimDspCmd>(), 8);
    assert_eq!(align_of::<Ft891SimDspCmd>(), 2);
    assert_eq!(offset_of!(Ft891SimDspCmd, op), 0);
    assert_eq!(offset_of!(Ft891SimDspCmd, arg), 4);

    // struct ft891_sim_dsp_rt_status
    assert_eq!(size_of::<Ft891SimDspRtStatus>(), 256);
    assert_eq!(align_of::<Ft891SimDspRtStatus>(), 8);
    assert_eq!(offset_of!(Ft891SimDspRtStatus, attached), 0);
    assert_eq!(offset_of!(Ft891SimDspRtStatus, pc), 8);
    assert_eq!(offset_of!(Ft891SimDspRtStatus, _pad0), 28);
    assert_eq!(offset_of!(Ft891SimDspRtStatus, total_cycles), 32);
    assert_eq!(offset_of!(Ft891SimDspRtStatus, tx_audio_checksum), 248);

    // struct ft891_sim_obs_rule
    assert_eq!(size_of::<Ft891SimObsRule>(), 16);
    assert_eq!(align_of::<Ft891SimObsRule>(), 4);
    assert_eq!(offset_of!(Ft891SimObsRule, lo), 0);
    assert_eq!(offset_of!(Ft891SimObsRule, board), 12);

    // struct ft891_sim_obs_event
    assert_eq!(size_of::<Ft891SimObsEvent>(), 104);
    assert_eq!(align_of::<Ft891SimObsEvent>(), 8);
    assert_eq!(offset_of!(Ft891SimObsEvent, seq), 0);
    assert_eq!(offset_of!(Ft891SimObsEvent, epoch), 32);
    assert_eq!(offset_of!(Ft891SimObsEvent, er), 60);
    assert_eq!(offset_of!(Ft891SimObsEvent, irq_depth), 92);
    assert_eq!(offset_of!(Ft891SimObsEvent, board), 96);
    assert_eq!(offset_of!(Ft891SimObsEvent, _pad), 102);

    // struct ft891_sim_obs_status
    assert_eq!(size_of::<Ft891SimObsStatus>(), 56);
    assert_eq!(align_of::<Ft891SimObsStatus>(), 8);
    assert_eq!(offset_of!(Ft891SimObsStatus, version), 0);
    assert_eq!(offset_of!(Ft891SimObsStatus, epoch), 4);
    assert_eq!(offset_of!(Ft891SimObsStatus, capacity), 8);
    assert_eq!(offset_of!(Ft891SimObsStatus, enabled), 48);
    assert_eq!(offset_of!(Ft891SimObsStatus, _pad), 51);
}

#[test]
#[allow(clippy::too_many_lines)]
fn lifecycle_status_cat_lcd_fram_dsp_and_null_guards() {
    // Null handle guards must not panic or dereference null.
    ft891_sim_destroy(ptr::null_mut());
    ft891_sim_reset(ptr::null_mut());
    assert_eq!(ft891_sim_step_ms(ptr::null_mut(), 1), FT891_SIM_STEP_FAULT);
    assert_eq!(ft891_sim_read_main_ram(ptr::null(), 0x00ff_2000), 0);
    assert_eq!(ft891_sim_read_panel_ram(ptr::null(), 0x00ff_2000), 0);
    assert_eq!(ft891_sim_main_io_shadow(ptr::null(), 0x00ff_f000), 0);
    assert_eq!(ft891_sim_read_dsp_l2(ptr::null(), 0), 0);
    assert_eq!(
        ft891_sim_read_dsp_dvs_nor(ptr::null(), 0, ptr::null_mut(), 0),
        0
    );
    let mut rt = Ft891SimDspRtStatus {
        attached: 99,
        ..Ft891SimDspRtStatus::default()
    };
    ft891_sim_get_dsp_rt_status(ptr::null(), &raw mut rt);
    assert_eq!(rt.attached, 0);

    let mut obs_st = Ft891SimObsStatus::default();
    ft891_sim_observer_status(ptr::null(), &raw mut obs_st);
    assert_eq!(obs_st.version, FT891_SIM_OBS_ABI_VERSION);
    assert_eq!(obs_st.enabled, 0);

    // Build synthetic MAIN and PANEL programs:
    // MAIN writes RAM (0xff2449 = 0x8a), IO shadow (0xfff010 = 0x5c, 0xffe010 = 0x3a),
    // enables SCI2 TX (0xffff62 = 0x20), sends DSP 0xf0 poll and [0x31, 0x02, 0x00], [0x34, 0x09, 0x00],
    // enables SCI4 TX (0xfffe92 = 0x20) and transmits "FA;" to host CAT ring, then sleeps.
    // PANEL writes 0xa5 to LCD byte 0 (0xff24f6) and 0x07 to LEDs (0xfffba6), then sleeps.
    let mut main_prog = mov_l_imm(7, 0x00ff_c000);
    main_prog.extend_from_slice(&mov_b_imm(8, 0x8a));
    main_prog.extend_from_slice(&mov_b_store32(8, 0x00ff_2449));
    main_prog.extend_from_slice(&mov_b_imm(8, 0x5c));
    main_prog.extend_from_slice(&mov_b_store32(8, 0x00ff_f010));
    main_prog.extend_from_slice(&mov_b_imm(8, 0x3a));
    main_prog.extend_from_slice(&mov_b_store32(8, 0x00ff_e010));

    // SCI2 TX: SCR=0x20 (TE), then for each byte write TDR and clear TDRE (0x00 -> SSR).
    main_prog.extend_from_slice(&mov_b_imm(8, 0x20));
    main_prog.extend_from_slice(&mov_b_store32(8, 0x00ff_ff62));
    for b in [0xf0u8, 0x31, 0x02, 0x00, 0x34, 0x09, 0x00] {
        main_prog.extend_from_slice(&mov_b_imm(8, b));
        main_prog.extend_from_slice(&mov_b_store32(8, 0x00ff_ff63));
        main_prog.extend_from_slice(&mov_b_imm(8, 0x00));
        main_prog.extend_from_slice(&mov_b_store32(8, 0x00ff_ff64));
    }
    // SCI4 CAT TX: SCR=0x20 (TE), send "FA;"
    main_prog.extend_from_slice(&mov_b_imm(8, 0x20));
    main_prog.extend_from_slice(&mov_b_store32(8, 0x00ff_fe92));
    for &b in b"FA;" {
        main_prog.extend_from_slice(&mov_b_imm(8, b));
        main_prog.extend_from_slice(&mov_b_store32(8, 0x00ff_fe93));
        main_prog.extend_from_slice(&mov_b_imm(8, 0x00));
        main_prog.extend_from_slice(&mov_b_store32(8, 0x00ff_fe94));
    }
    main_prog.extend_from_slice(&sleep_insn());

    let mut panel_prog = mov_l_imm(7, 0x00ff_c000);
    panel_prog.extend_from_slice(&mov_b_imm(8, 0xa5));
    panel_prog.extend_from_slice(&mov_b_store32(8, 0x00ff_24f6));
    panel_prog.extend_from_slice(&mov_b_imm(8, 0x07));
    panel_prog.extend_from_slice(&mov_b_store32(8, 0x00ff_fba6));
    panel_prog.extend_from_slice(&sleep_insn());

    let main_img = make_flash(0x0000_0200, &[(0x0000_0200, &main_prog)]);
    let panel_img = make_flash(0x0000_0200, &[(0x0000_0200, &panel_prog)]);

    let sim = SimGuard::new();
    let h = sim.as_ptr();

    // Exercise Tri-MCU DSP loaders, options, audio PCM setters, and detach.
    assert_eq!(
        ft891_sim_load_dsp_bin(h, main_img.as_ptr(), 16, 0x1180_0000),
        1
    );
    assert_eq!(ft891_sim_load_dsp_dat(h, main_img.as_ptr(), 16), 0);
    ft891_sim_set_dsp_options(h, 0, 1, 1);
    let rx_pcm = [100i32, -100, 200, -200];
    assert_eq!(ft891_sim_set_dsp_audio_rx_pcm(h, rx_pcm.as_ptr(), 2), 1);
    ft891_sim_set_dsp_audio_tx_capture(h, 1);
    let mut tx_pcm = [0i32; 4];
    assert_eq!(
        ft891_sim_drain_dsp_audio_tx_pcm(h, tx_pcm.as_mut_ptr(), 2),
        0
    );
    ft891_sim_detach_dsp(h);
    ft891_sim_set_dsp_options(h, 1, 0, 0);
    assert_eq!(ft891_sim_set_dsp_audio_rx_pcm(h, ptr::null(), 0), 1);
    ft891_sim_set_dsp_audio_tx_capture(h, 0);

    ft891_sim_load_main(h, main_img.as_ptr(), main_img.len());
    ft891_sim_load_panel(h, panel_img.as_ptr(), panel_img.len());

    // Configure peripherals & inputs.
    ft891_sim_set_key(h, 1, 1);
    ft891_sim_turn_main_dial(h, 5);
    ft891_sim_turn_multi(h, -2);
    ft891_sim_turn_enc3(h, 3);
    ft891_sim_set_af_pot(h, 0x99);
    assert_eq!(ft891_sim_rem_adc(ptr::null()), 0);
    assert_eq!(ft891_sim_rem_adc(h), 0);
    ft891_sim_set_rem_adc(ptr::null_mut(), 0x55);
    ft891_sim_set_rem_adc(h, 0x55);
    assert_eq!(ft891_sim_rem_adc(h), 0x55);
    ft891_sim_set_rem_adc(h, 0);
    assert_eq!(ft891_sim_rem_adc(h), 0);
    ft891_sim_set_ptt(h, 1, 0);
    ft891_sim_set_cw_key(h, 1, 0, 0);
    ft891_sim_set_fc50(h, 1, 120);
    ft891_sim_set_fc50_load(h, 25, 12, 400);
    ft891_sim_set_atas(h, 1, 200_000, 13, 30, 1);
    ft891_sim_set_rf_scope(h, 0);
    assert_eq!(ft891_sim_cat_baud_accurate(h), 0);
    ft891_sim_set_cat_baud_accurate(h, 1);
    assert_eq!(ft891_sim_cat_baud_accurate(h), 1);
    ft891_sim_set_cat_baud_accurate(h, 0);
    assert_eq!(ft891_sim_cat_baud_accurate(h), 0);
    ft891_sim_set_wdt_timeout(h, 500, 600);
    ft891_sim_set_meters(h, 100, 0x8a, 0x70, 0x10, 0x30, 0x40, 0x22);
    ft891_sim_set_dvs_playback(h, 1200, 0b11100);
    ft891_sim_set_dvs_channel(h, 2, 750, 0);

    // FRAM set/get/seed roundtrip.
    let fram_in = vec![0xffu8; FRAM_SIZE];
    ft891_sim_set_fram(h, fram_in.as_ptr(), fram_in.len());
    ft891_sim_seed_fram_power_on(h);
    let mut fram_out = vec![0u8; FRAM_SIZE];
    assert_eq!(
        ft891_sim_get_fram(h, fram_out.as_mut_ptr(), fram_out.len()),
        FRAM_SIZE
    );
    assert_eq!(fram_out[0x0008], 0xa5);

    // CAT write into MAIN SCI4 RX.
    let cmd = b"ID;";
    assert_eq!(ft891_sim_cat_write(h, cmd.as_ptr(), cmd.len()), 3);

    ft891_sim_reset(h);
    assert_eq!(ft891_sim_step_ms(h, 2), FT891_SIM_STEP_OK);

    // Inspect RAM & I/O shadow.
    assert_eq!(ft891_sim_read_main_ram(h, 0x00ff_2449), 0x8a);
    assert_eq!(ft891_sim_read_panel_ram(h, 0x00ff_24f6), 0xa5);
    assert_eq!(ft891_sim_main_io_shadow(h, 0x00ff_f010), 0x5c);
    assert_eq!(ft891_sim_main_io_shadow(h, 0x00ff_e010), 0x3a);
    assert_eq!(ft891_sim_main_io_shadow(h, 0x0000_0000), 0);

    // Inspect LCD framebuffer.
    let mut lcd = [0u8; LCD_FB_SIZE];
    assert_eq!(
        ft891_sim_get_lcd(h, lcd.as_mut_ptr(), lcd.len()),
        LCD_FB_SIZE
    );
    assert_eq!(lcd[0], 0xa5);

    // Inspect CAT output.
    let mut cat_buf = [0u8; 16];
    let cat_n = ft891_sim_cat_read(h, cat_buf.as_mut_ptr(), cat_buf.len());
    assert_eq!(&cat_buf[..cat_n], b"FA;");

    // Inspect board status.
    let mut st = Ft891SimStatus::default();
    ft891_sim_get_status(h, &raw mut st);
    assert_eq!(st.sim_ms, 2);
    assert_eq!(st.vdd_decivolts, 0x8a);
    assert_eq!(st.panel_leds, 0x07);
    assert_eq!(st.lcd_write_count, 1);
    assert_eq!(st.fc50_attached, 1);
    assert_eq!(st.atas_attached, 1);
    assert_eq!(st.atas_overcurrent, 1);
    assert_eq!(st.rf_scope_enabled, 0);

    // Inspect DSP summary, RX filter, DVS state, and command log.
    let mut dsp_sum = Ft891SimDspSummary::default();
    ft891_sim_get_dsp_summary(h, &raw mut dsp_sum);
    assert_eq!(dsp_sum.version_major, 0x02);
    assert_eq!(dsp_sum.version_minor, 0x05);
    assert_eq!(dsp_sum.link_ready, 1);
    assert_eq!(dsp_sum.rx_mode, 2);
    assert_eq!(dsp_sum.width_code[2], 9);
    assert_eq!(dsp_sum.cmd_count, 2);
    assert_eq!(dsp_sum.poll_count, 1);

    let mut rx_flt = Ft891SimRxFilter::default();
    ft891_sim_get_rx_filter(h, &raw mut rx_flt);
    assert_eq!(rx_flt.rebuilds, 1);
    assert_eq!(rx_flt.width_op, 0x34);
    assert_eq!(rx_flt.width_code, 9);

    let mut dvs = Ft891SimDvsState::default();
    ft891_sim_get_dvs_state(h, &raw mut dvs);
    assert_eq!(dvs.duration_ms[0], 1200);
    assert_eq!(dvs.duration_ms[2], 750);
    assert_eq!(dvs.empty_mask, 0b11000);

    let mut log = [Ft891SimDspCmd::default(); 4];
    let log_n = ft891_sim_get_dsp_log(h, log.as_mut_ptr(), log.len());
    assert_eq!(log_n, 2);
    assert_eq!(log[0].op, 0x31);
    assert_eq!(log[0].arg, 2);
    assert_eq!(log[1].op, 0x34);
    assert_eq!(log[1].arg, 9);

    ft891_sim_get_dsp_rt_status(h, &raw mut rt);
    assert_eq!(rt.attached, 0);
}

#[test]
#[allow(clippy::too_many_lines)]
fn snapshot_restore_lossless_roundtrip_and_error_guards() {
    // MAIN program: unlock FRAM, write 0x5a @ 0x0200, start DVS playback on CH1 (0x47, 0x2064),
    // then sleep. That exercises FRAM counters + DSP log + RX filter + active DVS timer mid-flight.
    let mut code = mov_l_imm(7, 0x00ff_c000);
    code.extend_from_slice(&emit_fram_cs(false, 0x04));
    code.extend_from_slice(&emit_fram_spi_byte(0x06, 0x04)); // WREN
    code.extend_from_slice(&emit_fram_spi_byte(0x01, 0x04)); // WRSR
    code.extend_from_slice(&emit_fram_spi_byte(0x00, 0x04)); // BP=00
    code.extend_from_slice(&emit_fram_cs(true, 0x04));
    code.extend_from_slice(&emit_fram_cs(false, 0x04));
    code.extend_from_slice(&emit_fram_spi_byte(0x02, 0x04)); // WRITE
    code.extend_from_slice(&emit_fram_spi_byte(0x02, 0x04));
    code.extend_from_slice(&emit_fram_spi_byte(0x00, 0x04));
    code.extend_from_slice(&emit_fram_spi_byte(0x5a, 0x04));
    code.extend_from_slice(&emit_fram_cs(true, 0x04));
    // Send DSP commands via SCI2: mode=2, width=5, DVS play CH1 (op=0x47, lo=0x64, hi=0x20)
    code.extend_from_slice(&mov_b_imm(8, 0x20));
    code.extend_from_slice(&mov_b_store32(8, 0x00ff_ff62));
    for b in [0x31u8, 0x02, 0x00, 0x34, 0x05, 0x00, 0x47, 0x64, 0x20] {
        code.extend_from_slice(&mov_b_imm(8, b));
        code.extend_from_slice(&mov_b_store32(8, 0x00ff_ff63));
        code.extend_from_slice(&mov_b_imm(8, 0x00));
        code.extend_from_slice(&mov_b_store32(8, 0x00ff_ff64));
    }
    code.extend_from_slice(&mov_b_imm(8, 0x77));
    code.extend_from_slice(&mov_b_store32(8, 0x00ff_3000));
    code.extend_from_slice(&sleep_insn());

    let main_img = make_flash(0x0000_0200, &[(0x0000_0200, &code)]);
    let panel_img = idle_flash();

    let sim = SimGuard::new();
    let h = sim.as_ptr();
    ft891_sim_load_main(h, main_img.as_ptr(), main_img.len());
    ft891_sim_load_panel(h, panel_img.as_ptr(), panel_img.len());
    ft891_sim_set_dvs_channel(h, 0, 50, 0);
    ft891_sim_set_rem_adc(h, 0x63);
    ft891_sim_reset(h);
    assert_eq!(ft891_sim_step_ms(h, 10), FT891_SIM_STEP_OK);

    // Confirm mid-flight DVS playback and FRAM write counter before snapshotting.
    let mut dvs_before = Ft891SimDvsState::default();
    ft891_sim_get_dvs_state(h, &raw mut dvs_before);
    assert_eq!(dvs_before.mode, DSP_DVS_MODE_PLAYING);
    assert!(dvs_before.remaining_ms > 0 && dvs_before.remaining_ms < 50);

    let mut st_before = Ft891SimStatus::default();
    ft891_sim_get_status(h, &raw mut st_before);
    assert_eq!(st_before.fram_write_count, 1);

    let mut flt_before = Ft891SimRxFilter::default();
    ft891_sim_get_rx_filter(h, &raw mut flt_before);
    assert_eq!(flt_before.rebuilds, 1);
    assert_eq!(flt_before.width_op, 0x34);
    assert_eq!(flt_before.width_code, 5);

    // Capture snapshot.
    let sz = ft891_sim_state_size();
    assert!(sz > MAIN_RAM_OFFSET + RAM_SIZE);
    let mut snap = vec![0u8; sz];
    assert_eq!(ft891_sim_snapshot(h, snap.as_mut_ptr(), sz - 1), 0);
    assert_eq!(ft891_sim_snapshot(h, snap.as_mut_ptr(), sz), sz);

    // Verify fixed offsets hold exact flash and RAM slices.
    assert_eq!(
        &snap[MAIN_FLASH_OFFSET..MAIN_FLASH_OFFSET + FLASH_SIZE],
        &main_img[..]
    );
    assert_eq!(
        &snap[PANEL_FLASH_OFFSET..PANEL_FLASH_OFFSET + FLASH_SIZE],
        &panel_img[..]
    );
    assert_eq!(
        snap[MAIN_RAM_OFFSET + (0x00ff_3000 - RAM_BASE) as usize],
        0x77
    );

    // Mutate heavily: step until DVS finishes, wipe FRAM, reset.
    assert_eq!(ft891_sim_step_ms(h, 60), FT891_SIM_STEP_OK);
    let mut dvs_after_step = Ft891SimDvsState::default();
    ft891_sim_get_dvs_state(h, &raw mut dvs_after_step);
    assert_eq!(dvs_after_step.mode, 0); // Idle

    let blank_fram = vec![0xffu8; FRAM_SIZE];
    ft891_sim_set_fram(h, blank_fram.as_ptr(), blank_fram.len());
    ft891_sim_set_rem_adc(h, 0);
    assert_eq!(ft891_sim_rem_adc(h), 0);
    ft891_sim_reset(h);

    // Reject bad length, null pointer, bad magic header.
    assert_eq!(ft891_sim_restore(h, ptr::null(), sz), -1);
    assert_eq!(ft891_sim_restore(h, snap.as_ptr(), sz - 1), -1);
    let mut bad_magic = snap.clone();
    bad_magic[0] ^= 0xff;
    assert_eq!(ft891_sim_restore(h, bad_magic.as_ptr(), sz), -1);

    // Restore valid snapshot into the mutated instance.
    assert_eq!(ft891_sim_restore(h, snap.as_ptr(), sz), 0);
    assert_eq!(ft891_sim_rem_adc(h), 0x63);

    let mut st_restored = Ft891SimStatus::default();
    ft891_sim_get_status(h, &raw mut st_restored);
    assert_eq!(st_restored, st_before);

    let mut dvs_restored = Ft891SimDvsState::default();
    ft891_sim_get_dvs_state(h, &raw mut dvs_restored);
    assert_eq!(dvs_restored, dvs_before);

    let mut flt_restored = Ft891SimRxFilter::default();
    ft891_sim_get_rx_filter(h, &raw mut flt_restored);
    assert_eq!(flt_restored, flt_before);

    let mut log = [Ft891SimDspCmd::default(); 8];
    assert_eq!(ft891_sim_get_dsp_log(h, log.as_mut_ptr(), log.len()), 3);
    assert_eq!(log[2].op, 0x47);
    assert_eq!(log[2].arg, 0x2064);

    let mut fram_restored = vec![0u8; FRAM_SIZE];
    assert_eq!(
        ft891_sim_get_fram(h, fram_restored.as_mut_ptr(), FRAM_SIZE),
        FRAM_SIZE
    );
    assert_eq!(fram_restored[0x0200], 0x5a);
    assert_eq!(ft891_sim_read_main_ram(h, 0x00ff_3000), 0x77);

    // Re-snapshotting immediately produces a byte-identical blob.
    let mut snap2 = vec![0u8; sz];
    assert_eq!(ft891_sim_snapshot(h, snap2.as_mut_ptr(), sz), sz);
    assert_eq!(snap, snap2);

    // After restore, `has_executed` is set, so `observer_enable` must be rejected.
    assert_eq!(ft891_sim_observer_enable(h, ptr::null(), 0, 16, 0), -1);
}

#[test]
fn snapshot_places_main_ram_and_io_banks_contiguously() {
    let sim = SimGuard::new();
    let h = sim.as_ptr();
    unsafe { &mut *h }.session.board_mut().main_mcu.io_ext[0x123] = 0xa5;
    unsafe { &mut *h }.session.board_mut().main_mcu.io
        [(0x00ff_fba4 - ft891_sim_core::board::IO_BASE) as usize] = 0x44;
    let sz = ft891_sim_state_size();
    let mut snap = vec![0u8; sz];
    assert_eq!(ft891_sim_snapshot(h, snap.as_mut_ptr(), sz), sz);
    assert_eq!(MAIN_IO_EXT_OFFSET, MAIN_RAM_OFFSET + RAM_SIZE);
    assert_eq!(
        MAIN_IO_OFFSET,
        MAIN_RAM_OFFSET + RAM_SIZE + ft891_sim_core::board::IO_EXT_SIZE
    );
    assert_eq!(snap[MAIN_IO_EXT_OFFSET + 0x123], 0xa5);
    let phdr_off = MAIN_IO_OFFSET + (0x00ff_fba4 - ft891_sim_core::board::IO_BASE) as usize;
    assert_eq!(snap[phdr_off], 0x44);
}

#[test]
#[allow(clippy::too_many_lines)]
fn observer_rule_validation_and_has_executed_guard() {
    let sim = SimGuard::new();
    let h = sim.as_ptr();
    let img = idle_flash();
    ft891_sim_load_main(h, img.as_ptr(), img.len());
    ft891_sim_load_panel(h, img.as_ptr(), img.len());
    ft891_sim_reset(h);

    // Null sim
    assert_eq!(
        ft891_sim_observer_enable(ptr::null_mut(), ptr::null(), 0, 16, 0),
        -1
    );
    // rule_count > max
    assert_eq!(
        ft891_sim_observer_enable(h, ptr::null(), FT891_SIM_OBS_MAX_RULES + 1, 16, 0),
        -1
    );
    // max_events > hard max
    assert_eq!(
        ft891_sim_observer_enable(h, ptr::null(), 0, FT891_SIM_OBS_HARD_MAX_EVENTS + 1, 0),
        -1
    );
    // rule_count > 0 with null pointer
    assert_eq!(ft891_sim_observer_enable(h, ptr::null(), 1, 16, 0), -1);

    let bad_rules = [
        // Invalid board (0 and 3)
        Ft891SimObsRule {
            lo: 0,
            hi: 4,
            flags: OBS_WATCH_DEST | OBS_WATCH_WRITE,
            board: 0,
            _pad: [0; 3],
        },
        Ft891SimObsRule {
            lo: 0,
            hi: 4,
            flags: OBS_WATCH_DEST | OBS_WATCH_WRITE,
            board: FT891_SIM_OBS_BOARD_FRAM,
            _pad: [0; 3],
        },
        // flags == 0
        Ft891SimObsRule {
            lo: 0,
            hi: 4,
            flags: 0,
            board: FT891_SIM_OBS_BOARD_MAIN,
            _pad: [0; 3],
        },
        // unknown flag bit
        Ft891SimObsRule {
            lo: 0,
            hi: 4,
            flags: OBS_WATCH_DEST | OBS_WATCH_WRITE | 0x100,
            board: FT891_SIM_OBS_BOARD_MAIN,
            _pad: [0; 3],
        },
        // mem kind without dir
        Ft891SimObsRule {
            lo: 0,
            hi: 4,
            flags: OBS_WATCH_READ,
            board: FT891_SIM_OBS_BOARD_MAIN,
            _pad: [0; 3],
        },
        // mem dir without kind
        Ft891SimObsRule {
            lo: 0,
            hi: 4,
            flags: OBS_WATCH_ORIGIN,
            board: FT891_SIM_OBS_BOARD_MAIN,
            _pad: [0; 3],
        },
        // empty/inverted range
        Ft891SimObsRule {
            lo: 0x100,
            hi: 0x100,
            flags: OBS_WATCH_DEST | OBS_WATCH_EXC,
            board: FT891_SIM_OBS_BOARD_MAIN,
            _pad: [0; 3],
        },
        // hi > 0x0100_0000
        Ft891SimObsRule {
            lo: 0,
            hi: 0x0100_0001,
            flags: OBS_WATCH_DEST | OBS_WATCH_VECTOR,
            board: FT891_SIM_OBS_BOARD_PANEL,
            _pad: [0; 3],
        },
        // CONTROL needs valid range
        Ft891SimObsRule {
            lo: 0,
            hi: 0,
            flags: OBS_WATCH_CONTROL,
            board: FT891_SIM_OBS_BOARD_MAIN,
            _pad: [0; 3],
        },
    ];
    for r in &bad_rules {
        assert_eq!(ft891_sim_observer_enable(h, r, 1, 16, 0), -1);
    }

    // OBS_WATCH_CONTROL_ALL allows lo == hi == 0, and max_events == 0 is valid.
    let ctrl_all = Ft891SimObsRule {
        lo: 0,
        hi: 0,
        flags: OBS_WATCH_CONTROL_ALL,
        board: FT891_SIM_OBS_BOARD_MAIN,
        _pad: [0; 3],
    };
    assert_eq!(
        ft891_sim_observer_enable(h, &raw const ctrl_all, 1, 0, 0),
        0
    );
    ft891_sim_observer_disable(h);

    // Stepping sets has_executed -> observer_enable must reject; reset clears it.
    assert_eq!(ft891_sim_step_ms(h, 1), FT891_SIM_STEP_OK);
    assert_eq!(ft891_sim_observer_enable(h, ptr::null(), 0, 16, 0), -1);
    ft891_sim_reset(h);
    assert_eq!(ft891_sim_observer_enable(h, ptr::null(), 0, 16, 1), 0);
}

#[test]
#[allow(clippy::too_many_lines)]
fn observer_cpu_fram_capture_drain_overflow_and_fault_distinction() {
    // MAIN: blocked FRAM write, unlock, committed FRAM write, plus RAM writes at 0xff3000..0xff3002 via jsr.
    let entry = 0x0000_0200usize;
    let helper = 0x0000_2000usize;
    let mut main_code = mov_l_imm(7, 0x00ff_c000);
    main_code.extend_from_slice(&jsr24(helper as u32));
    // Blocked FRAM write while BP=11
    main_code.extend_from_slice(&emit_fram_cs(false, 0x04));
    main_code.extend_from_slice(&emit_fram_spi_byte(0x02, 0x04));
    main_code.extend_from_slice(&emit_fram_spi_byte(0x02, 0x04));
    main_code.extend_from_slice(&emit_fram_spi_byte(0x00, 0x04));
    main_code.extend_from_slice(&emit_fram_spi_byte(0x5a, 0x04));
    main_code.extend_from_slice(&emit_fram_cs(true, 0x04));
    // Unlock + committed write
    main_code.extend_from_slice(&emit_fram_cs(false, 0x04));
    main_code.extend_from_slice(&emit_fram_spi_byte(0x06, 0x04));
    main_code.extend_from_slice(&emit_fram_spi_byte(0x01, 0x04));
    main_code.extend_from_slice(&emit_fram_spi_byte(0x00, 0x04));
    main_code.extend_from_slice(&emit_fram_cs(true, 0x04));
    main_code.extend_from_slice(&emit_fram_cs(false, 0x04));
    main_code.extend_from_slice(&emit_fram_spi_byte(0x02, 0x04));
    main_code.extend_from_slice(&emit_fram_spi_byte(0x02, 0x04));
    main_code.extend_from_slice(&emit_fram_spi_byte(0x00, 0x04));
    main_code.extend_from_slice(&emit_fram_spi_byte(0x5a, 0x04));
    main_code.extend_from_slice(&emit_fram_cs(true, 0x04));
    main_code.extend_from_slice(&sleep_insn());

    let mut helper_code = Vec::new();
    helper_code.extend_from_slice(&mov_b_imm(8, 0x11));
    helper_code.extend_from_slice(&mov_b_store32(8, 0x00ff_3000));
    helper_code.extend_from_slice(&mov_b_imm(8, 0x22));
    helper_code.extend_from_slice(&mov_b_store32(8, 0x00ff_3001));
    helper_code.extend_from_slice(&rts());

    let mut panel_code = mov_l_imm(7, 0x00ff_c000);
    panel_code.extend_from_slice(&mov_b_imm(8, 0xaa));
    panel_code.extend_from_slice(&mov_b_store32(8, 0x00ff_24f6));
    panel_code.extend_from_slice(&sleep_insn());

    let main_img = make_flash(entry as u32, &[(entry, &main_code), (helper, &helper_code)]);
    let panel_img = make_flash(entry as u32, &[(entry, &panel_code)]);

    let sim = SimGuard::new();
    let h = sim.as_ptr();
    ft891_sim_load_main(h, main_img.as_ptr(), main_img.len());
    ft891_sim_load_panel(h, panel_img.as_ptr(), panel_img.len());
    ft891_sim_reset(h);

    let rules = [
        Ft891SimObsRule {
            lo: 0x00ff_3000,
            hi: 0x00ff_3004,
            flags: OBS_WATCH_DEST | OBS_WATCH_WRITE,
            board: FT891_SIM_OBS_BOARD_MAIN,
            _pad: [0; 3],
        },
        Ft891SimObsRule {
            lo: 0,
            hi: 0,
            flags: OBS_WATCH_CONTROL_ALL,
            board: FT891_SIM_OBS_BOARD_MAIN,
            _pad: [0; 3],
        },
        Ft891SimObsRule {
            lo: 0x00ff_24f6,
            hi: 0x00ff_24f8,
            flags: OBS_WATCH_DEST | OBS_WATCH_WRITE,
            board: FT891_SIM_OBS_BOARD_PANEL,
            _pad: [0; 3],
        },
    ];
    assert_eq!(
        ft891_sim_observer_enable(h, rules.as_ptr(), rules.len(), 256, 1),
        0
    );
    assert_eq!(ft891_sim_step_ms(h, 2), FT891_SIM_STEP_OK);

    let mut ost = Ft891SimObsStatus::default();
    ft891_sim_observer_status(h, &raw mut ost);
    assert_eq!(ost.enabled, 1);
    assert_eq!(ost.fram_enabled, 1);
    assert_eq!(ost.overflow, 0);
    assert_eq!(ost.epoch, 1);
    assert_eq!(ost.dropped, 0);
    assert!(ost.buffered >= 9);

    // Partial drain + remainder drain preserves exact chronological order.
    let mut part1 = [Ft891SimObsEvent::default(); 3];
    assert_eq!(ft891_sim_observer_drain(h, part1.as_mut_ptr(), 3), 3);
    let mut part2 = [Ft891SimObsEvent::default(); 64];
    let n2 = ft891_sim_observer_drain(h, part2.as_mut_ptr(), 64);
    let mut all = Vec::new();
    all.extend_from_slice(&part1);
    all.extend_from_slice(&part2[..n2]);
    assert_eq!(all.len() as u64, ost.emitted);
    for (i, ev) in all.iter().enumerate() {
        assert_eq!(ev.seq, i as u64);
        assert_eq!(ev.epoch, 1);
    }

    assert!(
        all.iter().any(|e| e.board == FT891_SIM_OBS_BOARD_MAIN
            && e.addr == 0x00ff_3000
            && e.value == 0x11)
    );
    assert!(
        all.iter().any(|e| e.board == FT891_SIM_OBS_BOARD_PANEL
            && e.addr == 0x00ff_24f6
            && e.value == 0xaa)
    );
    assert!(all.iter().any(|e| {
        e.board == FT891_SIM_OBS_BOARD_FRAM
            && e.kind == FT891_SIM_OBS_FRAM_WRITE
            && e.addr == 0x0200
            && (e.flags & FRAM_FLAG_BP_BLOCKED) != 0
            && (e.flags & FRAM_FLAG_COMMITTED) == 0
    }));
    assert!(all.iter().any(|e| {
        e.board == FT891_SIM_OBS_BOARD_FRAM
            && e.kind == FT891_SIM_OBS_FRAM_WRITE
            && e.addr == 0x0200
            && e.value == 0x5a
            && (e.flags & FRAM_FLAG_COMMITTED) != 0
    }));

    // Reset increments epoch and keeps observer attached.
    ft891_sim_reset(h);
    ft891_sim_observer_status(h, &raw mut ost);
    assert_eq!(ost.epoch, 2);
    assert_eq!(ft891_sim_step_ms(h, 1), FT891_SIM_STEP_OK);
    let n3 = ft891_sim_observer_drain(h, part2.as_mut_ptr(), 64);
    assert!(n3 > 0);
    assert!(part2[..n3].iter().all(|e| e.epoch == 2));

    // Overflow returns FT891_SIM_STEP_OBS_ERROR (-2) when max_events is exceeded (including max_events == 0).
    let sim_ovf = SimGuard::new();
    let ho = sim_ovf.as_ptr();
    ft891_sim_load_main(ho, main_img.as_ptr(), main_img.len());
    ft891_sim_load_panel(ho, panel_img.as_ptr(), panel_img.len());
    ft891_sim_reset(ho);
    assert_eq!(ft891_sim_observer_enable(ho, rules.as_ptr(), 1, 1, 0), 0);
    assert_eq!(ft891_sim_step_ms(ho, 1), FT891_SIM_STEP_OBS_ERROR);
    ft891_sim_observer_status(ho, &raw mut ost);
    assert_eq!(ost.overflow, 1);
    assert_eq!(ost.emitted, 1);
    assert_eq!(ost.dropped, 1);

    // max_events == 0 overflows on first matched event.
    ft891_sim_observer_disable(ho);
    ft891_sim_reset(ho);
    assert_eq!(ft891_sim_observer_enable(ho, rules.as_ptr(), 1, 0, 0), 0);
    assert_eq!(ft891_sim_step_ms(ho, 1), FT891_SIM_STEP_OBS_ERROR);
    ft891_sim_observer_status(ho, &raw mut ost);
    assert_eq!(ost.overflow, 1);
    assert_eq!(ost.emitted, 0);
    assert_eq!(ost.dropped, 2);

    // CPU fault must still return FT891_SIM_STEP_FAULT (-1), not OBS_ERROR (-2).
    let fault_img = make_flash(0x0000_0200, &[(0x0000_0200, &[0x00, 0x01])]);
    let sim_flt = SimGuard::new();
    let hf = sim_flt.as_ptr();
    ft891_sim_load_main(hf, fault_img.as_ptr(), fault_img.len());
    ft891_sim_load_panel(hf, panel_img.as_ptr(), panel_img.len());
    ft891_sim_reset(hf);
    assert_eq!(ft891_sim_observer_enable(hf, rules.as_ptr(), 1, 16, 0), 0);
    assert_eq!(ft891_sim_step_ms(hf, 1), FT891_SIM_STEP_FAULT);
}

#[test]
#[allow(clippy::too_many_lines)]
fn observer_checkpoint_provenance_flash_equality_ram_edit_and_retention() {
    let entry = 0x0000_0200usize;
    let mut prog_a = mov_l_imm(7, 0x00ff_c000);
    prog_a.extend_from_slice(&mov_b_imm(8, 0x11));
    prog_a.extend_from_slice(&mov_b_store32(8, 0x00ff_3000));
    prog_a.extend_from_slice(&mov_b_imm(8, 0x22));
    prog_a.extend_from_slice(&mov_b_store32(8, 0x00ff_3001));
    prog_a.extend_from_slice(&sleep_insn());

    let mut prog_b = prog_a[..prog_a.len() - 2].to_vec();
    prog_b.extend_from_slice(&[0x00, 0x00]); // extra NOP -> different flash
    prog_b.extend_from_slice(&sleep_insn());

    let img_a = make_flash(entry as u32, &[(entry, &prog_a)]);
    let img_b = make_flash(entry as u32, &[(entry, &prog_b)]);
    let panel_img = idle_flash();
    let sz = ft891_sim_state_size();

    // 1) Foreign-image snapshot
    let foreign_snap = {
        let s = SimGuard::new();
        ft891_sim_load_main(s.as_ptr(), img_b.as_ptr(), img_b.len());
        ft891_sim_load_panel(s.as_ptr(), panel_img.as_ptr(), panel_img.len());
        ft891_sim_reset(s.as_ptr());
        assert_eq!(ft891_sim_step_ms(s.as_ptr(), 1), FT891_SIM_STEP_OK);
        let mut buf = vec![0u8; sz];
        assert_eq!(ft891_sim_snapshot(s.as_ptr(), buf.as_mut_ptr(), sz), sz);
        buf
    };

    // 2) Same-image snapshot from an UNOBSERVED instance
    let unobs_same_snap = {
        let s = SimGuard::new();
        ft891_sim_load_main(s.as_ptr(), img_a.as_ptr(), img_a.len());
        ft891_sim_load_panel(s.as_ptr(), panel_img.as_ptr(), panel_img.len());
        ft891_sim_reset(s.as_ptr());
        assert_eq!(ft891_sim_step_ms(s.as_ptr(), 1), FT891_SIM_STEP_OK);
        let mut buf = vec![0u8; sz];
        assert_eq!(ft891_sim_snapshot(s.as_ptr(), buf.as_mut_ptr(), sz), sz);
        buf
    };

    let sim = SimGuard::new();
    let h = sim.as_ptr();
    ft891_sim_load_main(h, img_a.as_ptr(), img_a.len());
    ft891_sim_load_panel(h, panel_img.as_ptr(), panel_img.len());
    ft891_sim_reset(h);

    let rule = Ft891SimObsRule {
        lo: 0x00ff_3000,
        hi: 0x00ff_3002,
        flags: OBS_WATCH_DEST | OBS_WATCH_WRITE,
        board: FT891_SIM_OBS_BOARD_MAIN,
        _pad: [0; 3],
    };

    // Checkpoint snapshot/restore rejected when observer is disabled.
    let mut tmp = vec![0u8; sz];
    assert_eq!(
        ft891_sim_observer_snapshot_checkpoint(h, tmp.as_mut_ptr(), sz),
        0
    );
    assert_eq!(
        ft891_sim_observer_restore_checkpoint(h, unobs_same_snap.as_ptr(), sz),
        -1
    );

    assert_eq!(ft891_sim_observer_enable(h, &raw const rule, 1, 64, 0), 0);

    // Unobserved same-image snapshot MUST be rejected for lack of provenance (-2).
    assert_eq!(
        ft891_sim_observer_restore_checkpoint(h, unobs_same_snap.as_ptr(), sz),
        FT891_SIM_STEP_OBS_ERROR
    );

    // Capture cold-boot checkpoint.
    let mut ckpt = vec![0u8; sz];
    assert_eq!(
        ft891_sim_observer_snapshot_checkpoint(h, ckpt.as_mut_ptr(), sz),
        sz
    );

    // Immediate in-place MAIN RAM edit of the most recent checkpoint MUST be accepted!
    let mut ram_edited = ckpt.clone();
    let ram_idx = MAIN_RAM_OFFSET + (0x00ff_3500 - RAM_BASE) as usize;
    ram_edited[ram_idx] = 0xde;
    assert_eq!(
        ft891_sim_observer_restore_checkpoint(h, ram_edited.as_ptr(), sz),
        0
    );
    assert_eq!(ft891_sim_read_main_ram(h, 0x00ff_3500), 0xde);
    let mut ost = Ft891SimObsStatus::default();
    ft891_sim_observer_status(h, &raw mut ost);
    assert_eq!(ost.epoch, 2);

    // Editing a non-RAM byte (e.g. PANEL RAM) MUST be rejected (-2).
    let mut nonram_edited = ckpt.clone();
    nonram_edited[MAIN_RAM_OFFSET + RAM_SIZE] ^= 0xff;
    assert_eq!(
        ft891_sim_observer_restore_checkpoint(h, nonram_edited.as_ptr(), sz),
        FT891_SIM_STEP_OBS_ERROR
    );

    // Step 1 ms -> clears immediate-edit window (`obs_stepped_since_snap = true`).
    assert_eq!(ft891_sim_step_ms(h, 1), FT891_SIM_STEP_OK);
    assert_eq!(ft891_sim_read_main_ram(h, 0x00ff_3000), 0x11);

    // Now an unrecorded RAM edit of `ckpt` MUST be rejected (-2)!
    let mut late_ram_edit = ckpt.clone();
    late_ram_edit[ram_idx] = 0xbe;
    assert_eq!(
        ft891_sim_observer_restore_checkpoint(h, late_ram_edit.as_ptr(), sz),
        FT891_SIM_STEP_OBS_ERROR
    );

    // Plain `ft891_sim_restore` MUST be rejected while observing (-2).
    assert_eq!(
        ft891_sim_restore(h, ckpt.as_ptr(), sz),
        FT891_SIM_STEP_OBS_ERROR
    );

    // Foreign-image snapshot MUST be rejected (-2).
    assert_eq!(
        ft891_sim_observer_restore_checkpoint(h, foreign_snap.as_ptr(), sz),
        FT891_SIM_STEP_OBS_ERROR
    );

    // Unobserved same-image snapshot MUST still be rejected (-2).
    assert_eq!(
        ft891_sim_observer_restore_checkpoint(h, unobs_same_snap.as_ptr(), sz),
        FT891_SIM_STEP_OBS_ERROR
    );

    // Retain provenance of `ckpt` across >64 subsequent distinct & duplicate snapshots!
    for _ in 0..72 {
        assert_eq!(ft891_sim_step_ms(h, 1), FT891_SIM_STEP_OK);
        let mut evs = [Ft891SimObsEvent::default(); 16];
        let _ = ft891_sim_observer_drain(h, evs.as_mut_ptr(), 16);
        assert_eq!(
            ft891_sim_observer_snapshot_checkpoint(h, tmp.as_mut_ptr(), sz),
            sz
        );
    }
    // Duplicate snapshot
    assert_eq!(
        ft891_sim_observer_snapshot_checkpoint(h, tmp.as_mut_ptr(), sz),
        sz
    );

    // Original `ckpt` still restores cleanly and advances epoch to 3.
    assert_eq!(
        ft891_sim_observer_restore_checkpoint(h, ckpt.as_ptr(), sz),
        0
    );
    ft891_sim_observer_status(h, &raw mut ost);
    assert_eq!(ost.epoch, 3);
    assert_eq!(ost.buffered, 0);
    assert_eq!(ost.overflow, 0);
    assert_eq!(ft891_sim_read_main_ram(h, 0x00ff_3000), 0x00);

    // Stepping again emits epoch 3 events.
    assert_eq!(ft891_sim_step_ms(h, 1), FT891_SIM_STEP_OK);
    let mut evs = [Ft891SimObsEvent::default(); 8];
    let n = ft891_sim_observer_drain(h, evs.as_mut_ptr(), 8);
    assert_eq!(n, 2);
    assert!(evs[..n].iter().all(|e| e.epoch == 3));
    assert_eq!(evs[0].addr, 0x00ff_3000);
    assert_eq!(evs[1].addr, 0x00ff_3001);
}

#[test]
fn tri_mcu_ffi_dsp_load_audio_dvs_nor_and_snapshot_rejection() {
    use ft891_sim_core::dsp_board::DSP_L2_BASE;

    let idle = idle_flash();
    let sim = SimGuard::new();
    let h = sim.as_ptr();
    ft891_sim_load_main(h, idle.as_ptr(), idle.len());
    ft891_sim_load_panel(h, idle.as_ptr(), idle.len());
    ft891_sim_reset(h);

    // Capture a valid dual-MCU snapshot first.
    let sz = ft891_sim_state_size();
    let mut dual_snap = vec![0u8; sz];
    assert_eq!(ft891_sim_snapshot(h, dual_snap.as_mut_ptr(), sz), sz);

    // Build a valid .dat with a tiny NOP + IDLE loop at 0x1180_0400.
    let entry = DSP_L2_BASE + 0x400;
    let mut body = Vec::new();
    body.extend_from_slice(&entry.to_le_bytes());
    body.extend_from_slice(&8u32.to_le_bytes());
    body.extend_from_slice(&entry.to_le_bytes());
    body.extend_from_slice(&0x0000_0000u32.to_le_bytes()); // NOP 1
    body.extend_from_slice(&0x0001_e000u32.to_le_bytes()); // IDLE
    body.extend_from_slice(&0u32.to_le_bytes());
    let total_len = (8 + body.len()) as u32;
    let sum: u32 = body
        .iter()
        .fold(0u32, |acc, &x| acc.wrapping_add(u32::from(x)));
    let mut dat = Vec::new();
    dat.extend_from_slice(&total_len.to_le_bytes());
    dat.extend_from_slice(&sum.to_le_bytes());
    dat.extend_from_slice(&body);

    assert_eq!(ft891_sim_load_dsp_dat(h, dat.as_ptr(), dat.len()), 1);
    assert_eq!(ft891_sim_read_dsp_l2(h, entry + 4), 0x00);
    assert_eq!(ft891_sim_read_dsp_l2(h, entry + 5), 0xe0);

    let mut rt = Ft891SimDspRtStatus::default();
    ft891_sim_get_dsp_rt_status(h, &raw mut rt);
    assert_eq!(rt.attached, 1);
    assert_eq!(rt.pc, entry);
    assert_eq!(rt.dvs_flash_guard, 1);

    // Snapshot & restore MUST be rejected while DSP is attached.
    let mut snap_out = vec![0u8; sz];
    assert_eq!(ft891_sim_snapshot(h, snap_out.as_mut_ptr(), sz), 0);
    assert_eq!(ft891_sim_restore(h, dual_snap.as_ptr(), sz), -1);

    // Enable DVS NOR backing and verify erased 0xFF reads over FFI.
    ft891_sim_set_dsp_options(h, 0, 1, 1);
    ft891_sim_get_dsp_rt_status(h, &raw mut rt);
    assert_eq!(rt.dvs_flash_guard, 0);
    let mut nor = [0u8; 4];
    assert_eq!(
        ft891_sim_read_dsp_dvs_nor(h, 0x6018_0000, nor.as_mut_ptr(), nor.len()),
        4
    );
    assert_eq!(nor, [0xff, 0xff, 0xff, 0xff]);
    assert_eq!(
        ft891_sim_read_dsp_dvs_nor(h, 0x6000_0000, nor.as_mut_ptr(), nor.len()),
        0
    );

    // Detach DSP returns cleanly to dual-MCU mode and allows snapshot/restore again.
    ft891_sim_detach_dsp(h);
    ft891_sim_get_dsp_rt_status(h, &raw mut rt);
    assert_eq!(rt.attached, 0);
    assert_eq!(ft891_sim_snapshot(h, snap_out.as_mut_ptr(), sz), sz);
    assert_eq!(ft891_sim_restore(h, dual_snap.as_ptr(), sz), 0);

    // Invalid .dat load when detached must preserve dual-MCU mode and snapshots.
    let bad_dat = [0xdeu8, 0xad, 0xbe, 0xef];
    assert_eq!(
        ft891_sim_load_dsp_dat(h, bad_dat.as_ptr(), bad_dat.len()),
        0
    );
    ft891_sim_get_dsp_rt_status(h, &raw mut rt);
    assert_eq!(rt.attached, 0);
    assert_eq!(ft891_sim_snapshot(h, snap_out.as_mut_ptr(), sz), sz);
}
