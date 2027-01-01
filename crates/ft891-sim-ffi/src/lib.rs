//! Flat C ABI (`libft891sim`) for native C and Python `ctypes` frontends.
//!
//! Exports the `ft891_sim_*` C functions and `#[repr(C)]` struct layouts for
//! dual- and Tri-MCU simulation, scripted test runners, and C / `ctypes` callers
//! as a thin wrapper around [`ft891_sim_session::SimSession`].

// Flat C ABI entry points accept raw pointers from C/ctypes callers and check
// for null before every scoped `unsafe` dereference.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

pub mod types;

use std::ffi::c_int;
use std::slice;

#[cfg(test)]
pub(crate) use ft891_sim_session::snapshot;
use ft891_sim_session::{
    DspCmd, DspOptions, RestoreError, SessionObsEvent, SessionObsRule, SimSession, StepOutcome,
    types::{DSP_LOG_SIZE, FLASH_SIZE, FRAM_SIZE, LCD_FB_SIZE},
};

pub use types::{
    FT891_SIM_OBS_ABI_VERSION, FT891_SIM_OBS_BOARD_FRAM, FT891_SIM_OBS_BOARD_MAIN,
    FT891_SIM_OBS_BOARD_PANEL, FT891_SIM_OBS_FRAM_INCOMPLETE, FT891_SIM_OBS_FRAM_RDSR,
    FT891_SIM_OBS_FRAM_READ, FT891_SIM_OBS_FRAM_UNKNOWN_CMD, FT891_SIM_OBS_FRAM_WRDI,
    FT891_SIM_OBS_FRAM_WREN, FT891_SIM_OBS_FRAM_WRITE, FT891_SIM_OBS_FRAM_WRSR,
    FT891_SIM_OBS_HARD_MAX_EVENTS, FT891_SIM_OBS_MAX_RULES, FT891_SIM_STEP_FAULT,
    FT891_SIM_STEP_OBS_ERROR, FT891_SIM_STEP_OK, Ft891SimDspCmd, Ft891SimDspRtStatus,
    Ft891SimDspSummary, Ft891SimDvsState, Ft891SimObsEvent, Ft891SimObsRule, Ft891SimObsStatus,
    Ft891SimRxFilter, Ft891SimStatus,
};

/// Opaque FT-891 simulator handle exposed over the flat C ABI (`struct ft891_sim`).
pub struct Ft891Sim {
    session: SimSession,
}

/// Returns the native observer ABI version exported by this library.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_abi_version() -> u32 {
    SimSession::abi_version()
}

/// Allocate and initialize a new [`Ft891Sim`] dual-MCU simulator instance.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_create() -> *mut Ft891Sim {
    Box::into_raw(Box::new(Ft891Sim {
        session: SimSession::new(),
    }))
}

/// Destroy a simulator instance previously returned by [`ft891_sim_create`].
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_destroy(sim: *mut Ft891Sim) {
    if sim.is_null() {
        return;
    }
    // SAFETY: Caller passes a handle created by `ft891_sim_create` at most once.
    let _boxed = unsafe { Box::from_raw(sim) };
}

/// Load a decoded `MAIN` flash image (up to 384 KiB; remainder filled with `0xff`).
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_load_main(sim: *mut Ft891Sim, buf: *const u8, len: usize) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    if buf.is_null() || len == 0 {
        sim.session.load_main(&[]);
        return;
    }
    let n = len.min(FLASH_SIZE);
    // SAFETY: Caller guarantees `buf` is valid for at least `len` bytes.
    let data = unsafe { slice::from_raw_parts(buf, n) };
    sim.session.load_main(data);
}

/// Load a decoded `PANEL` flash image (up to 384 KiB; remainder filled with `0xff`).
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_load_panel(sim: *mut Ft891Sim, buf: *const u8, len: usize) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    if buf.is_null() || len == 0 {
        sim.session.load_panel(&[]);
        return;
    }
    let n = len.min(FLASH_SIZE);
    // SAFETY: Caller guarantees `buf` is valid for at least `len` bytes.
    let data = unsafe { slice::from_raw_parts(buf, n) };
    sim.session.load_panel(data);
}

/// Load a decoded raw C6746 DSP L2 binary image (up to 256 KiB) and attach Tri-MCU DSP mode.
///
/// If `entry_pc == 0`, defaults to `0x1181_6f00` (`DSP_ADDR_ENTRY`). Returns `1` on success, `0` on error.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_load_dsp_bin(
    sim: *mut Ft891Sim,
    buf: *const u8,
    len: usize,
    entry_pc: u32,
) -> c_int {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return 0;
    };
    if buf.is_null() || len == 0 {
        return 0;
    }
    // SAFETY: Caller guarantees `buf` is valid for at least `len` bytes.
    let data = unsafe { slice::from_raw_parts(buf, len) };
    c_int::from(sim.session.load_dsp_bin(data, entry_pc))
}

/// Decode and load a TI C674x boot-table (`.dat`) image and attach Tri-MCU DSP mode.
///
/// Returns `1` on success, `0` if invalid or corrupt.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_load_dsp_dat(sim: *mut Ft891Sim, dat: *const u8, len: usize) -> c_int {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return 0;
    };
    if dat.is_null() || len == 0 {
        return 0;
    }
    // SAFETY: Caller guarantees `dat` is valid for at least `len` bytes.
    let data = unsafe { slice::from_raw_parts(dat, len) };
    c_int::from(sim.session.load_dsp_dat(data))
}

/// Detach any attached C6746 DSP board, returning cleanly to dual-MCU `dsp_mock` mode.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_detach_dsp(sim: *mut Ft891Sim) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    sim.session.detach_dsp();
}

/// Configure Tri-MCU C6746 DSP runtime options (AOT toggle, DVS flash guard opt-out, overrun fail-closed).
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_set_dsp_options(
    sim: *mut Ft891Sim,
    enable_aot: c_int,
    allow_dvs_flash: c_int,
    fail_on_overrun: c_int,
) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    sim.session.set_dsp_options(DspOptions {
        enable_aot: enable_aot != 0,
        allow_dvs_flash: allow_dvs_flash != 0,
        fail_on_overrun: fail_on_overrun != 0,
    });
}

/// Provide interleaved 96 kHz RX PCM pairs for Tri-MCU DSP audio injection.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_set_dsp_audio_rx_pcm(
    sim: *mut Ft891Sim,
    interleaved_pairs: *const i32,
    frame_count: usize,
) -> c_int {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return 0;
    };
    if interleaved_pairs.is_null() || frame_count == 0 {
        return c_int::from(sim.session.set_dsp_audio_rx_pcm(&[]));
    }
    let Some(sample_count) = frame_count.checked_mul(2) else {
        return 0;
    };
    if sample_count > isize::MAX as usize / size_of::<i32>() {
        return 0;
    }
    // SAFETY: Caller guarantees `interleaved_pairs` holds `frame_count * 2` `i32` elements.
    let pairs = unsafe { slice::from_raw_parts(interleaved_pairs, sample_count) };
    c_int::from(sim.session.set_dsp_audio_rx_pcm(pairs))
}

/// Enable or disable Tri-MCU DSP TX PCM capture.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_set_dsp_audio_tx_capture(sim: *mut Ft891Sim, enable: c_int) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    sim.session.set_dsp_audio_tx_capture(enable != 0);
}

/// Drain captured Tri-MCU DSP TX PCM pairs (`out_pairs == NULL` or `max_frames == 0` queries count).
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_drain_dsp_audio_tx_pcm(
    sim: *mut Ft891Sim,
    out_pairs: *mut i32,
    max_frames: usize,
) -> usize {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return 0;
    };
    let available = sim.session.dsp_audio_tx_pcm_available_frames();
    if available == 0 {
        return 0;
    }
    if out_pairs.is_null() || max_frames == 0 {
        return available;
    }
    let n = available.min(max_frames);
    let sample_count = n * 2;
    // SAFETY: Caller guarantees `out_pairs` has room for at least `max_frames * 2` `i32`s.
    let dst = unsafe { slice::from_raw_parts_mut(out_pairs, sample_count) };
    sim.session.drain_dsp_audio_tx_pcm_into(dst, n)
}

/// Cold-reset both MCUs from vector `0`, advancing the observer epoch if observing.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_reset(sim: *mut Ft891Sim) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    sim.session.reset();
}

/// Advance the dual-MCU simulation by `ms` virtual milliseconds.
///
/// Returns `FT891_SIM_STEP_OK` (`0`), `FT891_SIM_STEP_FAULT` (`-1`), or
/// `FT891_SIM_STEP_OBS_ERROR` (`-2`).
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_step_ms(sim: *mut Ft891Sim, ms: u32) -> c_int {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return FT891_SIM_STEP_FAULT;
    };
    match sim.session.step_ms(ms) {
        StepOutcome::Ok => FT891_SIM_STEP_OK,
        StepOutcome::Fault => FT891_SIM_STEP_FAULT,
        StepOutcome::ObsError => FT891_SIM_STEP_OBS_ERROR,
    }
}

/// Press or release front-panel/power key `key_id` (`0..14`).
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_set_key(sim: *mut Ft891Sim, key_id: u32, pressed: c_int) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    sim.session.set_key(key_id, pressed != 0);
}

/// Turn the main VFO dial encoder by `delta` counts.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_turn_main_dial(sim: *mut Ft891Sim, delta: i32) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    sim.session.turn_main_dial(delta);
}

/// Turn the MULTI knob by `delta` detents.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_turn_multi(sim: *mut Ft891Sim, delta: i32) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    sim.session.turn_multi(delta);
}

/// Turn secondary encoder `enc3` (`PANEL 0xfffb26`) by `delta` counts.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_turn_enc3(sim: *mut Ft891Sim, delta: i32) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    sim.session.turn_enc3(delta);
}

/// Set PANEL `AN0` AF/RF/SQL potentiometer ADC sample.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_set_af_pot(sim: *mut Ft891Sim, val: u8) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    sim.session.set_af_pot(val);
}

/// Set `MAIN AN5` (`REM` / FH-2 remote keypad ladder) ADC sample (`0` = idle).
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_set_rem_adc(sim: *mut Ft891Sim, val: u8) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    sim.session.set_rem_adc(val);
}

/// Return the current `MAIN AN5` (`REM` / FH-2 remote keypad ladder) ADC sample.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_rem_adc(sim: *const Ft891Sim) -> u8 {
    // SAFETY: Caller provides a valid const handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_ref() }) else {
        return 0;
    };
    sim.session.rem_adc()
}

/// Set microphone and rear-data PTT inputs.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_set_ptt(sim: *mut Ft891Sim, mic_ptt: c_int, data_ptt: c_int) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    sim.session.set_ptt(mic_ptt != 0, data_ptt != 0);
}

/// Set CW paddle dot/dash and external `TX-REQ` inputs.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_set_cw_key(sim: *mut Ft891Sim, dot: c_int, dash: c_int, tx_req: c_int) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    sim.session.set_cw_key(dot != 0, dash != 0, tx_req != 0);
}

/// Attach or detach the virtual FC-50 external tuner on `MAIN SCI6`.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_set_fc50(sim: *mut Ft891Sim, attached: c_int, wait_ms: u32) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    sim.session.set_fc50(attached != 0, wait_ms);
}

/// Configure the virtual FC-50 antenna/matched SWR and relay tune duration.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_set_fc50_load(
    sim: *mut Ft891Sim,
    antenna_swr10: u8,
    matched_swr10: u8,
    tune_ms: u32,
) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    sim.session
        .set_fc50_load(antenna_swr10, matched_swr10, tune_ms);
}

/// Configure the virtual ATAS-120A motorized whip antenna.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_set_atas(
    sim: *mut Ft891Sim,
    attached: c_int,
    pos_um: i32,
    min_swr10: u8,
    coast_ms: u32,
    overcurrent: c_int,
) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    sim.session
        .set_atas(attached != 0, pos_um, min_swr10, coast_ms, overcurrent != 0);
}

/// Enable or disable synthetic HF beacons on `MAIN AN3` during scope sweeps.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_set_rf_scope(sim: *mut Ft891Sim, enabled: c_int) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    sim.session.set_rf_scope(enabled != 0);
}

/// Enable or disable baud-accurate `MAIN SCI4` (CAT) UART pacing (`0` = fast slice-paced default).
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_set_cat_baud_accurate(sim: *mut Ft891Sim, enabled: c_int) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    sim.session.set_cat_baud_accurate(enabled != 0);
}

/// Return `1` if baud-accurate `MAIN SCI4` (CAT) UART pacing is enabled, `0` otherwise.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_cat_baud_accurate(sim: *const Ft891Sim) -> c_int {
    // SAFETY: Caller provides a valid handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_ref() }) else {
        return 0;
    };
    c_int::from(sim.session.cat_baud_accurate())
}

/// Configure WDT timeout overrides in milliseconds (`0` = hardware `TCSR.CKS` timing).
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_set_wdt_timeout(
    sim: *mut Ft891Sim,
    main_timeout_ms: u32,
    panel_timeout_ms: u32,
) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    sim.session
        .set_wdt_timeout(main_timeout_ms, panel_timeout_ms);
}

/// Set virtual RX/TX meter and ADC channel samples.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_set_meters(
    sim: *mut Ft891Sim,
    smeter_raw: u8,
    vdd_adc: u8,
    fwd_power_adc: u8,
    rev_power_adc: u8,
    alc_adc: u8,
    id_adc: u8,
    tx_comp_raw: u8,
) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    sim.session.set_meters(
        smeter_raw,
        vdd_adc,
        fwd_power_adc,
        rev_power_adc,
        alc_adc,
        id_adc,
        tx_comp_raw,
    );
}

/// Configure mock DVS playback duration and empty-slot bitmask across all 5 channels.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_set_dvs_playback(sim: *mut Ft891Sim, duration_ms: u32, empty_mask: u8) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    sim.session.set_dvs_playback(duration_ms, empty_mask);
}

/// Configure a single mock DVS channel (`0..5`) duration and empty flag.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_set_dvs_channel(
    sim: *mut Ft891Sim,
    ch: u8,
    duration_ms: u32,
    empty: c_int,
) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    sim.session.set_dvs_channel(ch, duration_ms, empty != 0);
}

/// Write raw ASCII CAT command bytes into `MAIN SCI4` RX FIFO.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_cat_write(sim: *mut Ft891Sim, data: *const u8, len: usize) -> usize {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return 0;
    };
    if data.is_null() || len == 0 {
        return 0;
    }
    // SAFETY: Caller guarantees `data` is valid for at least `len` bytes.
    let bytes = unsafe { slice::from_raw_parts(data, len) };
    sim.session.cat_write(bytes)
}

/// Read raw ASCII CAT response bytes emitted by `MAIN SCI4` TX.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_cat_read(sim: *mut Ft891Sim, out: *mut u8, max_len: usize) -> usize {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return 0;
    };
    if out.is_null() || max_len == 0 {
        return 0;
    }
    // SAFETY: Caller guarantees `out` is writable for at least `max_len` bytes.
    let dst = unsafe { slice::from_raw_parts_mut(out, max_len) };
    sim.session.cat_read_into(dst)
}

/// Copy PANEL's 960-byte LCD framebuffer (6 pages x 160 cols, LSB top) into `out`.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_get_lcd(sim: *const Ft891Sim, out: *mut u8, len: usize) -> usize {
    // SAFETY: Caller provides a valid handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_ref() }) else {
        return 0;
    };
    if out.is_null() || len == 0 {
        return 0;
    }
    let n = len.min(LCD_FB_SIZE);
    // SAFETY: Caller guarantees `out` is writable for at least `len` bytes.
    let dst = unsafe { slice::from_raw_parts_mut(out, n) };
    sim.session.get_lcd_into(dst)
}

/// Copy up to 32 KiB of persistent FRAM storage into `out`.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_get_fram(sim: *const Ft891Sim, out: *mut u8, len: usize) -> usize {
    // SAFETY: Caller provides a valid handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_ref() }) else {
        return 0;
    };
    if out.is_null() || len == 0 {
        return 0;
    }
    let n = len.min(FRAM_SIZE);
    // SAFETY: Caller guarantees `out` is writable for at least `len` bytes.
    let dst = unsafe { slice::from_raw_parts_mut(out, n) };
    sim.session.get_fram_into(dst)
}

/// Load persistent FRAM storage from `buf` and reset the FRAM SPI state machine.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_set_fram(sim: *mut Ft891Sim, buf: *const u8, len: usize) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    if buf.is_null() {
        sim.session.reset_fram_bus();
        return;
    }
    if len == 0 {
        sim.session.set_fram(&[]);
        return;
    }
    let n = len.min(FRAM_SIZE);
    // SAFETY: Caller guarantees `buf` is valid for at least `len` bytes.
    let data = unsafe { slice::from_raw_parts(buf, n) };
    sim.session.set_fram(data);
}

/// Seed the power-on marker and erased calibration curves in FRAM.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_seed_fram_power_on(sim: *mut Ft891Sim) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    sim.session.seed_fram_power_on();
}

/// Read one byte from `MAIN` internal RAM (`0xff2000..=0xffbfff`), or `0` if out of range.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_read_main_ram(sim: *const Ft891Sim, addr: u32) -> u8 {
    // SAFETY: Caller provides a valid handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_ref() }) else {
        return 0;
    };
    sim.session.read_main_ram(addr)
}

/// Read one byte from `PANEL` internal RAM (`0xff2000..=0xffbfff`), or `0` if out of range.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_read_panel_ram(sim: *const Ft891Sim, addr: u32) -> u8 {
    // SAFETY: Caller provides a valid handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_ref() }) else {
        return 0;
    };
    sim.session.read_panel_ram(addr)
}

/// Read one byte from attached C6746 DSP L2 RAM (`0x1180_0000..0x1184_0000`), or `0`.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_read_dsp_l2(sim: *const Ft891Sim, addr: u32) -> u8 {
    // SAFETY: Caller provides a valid handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_ref() }) else {
        return 0;
    };
    sim.session.read_dsp_l2(addr)
}

/// Read up to `len` bytes from attached C6746 DSP DVS NOR backing (`0x6018_0000..0x6040_0000`).
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_read_dsp_dvs_nor(
    sim: *const Ft891Sim,
    addr: u32,
    out: *mut u8,
    len: usize,
) -> usize {
    // SAFETY: Caller provides a valid handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_ref() }) else {
        return 0;
    };
    if out.is_null() || len == 0 {
        return 0;
    }
    // SAFETY: Caller guarantees `out` is writable for at least `len` bytes.
    let dst = unsafe { slice::from_raw_parts_mut(out, len) };
    sim.session.read_dsp_dvs_nor_into(addr, dst)
}

/// Read raw `MAIN` I/O backing byte (`io` or `io_ext`), or `0` outside those arrays.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_main_io_shadow(sim: *const Ft891Sim, addr: u32) -> u8 {
    // SAFETY: Caller provides a valid handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_ref() }) else {
        return 0;
    };
    sim.session.main_io_shadow(addr)
}

/// Populate `out` with a dual-MCU telemetry snapshot.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_get_status(sim: *const Ft891Sim, out: *mut Ft891SimStatus) {
    // SAFETY: Caller provides valid pointers (or null, checked below).
    let (Some(sim), Some(out)) = (unsafe { sim.as_ref() }, unsafe { out.as_mut() }) else {
        return;
    };
    *out = sim.session.status().into();
}

/// Populate `out` with decoded virtual DSP `02-05` summary registers and counters.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_get_dsp_summary(sim: *const Ft891Sim, out: *mut Ft891SimDspSummary) {
    // SAFETY: Caller provides valid pointers (or null, checked below).
    let (Some(sim), Some(out)) = (unsafe { sim.as_ref() }, unsafe { out.as_mut() }) else {
        return;
    };
    *out = sim.session.dsp_summary().into();
}

/// Populate `out` with real C6746 DSP runtime, profiler, and DVS guard telemetry.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_get_dsp_rt_status(sim: *const Ft891Sim, out: *mut Ft891SimDspRtStatus) {
    // SAFETY: Caller provides valid pointers (or null, checked below).
    let Some(out) = (unsafe { out.as_mut() }) else {
        return;
    };
    *out = Ft891SimDspRtStatus::default();
    // SAFETY: Caller provides a valid handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_ref() }) else {
        return;
    };
    *out = sim.session.dsp_rt_status().into();
}

/// Populate `out` with predicted RX IF filter width and rebuild telemetry.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_get_rx_filter(sim: *const Ft891Sim, out: *mut Ft891SimRxFilter) {
    // SAFETY: Caller provides valid pointers (or null, checked below).
    let (Some(sim), Some(out)) = (unsafe { sim.as_ref() }, unsafe { out.as_mut() }) else {
        return;
    };
    *out = sim.session.rx_filter().into();
}

/// Populate `out` with virtual DVS `0x47` state.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_get_dvs_state(sim: *const Ft891Sim, out: *mut Ft891SimDvsState) {
    // SAFETY: Caller provides valid pointers (or null, checked below).
    let (Some(sim), Some(out)) = (unsafe { sim.as_ref() }, unsafe { out.as_mut() }) else {
        return;
    };
    *out = sim.session.dvs_state().into();
}

/// Copy the most recent DSP commands in chronological order into `out`.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_get_dsp_log(
    sim: *const Ft891Sim,
    out: *mut Ft891SimDspCmd,
    max_entries: usize,
) -> usize {
    // SAFETY: Caller provides a valid handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_ref() }) else {
        return 0;
    };
    if out.is_null() || max_entries == 0 {
        return 0;
    }
    let cap = max_entries.min(DSP_LOG_SIZE);
    let mut tmp = [DspCmd::default(); DSP_LOG_SIZE];
    let count = sim.session.copy_dsp_log(&mut tmp[..cap]);
    // SAFETY: Caller guarantees `out` has room for at least `max_entries >= count` structs.
    let dst = unsafe { slice::from_raw_parts_mut(out, count) };
    for (d, &s) in dst.iter_mut().zip(&tmp[..count]) {
        *d = s.into();
    }
    count
}

/// Return the exact fixed byte size of a dual-MCU board snapshot.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_state_size() -> usize {
    SimSession::state_size()
}

/// Serialize the full dual-MCU board state into `out`.
///
/// Returns [`ft891_sim_state_size`] on success, or `0` on invalid arguments.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_snapshot(sim: *const Ft891Sim, out: *mut u8, len: usize) -> usize {
    // SAFETY: Caller provides a valid handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_ref() }) else {
        return 0;
    };
    let state_size = SimSession::state_size();
    if out.is_null() || len < state_size {
        return 0;
    }
    // SAFETY: Caller guarantees `out` is writable for at least `len >= state_size` bytes.
    let dst = unsafe { slice::from_raw_parts_mut(out, state_size) };
    sim.session.snapshot_into(dst)
}

/// Restore a dual-MCU board snapshot previously captured by [`ft891_sim_snapshot`].
///
/// Returns `0` on success, `-1` on invalid buffer, or `FT891_SIM_STEP_OBS_ERROR` (`-2`)
/// when called while the execution observer is enabled.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_restore(sim: *mut Ft891Sim, buf: *const u8, len: usize) -> c_int {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return -1;
    };
    let state_size = SimSession::state_size();
    if buf.is_null() || len != state_size {
        return -1;
    }
    // SAFETY: Caller guarantees `buf` is valid for `len == state_size` bytes.
    let src = unsafe { slice::from_raw_parts(buf, state_size) };
    match sim.session.restore(src) {
        Ok(()) => 0,
        Err(RestoreError::Invalid) => -1,
        Err(RestoreError::ObsError) => FT891_SIM_STEP_OBS_ERROR,
    }
}

/// Enable the native dual-MCU & FRAM execution observer from cold boot.
///
/// Returns `0` on success or `-1` if already executed, invalid arguments, or invalid rules.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_observer_enable(
    sim: *mut Ft891Sim,
    rules: *const Ft891SimObsRule,
    rule_count: usize,
    max_events: usize,
    observe_fram: c_int,
) -> c_int {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return -1;
    };
    if rule_count > FT891_SIM_OBS_MAX_RULES || (rule_count > 0 && rules.is_null()) {
        return -1;
    }
    let session_rules: Vec<SessionObsRule> = if rule_count == 0 {
        Vec::new()
    } else {
        // SAFETY: Caller guarantees `rules` is non-null and valid for `rule_count` entries.
        let raw = unsafe { slice::from_raw_parts(rules, rule_count) };
        raw.iter().copied().map(SessionObsRule::from).collect()
    };
    if sim
        .session
        .observer_enable(&session_rules, max_events, observe_fram != 0)
    {
        0
    } else {
        -1
    }
}

/// Disable the native execution observer and release buffered events and checkpoint hashes.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_observer_disable(sim: *mut Ft891Sim) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    sim.session.observer_disable();
}

/// Populate `out` with current observer status telemetry.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_observer_status(sim: *const Ft891Sim, out: *mut Ft891SimObsStatus) {
    // SAFETY: Caller provides a valid pointer (or null, checked below).
    let Some(out) = (unsafe { out.as_mut() }) else {
        return;
    };
    *out = Ft891SimObsStatus {
        version: FT891_SIM_OBS_ABI_VERSION,
        ..Ft891SimObsStatus::default()
    };
    // SAFETY: Caller provides a valid handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_ref() }) else {
        return;
    };
    *out = sim.session.observer_status().into();
}

/// Drain up to `max_entries` buffered observer events in chronological order into `out`.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_observer_drain(
    sim: *mut Ft891Sim,
    out: *mut Ft891SimObsEvent,
    max_entries: usize,
) -> usize {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return 0;
    };
    if out.is_null() || max_entries == 0 {
        return 0;
    }
    let buffered = sim.session.observer_status().buffered as usize;
    let cap = buffered.min(max_entries);
    if cap == 0 {
        return 0;
    }
    let mut tmp = vec![SessionObsEvent::default(); cap];
    let n = sim.session.observer_drain_into(&mut tmp);
    // SAFETY: Caller guarantees `out` has room for at least `max_entries >= n` events.
    let dst = unsafe { slice::from_raw_parts_mut(out, n) };
    for (slot, ev) in dst.iter_mut().zip(&tmp[..n]) {
        *slot = (*ev).into();
    }
    n
}

/// Capture an observed in-session checkpoint snapshot and record its provenance hash.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_observer_snapshot_checkpoint(
    sim: *mut Ft891Sim,
    out: *mut u8,
    len: usize,
) -> usize {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return 0;
    };
    let state_size = SimSession::state_size();
    if out.is_null() || len < state_size {
        return 0;
    }
    // SAFETY: Caller guarantees `out` is writable for at least `len >= state_size` bytes.
    let dst = unsafe { slice::from_raw_parts_mut(out, state_size) };
    sim.session.observer_snapshot_checkpoint_into(dst)
}

/// Restore an observed in-session checkpoint snapshot while keeping observer hooks attached.
///
/// Enforces identical `MAIN` and `PANEL` flash images and in-session provenance (or an immediate
/// in-place `MAIN` RAM edit of the most recent checkpoint). Clears buffered events, clears
/// overflow, and advances `obs_epoch`.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_observer_restore_checkpoint(
    sim: *mut Ft891Sim,
    buf: *const u8,
    len: usize,
) -> c_int {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return -1;
    };
    let state_size = SimSession::state_size();
    if buf.is_null() || len != state_size {
        return -1;
    }
    // SAFETY: Caller guarantees `buf` is valid for `len == state_size` bytes.
    let src = unsafe { slice::from_raw_parts(buf, state_size) };
    match sim.session.observer_restore_checkpoint(src) {
        Ok(()) => 0,
        Err(RestoreError::Invalid) => -1,
        Err(RestoreError::ObsError) => FT891_SIM_STEP_OBS_ERROR,
    }
}

#[cfg(test)]
mod tests;
