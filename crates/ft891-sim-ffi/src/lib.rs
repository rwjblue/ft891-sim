//! Flat C ABI (`libft891sim`) matching `ft-891-firmware-study/sim/core/ft891_api.h`.
//!
//! Exports every `FT891_API` function and `#[repr(C)]` struct layout for native
//! frontends (Python `ctypes` bindings, scripted test runners, and C callers).

// Flat C ABI entry points accept raw pointers from C/ctypes callers and check
// for null before every scoped `unsafe` dereference.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

mod snapshot;
pub mod types;

use std::cell::RefCell;
use std::collections::{HashSet, VecDeque};
use std::ffi::c_int;
use std::slice;
use std::sync::{Arc, Mutex};

use ft891_sim_core::board::{Board, FLASH_SIZE, LCD_FB_SIZE, RAM_SIZE};
use ft891_sim_core::dsp_board::{C674xAotHook, DSP_L2_SIZE, DspAudioHandler, DspBoard};
use ft891_sim_core::dsp_mock::{DSP_LOG_SIZE, DspCmdEntry};
use ft891_sim_core::fram::{FRAM_SIZE, FramObsEvent};
use ft891_sim_core::h8sx::{
    H8sxObserver, OBS_WATCH_CONTROL, OBS_WATCH_CONTROL_ALL, OBS_WATCH_DEST, OBS_WATCH_EXC,
    OBS_WATCH_ORIGIN, OBS_WATCH_READ, OBS_WATCH_VECTOR, OBS_WATCH_WRITE, ObsBoard, ObsEvent,
    ObsRule,
};
use ft891_sim_jit::{C674xJit, JitOptions};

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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
struct Hash128 {
    h1: u64,
    h2: u64,
}

fn hash_range(buf: &[u8], skip_off: usize, skip_len: usize) -> Hash128 {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
    let skip_end = skip_off.saturating_add(skip_len);
    for (i, &b) in buf.iter().enumerate() {
        if skip_len > 0 && i >= skip_off && i < skip_end {
            continue;
        }
        h1 ^= u64::from(b);
        h1 = h1.wrapping_mul(0x0100_0000_01b3);
        h2 ^= u64::from(b).wrapping_add((i & 0xff) as u64);
        h2 = h2.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        h2 ^= h2 >> 29;
    }
    Hash128 { h1, h2 }
}

#[derive(Default)]
struct DspPcmConfig {
    rx_active: bool,
    rx_pairs: Vec<i32>,
    rx_pos: usize,
    tx_pairs: Vec<i32>,
    tx_capture_enabled: bool,
}

#[inline]
fn clamp_s24(v: i32) -> i32 {
    v.clamp(-8_388_608, 8_388_607)
}

struct FfiDspAudioHandler {
    pcm: Arc<Mutex<DspPcmConfig>>,
}

impl DspAudioHandler for FfiDspAudioHandler {
    fn has_rx(&self) -> bool {
        self.pcm.lock().is_ok_and(|g| g.rx_active)
    }

    fn read_rx_frame(&mut self) -> (i32, i32) {
        let Ok(mut guard) = self.pcm.lock() else {
            return (0, 0);
        };
        let frame_count = guard.rx_pairs.len() / 2;
        if guard.rx_active && guard.rx_pos < frame_count {
            let idx = guard.rx_pos;
            guard.rx_pos += 1;
            (guard.rx_pairs[idx * 2], guard.rx_pairs[idx * 2 + 1])
        } else {
            (0, 0)
        }
    }

    fn has_tx(&self) -> bool {
        self.pcm.lock().is_ok_and(|g| g.tx_capture_enabled)
    }

    fn write_tx_frame(&mut self, slot0: i32, slot1: i32) {
        let Ok(mut guard) = self.pcm.lock() else {
            return;
        };
        if !guard.tx_capture_enabled {
            return;
        }
        guard.tx_pairs.push(clamp_s24(slot0));
        guard.tx_pairs.push(clamp_s24(slot1));
    }
}

#[derive(Default)]
struct ObsBuffer {
    events: VecDeque<Ft891SimObsEvent>,
    capacity: usize,
    emitted: u64,
    total_matched: u64,
    dropped: u64,
    overflow: bool,
    epoch: u32,
}

impl ObsBuffer {
    fn append(&mut self, mut ev: Ft891SimObsEvent, sim_ms: u64) {
        ev.seq = self.total_matched;
        ev.sim_ms = sim_ms;
        ev.epoch = self.epoch;
        self.total_matched += 1;
        if self.events.len() >= self.capacity {
            self.dropped += 1;
            self.overflow = true;
            return;
        }
        self.events.push_back(ev);
        self.emitted += 1;
    }

    fn append_cpu(&mut self, src: ObsEvent, sim_ms: u64) {
        let ev = Ft891SimObsEvent {
            seq: 0,
            sim_ms: 0,
            insn: src.insn,
            fg_insn: src.fg_insn,
            epoch: 0,
            pc: src.pc,
            addr: src.addr,
            value: src.value,
            old_value: 0,
            initiator_pc: 0,
            tx_id: 0,
            er: src.er,
            irq_depth: src.irq_depth,
            aux: src.aux,
            board: src.board as u8,
            kind: src.kind as u8,
            width: src.width,
            ccr: src.ccr,
            exr: src.exr,
            flags: src.flags,
            _pad: [0; 2],
        };
        self.append(ev, sim_ms);
    }

    fn append_fram(&mut self, src: FramObsEvent, sim_ms: u64) {
        let ev = Ft891SimObsEvent {
            seq: 0,
            sim_ms: 0,
            insn: src.insn,
            fg_insn: src.fg_insn,
            epoch: 0,
            pc: src.pc,
            addr: u32::from(src.fram_addr),
            value: u32::from(src.value),
            old_value: u32::from(src.old_value),
            initiator_pc: src.initiator_pc,
            tx_id: src.tx_id,
            er: [0; 8],
            irq_depth: src.irq_depth,
            aux: 0,
            board: FT891_SIM_OBS_BOARD_FRAM,
            kind: 100u8.wrapping_add(src.kind.as_u8()),
            width: 1,
            ccr: 0,
            exr: 0,
            flags: src.flags,
            _pad: [0; 2],
        };
        self.append(ev, sim_ms);
    }
}

/// Opaque FT-891 simulator handle exposed over the flat C ABI (`struct ft891_sim`).
#[allow(clippy::struct_excessive_bools)]
pub struct Ft891Sim {
    board: Box<Board>,
    // Lazily allocated / stashed Tri-MCU C6746 DSP board and runtime options.
    dsp_stash: Option<Box<DspBoard>>,
    dsp_jit: Option<C674xJit>,
    dsp_no_aot: bool,
    dsp_allow_dvs_flash: bool,
    dsp_fail_on_overrun: bool,
    dsp_pcm: Arc<Mutex<DspPcmConfig>>,
    // Execution & native dual-MCU/FRAM observer state.
    has_executed: bool,
    obs_enabled: bool,
    obs_fram_enabled: bool,
    obs_has_last_snap: bool,
    obs_stepped_since_snap: bool,
    obs_ckpt_hashes: HashSet<Hash128>,
    obs_last_nonram_hash: Hash128,
    main_obs: Option<H8sxObserver>,
    panel_obs: Option<H8sxObserver>,
    obs_buf: ObsBuffer,
}

impl Ft891Sim {
    fn new() -> Self {
        Self {
            board: Board::new_boxed(),
            dsp_stash: None,
            dsp_jit: None,
            dsp_no_aot: false,
            dsp_allow_dvs_flash: false,
            dsp_fail_on_overrun: false,
            dsp_pcm: Arc::new(Mutex::new(DspPcmConfig::default())),
            has_executed: false,
            obs_enabled: false,
            obs_fram_enabled: false,
            obs_has_last_snap: false,
            obs_stepped_since_snap: true,
            obs_ckpt_hashes: HashSet::new(),
            obs_last_nonram_hash: Hash128::default(),
            main_obs: None,
            panel_obs: None,
            obs_buf: ObsBuffer::default(),
        }
    }

    fn ensure_dsp_attached(&mut self) {
        if self.board.dsp.is_none() {
            let dsp = self.dsp_stash.take().unwrap_or_else(DspBoard::new_boxed);
            self.board.attach_dsp(dsp);
        }
    }

    fn sync_dsp_dvs_nor(&mut self) {
        let Some(dsp) = self.board.dsp.as_deref_mut() else {
            return;
        };
        dsp.set_dvs_flash_guard(!self.dsp_allow_dvs_flash);
        if self.dsp_allow_dvs_flash {
            dsp.ensure_dvs_nor_erased();
            dsp.set_dvs_cfi(true);
        } else {
            dsp.set_dvs_cfi(false);
        }
    }

    fn sync_dsp_audio_handler(&mut self) {
        let Some(dsp) = self.board.dsp.as_deref_mut() else {
            return;
        };
        let need_handler = self
            .dsp_pcm
            .lock()
            .is_ok_and(|g| g.rx_active || g.tx_capture_enabled);
        if need_handler {
            dsp.set_audio_handler(Some(Box::new(FfiDspAudioHandler {
                pcm: Arc::clone(&self.dsp_pcm),
            })));
        } else {
            dsp.set_audio_handler(None);
        }
    }

    fn detach_dsp_jit(&mut self) {
        if let Some(jit) = self.dsp_jit.take() {
            if let Some(dsp) = self.board.dsp.as_deref_mut() {
                jit.detach_from_cpu(&mut dsp.cpu);
            }
        } else if let Some(dsp) = self.board.dsp.as_deref_mut() {
            dsp.cpu.aot_active = 0;
            dsp.cpu.aot_code_page_mask = [0; 8];
        }
    }

    fn sync_dsp_jit(&mut self) {
        self.detach_dsp_jit();
        if self.dsp_no_aot || !ft891_sim_jit::jit_supported() {
            return;
        }
        let entry_pc = self.board.dsp_entry_pc;
        let Some(dsp) = self.board.dsp.as_deref_mut() else {
            return;
        };
        let opts = JitOptions {
            entry_pc,
            verbose: false,
        };
        self.dsp_jit = C674xJit::attach_dsp_board(dsp, &opts);
    }

    fn refresh_dsp_config(&mut self) {
        if self.board.dsp.is_none() {
            self.dsp_jit = None;
            return;
        }
        self.sync_dsp_dvs_nor();
        self.sync_dsp_audio_handler();
        self.sync_dsp_jit();
    }

    fn dsp_overrun_faulted(&self) -> bool {
        if !self.dsp_fail_on_overrun {
            return false;
        }
        if let Some(d) = self.board.dsp.as_deref() {
            return d.state.audio_frame_overruns > 0
                || d.state.profile.int5_overruns > 0
                || d.state.profile.frame4ms_overruns > 0;
        }
        false
    }

    fn disable_observer(&mut self) {
        self.main_obs = None;
        self.panel_obs = None;
        self.obs_buf.events.clear();
        self.obs_buf.events.shrink_to_fit();
        self.obs_buf.capacity = 0;
        self.obs_buf.overflow = false;
        self.obs_enabled = false;
        self.obs_fram_enabled = false;
        self.obs_ckpt_hashes.clear();
        self.obs_has_last_snap = false;
        self.obs_stepped_since_snap = true;
    }
}

/// Returns the native observer ABI version exported by this library.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_abi_version() -> u32 {
    let _ = ft891_sim_core::PORT_BASE_SHA;
    let _ = ft891_sim_jit::jit_supported();
    FT891_SIM_OBS_ABI_VERSION
}

/// Allocate and initialize a new [`Ft891Sim`] dual-MCU simulator instance.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_create() -> *mut Ft891Sim {
    Box::into_raw(Box::new(Ft891Sim::new()))
}

/// Destroy a simulator instance previously returned by [`ft891_sim_create`].
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_destroy(sim: *mut Ft891Sim) {
    if sim.is_null() {
        return;
    }
    // SAFETY: Caller passes a handle created by `ft891_sim_create` at most once.
    let mut boxed = unsafe { Box::from_raw(sim) };
    boxed.disable_observer();
}

/// Load a decoded `MAIN` flash image (up to 384 KiB; remainder filled with `0xff`).
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_load_main(sim: *mut Ft891Sim, buf: *const u8, len: usize) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    if buf.is_null() || len == 0 {
        sim.board.load_main_flash(&[]);
        return;
    }
    let n = len.min(FLASH_SIZE);
    // SAFETY: Caller guarantees `buf` is valid for at least `len` bytes.
    let data = unsafe { slice::from_raw_parts(buf, n) };
    sim.board.load_main_flash(data);
}

/// Load a decoded `PANEL` flash image (up to 384 KiB; remainder filled with `0xff`).
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_load_panel(sim: *mut Ft891Sim, buf: *const u8, len: usize) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    if buf.is_null() || len == 0 {
        sim.board.load_panel_flash(&[]);
        return;
    }
    let n = len.min(FLASH_SIZE);
    // SAFETY: Caller guarantees `buf` is valid for at least `len` bytes.
    let data = unsafe { slice::from_raw_parts(buf, n) };
    sim.board.load_panel_flash(data);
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
    let was_attached = sim.board.dsp.is_some();
    sim.ensure_dsp_attached();
    let n = len.min(DSP_L2_SIZE);
    // SAFETY: Caller guarantees `buf` is valid for at least `len` bytes.
    let data = unsafe { slice::from_raw_parts(buf, n) };
    if !sim.board.load_dsp_bin(data, entry_pc) {
        if !was_attached {
            if let Some(dsp) = sim.board.detach_dsp() {
                sim.dsp_stash = Some(dsp);
            }
        }
        return 0;
    }
    sim.refresh_dsp_config();
    1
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
    let was_attached = sim.board.dsp.is_some();
    sim.ensure_dsp_attached();
    // SAFETY: Caller guarantees `dat` is valid for at least `len` bytes.
    let data = unsafe { slice::from_raw_parts(dat, len) };
    if !sim.board.load_dsp_dat(data) {
        if !was_attached {
            if let Some(dsp) = sim.board.detach_dsp() {
                sim.dsp_stash = Some(dsp);
            }
        }
        return 0;
    }
    sim.refresh_dsp_config();
    1
}

/// Detach any attached C6746 DSP board, returning cleanly to dual-MCU `dsp_mock` mode.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_detach_dsp(sim: *mut Ft891Sim) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    sim.detach_dsp_jit();
    if let Some(dsp) = sim.board.detach_dsp() {
        sim.dsp_stash = Some(dsp);
    }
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
    let prev_no_aot = sim.dsp_no_aot;
    sim.dsp_no_aot = enable_aot == 0;
    sim.dsp_allow_dvs_flash = allow_dvs_flash != 0;
    sim.dsp_fail_on_overrun = fail_on_overrun != 0;
    if sim.board.dsp.is_some() {
        sim.sync_dsp_dvs_nor();
        if prev_no_aot != sim.dsp_no_aot {
            sim.sync_dsp_jit();
        }
    }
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
    {
        let Ok(mut pcm) = sim.dsp_pcm.lock() else {
            return 0;
        };
        pcm.rx_pairs.clear();
        pcm.rx_pos = 0;
        pcm.rx_active = false;
        if !interleaved_pairs.is_null() && frame_count > 0 {
            let Some(sample_count) = frame_count.checked_mul(2) else {
                return 0;
            };
            if sample_count > isize::MAX as usize / size_of::<i32>() {
                return 0;
            }
            // SAFETY: Caller guarantees `interleaved_pairs` holds `frame_count * 2` `i32` elements.
            let pairs = unsafe { slice::from_raw_parts(interleaved_pairs, sample_count) };
            pcm.rx_pairs.extend_from_slice(pairs);
            pcm.rx_active = true;
        }
    }
    sim.sync_dsp_audio_handler();
    1
}

/// Enable or disable Tri-MCU DSP TX PCM capture.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_set_dsp_audio_tx_capture(sim: *mut Ft891Sim, enable: c_int) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    if let Ok(mut pcm) = sim.dsp_pcm.lock() {
        pcm.tx_capture_enabled = enable != 0;
        if !pcm.tx_capture_enabled {
            pcm.tx_pairs.clear();
        }
    }
    sim.sync_dsp_audio_handler();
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
    let Ok(mut pcm) = sim.dsp_pcm.lock() else {
        return 0;
    };
    let available = pcm.tx_pairs.len() / 2;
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
    dst.copy_from_slice(&pcm.tx_pairs[..sample_count]);
    pcm.tx_pairs.drain(..sample_count);
    n
}

/// Cold-reset both MCUs from vector `0`, advancing the observer epoch if observing.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_reset(sim: *mut Ft891Sim) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    sim.has_executed = false;
    sim.obs_stepped_since_snap = true;
    if sim.obs_enabled {
        sim.obs_buf.epoch = sim.obs_buf.epoch.wrapping_add(1);
        let obs_buf = &mut sim.obs_buf;
        let mut cpu_sink = |ev: ObsEvent| {
            obs_buf.append_cpu(ev, 0);
        };
        sim.board.reset_observed(
            sim.main_obs.as_mut(),
            sim.panel_obs.as_mut(),
            Some(&mut cpu_sink),
        );
    } else {
        sim.board.reset();
    }
    if sim.board.dsp.is_some()
        && !sim.dsp_no_aot
        && sim.dsp_jit.as_ref().is_none_or(|j| j.stats().dirty)
    {
        sim.sync_dsp_jit();
    }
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
    if ms > 0 {
        sim.has_executed = true;
        sim.obs_stepped_since_snap = true;
    }
    if sim.obs_enabled {
        let fram_enabled = sim.obs_fram_enabled;
        for _ in 0..ms {
            let cur_sim_ms = sim.board.sim_ms;
            let shared_buf = RefCell::new(&mut sim.obs_buf);
            let mut cpu_sink = |ev: ObsEvent| {
                shared_buf.borrow_mut().append_cpu(ev, cur_sim_ms);
            };
            let mut fram_sink_fn = |ev: FramObsEvent| {
                shared_buf.borrow_mut().append_fram(ev, cur_sim_ms);
            };
            let fram_sink: Option<&mut dyn FnMut(FramObsEvent)> = if fram_enabled {
                Some(&mut fram_sink_fn)
            } else {
                None
            };
            let dsp_aot = sim.dsp_jit.as_mut().map(|j| j as &mut dyn C674xAotHook);
            if sim
                .board
                .step_ms_observed_with_dsp_aot(
                    1,
                    sim.main_obs.as_mut(),
                    sim.panel_obs.as_mut(),
                    Some(&mut cpu_sink),
                    fram_sink,
                    dsp_aot,
                )
                .is_err()
            {
                return FT891_SIM_STEP_FAULT;
            }
        }
        if sim.dsp_overrun_faulted() {
            return FT891_SIM_STEP_FAULT;
        }
        if sim.obs_buf.overflow {
            return FT891_SIM_STEP_OBS_ERROR;
        }
        FT891_SIM_STEP_OK
    } else {
        let dsp_aot = sim.dsp_jit.as_mut().map(|j| j as &mut dyn C674xAotHook);
        if sim.board.step_ms_with_dsp_aot(ms, dsp_aot).is_err() || sim.dsp_overrun_faulted() {
            FT891_SIM_STEP_FAULT
        } else {
            FT891_SIM_STEP_OK
        }
    }
}

/// Press or release front-panel/power key `key_id` (`0..14`).
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_set_key(sim: *mut Ft891Sim, key_id: u32, pressed: c_int) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    sim.board.set_key(key_id, pressed != 0);
}

/// Turn the main VFO dial encoder by `delta` counts.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_turn_main_dial(sim: *mut Ft891Sim, delta: i32) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    sim.board.turn_main_dial(delta);
}

/// Turn the MULTI knob by `delta` detents.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_turn_multi(sim: *mut Ft891Sim, delta: i32) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    sim.board.turn_multi(delta);
}

/// Turn secondary encoder `enc3` (`PANEL 0xfffb26`) by `delta` counts.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_turn_enc3(sim: *mut Ft891Sim, delta: i32) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    sim.board.turn_enc3(delta);
}

/// Set PANEL `AN0` AF/RF/SQL potentiometer ADC sample.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_set_af_pot(sim: *mut Ft891Sim, val: u8) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    sim.board.set_af_pot(val);
}

/// Set microphone and rear-data PTT inputs.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_set_ptt(sim: *mut Ft891Sim, mic_ptt: c_int, data_ptt: c_int) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    sim.board.set_ptt(mic_ptt != 0, data_ptt != 0);
}

/// Set CW paddle dot/dash and external `TX-REQ` inputs.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_set_cw_key(sim: *mut Ft891Sim, dot: c_int, dash: c_int, tx_req: c_int) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    sim.board.set_cw_key(dot != 0, dash != 0, tx_req != 0);
}

/// Attach or detach the virtual FC-50 external tuner on `MAIN SCI6`.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_set_fc50(sim: *mut Ft891Sim, attached: c_int, wait_ms: u32) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    sim.board.set_fc50(attached != 0, wait_ms);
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
    sim.board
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
    sim.board
        .set_atas(attached != 0, pos_um, min_swr10, coast_ms, overcurrent != 0);
}

/// Enable or disable synthetic HF beacons on `MAIN AN3` during scope sweeps.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_set_rf_scope(sim: *mut Ft891Sim, enabled: c_int) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    sim.board.set_rf_scope(enabled != 0);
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
    sim.board.set_wdt_timeout(main_timeout_ms, panel_timeout_ms);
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
    sim.board.set_meters(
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
    sim.board.set_dvs_playback(duration_ms, empty_mask);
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
    sim.board.set_dvs_channel(ch, duration_ms, empty != 0);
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
    sim.board.cat_write(bytes)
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
    sim.board.cat_read(dst)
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
    dst.copy_from_slice(&sim.board.lcd_framebuffer()[..n]);
    n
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
    sim.board.fram.save(dst)
}

/// Load persistent FRAM storage from `buf` and reset the FRAM SPI state machine.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_set_fram(sim: *mut Ft891Sim, buf: *const u8, len: usize) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    if buf.is_null() || len == 0 {
        if buf.is_null() {
            sim.board.fram.reset_bus();
            return;
        }
        sim.board.fram.load(&[]);
        return;
    }
    let n = len.min(FRAM_SIZE);
    // SAFETY: Caller guarantees `buf` is valid for at least `len` bytes.
    let data = unsafe { slice::from_raw_parts(buf, n) };
    sim.board.fram.load(data);
}

/// Seed the power-on marker and erased calibration curves in FRAM.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_seed_fram_power_on(sim: *mut Ft891Sim) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    sim.board.fram.seed_power_on();
}

/// Read one byte from `MAIN` internal RAM (`0xff2000..=0xffbfff`), or `0` if out of range.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_read_main_ram(sim: *const Ft891Sim, addr: u32) -> u8 {
    // SAFETY: Caller provides a valid handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_ref() }) else {
        return 0;
    };
    sim.board.read_main_ram(addr)
}

/// Read one byte from `PANEL` internal RAM (`0xff2000..=0xffbfff`), or `0` if out of range.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_read_panel_ram(sim: *const Ft891Sim, addr: u32) -> u8 {
    // SAFETY: Caller provides a valid handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_ref() }) else {
        return 0;
    };
    sim.board.read_panel_ram(addr)
}

/// Read one byte from attached C6746 DSP L2 RAM (`0x1180_0000..0x1184_0000`), or `0`.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_read_dsp_l2(sim: *const Ft891Sim, addr: u32) -> u8 {
    // SAFETY: Caller provides a valid handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_ref() }) else {
        return 0;
    };
    sim.board.read_dsp_l2(addr)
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
    let Some(dsp) = sim.board.dsp.as_deref() else {
        return 0;
    };
    if out.is_null() || len == 0 {
        return 0;
    }
    // SAFETY: Caller guarantees `out` is writable for at least `len` bytes.
    let dst = unsafe { slice::from_raw_parts_mut(out, len) };
    dsp.read_dvs_nor(addr, dst)
}

/// Read raw `MAIN` I/O backing byte (`io` or `io_ext`), or `0` outside those arrays.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_main_io_shadow(sim: *const Ft891Sim, addr: u32) -> u8 {
    // SAFETY: Caller provides a valid handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_ref() }) else {
        return 0;
    };
    sim.board.main_io_shadow(addr)
}

/// Populate `out` with a dual-MCU telemetry snapshot.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_get_status(sim: *const Ft891Sim, out: *mut Ft891SimStatus) {
    // SAFETY: Caller provides valid pointers (or null, checked below).
    let (Some(sim), Some(out)) = (unsafe { sim.as_ref() }, unsafe { out.as_mut() }) else {
        return;
    };
    let b = &sim.board;
    *out = Ft891SimStatus {
        sim_ms: b.sim_ms,
        main_pc: b.main_cpu.pc,
        panel_pc: b.panel_cpu.pc,
        main_fault_pc: b.main_cpu.fault_pc,
        panel_fault_pc: b.panel_cpu.fault_pc,
        main_fault_word: b.main_cpu.fault_word,
        panel_fault_word: b.panel_cpu.fault_word,
        main_status: b.main_cpu.status as u8,
        panel_status: b.panel_cpu.status as u8,
        panel_leds: b.panel_leds(),
        vdd_decivolts: b.read_main_ram(0x00ff_2449),
        lcd_write_count: b.lcd_write_count,
        fram_read_count: b.fram.read_count(),
        fram_write_count: b.fram.write_count(),
        sci5_tx_total: b.main_sci5.tx_total,
        sci4_panel_tx_total: b.panel_sci4.tx_total,
        main_insns: b.main_cpu.insns,
        panel_insns: b.panel_cpu.insns,
        main_wdt_kicks: b.main_mcu.wdt.kick_count,
        panel_wdt_kicks: b.panel_mcu.wdt.kick_count,
        main_wdt_max_gap_ms: b.main_mcu.wdt.max_gap_ms,
        panel_wdt_max_gap_ms: b.panel_mcu.wdt.max_gap_ms,
        main_wdt_overflows: b.main_mcu.wdt.overflow_count,
        panel_wdt_overflows: b.panel_mcu.wdt.overflow_count,
        fc50_cmd_count: b.fc50.cmd_count,
        main_wdt_enabled: u8::from((b.main_mcu.wdt.tcsr & 0x20) != 0),
        panel_wdt_enabled: u8::from((b.panel_mcu.wdt.tcsr & 0x20) != 0),
        fc50_attached: u8::from(b.fc50.attached),
        fc50_wait_active: u8::from(b.fc50.wait_active),
        sidetone_hz: b.sidetone_hz(),
        rf_scope_enabled: u8::from(b.rf_scope_enabled),
        fc50_matched: u8::from(b.fc50.matched),
        fc50_bypassed: u8::from(b.fc50.bypassed),
        fc50_swr10: b.fc50.swr10,
        fc50_mem_count: b.fc50.mem_count,
        atas_attached: u8::from(b.atas.attached),
        atas_motor_dir: b.atas.motor_dir,
        atas_swr10: b.atas.swr10,
        atas_overcurrent: u8::from(b.atas.overcurrent),
        _pad_tail: 0,
        fc50_tune_count: b.fc50.tune_count,
        atas_pos_um: b.atas.pos_um,
        atas_target_um: b.atas.target_um,
        atas_move_ms: b.atas.move_ms,
    };
}

/// Populate `out` with decoded virtual DSP `02-05` summary registers and counters.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_get_dsp_summary(sim: *const Ft891Sim, out: *mut Ft891SimDspSummary) {
    // SAFETY: Caller provides valid pointers (or null, checked below).
    let (Some(sim), Some(out)) = (unsafe { sim.as_ref() }, unsafe { out.as_mut() }) else {
        return;
    };
    let s = &sim.board.dsp_mock.state;
    *out = Ft891SimDspSummary {
        version_major: s.version_major,
        version_minor: s.version_minor,
        link_ready: u8::from(s.link_ready),
        tx_active: s.tx_active,
        rx_mode: s.rx_mode,
        tx_mode: s.tx_mode,
        agc_enable: s.agc_enable,
        agc_mode: s.agc_mode,
        width_code: s.width_code,
        rx_if_shift: s.rx_if_shift,
        tx_if_shift: s.tx_if_shift,
        cw_pitch_10hz: s.cw_pitch_10hz,
        dnr_level: s.dnr_level,
        auto_notch: s.auto_notch,
        manual_notch: s.manual_notch,
        contour_freq: s.contour_freq,
        contour_level: s.contour_level,
        contour_width: s.contour_width,
        apf: s.apf,
        nb_cfg: s.nb_cfg,
        nb_level: s.nb_level,
        tx_proc_level: s.tx_proc_level,
        cmd_count: s.cmd_count,
        poll_count: s.poll_count,
    };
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
    let Some(d) = sim.board.dsp.as_deref() else {
        return;
    };
    *out = Ft891SimDspRtStatus {
        attached: 1,
        in_reset: u8::from(sim.board.dsp_in_reset),
        cpu_status: d.cpu.status,
        reached_main: u8::from(d.state.reached_main),
        aot_active: u8::from(
            d.cpu.aot_active != 0 && sim.dsp_jit.as_ref().is_some_and(|j| !j.stats().dirty),
        ),
        aot_cache_hit: u8::from(sim.dsp_jit.as_ref().is_some_and(|j| j.stats().cache_hit)),
        dvs_flash_guard: u8::from(d.state.dvs_flash_guard),
        dvs_guard_trip: d.state.dvs_guard_trip as u8,
        pc: d.cpu.pc,
        fault_pc: d.cpu.fault_pc,
        fault_addr: d.cpu.fault_addr,
        dvs_guard_pc: d.state.dvs_guard_pc,
        dvs_guard_addr: d.state.dvs_guard_addr,
        _pad0: 0,
        total_cycles: d.cpu.cycle,
        active_cycles: d.cpu.active_cycles,
        idle_cycles: d.cpu.idle_cycles,
        megpd_sleep_cycles: d.state.megpd_sleep_cycles,
        packets_executed: d.cpu.packets_executed,
        int5_frames: d.state.int5_frames,
        audio_frames_published: d.state.audio_frames_published,
        audio_frames_consumed: d.state.audio_frames_consumed,
        audio_frame_overruns: d.state.audio_frame_overruns,
        emifa_writes: d.state.emifa_writes,
        emifa_sbl_faults: d.state.emifa_sbl_faults,
        uart_rx_count: d.state.uart_rx_count,
        uart_tx_count: d.state.uart_tx_count,
        spi1_transfers: d.state.spi1_transfers,
        int5_count: d.state.profile.int5_count,
        int5_cycles_min: d.state.profile.int5_cycles_min,
        int5_cycles_max: d.state.profile.int5_cycles_max,
        int5_cycles_sum: d.state.profile.int5_cycles_sum,
        int5_overruns: d.state.profile.int5_overruns,
        frame4ms_count: d.state.profile.frame4ms_count,
        frame4ms_active_min: d.state.profile.frame4ms_active_min,
        frame4ms_active_max: d.state.profile.frame4ms_active_max,
        frame4ms_active_sum: d.state.profile.frame4ms_active_sum,
        frame4ms_overruns: d.state.profile.frame4ms_overruns,
        gp1_0_high_cycles: d.state.profile.gp1_0_high_cycles,
        gp1_1_high_cycles: d.state.profile.gp1_1_high_cycles,
        tx_audio_blocks: d.state.tx_audio_blocks,
        tx_audio_checksum: d.state.tx_audio_checksum,
    };
}

/// Populate `out` with predicted RX IF filter width and rebuild telemetry.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_get_rx_filter(sim: *const Ft891Sim, out: *mut Ft891SimRxFilter) {
    // SAFETY: Caller provides valid pointers (or null, checked below).
    let (Some(sim), Some(out)) = (unsafe { sim.as_ref() }, unsafe { out.as_mut() }) else {
        return;
    };
    let d = &sim.board.dsp_mock;
    *out = Ft891SimRxFilter {
        rebuilds: d.rx_rebuilds(),
        width_op: u16::from(d.rx_width_op()),
        width_code: d.rx_width_code(),
    };
}

/// Populate `out` with virtual DVS `0x47` state.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_get_dvs_state(sim: *const Ft891Sim, out: *mut Ft891SimDvsState) {
    // SAFETY: Caller provides valid pointers (or null, checked below).
    let (Some(sim), Some(out)) = (unsafe { sim.as_ref() }, unsafe { out.as_mut() }) else {
        return;
    };
    let st = sim.board.dsp_mock.dvs_state();
    *out = Ft891SimDvsState {
        mode: st.mode.as_u8(),
        active_ch: st.active_ch,
        empty_mask: st.empty_mask,
        _pad: 0,
        elapsed_ms: st.elapsed_ms,
        remaining_ms: st.remaining_ms,
        event_seq: st.event_seq,
        duration_ms: st.duration_ms,
    };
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
    let mut tmp = [DspCmdEntry::default(); DSP_LOG_SIZE];
    let count = sim.board.dsp_mock.copy_recent_log(&mut tmp[..cap]);
    // SAFETY: Caller guarantees `out` has room for at least `max_entries >= count` structs.
    let dst = unsafe { slice::from_raw_parts_mut(out, count) };
    for (d, s) in dst.iter_mut().zip(&tmp[..count]) {
        *d = Ft891SimDspCmd {
            op: s.op,
            lo: s.lo,
            hi: s.hi,
            _pad: 0,
            arg: s.arg,
            _pad2: 0,
        };
    }
    count
}

/// Return the exact fixed byte size of a dual-MCU board snapshot.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_state_size() -> usize {
    snapshot::STATE_SIZE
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
    if out.is_null() || len < snapshot::STATE_SIZE || sim.board.dsp.is_some() {
        return 0;
    }
    // SAFETY: Caller guarantees `out` is writable for at least `len >= STATE_SIZE` bytes.
    let dst = unsafe { slice::from_raw_parts_mut(out, snapshot::STATE_SIZE) };
    snapshot::encode_board(&sim.board, dst)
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
    if buf.is_null() || len != snapshot::STATE_SIZE || sim.board.dsp.is_some() {
        return -1;
    }
    if sim.obs_enabled {
        return FT891_SIM_STEP_OBS_ERROR;
    }
    // SAFETY: Caller guarantees `buf` is valid for `len == STATE_SIZE` bytes.
    let src = unsafe { slice::from_raw_parts(buf, snapshot::STATE_SIZE) };
    if snapshot::decode_board(&mut sim.board, src).is_err() {
        return -1;
    }
    sim.has_executed = true;
    0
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
    if sim.has_executed {
        return -1;
    }
    if rule_count > FT891_SIM_OBS_MAX_RULES || max_events > FT891_SIM_OBS_HARD_MAX_EVENTS {
        return -1;
    }
    if rule_count > 0 && rules.is_null() {
        return -1;
    }

    let valid_flags = OBS_WATCH_READ
        | OBS_WATCH_WRITE
        | OBS_WATCH_EXC
        | OBS_WATCH_VECTOR
        | OBS_WATCH_DEST
        | OBS_WATCH_ORIGIN
        | OBS_WATCH_CONTROL
        | OBS_WATCH_CONTROL_ALL;
    let mem_kinds = OBS_WATCH_READ | OBS_WATCH_WRITE | OBS_WATCH_EXC | OBS_WATCH_VECTOR;
    let mem_dirs = OBS_WATCH_DEST | OBS_WATCH_ORIGIN;

    let input_rules: &[Ft891SimObsRule] = if rule_count == 0 {
        &[]
    } else {
        // SAFETY: Caller guarantees `rules` is non-null and valid for `rule_count` entries.
        unsafe { slice::from_raw_parts(rules, rule_count) }
    };

    let mut main_rules = Vec::new();
    let mut panel_rules = Vec::new();
    for r in input_rules {
        let needs_range = r.flags != OBS_WATCH_CONTROL_ALL;
        if r.board != FT891_SIM_OBS_BOARD_MAIN && r.board != FT891_SIM_OBS_BOARD_PANEL {
            return -1;
        }
        if r.flags == 0 || (r.flags & !valid_flags) != 0 {
            return -1;
        }
        if ((r.flags & mem_kinds) != 0) != ((r.flags & mem_dirs) != 0) {
            return -1;
        }
        if needs_range && (r.lo >= r.hi || r.hi > 0x0100_0000) {
            return -1;
        }
        let hr = ObsRule {
            lo: r.lo,
            hi: r.hi,
            flags: r.flags,
        };
        if r.board == FT891_SIM_OBS_BOARD_MAIN {
            main_rules.push(hr);
        } else {
            panel_rules.push(hr);
        }
    }

    sim.disable_observer();

    sim.obs_buf = ObsBuffer {
        events: VecDeque::with_capacity(max_events.min(4096)),
        capacity: max_events,
        emitted: 0,
        total_matched: 0,
        dropped: 0,
        overflow: false,
        epoch: 1,
    };
    sim.obs_enabled = true;
    sim.obs_fram_enabled = observe_fram != 0;
    sim.obs_ckpt_hashes.clear();
    sim.obs_has_last_snap = false;
    sim.obs_stepped_since_snap = true;

    sim.main_obs = (!main_rules.is_empty())
        .then(|| H8sxObserver::new_streaming(ObsBoard::Main, main_rules, u64::MAX));
    sim.panel_obs = (!panel_rules.is_empty())
        .then(|| H8sxObserver::new_streaming(ObsBoard::Panel, panel_rules, u64::MAX));

    0
}

/// Disable the native execution observer and release buffered events and checkpoint hashes.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_observer_disable(sim: *mut Ft891Sim) {
    // SAFETY: Caller provides a valid mutable handle (or null, checked below).
    let Some(sim) = (unsafe { sim.as_mut() }) else {
        return;
    };
    sim.disable_observer();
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
    out.epoch = sim.obs_buf.epoch;
    out.capacity = sim.obs_buf.capacity as u64;
    out.buffered = sim.obs_buf.events.len() as u64;
    out.emitted = sim.obs_buf.emitted;
    out.total_matched = sim.obs_buf.total_matched;
    out.dropped = sim.obs_buf.dropped;
    out.enabled = u8::from(sim.obs_enabled);
    out.overflow = u8::from(sim.obs_buf.overflow);
    out.fram_enabled = u8::from(sim.obs_fram_enabled);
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
    if out.is_null() || max_entries == 0 || sim.obs_buf.events.is_empty() {
        return 0;
    }
    let n = sim.obs_buf.events.len().min(max_entries);
    // SAFETY: Caller guarantees `out` has room for at least `max_entries >= n` events.
    let dst = unsafe { slice::from_raw_parts_mut(out, n) };
    for slot in dst.iter_mut() {
        if let Some(ev) = sim.obs_buf.events.pop_front() {
            *slot = ev;
        }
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
    if !sim.obs_enabled || out.is_null() || len < snapshot::STATE_SIZE || sim.board.dsp.is_some() {
        return 0;
    }
    // SAFETY: Caller guarantees `out` is writable for at least `len >= STATE_SIZE` bytes.
    let dst = unsafe { slice::from_raw_parts_mut(out, snapshot::STATE_SIZE) };
    let written = snapshot::encode_board(&sim.board, dst);
    if written == 0 {
        return 0;
    }
    let full_hash = hash_range(dst, 0, 0);
    sim.obs_ckpt_hashes.insert(full_hash);
    sim.obs_last_nonram_hash = hash_range(dst, snapshot::MAIN_RAM_OFFSET, RAM_SIZE);
    sim.obs_has_last_snap = true;
    sim.obs_stepped_since_snap = false;
    written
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
    if buf.is_null() || len != snapshot::STATE_SIZE || !sim.obs_enabled || sim.board.dsp.is_some() {
        return -1;
    }
    // SAFETY: Caller guarantees `buf` is valid for `len == STATE_SIZE` bytes.
    let src = unsafe { slice::from_raw_parts(buf, snapshot::STATE_SIZE) };

    // Only restore checkpoints captured from identical MAIN and PANEL flash images.
    let snap_main_flash =
        &src[snapshot::MAIN_FLASH_OFFSET..snapshot::MAIN_FLASH_OFFSET + FLASH_SIZE];
    let snap_panel_flash =
        &src[snapshot::PANEL_FLASH_OFFSET..snapshot::PANEL_FLASH_OFFSET + FLASH_SIZE];
    if snap_main_flash != &sim.board.main_mcu.flash[..]
        || snap_panel_flash != &sim.board.panel_mcu.flash[..]
    {
        return FT891_SIM_STEP_OBS_ERROR;
    }

    // Verify checkpoint provenance: captured during this observed session, or an immediate
    // in-place MAIN RAM edit of the most recent checkpoint.
    let full_hash = hash_range(src, 0, 0);
    let mut proven = sim.obs_ckpt_hashes.contains(&full_hash);
    if !proven && sim.obs_has_last_snap && !sim.obs_stepped_since_snap {
        let nonram = hash_range(src, snapshot::MAIN_RAM_OFFSET, RAM_SIZE);
        if nonram == sim.obs_last_nonram_hash {
            proven = true;
        }
    }
    if !proven {
        return FT891_SIM_STEP_OBS_ERROR;
    }

    if snapshot::decode_board(&mut sim.board, src).is_err() {
        return -1;
    }

    sim.obs_buf.events.clear();
    sim.obs_buf.overflow = false;
    sim.obs_buf.epoch = sim.obs_buf.epoch.wrapping_add(1);
    sim.obs_stepped_since_snap = false;
    sim.has_executed = true;
    0
}

#[cfg(test)]
mod tests;
