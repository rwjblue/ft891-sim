//! Stateful dual/tri-MCU FT-891 simulator session shared by C FFI and Node-API bindings.
//!
//! Encapsulates [`Board`] lifecycle, optional Tri-MCU C6746 DSP attachment, Cranelift JIT
//! acceleration, DSP 96 kHz PCM audio buffers, deterministic dual-MCU binary snapshots, and
//! the native dual-MCU/FRAM execution observer with checkpoint provenance tracking.

pub mod lcd_png;
pub mod snapshot;
pub mod types;

use std::cell::RefCell;
use std::collections::{HashSet, VecDeque};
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

pub use lcd_png::{
    DEFAULT_SCALE, DEFAULT_STRIP_GAP, LcdPngError, LcdPngOptions, LcdStripFrame, LcdStripLayout,
    LcdStripOptions, LcdTheme, MAX_SCALE, MAX_STRIP_FRAMES, MAX_STRIP_GAP, MIN_SCALE,
    render_lcd_png, render_lcd_strip_png,
};
pub use types::{
    DSP_L2_BASE, DspCmd, DspOptions, DspRtStatus, DspSummary, DvsState, FRAM_FLAG_AMBIGUOUS,
    FRAM_FLAG_BP_BLOCKED, FRAM_FLAG_COMMITTED, FRAM_FLAG_IN_IRQ, FRAM_FLAG_PARTIAL,
    FRAM_FLAG_WEL_SET, FRAM_FLAG_WP_HIGH, OBS_ABI_VERSION, OBS_BOARD_FRAM, OBS_BOARD_MAIN,
    OBS_BOARD_PANEL, OBS_FLAG_DELAY_SLOT, OBS_FLAG_HAS_REGS, OBS_FRAM_INCOMPLETE, OBS_FRAM_RDSR,
    OBS_FRAM_READ, OBS_FRAM_UNKNOWN_CMD, OBS_FRAM_WRDI, OBS_FRAM_WREN, OBS_FRAM_WRITE,
    OBS_FRAM_WRSR, OBS_HARD_MAX_EVENTS, OBS_MAX_RULES, RAM_BASE, RestoreError, RxFilter,
    SessionObsEvent, SessionObsRule, SessionObsStatus, SimStatus, StepOutcome,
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

struct SessionDspAudioHandler {
    pcm: Arc<Mutex<DspPcmConfig>>,
}

impl DspAudioHandler for SessionDspAudioHandler {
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
    events: VecDeque<SessionObsEvent>,
    capacity: usize,
    emitted: u64,
    total_matched: u64,
    dropped: u64,
    overflow: bool,
    epoch: u32,
}

impl ObsBuffer {
    fn append(&mut self, mut ev: SessionObsEvent, sim_ms: u64) {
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
        let ev = SessionObsEvent {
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
        };
        self.append(ev, sim_ms);
    }

    fn append_fram(&mut self, src: FramObsEvent, sim_ms: u64) {
        let ev = SessionObsEvent {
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
            board: OBS_BOARD_FRAM,
            kind: 100u8.wrapping_add(src.kind.as_u8()),
            width: 1,
            ccr: 0,
            exr: 0,
            flags: src.flags,
        };
        self.append(ev, sim_ms);
    }
}

/// Stateful dual/tri-MCU FT-891 simulator session.
#[allow(clippy::struct_excessive_bools)]
pub struct SimSession {
    board: Box<Board>,
    dsp_stash: Option<Box<DspBoard>>,
    dsp_jit: Option<C674xJit>,
    dsp_no_aot: bool,
    dsp_allow_dvs_flash: bool,
    dsp_fail_on_overrun: bool,
    dsp_pcm: Arc<Mutex<DspPcmConfig>>,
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

impl Default for SimSession {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for SimSession {
    fn drop(&mut self) {
        self.observer_disable();
    }
}

impl SimSession {
    /// Returns the native observer ABI version exported by this library.
    pub const fn abi_version() -> u32 {
        OBS_ABI_VERSION
    }

    /// Returns the exact fixed byte size of a dual-MCU board snapshot.
    pub const fn state_size() -> usize {
        snapshot::STATE_SIZE
    }

    /// Allocate and initialize a new dual-MCU simulator session.
    pub fn new() -> Self {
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

    /// Borrow the underlying dual/tri-MCU [`Board`] for read-only inspection.
    pub fn board(&self) -> &Board {
        &self.board
    }

    /// Mutably borrow the underlying [`Board`] for low-level test setup.
    ///
    /// Direct board mutations bypass session bookkeeping (JIT attachment, observer
    /// execution guards, and checkpoint provenance).
    pub fn board_mut(&mut self) -> &mut Board {
        &mut self.board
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
            dsp.set_audio_handler(Some(Box::new(SessionDspAudioHandler {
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

    /// Returns `true` if a real C6746 DSP board is currently attached.
    pub fn is_dsp_attached(&self) -> bool {
        self.board.dsp.is_some()
    }

    /// Load a decoded `MAIN` flash image (up to 384 KiB; remainder filled with `0xff`).
    pub fn load_main(&mut self, data: &[u8]) {
        let n = data.len().min(FLASH_SIZE);
        self.board.load_main_flash(&data[..n]);
    }

    /// Load a decoded `PANEL` flash image (up to 384 KiB; remainder filled with `0xff`).
    pub fn load_panel(&mut self, data: &[u8]) {
        let n = data.len().min(FLASH_SIZE);
        self.board.load_panel_flash(&data[..n]);
    }

    /// Load a decoded raw C6746 DSP L2 binary image (up to 256 KiB) and attach Tri-MCU DSP mode.
    ///
    /// If `entry_pc == 0`, defaults to `0x1181_6f00` (`DSP_ADDR_ENTRY`). Returns `false` on error.
    pub fn load_dsp_bin(&mut self, data: &[u8], entry_pc: u32) -> bool {
        if data.is_empty() {
            return false;
        }
        let was_attached = self.board.dsp.is_some();
        self.ensure_dsp_attached();
        let n = data.len().min(DSP_L2_SIZE);
        if !self.board.load_dsp_bin(&data[..n], entry_pc) {
            if !was_attached {
                if let Some(dsp) = self.board.detach_dsp() {
                    self.dsp_stash = Some(dsp);
                }
            }
            return false;
        }
        self.refresh_dsp_config();
        true
    }

    /// Decode and load a TI C674x boot-table (`.dat`) image and attach Tri-MCU DSP mode.
    ///
    /// Returns `false` if invalid or corrupt.
    pub fn load_dsp_dat(&mut self, data: &[u8]) -> bool {
        if data.is_empty() {
            return false;
        }
        let was_attached = self.board.dsp.is_some();
        self.ensure_dsp_attached();
        if !self.board.load_dsp_dat(data) {
            if !was_attached {
                if let Some(dsp) = self.board.detach_dsp() {
                    self.dsp_stash = Some(dsp);
                }
            }
            return false;
        }
        self.refresh_dsp_config();
        true
    }

    /// Detach any attached C6746 DSP board, returning cleanly to dual-MCU `dsp_mock` mode.
    pub fn detach_dsp(&mut self) {
        self.detach_dsp_jit();
        if let Some(dsp) = self.board.detach_dsp() {
            self.dsp_stash = Some(dsp);
        }
    }

    /// Return the current Tri-MCU C6746 DSP runtime options.
    pub const fn dsp_options(&self) -> DspOptions {
        DspOptions {
            enable_aot: !self.dsp_no_aot,
            allow_dvs_flash: self.dsp_allow_dvs_flash,
            fail_on_overrun: self.dsp_fail_on_overrun,
        }
    }

    /// Configure Tri-MCU C6746 DSP runtime options.
    pub fn set_dsp_options(&mut self, opts: DspOptions) {
        let prev_no_aot = self.dsp_no_aot;
        self.dsp_no_aot = !opts.enable_aot;
        self.dsp_allow_dvs_flash = opts.allow_dvs_flash;
        self.dsp_fail_on_overrun = opts.fail_on_overrun;
        if self.board.dsp.is_some() {
            self.sync_dsp_dvs_nor();
            if prev_no_aot != self.dsp_no_aot {
                self.sync_dsp_jit();
            }
        }
    }

    /// Provide interleaved 96 kHz RX PCM pairs (`[slot0, slot1, ...]`) for Tri-MCU DSP audio injection.
    ///
    /// Passing an empty slice clears any staged RX audio. Returns `false` if `interleaved_pairs`
    /// has an odd length or if the internal audio buffer lock is poisoned.
    pub fn set_dsp_audio_rx_pcm(&mut self, interleaved_pairs: &[i32]) -> bool {
        if interleaved_pairs.len() % 2 != 0 {
            return false;
        }
        {
            let Ok(mut pcm) = self.dsp_pcm.lock() else {
                return false;
            };
            pcm.rx_pairs.clear();
            pcm.rx_pos = 0;
            pcm.rx_active = false;
            if !interleaved_pairs.is_empty() {
                pcm.rx_pairs.extend_from_slice(interleaved_pairs);
                pcm.rx_active = true;
            }
        }
        self.sync_dsp_audio_handler();
        true
    }

    /// Enable or disable Tri-MCU DSP TX PCM capture.
    pub fn set_dsp_audio_tx_capture(&mut self, enable: bool) {
        if let Ok(mut pcm) = self.dsp_pcm.lock() {
            pcm.tx_capture_enabled = enable;
            if !pcm.tx_capture_enabled {
                pcm.tx_pairs.clear();
            }
        }
        self.sync_dsp_audio_handler();
    }

    /// Return the number of captured Tri-MCU DSP TX PCM stereo frames currently buffered.
    pub fn dsp_audio_tx_pcm_available_frames(&self) -> usize {
        self.dsp_pcm.lock().map_or(0, |pcm| pcm.tx_pairs.len() / 2)
    }

    /// Drain up to `max_frames` captured Tri-MCU DSP TX PCM stereo frames into `out_pairs`.
    ///
    /// `out_pairs` must have length at least `max_frames * 2`. Returns the number of frames copied.
    pub fn drain_dsp_audio_tx_pcm_into(
        &mut self,
        out_pairs: &mut [i32],
        max_frames: usize,
    ) -> usize {
        let Ok(mut pcm) = self.dsp_pcm.lock() else {
            return 0;
        };
        let available = pcm.tx_pairs.len() / 2;
        if available == 0 || max_frames == 0 {
            return 0;
        }
        let max_fit = out_pairs.len() / 2;
        let n = available.min(max_frames).min(max_fit);
        if n == 0 {
            return 0;
        }
        let sample_count = n * 2;
        out_pairs[..sample_count].copy_from_slice(&pcm.tx_pairs[..sample_count]);
        pcm.tx_pairs.drain(..sample_count);
        n
    }

    /// Drain captured Tri-MCU DSP TX PCM pairs (`[slot0, slot1, ...]`) as an owned `Vec<i32>`.
    ///
    /// If `max_frames` is `None`, drains all available frames.
    pub fn drain_dsp_audio_tx_pcm(&mut self, max_frames: Option<usize>) -> Vec<i32> {
        let Ok(mut pcm) = self.dsp_pcm.lock() else {
            return Vec::new();
        };
        let available = pcm.tx_pairs.len() / 2;
        let n = match max_frames {
            Some(limit) => available.min(limit),
            None => available,
        };
        if n == 0 {
            return Vec::new();
        }
        let sample_count = n * 2;
        pcm.tx_pairs.drain(..sample_count).collect()
    }

    /// Cold-reset both MCUs from vector `0`, advancing the observer epoch if observing.
    pub fn reset(&mut self) {
        self.has_executed = false;
        self.obs_stepped_since_snap = true;
        if self.obs_enabled {
            self.obs_buf.epoch = self.obs_buf.epoch.wrapping_add(1);
            let obs_buf = &mut self.obs_buf;
            let mut cpu_sink = |ev: ObsEvent| {
                obs_buf.append_cpu(ev, 0);
            };
            self.board.reset_observed(
                self.main_obs.as_mut(),
                self.panel_obs.as_mut(),
                Some(&mut cpu_sink),
            );
        } else {
            self.board.reset();
        }
        if self.board.dsp.is_some()
            && !self.dsp_no_aot
            && self.dsp_jit.as_ref().is_none_or(|j| j.stats().dirty)
        {
            self.sync_dsp_jit();
        }
    }

    /// Advance the dual/tri-MCU simulation by `ms` virtual milliseconds.
    pub fn step_ms(&mut self, ms: u32) -> StepOutcome {
        if ms > 0 {
            self.has_executed = true;
            self.obs_stepped_since_snap = true;
        }
        if self.obs_enabled {
            let fram_enabled = self.obs_fram_enabled;
            for _ in 0..ms {
                let cur_sim_ms = self.board.sim_ms;
                let shared_buf = RefCell::new(&mut self.obs_buf);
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
                let dsp_aot = self.dsp_jit.as_mut().map(|j| j as &mut dyn C674xAotHook);
                if self
                    .board
                    .step_ms_observed_with_dsp_aot(
                        1,
                        self.main_obs.as_mut(),
                        self.panel_obs.as_mut(),
                        Some(&mut cpu_sink),
                        fram_sink,
                        dsp_aot,
                    )
                    .is_err()
                {
                    return StepOutcome::Fault;
                }
            }
            if self.dsp_overrun_faulted() {
                return StepOutcome::Fault;
            }
            if self.obs_buf.overflow {
                return StepOutcome::ObsError;
            }
            StepOutcome::Ok
        } else {
            let dsp_aot = self.dsp_jit.as_mut().map(|j| j as &mut dyn C674xAotHook);
            if self.board.step_ms_with_dsp_aot(ms, dsp_aot).is_err() || self.dsp_overrun_faulted() {
                StepOutcome::Fault
            } else {
                StepOutcome::Ok
            }
        }
    }

    /// Press or release front-panel/power key `key_id` (`0..14`).
    pub fn set_key(&mut self, key_id: u32, pressed: bool) {
        self.board.set_key(key_id, pressed);
    }

    /// Turn the main VFO dial encoder by `delta` counts.
    pub fn turn_main_dial(&mut self, delta: i32) {
        self.board.turn_main_dial(delta);
    }

    /// Turn the MULTI knob by `delta` detents.
    pub fn turn_multi(&mut self, delta: i32) {
        self.board.turn_multi(delta);
    }

    /// Turn secondary encoder `enc3` (`PANEL 0xfffb26`) by `delta` counts.
    pub fn turn_enc3(&mut self, delta: i32) {
        self.board.turn_enc3(delta);
    }

    /// Set PANEL `AN0` AF/RF/SQL potentiometer ADC sample.
    pub fn set_af_pot(&mut self, val: u8) {
        self.board.set_af_pot(val);
    }

    /// Set `MAIN AN5` (`REM` / FH-2 remote keypad ladder) ADC sample (`0` = idle).
    pub fn set_rem_adc(&mut self, val: u8) {
        self.board.set_rem_adc(val);
    }

    /// Return the current `MAIN AN5` (`REM` / FH-2 remote keypad ladder) ADC sample.
    #[must_use]
    pub const fn rem_adc(&self) -> u8 {
        self.board.rem_adc()
    }

    /// Set microphone and rear-data PTT inputs.
    pub fn set_ptt(&mut self, mic_ptt: bool, data_ptt: bool) {
        self.board.set_ptt(mic_ptt, data_ptt);
    }

    /// Set CW paddle dot/dash and external `TX-REQ` inputs.
    pub fn set_cw_key(&mut self, dot: bool, dash: bool, tx_req: bool) {
        self.board.set_cw_key(dot, dash, tx_req);
    }

    /// Attach or detach the virtual FC-50 external tuner on `MAIN SCI6`.
    pub fn set_fc50(&mut self, attached: bool, wait_ms: u32) {
        self.board.set_fc50(attached, wait_ms);
    }

    /// Configure the virtual FC-50 antenna/matched SWR and relay tune duration.
    pub fn set_fc50_load(&mut self, antenna_swr10: u8, matched_swr10: u8, tune_ms: u32) {
        self.board
            .set_fc50_load(antenna_swr10, matched_swr10, tune_ms);
    }

    /// Configure the virtual ATAS-120A motorized whip antenna.
    pub fn set_atas(
        &mut self,
        attached: bool,
        pos_um: i32,
        min_swr10: u8,
        coast_ms: u32,
        overcurrent: bool,
    ) {
        self.board
            .set_atas(attached, pos_um, min_swr10, coast_ms, overcurrent);
    }

    /// Enable or disable synthetic HF beacons on `MAIN AN3` during scope sweeps.
    pub fn set_rf_scope(&mut self, enabled: bool) {
        self.board.set_rf_scope(enabled);
    }

    /// Enable or disable baud-accurate `MAIN SCI4` (CAT) UART pacing.
    pub fn set_cat_baud_accurate(&mut self, enabled: bool) {
        self.board.set_cat_baud_accurate(enabled);
    }

    /// Return whether baud-accurate `MAIN SCI4` (CAT) UART pacing is enabled.
    #[must_use]
    pub const fn cat_baud_accurate(&self) -> bool {
        self.board.cat_baud_accurate()
    }

    /// Return the effective programmed `MAIN SCI4` (CAT) bit rate in bps.
    #[must_use]
    pub const fn cat_baud_rate_bps(&self) -> u32 {
        self.board.cat_baud_rate_bps()
    }

    /// Configure WDT timeout overrides in milliseconds (`0` = hardware `TCSR.CKS` timing).
    pub fn set_wdt_timeout(&mut self, main_timeout_ms: u32, panel_timeout_ms: u32) {
        self.board
            .set_wdt_timeout(main_timeout_ms, panel_timeout_ms);
    }

    /// Set virtual RX/TX meter and ADC channel samples.
    #[allow(clippy::too_many_arguments)]
    pub fn set_meters(
        &mut self,
        smeter_raw: u8,
        vdd_adc: u8,
        fwd_power_adc: u8,
        rev_power_adc: u8,
        alc_adc: u8,
        id_adc: u8,
        tx_comp_raw: u8,
    ) {
        self.board.set_meters(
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
    pub fn set_dvs_playback(&mut self, duration_ms: u32, empty_mask: u8) {
        self.board.set_dvs_playback(duration_ms, empty_mask);
    }

    /// Configure a single mock DVS channel (`0..5`) duration and empty flag.
    pub fn set_dvs_channel(&mut self, ch: u8, duration_ms: u32, empty: bool) {
        self.board.set_dvs_channel(ch, duration_ms, empty);
    }

    /// Write raw ASCII CAT command bytes into `MAIN SCI4` RX FIFO.
    pub fn cat_write(&mut self, data: &[u8]) -> usize {
        self.board.cat_write(data)
    }

    /// Read raw ASCII CAT response bytes emitted by `MAIN SCI4` TX into `dst`.
    pub fn cat_read_into(&mut self, dst: &mut [u8]) -> usize {
        self.board.cat_read(dst)
    }

    /// Read up to `max_len` raw ASCII CAT response bytes emitted by `MAIN SCI4` TX.
    pub fn cat_read(&mut self, max_len: usize) -> Vec<u8> {
        if max_len == 0 {
            return Vec::new();
        }
        let mut buf = vec![0u8; max_len];
        let n = self.board.cat_read(&mut buf);
        buf.truncate(n);
        buf
    }

    /// Borrow PANEL's 960-byte LCD framebuffer (6 pages x 160 cols, LSB top).
    pub fn lcd_framebuffer(&self) -> &[u8] {
        self.board.lcd_framebuffer()
    }

    /// Copy up to 960 bytes of PANEL's LCD framebuffer into `dst`.
    pub fn get_lcd_into(&self, dst: &mut [u8]) -> usize {
        let n = dst.len().min(LCD_FB_SIZE);
        dst[..n].copy_from_slice(&self.board.lcd_framebuffer()[..n]);
        n
    }

    /// Render PANEL's current 160x48 LCD framebuffer to a deterministic PNG.
    pub fn render_lcd_png(&self, options: &LcdPngOptions) -> Result<Vec<u8>, LcdPngError> {
        lcd_png::render_lcd_png(self.board.lcd_framebuffer(), options)
    }

    /// Copy up to 32 KiB of persistent FRAM storage into `dst`.
    pub fn get_fram_into(&self, dst: &mut [u8]) -> usize {
        let n = dst.len().min(FRAM_SIZE);
        self.board.fram.save(&mut dst[..n])
    }

    /// Return an owned 32 KiB copy of persistent FRAM storage.
    pub fn get_fram(&self) -> Vec<u8> {
        let mut buf = vec![0u8; FRAM_SIZE];
        let n = self.board.fram.save(&mut buf);
        buf.truncate(n);
        buf
    }

    /// Load persistent FRAM storage from `data` and reset the FRAM SPI state machine.
    pub fn set_fram(&mut self, data: &[u8]) {
        let n = data.len().min(FRAM_SIZE);
        self.board.fram.load(&data[..n]);
    }

    /// Reset the FRAM SPI bus state machine without altering stored FRAM contents.
    pub fn reset_fram_bus(&mut self) {
        self.board.fram.reset_bus();
    }

    /// Seed the power-on marker and erased calibration curves in FRAM.
    pub fn seed_fram_power_on(&mut self) {
        self.board.fram.seed_power_on();
    }

    /// Read one byte from `MAIN` internal RAM (`0xff2000..=0xffbfff`), or `0` if out of range.
    pub fn read_main_ram(&self, addr: u32) -> u8 {
        self.board.read_main_ram(addr)
    }

    /// Read `len` consecutive bytes from `MAIN` internal RAM starting at `addr` (`0` out of range).
    pub fn read_main_ram_bytes(&self, addr: u32, len: usize) -> Vec<u8> {
        let mut out = vec![0u8; len];
        for (i, slot) in out.iter_mut().enumerate() {
            if let Some(a) = u32::try_from(i).ok().and_then(|off| addr.checked_add(off)) {
                *slot = self.board.read_main_ram(a);
            }
        }
        out
    }

    /// Read one byte from `PANEL` internal RAM (`0xff2000..=0xffbfff`), or `0` if out of range.
    pub fn read_panel_ram(&self, addr: u32) -> u8 {
        self.board.read_panel_ram(addr)
    }

    /// Read `len` consecutive bytes from `PANEL` internal RAM starting at `addr` (`0` out of range).
    pub fn read_panel_ram_bytes(&self, addr: u32, len: usize) -> Vec<u8> {
        let mut out = vec![0u8; len];
        for (i, slot) in out.iter_mut().enumerate() {
            if let Some(a) = u32::try_from(i).ok().and_then(|off| addr.checked_add(off)) {
                *slot = self.board.read_panel_ram(a);
            }
        }
        out
    }

    /// Read one byte from attached C6746 DSP L2 RAM (`0x1180_0000..0x1184_0000`), or `0`.
    pub fn read_dsp_l2(&self, addr: u32) -> u8 {
        self.board.read_dsp_l2(addr)
    }

    /// Read `len` consecutive bytes from attached C6746 DSP L2 RAM starting at `addr` (`0` out of range).
    pub fn read_dsp_l2_bytes(&self, addr: u32, len: usize) -> Vec<u8> {
        let mut out = vec![0u8; len];
        for (i, slot) in out.iter_mut().enumerate() {
            if let Some(a) = u32::try_from(i).ok().and_then(|off| addr.checked_add(off)) {
                *slot = self.board.read_dsp_l2(a);
            }
        }
        out
    }

    /// Read up to `dst.len()` bytes from attached C6746 DSP DVS NOR backing (`0x6018_0000..0x6040_0000`).
    pub fn read_dsp_dvs_nor_into(&self, addr: u32, dst: &mut [u8]) -> usize {
        let Some(dsp) = self.board.dsp.as_deref() else {
            return 0;
        };
        if dst.is_empty() {
            return 0;
        }
        dsp.read_dvs_nor(addr, dst)
    }

    /// Read up to `len` bytes from attached C6746 DSP DVS NOR backing (`0x6018_0000..0x6040_0000`).
    pub fn read_dsp_dvs_nor(&self, addr: u32, len: usize) -> Vec<u8> {
        if len == 0 || self.board.dsp.is_none() {
            return Vec::new();
        }
        let mut buf = vec![0u8; len];
        let n = self.read_dsp_dvs_nor_into(addr, &mut buf);
        buf.truncate(n);
        buf
    }

    /// Read raw `MAIN` I/O backing byte (`io` or `io_ext`), or `0` outside those arrays.
    pub fn main_io_shadow(&self, addr: u32) -> u8 {
        self.board.main_io_shadow(addr)
    }

    /// Return a dual-MCU telemetry snapshot.
    pub fn status(&self) -> SimStatus {
        let b = &self.board;
        SimStatus {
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
            main_wdt_enabled: (b.main_mcu.wdt.tcsr & 0x20) != 0,
            panel_wdt_enabled: (b.panel_mcu.wdt.tcsr & 0x20) != 0,
            fc50_attached: b.fc50.attached,
            fc50_wait_active: b.fc50.wait_active,
            sidetone_hz: b.sidetone_hz(),
            rf_scope_enabled: b.rf_scope_enabled,
            fc50_matched: b.fc50.matched,
            fc50_bypassed: b.fc50.bypassed,
            fc50_swr10: b.fc50.swr10,
            fc50_mem_count: b.fc50.mem_count,
            atas_attached: b.atas.attached,
            atas_motor_dir: b.atas.motor_dir,
            atas_swr10: b.atas.swr10,
            atas_overcurrent: b.atas.overcurrent,
            fc50_tune_count: b.fc50.tune_count,
            atas_pos_um: b.atas.pos_um,
            atas_target_um: b.atas.target_um,
            atas_move_ms: b.atas.move_ms,
        }
    }

    /// Return decoded virtual DSP `02-05` summary registers and counters.
    pub fn dsp_summary(&self) -> DspSummary {
        let s = &self.board.dsp_mock.state;
        DspSummary {
            version_major: s.version_major,
            version_minor: s.version_minor,
            link_ready: s.link_ready,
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
        }
    }

    /// Return real C6746 DSP runtime, profiler, and DVS guard telemetry.
    pub fn dsp_rt_status(&self) -> DspRtStatus {
        let Some(d) = self.board.dsp.as_deref() else {
            return DspRtStatus::default();
        };
        DspRtStatus {
            attached: true,
            in_reset: self.board.dsp_in_reset,
            cpu_status: d.cpu.status,
            reached_main: d.state.reached_main,
            aot_active: d.cpu.aot_active != 0
                && self.dsp_jit.as_ref().is_some_and(|j| !j.stats().dirty),
            aot_cache_hit: self.dsp_jit.as_ref().is_some_and(|j| j.stats().cache_hit),
            dvs_flash_guard: d.state.dvs_flash_guard,
            dvs_guard_trip: d.state.dvs_guard_trip as u8,
            pc: d.cpu.pc,
            fault_pc: d.cpu.fault_pc,
            fault_addr: d.cpu.fault_addr,
            dvs_guard_pc: d.state.dvs_guard_pc,
            dvs_guard_addr: d.state.dvs_guard_addr,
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
        }
    }

    /// Return predicted RX IF filter width and rebuild telemetry.
    pub fn rx_filter(&self) -> RxFilter {
        let d = &self.board.dsp_mock;
        RxFilter {
            rebuilds: d.rx_rebuilds(),
            width_op: u16::from(d.rx_width_op()),
            width_code: d.rx_width_code(),
        }
    }

    /// Return virtual DVS `0x47` state.
    pub fn dvs_state(&self) -> DvsState {
        let st = self.board.dsp_mock.dvs_state();
        DvsState {
            mode: st.mode.as_u8(),
            active_ch: st.active_ch,
            empty_mask: st.empty_mask,
            elapsed_ms: st.elapsed_ms,
            remaining_ms: st.remaining_ms,
            event_seq: st.event_seq,
            duration_ms: st.duration_ms,
        }
    }

    /// Copy the most recent DSP commands in chronological order into `dst`.
    pub fn copy_dsp_log(&self, dst: &mut [DspCmd]) -> usize {
        if dst.is_empty() {
            return 0;
        }
        let cap = dst.len().min(DSP_LOG_SIZE);
        let mut tmp = [DspCmdEntry::default(); DSP_LOG_SIZE];
        let count = self.board.dsp_mock.copy_recent_log(&mut tmp[..cap]);
        for (d, s) in dst[..count].iter_mut().zip(&tmp[..count]) {
            *d = DspCmd {
                op: s.op,
                lo: s.lo,
                hi: s.hi,
                arg: s.arg,
            };
        }
        count
    }

    /// Return up to `max_entries` most recent DSP commands in chronological order.
    pub fn dsp_log(&self, max_entries: usize) -> Vec<DspCmd> {
        let cap = max_entries.min(DSP_LOG_SIZE);
        if cap == 0 {
            return Vec::new();
        }
        let mut out = vec![DspCmd::default(); cap];
        let count = self.copy_dsp_log(&mut out);
        out.truncate(count);
        out
    }

    /// Serialize the full dual-MCU board state into `out`.
    ///
    /// Returns [`Self::state_size`] on success, or `0` if `out` is too small or DSP is attached.
    pub fn snapshot_into(&self, out: &mut [u8]) -> usize {
        if out.len() < snapshot::STATE_SIZE || self.board.dsp.is_some() {
            return 0;
        }
        snapshot::encode_board(&self.board, &mut out[..snapshot::STATE_SIZE])
    }

    /// Capture the full dual-MCU board state as an owned `Vec<u8>`.
    ///
    /// Returns `None` if a Tri-MCU DSP board is attached.
    pub fn snapshot(&self) -> Option<Vec<u8>> {
        if self.board.dsp.is_some() {
            return None;
        }
        let mut buf = vec![0u8; snapshot::STATE_SIZE];
        let written = snapshot::encode_board(&self.board, &mut buf);
        (written == snapshot::STATE_SIZE).then_some(buf)
    }

    /// Restore a dual-MCU board snapshot previously captured by [`Self::snapshot`].
    pub fn restore(&mut self, buf: &[u8]) -> Result<(), RestoreError> {
        if buf.len() != snapshot::STATE_SIZE || self.board.dsp.is_some() {
            return Err(RestoreError::Invalid);
        }
        if self.obs_enabled {
            return Err(RestoreError::ObsError);
        }
        if snapshot::decode_board(&mut self.board, buf).is_err() {
            return Err(RestoreError::Invalid);
        }
        self.has_executed = true;
        Ok(())
    }

    /// Enable the native dual-MCU & FRAM execution observer from cold boot.
    ///
    /// Returns `false` if already executed, invalid arguments, or invalid rules.
    pub fn observer_enable(
        &mut self,
        rules: &[SessionObsRule],
        max_events: usize,
        observe_fram: bool,
    ) -> bool {
        if self.has_executed {
            return false;
        }
        if rules.len() > OBS_MAX_RULES || max_events > OBS_HARD_MAX_EVENTS {
            return false;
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

        let mut main_rules = Vec::new();
        let mut panel_rules = Vec::new();
        for r in rules {
            let needs_range = r.flags != OBS_WATCH_CONTROL_ALL;
            if r.board != OBS_BOARD_MAIN && r.board != OBS_BOARD_PANEL {
                return false;
            }
            if r.flags == 0 || (r.flags & !valid_flags) != 0 {
                return false;
            }
            if ((r.flags & mem_kinds) != 0) != ((r.flags & mem_dirs) != 0) {
                return false;
            }
            if needs_range && (r.lo >= r.hi || r.hi > 0x0100_0000) {
                return false;
            }
            let hr = ObsRule {
                lo: r.lo,
                hi: r.hi,
                flags: r.flags,
            };
            if r.board == OBS_BOARD_MAIN {
                main_rules.push(hr);
            } else {
                panel_rules.push(hr);
            }
        }

        self.observer_disable();

        self.obs_buf = ObsBuffer {
            events: VecDeque::with_capacity(max_events.min(4096)),
            capacity: max_events,
            emitted: 0,
            total_matched: 0,
            dropped: 0,
            overflow: false,
            epoch: 1,
        };
        self.obs_enabled = true;
        self.obs_fram_enabled = observe_fram;
        self.obs_ckpt_hashes.clear();
        self.obs_has_last_snap = false;
        self.obs_stepped_since_snap = true;

        self.main_obs = (!main_rules.is_empty())
            .then(|| H8sxObserver::new_streaming(ObsBoard::Main, main_rules, u64::MAX));
        self.panel_obs = (!panel_rules.is_empty())
            .then(|| H8sxObserver::new_streaming(ObsBoard::Panel, panel_rules, u64::MAX));

        true
    }

    /// Disable the native execution observer and release buffered events and checkpoint hashes.
    pub fn observer_disable(&mut self) {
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

    /// Return current observer status telemetry.
    pub fn observer_status(&self) -> SessionObsStatus {
        SessionObsStatus {
            version: OBS_ABI_VERSION,
            epoch: self.obs_buf.epoch,
            capacity: self.obs_buf.capacity as u64,
            buffered: self.obs_buf.events.len() as u64,
            emitted: self.obs_buf.emitted,
            total_matched: self.obs_buf.total_matched,
            dropped: self.obs_buf.dropped,
            enabled: self.obs_enabled,
            overflow: self.obs_buf.overflow,
            fram_enabled: self.obs_fram_enabled,
        }
    }

    /// Drain up to `dst.len()` buffered observer events in chronological order into `dst`.
    pub fn observer_drain_into(&mut self, dst: &mut [SessionObsEvent]) -> usize {
        if dst.is_empty() || self.obs_buf.events.is_empty() {
            return 0;
        }
        let n = self.obs_buf.events.len().min(dst.len());
        for slot in &mut dst[..n] {
            if let Some(ev) = self.obs_buf.events.pop_front() {
                *slot = ev;
            }
        }
        n
    }

    /// Drain buffered observer events in chronological order.
    ///
    /// If `max_entries` is `None`, drains all currently buffered events.
    pub fn observer_drain(&mut self, max_entries: Option<usize>) -> Vec<SessionObsEvent> {
        let n = match max_entries {
            Some(limit) => self.obs_buf.events.len().min(limit),
            None => self.obs_buf.events.len(),
        };
        if n == 0 {
            return Vec::new();
        }
        self.obs_buf.events.drain(..n).collect()
    }

    /// Capture an observed in-session checkpoint snapshot into `out` and record its provenance hash.
    ///
    /// Returns [`Self::state_size`] on success, or `0` if observer is disabled, `out` is too small,
    /// or DSP is attached.
    pub fn observer_snapshot_checkpoint_into(&mut self, out: &mut [u8]) -> usize {
        if !self.obs_enabled || out.len() < snapshot::STATE_SIZE || self.board.dsp.is_some() {
            return 0;
        }
        let dst = &mut out[..snapshot::STATE_SIZE];
        let written = snapshot::encode_board(&self.board, dst);
        if written == 0 {
            return 0;
        }
        let full_hash = hash_range(dst, 0, 0);
        self.obs_ckpt_hashes.insert(full_hash);
        self.obs_last_nonram_hash = hash_range(dst, snapshot::MAIN_RAM_OFFSET, RAM_SIZE);
        self.obs_has_last_snap = true;
        self.obs_stepped_since_snap = false;
        written
    }

    /// Capture an observed in-session checkpoint snapshot as an owned `Vec<u8>`.
    pub fn observer_snapshot_checkpoint(&mut self) -> Option<Vec<u8>> {
        if !self.obs_enabled || self.board.dsp.is_some() {
            return None;
        }
        let mut buf = vec![0u8; snapshot::STATE_SIZE];
        let written = self.observer_snapshot_checkpoint_into(&mut buf);
        (written == snapshot::STATE_SIZE).then_some(buf)
    }

    /// Restore an observed in-session checkpoint snapshot while keeping observer hooks attached.
    pub fn observer_restore_checkpoint(&mut self, buf: &[u8]) -> Result<(), RestoreError> {
        if buf.len() != snapshot::STATE_SIZE || !self.obs_enabled || self.board.dsp.is_some() {
            return Err(RestoreError::Invalid);
        }

        let snap_main_flash =
            &buf[snapshot::MAIN_FLASH_OFFSET..snapshot::MAIN_FLASH_OFFSET + FLASH_SIZE];
        let snap_panel_flash =
            &buf[snapshot::PANEL_FLASH_OFFSET..snapshot::PANEL_FLASH_OFFSET + FLASH_SIZE];
        if snap_main_flash != &self.board.main_mcu.flash[..]
            || snap_panel_flash != &self.board.panel_mcu.flash[..]
        {
            return Err(RestoreError::ObsError);
        }

        let full_hash = hash_range(buf, 0, 0);
        let mut proven = self.obs_ckpt_hashes.contains(&full_hash);
        if !proven && self.obs_has_last_snap && !self.obs_stepped_since_snap {
            let nonram = hash_range(buf, snapshot::MAIN_RAM_OFFSET, RAM_SIZE);
            if nonram == self.obs_last_nonram_hash {
                proven = true;
            }
        }
        if !proven {
            return Err(RestoreError::ObsError);
        }

        if snapshot::decode_board(&mut self.board, buf).is_err() {
            return Err(RestoreError::Invalid);
        }

        self.obs_buf.events.clear();
        self.obs_buf.overflow = false;
        self.obs_buf.epoch = self.obs_buf.epoch.wrapping_add(1);
        self.obs_stepped_since_snap = false;
        self.has_executed = true;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bulk_ram_and_l2_reads_do_not_wrap_on_u32_overflow() {
        let mut sim = SimSession::new();
        sim.board_mut().main_mcu.ram[0] = 0x42;
        sim.board_mut().main_mcu.ram[1] = 0x43;
        sim.board_mut().panel_mcu.ram[0] = 0x99;

        assert_eq!(sim.read_main_ram_bytes(RAM_BASE, 2), vec![0x42, 0x43]);
        assert_eq!(sim.read_panel_ram_bytes(RAM_BASE, 1), vec![0x99]);
        // Must not wrap around u32::MAX back to 0.
        assert_eq!(sim.read_main_ram_bytes(u32::MAX - 1, 4), vec![0, 0, 0, 0]);
        assert_eq!(sim.read_panel_ram_bytes(u32::MAX - 1, 4), vec![0, 0, 0, 0]);
        assert_eq!(sim.read_dsp_l2_bytes(u32::MAX - 1, 4), vec![0, 0, 0, 0]);
    }

    #[test]
    fn dsp_rx_pcm_rejects_odd_sample_count_and_tx_drain_owned_works() {
        let mut sim = SimSession::new();
        assert!(!sim.set_dsp_audio_rx_pcm(&[1, 2, 3]));
        assert!(sim.set_dsp_audio_rx_pcm(&[10, -10, 20, -20]));
        assert!(sim.set_dsp_audio_rx_pcm(&[]));
        sim.set_dsp_audio_tx_capture(true);
        assert_eq!(sim.dsp_audio_tx_pcm_available_frames(), 0);
        assert_eq!(sim.drain_dsp_audio_tx_pcm(None), Vec::<i32>::new());
    }
}
