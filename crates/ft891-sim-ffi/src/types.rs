//! Flat C ABI `#[repr(C)]` struct layouts and constants for `libft891sim`.

// Explicit `_pad*` fields make C struct alignment padding explicit in the ABI layout.
#![allow(clippy::pub_underscore_fields)]

use core::ffi::c_int;

use ft891_sim_session::{
    DspCmd, DspRtStatus, DspSummary, DvsState, RxFilter, SessionObsEvent, SessionObsRule,
    SessionObsStatus, SimStatus,
};

/// Native observer ABI version (`FT891_SIM_OBS_ABI_VERSION`).
pub const FT891_SIM_OBS_ABI_VERSION: u32 = 1;
/// Maximum number of CPU observer watch rules (`FT891_SIM_OBS_MAX_RULES`).
pub const FT891_SIM_OBS_MAX_RULES: usize = 256;
/// Hard upper bound on buffered observer events (`FT891_SIM_OBS_HARD_MAX_EVENTS`).
pub const FT891_SIM_OBS_HARD_MAX_EVENTS: usize = 1_048_576;

/// Step return code: normal completion (`FT891_SIM_STEP_OK`).
pub const FT891_SIM_STEP_OK: c_int = 0;
/// Step return code: MCU fault or invalid handle (`FT891_SIM_STEP_FAULT`).
pub const FT891_SIM_STEP_FAULT: c_int = -1;
/// Step/restore return code: observer buffer overflow or provenance/policy error (`FT891_SIM_STEP_OBS_ERROR`).
pub const FT891_SIM_STEP_OBS_ERROR: c_int = -2;

/// Observer board identifier: MAIN H8SX/1653 (`FT891_SIM_OBS_BOARD_MAIN`).
pub const FT891_SIM_OBS_BOARD_MAIN: u8 = 1;
/// Observer board identifier: PANEL H8SX/1653 (`FT891_SIM_OBS_BOARD_PANEL`).
pub const FT891_SIM_OBS_BOARD_PANEL: u8 = 2;
/// Observer board identifier: Port F SPI FRAM (`FT891_SIM_OBS_BOARD_FRAM`).
pub const FT891_SIM_OBS_BOARD_FRAM: u8 = 3;

/// FRAM observer event kind: `WREN` (`FT891_SIM_OBS_FRAM_WREN`).
pub const FT891_SIM_OBS_FRAM_WREN: u8 = 101;
/// FRAM observer event kind: `WRDI` (`FT891_SIM_OBS_FRAM_WRDI`).
pub const FT891_SIM_OBS_FRAM_WRDI: u8 = 102;
/// FRAM observer event kind: `RDSR` (`FT891_SIM_OBS_FRAM_RDSR`).
pub const FT891_SIM_OBS_FRAM_RDSR: u8 = 103;
/// FRAM observer event kind: `WRSR` (`FT891_SIM_OBS_FRAM_WRSR`).
pub const FT891_SIM_OBS_FRAM_WRSR: u8 = 104;
/// FRAM observer event kind: `READ` (`FT891_SIM_OBS_FRAM_READ`).
pub const FT891_SIM_OBS_FRAM_READ: u8 = 105;
/// FRAM observer event kind: `WRITE` (`FT891_SIM_OBS_FRAM_WRITE`).
pub const FT891_SIM_OBS_FRAM_WRITE: u8 = 106;
/// FRAM observer event kind: unknown opcode (`FT891_SIM_OBS_FRAM_UNKNOWN_CMD`).
pub const FT891_SIM_OBS_FRAM_UNKNOWN_CMD: u8 = 107;
/// FRAM observer event kind: incomplete/ambiguous transaction (`FT891_SIM_OBS_FRAM_INCOMPLETE`).
pub const FT891_SIM_OBS_FRAM_INCOMPLETE: u8 = 108;

/// Dual-MCU telemetry snapshot (`#[repr(C)]` flat C ABI layout).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Ft891SimStatus {
    /// Simulated milliseconds since reset.
    pub sim_ms: u64,
    /// `MAIN` 24-bit program counter.
    pub main_pc: u32,
    /// `PANEL` 24-bit program counter.
    pub panel_pc: u32,
    /// `MAIN` last faulting instruction PC.
    pub main_fault_pc: u32,
    /// `PANEL` last faulting instruction PC.
    pub panel_fault_pc: u32,
    /// `MAIN` first 16-bit word of last faulting instruction.
    pub main_fault_word: u16,
    /// `PANEL` first 16-bit word of last faulting instruction.
    pub panel_fault_word: u16,
    /// `MAIN` CPU status (`H8sxStatus` numeric discriminant).
    pub main_status: u8,
    /// `PANEL` CPU status (`H8sxStatus` numeric discriminant).
    pub panel_status: u8,
    /// `PANEL` LED latch (`0xfffba6`).
    pub panel_leds: u8,
    /// Cached supply voltage in decivolts (`MAIN 0xff2449`).
    pub vdd_decivolts: u8,
    /// Cumulative byte writes to PANEL LCD framebuffer.
    pub lcd_write_count: u32,
    /// Cumulative FRAM SPI read byte count.
    pub fram_read_count: u32,
    /// Cumulative FRAM SPI committed write byte count.
    pub fram_write_count: u32,
    /// Cumulative bytes transmitted on `MAIN SCI5`.
    pub sci5_tx_total: u32,
    /// Cumulative bytes transmitted on `PANEL SCI4`.
    pub sci4_panel_tx_total: u32,
    /// Cumulative `MAIN` instructions executed.
    pub main_insns: u64,
    /// Cumulative `PANEL` instructions executed.
    pub panel_insns: u64,
    /// `MAIN` watchdog timer reload kicks.
    pub main_wdt_kicks: u32,
    /// `PANEL` watchdog timer reload kicks.
    pub panel_wdt_kicks: u32,
    /// Peak ms elapsed between `MAIN` WDT kicks while enabled.
    pub main_wdt_max_gap_ms: u32,
    /// Peak ms elapsed between `PANEL` WDT kicks while enabled.
    pub panel_wdt_max_gap_ms: u32,
    /// `MAIN` WDT overflow count.
    pub main_wdt_overflows: u32,
    /// `PANEL` WDT overflow count.
    pub panel_wdt_overflows: u32,
    /// Total completed 3-byte FC-50 commands received.
    pub fc50_cmd_count: u32,
    /// Nonzero if `MAIN` WDT `TME` bit is set.
    pub main_wdt_enabled: u8,
    /// Nonzero if `PANEL` WDT `TME` bit is set.
    pub panel_wdt_enabled: u8,
    /// Nonzero if virtual FC-50 tuner is attached.
    pub fc50_attached: u8,
    /// Nonzero if virtual FC-50 WAIT/tune is active.
    pub fc50_wait_active: u8,
    /// Decoded DDS key-beep / CW sidetone frequency in Hz (`0` when silent).
    pub sidetone_hz: u16,
    /// Nonzero if synthetic HF scope beacons are enabled.
    pub rf_scope_enabled: u8,
    /// Nonzero if FC-50 current frequency is matched.
    pub fc50_matched: u8,
    /// Nonzero if FC-50 relays are bypassed.
    pub fc50_bypassed: u8,
    /// Current effective FC-50 VSWR * 10 (`0` if passthrough).
    pub fc50_swr10: u8,
    /// Number of populated FC-50 memory buckets.
    pub fc50_mem_count: u8,
    /// Nonzero if virtual ATAS-120A antenna is attached.
    pub atas_attached: u8,
    /// ATAS motor direction (`0`=stop, `1`=up, `2`=down).
    pub atas_motor_dir: u8,
    /// Live ATAS VSWR * 10.
    pub atas_swr10: u8,
    /// Nonzero if ATAS overcurrent fault is asserted.
    pub atas_overcurrent: u8,
    /// Reserved alignment padding byte.
    pub _pad_tail: u8,
    /// Total completed FC-50 full relay tune cycles.
    pub fc50_tune_count: u32,
    /// Current ATAS whip extension in micrometers.
    pub atas_pos_um: i32,
    /// Ideal resonant ATAS extension for active TX frequency in micrometers.
    pub atas_target_um: i32,
    /// Total milliseconds ATAS motor has spent moving.
    pub atas_move_ms: u32,
}

/// Decoded DSP `02-05` summary (`#[repr(C)]` flat C ABI layout).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Ft891SimDspSummary {
    /// DSP major version (`0x02`).
    pub version_major: u8,
    /// DSP minor version (`0x05`).
    pub version_minor: u8,
    /// Nonzero once MAIN polls `0xf0`.
    pub link_ready: u8,
    /// Opcode `0x10` TX active flag.
    pub tx_active: u8,
    /// Opcode `0x31` RX demodulation mode.
    pub rx_mode: u8,
    /// Opcode `0x51` TX modulation mode.
    pub tx_mode: u8,
    /// Opcode `0x3c` AGC enable flag.
    pub agc_enable: u8,
    /// ABI-retained AGC mode field.
    pub agc_mode: u8,
    /// Opcodes `0x32..=0x38` width codes.
    pub width_code: [u16; 7],
    /// Opcode `0x41` RX IF shift.
    pub rx_if_shift: u16,
    /// Opcode `0x59` TX IF shift.
    pub tx_if_shift: u16,
    /// Opcode `0x42` CW pitch in 10 Hz units.
    pub cw_pitch_10hz: u16,
    /// Opcode `0x45` DNR level.
    pub dnr_level: u16,
    /// Opcode `0x46` auto-notch setting.
    pub auto_notch: u16,
    /// Opcode `0x3b` manual notch setting.
    pub manual_notch: u16,
    /// Opcode `0x4a` contour frequency.
    pub contour_freq: u16,
    /// Opcode `0x4b` contour level.
    pub contour_level: u16,
    /// Opcode `0x4c` contour width.
    pub contour_width: u16,
    /// Opcode `0x69` audio peak filter configuration.
    pub apf: u16,
    /// Opcode `0x71` noise blanker configuration.
    pub nb_cfg: u16,
    /// Opcode `0x72` noise blanker level.
    pub nb_level: u16,
    /// Opcode `0x56` TX speech processor level.
    pub tx_proc_level: u16,
    /// Total 3-byte DSP commands received.
    pub cmd_count: u32,
    /// Total 1-byte DSP polls answered.
    pub poll_count: u32,
}

/// Predicted RX IF filter status (`#[repr(C)]` flat C ABI layout).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Ft891SimRxFilter {
    /// Number of predicted RX IF filter coefficient rebuilds.
    pub rebuilds: u32,
    /// Active width source opcode (`0` if command stream has not established a width).
    pub width_op: u16,
    /// Active width code (`0` if `width_op == 0`).
    pub width_code: u16,
}

/// Virtual DVS `0x47` state (`#[repr(C)]` flat C ABI layout).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Ft891SimDvsState {
    /// Current DVS mode (`DSP_DVS_MODE_*` numeric discriminant).
    pub mode: u8,
    /// Active channel (`0..=4`, or `15` for erase-all).
    pub active_ch: u8,
    /// 5-bit empty channel mask (bit `ch` = 1 if empty).
    pub empty_mask: u8,
    /// Reserved alignment padding byte.
    pub _pad: u8,
    /// Elapsed ms in current/most recent DVS op.
    pub elapsed_ms: u32,
    /// Remaining ms in active DVS op.
    pub remaining_ms: u32,
    /// Monotonic DVS event sequence counter.
    pub event_seq: u32,
    /// Recorded durations in ms for channels `0..5`.
    pub duration_ms: [u32; 5],
}

/// Single logged DSP command entry (`#[repr(C)]` flat C ABI layout).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Ft891SimDspCmd {
    /// Command opcode byte.
    pub op: u8,
    /// Low argument byte.
    pub lo: u8,
    /// High argument byte.
    pub hi: u8,
    /// Reserved alignment padding byte.
    pub _pad: u8,
    /// 16-bit little-endian argument `(hi << 8) | lo`.
    pub arg: u16,
    /// Reserved trailing alignment padding.
    pub _pad2: u16,
}

/// Real C6746 DSP runtime, profiler, and DVS guard status (`#[repr(C)]` flat C ABI layout).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Ft891SimDspRtStatus {
    /// Nonzero if a real C6746 DSP board is attached.
    pub attached: u8,
    /// Nonzero while MAIN holds DSP in reset.
    pub in_reset: u8,
    /// C6746 CPU status code.
    pub cpu_status: u8,
    /// Nonzero once DSP firmware reaches `main`.
    pub reached_main: u8,
    /// Nonzero if native AOT/JIT acceleration is active.
    pub aot_active: u8,
    /// Nonzero if AOT/JIT hit cache.
    pub aot_cache_hit: u8,
    /// Nonzero if DVS NOR flash guard is enabled.
    pub dvs_flash_guard: u8,
    /// Nonzero if DVS NOR flash guard tripped.
    pub dvs_guard_trip: u8,
    /// Current C6746 program counter.
    pub pc: u32,
    /// Faulting PC.
    pub fault_pc: u32,
    /// Faulting address.
    pub fault_addr: u32,
    /// PC that tripped the DVS flash guard.
    pub dvs_guard_pc: u32,
    /// Address that tripped the DVS flash guard.
    pub dvs_guard_addr: u32,
    /// Reserved alignment padding.
    pub _pad0: u32,
    /// Total DSP cycles executed.
    pub total_cycles: u64,
    /// Active (non-idle) DSP cycles.
    pub active_cycles: u64,
    /// Idle DSP cycles.
    pub idle_cycles: u64,
    /// MEGPD sleep cycles.
    pub megpd_sleep_cycles: u64,
    /// Execute packets retired.
    pub packets_executed: u64,
    /// INT5 audio frames processed.
    pub int5_frames: u64,
    /// Audio frames published.
    pub audio_frames_published: u64,
    /// Audio frames consumed.
    pub audio_frames_consumed: u64,
    /// Audio frame overruns.
    pub audio_frame_overruns: u64,
    /// EMIFA write count.
    pub emifa_writes: u64,
    /// EMIFA SBL fault count.
    pub emifa_sbl_faults: u64,
    /// DSP UART RX byte count.
    pub uart_rx_count: u64,
    /// DSP UART TX byte count.
    pub uart_tx_count: u64,
    /// DSP SPI1 transfer count.
    pub spi1_transfers: u64,
    /// INT5 ISR invocation count.
    pub int5_count: u64,
    /// Minimum INT5 ISR cycles.
    pub int5_cycles_min: u64,
    /// Maximum INT5 ISR cycles.
    pub int5_cycles_max: u64,
    /// Sum of INT5 ISR cycles.
    pub int5_cycles_sum: u64,
    /// INT5 cycle-budget overruns.
    pub int5_overruns: u64,
    /// 4 ms frame count.
    pub frame4ms_count: u64,
    /// Minimum active cycles per 4 ms frame.
    pub frame4ms_active_min: u64,
    /// Maximum active cycles per 4 ms frame.
    pub frame4ms_active_max: u64,
    /// Sum of active cycles across 4 ms frames.
    pub frame4ms_active_sum: u64,
    /// 4 ms frame overruns.
    pub frame4ms_overruns: u64,
    /// Cycles with `GP1[0]` high.
    pub gp1_0_high_cycles: u64,
    /// Cycles with `GP1[1]` high.
    pub gp1_1_high_cycles: u64,
    /// TX audio blocks emitted.
    pub tx_audio_blocks: u64,
    /// Rolling TX audio checksum.
    pub tx_audio_checksum: u64,
}

/// Single CPU watch rule (`#[repr(C)]` flat C ABI layout).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Ft891SimObsRule {
    /// Inclusive 24-bit start address.
    pub lo: u32,
    /// Exclusive 24-bit end address.
    pub hi: u32,
    /// `OBS_WATCH_*` bitmask.
    pub flags: u32,
    /// Target board (`FT891_SIM_OBS_BOARD_MAIN` or `FT891_SIM_OBS_BOARD_PANEL`).
    pub board: u8,
    /// Reserved alignment padding bytes.
    pub _pad: [u8; 3],
}

/// Unified chronological CPU / FRAM observer event (`#[repr(C)]` flat C ABI layout).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Ft891SimObsEvent {
    /// 0-based monotonic sequence across all matched events.
    pub seq: u64,
    /// Simulated millisecond when the event occurred.
    pub sim_ms: u64,
    /// Total CPU instructions executed at the event.
    pub insn: u64,
    /// Foreground CPU instructions executed at the event.
    pub fg_insn: u64,
    /// Monotonic observer epoch (starts at `1`; incremented on reset and checkpoint restore).
    pub epoch: u32,
    /// Instruction-start PC (24-bit).
    pub pc: u32,
    /// Memory address, control target PC, or FRAM byte address.
    pub addr: u32,
    /// Data value, call return PC, `BRA/S` delay PC, IRQ vector, or FRAM byte.
    pub value: u32,
    /// Prior FRAM byte/SR (or `0` for CPU events).
    pub old_value: u32,
    /// FRAM SPI `/CS`-fall initiator PC (`0` for CPU events).
    pub initiator_pc: u32,
    /// FRAM SPI transaction ID (`0` for CPU events).
    pub tx_id: u32,
    /// `ER0..ER7` snapshot at control boundaries (`er[7]` populated on memory accesses).
    pub er: [u32; 8],
    /// Active IRQ/trap nesting depth.
    pub irq_depth: u16,
    /// Auxiliary field (trap vector, IRQ priority, syscall fd).
    pub aux: u16,
    /// Originating board (`MAIN`, `PANEL`, or `FRAM`).
    pub board: u8,
    /// Event kind (`ObsEventKind` or `FT891_SIM_OBS_FRAM_*`).
    pub kind: u8,
    /// Access width (`1`, `2`, `4` for memory/FRAM; `0` for control edges).
    pub width: u8,
    /// `CCR` at control boundary (`0` otherwise).
    pub ccr: u8,
    /// `EXR` at control boundary (`0` otherwise).
    pub exr: u8,
    /// `OBS_FLAG_*` or `FRAM_FLAG_*` bitmask.
    pub flags: u8,
    /// Reserved trailing padding bytes.
    pub _pad: [u8; 2],
}

/// Observer status telemetry (`#[repr(C)]` flat C ABI layout).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Ft891SimObsStatus {
    /// Observer ABI version (`FT891_SIM_OBS_ABI_VERSION`).
    pub version: u32,
    /// Current observer epoch.
    pub epoch: u32,
    /// Event buffer capacity.
    pub capacity: u64,
    /// Currently buffered unread events.
    pub buffered: u64,
    /// Total events written into the buffer.
    pub emitted: u64,
    /// Total matched events (including dropped events).
    pub total_matched: u64,
    /// Matched events dropped due to full buffer.
    pub dropped: u64,
    /// Nonzero while observer is enabled.
    pub enabled: u8,
    /// Nonzero if at least one event was dropped since enable/restore.
    pub overflow: u8,
    /// Nonzero if FRAM SPI observation is enabled.
    pub fram_enabled: u8,
    /// Reserved padding byte.
    pub _pad: u8,
}

impl From<SimStatus> for Ft891SimStatus {
    fn from(s: SimStatus) -> Self {
        Self {
            sim_ms: s.sim_ms,
            main_pc: s.main_pc,
            panel_pc: s.panel_pc,
            main_fault_pc: s.main_fault_pc,
            panel_fault_pc: s.panel_fault_pc,
            main_fault_word: s.main_fault_word,
            panel_fault_word: s.panel_fault_word,
            main_status: s.main_status,
            panel_status: s.panel_status,
            panel_leds: s.panel_leds,
            vdd_decivolts: s.vdd_decivolts,
            lcd_write_count: s.lcd_write_count,
            fram_read_count: s.fram_read_count,
            fram_write_count: s.fram_write_count,
            sci5_tx_total: s.sci5_tx_total,
            sci4_panel_tx_total: s.sci4_panel_tx_total,
            main_insns: s.main_insns,
            panel_insns: s.panel_insns,
            main_wdt_kicks: s.main_wdt_kicks,
            panel_wdt_kicks: s.panel_wdt_kicks,
            main_wdt_max_gap_ms: s.main_wdt_max_gap_ms,
            panel_wdt_max_gap_ms: s.panel_wdt_max_gap_ms,
            main_wdt_overflows: s.main_wdt_overflows,
            panel_wdt_overflows: s.panel_wdt_overflows,
            fc50_cmd_count: s.fc50_cmd_count,
            main_wdt_enabled: u8::from(s.main_wdt_enabled),
            panel_wdt_enabled: u8::from(s.panel_wdt_enabled),
            fc50_attached: u8::from(s.fc50_attached),
            fc50_wait_active: u8::from(s.fc50_wait_active),
            sidetone_hz: s.sidetone_hz,
            rf_scope_enabled: u8::from(s.rf_scope_enabled),
            fc50_matched: u8::from(s.fc50_matched),
            fc50_bypassed: u8::from(s.fc50_bypassed),
            fc50_swr10: s.fc50_swr10,
            fc50_mem_count: s.fc50_mem_count,
            atas_attached: u8::from(s.atas_attached),
            atas_motor_dir: s.atas_motor_dir,
            atas_swr10: s.atas_swr10,
            atas_overcurrent: u8::from(s.atas_overcurrent),
            _pad_tail: 0,
            fc50_tune_count: s.fc50_tune_count,
            atas_pos_um: s.atas_pos_um,
            atas_target_um: s.atas_target_um,
            atas_move_ms: s.atas_move_ms,
        }
    }
}

impl From<DspSummary> for Ft891SimDspSummary {
    fn from(s: DspSummary) -> Self {
        Self {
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
        }
    }
}

impl From<RxFilter> for Ft891SimRxFilter {
    fn from(f: RxFilter) -> Self {
        Self {
            rebuilds: f.rebuilds,
            width_op: f.width_op,
            width_code: f.width_code,
        }
    }
}

impl From<DvsState> for Ft891SimDvsState {
    fn from(st: DvsState) -> Self {
        Self {
            mode: st.mode,
            active_ch: st.active_ch,
            empty_mask: st.empty_mask,
            _pad: 0,
            elapsed_ms: st.elapsed_ms,
            remaining_ms: st.remaining_ms,
            event_seq: st.event_seq,
            duration_ms: st.duration_ms,
        }
    }
}

impl From<DspCmd> for Ft891SimDspCmd {
    fn from(c: DspCmd) -> Self {
        Self {
            op: c.op,
            lo: c.lo,
            hi: c.hi,
            _pad: 0,
            arg: c.arg,
            _pad2: 0,
        }
    }
}

impl From<DspRtStatus> for Ft891SimDspRtStatus {
    fn from(r: DspRtStatus) -> Self {
        Self {
            attached: u8::from(r.attached),
            in_reset: u8::from(r.in_reset),
            cpu_status: r.cpu_status,
            reached_main: u8::from(r.reached_main),
            aot_active: u8::from(r.aot_active),
            aot_cache_hit: u8::from(r.aot_cache_hit),
            dvs_flash_guard: u8::from(r.dvs_flash_guard),
            dvs_guard_trip: r.dvs_guard_trip,
            pc: r.pc,
            fault_pc: r.fault_pc,
            fault_addr: r.fault_addr,
            dvs_guard_pc: r.dvs_guard_pc,
            dvs_guard_addr: r.dvs_guard_addr,
            _pad0: 0,
            total_cycles: r.total_cycles,
            active_cycles: r.active_cycles,
            idle_cycles: r.idle_cycles,
            megpd_sleep_cycles: r.megpd_sleep_cycles,
            packets_executed: r.packets_executed,
            int5_frames: r.int5_frames,
            audio_frames_published: r.audio_frames_published,
            audio_frames_consumed: r.audio_frames_consumed,
            audio_frame_overruns: r.audio_frame_overruns,
            emifa_writes: r.emifa_writes,
            emifa_sbl_faults: r.emifa_sbl_faults,
            uart_rx_count: r.uart_rx_count,
            uart_tx_count: r.uart_tx_count,
            spi1_transfers: r.spi1_transfers,
            int5_count: r.int5_count,
            int5_cycles_min: r.int5_cycles_min,
            int5_cycles_max: r.int5_cycles_max,
            int5_cycles_sum: r.int5_cycles_sum,
            int5_overruns: r.int5_overruns,
            frame4ms_count: r.frame4ms_count,
            frame4ms_active_min: r.frame4ms_active_min,
            frame4ms_active_max: r.frame4ms_active_max,
            frame4ms_active_sum: r.frame4ms_active_sum,
            frame4ms_overruns: r.frame4ms_overruns,
            gp1_0_high_cycles: r.gp1_0_high_cycles,
            gp1_1_high_cycles: r.gp1_1_high_cycles,
            tx_audio_blocks: r.tx_audio_blocks,
            tx_audio_checksum: r.tx_audio_checksum,
        }
    }
}

impl From<Ft891SimObsRule> for SessionObsRule {
    fn from(r: Ft891SimObsRule) -> Self {
        Self {
            lo: r.lo,
            hi: r.hi,
            flags: r.flags,
            board: r.board,
        }
    }
}

impl From<SessionObsEvent> for Ft891SimObsEvent {
    fn from(e: SessionObsEvent) -> Self {
        Self {
            seq: e.seq,
            sim_ms: e.sim_ms,
            insn: e.insn,
            fg_insn: e.fg_insn,
            epoch: e.epoch,
            pc: e.pc,
            addr: e.addr,
            value: e.value,
            old_value: e.old_value,
            initiator_pc: e.initiator_pc,
            tx_id: e.tx_id,
            er: e.er,
            irq_depth: e.irq_depth,
            aux: e.aux,
            board: e.board,
            kind: e.kind,
            width: e.width,
            ccr: e.ccr,
            exr: e.exr,
            flags: e.flags,
            _pad: [0; 2],
        }
    }
}

impl From<SessionObsStatus> for Ft891SimObsStatus {
    fn from(s: SessionObsStatus) -> Self {
        Self {
            version: s.version,
            epoch: s.epoch,
            capacity: s.capacity,
            buffered: s.buffered,
            emitted: s.emitted,
            total_matched: s.total_matched,
            dropped: s.dropped,
            enabled: u8::from(s.enabled),
            overflow: u8::from(s.overflow),
            fram_enabled: u8::from(s.fram_enabled),
            _pad: 0,
        }
    }
}
