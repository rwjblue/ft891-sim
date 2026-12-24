//! Session telemetry, configuration, and observer types shared across native frontends.

pub use ft891_sim_core::board::{FLASH_SIZE, LCD_FB_SIZE, RAM_BASE, RAM_SIZE};
pub use ft891_sim_core::dsp_board::{DSP_L2_BASE, DSP_L2_SIZE};
pub use ft891_sim_core::dsp_mock::DSP_LOG_SIZE;
pub use ft891_sim_core::fram::{
    FRAM_FLAG_AMBIGUOUS, FRAM_FLAG_BP_BLOCKED, FRAM_FLAG_COMMITTED, FRAM_FLAG_IN_IRQ,
    FRAM_FLAG_PARTIAL, FRAM_FLAG_WEL_SET, FRAM_FLAG_WP_HIGH, FRAM_SIZE,
};
pub use ft891_sim_core::h8sx::{
    OBS_FLAG_DELAY_SLOT, OBS_FLAG_HAS_REGS, OBS_WATCH_CONTROL, OBS_WATCH_CONTROL_ALL,
    OBS_WATCH_DEST, OBS_WATCH_EXC, OBS_WATCH_ORIGIN, OBS_WATCH_READ, OBS_WATCH_VECTOR,
    OBS_WATCH_WRITE,
};

/// Native observer ABI version (`FT891_SIM_OBS_ABI_VERSION`).
pub const OBS_ABI_VERSION: u32 = 1;
/// Maximum number of CPU observer watch rules (`FT891_SIM_OBS_MAX_RULES`).
pub const OBS_MAX_RULES: usize = 256;
/// Hard upper bound on buffered observer events (`FT891_SIM_OBS_HARD_MAX_EVENTS`).
pub const OBS_HARD_MAX_EVENTS: usize = 1_048_576;

/// Observer board identifier: MAIN H8SX/1653.
pub const OBS_BOARD_MAIN: u8 = 1;
/// Observer board identifier: PANEL H8SX/1653.
pub const OBS_BOARD_PANEL: u8 = 2;
/// Observer board identifier: Port F SPI FRAM.
pub const OBS_BOARD_FRAM: u8 = 3;

/// FRAM observer event kind: `WREN`.
pub const OBS_FRAM_WREN: u8 = 101;
/// FRAM observer event kind: `WRDI`.
pub const OBS_FRAM_WRDI: u8 = 102;
/// FRAM observer event kind: `RDSR`.
pub const OBS_FRAM_RDSR: u8 = 103;
/// FRAM observer event kind: `WRSR`.
pub const OBS_FRAM_WRSR: u8 = 104;
/// FRAM observer event kind: `READ`.
pub const OBS_FRAM_READ: u8 = 105;
/// FRAM observer event kind: `WRITE`.
pub const OBS_FRAM_WRITE: u8 = 106;
/// FRAM observer event kind: unknown opcode.
pub const OBS_FRAM_UNKNOWN_CMD: u8 = 107;
/// FRAM observer event kind: incomplete/ambiguous transaction.
pub const OBS_FRAM_INCOMPLETE: u8 = 108;

/// Outcome of advancing a [`crate::SimSession`] with [`crate::SimSession::step_ms`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepOutcome {
    /// Simulation stepped cleanly without fault or observer overflow.
    Ok,
    /// An emulated MCU faulted or a configured DSP overrun guard tripped.
    Fault,
    /// Observer event buffer overflowed during the step.
    ObsError,
}

/// Error returned when restoring a snapshot or observed checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RestoreError {
    /// Invalid snapshot size, corrupt header/fields, observer disabled, or DSP attached.
    Invalid,
    /// Observer policy violation (plain restore while observing, flash mismatch, or missing provenance).
    ObsError,
}

/// Tri-MCU C6746 DSP runtime configuration options.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DspOptions {
    /// Enable Cranelift native JIT/AOT acceleration for the C6746 DSP when supported.
    pub enable_aot: bool,
    /// Allow writes to DVS NOR flash (`0x6018_0000..0x6040_0000`) and enable CFI emulation.
    pub allow_dvs_flash: bool,
    /// Treat DSP audio frame, INT5, or 4 ms budget overruns as step faults.
    pub fail_on_overrun: bool,
}

impl Default for DspOptions {
    fn default() -> Self {
        Self {
            enable_aot: true,
            allow_dvs_flash: false,
            fail_on_overrun: false,
        }
    }
}

/// Dual-MCU telemetry snapshot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct SimStatus {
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
    /// `MAIN` CPU status (`enum h8sx_status`).
    pub main_status: u8,
    /// `PANEL` CPU status (`enum h8sx_status`).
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
    /// Whether `MAIN` WDT `TME` bit is set.
    pub main_wdt_enabled: bool,
    /// Whether `PANEL` WDT `TME` bit is set.
    pub panel_wdt_enabled: bool,
    /// Whether virtual FC-50 tuner is attached.
    pub fc50_attached: bool,
    /// Whether virtual FC-50 WAIT/tune is active.
    pub fc50_wait_active: bool,
    /// Decoded DDS key-beep / CW sidetone frequency in Hz (`0` when silent).
    pub sidetone_hz: u16,
    /// Whether synthetic HF scope beacons are enabled.
    pub rf_scope_enabled: bool,
    /// Whether FC-50 current frequency is matched.
    pub fc50_matched: bool,
    /// Whether FC-50 relays are bypassed.
    pub fc50_bypassed: bool,
    /// Current effective FC-50 VSWR * 10 (`0` if passthrough).
    pub fc50_swr10: u8,
    /// Number of populated FC-50 memory buckets.
    pub fc50_mem_count: u8,
    /// Whether virtual ATAS-120A antenna is attached.
    pub atas_attached: bool,
    /// ATAS motor direction (`0`=stop, `1`=up, `2`=down).
    pub atas_motor_dir: u8,
    /// Live ATAS VSWR * 10.
    pub atas_swr10: u8,
    /// Whether ATAS overcurrent fault is asserted.
    pub atas_overcurrent: bool,
    /// Total completed FC-50 full relay tune cycles.
    pub fc50_tune_count: u32,
    /// Current ATAS whip extension in micrometers.
    pub atas_pos_um: i32,
    /// Ideal resonant ATAS extension for active TX frequency in micrometers.
    pub atas_target_um: i32,
    /// Total milliseconds ATAS motor has spent moving.
    pub atas_move_ms: u32,
}

/// Decoded virtual DSP `02-05` summary registers and counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DspSummary {
    /// DSP major version (`0x02`).
    pub version_major: u8,
    /// DSP minor version (`0x05`).
    pub version_minor: u8,
    /// `true` once MAIN polls `0xf0`.
    pub link_ready: bool,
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

/// Predicted RX IF filter status.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RxFilter {
    /// Number of predicted RX IF filter coefficient rebuilds.
    pub rebuilds: u32,
    /// Active width source opcode (`0` if command stream has not established a width).
    pub width_op: u16,
    /// Active width code (`0` if `width_op == 0`).
    pub width_code: u16,
}

/// Virtual DVS `0x47` state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DvsState {
    /// Current DVS mode (`FT891_DSP_DVS_MODE_*`).
    pub mode: u8,
    /// Active channel (`0..=4`, or `15` for erase-all).
    pub active_ch: u8,
    /// 5-bit empty channel mask (bit `ch` = 1 if empty).
    pub empty_mask: u8,
    /// Elapsed ms in current/most recent DVS op.
    pub elapsed_ms: u32,
    /// Remaining ms in active DVS op.
    pub remaining_ms: u32,
    /// Monotonic DVS event sequence counter.
    pub event_seq: u32,
    /// Recorded durations in ms for channels `0..5`.
    pub duration_ms: [u32; 5],
}

/// Single logged DSP command entry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DspCmd {
    /// Command opcode byte.
    pub op: u8,
    /// Low argument byte.
    pub lo: u8,
    /// High argument byte.
    pub hi: u8,
    /// 16-bit little-endian argument `(hi << 8) | lo`.
    pub arg: u16,
}

/// Real C6746 DSP runtime, profiler, and DVS guard status.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct DspRtStatus {
    /// Whether a real C6746 DSP board is attached.
    pub attached: bool,
    /// Whether MAIN holds DSP in reset.
    pub in_reset: bool,
    /// C6746 CPU status code.
    pub cpu_status: u8,
    /// Whether DSP firmware has reached `main`.
    pub reached_main: bool,
    /// Whether native AOT/JIT acceleration is active.
    pub aot_active: bool,
    /// Whether AOT/JIT hit cache.
    pub aot_cache_hit: bool,
    /// Whether DVS NOR flash guard is enabled.
    pub dvs_flash_guard: bool,
    /// DVS NOR flash guard trip reason (`0` = none).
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

/// Single CPU watch rule for [`crate::SimSession::observer_enable`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SessionObsRule {
    /// Inclusive 24-bit start address.
    pub lo: u32,
    /// Exclusive 24-bit end address.
    pub hi: u32,
    /// `OBS_WATCH_*` bitmask.
    pub flags: u32,
    /// Target board (`OBS_BOARD_MAIN` or `OBS_BOARD_PANEL`).
    pub board: u8,
}

/// Unified chronological CPU / FRAM observer event.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SessionObsEvent {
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
    /// Originating board (`OBS_BOARD_MAIN`, `OBS_BOARD_PANEL`, or `OBS_BOARD_FRAM`).
    pub board: u8,
    /// Event kind (`ObsEventKind` or `OBS_FRAM_*`).
    pub kind: u8,
    /// Access width (`1`, `2`, `4` for memory/FRAM; `0` for control edges).
    pub width: u8,
    /// `CCR` at control boundary (`0` otherwise).
    pub ccr: u8,
    /// `EXR` at control boundary (`0` otherwise).
    pub exr: u8,
    /// `OBS_FLAG_*` or `FRAM_FLAG_*` bitmask.
    pub flags: u8,
}

/// Observer status telemetry snapshot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SessionObsStatus {
    /// Observer ABI version (`OBS_ABI_VERSION`).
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
    /// Whether observer is enabled.
    pub enabled: bool,
    /// Whether at least one event was dropped since enable/restore.
    pub overflow: bool,
    /// Whether FRAM SPI observation is enabled.
    pub fram_enabled: bool,
}
