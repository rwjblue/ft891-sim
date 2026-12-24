//! Virtual DSP `02-05` control-plane responder on MAIN `SCI2`.
//!
//! Logs and ACKs three-byte `[op, lo, hi]` commands, applies the DSP `02-05`
//! write mask, predicts RX IF filter width rebuilds, models the always-on DVS
//! `0x47` state machine, and answers one-byte polls.
//!
//! Clean-room `#![no_std]` implementation of the virtual DSP control plane.

/// Capacity of the mock DSP SCI2 transmit queue in bytes.
pub const DSP_TX_QUEUE_SIZE: usize = 64;
/// Number of entries retained in the circular command log.
pub const DSP_LOG_SIZE: usize = 64;
/// Number of virtual DVS voice memory channels (`CH1..CH5`, indexed `0..5`).
pub const DSP_DVS_CHANNELS: usize = 5;
/// Maximum DVS recording length in milliseconds (20 seconds).
pub const DSP_DVS_MAX_RECORD_MS: u32 = 20_000;
/// Default DVS erase completion delay in milliseconds.
pub const DSP_DVS_DEFAULT_ERASE_DELAY_MS: u32 = 40;
/// Default DVS error completion delay in milliseconds.
pub const DSP_DVS_DEFAULT_ERROR_DELAY_MS: u32 = 10;
/// Default populated duration for DVS channel 0 (`CH1`) in milliseconds.
pub const DSP_DVS_DEFAULT_CH0_MS: u32 = 5_476;
/// Default populated duration for DVS channel 1 (`CH2`) in milliseconds.
pub const DSP_DVS_DEFAULT_CH1_MS: u32 = 3_881;

/// DVS mode constant: idle.
pub const DSP_DVS_MODE_IDLE: u8 = 0;
/// DVS mode constant: erasing one or all channels.
pub const DSP_DVS_MODE_ERASING: u8 = 1;
/// DVS mode constant: recording into an empty channel.
pub const DSP_DVS_MODE_RECORDING: u8 = 2;
/// DVS mode constant: playing back a populated channel.
pub const DSP_DVS_MODE_PLAYING: u8 = 3;
/// DVS mode constant: pending error completion notification.
pub const DSP_DVS_MODE_ERROR: u8 = 4;

/// Operating mode of the virtual DVS `0x47` state machine.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
#[repr(u8)]
pub enum DvsMode {
    /// No DVS timer active.
    #[default]
    Idle = DSP_DVS_MODE_IDLE,
    /// Erasing one channel or all channels.
    Erasing = DSP_DVS_MODE_ERASING,
    /// Recording audio into an erased channel.
    Recording = DSP_DVS_MODE_RECORDING,
    /// Playing back a populated channel.
    Playing = DSP_DVS_MODE_PLAYING,
    /// Reporting a play-on-empty or record-on-populated error.
    Error = DSP_DVS_MODE_ERROR,
}

impl DvsMode {
    /// Return the numeric wire representation matching the `DSP_DVS_MODE_*` constants.
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Reconstruct a [`DvsMode`] from its numeric wire representation.
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            DSP_DVS_MODE_IDLE => Some(Self::Idle),
            DSP_DVS_MODE_ERASING => Some(Self::Erasing),
            DSP_DVS_MODE_RECORDING => Some(Self::Recording),
            DSP_DVS_MODE_PLAYING => Some(Self::Playing),
            DSP_DVS_MODE_ERROR => Some(Self::Error),
            _ => None,
        }
    }
}

/// Complete internal framing, TX queue, command log, RX filter tracker, and DVS
/// timer state of [`DspMock`] (excluding `pub state: DspState`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DspMockRawState {
    /// Partial 3-byte incoming command buffer.
    pub rx_buf: [u8; 3],
    /// Current byte index into `rx_buf` (`0..=2`).
    pub rx_pos: u8,
    /// Outgoing `SCI2` TX ring buffer.
    pub tx_q: [u8; DSP_TX_QUEUE_SIZE],
    /// TX ring read index.
    pub tx_head: u8,
    /// TX ring write index.
    pub tx_tail: u8,
    /// Number of bytes queued in `tx_q`.
    pub tx_count: u8,
    /// Circular 64-entry command log.
    pub log: [DspCmdEntry; DSP_LOG_SIZE],
    /// Next write index into `log`.
    pub log_head: u32,
    /// Total commands logged.
    pub log_total: u32,
    /// Bitmask of width opcodes (`0x32..=0x38`) seen since reset.
    pub width_seen: u8,
    /// Whether RX mode (`0x31`) has been written since reset.
    pub mode_seen: bool,
    /// Last predicted filter mode.
    pub filter_mode: u8,
    /// Active predicted filter width source opcode (`0` if unset).
    pub filter_op: u8,
    /// Active predicted filter width code.
    pub filter_code: u16,
    /// Cumulative predicted RX filter rebuilds.
    pub filter_rebuilds: u32,
    /// DVS empty-channel bitmask.
    pub dvs_empty_mask: u8,
    /// Whether a DVS timer is actively running.
    pub dvs_active: bool,
    /// Current DVS operating mode.
    pub dvs_mode: DvsMode,
    /// Active DVS channel (`0..5`, or `0x0f` for erase-all).
    pub dvs_active_ch: u8,
    /// Completion status byte queued when the active DVS timer expires.
    pub dvs_active_status: u8,
    /// Whether an asynchronous `[0xc7, status]` DVS completion is pending emit.
    pub dvs_pending_valid: bool,
    /// Pending asynchronous DVS status byte.
    pub dvs_pending_status: u8,
    /// Per-channel DVS playback durations in ms.
    pub dvs_duration_ms: [u32; DSP_DVS_CHANNELS],
    /// Custom DVS erase delay override (`0` = default).
    pub dvs_erase_delay_ms: u32,
    /// Custom DVS error delay override (`0` = default).
    pub dvs_error_delay_ms: u32,
    /// Elapsed milliseconds in current/most recent DVS op.
    pub dvs_elapsed_ms: u32,
    /// Remaining milliseconds in current DVS op.
    pub dvs_remaining_ms: u32,
    /// Monotonic DVS event sequence counter.
    pub dvs_event_seq: u32,
}

/// Snapshot of the virtual DVS voice memory state.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct DvsState {
    /// Current DVS operating mode.
    pub mode: DvsMode,
    /// Active DVS channel (`0..5`, or `0x0f` for erase-all).
    pub active_ch: u8,
    /// Bitmask of empty slots (`bit ch` = channel `ch` is empty).
    pub empty_mask: u8,
    /// Elapsed milliseconds in the current or most recent DVS operation.
    pub elapsed_ms: u32,
    /// Remaining milliseconds until the current DVS operation completes.
    pub remaining_ms: u32,
    /// Monotonic counter incremented on every DVS operation start, stop, or completion.
    pub event_seq: u32,
    /// Recorded playback durations for each of the 5 channels in milliseconds.
    pub duration_ms: [u32; DSP_DVS_CHANNELS],
}

/// One logged 3-byte `[op, lo, hi]` DSP command frame.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct DspCmdEntry {
    /// Command opcode byte.
    pub op: u8,
    /// Low payload byte.
    pub lo: u8,
    /// High payload byte.
    pub hi: u8,
    /// Little-endian 16-bit argument `(hi << 8) | lo`.
    pub arg: u16,
}

/// Decoded DSP `02-05` register bank, virtual sensor inputs, and telemetry counters.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DspState {
    /// Major version returned on `0xf0` poll (default `0x02` for DSP `02-05`).
    pub version_major: u8,
    /// Minor version returned on `0xf0` poll (default `0x05` for DSP `02-05`).
    pub version_minor: u8,
    /// Set to `true` once MAIN polls `0xf0`.
    pub link_ready: bool,
    /// Opcode `0x10`: `0` = RX, nonzero = TX.
    pub tx_active: u8,

    /// Opcode `0x31`: active RX demodulation mode (low byte).
    pub rx_mode: u8,
    /// Opcode `0x51`: active TX modulation mode (low byte).
    pub tx_mode: u8,
    /// Opcode `0x3c`: AGC enable flag (low byte).
    pub agc_enable: u8,
    /// ABI-retained AGC mode field; DSP `02-05` ignores writes to `0x3f`.
    pub agc_mode: u8,

    /// Opcode `0x40`: AGC delay.
    pub agc_delay: u16,
    /// Opcode `0x3d`: AGC attenuation.
    pub agc_atten: u16,
    /// Opcode `0x3e`: band gain.
    pub band_gain: u16,
    /// Opcodes `0x32..=0x38`: width codes for LSB, USB, CW, RTTY, DATA, AM, FM.
    pub width_code: [u16; 7],

    /// Opcode `0x3b`: manual notch setting.
    pub manual_notch: u16,
    /// Opcode `0x41`: RX IF shift (signed 10 Hz units).
    pub rx_if_shift: u16,
    /// Opcode `0x59`: TX IF shift.
    pub tx_if_shift: u16,
    /// Opcode `0x42`: CW pitch in 10 Hz units (`30..=105` => 300..1050 Hz).
    pub cw_pitch_10hz: u16,

    /// Opcode `0x45`: DNR level (`0..=15`).
    pub dnr_level: u16,
    /// Opcode `0x46`: auto-notch enable (`0`/`1`).
    pub auto_notch: u16,
    /// Opcode `0x4a`: contour center frequency.
    pub contour_freq: u16,
    /// Opcode `0x4b`: contour level.
    pub contour_level: u16,
    /// Opcode `0x4c`: contour width.
    pub contour_width: u16,

    /// Opcode `0x55`: TX passband setting.
    pub tx_passband: u16,
    /// Opcode `0x56`: TX speech processor level.
    pub tx_proc_level: u16,
    /// Opcode `0x5a`: CW wave shape.
    pub cw_wave_shape: u16,
    /// Opcode `0x5b`: TX tone.
    pub tx_tone: u16,
    /// Opcodes `0x5c..=0x64`: 9-word TX equalizer table.
    pub tx_eq: [u16; 9],

    /// Opcode `0x65`: RX high-cut frequency.
    pub rx_hcut_freq: u16,
    /// Opcode `0x66`: RX high-cut slope.
    pub rx_hcut_slope: u16,
    /// Opcode `0x67`: RX low-cut frequency.
    pub rx_lcut_freq: u16,
    /// Opcode `0x68`: RX low-cut slope.
    pub rx_lcut_slope: u16,

    /// Opcode `0x69`: audio peak filter (APF) configuration.
    pub apf: u16,
    /// Opcode `0x70`: scope gain.
    pub scope_gain: u16,
    /// Opcode `0x71`: noise blanker configuration.
    pub nb_cfg: u16,
    /// Opcode `0x72`: noise blanker level.
    pub nb_level: u16,

    /// Last accepted command words indexed by opcode; ignored writes appear only in the log.
    pub regs: [u16; 128],

    /// Virtual S-meter reading returned as byte 0 of `0xa1` poll (`0..=255`).
    pub smeter_raw: u8,
    /// Virtual TX speech-processor meter returned as byte 0 of `0xa5` poll (`0..=255`).
    pub tx_comp_raw: u8,
    /// Virtual zero-beat status returned on `0xa2` poll (also writable via `0x22`).
    pub zerobeat_status: u16,

    /// Total complete 3-byte commands received (including ignored writes).
    pub cmd_count: u32,
    /// Total 1-byte polls answered.
    pub poll_count: u32,
}

impl DspState {
    const fn zeroed() -> Self {
        Self {
            version_major: 0,
            version_minor: 0,
            link_ready: false,
            tx_active: 0,
            rx_mode: 0,
            tx_mode: 0,
            agc_enable: 0,
            agc_mode: 0,
            agc_delay: 0,
            agc_atten: 0,
            band_gain: 0,
            width_code: [0; 7],
            manual_notch: 0,
            rx_if_shift: 0,
            tx_if_shift: 0,
            cw_pitch_10hz: 0,
            dnr_level: 0,
            auto_notch: 0,
            contour_freq: 0,
            contour_level: 0,
            contour_width: 0,
            tx_passband: 0,
            tx_proc_level: 0,
            cw_wave_shape: 0,
            tx_tone: 0,
            tx_eq: [0; 9],
            rx_hcut_freq: 0,
            rx_hcut_slope: 0,
            rx_lcut_freq: 0,
            rx_lcut_slope: 0,
            apf: 0,
            scope_gain: 0,
            nb_cfg: 0,
            nb_level: 0,
            regs: [0; 128],
            smeter_raw: 0,
            tx_comp_raw: 0,
            zerobeat_status: 0,
            cmd_count: 0,
            poll_count: 0,
        }
    }
}

impl Default for DspState {
    fn default() -> Self {
        Self {
            version_major: 0x02,
            version_minor: 0x05,
            link_ready: false,
            tx_active: 0,
            rx_mode: 0,
            tx_mode: 0,
            agc_enable: 0,
            agc_mode: 0,
            agc_delay: 0,
            agc_atten: 0,
            band_gain: 0,
            width_code: [0; 7],
            manual_notch: 0,
            rx_if_shift: 0,
            tx_if_shift: 0,
            cw_pitch_10hz: 0,
            dnr_level: 0,
            auto_notch: 0,
            contour_freq: 0,
            contour_level: 0,
            contour_width: 0,
            tx_passband: 0,
            tx_proc_level: 0,
            cw_wave_shape: 0,
            tx_tone: 0,
            tx_eq: [0; 9],
            rx_hcut_freq: 0,
            rx_hcut_slope: 0,
            rx_lcut_freq: 0,
            rx_lcut_slope: 0,
            apf: 0,
            scope_gain: 0,
            nb_cfg: 0,
            nb_level: 0,
            regs: [0; 128],
            smeter_raw: 0x20, // quiet S3-ish idle noise floor
            tx_comp_raw: 0x00,
            zerobeat_status: 0x0000,
            cmd_count: 0,
            poll_count: 0,
        }
    }
}

#[derive(Clone, Debug)]
struct DvsRuntime {
    empty_mask: u8,
    active: bool,
    mode: DvsMode,
    active_ch: u8,
    active_status: u8,
    pending_valid: bool,
    pending_status: u8,
    duration_ms: [u32; DSP_DVS_CHANNELS],
    erase_delay_ms: u32,
    error_delay_ms: u32,
    elapsed_ms: u32,
    remaining_ms: u32,
    event_seq: u32,
}

impl DvsRuntime {
    const fn zeroed() -> Self {
        Self {
            empty_mask: 0,
            active: false,
            mode: DvsMode::Idle,
            active_ch: 0,
            active_status: 0,
            pending_valid: false,
            pending_status: 0,
            duration_ms: [0; DSP_DVS_CHANNELS],
            erase_delay_ms: 0,
            error_delay_ms: 0,
            elapsed_ms: 0,
            remaining_ms: 0,
            event_seq: 0,
        }
    }
}

impl Default for DvsRuntime {
    fn default() -> Self {
        Self {
            // CH1 and CH2 start populated; CH3..CH5 start empty.
            empty_mask: 0x1c,
            active: false,
            mode: DvsMode::Idle,
            active_ch: 0,
            active_status: 0,
            pending_valid: false,
            pending_status: 0,
            duration_ms: [DSP_DVS_DEFAULT_CH0_MS, DSP_DVS_DEFAULT_CH1_MS, 0, 0, 0],
            erase_delay_ms: 0,
            error_delay_ms: 0,
            elapsed_ms: 0,
            remaining_ms: 0,
            event_seq: 0,
        }
    }
}

/// Virtual DSP `02-05` responder attached to MAIN `SCI2`.
#[derive(Clone, Debug)]
pub struct DspMock {
    /// Decoded DSP registers, sensor inputs, and command/poll counters.
    pub state: DspState,
    rx_buf: [u8; 3],
    rx_pos: u8,
    tx_q: [u8; DSP_TX_QUEUE_SIZE],
    tx_head: u8,
    tx_tail: u8,
    tx_count: u8,
    log: [DspCmdEntry; DSP_LOG_SIZE],
    log_head: u32,
    log_total: u32,

    // RX IF decision model. No stock defaults inferred from zeroed registers.
    width_seen: u8,
    mode_seen: bool,
    rx_if_shift_seen: bool,
    tx_if_shift_seen: bool,
    filter_mode: u8,
    filter_op: u8,
    filter_code: u16,
    filter_rebuilds: u32,

    // Always-on virtual DVS 0x47 erase/record/playback model.
    dvs: DvsRuntime,
}

impl Default for DspMock {
    fn default() -> Self {
        Self::new()
    }
}

impl DspMock {
    /// Returns a zeroed [`DspMock`] suitable for `.bss` static storage in WASM.
    pub const fn new_zeroed() -> Self {
        Self {
            state: DspState::zeroed(),
            rx_buf: [0; 3],
            rx_pos: 0,
            tx_q: [0; DSP_TX_QUEUE_SIZE],
            tx_head: 0,
            tx_tail: 0,
            tx_count: 0,
            log: [DspCmdEntry {
                op: 0,
                lo: 0,
                hi: 0,
                arg: 0,
            }; DSP_LOG_SIZE],
            log_head: 0,
            log_total: 0,
            width_seen: 0,
            mode_seen: false,
            rx_if_shift_seen: false,
            tx_if_shift_seen: false,
            filter_mode: 0,
            filter_op: 0,
            filter_code: 0,
            filter_rebuilds: 0,
            dvs: DvsRuntime::zeroed(),
        }
    }

    /// Create a fresh virtual DSP `02-05` responder with default S-meter floor and
    /// `CH1`/`CH2` populated in virtual DVS memory.
    pub fn new() -> Self {
        Self {
            state: DspState::default(),
            rx_buf: [0; 3],
            rx_pos: 0,
            tx_q: [0; DSP_TX_QUEUE_SIZE],
            tx_head: 0,
            tx_tail: 0,
            tx_count: 0,
            log: [DspCmdEntry::default(); DSP_LOG_SIZE],
            log_head: 0,
            log_total: 0,
            width_seen: 0,
            mode_seen: false,
            rx_if_shift_seen: false,
            tx_if_shift_seen: false,
            filter_mode: 0,
            filter_op: 0,
            filter_code: 0,
            filter_rebuilds: 0,
            dvs: DvsRuntime::default(),
        }
    }

    /// Reset runtime link, register, queue, and filter state while preserving configured
    /// DVS slot durations, empty mask, custom delays, and event sequence counter.
    pub fn reset_runtime(&mut self) {
        let empty_mask = self.dvs.empty_mask;
        let erase_delay_ms = self.dvs.erase_delay_ms;
        let error_delay_ms = self.dvs.error_delay_ms;
        let event_seq = self.dvs.event_seq;
        let duration_ms = self.dvs.duration_ms;

        *self = Self::new();
        self.dvs.empty_mask = empty_mask;
        self.dvs.erase_delay_ms = erase_delay_ms;
        self.dvs.error_delay_ms = error_delay_ms;
        self.dvs.event_seq = event_seq;
        self.dvs.duration_ms = duration_ms;
    }

    /// Configure playback duration and empty-slot bitmask across all 5 DVS channels.
    ///
    /// Channels with their bit set in `empty_mask` or when `duration_ms == 0` are marked empty.
    pub fn set_dvs_playback(&mut self, duration_ms: u32, empty_mask: u8) {
        let mut mask = empty_mask & 0x1f;
        for (i, slot) in self.dvs.duration_ms.iter_mut().enumerate() {
            let bit = 1u8 << i;
            if (mask & bit) != 0 || duration_ms == 0 {
                *slot = 0;
                mask |= bit;
            } else {
                *slot = duration_ms;
            }
        }
        self.dvs.empty_mask = mask;
    }

    /// Configure a single DVS channel (`0..5`) duration and empty flag.
    pub fn set_dvs_channel(&mut self, ch: u8, duration_ms: u32, empty: bool) {
        let idx = usize::from(ch);
        if idx >= DSP_DVS_CHANNELS {
            return;
        }
        let bit = 1u8 << ch;
        if empty || duration_ms == 0 {
            self.dvs.duration_ms[idx] = 0;
            self.dvs.empty_mask |= bit;
        } else {
            self.dvs.duration_ms[idx] = duration_ms;
            self.dvs.empty_mask &= !bit;
        }
    }

    /// Override DVS erase and error completion delays (`0` restores defaults).
    pub fn set_dvs_delays(&mut self, erase_delay_ms: u32, error_delay_ms: u32) {
        self.dvs.erase_delay_ms = erase_delay_ms;
        self.dvs.error_delay_ms = error_delay_ms;
    }

    /// Returns the last signed RX IF shift (`0x41`) in Hz, or `None` if `0x41` has not
    /// been sent since reset (allowing a live `Some(0)` shift to be distinguished).
    pub const fn rx_if_shift_hz(&self) -> Option<i32> {
        if self.rx_if_shift_seen {
            Some((self.state.rx_if_shift as i16) as i32 * 10)
        } else {
            None
        }
    }

    /// Returns the last signed TX IF shift (`0x59`) in Hz, or `None` if `0x59` has not
    /// been sent since reset (allowing a live `Some(0)` shift to be distinguished).
    pub const fn tx_if_shift_hz(&self) -> Option<i32> {
        if self.tx_if_shift_seen {
            Some((self.state.tx_if_shift as i16) as i32 * 10)
        } else {
            None
        }
    }

    /// Feed one byte received from MAIN `SCI2` into the responder.
    pub fn rx_byte(&mut self, b: u8) {
        // One-byte polls (high bit set: 0xf0, 0xa1, 0xa2, 0xa5, or generic 0x80+ poll).
        if self.rx_pos == 0 && (b & 0x80) != 0 {
            self.state.poll_count = self.state.poll_count.wrapping_add(1);
            match b {
                0xf0 => {
                    self.state.link_ready = true;
                    // dsp_rx_dispatch: byte0 = minor (0x05), byte1 = major (0x02) -> DSP 02-05.
                    self.push_tx(self.state.version_minor);
                    self.push_tx(self.state.version_major);
                }
                0xa1 => {
                    self.push_tx(self.state.smeter_raw);
                    self.push_tx(0x00);
                }
                0xa2 => {
                    let v = self.state.zerobeat_status;
                    self.push_tx(v as u8);
                    self.push_tx((v >> 8) as u8);
                }
                0xa5 => {
                    self.push_tx(self.state.tx_comp_raw);
                    self.push_tx(0x00);
                }
                _ => {
                    let v = self.state.regs[usize::from(b & 0x7f)];
                    self.push_tx(v as u8);
                    self.push_tx((v >> 8) as u8);
                }
            }
            return;
        }

        let pos = usize::from(self.rx_pos);
        self.rx_buf[pos] = b;
        self.rx_pos += 1;
        if self.rx_pos == 3 {
            self.rx_pos = 0;
            self.apply_3byte_cmd(self.rx_buf[0], self.rx_buf[1], self.rx_buf[2]);
        }
    }

    /// Advance the virtual DVS state machine by 1 millisecond.
    pub fn tick_ms(&mut self) {
        if !self.dvs.active {
            return;
        }
        self.dvs.elapsed_ms = self.dvs.elapsed_ms.wrapping_add(1);
        self.dvs.remaining_ms = self.dvs.remaining_ms.saturating_sub(1);
        if self.dvs.remaining_ms == 0 {
            let ch = usize::from(self.dvs.active_ch);
            if self.dvs.mode == DvsMode::Recording && ch < DSP_DVS_CHANNELS {
                self.dvs.duration_ms[ch] = DSP_DVS_MAX_RECORD_MS;
                self.dvs.empty_mask &= !(1u8 << self.dvs.active_ch);
            }
            self.dvs.active = false;
            self.dvs.mode = DvsMode::Idle;
            self.dvs.pending_valid = true;
            self.dvs.pending_status = self.dvs.active_status;
            self.dvs.event_seq = self.dvs.event_seq.wrapping_add(1);
        }
    }

    /// Advance the virtual DVS state machine by `ms` milliseconds.
    pub fn step_ms(&mut self, ms: u32) {
        for _ in 0..ms {
            self.tick_ms();
        }
    }

    /// Emit a pending asynchronous `[0xc7, status]` DVS notification if `SCI2` is idle.
    ///
    /// Returns `true` when the 2-byte notification was pushed onto the TX queue.
    pub fn try_emit_async(&mut self) -> bool {
        if !self.dvs.pending_valid {
            return false;
        }
        // Wait until no ACK/poll-reply bytes are queued and no 3-byte command is mid-frame.
        if self.tx_count != 0 || self.rx_pos != 0 {
            return false;
        }
        self.push_tx(0xc7);
        self.push_tx(self.dvs.pending_status);
        self.dvs.pending_valid = false;
        true
    }

    /// Pop the next byte queued for transmission back to MAIN `SCI2`.
    pub fn pop_tx(&mut self) -> Option<u8> {
        if self.tx_count == 0 {
            return None;
        }
        let b = self.tx_q[usize::from(self.tx_head)];
        self.tx_head = ((usize::from(self.tx_head) + 1) % DSP_TX_QUEUE_SIZE) as u8;
        self.tx_count -= 1;
        Some(b)
    }

    /// Discard all queued outgoing TX bytes (useful in passive wire-tap mode).
    pub fn clear_tx(&mut self) {
        self.tx_head = 0;
        self.tx_tail = 0;
        self.tx_count = 0;
    }

    /// Number of outgoing bytes currently queued for MAIN `SCI2`.
    pub const fn tx_count(&self) -> usize {
        self.tx_count as usize
    }

    /// Current byte index within an in-flight 3-byte command (`0`, `1`, or `2`).
    pub const fn rx_pos(&self) -> u8 {
        self.rx_pos
    }

    /// Active predicted RX filter width source opcode (`0x32..=0x38`), or `0` if unknown.
    pub const fn rx_width_op(&self) -> u8 {
        self.filter_op
    }

    /// Active predicted RX filter width code, or `0` when [`DspMock::rx_width_op`] is `0`.
    pub const fn rx_width_code(&self) -> u16 {
        if self.filter_op != 0 {
            self.filter_code
        } else {
            0
        }
    }

    /// Number of predicted RX IF filter coefficient rebuilds.
    pub const fn rx_rebuilds(&self) -> u32 {
        self.filter_rebuilds
    }

    /// Total number of complete 3-byte commands logged (including those overwritten in the ring).
    pub const fn log_total(&self) -> u32 {
        self.log_total
    }

    /// Next write index into the 64-entry circular command log.
    pub const fn log_head(&self) -> u32 {
        self.log_head
    }

    /// Raw 64-entry circular command log storage.
    pub fn log_ring(&self) -> &[DspCmdEntry; DSP_LOG_SIZE] {
        &self.log
    }

    /// Copy the most recent logged commands into `out` in chronological order, returning
    /// the number of entries written.
    pub fn copy_recent_log(&self, out: &mut [DspCmdEntry]) -> usize {
        if out.is_empty() {
            return 0;
        }
        let available = (self.log_total as usize).min(DSP_LOG_SIZE);
        let count = available.min(out.len());
        let start = (self.log_head as usize + DSP_LOG_SIZE - count) % DSP_LOG_SIZE;
        for (i, dst) in out[..count].iter_mut().enumerate() {
            *dst = self.log[(start + i) % DSP_LOG_SIZE];
        }
        count
    }

    /// Return `true` if a DVS completion `[0xc7, status]` notification is waiting to emit.
    pub const fn dvs_pending_valid(&self) -> bool {
        self.dvs.pending_valid
    }

    /// Return `true` while a DVS erase, record, playback, or error timer is running.
    pub const fn dvs_active(&self) -> bool {
        self.dvs.active
    }

    /// Return `true` (virtual DVS is always enabled for ABI/telemetry compatibility).
    pub const fn dvs_enabled(&self) -> bool {
        true
    }

    /// Return a snapshot of the current DVS state.
    pub const fn dvs_state(&self) -> DvsState {
        DvsState {
            mode: self.dvs.mode,
            active_ch: self.dvs.active_ch,
            empty_mask: self.dvs.empty_mask,
            elapsed_ms: self.dvs.elapsed_ms,
            remaining_ms: self.dvs.remaining_ms,
            event_seq: self.dvs.event_seq,
            duration_ms: self.dvs.duration_ms,
        }
    }

    /// Set the virtual S-meter reading returned by `0xa1` polls.
    pub fn set_smeter_raw(&mut self, raw: u8) {
        self.state.smeter_raw = raw;
    }

    /// Current virtual S-meter reading returned by `0xa1` polls.
    pub const fn smeter_raw(&self) -> u8 {
        self.state.smeter_raw
    }

    /// Set the virtual TX speech-processor meter reading returned by `0xa5` polls.
    pub fn set_tx_comp_raw(&mut self, raw: u8) {
        self.state.tx_comp_raw = raw;
    }

    /// Current virtual TX speech-processor meter reading returned by `0xa5` polls.
    pub const fn tx_comp_raw(&self) -> u8 {
        self.state.tx_comp_raw
    }

    /// Set the virtual zero-beat status word returned by `0xa2` polls.
    pub fn set_zerobeat_status(&mut self, status: u16) {
        self.state.zerobeat_status = status;
    }

    /// Current virtual zero-beat status word returned by `0xa2` polls.
    pub const fn zerobeat_status(&self) -> u16 {
        self.state.zerobeat_status
    }

    /// Return `true` when DSP TX mode (`0x10`) is active.
    pub const fn tx_active(&self) -> bool {
        self.state.tx_active != 0
    }

    /// Return the raw low byte written to opcode `0x10`.
    pub const fn tx_active_raw(&self) -> u8 {
        self.state.tx_active
    }

    /// Return `true` once MAIN has polled DSP version via `0xf0`.
    pub const fn link_ready(&self) -> bool {
        self.state.link_ready
    }

    /// Export internal framing, queue, log, filter, and DVS timer state for lossless snapshotting.
    pub fn raw_state(&self) -> DspMockRawState {
        DspMockRawState {
            rx_buf: self.rx_buf,
            rx_pos: self.rx_pos,
            tx_q: self.tx_q,
            tx_head: self.tx_head,
            tx_tail: self.tx_tail,
            tx_count: self.tx_count,
            log: self.log,
            log_head: self.log_head,
            log_total: self.log_total,
            width_seen: self.width_seen,
            mode_seen: self.mode_seen,
            filter_mode: self.filter_mode,
            filter_op: self.filter_op,
            filter_code: self.filter_code,
            filter_rebuilds: self.filter_rebuilds,
            dvs_empty_mask: self.dvs.empty_mask,
            dvs_active: self.dvs.active,
            dvs_mode: self.dvs.mode,
            dvs_active_ch: self.dvs.active_ch,
            dvs_active_status: self.dvs.active_status,
            dvs_pending_valid: self.dvs.pending_valid,
            dvs_pending_status: self.dvs.pending_status,
            dvs_duration_ms: self.dvs.duration_ms,
            dvs_erase_delay_ms: self.dvs.erase_delay_ms,
            dvs_error_delay_ms: self.dvs.error_delay_ms,
            dvs_elapsed_ms: self.dvs.elapsed_ms,
            dvs_remaining_ms: self.dvs.remaining_ms,
            dvs_event_seq: self.dvs.event_seq,
        }
    }

    /// Restore internal framing, queue, log, filter, and DVS timer state from a [`DspMockRawState`].
    pub fn set_raw_state(&mut self, raw: &DspMockRawState) {
        self.rx_buf = raw.rx_buf;
        self.rx_pos = raw.rx_pos;
        self.tx_q = raw.tx_q;
        self.tx_head = raw.tx_head;
        self.tx_tail = raw.tx_tail;
        self.tx_count = raw.tx_count;
        self.log = raw.log;
        self.log_head = raw.log_head;
        self.log_total = raw.log_total;
        self.width_seen = raw.width_seen;
        self.mode_seen = raw.mode_seen;
        self.filter_mode = raw.filter_mode;
        self.filter_op = raw.filter_op;
        self.filter_code = raw.filter_code;
        self.filter_rebuilds = raw.filter_rebuilds;
        self.dvs.empty_mask = raw.dvs_empty_mask;
        self.dvs.active = raw.dvs_active;
        self.dvs.mode = raw.dvs_mode;
        self.dvs.active_ch = raw.dvs_active_ch;
        self.dvs.active_status = raw.dvs_active_status;
        self.dvs.pending_valid = raw.dvs_pending_valid;
        self.dvs.pending_status = raw.dvs_pending_status;
        self.dvs.duration_ms = raw.dvs_duration_ms;
        self.dvs.erase_delay_ms = raw.dvs_erase_delay_ms;
        self.dvs.error_delay_ms = raw.dvs_error_delay_ms;
        self.dvs.elapsed_ms = raw.dvs_elapsed_ms;
        self.dvs.remaining_ms = raw.dvs_remaining_ms;
        self.dvs.event_seq = raw.dvs_event_seq;
    }

    fn push_tx(&mut self, b: u8) {
        if usize::from(self.tx_count) >= DSP_TX_QUEUE_SIZE {
            return;
        }
        self.tx_q[usize::from(self.tx_tail)] = b;
        self.tx_tail = ((usize::from(self.tx_tail) + 1) % DSP_TX_QUEUE_SIZE) as u8;
        self.tx_count += 1;
    }

    // DSP 02-05: dsp_cmd_table_init (0x1180ef84) sets these 53 halfwords
    // in dsp_reg_valid_mask (0x1183210c), tested by the receiver at 0x1180eba8.
    const fn dsp_write_enabled(op: u8) -> bool {
        matches!(
            op,
            0x10 | 0x21
                | 0x22
                | 0x25
                | 0x31..=0x38
                | 0x3b..=0x3e
                | 0x40..=0x47
                | 0x4a..=0x4c
                | 0x51..=0x52
                | 0x55..=0x69
                | 0x70..=0x72
        )
    }

    // Control-plane prediction, one dispatch per relevant command. DSP 02-05
    // selects the width source at 0x118037ec (switch at 0x1181ebe4). Every
    // mode change invalidates the incoming cache at 0x11802f04, so only the
    // active comparison needs storage here. Preserve all seven input words.
    fn update_rx_filter(&mut self, op: u8) {
        const SOURCE: [u8; 10] = [0x33, 0x32, 0x34, 0x35, 0x36, 0x37, 0x38, 0x34, 0x35, 0x36];
        // Limit predictions to known table domains; never clamp a raw command.
        const SIZES: [u8; 7] = [21, 21, 17, 17, 17, 4, 3];

        let mode = self.state.regs[0x31];
        if op == 0x31 {
            self.mode_seen = true;
        } else {
            self.width_seen |= 1u8 << (op - 0x32);
        }
        let mode_idx = usize::from(mode);
        if !self.mode_seen || mode_idx >= SOURCE.len() {
            self.filter_op = 0;
            return;
        }
        let src_op = SOURCE[mode_idx];
        let slot = usize::from(src_op - 0x32);
        let code = self.state.width_code[slot];
        if (self.width_seen & (1u8 << slot)) == 0 || code >= u16::from(SIZES[slot]) {
            self.filter_op = 0;
            return;
        }
        if self.filter_op == 0 || u16::from(self.filter_mode) != mode || self.filter_code != code {
            self.filter_mode = mode as u8;
            self.filter_op = src_op;
            self.filter_code = code;
            self.filter_rebuilds = self.filter_rebuilds.wrapping_add(1);
        }
    }

    fn apply_3byte_cmd(&mut self, op: u8, lo: u8, hi: u8) {
        let arg = u16::from(lo) | (u16::from(hi) << 8);
        let idx = (self.log_head as usize) % DSP_LOG_SIZE;
        self.log[idx] = DspCmdEntry { op, lo, hi, arg };
        self.log_head = ((self.log_head as usize + 1) % DSP_LOG_SIZE) as u32;
        self.log_total = self.log_total.wrapping_add(1);
        self.state.cmd_count = self.state.cmd_count.wrapping_add(1);
        self.push_tx(0x06); // ACK even when the receiver ignores the payload.

        if !Self::dsp_write_enabled(op) {
            return;
        }
        self.state.regs[usize::from(op)] = arg;
        match op {
            0x10 => self.state.tx_active = arg as u8,
            0x22 => self.state.zerobeat_status = arg, // 0xa2 has no meter refresh
            0x31 => {
                self.state.rx_mode = arg as u8;
                self.update_rx_filter(op);
            }
            0x32..=0x38 => {
                self.state.width_code[usize::from(op - 0x32)] = arg;
                self.update_rx_filter(op);
            }
            0x3b => self.state.manual_notch = arg,
            0x3c => self.state.agc_enable = arg as u8,
            0x3d => self.state.agc_atten = arg,
            0x3e => self.state.band_gain = arg,
            0x40 => self.state.agc_delay = arg,
            0x41 => {
                self.state.rx_if_shift = arg;
                self.rx_if_shift_seen = true;
            }
            0x42 => self.state.cw_pitch_10hz = arg,
            0x45 => self.state.dnr_level = arg,
            0x46 => self.state.auto_notch = arg,
            0x47 => self.apply_dvs_cmd(hi),
            0x4a => self.state.contour_freq = arg,
            0x4b => self.state.contour_level = arg,
            0x4c => self.state.contour_width = arg,
            0x51 => self.state.tx_mode = arg as u8,
            0x55 => self.state.tx_passband = arg,
            0x56 => self.state.tx_proc_level = arg,
            0x59 => {
                self.state.tx_if_shift = arg;
                self.tx_if_shift_seen = true;
            }
            0x5a => self.state.cw_wave_shape = arg,
            0x5b => self.state.tx_tone = arg,
            0x5c..=0x64 => self.state.tx_eq[usize::from(op - 0x5c)] = arg,
            0x65 => self.state.rx_hcut_freq = arg,
            0x66 => self.state.rx_hcut_slope = arg,
            0x67 => self.state.rx_lcut_freq = arg,
            0x68 => self.state.rx_lcut_slope = arg,
            0x69 => self.state.apf = arg,
            0x70 => self.state.scope_gain = arg,
            0x71 => self.state.nb_cfg = arg,
            0x72 => self.state.nb_level = arg,
            _ => {}
        }
    }

    fn apply_dvs_cmd(&mut self, hi: u8) {
        let op_nibble = hi & 0xf0;
        let raw_ch = hi & 0x0f;
        match op_nibble {
            0x30 => self.dvs_start_erase(raw_ch),
            0x10 => self.dvs_start_record(raw_ch),
            0x20 => self.dvs_start_playback(raw_ch),
            0x00 => self.dvs_stop(raw_ch),
            _ => {}
        }
    }

    fn dvs_error_delay(&self) -> u32 {
        if self.dvs.error_delay_ms != 0 {
            self.dvs.error_delay_ms
        } else {
            DSP_DVS_DEFAULT_ERROR_DELAY_MS
        }
    }

    fn dvs_erase_delay(&self) -> u32 {
        if self.dvs.erase_delay_ms != 0 {
            self.dvs.erase_delay_ms
        } else {
            DSP_DVS_DEFAULT_ERASE_DELAY_MS
        }
    }

    fn dvs_start_erase(&mut self, raw_ch: u8) {
        // Erase one channel (0..4) or all channels (0x3f00).
        let erase_delay = self.dvs_erase_delay();
        self.dvs_clear_running();
        if raw_ch == 0x0f {
            self.dvs.duration_ms.fill(0);
            self.dvs.empty_mask = 0x1f;
            self.dvs.active = true;
            self.dvs.mode = DvsMode::Erasing;
            self.dvs.active_ch = 0x0f;
            self.dvs.active_status = 0x3f;
            self.dvs.remaining_ms = erase_delay;
            self.dvs.event_seq = self.dvs.event_seq.wrapping_add(1);
        } else if usize::from(raw_ch) < DSP_DVS_CHANNELS {
            self.dvs.duration_ms[usize::from(raw_ch)] = 0;
            self.dvs.empty_mask |= 1u8 << raw_ch;
            self.dvs.active = true;
            self.dvs.mode = DvsMode::Erasing;
            self.dvs.active_ch = raw_ch;
            self.dvs.active_status = 0x30 | raw_ch;
            self.dvs.remaining_ms = erase_delay;
            self.dvs.event_seq = self.dvs.event_seq.wrapping_add(1);
        }
    }

    fn dvs_start_record(&mut self, raw_ch: u8) {
        // Record start: requires an erased/empty slot (0xffff header on DSP 02-05).
        let err_delay = self.dvs_error_delay();
        self.dvs_clear_running();
        if usize::from(raw_ch) < DSP_DVS_CHANNELS {
            if (self.dvs.empty_mask & (1u8 << raw_ch)) != 0 {
                self.dvs.active = true;
                self.dvs.mode = DvsMode::Recording;
                self.dvs.active_ch = raw_ch;
                self.dvs.active_status = 0x10 | raw_ch;
                self.dvs.remaining_ms = DSP_DVS_MAX_RECORD_MS;
            } else {
                self.dvs.active = true;
                self.dvs.mode = DvsMode::Error;
                self.dvs.active_ch = raw_ch;
                self.dvs.active_status = 0x40 | raw_ch;
                self.dvs.remaining_ms = err_delay;
            }
            self.dvs.event_seq = self.dvs.event_seq.wrapping_add(1);
        }
    }

    fn dvs_start_playback(&mut self, raw_ch: u8) {
        // Playback start: emits [0xc7, 0x20|ch] on EOF or [0xc7, 0x40|ch] if empty.
        let err_delay = self.dvs_error_delay();
        self.dvs_clear_running();
        let ch_idx = usize::from(raw_ch);
        if ch_idx < DSP_DVS_CHANNELS {
            if (self.dvs.empty_mask & (1u8 << raw_ch)) != 0 || self.dvs.duration_ms[ch_idx] == 0 {
                self.dvs.active = true;
                self.dvs.mode = DvsMode::Error;
                self.dvs.active_ch = raw_ch;
                self.dvs.active_status = 0x40 | raw_ch;
                self.dvs.remaining_ms = err_delay;
            } else {
                self.dvs.active = true;
                self.dvs.mode = DvsMode::Playing;
                self.dvs.active_ch = raw_ch;
                self.dvs.active_status = 0x20 | raw_ch;
                self.dvs.remaining_ms = self.dvs.duration_ms[ch_idx];
            }
            self.dvs.event_seq = self.dvs.event_seq.wrapping_add(1);
        }
    }

    fn dvs_stop(&mut self, raw_ch: u8) {
        // Stop: commits recording duration + [0xc7, 0x10|ch], or cancels playback/erase.
        if self.dvs.active
            && self.dvs.mode == DvsMode::Recording
            && usize::from(self.dvs.active_ch) < DSP_DVS_CHANNELS
        {
            let ch = self.dvs.active_ch;
            let rec_ms = self.dvs.elapsed_ms.clamp(1, DSP_DVS_MAX_RECORD_MS);
            self.dvs.duration_ms[usize::from(ch)] = rec_ms;
            self.dvs.empty_mask &= !(1u8 << ch);
            self.dvs.active = false;
            self.dvs.mode = DvsMode::Idle;
            self.dvs.remaining_ms = 0;
            self.dvs.pending_valid = true;
            let status_ch = if usize::from(raw_ch) < DSP_DVS_CHANNELS {
                raw_ch
            } else {
                ch
            };
            self.dvs.pending_status = 0x10 | status_ch;
            self.dvs.event_seq = self.dvs.event_seq.wrapping_add(1);
        } else {
            if self.dvs.active || self.dvs.pending_valid || self.dvs.mode != DvsMode::Idle {
                self.dvs.event_seq = self.dvs.event_seq.wrapping_add(1);
            }
            self.dvs.active = false;
            self.dvs.mode = DvsMode::Idle;
            self.dvs.remaining_ms = 0;
            self.dvs.pending_valid = false;
        }
    }

    fn dvs_clear_running(&mut self) {
        self.dvs.active = false;
        self.dvs.mode = DvsMode::Idle;
        self.dvs.elapsed_ms = 0;
        self.dvs.remaining_ms = 0;
        self.dvs.pending_valid = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dsp_write(d: &mut DspMock, op: u8, value: u16) {
        d.rx_byte(op);
        d.rx_byte(value as u8);
        d.rx_byte((value >> 8) as u8);
        assert_eq!(d.pop_tx(), Some(0x06));
    }

    #[test]
    fn command_framing_and_polls() {
        let mut d = DspMock::new();
        assert!(!d.link_ready());

        // 0xf0 version query -> [0x05, 0x02] (DSP 02-05).
        d.rx_byte(0xf0);
        assert!(d.link_ready());
        assert_eq!(d.pop_tx(), Some(0x05));
        assert_eq!(d.pop_tx(), Some(0x02));
        assert_eq!(d.pop_tx(), None);

        // 0x31 RX mode = 2 (CW-L) -> ACK 0x06.
        dsp_write(&mut d, 0x31, 2);
        assert_eq!(d.state.rx_mode, 2);

        // 0x34 CW width = 9, 0x42 CW pitch = 70 (700 Hz), 0x10 TX = 1.
        dsp_write(&mut d, 0x34, 9);
        assert_eq!(d.state.width_code[2], 9);

        dsp_write(&mut d, 0x42, 70);
        assert_eq!(d.state.cw_pitch_10hz, 70);

        dsp_write(&mut d, 0x10, 1);
        assert!(d.tx_active());
        assert_eq!(d.tx_active_raw(), 1);
        assert_eq!(d.state.cmd_count, 4);
        assert_eq!(d.log_total(), 4);

        // 0xa1 S-meter, 0xa2 zero-beat, 0xa5 TX COMP polls.
        d.set_smeter_raw(0x77);
        d.set_zerobeat_status(0x1234);
        d.set_tx_comp_raw(0x55);

        d.rx_byte(0xa1);
        assert_eq!(d.pop_tx(), Some(0x77));
        assert_eq!(d.pop_tx(), Some(0x00));

        d.rx_byte(0xa2);
        assert_eq!(d.pop_tx(), Some(0x34));
        assert_eq!(d.pop_tx(), Some(0x12));

        d.rx_byte(0xa5);
        assert_eq!(d.pop_tx(), Some(0x55));
        assert_eq!(d.pop_tx(), Some(0x00));
        assert_eq!(d.state.poll_count, 4);
    }

    #[test]
    fn writable_vs_ignored_slots_and_log_wraparound() {
        const WRITABLE: [u8; 53] = [
            0x10, 0x21, 0x22, 0x25, 0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37, 0x38, 0x3b, 0x3c,
            0x3d, 0x3e, 0x40, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47, 0x4a, 0x4b, 0x4c, 0x51,
            0x52, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x5b, 0x5c, 0x5d, 0x5e, 0x5f, 0x60, 0x61,
            0x62, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x70, 0x71, 0x72,
        ];

        let mut d = DspMock::new();
        d.rx_byte(0xf0);
        assert_eq!(d.pop_tx(), Some(0x05));
        assert_eq!(d.pop_tx(), Some(0x02));
        d.set_smeter_raw(0x37);
        d.set_tx_comp_raw(0x42);

        let mut next = 0usize;
        for op in 0u8..128 {
            let mut expected = 0x1234u16;
            d.state.regs[usize::from(op)] = expected;
            if next < WRITABLE.len() && WRITABLE[next] == op {
                expected = 0xcafe;
                next += 1;
            }

            // High-bit payload bytes are not polls. Every complete frame is logged and ACKed.
            d.rx_byte(op);
            d.rx_byte(0xfe);
            assert_eq!(d.pop_tx(), None);
            d.rx_byte(0xca);
            assert_eq!(d.pop_tx(), Some(0x06));
            assert_eq!(d.pop_tx(), None);

            let entry = d.log_ring()[usize::from(op) % DSP_LOG_SIZE];
            assert_eq!(entry.op, op);
            assert_eq!(entry.lo, 0xfe);
            assert_eq!(entry.hi, 0xca);
            assert_eq!(entry.arg, 0xcafe);
            assert_eq!(d.state.regs[usize::from(op)], expected);

            // 0xa1/0xa5 refresh meters; 0xa2 reads slot 0x22; 0xf0 returns version.
            let poll_expected = match op {
                0x21 => 0x0037,
                0x25 => 0x0042,
                0x70 => 0x0205,
                _ => expected,
            };
            d.rx_byte(op | 0x80);
            assert_eq!(d.pop_tx(), Some(poll_expected as u8));
            assert_eq!(d.pop_tx(), Some((poll_expected >> 8) as u8));
            assert_eq!(d.pop_tx(), None);
        }

        assert_eq!(next, 53);
        assert_eq!(d.state.agc_mode, 0); // 0x3f ACKed, not applied
        assert_eq!(d.state.agc_atten, 0xcafe);
        assert_eq!(d.state.scope_gain, 0xcafe);
        assert_eq!(d.state.cmd_count, 128);
        assert_eq!(d.log_total(), 128);
        assert_eq!(d.log_head(), 0);
        assert_eq!(d.state.poll_count, 129);

        // Verify chronological recent log extraction after wraparound (entries 64..128).
        let mut recent = [DspCmdEntry::default(); 8];
        assert_eq!(d.copy_recent_log(&mut recent), 8);
        for (i, ent) in recent.iter().enumerate() {
            assert_eq!(ent.op, 120 + i as u8);
            assert_eq!(ent.arg, 0xcafe);
        }
    }

    #[test]
    fn rx_filter_prediction_and_cw_return_case() {
        const CASES: [(u8, u16, u16); 10] = [
            (0x32, 1, 20),
            (0x33, 0, 20),
            (0x34, 2, 16),
            (0x34, 7, 16),
            (0x35, 3, 16),
            (0x35, 8, 16),
            (0x36, 4, 16),
            (0x36, 9, 16),
            (0x37, 5, 3),
            (0x38, 6, 2),
        ];

        for (op, mode, last) in CASES {
            let mut d = DspMock::new();
            dsp_write(&mut d, 0x31, mode);
            assert_eq!(d.rx_width_op(), 0);
            assert_eq!(d.rx_width_code(), 0);
            assert_eq!(d.rx_rebuilds(), 0);

            dsp_write(&mut d, op, 0);
            assert_eq!(d.rx_width_op(), op);
            assert_eq!(d.rx_width_code(), 0);
            assert_eq!(d.rx_rebuilds(), 1);

            // Duplicate width and same mode writes do not trigger extra rebuilds.
            dsp_write(&mut d, op, last);
            dsp_write(&mut d, op, last);
            dsp_write(&mut d, 0x31, mode);
            assert_eq!(d.rx_width_code(), last);
            assert_eq!(d.rx_rebuilds(), 2);

            // Out-of-domain code clears predicted filter_op without rebuilding.
            dsp_write(&mut d, op, last + 1);
            assert_eq!(d.rx_width_op(), 0);
            assert_eq!(d.rx_width_code(), 0);
            assert_eq!(d.rx_rebuilds(), 2);
        }

        // Width before mode, inactive width writes, CW return, and non-aliasing high byte.
        let mut d = DspMock::new();
        dsp_write(&mut d, 0x33, 11);
        dsp_write(&mut d, 0x34, 11);
        assert_eq!(d.rx_width_op(), 0);
        assert_eq!(d.rx_rebuilds(), 0);

        dsp_write(&mut d, 0x31, 2); // CW-L
        dsp_write(&mut d, 0x32, 7); // inactive width
        dsp_write(&mut d, 0x51, 1); // TX mode
        assert_eq!(d.rx_rebuilds(), 1);
        assert_eq!(d.rx_width_op(), 0x34);

        dsp_write(&mut d, 0x31, 7); // shared CW source (CW-U), different mode -> rebuild
        dsp_write(&mut d, 0x31, 0); // same numeric code (11) in USB -> rebuild
        dsp_write(&mut d, 0x31, 7); // return to CW-U without new CW width -> rebuild
        assert_eq!(d.rx_rebuilds(), 4);
        assert_eq!(d.rx_width_op(), 0x34);
        assert_eq!(d.rx_width_code(), 11);

        // Mode 0x107 must not alias low byte 7.
        dsp_write(&mut d, 0x31, 0x0107);
        assert_eq!(d.rx_width_op(), 0);
        assert_eq!(d.rx_rebuilds(), 4);

        // Out-of-range CW width stays raw in regs[0x34] while clearing prediction.
        dsp_write(&mut d, 0x34, 999);
        dsp_write(&mut d, 0x31, 7);
        assert_eq!(d.rx_width_op(), 0);
        assert_eq!(d.rx_rebuilds(), 4);
        assert_eq!(d.state.regs[0x34], 999);

        dsp_write(&mut d, 0x34, 4);
        assert_eq!(d.rx_rebuilds(), 5);
        assert_eq!(d.rx_width_code(), 4);
    }

    #[test]
    fn dvs_playback_record_erase_and_non_collision() {
        let mut d = DspMock::new();
        assert!(d.dvs_enabled());
        let st = d.dvs_state();
        assert_eq!(st.duration_ms[0], DSP_DVS_DEFAULT_CH0_MS);
        assert_eq!(st.duration_ms[1], DSP_DVS_DEFAULT_CH1_MS);
        assert_eq!(st.empty_mask, 0x1c);

        // Play populated CH1 (ch 0), then stop.
        dsp_write(&mut d, 0x47, 0x2064);
        assert!(d.dvs_active());
        assert_eq!(d.dvs_state().mode, DvsMode::Playing);
        assert_eq!(d.dvs_state().remaining_ms, DSP_DVS_DEFAULT_CH0_MS);
        dsp_write(&mut d, 0x47, 0x0000);
        assert!(!d.dvs_active());
        assert_eq!(d.dvs_state().mode, DvsMode::Idle);

        // Play empty CH3 (ch 2) -> error [0xc7, 0x42].
        dsp_write(&mut d, 0x47, 0x2264);
        assert_eq!(d.dvs_state().mode, DvsMode::Error);
        d.step_ms(DSP_DVS_DEFAULT_ERROR_DELAY_MS);
        assert!(d.try_emit_async());
        assert_eq!(d.pop_tx(), Some(0xc7));
        assert_eq!(d.pop_tx(), Some(0x42));
        assert_eq!(d.pop_tx(), None);

        // Configure playback across all channels with ch 2 empty, plus per-channel override on ch 3.
        d.set_dvs_playback(40, 1 << 2);
        d.set_dvs_channel(3, 15, false);
        dsp_write(&mut d, 0x47, 0x2364);
        d.step_ms(14);
        assert!(!d.try_emit_async());
        d.tick_ms();
        assert!(d.try_emit_async());
        assert_eq!(d.pop_tx(), Some(0xc7));
        assert_eq!(d.pop_tx(), Some(0x23));

        // SCI2 non-collision: defer [0xc7, 0x20] while TX queue or partial RX frame is active.
        dsp_write(&mut d, 0x47, 0x2064);
        d.step_ms(40);
        assert!(d.dvs_pending_valid());
        d.rx_byte(0xa1);
        assert_eq!(d.tx_count(), 2);
        assert!(!d.try_emit_async());
        assert_eq!(d.pop_tx(), Some(d.smeter_raw()));
        assert!(!d.try_emit_async());
        assert_eq!(d.pop_tx(), Some(0x00));

        // Partial 3-byte command blocks async emit until ACK is popped.
        d.rx_byte(0x10);
        assert!(!d.try_emit_async());
        d.rx_byte(0x01);
        assert!(!d.try_emit_async());
        d.rx_byte(0x00);
        assert!(!d.try_emit_async());
        assert_eq!(d.pop_tx(), Some(0x06));

        assert!(d.try_emit_async());
        assert_eq!(d.pop_tx(), Some(0xc7));
        assert_eq!(d.pop_tx(), Some(0x20));

        // Reset runtime preserves DVS config while clearing active timer.
        dsp_write(&mut d, 0x47, 0x2064);
        assert!(d.dvs_active());
        d.reset_runtime();
        assert_eq!(d.dvs_state().duration_ms[0], 40);
        assert_eq!(d.dvs_state().empty_mask, 1 << 2);
        assert!(!d.dvs_active());
        assert!(!d.dvs_pending_valid());

        // Record onto populated ch 0 -> error [0xc7, 0x40].
        dsp_write(&mut d, 0x47, 0x1000);
        assert_eq!(d.dvs_state().mode, DvsMode::Error);
        d.step_ms(DSP_DVS_DEFAULT_ERROR_DELAY_MS);
        assert!(d.try_emit_async());
        assert_eq!(d.pop_tx(), Some(0xc7));
        assert_eq!(d.pop_tx(), Some(0x40));

        // Erase ch 0 -> [0xc7, 0x30].
        dsp_write(&mut d, 0x47, 0x3000);
        assert_eq!(d.dvs_state().mode, DvsMode::Erasing);
        assert_ne!(d.dvs_state().empty_mask & 0x01, 0);
        d.step_ms(DSP_DVS_DEFAULT_ERASE_DELAY_MS - 1);
        assert!(!d.try_emit_async());
        d.tick_ms();
        assert!(d.try_emit_async());
        assert_eq!(d.pop_tx(), Some(0xc7));
        assert_eq!(d.pop_tx(), Some(0x30));

        // Record ch 0 for 75 ms, stop -> saves 75 ms and emits [0xc7, 0x10].
        dsp_write(&mut d, 0x47, 0x1000);
        assert_eq!(d.dvs_state().mode, DvsMode::Recording);
        d.step_ms(75);
        dsp_write(&mut d, 0x47, 0x0000);
        assert_eq!(d.dvs_state().mode, DvsMode::Idle);
        assert_eq!(d.dvs_state().duration_ms[0], 75);
        assert_eq!(d.dvs_state().empty_mask & 0x01, 0);
        assert!(d.try_emit_async());
        assert_eq!(d.pop_tx(), Some(0xc7));
        assert_eq!(d.pop_tx(), Some(0x10));

        // Erase-all (0x3f00) -> marks all empty and emits [0xc7, 0x3f].
        dsp_write(&mut d, 0x47, 0x3f00);
        assert_eq!(d.dvs_state().empty_mask, 0x1f);
        d.step_ms(DSP_DVS_DEFAULT_ERASE_DELAY_MS);
        assert!(d.try_emit_async());
        assert_eq!(d.pop_tx(), Some(0xc7));
        assert_eq!(d.pop_tx(), Some(0x3f));

        // Record up to 20 s cap -> auto-commits 20000 ms and emits [0xc7, 0x14].
        dsp_write(&mut d, 0x47, 0x1400);
        d.step_ms(DSP_DVS_MAX_RECORD_MS);
        assert!(!d.dvs_active());
        assert_eq!(d.dvs_state().duration_ms[4], DSP_DVS_MAX_RECORD_MS);
        assert_eq!(d.dvs_state().empty_mask & (1 << 4), 0);
        assert!(d.try_emit_async());
        assert_eq!(d.pop_tx(), Some(0xc7));
        assert_eq!(d.pop_tx(), Some(0x14));

        // Clone produces an independent snapshot.
        let snapshot = d.clone();
        assert_eq!(snapshot.dvs_state(), d.dvs_state());
    }
}
