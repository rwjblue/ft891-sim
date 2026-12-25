//! Freestanding `#![no_std]` 96 kHz DSP audio engine, virtual HF 3rd-IF band
//! synthesizer, and coherent TX IF monitor demodulator for [`crate::dsp_board::DspBoard`].
//!
//! Bridges the `TMS320C6746` `McASP0` `96 kHz` stereo 24-bit PCM interface
//! (`slot0` = RX 24 kHz 3rd-IF in / RX AF speaker out; `slot1` = TX mic in /
//! TX 24 kHz 3rd-IF out) to host-friendly `48 kHz` `f32` ring buffers suitable
//! for `WebAudio` `AudioWorklet` streaming or native audio devices.

#![allow(clippy::cast_precision_loss, clippy::struct_excessive_bools)]

use alloc::boxed::Box;
use core::any::Any;
use core::f64::consts::{FRAC_PI_2, PI, TAU};

use crate::dsp_board::{DSP_AUDIO_SAMPLE_RATE, DspAudioHandler};

/// Host-facing audio sample rate (`48 kHz`, exact 2:1 ratio with `McASP0` `96 kHz`).
pub const HOST_AUDIO_SAMPLE_RATE: u32 = 48_000;

/// Capacity of each `48 kHz` `f32` ring buffer (8,192 samples ≈ 170.7 ms).
pub const AUDIO_RING_CAP: usize = 8_192;
const AUDIO_RING_MASK: usize = AUDIO_RING_CAP - 1;

/// Full-scale signed 24-bit integer ceiling used by `McASP0` (`2^23 - 1`).
const S24_MAX_F32: f32 = 8_388_607.0;
const S24_INV_F32: f32 = 1.0 / 8_388_608.0;

/// FT-891 3rd IF center frequency in Hz (`96 kHz / 4`).
pub const THIRD_IF_CENTER_HZ: f32 = 24_000.0;

/// Selectable virtual RF band scenes for [`DspAudioEngine`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum AudioScene {
    /// Silent IF (only plays externally pushed RX voice WAV audio, if any).
    Off = 0,
    /// Multi-band HF virtual airwaves (20m/40m CW beacons, USB/LSB voice cadence,
    /// and a 14.2012 MHz QRM heterodyne carrier for testing `NOTCH`/`DNF`).
    #[default]
    HfBand = 1,
    /// Three closely spaced CW callers centered around the active VFO frequency
    /// for testing `WIDTH`, `SHIFT`, `APF`, `CONTOUR`, and `DNR`.
    CwPileup = 2,
    /// Two-tone SSB (`700 Hz + 1900 Hz`) plus a `1200 Hz` steady QRM carrier
    /// centered on the active VFO frequency for passband/notch/DNR verification.
    TestBench = 3,
}

impl AudioScene {
    /// Converts a numeric scene selector into an [`AudioScene`].
    pub const fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::Off,
            2 => Self::CwPileup,
            3 => Self::TestBench,
            _ => Self::HfBand,
        }
    }
}

/// Live radio tuning/mode snapshot synchronized from [`crate::board::Board`] before stepping.
#[derive(Clone, Copy, Debug)]
pub struct RadioAudioParams {
    /// Active VFO frequency in Hz (e.g. `14_200_000`).
    pub vfo_hz: u32,
    /// Active DSP `0x31` RX demodulation mode (`0`=USB, `1`=LSB, `2`=CW-L, `5`=AM, `7`=CW-U, ...).
    pub rx_mode: u8,
    /// Signed DSP `0x41` RX IF shift in Hz (`(rx_if_shift as i16) * 10`), or `None` before
    /// `MAIN` sends its first `0x41` command (honoring valid live `Some(0)` shifts).
    pub rx_if_shift_hz: Option<i32>,
    /// Active DSP `0x51` TX modulation mode.
    pub tx_mode: u8,
    /// Signed DSP `0x59` TX IF shift in Hz (`(tx_if_shift as i16) * 10`), or `None` before
    /// `MAIN` sends its first `0x59` command (honoring valid live `Some(0)` shifts).
    pub tx_if_shift_hz: Option<i32>,
    /// CW pitch in Hz (`300..=1050`).
    pub cw_pitch_hz: u16,
    /// `true` while the radio is transmitting.
    pub tx_active: bool,
    /// `true` while `MAIN`'s RF scope sweep is active (`slot0` carries DC detector taps).
    pub scope_active: bool,
}

impl Default for RadioAudioParams {
    fn default() -> Self {
        Self {
            vfo_hz: 14_200_000,
            rx_mode: 0, // USB
            rx_if_shift_hz: Some(1_500),
            tx_mode: 0,
            tx_if_shift_hz: Some(1_500),
            cw_pitch_hz: 700,
            tx_active: false,
            scope_active: false,
        }
    }
}

/// Live audio telemetry snapshot exposed to native/WASM hosts.
#[derive(Clone, Copy, Debug, Default)]
pub struct AudioStats {
    /// Available `48 kHz` output samples waiting in the speaker/monitor ring.
    pub tx_ring_avail: u32,
    /// Available `48 kHz` mic samples waiting in the TX mic ring.
    pub mic_ring_avail: u32,
    /// Available `48 kHz` external RX voice samples waiting in the RX voice ring.
    pub rx_voice_avail: u32,
    /// Rolling TX `slot1` IF peak amplitude (`0..=32768`, Q15 full-scale).
    pub tx_if_peak_q15: u32,
    /// Rolling TX `slot1` IF RMS amplitude (`0..=32768`, Q15 full-scale).
    pub tx_if_rms_q15: u32,
    /// Rolling RX `slot0` IF RMS amplitude (`0..=32768`, Q15 full-scale).
    pub rx_if_rms_q15: u32,
    /// Available complex `(I, Q)` frames waiting in the stereo RX I/Q ring.
    pub iq_ring_avail: u32,
    /// Configured stereo RX I/Q center RF frequency in Hz (`0` if unconfigured).
    pub iq_center_hz: u32,
    /// Configured stereo RX I/Q sample rate in Hz (`0` if unconfigured).
    pub iq_sample_rate_hz: u32,
}

/// 64-bin RF spectrum snapshot used by [`crate::board::Board`] to drive `MAIN`'s
/// built-in LCD Band Scope (`MAIN AN3`) directly from live stereo I/Q streams.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RfScopeSpectrum {
    /// Center RF frequency of the I/Q passband in Hz.
    pub center_hz: u32,
    /// Total passband span in Hz (equal to the I/Q sample rate).
    pub span_hz: u32,
    /// FFT-shifted log-compressed ADC power bins (`0..=255`; bin `0` = `-span/2`, bin `32` = DC).
    pub bins: [u8; 64],
}

impl RfScopeSpectrum {
    /// Samples the smoothed 64-bin spectrum at RF frequency `freq_hz` for `MAIN AN3`.
    pub fn sample_adc(&self, freq_hz: u32) -> u8 {
        if self.span_hz == 0 {
            return 24;
        }
        let half = i64::from(self.span_hz) / 2;
        let df = i64::from(freq_hz) - i64::from(self.center_hz);
        if df < -half || df > half {
            return 24;
        }
        // Map [-half, +half] using exact 64-bin FFT spacing (bin 32 == DC == center_hz)
        let pos = ((df + half) as f64) * 64.0 / f64::from(self.span_hz);
        if pos >= 63.0 {
            return self.bins[63];
        }
        let idx = pos as usize;
        let frac = (pos - (idx as f64)) as f32;
        let a = f32::from(self.bins[idx]);
        let b = f32::from(self.bins[idx + 1]);
        (a + (b - a) * frac).clamp(0.0, 255.0) as u8
    }
}

/// Computes `MAIN AN3` RF scope ADC level (`0..=255`) from the unified virtual HF band
/// table shared with [`DspAudioEngine`] (`AudioScene::HfBand`).
#[allow(clippy::too_many_lines)]
pub fn virtual_hf_scope_adc(freq_hz: u32, sim_ms: u64) -> u8 {
    struct RfBeacon {
        freq_hz: u32,
        half_width_hz: u32,
        strength: u8,
    }
    const BEACONS: [RfBeacon; 33] = [
        // 80m
        RfBeacon {
            freq_hz: 3_530_000,
            half_width_hz: 800,
            strength: 150,
        },
        RfBeacon {
            freq_hz: 3_573_000,
            half_width_hz: 2_200,
            strength: 195,
        },
        RfBeacon {
            freq_hz: 3_850_000,
            half_width_hz: 2_600,
            strength: 145,
        },
        // 40m
        RfBeacon {
            freq_hz: 7_000_000,
            half_width_hz: 900,
            strength: 165,
        },
        RfBeacon {
            freq_hz: 7_028_000,
            half_width_hz: 700,
            strength: 185,
        },
        RfBeacon {
            freq_hz: 7_030_000,
            half_width_hz: 650,
            strength: 190,
        },
        RfBeacon {
            freq_hz: 7_040_000,
            half_width_hz: 650,
            strength: 145,
        },
        RfBeacon {
            freq_hz: 7_074_000,
            half_width_hz: 2_400,
            strength: 215,
        },
        RfBeacon {
            freq_hz: 7_185_000,
            half_width_hz: 2_800,
            strength: 175,
        },
        RfBeacon {
            freq_hz: 7_200_000,
            half_width_hz: 2_600,
            strength: 175,
        },
        // 30m
        RfBeacon {
            freq_hz: 10_106_000,
            half_width_hz: 700,
            strength: 155,
        },
        RfBeacon {
            freq_hz: 10_136_000,
            half_width_hz: 2_200,
            strength: 200,
        },
        // 20m
        RfBeacon {
            freq_hz: 14_028_000,
            half_width_hz: 700,
            strength: 180,
        },
        RfBeacon {
            freq_hz: 14_030_000,
            half_width_hz: 650,
            strength: 195,
        },
        RfBeacon {
            freq_hz: 14_030_550,
            half_width_hz: 500,
            strength: 165,
        },
        RfBeacon {
            freq_hz: 14_060_000,
            half_width_hz: 650,
            strength: 190,
        },
        RfBeacon {
            freq_hz: 14_074_000,
            half_width_hz: 2_500,
            strength: 225,
        },
        RfBeacon {
            freq_hz: 14_200_000,
            half_width_hz: 2_800,
            strength: 185,
        },
        RfBeacon {
            freq_hz: 14_201_200,
            half_width_hz: 450,
            strength: 170,
        },
        RfBeacon {
            freq_hz: 14_230_000,
            half_width_hz: 2_600,
            strength: 155,
        },
        RfBeacon {
            freq_hz: 14_250_000,
            half_width_hz: 2_600,
            strength: 165,
        },
        RfBeacon {
            freq_hz: 14_285_000,
            half_width_hz: 2_800,
            strength: 195,
        },
        // 17m
        RfBeacon {
            freq_hz: 18_080_000,
            half_width_hz: 700,
            strength: 150,
        },
        RfBeacon {
            freq_hz: 18_100_000,
            half_width_hz: 2_200,
            strength: 185,
        },
        RfBeacon {
            freq_hz: 18_130_000,
            half_width_hz: 2_500,
            strength: 145,
        },
        // 15m
        RfBeacon {
            freq_hz: 21_028_000,
            half_width_hz: 700,
            strength: 165,
        },
        RfBeacon {
            freq_hz: 21_074_000,
            half_width_hz: 2_400,
            strength: 205,
        },
        RfBeacon {
            freq_hz: 21_300_000,
            half_width_hz: 2_800,
            strength: 165,
        },
        // 10m & 6m
        RfBeacon {
            freq_hz: 28_028_000,
            half_width_hz: 700,
            strength: 155,
        },
        RfBeacon {
            freq_hz: 28_074_000,
            half_width_hz: 2_400,
            strength: 195,
        },
        RfBeacon {
            freq_hz: 28_400_000,
            half_width_hz: 2_800,
            strength: 180,
        },
        RfBeacon {
            freq_hz: 50_125_000,
            half_width_hz: 2_600,
            strength: 150,
        },
        RfBeacon {
            freq_hz: 50_313_000,
            half_width_hz: 2_400,
            strength: 200,
        },
    ];
    let mut hash = (freq_hz >> 7) ^ ((sim_ms >> 6) as u32);
    hash ^= hash >> 16;
    hash = hash.wrapping_mul(0x045d_9f3b);
    hash ^= hash >> 16;
    let mut level = 26 + (hash & 0x0f);

    for (i, b) in BEACONS.iter().enumerate() {
        let dist = freq_hz.abs_diff(b.freq_hz);
        let w = b.half_width_hz;
        if dist < w {
            let mut sig = (u32::from(b.strength) * (w - dist)) / w;
            let qsb = (((sim_ms >> 7) as u32).wrapping_add((i as u32) * 7)) & 0x0f;
            if sig > qsb {
                sig -= qsb;
            }
            if sig > level {
                level = sig;
            }
        }
    }
    level.min(255) as u8
}

/// Computes `(sin(x), cos(x))` in `#![no_std]` with double-precision minimax accuracy.
fn sin_cos_f64(mut x: f64) -> (f64, f64) {
    // Reduce x into [-PI, PI]
    x %= TAU;
    if x > PI {
        x -= TAU;
    } else if x < -PI {
        x += TAU;
    }
    // Fold into [-PI/2, PI/2] tracking cosine sign
    let cos_sign = if x > FRAC_PI_2 {
        x = PI - x;
        -1.0
    } else if x < -FRAC_PI_2 {
        x = -PI - x;
        -1.0
    } else {
        1.0
    };
    let x2 = x * x;
    // 11th-order Taylor polynomial on [-PI/2, PI/2]: error < 2e-9
    let s = x
        * (1.0
            + x2 * (-1.0 / 6.0
                + x2 * (1.0 / 120.0
                    + x2 * (-1.0 / 5_040.0 + x2 * (1.0 / 362_880.0 - x2 / 39_916_800.0)))));
    let c = cos_sign
        * (1.0
            + x2 * (-0.5
                + x2 * (1.0 / 24.0
                    + x2 * (-1.0 / 720.0 + x2 * (1.0 / 40_320.0 - x2 / 3_628_800.0)))));
    (s, c)
}

/// Fast `#![no_std]` `f32` square root via 3 Newton-Raphson iterations.
#[inline]
fn sqrt_f32(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    // IEEE-754 half-exponent initial guess: exact for powers of 4, never underflows for x < 1.0
    let guess_bits = (x.to_bits() >> 1).wrapping_add(0x1fc0_0000);
    let mut y = f32::from_bits(guess_bits);
    y = f32::midpoint(y, x / y);
    y = f32::midpoint(y, x / y);
    y = f32::midpoint(y, x / y);
    y
}

#[inline]
fn clamp_s24_from_f32(v: f32) -> i32 {
    let clamped = v.clamp(-1.0, 1.0);
    let scaled = clamped * S24_MAX_F32;
    (scaled + if scaled >= 0.0 { 0.5 } else { -0.5 }) as i32
}

#[inline]
fn f32_from_s24(v: i32) -> f32 {
    (v.clamp(-8_388_608, 8_388_607) as f32) * S24_INV_F32
}

/// Recursive quadrature oscillator (`4 muls + 2 adds` per sample, zero trig calls in hot loop).
#[derive(Clone, Copy, Debug)]
struct QuadOsc {
    c: f32,
    s: f32,
    dc: f32,
    ds: f32,
    freq_hz: f32,
    sample_rate: f32,
    renorm_ctr: u16,
}

impl QuadOsc {
    const fn new() -> Self {
        Self {
            c: 1.0,
            s: 0.0,
            dc: 1.0,
            ds: 0.0,
            freq_hz: 0.0,
            sample_rate: 0.0,
            renorm_ctr: 0,
        }
    }

    fn set_freq(&mut self, freq_hz: f32, sample_rate: f32) {
        if (freq_hz - self.freq_hz).abs() <= 0.05 && (sample_rate - self.sample_rate).abs() <= 0.5 {
            return;
        }
        self.freq_hz = freq_hz;
        self.sample_rate = sample_rate;
        let omega = TAU * f64::from(freq_hz) / f64::from(sample_rate);
        let (ds, dc) = sin_cos_f64(omega);
        self.dc = dc as f32;
        self.ds = ds as f32;
    }

    #[inline]
    fn step(&mut self) -> (f32, f32) {
        let c = self.c;
        let s = self.s;
        let nc = c * self.dc - s * self.ds;
        let ns = s * self.dc + c * self.ds;
        self.renorm_ctr = self.renorm_ctr.wrapping_add(1);
        if self.renorm_ctr.trailing_zeros() >= 8 {
            let mag2 = nc * nc + ns * ns;
            let inv = 0.5 * (3.0 - mag2);
            self.c = nc * inv;
            self.s = ns * inv;
        } else {
            self.c = nc;
            self.s = ns;
        }
        (c, s)
    }
}

/// Direct Form II Transposed biquad filter.
#[derive(Clone, Copy, Debug, Default)]
struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Biquad {
    /// 2nd-order Butterworth LPF at `3.4 kHz` for `96 kHz` sample rate (`Q = 1/sqrt(2)`).
    const fn lpf_3400_at_96k() -> Self {
        Self {
            b0: 0.010_664_561,
            b1: 0.021_329_122,
            b2: 0.010_664_561,
            a1: -1.687_360_8,
            a2: 0.730_019,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// Computes a 2nd-order Butterworth LPF (`Q = 1/sqrt(2)`) at `cutoff_hz` for `sample_rate_hz`.
    fn butterworth_lpf(cutoff_hz: f64, sample_rate_hz: f64) -> Self {
        let fc = cutoff_hz.clamp(200.0, sample_rate_hz * 0.44);
        let w0 = TAU * fc / sample_rate_hz;
        let (sin_w0, cos_w0) = sin_cos_f64(w0);
        // Q = 1/sqrt(2) => alpha = sin(w0) / sqrt(2)
        let alpha = sin_w0 * core::f64::consts::FRAC_1_SQRT_2;
        let a0_inv = 1.0 / (1.0 + alpha);
        let b1 = (1.0 - cos_w0) * a0_inv;
        let b0 = 0.5 * b1;
        let a1 = (-2.0 * cos_w0) * a0_inv;
        let a2 = (1.0 - alpha) * a0_inv;
        Self {
            b0: b0 as f32,
            b1: b1 as f32,
            b2: b0 as f32,
            a1: a1 as f32,
            a2: a2 as f32,
            z1: 0.0,
            z2: 0.0,
        }
    }

    const fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

/// Fixed-capacity circular `f32` ring buffer (`AUDIO_RING_CAP` = power of two).
struct FloatRing {
    buf: Box<[f32; AUDIO_RING_CAP]>,
    head: usize,
    tail: usize,
    count: usize,
}

impl FloatRing {
    fn new() -> Self {
        Self {
            buf: crate::alloc_array(0.0f32),
            head: 0,
            tail: 0,
            count: 0,
        }
    }

    fn clear(&mut self) {
        self.head = 0;
        self.tail = 0;
        self.count = 0;
    }

    #[inline]
    const fn len(&self) -> usize {
        self.count
    }

    #[inline]
    fn push_overwrite(&mut self, v: f32) {
        if self.count == AUDIO_RING_CAP {
            self.tail = (self.tail + 1) & AUDIO_RING_MASK;
            self.count -= 1;
        }
        self.buf[self.head] = v;
        self.head = (self.head + 1) & AUDIO_RING_MASK;
        self.count += 1;
    }

    fn push_slice(&mut self, src: &[f32]) -> usize {
        let free = AUDIO_RING_CAP - self.count;
        let n = src.len().min(free);
        for &v in &src[..n] {
            self.buf[self.head] = v;
            self.head = (self.head + 1) & AUDIO_RING_MASK;
        }
        self.count += n;
        n
    }

    #[inline]
    fn pop(&mut self) -> Option<f32> {
        if self.count == 0 {
            return None;
        }
        let v = self.buf[self.tail];
        self.tail = (self.tail + 1) & AUDIO_RING_MASK;
        self.count -= 1;
        Some(v)
    }

    fn drain_into(&mut self, dst: &mut [f32]) -> usize {
        let n = dst.len().min(self.count);
        for slot in &mut dst[..n] {
            *slot = self.buf[self.tail];
            self.tail = (self.tail + 1) & AUDIO_RING_MASK;
        }
        self.count -= n;
        n
    }
}

/// Computes the exact FT-891 RX LO offset `K_LO` (Hz) for `f_IF = 24_000 + K_LO - (f_RF - f_VFO)`.
///
/// Accounts for live `SHIFT` (`rx_if_shift_hz` from DSP opcode `0x41`) so turning
/// `SHIFT` slides the IF passband across `24 kHz` while DSP Mix 3 preserves pitch.
#[inline]
pub const fn compute_rx_k_lo_hz(rx_mode: u8, rx_if_shift_hz: Option<i32>, cw_pitch_hz: u16) -> i32 {
    match rx_mode {
        // USB, RTTY-U, DATA-U: MAIN sends 0x41 = +150 + user_shift/10 (0 is valid at SHIFT=-1500 Hz)
        0 | 8 | 9 => match rx_if_shift_hz {
            Some(sh) => sh,
            None => 1_500,
        },
        // LSB, RTTY-L, DATA-L: MAIN sends 0x41 = -150 - user_shift/10 (0 is valid at SHIFT=+1500 Hz)
        1 | 3 | 4 => match rx_if_shift_hz {
            Some(sh) => sh,
            None => -1_500,
        },
        // CW-U: MAIN sends 0x41 = +cw_pitch/10 + user_shift/10 (0 is valid at SHIFT=-cw_pitch)
        7 => match rx_if_shift_hz {
            Some(sh) => sh - (cw_pitch_hz as i32),
            None => 0,
        },
        // CW-L: MAIN sends 0x41 = -cw_pitch/10 - user_shift/10 (0 is valid at SHIFT=+cw_pitch)
        2 => match rx_if_shift_hz {
            Some(sh) => sh + (cw_pitch_hz as i32),
            None => 0,
        },
        // AM (5), FM (6), others
        _ => 0,
    }
}

/// Morse code pattern lookup (`1` = dit, `3` = dah, space = word gap).
fn morse_for_ascii(ch: u8) -> &'static [u8] {
    match ch {
        b'A' => b".-",
        b'B' => b"-...",
        b'C' => b"-.-.",
        b'D' => b"-..",
        b'E' => b".",
        b'F' => b"..-.",
        b'G' => b"--.",
        b'H' => b"....",
        b'I' => b"..",
        b'J' => b".---",
        b'K' => b"-.-",
        b'L' => b".-..",
        b'M' => b"--",
        b'N' => b"-.",
        b'O' => b"---",
        b'P' => b".--.",
        b'Q' => b"--.-",
        b'R' => b".-.",
        b'S' => b"...",
        b'T' => b"-",
        b'U' => b"..-",
        b'V' => b"...-",
        b'W' => b".--",
        b'X' => b"-..-",
        b'Y' => b"-.--",
        b'Z' => b"--..",
        b'0' => b"-----",
        b'1' => b".----",
        b'2' => b"..---",
        b'3' => b"...--",
        b'4' => b"....-",
        b'5' => b".....",
        b'6' => b"-....",
        b'7' => b"--...",
        b'8' => b"---..",
        b'9' => b"----.",
        _ => b"",
    }
}

/// Encodes an ASCII beacon message into unit-dit key states (1 bit per dit slot, up to 512 dits).
struct MorseBeacon {
    rf_hz: u32,
    amp: f32,
    dit_samples: u32,
    bits: [u8; 64],
    total_dits: u32,
    sample_pos: u32,
    env: f32,
    osc: QuadOsc,
}

impl MorseBeacon {
    fn new(rf_hz: u32, amp: f32, wpm: u32, text: &[u8]) -> Self {
        let mut bits = [0u8; 64];
        let mut cursor = 0u32;
        let mut set_dits = |count: u32, on: bool| {
            for _ in 0..count {
                if cursor < 512 {
                    if on {
                        bits[(cursor >> 3) as usize] |= 1u8 << (cursor & 7);
                    }
                    cursor += 1;
                }
            }
        };
        for &ch in text {
            if ch == b' ' {
                set_dits(4, false); // +3 trailing inter-char = 7 dits word space
                continue;
            }
            let pat = morse_for_ascii(ch.to_ascii_uppercase());
            for &sym in pat {
                set_dits(if sym == b'-' { 3 } else { 1 }, true);
                set_dits(1, false);
            }
            set_dits(2, false); // +1 trailing intra-char = 3 dits char space
        }
        set_dits(10, false); // pause before repeating
        let dit_samples = ((DSP_AUDIO_SAMPLE_RATE as u64) * 12 / (wpm.max(5) as u64 * 10)) as u32;
        Self {
            rf_hz,
            amp,
            dit_samples: dit_samples.max(960),
            bits,
            total_dits: cursor.max(1),
            sample_pos: 0,
            env: 0.0,
            osc: QuadOsc::new(),
        }
    }

    #[inline]
    fn is_key_down(&self, dit_idx: u32) -> bool {
        let idx = dit_idx % self.total_dits;
        (self.bits[(idx >> 3) as usize] & (1u8 << (idx & 7))) != 0
    }

    #[inline]
    fn sample_if(&mut self, if_hz: f32) -> f32 {
        let dit_idx = self.sample_pos / self.dit_samples;
        self.sample_pos += 1;
        if self.sample_pos >= self.total_dits.saturating_mul(self.dit_samples) {
            self.sample_pos = 0;
        }
        let target = if self.is_key_down(dit_idx) { 1.0 } else { 0.0 };
        // ~4 ms raised-exponential key-click shaping at 96 kHz
        self.env += (target - self.env) * 0.008;
        if self.env < 1e-4 {
            return 0.0;
        }
        self.osc.set_freq(if_hz, DSP_AUDIO_SAMPLE_RATE as f32);
        let (c, _) = self.osc.step();
        c * self.env * self.amp
    }
}

/// Synthetic multi-formant SSB voice-cadence generator (analytic `I/Q` onto 24 kHz IF).
///
/// Produces a natural syllabic cadence of three vocal formants (`350..2400 Hz`)
/// modulated as true single-sideband (USB or LSB), so tuning across the signal
/// demonstrates realistic SSB pitch shift and opposite-sideband rejection.
struct SyntheticSsbStation {
    rf_hz: u32,
    upper_sideband: bool,
    amp: f32,
    sample_ctr: u32,
    f0_osc: QuadOsc,
    f1_osc: QuadOsc,
    f2_osc: QuadOsc,
    f3_osc: QuadOsc,
    carrier_osc: QuadOsc,
}

impl SyntheticSsbStation {
    fn new(rf_hz: u32, upper_sideband: bool, amp: f32) -> Self {
        Self {
            rf_hz,
            upper_sideband,
            amp,
            sample_ctr: 0,
            f0_osc: QuadOsc::new(),
            f1_osc: QuadOsc::new(),
            f2_osc: QuadOsc::new(),
            f3_osc: QuadOsc::new(),
            carrier_osc: QuadOsc::new(),
        }
    }

    #[inline]
    fn sample_if(&mut self, carrier_if_hz: f32) -> f32 {
        // 2.4-second repeating 8-syllable speech cadence (300 ms per syllable)
        const SYLLABLES: [(f32, f32, f32, f32); 8] = [
            (480.0, 1_150.0, 2_250.0, 0.90), // "CQ"
            (620.0, 1_650.0, 2_400.0, 0.85), // "twenty"
            (0.0, 0.0, 0.0, 0.0),            // short breath
            (540.0, 1_300.0, 2_100.0, 0.95), // "meters"
            (410.0, 1_950.0, 2_450.0, 0.80), // "N1RWJ"
            (680.0, 1_100.0, 2_300.0, 0.90), // "portable"
            (500.0, 1_550.0, 2_200.0, 0.75), // "over"
            (0.0, 0.0, 0.0, 0.0),            // pause
        ];
        let pos = self.sample_ctr;
        self.sample_ctr = self.sample_ctr.wrapping_add(1);
        let syl_len = 28_800u32; // 300 ms @ 96 kHz
        let syl_idx = ((pos / syl_len) as usize) & 7;
        let in_syl = pos % syl_len;
        let (f1, f2, f3, peak) = SYLLABLES[syl_idx];
        if peak <= 0.0 {
            return 0.0;
        }
        // Smooth syllable envelope (40 ms attack, 60 ms decay, silent gap at end)
        let env = if in_syl < 3_840 {
            (in_syl as f32) / 3_840.0
        } else if in_syl < 18_000 {
            1.0
        } else if in_syl < 24_000 {
            1.0 - ((in_syl - 18_000) as f32) / 6_000.0
        } else {
            return 0.0;
        };

        // Subtle fundamental pitch glide across the phrase
        let glide = 1.0 + 0.06 * ((in_syl as f32) / (syl_len as f32));
        let sr = DSP_AUDIO_SAMPLE_RATE as f32;
        self.f0_osc.set_freq(240.0 * glide, sr);
        self.f1_osc.set_freq(f1 * glide, sr);
        self.f2_osc.set_freq(f2 * glide, sr);
        self.f3_osc.set_freq(f3, sr);

        let (c0, s0) = self.f0_osc.step();
        let (c1, s1) = self.f1_osc.step();
        let (c2, s2) = self.f2_osc.step();
        let (c3, s3) = self.f3_osc.step();

        // Positive-frequency analytic baseband voice signal (I, Q)
        let i_bb = (0.30 * c0 + 0.42 * c1 + 0.20 * c2 + 0.08 * c3) * env * peak;
        let q_bb = (0.30 * s0 + 0.42 * s1 + 0.20 * s2 + 0.08 * s3) * env * peak;

        self.carrier_osc.set_freq(carrier_if_hz, sr);
        let (cc, cs) = self.carrier_osc.step();
        // Spectral inversion in FT-891 3rd IF:
        // USB (+f_m RF -> f_carrier_IF - f_m) => I*cos + Q*sin
        // LSB (-f_m RF -> f_carrier_IF + f_m) => I*cos - Q*sin
        let ssb = if self.upper_sideband {
            i_bb * cc + q_bb * cs
        } else {
            i_bb * cc - q_bb * cs
        };
        ssb * self.amp
    }
}

/// 2nd-order all-pass stage `H(z) = (z^-2 - c) / (1 - c*z^-2)` for IIR Hilbert pair.
#[derive(Clone, Copy, Debug)]
struct Allpass2 {
    c: f32,
    x1: f32,
    x2: f32,
    y1: f32,
    y2: f32,
}

impl Allpass2 {
    const fn new(c: f32) -> Self {
        Self {
            c,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    const fn reset(&mut self) {
        self.x1 = 0.0;
        self.x2 = 0.0;
        self.y1 = 0.0;
        self.y2 = 0.0;
    }

    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        let y = self.c * (self.y2 - x) + self.x2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }
}

/// 4+4 IIR all-pass phase-splitting Hilbert transformer at `48 kHz` (`>45 dB` sideband
/// rejection across `100 Hz..18 kHz`) for modulating external host WAV/voice clips
/// onto the `24 kHz` 3rd IF as true SSB.
struct Hilbert48k {
    branch_a: [Allpass2; 4],
    branch_b: [Allpass2; 4],
    a_delay: f32,
    prev_i: f32,
    prev_q: f32,
    cur_i: f32,
    cur_q: f32,
    sub_phase: bool,
    carrier_osc: QuadOsc,
}

impl Hilbert48k {
    const COEFF_A: [f32; 4] = [0.479_400_87, 0.876_218_5, 0.976_597_6, 0.997_499_2];
    const COEFF_B: [f32; 4] = [0.161_758_5, 0.733_028_95, 0.945_349_7, 0.990_599_16];

    const fn new() -> Self {
        Self {
            branch_a: [
                Allpass2::new(Self::COEFF_A[0]),
                Allpass2::new(Self::COEFF_A[1]),
                Allpass2::new(Self::COEFF_A[2]),
                Allpass2::new(Self::COEFF_A[3]),
            ],
            branch_b: [
                Allpass2::new(Self::COEFF_B[0]),
                Allpass2::new(Self::COEFF_B[1]),
                Allpass2::new(Self::COEFF_B[2]),
                Allpass2::new(Self::COEFF_B[3]),
            ],
            a_delay: 0.0,
            prev_i: 0.0,
            prev_q: 0.0,
            cur_i: 0.0,
            cur_q: 0.0,
            sub_phase: false,
            carrier_osc: QuadOsc::new(),
        }
    }

    fn reset(&mut self) {
        for s in &mut self.branch_a {
            s.reset();
        }
        for s in &mut self.branch_b {
            s.reset();
        }
        self.a_delay = 0.0;
        self.prev_i = 0.0;
        self.prev_q = 0.0;
        self.cur_i = 0.0;
        self.cur_q = 0.0;
        self.sub_phase = false;
    }

    #[inline]
    fn push_48k(&mut self, x: f32) {
        let mut a = x;
        for st in &mut self.branch_a {
            a = st.process(a);
        }
        let q = self.a_delay;
        self.a_delay = a;

        let mut b = x;
        for st in &mut self.branch_b {
            b = st.process(b);
        }
        // Branch A (with 1-sample delay) lags Branch B by 90 deg -> (I, Q) = (B, Q_delayed_A)
        // gives positive-frequency analytic signal I + j*Q for cos(w*t) input.
        self.prev_i = self.cur_i;
        self.prev_q = self.cur_q;
        self.cur_i = b;
        self.cur_q = q;
    }

    /// Produces one `96 kHz` IF sample from the `48 kHz` external RX voice ring.
    #[inline]
    fn next_96k_if(
        &mut self,
        ring: &mut FloatRing,
        carrier_if_hz: f32,
        upper_sideband: bool,
    ) -> f32 {
        if !self.sub_phase {
            if let Some(x) = ring.pop() {
                self.push_48k(x);
            } else {
                self.push_48k(0.0);
            }
            self.sub_phase = true;
            let i = f32::midpoint(self.prev_i, self.cur_i);
            let q = f32::midpoint(self.prev_q, self.cur_q);
            self.carrier_osc
                .set_freq(carrier_if_hz, DSP_AUDIO_SAMPLE_RATE as f32);
            let (cc, cs) = self.carrier_osc.step();
            return if upper_sideband {
                i * cc + q * cs
            } else {
                i * cc - q * cs
            };
        }
        self.sub_phase = false;
        self.carrier_osc
            .set_freq(carrier_if_hz, DSP_AUDIO_SAMPLE_RATE as f32);
        let (cc, cs) = self.carrier_osc.step();
        if upper_sideband {
            self.cur_i * cc + self.cur_q * cs
        } else {
            self.cur_i * cc - self.cur_q * cs
        }
    }
}

/// Coherent `96 kHz` TX `slot1` 3rd-IF monitor demodulator -> `48 kHz` AF `f32`.
struct TxIfDemodulator {
    lo_osc: QuadOsc,
    lpf1: Biquad,
    lpf2: Biquad,
    am_i_lpf: Biquad,
    am_q_lpf: Biquad,
    am_dc: f32,
    am_phase: u8,
    decim_phase: bool,
    // Rolling 1024-sample window (~10.7 ms) peak & RMS telemetry
    win_count: u32,
    win_peak: f32,
    win_sq_sum: f32,
    pub last_peak: f32,
    pub last_rms: f32,
}

impl TxIfDemodulator {
    const fn new() -> Self {
        Self {
            lo_osc: QuadOsc::new(),
            lpf1: Biquad::lpf_3400_at_96k(),
            lpf2: Biquad::lpf_3400_at_96k(),
            am_i_lpf: Biquad::lpf_3400_at_96k(),
            am_q_lpf: Biquad::lpf_3400_at_96k(),
            am_dc: 0.0,
            am_phase: 0,
            decim_phase: false,
            win_count: 0,
            win_peak: 0.0,
            win_sq_sum: 0.0,
            last_peak: 0.0,
            last_rms: 0.0,
        }
    }

    fn reset(&mut self) {
        self.lpf1.reset();
        self.lpf2.reset();
        self.am_i_lpf.reset();
        self.am_q_lpf.reset();
        self.am_dc = 0.0;
        self.am_phase = 0;
        self.decim_phase = false;
        self.win_count = 0;
        self.win_peak = 0.0;
        self.win_sq_sum = 0.0;
        self.last_peak = 0.0;
        self.last_rms = 0.0;
    }

    /// Consumes one `96 kHz` `slot1` TX IF sample (`-1.0..=1.0`); returns `Some(af_48k)` every 2nd sample.
    #[inline]
    fn step_96k(&mut self, s1: f32, params: &RadioAudioParams) -> Option<f32> {
        let abs = s1.abs();
        if abs > self.win_peak {
            self.win_peak = abs;
        }
        self.win_sq_sum += s1 * s1;
        self.win_count += 1;
        if self.win_count >= 1024 {
            self.last_peak = self.win_peak;
            self.last_rms = sqrt_f32(self.win_sq_sum / 1024.0);
            self.win_count = 0;
            self.win_peak = 0.0;
            self.win_sq_sum = 0.0;
        }

        let af_96k = match params.tx_mode {
            // AM: Fs/4 quadrature envelope detector + DC blocker
            5 => {
                let (lo_i, lo_q) = match self.am_phase & 3 {
                    0 => (1.0f32, 0.0f32),
                    1 => (0.0f32, 1.0f32),
                    2 => (-1.0f32, 0.0f32),
                    _ => (0.0f32, -1.0f32),
                };
                self.am_phase = self.am_phase.wrapping_add(1);
                let i = self.am_i_lpf.process(s1 * lo_i);
                let q = self.am_q_lpf.process(s1 * lo_q);
                let env = sqrt_f32(i * i + q * q) * 2.0;
                self.am_dc += (env - self.am_dc) * 0.0005;
                (env - self.am_dc) * 1.5
            }
            // CW (2, 7): coherent heterodyne offset by cw_pitch_hz
            2 | 7 => {
                let shift = params.tx_if_shift_hz.unwrap_or(0) as f32;
                let fc =
                    THIRD_IF_CENTER_HZ - shift + f32::from(params.cw_pitch_hz.clamp(300, 1_050));
                self.lo_osc.set_freq(fc, DSP_AUDIO_SAMPLE_RATE as f32);
                let (c, _) = self.lo_osc.step();
                let y = self.lpf2.process(self.lpf1.process(s1 * c * 4.0));
                y.clamp(-1.0, 1.0)
            }
            // SSB / DATA / CESSB (0, 1, 3, 4, 8, 9, default): coherent product detector at f_c
            _ => {
                let shift = match params.tx_if_shift_hz {
                    Some(sh) => sh as f32,
                    None if matches!(params.tx_mode, 1 | 3 | 4) => -1_500.0,
                    None => 1_500.0,
                };
                let fc = THIRD_IF_CENTER_HZ + shift;
                self.lo_osc.set_freq(fc, DSP_AUDIO_SAMPLE_RATE as f32);
                let (c, _) = self.lo_osc.step();
                // Multiply by 2.0 to recover coherent baseband amplitude after cos^2 mixing
                let y = self.lpf2.process(self.lpf1.process(s1 * c * 2.0));
                y.clamp(-1.0, 1.0)
            }
        };

        self.decim_phase = !self.decim_phase;
        if self.decim_phase { Some(af_96k) } else { None }
    }
}

/// Capacity of the complex stereo RX I/Q ring buffer (`16,384` complex `(I, Q)` frames).
pub const IQ_RING_CAP: usize = 16_384;
const IQ_RING_MASK: usize = IQ_RING_CAP - 1;

/// Synthetic 4-signal 8-FSK FT8 sub-band generator (`6.25 Hz` tone spacing, `160 ms` symbols,
/// `12.64 s` TX / `2.36 s` pause cycle) active on standard HF/6m FT8 dial frequencies.
struct SyntheticFt8Subband {
    sample_ctr: u32,
    oscs: [QuadOsc; 4],
}

impl SyntheticFt8Subband {
    const DIAL_FREQS: [u32; 8] = [
        3_573_000, 7_074_000, 10_136_000, 14_074_000, 18_100_000, 21_074_000, 28_074_000,
        50_313_000,
    ];
    const COSTAS: [u8; 7] = [3, 1, 4, 0, 6, 5, 2];

    const fn new() -> Self {
        Self {
            sample_ctr: 0,
            oscs: [
                QuadOsc::new(),
                QuadOsc::new(),
                QuadOsc::new(),
                QuadOsc::new(),
            ],
        }
    }

    #[inline]
    fn sample_if(&mut self, vfo_hz: i64, base_if: f32) -> f32 {
        const OFFSETS: [f32; 4] = [680.0, 1_140.0, 1_590.0, 2_050.0];
        const AMPS: [f32; 4] = [0.042, 0.055, 0.036, 0.048];
        let mut found_offset = None;
        for &dial in &Self::DIAL_FREQS {
            let df = i64::from(dial) - vfo_hz;
            if (-12_000..=12_000).contains(&df) {
                found_offset = Some(df);
                break;
            }
        }
        let Some(df) = found_offset else {
            return 0.0;
        };

        // 15-second FT8 cycle @ 96 kHz = 1,440,000 samples; 79 symbols * 15,360 = 1,213,440
        let pos = self.sample_ctr;
        self.sample_ctr = (self.sample_ctr + 1) % 1_440_000;
        if pos >= 1_213_440 {
            return 0.0;
        }
        let sym = pos / 15_360; // 0..79
        let in_sym = pos % 15_360;
        // Soft 5 ms symbol edge envelope
        let env = if in_sym < 480 {
            (in_sym as f32) / 480.0
        } else if in_sym > 14_880 {
            ((15_360 - in_sym) as f32) / 480.0
        } else {
            1.0
        };

        let sr = DSP_AUDIO_SAMPLE_RATE as f32;
        let dial_if = base_if - (df as f32);
        let mut sum = 0.0f32;
        for (i, osc) in self.oscs.iter_mut().enumerate() {
            let tone = if sym < 7 {
                Self::COSTAS[sym as usize]
            } else if (36..43).contains(&sym) {
                Self::COSTAS[(sym - 36) as usize]
            } else if sym >= 72 {
                Self::COSTAS[(sym - 72) as usize]
            } else {
                // Deterministic pseudo-random 8-FSK payload symbol per station
                let h = sym
                    .wrapping_mul(2_654_435_761)
                    .wrapping_add((i as u32).wrapping_mul(0x9e37_79b9));
                ((h >> 24) & 7) as u8
            };
            // FT8 is always USB (+offset RF -> dial_if - offset in inverted 3rd IF)
            let tone_hz = dial_if - (OFFSETS[i] + f32::from(tone) * 6.25);
            osc.set_freq(tone_hz, sr);
            let (c, _) = osc.step();
            sum += c * AMPS[i];
        }
        sum * env
    }
}

/// Real-time complex stereo I/Q ring buffer, arbitrary-rate resampler (`4..192 kHz` → `96 kHz`),
/// FT-891 inverted 24 kHz 3rd-IF mixer, and 64-point Hann-windowed radix-2 FFT for `MAIN AN3`.
struct RxIqEngine {
    buf: Box<[(f32, f32); IQ_RING_CAP]>,
    head: usize,
    tail: usize,
    count: usize,
    center_hz: u32,
    sample_rate_hz: u32,
    swap_iq: bool,
    step_per_96k: f64,
    frac: f64,
    prev_i: f32,
    prev_q: f32,
    cur_i: f32,
    cur_q: f32,
    filt_i: f32,
    filt_q: f32,
    tune_osc: QuadOsc,
    ch_lpf_i1: Biquad,
    ch_lpf_i2: Biquad,
    ch_lpf_q1: Biquad,
    ch_lpf_q2: Biquad,
    if_osc: QuadOsc,
    active_hold: u32,
    // 64-point FFT scope analyzer
    fft_in: [(f32, f32); 64],
    fft_pos: usize,
    hann: [f32; 64],
    scope_bins_f32: [f32; 64],
    scope_valid: bool,
}

impl RxIqEngine {
    fn new() -> Self {
        let mut hann = [0.0f32; 64];
        for (k, slot) in hann.iter_mut().enumerate() {
            let (_, c) = sin_cos_f64(TAU * (k as f64) / 64.0);
            *slot = (0.5 * (1.0 - c)) as f32;
        }
        let ch_lpf = Biquad::butterworth_lpf(6_000.0, 48_000.0);
        Self {
            buf: crate::alloc_array((0.0f32, 0.0f32)),
            head: 0,
            tail: 0,
            count: 0,
            center_hz: 14_030_000,
            sample_rate_hz: 48_000,
            swap_iq: false,
            step_per_96k: 0.5,
            frac: 0.0,
            prev_i: 0.0,
            prev_q: 0.0,
            cur_i: 0.0,
            cur_q: 0.0,
            filt_i: 0.0,
            filt_q: 0.0,
            tune_osc: QuadOsc::new(),
            ch_lpf_i1: ch_lpf,
            ch_lpf_i2: ch_lpf,
            ch_lpf_q1: ch_lpf,
            ch_lpf_q2: ch_lpf,
            if_osc: QuadOsc::new(),
            active_hold: 0,
            fft_in: [(0.0, 0.0); 64],
            fft_pos: 0,
            hann,
            scope_bins_f32: [24.0; 64],
            scope_valid: false,
        }
    }

    fn set_config(&mut self, center_hz: u32, sample_rate_hz: u32, swap_iq: bool) {
        let sr = sample_rate_hz.clamp(4_000, 192_000);
        if self.sample_rate_hz != sr {
            self.sample_rate_hz = sr;
            self.step_per_96k = f64::from(sr) / f64::from(DSP_AUDIO_SAMPLE_RATE);
            self.frac = 0.0;
            self.fft_pos = 0;
            let ch_lpf = Biquad::butterworth_lpf(6_000.0, f64::from(sr));
            self.ch_lpf_i1 = ch_lpf;
            self.ch_lpf_i2 = ch_lpf;
            self.ch_lpf_q1 = ch_lpf;
            self.ch_lpf_q2 = ch_lpf;
            self.tune_osc = QuadOsc::new();
        }
        if self.center_hz != center_hz {
            self.center_hz = center_hz;
            self.scope_bins_f32.fill(24.0);
        }
        self.swap_iq = swap_iq;
    }

    fn clear(&mut self) {
        self.head = 0;
        self.tail = 0;
        self.count = 0;
        self.frac = 0.0;
        self.prev_i = 0.0;
        self.prev_q = 0.0;
        self.cur_i = 0.0;
        self.cur_q = 0.0;
        self.filt_i = 0.0;
        self.filt_q = 0.0;
        self.ch_lpf_i1.reset();
        self.ch_lpf_i2.reset();
        self.ch_lpf_q1.reset();
        self.ch_lpf_q2.reset();
        self.tune_osc = QuadOsc::new();
        self.active_hold = 0;
        self.fft_pos = 0;
        self.scope_bins_f32.fill(24.0);
        self.scope_valid = false;
    }

    fn push_interleaved(&mut self, iq_pairs: &[f32]) -> usize {
        let frames = iq_pairs.len() / 2;
        let free = IQ_RING_CAP - self.count;
        let n = frames.min(free);
        for k in 0..n {
            let i = iq_pairs[k * 2];
            let q = if self.swap_iq {
                -iq_pairs[k * 2 + 1]
            } else {
                iq_pairs[k * 2 + 1]
            };
            self.buf[self.head] = (i, q);
            self.head = (self.head + 1) & IQ_RING_MASK;
            self.fft_in[self.fft_pos] = (i, q);
            self.fft_pos += 1;
            if self.fft_pos == 64 {
                self.fft_pos = 0;
                self.update_fft_scope();
            }
        }
        self.count += n;
        if n > 0 {
            self.active_hold = DSP_AUDIO_SAMPLE_RATE / 2; // 0.5s grace window
        }
        n
    }

    fn update_fft_scope(&mut self) {
        let mut re = [0.0f32; 64];
        let mut im = [0.0f32; 64];
        // Bit-reversal permutation + Hann window
        for k in 0..64usize {
            let rev = k.reverse_bits() >> (usize::BITS - 6);
            let w = self.hann[k];
            re[rev] = self.fft_in[k].0 * w;
            im[rev] = self.fft_in[k].1 * w;
        }
        // In-place radix-2 Cooley-Tukey 64-point FFT
        let mut size = 2usize;
        while size <= 64 {
            let half = size >> 1;
            let step_angle = -TAU / (size as f64);
            for start in (0..64).step_by(size) {
                for j in 0..half {
                    let (ws, wc) = sin_cos_f64(step_angle * (j as f64));
                    let wr = wc as f32;
                    let wi = ws as f32;
                    let u_idx = start + j;
                    let v_idx = u_idx + half;
                    let tr = wr * re[v_idx] - wi * im[v_idx];
                    let ti = wr * im[v_idx] + wi * re[v_idx];
                    re[v_idx] = re[u_idx] - tr;
                    im[v_idx] = im[u_idx] - ti;
                    re[u_idx] += tr;
                    im[u_idx] += ti;
                }
            }
            size <<= 1;
        }
        // FFT-shift into 64 bins: bin 0 = -Fs/2, bin 32 = DC, bin 63 = +Fs/2
        for (k, bin) in self.scope_bins_f32.iter_mut().enumerate() {
            let src = (k + 32) & 63;
            let mag = sqrt_f32(re[src] * re[src] + im[src] * im[src]) * (1.0 / 16.0);
            // Smooth log-like compression using fast fourth-root curve:
            // noise (~0.002) -> ~28, S5 (~0.05) -> ~115, S9+ (~0.5) -> ~225
            let root = sqrt_f32(sqrt_f32(mag.max(0.0)));
            let adc = (24.0 + root * 225.0).clamp(24.0, 248.0);
            *bin = *bin * 0.72 + adc * 0.28;
        }
        self.scope_valid = true;
    }

    fn scope_spectrum(&self) -> Option<RfScopeSpectrum> {
        if !self.scope_valid || (self.count == 0 && self.active_hold == 0) {
            return None;
        }
        let mut bins = [24u8; 64];
        for (dst, &v) in bins.iter_mut().zip(self.scope_bins_f32.iter()) {
            *dst = v.clamp(0.0, 255.0) as u8;
        }
        Some(RfScopeSpectrum {
            center_hz: self.center_hz,
            span_hz: self.sample_rate_hz,
            bins,
        })
    }

    #[inline]
    fn pop_frame(&mut self) -> Option<(f32, f32)> {
        if self.count == 0 {
            return None;
        }
        let v = self.buf[self.tail];
        self.tail = (self.tail + 1) & IQ_RING_MASK;
        self.count -= 1;
        Some(v)
    }

    /// Produces one `96 kHz` 24 kHz-centered 3rd-IF sample from the stereo I/Q stream,
    /// or `None` when no I/Q stream is active.
    #[inline]
    fn next_96k_if(&mut self, vfo_hz: u32, base_if: f32) -> Option<f32> {
        if self.count == 0 {
            if self.active_hold > 0 {
                self.active_hold -= 1;
                return Some(0.0);
            }
            return None;
        }
        self.active_hold = DSP_AUDIO_SAMPLE_RATE / 2;

        let df_tune = i64::from(vfo_hz) - i64::from(self.center_hz);
        let in_band = df_tune.abs() <= i64::from(self.sample_rate_hz) / 2 + 6_000;
        let iq_sr = self.sample_rate_hz as f32;

        // Stage 1: Run DDC shift + 4th-order 6 kHz channel LPF at the input sample rate
        // BEFORE any decimation so wide 192 kHz recordings never alias out-of-band stations.
        self.tune_osc.set_freq(df_tune as f32, iq_sr);
        self.frac += self.step_per_96k;
        while self.frac >= 1.0 {
            self.frac -= 1.0;
            self.prev_i = self.cur_i;
            self.prev_q = self.cur_q;
            if let Some((ni, nq)) = self.pop_frame() {
                let (ct, st) = self.tune_osc.step();
                let i_bb = ni * ct + nq * st;
                let q_bb = nq * ct - ni * st;
                self.cur_i = self.ch_lpf_i2.process(self.ch_lpf_i1.process(i_bb));
                self.cur_q = self.ch_lpf_q2.process(self.ch_lpf_q1.process(q_bb));
            }
        }

        if !in_band {
            return Some(0.0);
        }

        let t = self.frac as f32;
        let mut i_ch = self.prev_i + (self.cur_i - self.prev_i) * t;
        let mut q_ch = self.prev_q + (self.cur_q - self.prev_q) * t;

        // Gentle anti-imaging smoothing when upsampling narrowband I/Q (e.g. 12-20 kHz KiwiSDR)
        if self.sample_rate_hz <= 24_000 {
            self.filt_i += (i_ch - self.filt_i) * 0.45;
            self.filt_q += (q_ch - self.filt_q) * 0.45;
            i_ch = self.filt_i;
            q_ch = self.filt_q;
        }

        // Stage 2: Upconvert channelized baseband to FT-891 inverted 24 kHz 3rd IF (base_if):
        // RF f_vfo + delta -> base_if - delta = Re{ conj(i_ch + j*q_ch) * exp(+j*2*pi*base_if*t) }
        self.if_osc.set_freq(base_if, DSP_AUDIO_SAMPLE_RATE as f32);
        let (ci, si) = self.if_osc.step();
        Some((i_ch * ci + q_ch * si) * 0.65)
    }
}

/// Complete `#![no_std]` `McASP0` 96 kHz ↔ Host 48 kHz audio bridge with built-in
/// virtual HF 24 kHz 3rd-IF synthesizer, stereo SDR I/Q mixer, and coherent TX IF monitor.
pub struct DspAudioEngine {
    enabled: bool,
    scene: AudioScene,
    noise_amp: f32,
    qrn_enabled: bool,
    tx_monitor_enabled: bool,
    params: RadioAudioParams,

    // PRNG, QSB fading & QRN impulse timer
    rng: u64,
    qsb_ctr: u32,
    qrn_countdown: u32,
    qrn_burst_rem: u8,

    // Virtual HF band stations (unified with virtual_hf_scope_adc)
    beacons: [MorseBeacon; 11],
    pileup: [MorseBeacon; 3],
    ssb_stations: [SyntheticSsbStation; 9],
    ft8_subband: SyntheticFt8Subband,
    qrm_osc: QuadOsc,
    bench_tone1: QuadOsc,
    bench_tone2: QuadOsc,
    bench_qrm: QuadOsc,

    // External 48 kHz WAV/voice -> 24 kHz SSB IF modulator
    hilbert: Hilbert48k,
    rx_voice_ring: FloatRing,
    rx_voice_tail_rem: u16,

    // Optional real stereo SDR I/Q input (lazy-allocated on first use)
    rx_iq: Option<Box<RxIqEngine>>,

    // 48 kHz -> 96 kHz TX mic interpolator & ring
    mic_ring: FloatRing,
    mic_prev: f32,
    mic_cur: f32,
    mic_sub_phase: bool,

    // 96 kHz -> 48 kHz RX AF output decimator & ring
    tx_out_ring: FloatRing,
    rx_af_prev: f32,
    rx_af_decim_phase: bool,

    // TX slot1 IF monitor demodulator + telemetry
    tx_demod: TxIfDemodulator,

    // Rolling RX IF RMS window (1024 samples)
    rx_win_count: u32,
    rx_win_sq_sum: f32,
    rx_last_rms: f32,
}

impl Default for DspAudioEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl DspAudioEngine {
    /// Creates a new audio engine (disabled by default so boot/CI behavior is unaffected).
    pub fn new() -> Self {
        Self {
            enabled: false,
            scene: AudioScene::HfBand,
            noise_amp: 0.008,
            qrn_enabled: false,
            tx_monitor_enabled: true,
            params: RadioAudioParams::default(),
            rng: 0x9e37_79b9_7f4a_7c15,
            qsb_ctr: 0,
            qrn_countdown: 8_000,
            qrn_burst_rem: 0,
            beacons: [
                MorseBeacon::new(3_530_000, 0.065, 18, b"CQ 80M DE W1AW K "),
                MorseBeacon::new(7_028_000, 0.075, 21, b"CQ DX DE K1ZZ K "),
                MorseBeacon::new(7_030_000, 0.080, 18, b"CQ POTA DE N1RWJ K "),
                MorseBeacon::new(7_040_000, 0.050, 20, b"VVV DE W1AW "),
                MorseBeacon::new(10_106_000, 0.060, 17, b"CQ QRP DE W1AW K "),
                MorseBeacon::new(14_028_000, 0.072, 22, b"CQ DX DE G3XYZ K "),
                MorseBeacon::new(14_030_000, 0.080, 20, b"CQ POTA DE N1RWJ K "),
                MorseBeacon::new(14_030_550, 0.055, 22, b"TEST DE W1AW "),
                MorseBeacon::new(14_060_000, 0.055, 16, b"CQ QRP DE K1ABC K "),
                MorseBeacon::new(21_028_000, 0.065, 20, b"CQ 15M DE N1RWJ K "),
                MorseBeacon::new(28_028_000, 0.060, 19, b"CQ 10M DE W1AW K "),
            ],
            pileup: [
                MorseBeacon::new(0, 0.075, 20, b"CQ POTA DE N1RWJ K "),
                MorseBeacon::new(350, 0.055, 24, b"DE K1XYZ K "),
                MorseBeacon::new(450, 0.045, 17, b"DE W1AW "),
            ],
            ssb_stations: [
                SyntheticSsbStation::new(3_850_000, false, 0.075),
                SyntheticSsbStation::new(7_185_000, false, 0.085),
                SyntheticSsbStation::new(7_200_000, false, 0.095),
                SyntheticSsbStation::new(14_200_000, true, 0.095),
                SyntheticSsbStation::new(14_230_000, true, 0.070),
                SyntheticSsbStation::new(14_250_000, true, 0.075),
                SyntheticSsbStation::new(14_285_000, true, 0.085),
                SyntheticSsbStation::new(21_300_000, true, 0.075),
                SyntheticSsbStation::new(28_400_000, true, 0.080),
            ],
            ft8_subband: SyntheticFt8Subband::new(),
            qrm_osc: QuadOsc::new(),
            bench_tone1: QuadOsc::new(),
            bench_tone2: QuadOsc::new(),
            bench_qrm: QuadOsc::new(),
            hilbert: Hilbert48k::new(),
            rx_voice_ring: FloatRing::new(),
            rx_voice_tail_rem: 0,
            rx_iq: None,
            mic_ring: FloatRing::new(),
            mic_prev: 0.0,
            mic_cur: 0.0,
            mic_sub_phase: false,
            tx_out_ring: FloatRing::new(),
            rx_af_prev: 0.0,
            rx_af_decim_phase: false,
            tx_demod: TxIfDemodulator::new(),
            rx_win_count: 0,
            rx_win_sq_sum: 0.0,
            rx_last_rms: 0.0,
        }
    }

    /// Enables or disables live `McASP0` audio synthesis and capture.
    ///
    /// When disabled, [`DspAudioHandler::has_rx`] and [`DspAudioHandler::has_tx`]
    /// both return `false` so boot and differential benchmarks incur zero overhead.
    pub fn set_enabled(&mut self, enabled: bool) {
        if self.enabled != enabled {
            self.enabled = enabled;
            self.tx_out_ring.clear();
            self.mic_ring.clear();
            self.rx_voice_ring.clear();
            self.rx_voice_tail_rem = 0;
            self.hilbert.reset();
            if let Some(iq) = self.rx_iq.as_deref_mut() {
                iq.clear();
            }
            self.rx_af_decim_phase = false;
            self.mic_sub_phase = false;
            self.tx_demod.reset();
        }
    }

    /// Configures real stereo SDR I/Q reception (`center_hz`, `sample_rate_hz`, optional
    /// I/Q swap). Lazily allocates the 16,384-frame complex ring on first call.
    pub fn set_rx_iq_config(&mut self, center_hz: u32, sample_rate_hz: u32, swap_iq: bool) {
        let iq = self
            .rx_iq
            .get_or_insert_with(|| Box::new(RxIqEngine::new()));
        iq.set_config(center_hz, sample_rate_hz, swap_iq);
    }

    /// Pushes interleaved stereo `(I, Q)` `f32` samples (`[i0, q0, i1, q1, ...]`) at the
    /// configured I/Q sample rate. Returns the number of complex frames accepted.
    pub fn push_rx_iq_interleaved_f32(&mut self, iq_pairs: &[f32]) -> usize {
        let iq = self
            .rx_iq
            .get_or_insert_with(|| Box::new(RxIqEngine::new()));
        iq.push_interleaved(iq_pairs)
    }

    /// Clears queued stereo I/Q samples and resets the I/Q scope spectrum.
    pub fn clear_rx_iq(&mut self) {
        if let Some(iq) = self.rx_iq.as_deref_mut() {
            iq.clear();
        }
    }

    /// Returns the live 64-bin I/Q power spectrum for `MAIN`'s built-in LCD RF Scope
    /// when a stereo I/Q stream is active, or `None` to fall back to the virtual HF band.
    pub fn iq_scope_spectrum(&self) -> Option<RfScopeSpectrum> {
        self.rx_iq.as_deref()?.scope_spectrum()
    }

    /// Returns `true` when live audio synthesis/capture is active.
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Configures the virtual RF band scene, noise level (`0..=100`), QRN impulses,
    /// and coherent TX IF monitor demodulation.
    pub fn set_scene(
        &mut self,
        scene: AudioScene,
        noise_pct: u32,
        qrn_enabled: bool,
        tx_monitor_enabled: bool,
    ) {
        self.scene = scene;
        let pct = noise_pct.min(100) as f32;
        // 0% -> 0.0, 20% -> ~0.008 (S2-S3), 100% -> 0.06 (loud S7 band noise)
        self.noise_amp = (pct / 100.0) * (pct / 100.0) * 0.05 + (pct / 100.0) * 0.015;
        self.qrn_enabled = qrn_enabled;
        self.tx_monitor_enabled = tx_monitor_enabled;
    }

    /// Updates live radio frequency/mode/shift/TX state from the host board.
    pub fn set_radio_params(&mut self, params: RadioAudioParams) {
        self.params = params;
    }

    /// Pushes `48 kHz` mono `f32` mic samples (`-1.0..=1.0`) for `McASP0` `slot1` TX input.
    pub fn push_mic_f32(&mut self, samples: &[f32]) -> usize {
        self.mic_ring.push_slice(samples)
    }

    /// Pushes `48 kHz` mono `f32` external audio samples modulated onto `24 kHz` RX IF
    /// at the current VFO frequency (for testing real voice WAVs through RX DSP).
    ///
    /// Preserves the IIR Hilbert filter state across consecutive streamed blocks;
    /// call [`Self::clear_rx_voice`] when starting an unrelated clip.
    pub fn push_rx_voice_f32(&mut self, samples: &[f32]) -> usize {
        self.rx_voice_ring.push_slice(samples)
    }

    /// Clears any queued external RX voice samples and resets the Hilbert modulator state.
    pub fn clear_rx_voice(&mut self) {
        self.rx_voice_ring.clear();
        self.rx_voice_tail_rem = 0;
        self.hilbert.reset();
    }

    /// Drains up to `dst.len()` `48 kHz` `f32` speaker/TX-monitor output samples.
    pub fn drain_tx_f32(&mut self, dst: &mut [f32]) -> usize {
        self.tx_out_ring.drain_into(dst)
    }

    /// Returns current ring occupancy and rolling IF peak/RMS telemetry.
    pub fn stats(&self) -> AudioStats {
        let (iq_ring_avail, iq_center_hz, iq_sample_rate_hz) = match self.rx_iq.as_deref() {
            Some(iq) => (iq.count as u32, iq.center_hz, iq.sample_rate_hz),
            None => (0, 0, 0),
        };
        AudioStats {
            tx_ring_avail: self.tx_out_ring.len() as u32,
            mic_ring_avail: self.mic_ring.len() as u32,
            rx_voice_avail: self.rx_voice_ring.len() as u32,
            tx_if_peak_q15: ((self.tx_demod.last_peak.clamp(0.0, 1.0)) * 32_768.0) as u32,
            tx_if_rms_q15: ((self.tx_demod.last_rms.clamp(0.0, 1.0)) * 32_768.0) as u32,
            rx_if_rms_q15: ((self.rx_last_rms.clamp(0.0, 1.0)) * 32_768.0) as u32,
            iq_ring_avail,
            iq_center_hz,
            iq_sample_rate_hz,
        }
    }

    #[inline]
    fn next_noise_f32(&mut self) -> f32 {
        // xorshift64* -> triangular white noise in [-1.0, 1.0]
        let mut x = self.rng;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng = x;
        let z = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
        let a = ((z >> 40) as i32 - (1 << 23)) as f32 * (1.0 / 8_388_608.0);
        let b = (((z >> 16) & 0xff_ffff) as i32 - (1 << 23)) as f32 * (1.0 / 8_388_608.0);
        f32::midpoint(a, b)
    }

    #[inline]
    fn next_mic_96k(&mut self) -> f32 {
        if self.mic_sub_phase {
            self.mic_sub_phase = false;
            self.mic_cur
        } else {
            self.mic_prev = self.mic_cur;
            self.mic_cur = self.mic_ring.pop().unwrap_or(0.0);
            self.mic_sub_phase = true;
            f32::midpoint(self.mic_prev, self.mic_cur)
        }
    }

    /// Synthesizes one `96 kHz` `24 kHz`-centered 3rd-IF RX sample (`-1.0..=1.0`).
    #[allow(clippy::too_many_lines)]
    pub fn synth_rx_if_sample(&mut self) -> f32 {
        let k_lo = compute_rx_k_lo_hz(
            self.params.rx_mode,
            self.params.rx_if_shift_hz,
            self.params.cw_pitch_hz,
        );
        let vfo = self.params.vfo_hz as i64;
        let base_if = THIRD_IF_CENTER_HZ + (k_lo as f32);
        let sr = DSP_AUDIO_SAMPLE_RATE as f32;
        let mut acc = 0.0f32;

        // 1a. Real stereo SDR I/Q stream mixed onto FT-891 24 kHz 3rd IF
        if let Some(iq) = self.rx_iq.as_deref_mut()
            && let Some(iq_if) = iq.next_96k_if(self.params.vfo_hz, base_if)
        {
            acc += iq_if;
        }

        // 1b. External dropped mono RX voice WAV modulated onto current VFO as SSB
        if self.rx_voice_ring.len() > 0 {
            self.rx_voice_tail_rem = 64;
        }
        if self.rx_voice_ring.len() > 0 || self.rx_voice_tail_rem > 0 {
            if self.rx_voice_ring.len() == 0 {
                self.rx_voice_tail_rem = self.rx_voice_tail_rem.saturating_sub(1);
            }
            let usb = !matches!(self.params.rx_mode, 1 | 3 | 4);
            acc += self
                .hilbert
                .next_96k_if(&mut self.rx_voice_ring, base_if, usb)
                * 0.14;
        }

        // 2. Band scene signals
        match self.scene {
            AudioScene::Off => {}
            AudioScene::HfBand => {
                if self.noise_amp > 0.0 {
                    acc += self.next_noise_f32() * self.noise_amp;
                }
                // Gentle HF ionospheric QSB envelope (~0.11 Hz triangle wave in [0.72, 1.0])
                self.qsb_ctr = self.qsb_ctr.wrapping_add(1);
                let phase = ((self.qsb_ctr >> 11) & 0x3ff) as i32;
                let tri = if phase < 512 { phase } else { 1024 - phase };
                let qsb = 0.72 + 0.28 * ((tri as f32) / 512.0);

                // Fixed-frequency CW beacons (only synthesize those within ±12 kHz of VFO)
                for beacon in &mut self.beacons {
                    let df = i64::from(beacon.rf_hz) - vfo;
                    if (-12_000..=12_000).contains(&df) {
                        let if_hz = base_if - (df as f32);
                        acc += beacon.sample_if(if_hz) * qsb;
                    }
                }
                // Fixed-frequency SSB voice-cadence stations
                for st in &mut self.ssb_stations {
                    let df = i64::from(st.rf_hz) - vfo;
                    if (-12_000..=12_000).contains(&df) {
                        let carrier_if_hz = base_if - (df as f32);
                        acc += st.sample_if(carrier_if_hz) * qsb;
                    }
                }
                // Multi-tone 8-FSK FT8 sub-bands (3.573 / 7.074 / 10.136 / 14.074 / 21.074 / 28.074)
                acc += self.ft8_subband.sample_if(vfo, base_if);
                // Steady QRM heterodyne carrier at 14,201.2 kHz (1.2 kHz inside 14.200 USB)
                let qrm_df = 14_201_200i64 - vfo;
                if (-12_000..=12_000).contains(&qrm_df) {
                    self.qrm_osc.set_freq(base_if - (qrm_df as f32), sr);
                    let (c, _) = self.qrm_osc.step();
                    acc += c * 0.050;
                }
            }
            AudioScene::CwPileup => {
                if self.noise_amp > 0.0 {
                    acc += self.next_noise_f32() * self.noise_amp;
                }
                // 3 closely spaced CW callers centered on active VFO: 0 Hz, +350 Hz, -450 Hz
                let offsets = [0.0f32, 350.0, -450.0];
                for (beacon, &df) in self.pileup.iter_mut().zip(offsets.iter()) {
                    acc += beacon.sample_if(base_if - df);
                }
            }
            AudioScene::TestBench => {
                if self.noise_amp > 0.0 {
                    acc += self.next_noise_f32() * self.noise_amp;
                }
                // Clean two-tone SSB (700 Hz + 1900 Hz) + 1200 Hz QRM carrier at active VFO
                let sign = if matches!(self.params.rx_mode, 1 | 3 | 4) {
                    1.0f32
                } else {
                    -1.0f32
                };
                self.bench_tone1.set_freq(base_if + sign * 700.0, sr);
                self.bench_tone2.set_freq(base_if + sign * 1_900.0, sr);
                self.bench_qrm.set_freq(base_if + sign * 1_200.0, sr);
                let (c1, _) = self.bench_tone1.step();
                let (c2, _) = self.bench_tone2.step();
                let (cq, _) = self.bench_qrm.step();
                acc += (c1 + c2) * 0.055 + cq * 0.045;
            }
        }

        // 3. Optional broadband QRN impulse spikes (for testing Noise Blanker)
        if self.qrn_enabled {
            if self.qrn_burst_rem > 0 {
                self.qrn_burst_rem -= 1;
                acc += self.next_noise_f32() * 0.55;
            } else if self.qrn_countdown == 0 {
                // ~10-15 Hz power-line/ignition ticks with jitter
                let jitter = (self.rng & 0x0fff) as u32;
                self.qrn_countdown = 6_400 + jitter;
                self.qrn_burst_rem = 12; // 125 us impulse spike
                acc += 0.60;
            } else {
                self.qrn_countdown -= 1;
            }
        }

        let out = acc.clamp(-0.95, 0.95);
        self.rx_win_sq_sum += out * out;
        self.rx_win_count += 1;
        if self.rx_win_count >= 1024 {
            self.rx_last_rms = sqrt_f32(self.rx_win_sq_sum / 1024.0);
            self.rx_win_count = 0;
            self.rx_win_sq_sum = 0.0;
        }
        out
    }
}

impl DspAudioHandler for DspAudioEngine {
    fn has_rx(&self) -> bool {
        self.enabled
    }

    fn read_rx_frame(&mut self) -> (i32, i32) {
        let s0 = if self.params.tx_active {
            0
        } else {
            clamp_s24_from_f32(self.synth_rx_if_sample())
        };
        let s1 = if self.params.tx_active || self.mic_ring.len() > 0 {
            clamp_s24_from_f32(self.next_mic_96k())
        } else {
            0
        };
        (s0, s1)
    }

    fn has_tx(&self) -> bool {
        self.enabled
    }

    fn write_tx_frame(&mut self, slot0: i32, slot1: i32) {
        let af_f32 = f32_from_s24(slot0);
        let tx_if_f32 = f32_from_s24(slot1);
        let mon_48k = self.tx_demod.step_96k(tx_if_f32, &self.params);

        self.rx_af_decim_phase = !self.rx_af_decim_phase;
        if self.rx_af_decim_phase {
            let rx_48k = if self.params.scope_active {
                0.0
            } else {
                f32::midpoint(self.rx_af_prev, af_f32)
            };
            let out = if self.params.tx_active {
                if self.tx_monitor_enabled {
                    mon_48k.unwrap_or(0.0)
                } else {
                    0.0
                }
            } else {
                rx_48k
            };
            self.tx_out_ring.push_overwrite(out);
        } else {
            self.rx_af_prev = af_f32;
        }
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn Any> {
        Some(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dft_mag(samples: &[f32], freq_hz: f64, sr_hz: f64) -> f64 {
        let mut re = 0.0f64;
        let mut im = 0.0f64;
        for (i, &x) in samples.iter().enumerate() {
            let phase = TAU * freq_hz * (i as f64) / sr_hz;
            let (s, c) = sin_cos_f64(phase);
            re += f64::from(x) * c;
            im -= f64::from(x) * s;
        }
        let n = samples.len() as f64;
        ((re * re + im * im) / (n * n)).sqrt()
    }

    #[test]
    fn rx_k_lo_matches_usb_lsb_cw_and_shift() {
        assert_eq!(compute_rx_k_lo_hz(0, None, 700), 1_500); // USB uninitialized fallback
        assert_eq!(compute_rx_k_lo_hz(0, Some(1_500), 700), 1_500); // USB default
        assert_eq!(compute_rx_k_lo_hz(0, Some(2_000), 700), 2_000); // USB SHIFT +500
        assert_eq!(compute_rx_k_lo_hz(0, Some(0), 700), 0); // USB SHIFT -1500 (valid zero)
        assert_eq!(compute_rx_k_lo_hz(1, None, 700), -1_500); // LSB uninitialized fallback
        assert_eq!(compute_rx_k_lo_hz(1, Some(-1_500), 700), -1_500); // LSB default
        assert_eq!(compute_rx_k_lo_hz(1, Some(0), 700), 0); // LSB SHIFT +1500 (valid zero)
        assert_eq!(compute_rx_k_lo_hz(7, None, 700), 0); // CW-U uninitialized fallback
        assert_eq!(compute_rx_k_lo_hz(7, Some(700), 700), 0); // CW-U SHIFT 0
        assert_eq!(compute_rx_k_lo_hz(7, Some(1_000), 700), 300); // CW-U SHIFT +300
        assert_eq!(compute_rx_k_lo_hz(7, Some(0), 700), -700); // CW-U SHIFT -700 (valid zero)
        assert_eq!(compute_rx_k_lo_hz(2, Some(-700), 700), 0); // CW-L SHIFT 0
        assert_eq!(compute_rx_k_lo_hz(2, Some(0), 700), 700); // CW-L SHIFT +700 (valid zero)
        assert_eq!(compute_rx_k_lo_hz(5, Some(0), 700), 0); // AM
    }

    #[test]
    fn hilbert_ssb_modulator_places_usb_tone_at_24500_hz_and_rejects_image() {
        let mut eng = DspAudioEngine::new();
        eng.set_enabled(true);
        eng.set_scene(AudioScene::Off, 0, false, false);
        eng.set_radio_params(RadioAudioParams {
            vfo_hz: 14_200_000,
            rx_mode: 0, // USB -> base_if = 25,500 Hz
            rx_if_shift_hz: Some(1_500),
            ..RadioAudioParams::default()
        });

        // Push 2,048 samples of 1,000 Hz audio at 48 kHz
        let mut voice = alloc::vec![0.0f32; 2_048];
        for (i, s) in voice.iter_mut().enumerate() {
            let (sv, _) = sin_cos_f64(TAU * 1_000.0 * (i as f64) / 48_000.0);
            *s = sv as f32;
        }
        assert_eq!(eng.push_rx_voice_f32(&voice), 2_048);

        // Synthesize 4,096 samples at 96 kHz (skip initial 512-sample IIR settling transient)
        let mut if_buf = alloc::vec![0.0f32; 2_048];
        for _ in 0..512 {
            let _ = eng.synth_rx_if_sample();
        }
        for s in &mut if_buf {
            *s = eng.synth_rx_if_sample();
        }
        // USB 1 kHz tone lands at 25,500 - 1,000 = 24,500 Hz; opposite sideband at 26,500 Hz
        let want = dft_mag(&if_buf, 24_500.0, 96_000.0);
        let image = dft_mag(&if_buf, 26_500.0, 96_000.0);
        assert!(want > 0.04, "expected strong 24.5 kHz USB tone, got {want}");
        assert!(
            want / image.max(1e-9) > 30.0,
            "expected >30x sideband rejection (want={want}, image={image})"
        );
    }

    #[test]
    fn tx_if_demodulator_recovers_1khz_usb_tone_from_24500_hz_slot1() {
        let mut eng = DspAudioEngine::new();
        eng.set_enabled(true);
        eng.set_scene(AudioScene::Off, 0, false, true);
        eng.set_radio_params(RadioAudioParams {
            tx_mode: 0, // USB -> f_c = 25,500 Hz
            tx_if_shift_hz: Some(1_500),
            tx_active: true,
            ..RadioAudioParams::default()
        });

        // Feed 4,096 samples of a 24,500 Hz USB TX IF carrier (representing a 1,000 Hz mic tone)
        for i in 0..4_096usize {
            let (_, c) = sin_cos_f64(TAU * 24_500.0 * (i as f64) / 96_000.0);
            let s1 = clamp_s24_from_f32((c as f32) * 0.5);
            eng.write_tx_frame(0, s1);
        }
        let mut out = alloc::vec![0.0f32; 2_048];
        let n = eng.drain_tx_f32(&mut out);
        assert_eq!(n, 2_048);

        let steady = &out[512..];
        let tone_1k = dft_mag(steady, 1_000.0, 48_000.0);
        let spur_5k = dft_mag(steady, 5_000.0, 48_000.0);
        assert!(tone_1k > 0.15, "expected strong 1 kHz AF, got {tone_1k}");
        assert!(
            tone_1k / spur_5k.max(1e-9) > 20.0,
            "expected clean LPF attenuation (1k={tone_1k}, 5k={spur_5k})"
        );
        let st = eng.stats();
        assert!(st.tx_if_peak_q15 > 15_000);
        assert!(st.tx_if_rms_q15 > 10_000);
    }

    #[test]
    fn disabled_engine_reports_no_rx_or_tx_callbacks() {
        let eng = DspAudioEngine::new();
        assert!(!eng.has_rx());
        assert!(!eng.has_tx());
    }

    #[test]
    fn hf_band_cw_beacon_appears_at_24khz_when_tuned_on_14030_cw_u() {
        let mut eng = DspAudioEngine::new();
        eng.set_enabled(true);
        eng.set_scene(AudioScene::HfBand, 0, false, false);
        eng.set_radio_params(RadioAudioParams {
            vfo_hz: 14_030_000,
            rx_mode: 7, // CW-U -> K_LO = 0 -> 14.030 MHz lands right at 24,000 Hz
            rx_if_shift_hz: Some(700),
            cw_pitch_hz: 700,
            ..RadioAudioParams::default()
        });
        let mut buf = alloc::vec![0.0f32; 2_048];
        for s in &mut buf {
            *s = eng.synth_rx_if_sample();
        }
        let mag_24k = dft_mag(&buf, 24_000.0, 96_000.0);
        assert!(
            mag_24k > 0.02,
            "expected 14.030 MHz CW beacon at 24 kHz IF, got {mag_24k}"
        );
    }

    #[test]
    fn hilbert_streamed_blocks_match_contiguous_push() {
        let mut voice = alloc::vec![0.0f32; 1_024];
        for (i, s) in voice.iter_mut().enumerate() {
            let (sv, _) = sin_cos_f64(TAU * 1_100.0 * (i as f64) / 48_000.0);
            *s = (sv as f32) * 0.7;
        }

        let mut single = DspAudioEngine::new();
        single.set_enabled(true);
        single.set_scene(AudioScene::Off, 0, false, false);
        assert_eq!(single.push_rx_voice_f32(&voice), 1_024);
        let mut out_single = alloc::vec![0.0f32; 2_048];
        for s in &mut out_single {
            *s = single.synth_rx_if_sample();
        }

        let mut streamed = DspAudioEngine::new();
        streamed.set_enabled(true);
        streamed.set_scene(AudioScene::Off, 0, false, false);
        let mut out_streamed = alloc::vec![0.0f32; 2_048];
        for (chunk_idx, chunk) in voice.chunks(128).enumerate() {
            assert_eq!(streamed.push_rx_voice_f32(chunk), chunk.len());
            let start = chunk_idx * 256;
            for s in &mut out_streamed[start..start + 256] {
                *s = streamed.synth_rx_if_sample();
            }
        }

        assert_eq!(
            out_streamed, out_single,
            "streamed 128-sample blocks must match a single contiguous push bit-for-bit"
        );
    }

    #[test]
    fn rx_iq_complex_mixer_places_rf_tone_with_inversion_and_drives_scope_fft() {
        let mut eng = DspAudioEngine::new();
        eng.set_enabled(true);
        eng.set_scene(AudioScene::Off, 0, false, false);
        // 48 kHz I/Q centered at 14.030 MHz; inject complex tone at +3,000 Hz -> RF = 14.033 MHz
        eng.set_rx_iq_config(14_030_000, 48_000, false);
        let mut iq = alloc::vec![0.0f32; 2_048 * 2];
        for n in 0..2_048usize {
            let (s, c) = sin_cos_f64(TAU * 3_000.0 * (n as f64) / 48_000.0);
            iq[n * 2] = (c as f32) * 0.6;
            iq[n * 2 + 1] = (s as f32) * 0.6;
        }
        assert_eq!(eng.push_rx_iq_interleaved_f32(&iq), 2_048);

        // Verify live 64-bin FFT scope sees a strong peak at 14.033 MHz vs noise floor at 14.020 MHz
        let spec = eng
            .iq_scope_spectrum()
            .expect("active I/Q stream must produce RF scope spectrum");
        let peak_adc = spec.sample_adc(14_033_000);
        let floor_adc = spec.sample_adc(14_020_000);
        assert!(
            peak_adc > floor_adc.saturating_add(60),
            "expected strong FFT scope peak at 14.033 MHz (peak={peak_adc}, floor={floor_adc})"
        );

        // Tune VFO to 14.032 MHz USB (K_LO=+1500 -> base_if=25,500 Hz; RF 14.033 MHz = +1 kHz -> IF 24,500 Hz)
        eng.set_radio_params(RadioAudioParams {
            vfo_hz: 14_032_000,
            rx_mode: 0,
            rx_if_shift_hz: Some(1_500),
            ..RadioAudioParams::default()
        });
        let mut if_buf = alloc::vec![0.0f32; 2_048];
        for _ in 0..128 {
            let _ = eng.synth_rx_if_sample();
        }
        for s in &mut if_buf {
            *s = eng.synth_rx_if_sample();
        }
        let want = dft_mag(&if_buf, 24_500.0, 96_000.0);
        let image = dft_mag(&if_buf, 26_500.0, 96_000.0);
        assert!(want > 0.12, "expected strong 24.5 kHz IF tone, got {want}");
        assert!(
            want / image.max(1e-9) > 50.0,
            "expected >50x complex image rejection (want={want}, image={image})"
        );
    }

    #[test]
    fn rx_iq_12khz_kiwisdr_resampling_lands_on_target_if() {
        let mut eng = DspAudioEngine::new();
        eng.set_enabled(true);
        eng.set_scene(AudioScene::Off, 0, false, false);
        // 12 kHz KiwiSDR I/Q centered at 7.030 MHz with +1,500 Hz CW carrier -> RF = 7.0315 MHz
        eng.set_rx_iq_config(7_030_000, 12_000, false);
        let mut iq = alloc::vec![0.0f32; 1_024 * 2];
        for n in 0..1_024usize {
            let (s, c) = sin_cos_f64(TAU * 1_500.0 * (n as f64) / 12_000.0);
            iq[n * 2] = (c as f32) * 0.6;
            iq[n * 2 + 1] = (s as f32) * 0.6;
        }
        assert_eq!(eng.push_rx_iq_interleaved_f32(&iq), 1_024);

        // Tune VFO directly to 7.0315 MHz CW-U (K_LO=0 -> lands right at 24,000 Hz)
        eng.set_radio_params(RadioAudioParams {
            vfo_hz: 7_031_500,
            rx_mode: 7,
            rx_if_shift_hz: Some(700),
            cw_pitch_hz: 700,
            ..RadioAudioParams::default()
        });
        let mut if_buf = alloc::vec![0.0f32; 2_048];
        for _ in 0..256 {
            let _ = eng.synth_rx_if_sample();
        }
        for s in &mut if_buf {
            *s = eng.synth_rx_if_sample();
        }
        let mag_24k = dft_mag(&if_buf, 24_000.0, 96_000.0);
        assert!(
            mag_24k > 0.08,
            "expected strong 24 kHz IF carrier from 12 kHz I/Q, got {mag_24k}"
        );
    }

    #[test]
    fn ft8_subband_synthesizes_energy_on_14074_usb() {
        let mut eng = DspAudioEngine::new();
        eng.set_enabled(true);
        eng.set_scene(AudioScene::HfBand, 0, false, false);
        eng.set_radio_params(RadioAudioParams {
            vfo_hz: 14_074_000,
            rx_mode: 0,
            rx_if_shift_hz: Some(1_500),
            ..RadioAudioParams::default()
        });
        let mut if_buf = alloc::vec![0.0f32; 2_048];
        for _ in 0..640 {
            let _ = eng.synth_rx_if_sample();
        }
        for s in &mut if_buf {
            *s = eng.synth_rx_if_sample();
        }
        // 1,140 Hz USB FT8 station sits near 25,500 - 1,140 = 24,360 Hz (8-FSK within ±50 Hz)
        let mut peak = 0.0f64;
        for f in (24_300..=24_420).step_by(5) {
            peak = peak.max(dft_mag(&if_buf, f64::from(f), 96_000.0));
        }
        assert!(
            peak > 0.015,
            "expected active FT8 tone energy near 24.36 kHz, got {peak}"
        );

        // Advance past the 7-symbol Costas header (>1.12 s = 107,520 samples) to cover payload hashing
        for _ in 0..120_000 {
            let _ = eng.synth_rx_if_sample();
        }
    }

    #[test]
    fn rx_iq_wide_96khz_stream_tunes_30khz_below_center_and_aligns_dc_scope_bin() {
        let mut eng = DspAudioEngine::new();
        eng.set_enabled(true);
        eng.set_scene(AudioScene::Off, 0, false, false);
        // 96 kHz I/Q centered at 14.030 MHz with a carrier at -30,000 Hz -> RF = 14.000 MHz
        eng.set_rx_iq_config(14_030_000, 96_000, false);
        let mut iq = alloc::vec![0.0f32; 4_096 * 2];
        for n in 0..4_096usize {
            let (s, c) = sin_cos_f64(TAU * (-30_000.0) * (n as f64) / 96_000.0);
            iq[n * 2] = (c as f32) * 0.6;
            iq[n * 2 + 1] = (s as f32) * 0.6;
        }
        assert_eq!(eng.push_rx_iq_interleaved_f32(&iq), 4_096);

        // Tune VFO to 13.999 MHz USB (RF 14.000 MHz = +1 kHz -> IF 24,500 Hz)
        eng.set_radio_params(RadioAudioParams {
            vfo_hz: 13_999_000,
            rx_mode: 0,
            rx_if_shift_hz: Some(1_500),
            ..RadioAudioParams::default()
        });
        let mut if_buf = alloc::vec![0.0f32; 2_048];
        for _ in 0..256 {
            let _ = eng.synth_rx_if_sample();
        }
        for s in &mut if_buf {
            *s = eng.synth_rx_if_sample();
        }
        let want = dft_mag(&if_buf, 24_500.0, 96_000.0);
        let image = dft_mag(&if_buf, 26_500.0, 96_000.0);
        assert!(
            want > 0.10,
            "expected strong 24.5 kHz IF tone at -30 kHz offset in 96 kHz I/Q, got {want}"
        );
        assert!(
            want / image.max(1e-9) > 50.0,
            "expected >50x image rejection at -30 kHz offset (want={want}, image={image})"
        );

        // Verify RfScopeSpectrum maps DC (center_hz) to exact bin 32
        let mut bins = [24u8; 64];
        bins[32] = 220;
        let spec = RfScopeSpectrum {
            center_hz: 14_030_000,
            span_hz: 48_000,
            bins,
        };
        assert_eq!(spec.sample_adc(14_030_000), 220);
        assert_eq!(spec.sample_adc(14_030_000 + 750), 24);
    }

    #[test]
    fn rx_iq_192khz_channelizes_before_decimation_and_rejects_96khz_alias() {
        let measure_tone_at_192k = |tone_offset_hz: f64| -> f64 {
            let mut eng = DspAudioEngine::new();
            eng.set_enabled(true);
            eng.set_scene(AudioScene::Off, 0, false, false);
            eng.set_rx_iq_config(14_030_000, 192_000, false);
            let mut iq = alloc::vec![0.0f32; 8_192 * 2];
            for n in 0..8_192usize {
                let (s, c) = sin_cos_f64(TAU * tone_offset_hz * (n as f64) / 192_000.0);
                iq[n * 2] = (c as f32) * 0.6;
                iq[n * 2 + 1] = (s as f32) * 0.6;
            }
            assert_eq!(eng.push_rx_iq_interleaved_f32(&iq), 8_192);
            // Tune VFO to 13.993 MHz USB: -36 kHz (13.994 MHz) -> +1 kHz -> 24.5 kHz IF;
            // +60 kHz (14.090 MHz) is 97 kHz above VFO and must be rejected before 2:1 decimation!
            eng.set_radio_params(RadioAudioParams {
                vfo_hz: 13_993_000,
                rx_mode: 0,
                rx_if_shift_hz: Some(1_500),
                ..RadioAudioParams::default()
            });
            let mut if_buf = alloc::vec![0.0f32; 2_048];
            for _ in 0..512 {
                let _ = eng.synth_rx_if_sample();
            }
            for s in &mut if_buf {
                *s = eng.synth_rx_if_sample();
            }
            dft_mag(&if_buf, 24_500.0, 96_000.0)
        };

        let desired = measure_tone_at_192k(-36_000.0);
        let alias = measure_tone_at_192k(60_000.0);
        assert!(
            desired > 0.10,
            "expected strong desired -36 kHz tone at 24.5 kHz IF, got {desired}"
        );
        assert!(
            desired / alias.max(1e-9) > 50.0,
            "expected >50x rejection of +60 kHz alias before 2:1 decimation (desired={desired}, alias={alias})"
        );

        // Reconfiguring an existing I/Q engine from 48 kHz -> 96 kHz at the same VFO offset
        // must recompute tune_osc's phase increment cleanly.
        let mut reconf = DspAudioEngine::new();
        reconf.set_enabled(true);
        reconf.set_scene(AudioScene::Off, 0, false, false);
        reconf.set_radio_params(RadioAudioParams {
            vfo_hz: 14_032_000,
            rx_mode: 0,
            rx_if_shift_hz: Some(1_500),
            ..RadioAudioParams::default()
        });
        reconf.set_rx_iq_config(14_030_000, 48_000, false);
        let dummy = alloc::vec![0.0f32; 256];
        reconf.push_rx_iq_interleaved_f32(&dummy);
        for _ in 0..64 {
            let _ = reconf.synth_rx_if_sample();
        }
        reconf.clear_rx_iq();
        reconf.set_rx_iq_config(14_030_000, 96_000, false);
        let mut iq96 = alloc::vec![0.0f32; 4_096 * 2];
        for n in 0..4_096usize {
            let (s, c) = sin_cos_f64(TAU * 3_000.0 * (n as f64) / 96_000.0);
            iq96[n * 2] = (c as f32) * 0.6;
            iq96[n * 2 + 1] = (s as f32) * 0.6;
        }
        assert_eq!(reconf.push_rx_iq_interleaved_f32(&iq96), 4_096);
        let mut out96 = alloc::vec![0.0f32; 2_048];
        for _ in 0..256 {
            let _ = reconf.synth_rx_if_sample();
        }
        for s in &mut out96 {
            *s = reconf.synth_rx_if_sample();
        }
        let want96 = dft_mag(&out96, 24_500.0, 96_000.0);
        let wrong96 = dft_mag(&out96, 26_500.0, 96_000.0);
        assert!(
            want96 > 0.10 && want96 / wrong96.max(1e-9) > 50.0,
            "reconfigured 48k->96k I/Q must land at 24.5 kHz (want={want96}, wrong={wrong96})"
        );
    }
}
