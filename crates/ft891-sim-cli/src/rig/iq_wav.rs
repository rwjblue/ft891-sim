//! Stereo SDR I/Q RIFF `.wav` loader with HDSDR/SDR# `auxi` and filename
//! center-frequency detection.

use std::fs;
use std::path::Path;

use ft891_sim_core::dsp_audio::DspAudioEngine;

const MAX_IQ_WAV_BYTES: u64 = 512 * 1024 * 1024;

/// Decoded stereo I/Q recording ready to loop into [`DspAudioEngine`].
pub struct IqWavPlayer {
    /// Interleaved `[I0, Q0, I1, Q1, ...]` normalized to `[-1.0, 1.0]`.
    pub interleaved: Vec<f32>,
    /// Native sample rate in Hz (`4_000..=192_000`).
    pub sample_rate_hz: u32,
    /// Detected or explicitly overridden RF center frequency in Hz.
    pub center_hz: u32,
    /// Whether `I` and `Q` channels should be swapped.
    pub swap_iq: bool,
    /// Current playback frame index (`0..frame_count`).
    cursor_frame: usize,
}

impl IqWavPlayer {
    /// Loads a stereo I/Q `.wav` file from disk.
    pub fn load(
        path: &Path,
        center_override_hz: Option<u32>,
        swap_iq: bool,
    ) -> Result<Self, String> {
        let meta =
            fs::metadata(path).map_err(|e| format!("failed to stat {}: {e}", path.display()))?;
        if meta.len() > MAX_IQ_WAV_BYTES {
            return Err(format!(
                "I/Q WAV {} exceeds {} MiB limit",
                path.display(),
                MAX_IQ_WAV_BYTES / (1024 * 1024)
            ));
        }
        let raw = fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        let filename = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        Self::from_bytes(&raw, filename, center_override_hz, swap_iq)
    }

    /// Parses a stereo I/Q `.wav` from in-memory bytes.
    pub fn from_bytes(
        raw: &[u8],
        filename: &str,
        center_override_hz: Option<u32>,
        swap_iq: bool,
    ) -> Result<Self, String> {
        if raw.len() < 44 || &raw[0..4] != b"RIFF" || &raw[8..12] != b"WAVE" {
            return Err("not a valid RIFF WAVE file".to_string());
        }

        let mut fmt_tag = 0u16;
        let mut channels = 0u16;
        let mut sample_rate_hz = 0u32;
        let mut bits_per_sample = 0u16;
        let mut auxi_center_hz = None;
        let mut data_slice: Option<&[u8]> = None;

        let mut pos = 12usize;
        while pos + 8 <= raw.len() {
            let tag = &raw[pos..pos + 4];
            let chunk_len =
                u32::from_le_bytes([raw[pos + 4], raw[pos + 5], raw[pos + 6], raw[pos + 7]])
                    as usize;
            let body_start = pos + 8;
            let body_end = body_start.saturating_add(chunk_len).min(raw.len());
            let body = &raw[body_start..body_end];

            match tag {
                b"fmt " if body.len() >= 16 => {
                    fmt_tag = u16::from_le_bytes([body[0], body[1]]);
                    channels = u16::from_le_bytes([body[2], body[3]]);
                    sample_rate_hz = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
                    bits_per_sample = u16::from_le_bytes([body[14], body[15]]);
                    if fmt_tag == 0xfffe && body.len() >= 26 {
                        // WAVE_FORMAT_EXTENSIBLE: subformat GUID first 2 bytes
                        fmt_tag = u16::from_le_bytes([body[24], body[25]]);
                    }
                }
                b"auxi" if body.len() >= 36 => {
                    // Winrad / HDSDR / SDR# `auxi` chunk: dwCenterFreq at offset 32
                    let hz = u32::from_le_bytes([body[32], body[33], body[34], body[35]]);
                    if (30_000..=56_000_000).contains(&hz) {
                        auxi_center_hz = Some(hz);
                    }
                }
                b"data" => {
                    data_slice = Some(body);
                }
                _ => {}
            }

            let step = chunk_len.saturating_add(chunk_len & 1);
            pos = body_start.saturating_add(step);
        }

        if channels != 2 {
            return Err(format!(
                "I/Q WAV must be 2-channel stereo (got {channels} channels)"
            ));
        }
        if !(4_000..=192_000).contains(&sample_rate_hz) {
            return Err(format!(
                "I/Q WAV sample rate {sample_rate_hz} Hz outside supported 4..=192 kHz range"
            ));
        }
        let data = data_slice.ok_or_else(|| "WAV file missing 'data' chunk".to_string())?;
        let bytes_per_sample = usize::from(bits_per_sample / 8);
        let supported = (fmt_tag == 1 && matches!(bits_per_sample, 16 | 24 | 32))
            || (fmt_tag == 3 && bits_per_sample == 32);
        if !supported || bytes_per_sample == 0 {
            return Err(format!(
                "unsupported WAV sample format (tag={fmt_tag}, bits={bits_per_sample})"
            ));
        }

        let frame_bytes = bytes_per_sample * 2;
        let frame_count = data.len() / frame_bytes;
        if frame_count == 0 {
            return Err("I/Q WAV contains zero audio frames".to_string());
        }

        let mut interleaved = Vec::with_capacity(frame_count * 2);
        for f in 0..frame_count {
            let base = f * frame_bytes;
            let i_s = decode_sample_f32(&data[base..base + bytes_per_sample], fmt_tag);
            let q_s =
                decode_sample_f32(&data[base + bytes_per_sample..base + frame_bytes], fmt_tag);
            interleaved.push(i_s);
            interleaved.push(q_s);
        }

        let center_hz = center_override_hz
            .or(auxi_center_hz)
            .or_else(|| parse_center_hz_from_filename(filename))
            .unwrap_or(14_030_000);

        Ok(Self {
            interleaved,
            sample_rate_hz,
            center_hz,
            swap_iq,
            cursor_frame: 0,
        })
    }

    /// Returns total complex frames in this recording.
    pub fn frame_count(&self) -> usize {
        self.interleaved.len() / 2
    }

    /// Returns recording duration in seconds.
    #[allow(clippy::cast_precision_loss)]
    pub fn duration_secs(&self) -> f64 {
        self.frame_count() as f64 / f64::from(self.sample_rate_hz)
    }

    /// Configures `engine` for this I/Q recording.
    pub fn configure_engine(&self, engine: &mut DspAudioEngine) {
        engine.set_rx_iq_config(self.center_hz, self.sample_rate_hz, self.swap_iq);
    }

    /// Tops up the engine's I/Q ring buffer up to a target water mark (`target_frames`).
    pub fn pump(&mut self, engine: &mut DspAudioEngine, target_frames: usize) {
        let total_frames = self.frame_count();
        if total_frames == 0 {
            return;
        }
        loop {
            let avail = engine.stats().iq_ring_avail as usize;
            if avail >= target_frames {
                break;
            }
            let need = target_frames - avail;
            let avail_tail = total_frames - self.cursor_frame;
            let take = need.min(avail_tail).min(2048);
            let start = self.cursor_frame * 2;
            let end = start + take * 2;
            let pushed = engine.push_rx_iq_interleaved_f32(&self.interleaved[start..end]);
            self.cursor_frame = (self.cursor_frame + pushed) % total_frames;
            if pushed == 0 {
                break;
            }
        }
    }
}

fn decode_sample_f32(p: &[u8], fmt_tag: u16) -> f32 {
    if fmt_tag == 3 && p.len() == 4 {
        let f = f32::from_le_bytes([p[0], p[1], p[2], p[3]]);
        return if f.is_finite() {
            f.clamp(-1.0, 1.0)
        } else {
            0.0
        };
    }
    match p.len() {
        2 => f32::from(i16::from_le_bytes([p[0], p[1]])) / 32_768.0,
        3 => {
            let mut u = u32::from(p[0]) | (u32::from(p[1]) << 8) | (u32::from(p[2]) << 16);
            if (u & 0x0080_0000) != 0 {
                u |= 0xff00_0000;
            }
            #[allow(clippy::cast_precision_loss)]
            let v = (u as i32) as f32 / 8_388_608.0;
            v
        }
        4 => {
            #[allow(clippy::cast_precision_loss)]
            let v = i32::from_le_bytes([p[0], p[1], p[2], p[3]]) as f32 / 2_147_483_648.0;
            v
        }
        _ => 0.0,
    }
}

/// Attempts to parse an HF/6m center frequency in Hz from SDR#, HDSDR, or `KiwiSDR` filenames.
///
/// Recognizes patterns such as:
/// - `SDRSharp_20260101_14030000Hz_IQ.wav`
/// - `HDSDR_20260101_14030kHz_RF.wav`
/// - `20260101T120000Z_14074000_iq.wav`
/// - `capture_7.030MHz_iq.wav`
pub fn parse_center_hz_from_filename(name: &str) -> Option<u32> {
    let lower = name.to_ascii_lowercase();
    for token in lower.split(|c: char| !(c.is_ascii_alphanumeric() || c == '.')) {
        if token.is_empty() {
            continue;
        }
        if let Some(num) = token.strip_suffix("mhz")
            && let Ok(val) = num.parse::<f64>()
        {
            let hz = (val * 1_000_000.0).round();
            if (30_000.0..=56_000_000.0).contains(&hz) {
                return Some(hz as u32);
            }
        }
        if let Some(num) = token.strip_suffix("khz")
            && let Ok(val) = num.parse::<f64>()
        {
            let hz = (val * 1_000.0).round();
            if (30_000.0..=56_000_000.0).contains(&hz) {
                return Some(hz as u32);
            }
        }
        if let Some(num) = token.strip_suffix("hz")
            && let Ok(hz) = num.parse::<u32>()
            && (30_000..=56_000_000).contains(&hz)
        {
            return Some(hz);
        }
        // Bare 6..=8-digit Hz token (e.g. KiwiSDR `..._14074000_iq.wav` or `..._7074000_iq.wav`)
        if (6..=8).contains(&token.len())
            && token.bytes().all(|b| b.is_ascii_digit())
            && let Ok(hz) = token.parse::<u32>()
            && (300_000..=56_000_000).contains(&hz)
        {
            // Skip YYYYMMDD date stamps like `20261224` (year 1900..=2199).
            let prefix4 = hz / 10_000;
            if !(1900..=2199).contains(&prefix4) {
                return Some(hz);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_test_wav(sample_rate: u32, auxi_hz: Option<u32>, frames: &[(i16, i16)]) -> Vec<u8> {
        let mut body = Vec::new();
        // fmt chunk (PCM16 stereo)
        body.extend_from_slice(b"fmt ");
        body.extend_from_slice(&16u32.to_le_bytes());
        body.extend_from_slice(&1u16.to_le_bytes());
        body.extend_from_slice(&2u16.to_le_bytes());
        body.extend_from_slice(&sample_rate.to_le_bytes());
        body.extend_from_slice(&(sample_rate * 4).to_le_bytes());
        body.extend_from_slice(&4u16.to_le_bytes());
        body.extend_from_slice(&16u16.to_le_bytes());

        if let Some(hz) = auxi_hz {
            let mut auxi = vec![0u8; 40];
            auxi[32..36].copy_from_slice(&hz.to_le_bytes());
            body.extend_from_slice(b"auxi");
            body.extend_from_slice(&(auxi.len() as u32).to_le_bytes());
            body.extend_from_slice(&auxi);
        }

        body.extend_from_slice(b"data");
        body.extend_from_slice(&((frames.len() * 4) as u32).to_le_bytes());
        for &(i, q) in frames {
            body.extend_from_slice(&i.to_le_bytes());
            body.extend_from_slice(&q.to_le_bytes());
        }

        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&((body.len() + 4) as u32).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(&body);
        out
    }

    #[test]
    fn parses_center_freq_from_common_sdr_filenames() {
        assert_eq!(
            parse_center_hz_from_filename("SDRSharp_20261224_14030000Hz_IQ.wav"),
            Some(14_030_000)
        );
        assert_eq!(
            parse_center_hz_from_filename("HDSDR_20261224_7030kHz_RF.wav"),
            Some(7_030_000)
        );
        assert_eq!(
            parse_center_hz_from_filename("20261224T120000Z_14074000_iq.wav"),
            Some(14_074_000)
        );
        assert_eq!(
            parse_center_hz_from_filename("capture_14.074MHz_iq.wav"),
            Some(14_074_000)
        );
    }

    #[test]
    fn loads_stereo_iq_wav_and_prefers_auxi_chunk() {
        let wav = build_test_wav(48_000, Some(7_035_000), &[(16_384, -16_384); 16]);
        let player = IqWavPlayer::from_bytes(&wav, "recording.wav", None, false)
            .expect("stereo WAV should load");
        assert_eq!(player.sample_rate_hz, 48_000);
        assert_eq!(player.center_hz, 7_035_000);
        assert_eq!(player.frame_count(), 16);
        assert!((player.interleaved[0] - 0.5).abs() < 1e-4);
        assert!((player.interleaved[1] + 0.5).abs() < 1e-4);
    }
}
