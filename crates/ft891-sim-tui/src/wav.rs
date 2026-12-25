//! RIFF WAV loader (resampled to 96 kHz signed 24-bit `McASP0` pairs) and 96 kHz WAV writer.

use std::fs::{self, File};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use ft891_sim_core::dsp_board::DSP_AUDIO_SAMPLE_RATE;

const MAX_WAV_FILE_BYTES: u64 = 256 * 1024 * 1024;
const MAX_RIFF_PAYLOAD_BYTES: usize = 0x7fff_ff00;

#[inline]
fn clamp_s24(v: i64) -> i32 {
    v.clamp(-8_388_608, 8_388_607) as i32
}

#[inline]
fn rd_le16(p: &[u8]) -> u16 {
    u16::from_le_bytes([p[0], p[1]])
}

#[inline]
fn rd_le32(p: &[u8]) -> u32 {
    u32::from_le_bytes([p[0], p[1], p[2], p[3]])
}

fn decode_sample_s24(p: &[u8], fmt_tag: u16, bits: u16) -> Result<i32, String> {
    match (fmt_tag, bits) {
        (1, 16) => {
            let s16 = rd_le16(p) as i16;
            Ok(i32::from(s16) * 256)
        }
        (1, 24) => {
            let mut u = u32::from(p[0]) | (u32::from(p[1]) << 8) | (u32::from(p[2]) << 16);
            if (u & 0x0080_0000) != 0 {
                u |= 0xff00_0000;
            }
            Ok(u as i32)
        }
        (1, 32) => {
            let s32 = rd_le32(p) as i32;
            let v = i64::from(s32);
            let q = if v >= 0 { v / 256 } else { -((-v) / 256) };
            Ok(clamp_s24(q))
        }
        (3, 32) => {
            let f = f32::from_bits(rd_le32(p));
            if f.is_nan() {
                return Ok(0);
            }
            let clamped = f64::from(f).clamp(-1.0, 1.0) * 8_388_607.0;
            Ok(clamp_s24(clamped.round() as i64))
        }
        _ => Err(format!("unsupported WAV format={fmt_tag} bits={bits}")),
    }
}

/// Decodes a RIFF WAV byte slice (`PCM` 16/24/32-bit or `IEEE` float32, mono or stereo)
/// into interleaved 96 kHz signed 24-bit `[slot0, slot1, ...]` sample pairs.
pub fn decode_wav_96k_pairs(raw: &[u8], label: &str) -> Result<Vec<i32>, String> {
    if raw.len() < 44 || &raw[0..4] != b"RIFF" || &raw[8..12] != b"WAVE" {
        return Err(format!("invalid RIFF/WAVE header in {label}"));
    }

    let mut pos = 12usize;
    let mut fmt_tag = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits = 0u16;
    let mut data_bytes: Option<&[u8]> = None;

    while pos + 8 <= raw.len() {
        let cid = &raw[pos..pos + 4];
        let csz = rd_le32(&raw[pos + 4..pos + 8]) as usize;
        let payload = pos + 8;
        if csz > raw.len().saturating_sub(payload) {
            return Err(format!(
                "truncated WAV chunk '{}' in {label}",
                String::from_utf8_lossy(cid)
            ));
        }
        let body = &raw[payload..payload + csz];
        if cid == b"fmt " {
            if csz < 16 {
                return Err(format!("WAV fmt chunk too small in {label}"));
            }
            fmt_tag = rd_le16(&body[0..2]);
            channels = rd_le16(&body[2..4]);
            sample_rate = rd_le32(&body[4..8]);
            bits = rd_le16(&body[14..16]);
            if fmt_tag == 0xfffe && csz >= 40 {
                fmt_tag = rd_le16(&body[24..26]);
            }
        } else if cid == b"data" {
            data_bytes = Some(body);
        }
        let next = payload.saturating_add(csz).saturating_add(csz & 1);
        if next <= pos {
            break;
        }
        pos = next;
    }

    let Some(data) = data_bytes else {
        return Err(format!("unsupported or incomplete WAV file {label}"));
    };
    if sample_rate == 0 || !matches!(channels, 1 | 2) || !matches!(bits, 16 | 24 | 32) {
        return Err(format!("unsupported or incomplete WAV file {label}"));
    }

    let bps = usize::from(bits) / 8;
    let frame_bytes = bps * usize::from(channels);
    let n_in = data.len() / frame_bytes;

    let mut in_s0 = Vec::with_capacity(n_in);
    let mut in_s1 = Vec::with_capacity(n_in);
    for i in 0..n_in {
        let base = i * frame_bytes;
        let s0 = decode_sample_s24(&data[base..base + bps], fmt_tag, bits)?;
        let s1 = if channels == 2 {
            decode_sample_s24(&data[base + bps..base + 2 * bps], fmt_tag, bits)?
        } else {
            0
        };
        in_s0.push(s0);
        in_s1.push(s1);
    }

    if sample_rate == DSP_AUDIO_SAMPLE_RATE || n_in == 0 {
        let mut out = Vec::with_capacity(n_in * 2);
        for (&s0, &s1) in in_s0.iter().zip(&in_s1) {
            out.push(s0);
            out.push(s1);
        }
        return Ok(out);
    }

    let n_out = (((n_in as u64) * u64::from(DSP_AUDIO_SAMPLE_RATE) + u64::from(sample_rate / 2))
        / u64::from(sample_rate))
    .max(1) as usize;
    let mut out = Vec::with_capacity(n_out * 2);
    let ratio = f64::from(sample_rate) / f64::from(DSP_AUDIO_SAMPLE_RATE);
    for j in 0..n_out {
        #[allow(clippy::cast_precision_loss)]
        let src_pos = (j as f64) * ratio;
        let i0 = src_pos as usize;
        if i0 >= n_in - 1 {
            out.push(in_s0[n_in - 1]);
            out.push(in_s1[n_in - 1]);
        } else {
            #[allow(clippy::cast_precision_loss)]
            let frac = src_pos - (i0 as f64);
            let s0 = f64::from(in_s0[i0]) + f64::from(in_s0[i0 + 1] - in_s0[i0]) * frac;
            let s1 = f64::from(in_s1[i0]) + f64::from(in_s1[i0 + 1] - in_s1[i0]) * frac;
            out.push(clamp_s24(s0.round() as i64));
            out.push(clamp_s24(s1.round() as i64));
        }
    }
    Ok(out)
}

/// Loads a RIFF WAV file from disk and resamples it to 96 kHz signed 24-bit pairs.
pub fn load_wav_96k_pairs(path: &Path) -> Result<Vec<i32>, String> {
    let label = path.display().to_string();
    let meta = fs::metadata(path).map_err(|e| format!("failed to read WAV {label}: {e}"))?;
    if meta.len() < 44 || meta.len() > MAX_WAV_FILE_BYTES {
        return Err(format!(
            "invalid WAV file size ({} bytes) in {label}",
            meta.len()
        ));
    }
    let raw = fs::read(path).map_err(|e| format!("failed to read WAV {label}: {e}"))?;
    decode_wav_96k_pairs(&raw, &label)
}

fn build_wav_96k_mono16_header(payload_bytes: u32) -> [u8; 44] {
    let mut hdr = [0u8; 44];
    let riff_size = 36u32.wrapping_add(payload_bytes);
    let byte_rate = DSP_AUDIO_SAMPLE_RATE * 2;
    hdr[0..4].copy_from_slice(b"RIFF");
    hdr[4..8].copy_from_slice(&riff_size.to_le_bytes());
    hdr[8..12].copy_from_slice(b"WAVE");
    hdr[12..16].copy_from_slice(b"fmt ");
    hdr[16..20].copy_from_slice(&16u32.to_le_bytes());
    hdr[20..22].copy_from_slice(&1u16.to_le_bytes()); // PCM
    hdr[22..24].copy_from_slice(&1u16.to_le_bytes()); // mono
    hdr[24..28].copy_from_slice(&DSP_AUDIO_SAMPLE_RATE.to_le_bytes());
    hdr[28..32].copy_from_slice(&byte_rate.to_le_bytes());
    hdr[32..34].copy_from_slice(&2u16.to_le_bytes()); // block_align
    hdr[34..36].copy_from_slice(&16u16.to_le_bytes()); // bits_per_sample
    hdr[36..40].copy_from_slice(b"data");
    hdr[40..44].copy_from_slice(&payload_bytes.to_le_bytes());
    hdr
}

#[inline]
fn s24_to_s16_le(sample: i32) -> [u8; 2] {
    let s24 = i64::from(clamp_s24(i64::from(sample)));
    let q = if s24 >= 0 {
        (s24 + 128) / 256
    } else {
        -((-s24 + 128) / 256)
    };
    let s16 = q.clamp(-32_768, 32_767) as i16;
    s16.to_le_bytes()
}

/// Encodes captured 96 kHz signed 24-bit `[slot0, slot1, ...]` pairs to a 16-bit mono RIFF PCM WAV.
pub fn encode_wav_96k_mono16(pairs: &[i32]) -> Result<Vec<u8>, String> {
    let n_frames = pairs.len() / 2;
    let payload_bytes = n_frames
        .checked_mul(2)
        .ok_or_else(|| "WAV payload size overflow".to_string())?;
    if payload_bytes > MAX_RIFF_PAYLOAD_BYTES {
        return Err("captured audio exceeds RIFF WAV size limit".to_string());
    }

    let mut buf = Vec::with_capacity(44 + payload_bytes);
    buf.extend_from_slice(&build_wav_96k_mono16_header(payload_bytes as u32));
    for i in 0..n_frames {
        buf.extend_from_slice(&s24_to_s16_le(pairs[i * 2]));
    }
    Ok(buf)
}

/// Writes captured 96 kHz pairs to a 16-bit mono RIFF PCM WAV file at `path`.
pub fn write_wav_96k_mono16(path: &Path, pairs: &[i32]) -> Result<(), String> {
    let bytes = encode_wav_96k_mono16(pairs)?;
    fs::write(path, bytes).map_err(|e| format!("failed to write WAV {}: {e}", path.display()))
}

/// Streaming 96 kHz 16-bit mono RIFF PCM WAV writer for bounded-memory interactive capture.
///
/// Writes a placeholder 44-byte RIFF header at creation, streams incremental `McASP0` frames
/// with [`Self::append_pairs`], and patches the final RIFF and data chunk sizes in [`Self::finish`]
/// (and best-effort on [`Drop`]).
pub struct Wav96kMono16Writer {
    writer: BufWriter<File>,
    path: PathBuf,
    payload_bytes: u32,
    finished: bool,
}

impl Wav96kMono16Writer {
    /// Creates `path` and writes the initial 44-byte RIFF/WAVE header.
    pub fn create(path: &Path) -> Result<Self, String> {
        let file = File::create(path)
            .map_err(|e| format!("failed to create WAV {}: {e}", path.display()))?;
        let mut writer = BufWriter::new(file);
        writer
            .write_all(&build_wav_96k_mono16_header(0))
            .map_err(|e| format!("failed to write WAV header {}: {e}", path.display()))?;
        Ok(Self {
            writer,
            path: path.to_path_buf(),
            payload_bytes: 0,
            finished: false,
        })
    }

    /// Appends interleaved 96 kHz `[slot0, slot1, ...]` pairs as 16-bit mono PCM samples.
    pub fn append_pairs(&mut self, pairs: &[i32]) -> Result<(), String> {
        let n_frames = pairs.len() / 2;
        if n_frames == 0 {
            return Ok(());
        }
        let add_bytes = n_frames
            .checked_mul(2)
            .ok_or_else(|| "WAV payload size overflow".to_string())?;
        let new_total = (self.payload_bytes as usize)
            .checked_add(add_bytes)
            .ok_or_else(|| "WAV payload size overflow".to_string())?;
        if new_total > MAX_RIFF_PAYLOAD_BYTES {
            return Err("captured audio exceeds RIFF WAV size limit".to_string());
        }
        for i in 0..n_frames {
            self.writer
                .write_all(&s24_to_s16_le(pairs[i * 2]))
                .map_err(|e| format!("failed to write WAV {}: {e}", self.path.display()))?;
        }
        self.payload_bytes = new_total as u32;
        Ok(())
    }

    fn patch_header(&mut self) -> Result<(), String> {
        self.writer
            .flush()
            .map_err(|e| format!("failed to flush WAV {}: {e}", self.path.display()))?;
        let file = self.writer.get_mut();
        let riff_size = 36u32.wrapping_add(self.payload_bytes);
        file.seek(SeekFrom::Start(4))
            .and_then(|_| file.write_all(&riff_size.to_le_bytes()))
            .and_then(|()| file.seek(SeekFrom::Start(40)))
            .and_then(|_| file.write_all(&self.payload_bytes.to_le_bytes()))
            .and_then(|()| file.flush())
            .map_err(|e| format!("failed to finalize WAV header {}: {e}", self.path.display()))
    }

    /// Flushes buffered audio samples and patches the RIFF/data chunk headers.
    pub fn finish(mut self) -> Result<(), String> {
        self.finished = true;
        self.patch_header()
    }
}

impl Drop for Wav96kMono16Writer {
    fn drop(&mut self) {
        if !self.finished {
            let _ = self.patch_header();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_96k_mono16_wav() {
        let pairs = vec![0x0010_0000, 0, -0x0020_0000, 0, 0x007f_ff00, 0];
        let wav = encode_wav_96k_mono16(&pairs).expect("encode");
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");

        let decoded = decode_wav_96k_pairs(&wav, "mem.wav").expect("decode");
        assert_eq!(decoded, pairs);
    }

    #[test]
    fn resamples_48k_to_96k() {
        let mut wav = Vec::new();
        let samples: [i16; 2] = [0, 1000];
        let payload = (samples.len() * 2) as u32;
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + payload).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&48_000u32.to_le_bytes());
        wav.extend_from_slice(&96_000u32.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&payload.to_le_bytes());
        for s in samples {
            wav.extend_from_slice(&s.to_le_bytes());
        }

        let decoded = decode_wav_96k_pairs(&wav, "48k.wav").expect("resample");
        assert_eq!(decoded.len(), 8); // 4 frames * 2 slots
        assert_eq!(decoded[0], 0);
        assert_eq!(decoded[2], 500 * 256);
        assert_eq!(decoded[4], 1000 * 256);
        assert_eq!(decoded[6], 1000 * 256);
    }

    #[test]
    fn streaming_writer_matches_batch_encoder() {
        let dir = std::env::temp_dir().join(format!("ft891-tui-wav-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("stream.wav");

        let chunk1 = vec![0x0010_0000, 123, -0x0020_0000, -456];
        let chunk2 = vec![0x007f_ff00, 0, -0x007f_ff00, 999];
        let mut combined = chunk1.clone();
        combined.extend_from_slice(&chunk2);

        let mut writer = Wav96kMono16Writer::create(&path).expect("create");
        writer.append_pairs(&chunk1).expect("chunk1");
        writer.append_pairs(&chunk2).expect("chunk2");
        writer.finish().expect("finish");

        let streamed = fs::read(&path).expect("read streamed");
        let expected = encode_wav_96k_mono16(&combined).expect("batch encode");
        assert_eq!(streamed, expected);

        let _ = fs::remove_file(&path);
        let _ = fs::remove_dir(&dir);
    }

    #[test]
    fn rejects_invalid_header() {
        let err = decode_wav_96k_pairs(b"not a wav", "bad.wav").unwrap_err();
        assert!(err.contains("invalid RIFF/WAVE"));
    }
}
