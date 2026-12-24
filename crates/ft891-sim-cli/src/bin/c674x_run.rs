//! Native CLI runner for the FT-891 TMS320C6746 DSP system emulator.
//!
//! Clean-room Rust port of `ft-891-firmware-study/sim/c674x_run.c`. Loads a
//! decoded 256 KiB DSP L2 RAM binary, runs the `ft891-sim-core` C674x CPU +
//! peripheral board model, supports RIFF WAV audio injection/capture, timed
//! UART0 command injection, strict 368.64 MHz CPU-budget profiling, and
//! fail-loudly DVS NOR flash safety guards.
//!
//! Emits all 37 JSON metrics fields plus the structured `profile` object and
//! `dvs_flash_guard` / `timed_cmds_injected` telemetry.

use std::env;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::process::ExitCode;
use std::sync::{Arc, Mutex};

use ft891_sim_core::c674x::C674xStatus;
use ft891_sim_core::dsp_board::{
    C674xAotHook, DSP_ADDR_ENTRY, DSP_AUDIO_SAMPLE_RATE, DSP_CPU_HZ, DSP_FRAME4MS_BUDGET_CYCLES,
    DSP_INT5_BUDGET_CYCLES, DSP_L2_SIZE, DSP_TIMED_CMD_MAX, DSP_UART_CMD_BYTES, DspAudioHandler,
    DspBoard, DspGuardTrip, dsp_guard_trip_name,
};
use ft891_sim_jit::{C674xJit, JitOptions};

const MAX_PATCH_NAMES: usize = 32;
const MAX_WAV_FILE_BYTES: u64 = 256 * 1024 * 1024;

/* ---- Portable Little-Endian & PCM Helpers ---- */

#[inline]
fn rd_le16(p: &[u8]) -> u16 {
    u16::from_le_bytes([p[0], p[1]])
}

#[inline]
fn rd_le32(p: &[u8]) -> u32 {
    u32::from_le_bytes([p[0], p[1], p[2], p[3]])
}

#[inline]
fn clamp_s24(v: i64) -> i32 {
    v.clamp(-8_388_608, 8_388_607) as i32
}

#[inline]
fn s24_to_s16(s: i32) -> i16 {
    let v = i64::from(clamp_s24(i64::from(s)));
    let q = if v >= 0 {
        (v + 128) / 256
    } else {
        -((-v + 128) / 256)
    };
    q.clamp(-32_768, 32_767) as i16
}

#[allow(clippy::cast_possible_wrap)]
fn pcm_decode_s24(p: &[u8], fmt_tag: u16, bits: u16) -> i32 {
    if fmt_tag == 1 {
        if bits == 16 {
            let s16 = rd_le16(p) as i16;
            return i32::from(s16) * 256;
        }
        if bits == 24 {
            let mut u = u32::from(p[0]) | (u32::from(p[1]) << 8) | (u32::from(p[2]) << 16);
            if (u & 0x0080_0000) != 0 {
                u |= 0xff00_0000;
            }
            return u as i32;
        }
        if bits == 32 {
            let s32 = rd_le32(p) as i32;
            let v = i64::from(s32);
            let q = if v >= 0 { v / 256 } else { -((-v) / 256) };
            return clamp_s24(q);
        }
    } else if fmt_tag == 3 && bits == 32 {
        let f = f32::from_bits(rd_le32(p));
        if f.is_nan() {
            return 0;
        }
        let d = f64::from(f).clamp(-1.0, 1.0) * 8_388_607.0;
        #[allow(clippy::cast_possible_truncation)]
        let q = if d >= 0.0 {
            (d + 0.5) as i64
        } else {
            (d - 0.5) as i64
        };
        return clamp_s24(q);
    }
    0
}

const fn wav_sample_rate_supported(sr: u32) -> bool {
    matches!(
        sr,
        8_000 | 12_000 | 16_000 | 24_000 | 32_000 | 44_100 | 48_000 | 96_000
    )
}

/* ---- WAV Audio Buffer & McASP0 Handler ---- */

#[derive(Default)]
struct WavAudioState {
    rx_pairs: Vec<i32>,
    rx_pos: usize,
    has_rx: bool,
    tx_pairs: Vec<i32>,
    tx_capture_enabled: bool,
}

struct SharedWavHandler {
    state: Arc<Mutex<WavAudioState>>,
}

impl DspAudioHandler for SharedWavHandler {
    fn has_rx(&self) -> bool {
        self.state.lock().is_ok_and(|g| g.has_rx)
    }

    fn read_rx_frame(&mut self) -> (i32, i32) {
        let Ok(mut g) = self.state.lock() else {
            return (0, 0);
        };
        let frames = g.rx_pairs.len() / 2;
        if g.rx_pos < frames {
            let idx = g.rx_pos;
            g.rx_pos += 1;
            (g.rx_pairs[idx * 2], g.rx_pairs[idx * 2 + 1])
        } else {
            (0, 0)
        }
    }

    fn has_tx(&self) -> bool {
        self.state.lock().is_ok_and(|g| g.tx_capture_enabled)
    }

    fn write_tx_frame(&mut self, slot0: i32, slot1: i32) {
        let Ok(mut g) = self.state.lock() else {
            return;
        };
        if !g.tx_capture_enabled {
            return;
        }
        g.tx_pairs.push(clamp_s24(i64::from(slot0)));
        g.tx_pairs.push(clamp_s24(i64::from(slot1)));
    }
}

#[allow(clippy::too_many_lines)]
fn wav_load_bytes(raw: &[u8], path: &str) -> Result<Vec<i32>, String> {
    const GUID_PCM: [u8; 16] = [
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b,
        0x71,
    ];
    const GUID_FLOAT: [u8; 16] = [
        0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b,
        0x71,
    ];

    if raw.len() < 44 || (raw.len() as u64) > MAX_WAV_FILE_BYTES {
        return Err(format!(
            "wav-in: invalid WAV file size ({} bytes): {path}",
            raw.len()
        ));
    }
    if &raw[0..4] != b"RIFF" || &raw[8..12] != b"WAVE" {
        return Err(format!("wav-in: invalid RIFF/WAVE header in {path}"));
    }

    let mut have_fmt = false;
    let mut have_data = false;
    let mut audio_fmt = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut block_align = 0u16;
    let mut bits = 0u16;
    let mut data_slice: &[u8] = &[];

    let mut pos = 12usize;
    while pos + 8 <= raw.len() {
        let hdr = &raw[pos..pos + 4];
        let chunk_sz = rd_le32(&raw[pos + 4..pos + 8]) as usize;
        let payload = pos + 8;
        if chunk_sz > raw.len() - payload {
            let tag = String::from_utf8_lossy(hdr);
            return Err(format!("wav-in: truncated chunk '{tag}' in {path}"));
        }
        let body = &raw[payload..payload + chunk_sz];
        if hdr == b"fmt " {
            if chunk_sz < 16 {
                return Err(format!(
                    "wav-in: fmt chunk too small ({chunk_sz} bytes) in {path}"
                ));
            }
            audio_fmt = rd_le16(&body[0..2]);
            channels = rd_le16(&body[2..4]);
            sample_rate = rd_le32(&body[4..8]);
            block_align = rd_le16(&body[12..14]);
            bits = rd_le16(&body[14..16]);
            if audio_fmt == 0xfffe {
                if chunk_sz < 40 {
                    return Err(format!(
                        "wav-in: truncated WAVE_FORMAT_EXTENSIBLE chunk in {path}"
                    ));
                }
                let sub = &body[24..40];
                if sub == GUID_PCM {
                    audio_fmt = 1;
                } else if sub == GUID_FLOAT {
                    audio_fmt = 3;
                } else {
                    return Err(format!(
                        "wav-in: unsupported WAVE_FORMAT_EXTENSIBLE SubFormat in {path}"
                    ));
                }
            }
            have_fmt = true;
        } else if hdr == b"data" {
            data_slice = body;
            have_data = true;
        }
        let next_pos = payload
            .saturating_add(chunk_sz)
            .saturating_add(chunk_sz & 1);
        if next_pos <= pos {
            break;
        }
        pos = next_pos;
    }

    if !have_fmt || !have_data {
        return Err(format!(
            "wav-in: missing required fmt/data chunks in {path}"
        ));
    }
    if channels != 1 && channels != 2 {
        return Err(format!(
            "wav-in: unsupported channel count {channels} (expected 1 or 2) in {path}"
        ));
    }
    if !((audio_fmt == 1 && matches!(bits, 16 | 24 | 32)) || (audio_fmt == 3 && bits == 32)) {
        return Err(format!(
            "wav-in: unsupported WAV format={audio_fmt} bits={bits} in {path}"
        ));
    }
    if !wav_sample_rate_supported(sample_rate) {
        return Err(format!(
            "wav-in: unsupported sample rate {sample_rate} Hz in {path} (supported: 8000, 12000, 16000, 24000, 32000, 44100, 48000, 96000 Hz)"
        ));
    }

    let bytes_per_sample = usize::from(bits) / 8;
    let expected_align = usize::from(channels) * bytes_per_sample;
    if usize::from(block_align) != expected_align {
        return Err(format!(
            "wav-in: invalid block_align {block_align} in {path}"
        ));
    }

    let in_frames = data_slice.len() / usize::from(block_align);
    let mut in_pairs = Vec::with_capacity(in_frames * 2);
    for i in 0..in_frames {
        let frame = &data_slice[i * usize::from(block_align)..];
        in_pairs.push(pcm_decode_s24(frame, audio_fmt, bits));
        if channels == 2 {
            in_pairs.push(pcm_decode_s24(&frame[bytes_per_sample..], audio_fmt, bits));
        } else {
            in_pairs.push(0);
        }
    }

    if sample_rate == DSP_AUDIO_SAMPLE_RATE || in_frames == 0 {
        return Ok(in_pairs);
    }

    // Linear interpolation to native 96 kHz McASP0 sample rate.
    let out_u64 = ((in_frames as u64) * u64::from(DSP_AUDIO_SAMPLE_RATE)
        + u64::from(sample_rate / 2))
        / u64::from(sample_rate);
    #[allow(clippy::cast_possible_truncation)]
    let out_frames = out_u64 as usize;
    let mut out_pairs = Vec::with_capacity(out_frames * 2);
    let step = f64::from(sample_rate) / f64::from(DSP_AUDIO_SAMPLE_RATE);
    for k in 0..out_frames {
        #[allow(clippy::cast_precision_loss)]
        let src_pos = (k as f64) * step;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let mut idx0 = src_pos as usize;
        if idx0 >= in_frames {
            idx0 = in_frames - 1;
        }
        let idx1 = if idx0 + 1 < in_frames { idx0 + 1 } else { idx0 };
        #[allow(clippy::cast_precision_loss)]
        let frac = src_pos - (idx0 as f64);
        for ch in 0..2 {
            let a = f64::from(in_pairs[idx0 * 2 + ch]);
            let b = f64::from(in_pairs[idx1 * 2 + ch]);
            let v = a + (b - a) * frac;
            #[allow(clippy::cast_possible_truncation)]
            let q = if v >= 0.0 {
                (v + 0.5) as i64
            } else {
                (v - 0.5) as i64
            };
            out_pairs.push(clamp_s24(q));
        }
    }
    Ok(out_pairs)
}

fn wav_load_file(path: &str) -> Result<Vec<i32>, String> {
    let meta = fs::metadata(path).map_err(|_| format!("wav-in: failed to open {path}"))?;
    if meta.len() < 44 || meta.len() > MAX_WAV_FILE_BYTES {
        return Err(format!(
            "wav-in: invalid WAV file size ({} bytes): {path}",
            meta.len()
        ));
    }
    let raw = fs::read(path).map_err(|_| format!("wav-in: failed to open {path}"))?;
    wav_load_bytes(&raw, path)
}

fn wav_encode_to_writer<W: Write>(
    writer: &mut W,
    tx_pairs: &[i32],
    bits: u16,
    stereo: bool,
) -> Result<(), String> {
    let channels: u16 = if stereo { 2 } else { 1 };
    let bytes_per_sample = bits / 8;
    let block_align = channels * bytes_per_sample;
    let sample_rate = DSP_AUDIO_SAMPLE_RATE;
    let byte_rate = sample_rate * u32::from(block_align);
    let frame_count = tx_pairs.len() / 2;
    let data_bytes_u64 = (frame_count as u64) * u64::from(block_align);
    if data_bytes_u64 > 0x7fff_ffff {
        return Err("wav-out: captured audio exceeds RIFF WAV size limit".to_string());
    }
    #[allow(clippy::cast_possible_truncation)]
    let data_bytes = data_bytes_u64 as u32;
    let riff_size = 36u32 + data_bytes;

    let mut hdr = [0u8; 44];
    hdr[0..4].copy_from_slice(b"RIFF");
    hdr[4..8].copy_from_slice(&riff_size.to_le_bytes());
    hdr[8..12].copy_from_slice(b"WAVE");
    hdr[12..16].copy_from_slice(b"fmt ");
    hdr[16..20].copy_from_slice(&16u32.to_le_bytes());
    hdr[20..22].copy_from_slice(&1u16.to_le_bytes());
    hdr[22..24].copy_from_slice(&channels.to_le_bytes());
    hdr[24..28].copy_from_slice(&sample_rate.to_le_bytes());
    hdr[28..32].copy_from_slice(&byte_rate.to_le_bytes());
    hdr[32..34].copy_from_slice(&block_align.to_le_bytes());
    hdr[34..36].copy_from_slice(&bits.to_le_bytes());
    hdr[36..40].copy_from_slice(b"data");
    hdr[40..44].copy_from_slice(&data_bytes.to_le_bytes());
    writer
        .write_all(&hdr)
        .map_err(|_| "wav-out: failed to write WAV header".to_string())?;

    for i in 0..frame_count {
        for ch in 0..usize::from(channels) {
            let s24 = tx_pairs[i * 2 + ch];
            if bits == 16 {
                let b2 = s24_to_s16(s24).to_le_bytes();
                writer
                    .write_all(&b2)
                    .map_err(|_| "wav-out: write error".to_string())?;
            } else {
                #[allow(clippy::cast_sign_loss)]
                let u = clamp_s24(i64::from(s24)) as u32;
                let b3 = [
                    (u & 0xff) as u8,
                    ((u >> 8) & 0xff) as u8,
                    ((u >> 16) & 0xff) as u8,
                ];
                writer
                    .write_all(&b3)
                    .map_err(|_| "wav-out: write error".to_string())?;
            }
        }
    }
    writer
        .flush()
        .map_err(|_| "wav-out: failed to flush output".to_string())
}

fn wav_write_file(path: &str, tx_pairs: &[i32], bits: u16, stereo: bool) -> Result<(), String> {
    let f = File::create(path).map_err(|_| format!("wav-out: failed to open {path}"))?;
    let mut w = BufWriter::new(f);
    wav_encode_to_writer(&mut w, tx_pairs, bits, stereo).map_err(|e| format!("{e}: {path}"))
}

/* ---- Timed Command Parser (--cmd <ms>:<hex>) ---- */

#[derive(Clone, Debug, Eq, PartialEq)]
struct CliTimedCmd {
    trigger_cycle: u64,
    bytes: [u8; DSP_UART_CMD_BYTES],
    len: usize,
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(10 + (b - b'a')),
        b'A'..=b'F' => Some(10 + (b - b'A')),
        _ => None,
    }
}

fn parse_timed_cmd(arg: &str) -> Option<CliTimedCmd> {
    let (ms_str, hex_str) = arg.split_once(':')?;
    if ms_str.is_empty() {
        return None;
    }
    let ms: f64 = ms_str.parse().ok()?;
    if ms.is_nan() || !(0.0..=1e9).contains(&ms) {
        return None;
    }
    let mut bytes = [0u8; DSP_UART_CMD_BYTES];
    let mut len = 0usize;
    let mut hi: Option<u8> = None;
    for b in hex_str.bytes() {
        if matches!(b, b' ' | b'_' | b'\t') {
            continue;
        }
        let nib = hex_nibble(b)?;
        if let Some(h) = hi.take() {
            if len >= DSP_UART_CMD_BYTES {
                return None;
            }
            bytes[len] = (h << 4) | nib;
            len += 1;
        } else {
            hi = Some(nib);
        }
    }
    if hi.is_some() || len == 0 {
        return None;
    }
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    let trigger_cycle = ((ms * (DSP_CPU_HZ as f64)) / 1000.0 + 0.5) as u64;
    Some(CliTimedCmd {
        trigger_cycle,
        bytes,
        len,
    })
}

fn parse_u64_c_style(s: &str) -> Option<u64> {
    let s = s.trim();
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok()
    } else if s.starts_with('0') && s.len() > 1 {
        u64::from_str_radix(&s[1..], 8).ok()
    } else {
        s.parse::<u64>().ok()
    }
}

fn parse_i64_c_style(s: &str) -> Option<i64> {
    let s = s.trim();
    if let Some(rest) = s.strip_prefix('-') {
        let v = parse_u64_c_style(rest)?;
        i64::try_from(v).ok().and_then(i64::checked_neg)
    } else {
        let rest = s.strip_prefix('+').unwrap_or(s);
        let v = parse_u64_c_style(rest)?;
        i64::try_from(v).ok()
    }
}

/* ---- JSON Report Formatting ---- */

fn json_write_escaped<W: Write>(w: &mut W, s: &str) -> io::Result<()> {
    w.write_all(b"\"")?;
    for b in s.bytes() {
        match b {
            b'\\' => w.write_all(b"\\\\")?,
            b'"' => w.write_all(b"\\\"")?,
            b'\n' => w.write_all(b"\\n")?,
            b'\r' => w.write_all(b"\\r")?,
            b'\t' => w.write_all(b"\\t")?,
            0x00..=0x1f => write!(w, "\\u{b:04x}")?,
            _ => w.write_all(&[b])?,
        }
    }
    w.write_all(b"\"")
}

fn json_write_hex_bytes<W: Write>(w: &mut W, buf: &[u8]) -> io::Result<()> {
    w.write_all(b"\"")?;
    for &b in buf {
        write!(w, "{b:02x}")?;
    }
    w.write_all(b"\"")
}

const fn status_name(status: C674xStatus) -> &'static str {
    match status {
        C674xStatus::Ok => "ok",
        C674xStatus::Idle => "idle",
        C674xStatus::FaultUnimpl => "fault_unimpl",
        C674xStatus::FaultBus => "fault_bus",
        C674xStatus::FaultIdleDeadlock => "fault_idle_deadlock",
        C674xStatus::FaultPrivilege => "fault_privilege",
        C674xStatus::FaultFlashWrite => "fault_flash_write",
        C674xStatus::FaultDecode => "fault_decode",
        C674xStatus::FaultPipeline => "fault_pipeline",
    }
}

#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn write_json_report<W: Write>(
    w: &mut W,
    board: &DspBoard,
    entry_pc: u32,
    patch_names: &[String],
) -> io::Result<()> {
    let c = &board.cpu;
    let s = &board.state;
    let p = &s.profile;

    let sim_ms = ((c.cycle as f64) * 1000.0) / (DSP_CPU_HZ as f64);
    let int5_avg = if p.int5_count > 0 {
        (p.int5_cycles_sum as f64) / (p.int5_count as f64)
    } else {
        0.0
    };
    let f4_avg = if p.frame4ms_count > 0 {
        (p.frame4ms_active_sum as f64) / (p.frame4ms_count as f64)
    } else {
        0.0
    };
    let gp1_0_duty = if c.cycle > 0 {
        ((p.gp1_0_high_cycles as f64) * 100.0) / (c.cycle as f64)
    } else {
        0.0
    };
    let gp1_1_duty = if c.cycle > 0 {
        ((p.gp1_1_high_cycles as f64) * 100.0) / (c.cycle as f64)
    } else {
        0.0
    };
    let gp1_0_avg = if p.gp1_0_pulse_count > 0 {
        (p.gp1_0_cycles_sum as f64) / (p.gp1_0_pulse_count as f64)
    } else {
        0.0
    };
    let gp1_1_avg = if p.gp1_1_pulse_count > 0 {
        (p.gp1_1_cycles_sum as f64) / (p.gp1_1_pulse_count as f64)
    } else {
        0.0
    };

    let spi_rate_hz =
        if s.spi1_steady_transfers > 1 && s.spi1_last_steady_cycle > s.spi1_first_steady_cycle {
            (((s.spi1_steady_transfers - 1) as f64) * (DSP_CPU_HZ as f64))
                / ((s.spi1_last_steady_cycle - s.spi1_first_steady_cycle) as f64)
        } else {
            0.0
        };

    let target_met = board.target_reached();
    let cpu_status = C674xStatus::from_u8(c.status);
    let report_status = if cpu_status == C674xStatus::Ok && !target_met {
        "budget_exhausted"
    } else {
        status_name(cpu_status)
    };
    #[allow(clippy::cast_possible_wrap)]
    let gie_cycle: i64 = if c.gie_enabled_cycle == u64::MAX {
        -1
    } else {
        c.gie_enabled_cycle as i64
    };

    writeln!(w, "{{")?;
    writeln!(w, "  \"status\": \"{report_status}\",")?;
    writeln!(w, "  \"target_reached\": {target_met},")?;
    writeln!(w, "  \"entry_pc\": \"0x{entry_pc:08x}\",")?;
    writeln!(w, "  \"final_pc\": \"0x{:08x}\",", c.pc)?;
    writeln!(w, "  \"reached_dsp_main\": {},", s.reached_main)?;
    writeln!(w, "  \"reached_dsp_main_cycle\": {},", s.reached_main_cycle)?;
    writeln!(w, "  \"gie_enabled_cycle\": {gie_cycle},")?;
    writeln!(w, "  \"total_cycles\": {},", c.cycle)?;
    writeln!(w, "  \"active_cycles\": {},", c.active_cycles)?;
    writeln!(w, "  \"idle_cycles\": {},", c.idle_cycles)?;
    writeln!(w, "  \"megpd_sleep_cycles\": {},", s.megpd_sleep_cycles)?;
    writeln!(w, "  \"idle_entries\": {},", s.idle_entries)?;
    writeln!(w, "  \"megpd_idle_entries\": {},", s.megpd_idle_entries)?;
    writeln!(w, "  \"packets_executed\": {},", c.packets_executed)?;
    writeln!(w, "  \"simulated_ms\": {sim_ms:.3},")?;
    writeln!(w, "  \"wakeups\": {{")?;
    for (n, &count) in s.wakeups.iter().enumerate().take(9).skip(4) {
        let comma = if n < 8 { "," } else { "" };
        writeln!(w, "    \"{n}\": {count}{comma}")?;
    }
    writeln!(w, "  }},")?;
    writeln!(w, "  \"int5_frames\": {},", s.int5_frames)?;
    writeln!(
        w,
        "  \"audio_frames_published\": {},",
        s.audio_frames_published
    )?;
    writeln!(
        w,
        "  \"audio_frames_consumed\": {},",
        s.audio_frames_consumed
    )?;
    writeln!(w, "  \"audio_frame_overruns\": {},", s.audio_frame_overruns)?;
    writeln!(w, "  \"tx_audio_blocks\": {},", s.tx_audio_blocks)?;
    writeln!(
        w,
        "  \"tx_audio_checksum\": \"0x{:016x}\",",
        s.tx_audio_checksum
    )?;
    writeln!(w, "  \"spi1_transfers\": {},", s.spi1_transfers)?;
    writeln!(w, "  \"spi1_rate_hz\": {spi_rate_hz:.1},")?;
    writeln!(w, "  \"int7_wakeups\": {},", s.int7_wakeups)?;
    writeln!(w, "  \"epwm1_cmpb_writes\": {},", s.epwm_cmpb_writes)?;
    writeln!(w, "  \"epwm1_cmpb_last\": {},", s.epwm_cmpb_last)?;
    writeln!(w, "  \"uart0_tx_count\": {},", s.uart_tx_count)?;
    writeln!(w, "  \"uart0_rx_count\": {},", s.uart_rx_count)?;
    writeln!(
        w,
        "  \"uart0_max_reply_latency_cycles\": {},",
        s.uart_max_reply_latency_cycles
    )?;
    let max_lat_us = ((s.uart_max_reply_latency_cycles as f64) * 1_000_000.0) / (DSP_CPU_HZ as f64);
    writeln!(w, "  \"uart0_max_reply_latency_us\": {max_lat_us:.2},")?;
    writeln!(w, "  \"uart0_replies\": [")?;
    let cmd_cnt = usize::from(s.uart_cmd_count);
    for (i, cmd) in s.uart_cmds.iter().enumerate().take(cmd_cnt) {
        let lat = if cmd.sent_cycle >= 0 && cmd.last_reply_cycle >= 0 {
            cmd.last_reply_cycle - cmd.sent_cycle
        } else {
            -1
        };
        let lat_us = if lat >= 0 {
            ((lat as f64) * 1_000_000.0) / (DSP_CPU_HZ as f64)
        } else {
            -1.0
        };
        write!(w, "    {{\"label\": ")?;
        json_write_escaped(w, cmd.label_str())?;
        write!(w, ", \"cmd\": ")?;
        json_write_hex_bytes(w, &cmd.tx[..usize::from(cmd.tx_len)])?;
        write!(w, ", \"reply\": ")?;
        json_write_hex_bytes(w, &cmd.reply[..usize::from(cmd.reply_len)])?;
        let comma = if i + 1 < cmd_cnt { "," } else { "" };
        writeln!(
            w,
            ", \"latency_cycles\": {lat}, \"latency_us\": {lat_us:.2}}}{comma}"
        )?;
    }
    writeln!(w, "  ],")?;
    writeln!(w, "  \"tx_toggle_tested\": {},", s.tx_toggle_enabled)?;
    writeln!(w, "  \"tx_active_observed\": {},", s.tx_active_observed)?;
    writeln!(w, "  \"rx_return_observed\": {},", s.rx_return_observed)?;
    writeln!(w, "  \"emifa_writes\": {},", s.emifa_writes)?;
    writeln!(w, "  \"emifa_sbl_faults\": {},", s.emifa_sbl_faults)?;
    write!(w, "  \"patches_applied\": [")?;
    for (i, name) in patch_names.iter().enumerate() {
        if i > 0 {
            w.write_all(b", ")?;
        }
        json_write_escaped(w, name)?;
    }
    writeln!(w, "],")?;
    writeln!(w, "  \"dvs_flash_guard\": {},", s.dvs_flash_guard)?;
    writeln!(
        w,
        "  \"dvs_state_init_writes\": {},",
        s.dvs_state_init_writes
    )?;
    writeln!(
        w,
        "  \"dvs_state_unexpected_writes\": {},",
        s.dvs_state_unexpected_writes
    )?;
    writeln!(w, "  \"timed_cmds_injected\": {},", s.timed_cmds_injected)?;
    writeln!(w, "  \"profile\": {{")?;
    writeln!(w, "    \"cpu_hz\": {DSP_CPU_HZ},")?;
    writeln!(w, "    \"int5_budget_cycles\": {DSP_INT5_BUDGET_CYCLES},")?;
    writeln!(
        w,
        "    \"frame4ms_budget_cycles\": {DSP_FRAME4MS_BUDGET_CYCLES},"
    )?;
    writeln!(w, "    \"int5_count\": {},", p.int5_count)?;
    writeln!(w, "    \"int5_cycles_min\": {},", p.int5_cycles_min)?;
    writeln!(w, "    \"int5_cycles_avg\": {int5_avg:.1},")?;
    writeln!(w, "    \"int5_cycles_max\": {},", p.int5_cycles_max)?;
    writeln!(w, "    \"int5_overruns\": {},", p.int5_overruns)?;
    writeln!(w, "    \"frame4ms_count\": {},", p.frame4ms_count)?;
    writeln!(w, "    \"frame4ms_active_min\": {},", p.frame4ms_active_min)?;
    writeln!(w, "    \"frame4ms_active_avg\": {f4_avg:.1},")?;
    writeln!(w, "    \"frame4ms_active_max\": {},", p.frame4ms_active_max)?;
    writeln!(w, "    \"frame4ms_overruns\": {},", p.frame4ms_overruns)?;
    writeln!(w, "    \"gp1_0_high_cycles\": {},", p.gp1_0_high_cycles)?;
    writeln!(w, "    \"gp1_0_duty_pct\": {gp1_0_duty:.3},")?;
    writeln!(w, "    \"gp1_0_pulse_count\": {},", p.gp1_0_pulse_count)?;
    writeln!(w, "    \"gp1_0_cycles_min\": {},", p.gp1_0_cycles_min)?;
    writeln!(w, "    \"gp1_0_cycles_avg\": {gp1_0_avg:.1},")?;
    writeln!(w, "    \"gp1_0_cycles_max\": {},", p.gp1_0_cycles_max)?;
    writeln!(w, "    \"gp1_1_high_cycles\": {},", p.gp1_1_high_cycles)?;
    writeln!(w, "    \"gp1_1_duty_pct\": {gp1_1_duty:.3},")?;
    writeln!(w, "    \"gp1_1_pulse_count\": {},", p.gp1_1_pulse_count)?;
    writeln!(w, "    \"gp1_1_cycles_min\": {},", p.gp1_1_cycles_min)?;
    writeln!(w, "    \"gp1_1_cycles_avg\": {gp1_1_avg:.1},")?;
    writeln!(w, "    \"gp1_1_cycles_max\": {}", p.gp1_1_cycles_max)?;
    writeln!(w, "  }}")?;
    writeln!(w, "}}")
}

/* ---- CLI Parsing & Entry Point ---- */

#[allow(clippy::struct_excessive_bools)]
struct CliArgs {
    image_path: Option<String>,
    out_json_path: Option<String>,
    wav_in_path: Option<String>,
    wav_out_path: Option<String>,
    wav_bits: u16,
    wav_out_stereo: bool,
    entry_pc: u32,
    min_int5: i64,
    max_cycles: u64,
    timer2_prescale: u64,
    tx_toggle: Option<(i64, i64)>,
    use_uart_script: bool,
    fail_on_overrun: bool,
    allow_dvs_flash: bool,
    use_aot: bool,
    aot_cache_dir: Option<String>,
    aot_cc: Option<String>,
    aot_verbose: bool,
    patch_names: Vec<String>,
    timed_cmds: Vec<CliTimedCmd>,
    show_help: bool,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            image_path: None,
            out_json_path: None,
            wav_in_path: None,
            wav_out_path: None,
            wav_bits: 16,
            wav_out_stereo: false,
            entry_pc: DSP_ADDR_ENTRY,
            min_int5: 40,
            max_cycles: 12_000_000,
            timer2_prescale: 100,
            tx_toggle: None,
            use_uart_script: true,
            fail_on_overrun: false,
            allow_dvs_flash: false,
            use_aot: ft891_sim_jit::jit_supported(),
            aot_cache_dir: None,
            aot_cc: None,
            aot_verbose: false,
            patch_names: Vec::new(),
            timed_cmds: Vec::new(),
            show_help: false,
        }
    }
}

fn usage(prog: &str) {
    eprint!(
        "Usage: {prog} --image <decoded_l2.bin> [options]\n\
         \x20 --entry <hex>           Entry PC (default 0x11816f00)\n\
         \x20 --min-int5 <N>          Minimum INT5 frames (default 40)\n\
         \x20 --max-cycles <N>        Maximum CPU cycles (default 12000000)\n\
         \x20 --timer2-prescale <N>   Timer64P2 prescale (default 100)\n\
         \x20 --tx-toggle <A:B>       INT5 window for GPIO TX toggle (empty disables)\n\
         \x20 --no-uart-script        Disable default 3-command UART0 script\n\
         \x20 --wav-in <path.wav>     Inject PCM16/24/32 or float32 WAV into McASP0 RX (96 kHz)\n\
         \x20 --wav-out <path.wav>    Capture McASP0 TX AF samples to PCM WAV (96 kHz mono)\n\
         \x20 --wav-bits <16|24>      Bit depth for --wav-out PCM WAV (default 16)\n\
         \x20 --wav-out-stereo        Write stereo (slot0=AF, slot1=TX IF) to --wav-out\n\
         \x20 --cmd <ms>:<hex>        Inject UART0 DSP command bytes at <ms> simulated ms (repeatable)\n\
         \x20 --fail-on-overrun       Exit non-zero if audio_frame/int5/frame4ms overruns > 0\n\
         \x20 --budget-fail           Alias for --fail-on-overrun\n\
         \x20 --allow-dvs-flash       Disable DVS NOR/writer/state fail-loudly guards (SBL stays guarded)\n\
         \x20 --aot                   Enable native JIT accelerator (default on supported hosts)\n\
         \x20 --no-aot                Disable native JIT accelerator (use Rust interpreter)\n\
         \x20 --aot-cache-dir <dir>   Accepted for CLI compatibility with C c674x_run\n\
         \x20 --aot-cc <cc>           Accepted for CLI compatibility with C c674x_run\n\
         \x20 --aot-verbose           Log JIT status to stderr\n\
         \x20 --patch-name <id>       Record applied patch ID in JSON report (repeatable)\n\
         \x20 --out-json <path>       Write JSON metrics report to path (default stdout)\n"
    );
}

#[allow(clippy::too_many_lines)]
fn parse_args(args: &[String]) -> Result<CliArgs, String> {
    let mut cfg = CliArgs::default();
    let mut i = 1usize;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |idx: &mut usize| -> Option<&str> {
            if *idx + 1 < args.len() {
                *idx += 1;
                Some(args[*idx].as_str())
            } else {
                None
            }
        };
        match a {
            "--image" => {
                let v =
                    next(&mut i).ok_or_else(|| format!("unknown or incomplete argument: {a}"))?;
                cfg.image_path = Some(v.to_string());
            }
            "--entry" => {
                let v =
                    next(&mut i).ok_or_else(|| format!("unknown or incomplete argument: {a}"))?;
                let parsed = parse_u64_c_style(v).unwrap_or(0);
                #[allow(clippy::cast_possible_truncation)]
                {
                    cfg.entry_pc = parsed as u32;
                }
            }
            "--min-int5" => {
                let v =
                    next(&mut i).ok_or_else(|| format!("unknown or incomplete argument: {a}"))?;
                cfg.min_int5 = parse_i64_c_style(v).unwrap_or(0);
            }
            "--max-cycles" => {
                let v =
                    next(&mut i).ok_or_else(|| format!("unknown or incomplete argument: {a}"))?;
                cfg.max_cycles = parse_u64_c_style(v).unwrap_or(0);
            }
            "--timer2-prescale" => {
                let v =
                    next(&mut i).ok_or_else(|| format!("unknown or incomplete argument: {a}"))?;
                cfg.timer2_prescale = parse_u64_c_style(v).unwrap_or(0);
            }
            "--tx-toggle" => {
                let v =
                    next(&mut i).ok_or_else(|| format!("unknown or incomplete argument: {a}"))?;
                if v.is_empty() {
                    cfg.tx_toggle = None;
                } else {
                    let (a_str, b_str) = v
                        .split_once(':')
                        .ok_or_else(|| format!("invalid --tx-toggle value: {v}"))?;
                    let start = a_str.trim().parse::<i64>().unwrap_or(0);
                    let end = b_str.trim().parse::<i64>().unwrap_or(0);
                    cfg.tx_toggle = Some((start, end));
                }
            }
            "--no-uart-script" => cfg.use_uart_script = false,
            "--wav-in" => {
                let v =
                    next(&mut i).ok_or_else(|| format!("unknown or incomplete argument: {a}"))?;
                cfg.wav_in_path = Some(v.to_string());
            }
            "--wav-out" => {
                let v =
                    next(&mut i).ok_or_else(|| format!("unknown or incomplete argument: {a}"))?;
                cfg.wav_out_path = Some(v.to_string());
            }
            "--wav-bits" => {
                let v =
                    next(&mut i).ok_or_else(|| format!("unknown or incomplete argument: {a}"))?;
                let b = v.parse::<u16>().unwrap_or(0);
                if b != 16 && b != 24 {
                    return Err(format!("invalid --wav-bits value: {v} (expected 16 or 24)"));
                }
                cfg.wav_bits = b;
            }
            "--wav-out-stereo" => cfg.wav_out_stereo = true,
            "--cmd" => {
                let v =
                    next(&mut i).ok_or_else(|| format!("unknown or incomplete argument: {a}"))?;
                if cfg.timed_cmds.len() >= DSP_TIMED_CMD_MAX {
                    return Err(format!("too many --cmd entries (max {DSP_TIMED_CMD_MAX})"));
                }
                let parsed = parse_timed_cmd(v)
                    .ok_or_else(|| format!("invalid --cmd value (expected <ms>:<hex>): {v}"))?;
                cfg.timed_cmds.push(parsed);
            }
            "--fail-on-overrun" | "--budget-fail" => cfg.fail_on_overrun = true,
            "--allow-dvs-flash" => cfg.allow_dvs_flash = true,
            "--aot" => cfg.use_aot = true,
            "--no-aot" => cfg.use_aot = false,
            "--aot-cache-dir" => {
                let v =
                    next(&mut i).ok_or_else(|| format!("unknown or incomplete argument: {a}"))?;
                cfg.aot_cache_dir = Some(v.to_string());
            }
            "--aot-cc" => {
                let v =
                    next(&mut i).ok_or_else(|| format!("unknown or incomplete argument: {a}"))?;
                cfg.aot_cc = Some(v.to_string());
            }
            "--aot-verbose" => cfg.aot_verbose = true,
            "--patch-name" => {
                let v =
                    next(&mut i).ok_or_else(|| format!("unknown or incomplete argument: {a}"))?;
                if cfg.patch_names.len() < MAX_PATCH_NAMES {
                    cfg.patch_names.push(v.to_string());
                }
            }
            "--out-json" => {
                let v =
                    next(&mut i).ok_or_else(|| format!("unknown or incomplete argument: {a}"))?;
                cfg.out_json_path = Some(v.to_string());
            }
            "--help" | "-h" => {
                cfg.show_help = true;
                return Ok(cfg);
            }
            _ => return Err(format!("unknown or incomplete argument: {a}")),
        }
        i += 1;
    }
    Ok(cfg)
}

#[allow(clippy::too_many_lines)]
fn run_cli(args: &[String]) -> u8 {
    let prog = args.first().map_or("c674x-run", String::as_str);
    let cfg = match parse_args(args) {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("{msg}");
            if msg.starts_with("unknown or incomplete") {
                usage(prog);
            }
            return 2;
        }
    };
    if cfg.show_help {
        usage(prog);
        return 0;
    }
    let Some(image_path) = cfg.image_path.as_deref() else {
        eprintln!("missing required --image <path>");
        usage(prog);
        return 2;
    };

    let wav_state = Arc::new(Mutex::new(WavAudioState::default()));
    if let Some(wav_in) = cfg.wav_in_path.as_deref() {
        match wav_load_file(wav_in) {
            Ok(pairs) => {
                if let Ok(mut g) = wav_state.lock() {
                    g.rx_pairs = pairs;
                    g.has_rx = true;
                }
            }
            Err(e) => {
                eprintln!("{e}");
                return 2;
            }
        }
    }
    if cfg.wav_out_path.is_some()
        && let Ok(mut g) = wav_state.lock()
    {
        g.tx_capture_enabled = true;
    }

    let Ok(img_bytes) = fs::read(image_path) else {
        eprintln!("failed to open image: {image_path}");
        return 1;
    };
    if img_bytes.is_empty() {
        eprintln!("empty image: {image_path}");
        return 1;
    }
    let load_len = img_bytes.len().min(DSP_L2_SIZE);

    let mut board = DspBoard::new_boxed();
    board.load_l2(&img_bytes[..load_len]);
    board.cpu.pc = cfg.entry_pc;
    board.state.max_cycles = cfg.max_cycles;
    board.state.target_min_int5 = cfg.min_int5;
    board.state.timer2_prescale = if cfg.timer2_prescale != 0 {
        cfg.timer2_prescale
    } else {
        1
    };

    if cfg.allow_dvs_flash {
        board.ensure_dvs_nor_erased();
        board.set_dvs_flash_guard(false);
        board.set_dvs_cfi(true);
    }
    if cfg.use_uart_script {
        board.add_default_uart_script();
    }
    for cmd in &cfg.timed_cmds {
        let _ = board.add_timed_uart_cmd(cmd.trigger_cycle, &cmd.bytes[..cmd.len]);
    }
    if let Some((start, end)) = cfg.tx_toggle {
        board.set_tx_toggle(start, end);
    }
    if cfg.wav_in_path.is_some() || cfg.wav_out_path.is_some() {
        if cfg.wav_in_path.is_some() {
            board.set_rx_unmuted(true);
        }
        board.set_audio_handler(Some(Box::new(SharedWavHandler {
            state: Arc::clone(&wav_state),
        })));
    }

    let _ = (&cfg.aot_cache_dir, &cfg.aot_cc);
    let mut jit = if cfg.use_aot && ft891_sim_jit::jit_supported() {
        let opts = JitOptions {
            entry_pc: cfg.entry_pc,
            verbose: cfg.aot_verbose,
        };
        C674xJit::attach_dsp_board(&mut board, &opts)
    } else {
        None
    };

    let rc = board.run_with_aot(jit.as_mut().map(|j| j as &mut dyn C674xAotHook));
    if cfg.aot_verbose {
        if let Some(j) = jit.as_ref() {
            let st = j.stats();
            eprintln!(
                "c674x_jit: entries={} fallbacks={} packets={} sploops={} chunks={} cache_hit={} dirty={}",
                st.jit_entries,
                st.fallbacks,
                st.packets_compiled,
                st.sploops_compiled,
                st.chunks_compiled,
                st.cache_hit,
                st.dirty
            );
        } else if cfg.use_aot {
            eprintln!("c674x_jit: unavailable on this host, ran on interpreter");
        }
    }
    if rc != C674xStatus::Ok {
        if board.state.dvs_guard_trip != DspGuardTrip::None {
            let hint = if board.state.dvs_guard_trip == DspGuardTrip::EmifaSbl {
                " (SBL flash region is permanently protected)"
            } else {
                " (pass --allow-dvs-flash to opt out for explicit DVS tests)"
            };
            eprintln!(
                "dvs_flash_guard tripped: reason={} pc=0x{:08x} addr=0x{:08x} cycle={} int5={}{hint}",
                dsp_guard_trip_name(board.state.dvs_guard_trip as u8),
                board.state.dvs_guard_pc,
                board.state.dvs_guard_addr,
                board.cpu.cycle,
                board.state.int5_frames,
            );
        }
        eprintln!(
            "c674x fault: status={} ({}) pc=0x{:08x} fault_pc=0x{:08x} fault_addr=0x{:08x} fault_opcode=0x{:08x} cycle={} packets={} int5={}",
            status_name(rc),
            rc as u8,
            board.cpu.pc,
            board.cpu.fault_pc,
            board.cpu.fault_addr,
            board.cpu.fault_opcode,
            board.cpu.cycle,
            board.cpu.packets_executed,
            board.state.int5_frames,
        );
        return 1;
    }

    if let Some(wav_out) = cfg.wav_out_path.as_deref() {
        let tx_pairs = wav_state
            .lock()
            .map(|g| g.tx_pairs.clone())
            .unwrap_or_default();
        if let Err(e) = wav_write_file(wav_out, &tx_pairs, cfg.wav_bits, cfg.wav_out_stereo) {
            eprintln!("{e}");
            return 1;
        }
    }

    let json_res = if let Some(out_path) = cfg.out_json_path.as_deref() {
        File::create(out_path)
            .map_err(|_| format!("failed to open output JSON: {out_path}"))
            .and_then(|f| {
                let mut w = BufWriter::new(f);
                write_json_report(&mut w, &board, cfg.entry_pc, &cfg.patch_names)
                    .and_then(|()| w.flush())
                    .map_err(|e| format!("failed to write output JSON: {e}"))
            })
    } else {
        let stdout = io::stdout();
        let mut w = BufWriter::new(stdout.lock());
        write_json_report(&mut w, &board, cfg.entry_pc, &cfg.patch_names)
            .and_then(|()| w.flush())
            .map_err(|e| format!("failed to write stdout JSON: {e}"))
    };
    if let Err(e) = json_res {
        eprintln!("{e}");
        return 1;
    }

    if cfg.fail_on_overrun
        && (board.state.audio_frame_overruns > 0
            || board.state.profile.int5_overruns > 0
            || board.state.profile.frame4ms_overruns > 0)
    {
        eprintln!(
            "c674x CPU budget overrun: audio_frame_overruns={} int5_overruns={} (max={}/{}) frame4ms_overruns={} (max={}/{})",
            board.state.audio_frame_overruns,
            board.state.profile.int5_overruns,
            board.state.profile.int5_cycles_max,
            DSP_INT5_BUDGET_CYCLES,
            board.state.profile.frame4ms_overruns,
            board.state.profile.frame4ms_active_max,
            DSP_FRAME4MS_BUDGET_CYCLES,
        );
        return 3;
    }

    0
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    ExitCode::from(run_cli(&args))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ft891_sim_core::dsp_board::DSP_L2_BASE;

    #[test]
    fn timed_cmd_parser_handles_valid_and_invalid_specs() {
        let cmd = parse_timed_cmd("10.5:31 01_00").expect("valid cmd");
        assert_eq!(cmd.len, 3);
        assert_eq!(&cmd.bytes[..3], &[0x31, 0x01, 0x00]);
        assert_eq!(cmd.trigger_cycle, 3_870_720);

        assert!(parse_timed_cmd("bad").is_none());
        assert!(parse_timed_cmd("-1:f0").is_none());
        assert!(parse_timed_cmd("5:").is_none());
        assert!(parse_timed_cmd("5:f").is_none());
        assert!(parse_timed_cmd("5:zz").is_none());
        assert!(parse_timed_cmd("5:00112233445566778899aabbccddeeff00").is_none());
    }

    #[test]
    fn wav_pcm16_and_pcm24_roundtrip_and_resample() {
        // Encode 4 stereo frames at 96 kHz in 24-bit PCM and decode back identically.
        let src = vec![
            0x0012_3456,
            -0x0023_4567,
            0,
            8_388_607,
            -8_388_608,
            1024,
            5,
            -5,
        ];
        let mut buf24 = Vec::new();
        wav_encode_to_writer(&mut buf24, &src, 24, true).expect("encode 24-bit");
        let dec24 = wav_load_bytes(&buf24, "mem24.wav").expect("decode 24-bit");
        assert_eq!(dec24, src);

        // Encode 4 mono frames at 96 kHz in 16-bit PCM.
        let mut buf16 = Vec::new();
        wav_encode_to_writer(&mut buf16, &src, 16, false).expect("encode 16-bit");
        let dec16 = wav_load_bytes(&buf16, "mem16.wav").expect("decode 16-bit");
        assert_eq!(dec16.len(), 8);
        assert_eq!(dec16[1], 0); // mono sets slot1=0
        assert!((dec16[0] - src[0]).abs() <= 256);

        // Resample a 48 kHz mono PCM16 WAV -> doubles frame count to 96 kHz.
        let mut wav48 = buf16.clone();
        wav48[24..28].copy_from_slice(&48_000u32.to_le_bytes());
        wav48[28..32].copy_from_slice(&(48_000u32 * 2).to_le_bytes());
        let dec48 = wav_load_bytes(&wav48, "mem48.wav").expect("resample 48k->96k");
        assert_eq!(dec48.len(), 16); // 4 * 2 frames * 2 slots
    }

    #[test]
    fn json_report_emits_all_expected_keys() {
        let mut board = DspBoard::new_boxed();
        // Minimal 1-instruction loop: NOP (0x00000000) repeated across entry.
        let mut img = vec![0u8; 64];
        img[0..4].copy_from_slice(&0x0000_0000u32.to_le_bytes());
        board.load_l2(&img);
        board.cpu.pc = DSP_L2_BASE;
        board.state.max_cycles = 16;
        board.state.target_min_int5 = -1;
        let rc = board.run();
        assert_eq!(rc, C674xStatus::Ok);

        let mut out = Vec::new();
        let patches = vec!["test-patch".to_string()];
        write_json_report(&mut out, &board, DSP_L2_BASE, &patches).expect("write json");
        let text = String::from_utf8(out).expect("utf8");
        for key in [
            "\"status\": \"ok\"",
            "\"target_reached\": true",
            "\"entry_pc\": \"0x11800000\"",
            "\"total_cycles\":",
            "\"wakeups\": {",
            "\"int5_frames\":",
            "\"tx_audio_checksum\": \"0x",
            "\"uart0_replies\": [",
            "\"patches_applied\": [\"test-patch\"]",
            "\"dvs_flash_guard\": true",
            "\"timed_cmds_injected\": 0",
            "\"profile\": {",
            "\"cpu_hz\": 368640000",
            "\"int5_budget_cycles\": 122880",
            "\"frame4ms_budget_cycles\": 1474560",
            "\"gp1_1_cycles_max\": 0",
        ] {
            assert!(text.contains(key), "missing key {key} in:\n{text}");
        }
    }

    #[test]
    fn cli_arg_parser_validates_flags_and_defaults() {
        let args: Vec<String> = [
            "c674x-run",
            "--image",
            "dsp.bin",
            "--entry",
            "0x11800000",
            "--min-int5",
            "10",
            "--max-cycles",
            "500000",
            "--tx-toggle",
            "4:8",
            "--cmd",
            "2.5:f0",
            "--wav-bits",
            "24",
            "--allow-dvs-flash",
            "--fail-on-overrun",
            "--patch-name",
            "p1",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let cfg = parse_args(&args).expect("parse valid args");
        assert_eq!(cfg.image_path.as_deref(), Some("dsp.bin"));
        assert_eq!(cfg.entry_pc, 0x1180_0000);
        assert_eq!(cfg.min_int5, 10);
        assert_eq!(cfg.max_cycles, 500_000);
        assert_eq!(cfg.tx_toggle, Some((4, 8)));
        assert_eq!(cfg.timed_cmds.len(), 1);
        assert_eq!(cfg.wav_bits, 24);
        assert!(cfg.allow_dvs_flash);
        assert!(cfg.fail_on_overrun);
        assert_eq!(cfg.patch_names, vec!["p1"]);

        let bad_bits: Vec<String> = ["c674x-run", "--wav-bits", "8"]
            .into_iter()
            .map(String::from)
            .collect();
        assert!(parse_args(&bad_bits).is_err());
    }
}
