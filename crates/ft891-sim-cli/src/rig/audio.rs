//! Full-duplex 48 kHz OS audio bridge (`CoreAudio` / `ALSA` / `WASAPI` via `cpal`).
//!
//! Resamples seamlessly between the host device's native sample rate and
//! `DspAudioEngine`'s 48 kHz speaker/microphone rings, supporting real headsets,
//! speakers, and virtual loopback cables such as `BlackHole` or VB-Cable.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use ft891_sim_core::dsp_audio::DspAudioEngine;
#[cfg(feature = "audio")]
use ft891_sim_core::dsp_audio::HOST_AUDIO_SAMPLE_RATE;

const MAX_HOST_RING_SAMPLES: usize = 9_600; // 200 ms at 48 kHz

/// Lists available OS output and input audio devices to stdout.
#[allow(clippy::unnecessary_wraps)]
pub fn print_audio_devices() -> Result<(), String> {
    #[cfg(feature = "audio")]
    {
        use cpal::traits::{DeviceTrait, HostTrait};
        let host = cpal::default_host();
        println!("Audio host: {:?}", host.id());
        println!("\nOutput devices (--audio-out):");
        if let Some(def) = host.default_output_device()
            && let Ok(name) = def.name()
        {
            println!("  [default] {name}");
        }
        if let Ok(devs) = host.output_devices() {
            for dev in devs {
                if let Ok(name) = dev.name() {
                    println!("  - {name}");
                }
            }
        }
        println!("\nInput devices (--audio-in):");
        if let Some(def) = host.default_input_device()
            && let Ok(name) = def.name()
        {
            println!("  [default] {name}");
        }
        if let Ok(devs) = host.input_devices() {
            for dev in devs {
                if let Ok(name) = dev.name() {
                    println!("  - {name}");
                }
            }
        }
        Ok(())
    }
    #[cfg(not(feature = "audio"))]
    {
        Err("ft891-rig was built without the `audio` Cargo feature".to_string())
    }
}

/// Active OS audio bridge connected to speaker output and/or microphone input.
pub struct AudioBridge {
    out_ring: Arc<Mutex<VecDeque<f32>>>,
    in_ring: Arc<Mutex<VecDeque<f32>>>,
    out_label: String,
    in_label: String,
    #[cfg(feature = "audio")]
    _out_stream: Option<cpal::Stream>,
    #[cfg(feature = "audio")]
    _in_stream: Option<cpal::Stream>,
}

impl AudioBridge {
    /// Opens requested output and input audio streams (`"none"` disables a direction,
    /// `"default"` selects the OS default device, otherwise substring-matches a device name).
    pub fn open(out_spec: &str, in_spec: &str) -> Result<Self, String> {
        let out_ring = Arc::new(Mutex::new(VecDeque::with_capacity(MAX_HOST_RING_SAMPLES)));
        let in_ring = Arc::new(Mutex::new(VecDeque::with_capacity(MAX_HOST_RING_SAMPLES)));

        #[cfg(feature = "audio")]
        {
            let (out_stream, out_label) = if out_spec.eq_ignore_ascii_case("none") {
                (None, "none".to_string())
            } else {
                let (s, label) = open_output_stream(out_spec, Arc::clone(&out_ring))?;
                (Some(s), label)
            };

            let (in_stream, in_label) = if in_spec.eq_ignore_ascii_case("none") {
                (None, "none".to_string())
            } else {
                let (s, label) = open_input_stream(in_spec, Arc::clone(&in_ring))?;
                (Some(s), label)
            };

            Ok(Self {
                out_ring,
                in_ring,
                out_label,
                in_label,
                _out_stream: out_stream,
                _in_stream: in_stream,
            })
        }

        #[cfg(not(feature = "audio"))]
        {
            if !out_spec.eq_ignore_ascii_case("none") || !in_spec.eq_ignore_ascii_case("none") {
                return Err(
                    "audio streams requested but ft891-rig was compiled without the `audio` feature (pass --audio-out none --audio-in none)"
                        .to_string(),
                );
            }
            Ok(Self {
                out_ring,
                in_ring,
                out_label: "none".to_string(),
                in_label: "none".to_string(),
            })
        }
    }

    /// Human-readable active output device description.
    pub fn out_label(&self) -> &str {
        &self.out_label
    }

    /// Human-readable active input device description.
    pub fn in_label(&self) -> &str {
        &self.in_label
    }

    /// Pumps audio between `DspAudioEngine` and the live OS audio callbacks.
    pub fn pump(&self, engine: &mut DspAudioEngine, out_muted: bool, af_gain: f32) {
        // 1. Drain 48 kHz speaker audio from DSP engine -> OS output ring.
        let mut spk_buf = [0.0f32; 512];
        let popped = engine.drain_tx_f32(&mut spk_buf);
        if popped > 0
            && self.out_label != "none"
            && let Ok(mut q) = self.out_ring.lock()
        {
            let gain = if out_muted { 0.0 } else { af_gain };
            for &s in &spk_buf[..popped] {
                if q.len() >= MAX_HOST_RING_SAMPLES {
                    let _ = q.pop_front();
                }
                q.push_back((s * gain).clamp(-1.0, 1.0));
            }
        }

        // 2. Drain OS microphone / BlackHole input -> DSP engine 48 kHz mic ring.
        if self.in_label != "none" {
            let mut mic_buf = [0.0f32; 512];
            let mut count = 0usize;
            if let Ok(mut q) = self.in_ring.lock() {
                while count < mic_buf.len() {
                    let Some(s) = q.pop_front() else {
                        break;
                    };
                    mic_buf[count] = s;
                    count += 1;
                }
            }
            if count > 0 {
                let _ = engine.push_mic_f32(&mic_buf[..count]);
            }
        }
    }
}

#[cfg(feature = "audio")]
fn find_device(is_output: bool, spec: &str) -> Result<(cpal::Device, String), String> {
    use cpal::traits::{DeviceTrait, HostTrait};
    let host = cpal::default_host();
    if spec.eq_ignore_ascii_case("default") {
        let dev = if is_output {
            host.default_output_device()
        } else {
            host.default_input_device()
        }
        .ok_or_else(|| {
            format!(
                "no default OS {} audio device found",
                if is_output { "output" } else { "input" }
            )
        })?;
        let name = dev.name().unwrap_or_else(|_| "default".to_string());
        return Ok((dev, name));
    }

    let needle = spec.to_ascii_lowercase();
    let list = if is_output {
        host.output_devices()
    } else {
        host.input_devices()
    }
    .map_err(|e| format!("failed to enumerate audio devices: {e}"))?;

    for dev in list {
        let name = dev.name().unwrap_or_default();
        if name.to_ascii_lowercase().contains(&needle) {
            return Ok((dev, name));
        }
    }
    Err(format!(
        "no {} audio device matching '{spec}' (run --list-audio to see devices)",
        if is_output { "output" } else { "input" }
    ))
}

#[cfg(feature = "audio")]
fn open_output_stream(
    spec: &str,
    ring: Arc<Mutex<VecDeque<f32>>>,
) -> Result<(cpal::Stream, String), String> {
    use cpal::traits::{DeviceTrait, StreamTrait};
    let (dev, name) = find_device(true, spec)?;
    let supported = dev
        .default_output_config()
        .map_err(|e| format!("failed to query output config for '{name}': {e}"))?;
    let sample_format = supported.sample_format();
    let channels = usize::from(supported.channels()).max(1);
    let dev_rate = supported.sample_rate().0;
    let config: cpal::StreamConfig = supported.into();

    let stream = match sample_format {
        cpal::SampleFormat::F32 => {
            build_output_typed::<f32>(&dev, &config, channels, dev_rate, ring)
        }
        cpal::SampleFormat::F64 => {
            build_output_typed::<f64>(&dev, &config, channels, dev_rate, ring)
        }
        cpal::SampleFormat::I16 => {
            build_output_typed::<i16>(&dev, &config, channels, dev_rate, ring)
        }
        cpal::SampleFormat::I32 => {
            build_output_typed::<i32>(&dev, &config, channels, dev_rate, ring)
        }
        cpal::SampleFormat::U16 => {
            build_output_typed::<u16>(&dev, &config, channels, dev_rate, ring)
        }
        cpal::SampleFormat::U32 => {
            build_output_typed::<u32>(&dev, &config, channels, dev_rate, ring)
        }
        cpal::SampleFormat::I8 => build_output_typed::<i8>(&dev, &config, channels, dev_rate, ring),
        cpal::SampleFormat::U8 => build_output_typed::<u8>(&dev, &config, channels, dev_rate, ring),
        other => {
            return Err(format!(
                "unsupported output sample format {other:?} on '{name}'"
            ));
        }
    }
    .map_err(|e| format!("failed to open output stream on '{name}': {e}"))?;
    stream
        .play()
        .map_err(|e| format!("failed to start output stream on '{name}': {e}"))?;
    Ok((stream, format!("{name} ({dev_rate} Hz {sample_format:?})")))
}

#[cfg(feature = "audio")]
fn build_output_typed<T>(
    dev: &cpal::Device,
    config: &cpal::StreamConfig,
    channels: usize,
    dev_rate: u32,
    ring: Arc<Mutex<VecDeque<f32>>>,
) -> Result<cpal::Stream, cpal::BuildStreamError>
where
    T: cpal::SizedSample + cpal::FromSample<f32>,
{
    use cpal::traits::DeviceTrait;
    let step = f64::from(HOST_AUDIO_SAMPLE_RATE) / f64::from(dev_rate.max(8_000));
    let mut frac = 0.0f64;
    let mut prev = 0.0f32;
    let mut curr = 0.0f32;

    dev.build_output_stream(
        config,
        move |data: &mut [T], _: &cpal::OutputCallbackInfo| {
            let Ok(mut q) = ring.lock() else {
                data.fill(T::EQUILIBRIUM);
                return;
            };
            for frame in data.chunks_mut(channels) {
                frac += step;
                while frac >= 1.0 {
                    prev = curr;
                    curr = q.pop_front().unwrap_or(0.0);
                    frac -= 1.0;
                }
                #[allow(clippy::cast_possible_truncation)]
                let t = frac as f32;
                let s = T::from_sample((prev + (curr - prev) * t).clamp(-1.0, 1.0));
                for ch in frame.iter_mut() {
                    *ch = s;
                }
            }
        },
        |err| {
            eprintln!("ft891-rig audio output error: {err}");
        },
        None,
    )
}

#[cfg(feature = "audio")]
fn open_input_stream(
    spec: &str,
    ring: Arc<Mutex<VecDeque<f32>>>,
) -> Result<(cpal::Stream, String), String> {
    use cpal::traits::{DeviceTrait, StreamTrait};
    let (dev, name) = find_device(false, spec)?;
    let supported = dev
        .default_input_config()
        .map_err(|e| format!("failed to query input config for '{name}': {e}"))?;
    let sample_format = supported.sample_format();
    let channels = usize::from(supported.channels()).max(1);
    let dev_rate = supported.sample_rate().0;
    let config: cpal::StreamConfig = supported.into();

    let stream = match sample_format {
        cpal::SampleFormat::F32 => {
            build_input_typed::<f32>(&dev, &config, channels, dev_rate, ring)
        }
        cpal::SampleFormat::F64 => {
            build_input_typed::<f64>(&dev, &config, channels, dev_rate, ring)
        }
        cpal::SampleFormat::I16 => {
            build_input_typed::<i16>(&dev, &config, channels, dev_rate, ring)
        }
        cpal::SampleFormat::I32 => {
            build_input_typed::<i32>(&dev, &config, channels, dev_rate, ring)
        }
        cpal::SampleFormat::U16 => {
            build_input_typed::<u16>(&dev, &config, channels, dev_rate, ring)
        }
        cpal::SampleFormat::U32 => {
            build_input_typed::<u32>(&dev, &config, channels, dev_rate, ring)
        }
        cpal::SampleFormat::I8 => build_input_typed::<i8>(&dev, &config, channels, dev_rate, ring),
        cpal::SampleFormat::U8 => build_input_typed::<u8>(&dev, &config, channels, dev_rate, ring),
        other => {
            return Err(format!(
                "unsupported input sample format {other:?} on '{name}'"
            ));
        }
    }
    .map_err(|e| format!("failed to open input stream on '{name}': {e}"))?;
    stream
        .play()
        .map_err(|e| format!("failed to start input stream on '{name}': {e}"))?;
    Ok((stream, format!("{name} ({dev_rate} Hz {sample_format:?})")))
}

#[cfg(feature = "audio")]
fn build_input_typed<T>(
    dev: &cpal::Device,
    config: &cpal::StreamConfig,
    channels: usize,
    dev_rate: u32,
    ring: Arc<Mutex<VecDeque<f32>>>,
) -> Result<cpal::Stream, cpal::BuildStreamError>
where
    T: cpal::SizedSample,
    f32: cpal::FromSample<T>,
{
    use cpal::Sample;
    use cpal::traits::DeviceTrait;
    let step = f64::from(dev_rate.max(8_000)) / f64::from(HOST_AUDIO_SAMPLE_RATE);
    let mut accum = 0.0f64;
    let mut prev = 0.0f32;

    dev.build_input_stream(
        config,
        move |data: &[T], _: &cpal::InputCallbackInfo| {
            let Ok(mut q) = ring.lock() else {
                return;
            };
            for frame in data.chunks(channels) {
                let mono = f32::from_sample(frame[0]);
                accum += 1.0;
                while accum >= step {
                    accum -= step;
                    let out = f32::midpoint(prev, mono);
                    if q.len() >= MAX_HOST_RING_SAMPLES {
                        let _ = q.pop_front();
                    }
                    q.push_back(out.clamp(-1.0, 1.0));
                }
                prev = mono;
            }
        },
        |err| {
            eprintln!("ft891-rig audio input error: {err}");
        },
        None,
    )
}
