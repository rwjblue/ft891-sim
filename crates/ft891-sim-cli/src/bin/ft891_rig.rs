//! Native real-time Yaesu FT-891 Station Bridge (`ft891-rig`).
//!
//! Hosts the full Tri-MCU FT-891 simulator (`MAIN` + `PANEL` H8SX/1653 +
//! `TMS320C6746` DSP with Cranelift JIT) at real-time 1.0x wall clock, exposing:
//!
//! - A real Unix virtual serial port (PTY) and/or TCP CAT socket so external
//!   ham radio software (`WSJT-X`, `FLDIGI`, `JS8Call`, `Hamlib rigctl -m 1036`,
//!   `Ham2K HaLo`) talks directly to the simulated FT-891.
//! - Full-duplex 48 kHz OS audio (`CoreAudio` / `ALSA` / `WASAPI`, including
//!   virtual loopback devices like `BlackHole` / VB-Cable).
//! - Pluggable RF input: unified virtual HF band, looping stereo SDR I/Q `.wav`
//!   captures, or live `KiwiSDR` I/Q over WebSocket auto-following the FT-891 VFO.
//! - Live Unicode half-block terminal rendering of the 160x48 monochrome LCD.

#[path = "../rig/mod.rs"]
mod rig;

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use ft891_sim_core::board::Board;
use ft891_sim_core::dsp_audio::{AudioScene, DspAudioEngine};
use ft891_sim_core::dsp_board::{C674xAotHook, DSP_ADDR_ENTRY, DspBoard};
use ft891_sim_core::fram::FRAM_SIZE;
use ft891_sim_jit::{C674xJit, JitOptions};

use crate::rig::audio::{AudioBridge, print_audio_devices};
use crate::rig::cat_io::{CatBridge, LocalEnqueueStatus};
use crate::rig::firmware::{DspImage, FirmwareBundle, load_from_files, load_from_zip};
use crate::rig::iq_wav::IqWavPlayer;
use crate::rig::kiwisdr::{KiwiSdrClient, run_kiwi_ws_relay};
use crate::rig::lcd_ui::{RigInputController, TerminalUi, UiStatus};

const STEP_MS: u32 = 4;

static CTRL_C_FLAG: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn handle_sigint(_sig: libc::c_int) {
    CTRL_C_FLAG.store(true, Ordering::Relaxed);
}

#[cfg(unix)]
fn install_signal_handlers() {
    // SAFETY: `handle_sigint` only performs an atomic store (async-signal-safe).
    unsafe {
        libc::signal(
            libc::SIGINT,
            handle_sigint as *const () as libc::sighandler_t,
        );
        libc::signal(
            libc::SIGTERM,
            handle_sigint as *const () as libc::sighandler_t,
        );
    }
}

#[cfg(not(unix))]
fn install_signal_handlers() {}

fn audio_engine_mut(board: &mut Board) -> Option<&mut DspAudioEngine> {
    board
        .dsp
        .as_deref_mut()?
        .state
        .audio_handler
        .as_deref_mut()?
        .as_any_mut()?
        .downcast_mut::<DspAudioEngine>()
}

#[allow(clippy::struct_excessive_bools)]
#[derive(Debug)]
struct RigConfig {
    zip_path: Option<PathBuf>,
    main_path: Option<PathBuf>,
    panel_path: Option<PathBuf>,
    dsp_path: Option<PathBuf>,
    fram_path: Option<PathBuf>,
    enable_pty: bool,
    pty_link: Option<PathBuf>,
    tcp_cat: Option<String>,
    cat_baud_accurate: bool,
    audio_out: String,
    audio_in: String,
    list_audio: bool,
    scene: AudioScene,
    noise_pct: u8,
    qrn: bool,
    tx_monitor: bool,
    iq_wav_path: Option<PathBuf>,
    iq_center_hz: Option<u32>,
    swap_iq: bool,
    kiwisdr: Option<String>,
    kiwi_relay: Option<String>,
    kiwi_user: String,
    kiwi_pass: String,
    lcd: bool,
    use_jit: bool,
    no_dsp: bool,
    boot_ms: u32,
    max_ms: Option<u64>,
    show_help: bool,
}

impl Default for RigConfig {
    fn default() -> Self {
        Self {
            zip_path: None,
            main_path: None,
            panel_path: None,
            dsp_path: None,
            fram_path: None,
            enable_pty: cfg!(unix),
            pty_link: None,
            tcp_cat: None,
            cat_baud_accurate: false,
            audio_out: if cfg!(feature = "audio") {
                "default".to_string()
            } else {
                "none".to_string()
            },
            audio_in: "none".to_string(),
            list_audio: false,
            scene: AudioScene::HfBand,
            noise_pct: 12,
            qrn: false,
            tx_monitor: true,
            iq_wav_path: None,
            iq_center_hz: None,
            swap_iq: false,
            kiwisdr: None,
            kiwi_relay: None,
            kiwi_user: "ft891-rig".to_string(),
            kiwi_pass: "#".to_string(),
            lcd: true,
            use_jit: true,
            no_dsp: false,
            boot_ms: 6_200,
            max_ms: None,
            show_help: false,
        }
    }
}

fn parse_args<I: IntoIterator<Item = String>>(args: I) -> Result<RigConfig, String> {
    let mut cfg = RigConfig::default();
    let mut it = args.into_iter();
    let _prog = it.next();

    while let Some(arg) = it.next() {
        let next_val =
            |flag: &str, iter: &mut dyn Iterator<Item = String>| -> Result<String, String> {
                iter.next()
                    .ok_or_else(|| format!("missing value for {flag}"))
            };
        match arg.as_str() {
            "-h" | "--help" => {
                cfg.show_help = true;
                return Ok(cfg);
            }
            "--list-audio" => cfg.list_audio = true,
            "--zip" => cfg.zip_path = Some(PathBuf::from(next_val("--zip", &mut it)?)),
            "--main" => cfg.main_path = Some(PathBuf::from(next_val("--main", &mut it)?)),
            "--panel" => cfg.panel_path = Some(PathBuf::from(next_val("--panel", &mut it)?)),
            "--dsp" => cfg.dsp_path = Some(PathBuf::from(next_val("--dsp", &mut it)?)),
            "--fram" => cfg.fram_path = Some(PathBuf::from(next_val("--fram", &mut it)?)),
            "--pty" => cfg.enable_pty = true,
            "--no-pty" => cfg.enable_pty = false,
            "--pty-link" => cfg.pty_link = Some(PathBuf::from(next_val("--pty-link", &mut it)?)),
            "--tcp-cat" => cfg.tcp_cat = Some(next_val("--tcp-cat", &mut it)?),
            "--cat-baud-accurate" => cfg.cat_baud_accurate = true,
            "--audio-out" => cfg.audio_out = next_val("--audio-out", &mut it)?,
            "--audio-in" => cfg.audio_in = next_val("--audio-in", &mut it)?,
            "--scene" => {
                let s = next_val("--scene", &mut it)?;
                cfg.scene = match s.to_ascii_lowercase().as_str() {
                    "off" => AudioScene::Off,
                    "hf" | "band" | "hf-band" => AudioScene::HfBand,
                    "cw" | "pileup" | "cw-pileup" => AudioScene::CwPileup,
                    "bench" | "tone" => AudioScene::TestBench,
                    other => {
                        return Err(format!(
                            "unknown --scene '{other}' (expected off, hf, pileup, bench)"
                        ));
                    }
                };
            }
            "--noise" => {
                let v = next_val("--noise", &mut it)?;
                cfg.noise_pct = v
                    .parse::<u8>()
                    .map_err(|_| format!("invalid --noise '{v}'"))?
                    .min(100);
            }
            "--qrn" => cfg.qrn = true,
            "--no-tx-monitor" => cfg.tx_monitor = false,
            "--iq-wav" => cfg.iq_wav_path = Some(PathBuf::from(next_val("--iq-wav", &mut it)?)),
            "--iq-center" => {
                let v = next_val("--iq-center", &mut it)?;
                cfg.iq_center_hz = Some(parse_freq_hz(&v)?);
            }
            "--swap-iq" => cfg.swap_iq = true,
            "--kiwisdr" => cfg.kiwisdr = Some(next_val("--kiwisdr", &mut it)?),
            "--kiwi-relay" => cfg.kiwi_relay = Some(next_val("--kiwi-relay", &mut it)?),
            "--kiwi-user" => cfg.kiwi_user = next_val("--kiwi-user", &mut it)?,
            "--kiwi-pass" => cfg.kiwi_pass = next_val("--kiwi-pass", &mut it)?,
            "--no-lcd" => cfg.lcd = false,
            "--no-jit" => cfg.use_jit = false,
            "--no-dsp" => cfg.no_dsp = true,
            "--boot-ms" => {
                let v = next_val("--boot-ms", &mut it)?;
                cfg.boot_ms = v
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --boot-ms '{v}'"))?;
            }
            "--max-ms" => {
                let v = next_val("--max-ms", &mut it)?;
                cfg.max_ms = Some(
                    v.parse::<u64>()
                        .map_err(|_| format!("invalid --max-ms '{v}'"))?,
                );
            }
            other => return Err(format!("unknown argument '{other}' (try --help)")),
        }
    }

    if cfg.iq_wav_path.is_some() && cfg.kiwisdr.is_some() {
        return Err("--iq-wav and --kiwisdr cannot be used at the same time".to_string());
    }
    if cfg.kiwi_relay.is_some() && cfg.kiwisdr.is_none() {
        return Err("--kiwi-relay requires --kiwisdr <host[:port]>".to_string());
    }
    Ok(cfg)
}

fn parse_freq_hz(s: &str) -> Result<u32, String> {
    let lower = s.trim().to_ascii_lowercase();
    let hz = if let Some(v) = lower.strip_suffix("mhz") {
        (v.parse::<f64>()
            .map_err(|_| format!("invalid frequency '{s}'"))?
            * 1_000_000.0)
            .round() as u32
    } else if let Some(v) = lower.strip_suffix("khz") {
        (v.parse::<f64>()
            .map_err(|_| format!("invalid frequency '{s}'"))?
            * 1_000.0)
            .round() as u32
    } else {
        lower
            .strip_suffix("hz")
            .unwrap_or(&lower)
            .parse::<u32>()
            .map_err(|_| format!("invalid frequency '{s}'"))?
    };
    if !(30_000..=56_000_000).contains(&hz) {
        return Err(format!(
            "frequency {hz} Hz outside FT-891 range (30 kHz..56 MHz)"
        ));
    }
    Ok(hz)
}

fn print_usage() {
    println!(
        "\
ft891-rig — Real-time Yaesu FT-891 Tri-MCU Station Bridge

USAGE:
  ft891-rig --zip <FT-891_Firmware_Update_2022_12.zip> [OPTIONS]
  ft891-rig --main <MAIN.SFL|bin> --panel <PANEL.SFL|bin> [--dsp <DSP.DAT|bin>] [OPTIONS]

FIRMWARE & STATE:
  --zip <path>           Official Yaesu FT-891 firmware update .zip
  --main <path>          MAIN flash image (.SFL or raw 384 KiB .bin)
  --panel <path>         PANEL flash image (.SFL or raw 384 KiB .bin)
  --dsp <path>           DSP firmware (.DAT boot table or raw 256 KiB L2 .bin)
  --fram <path>          Load & persist 32 KiB FRAM radio settings across runs

CAT & AUDIO INTERFACES:
  --pty / --no-pty       Expose virtual Unix serial PTY (default: on on Unix)
  --pty-link <path>      Maintain a stable symlink to the allocated PTY device
  --tcp-cat <host:port>  Expose raw FT-891 CAT over TCP (e.g. 127.0.0.1:4532)
  --cat-baud-accurate    Pace MAIN SCI4 CAT UART by programmed SMR/BRR baud rate (4800–38400 bps)
  --audio-out <spec>     OS output device ('default', 'none', or substring; requires --features audio)
  --audio-in <spec>      OS input device ('default', 'none', or substring; requires --features audio)
  --list-audio           List available CoreAudio/ALSA/WASAPI devices and exit (requires --features audio)

RF INPUT SOURCES:
  --scene <name>         Virtual RF scene: hf (default), pileup, bench, off
  --noise <0..100>       Band noise floor percentage (default: 12)
  --qrn                  Enable atmospheric static crashes (QRN)
  --no-tx-monitor        Disable coherent TX monitor in speaker output
  --iq-wav <path>        Stream a stereo SDR I/Q .wav capture (4..192 kHz)
  --iq-center <freq>     Override I/Q center freq (e.g. 14030kHz, 14.074MHz, 7030000)
  --swap-iq              Swap I and Q channels on I/Q input
  --kiwisdr <host[:port]> Stream live HF I/Q from a KiwiSDR (auto-follows VFO!)
  --kiwi-relay <bind>    Run a loopback-only WebSocket relay (e.g. 127.0.0.1:8074) for browser simulator access to --kiwisdr
  --kiwi-user <name>     KiwiSDR ident_user tag (default: ft891-rig)
  --kiwi-pass <pw>       KiwiSDR password if required (default: #)

RUNTIME & DISPLAY:
  --no-lcd               Disable live Unicode terminal LCD UI (log to stderr)
  --no-jit               Disable Cranelift JIT (run C674x interpreter only)
  --no-dsp               Skip Tri-MCU DSP (fast 100% real-time Dual-MCU CAT + LCD mode)
  --boot-ms <ms>         Fast-forward boot duration in ms (default: 6200)
  --max-ms <ms>          Stop automatically after <ms> simulated runtime
  -h, --help             Show this help message

INTERACTIVE LCD CONTROLS (cross-platform, matches ft891-tui):
  f/a/b/c/l/m/q/v/x/n/k/7/8  Tap all 13 front-panel keys (F/A/B/C/L/M latch holds for chords)
  1 / 2 / N                  Timed hold presets: short [F] 350ms, menu [F] 1250ms, [BAND] 1200ms
  Arrows / , . [ ] / - =     Turn VFO dial and MULTI knob (_/+ RF-SQL, 9/0 AF pot)
  Space/p  d/h  t  s         Toggle PTT, CW Dot/Dash paddles, virtual FC-50, RF Scope
  :  ?  Q / Esc / Ctrl+C     Interactive CAT prompt, keymap help overlay, quit"
    );
}

fn mode_name(code: u8) -> &'static str {
    match code {
        0 => "USB",
        1 => "LSB",
        2 => "CW-U",
        3 => "RTTY-L",
        4 => "DATA-L",
        5 => "AM",
        6 => "FM",
        7 => "CW-L",
        8 => "RTTY-U",
        9 => "DATA-U",
        10 => "AM-N",
        11 => "FM-N",
        _ => "MODE",
    }
}

fn load_firmware(cfg: &RigConfig) -> Result<FirmwareBundle, String> {
    if let Some(zip) = cfg.zip_path.as_deref() {
        load_from_zip(zip)
    } else if let (Some(main_p), Some(panel_p)) =
        (cfg.main_path.as_deref(), cfg.panel_path.as_deref())
    {
        load_from_files(main_p, panel_p, cfg.dsp_path.as_deref())
    } else {
        Err("specify either --zip <yaesu.zip> or both --main and --panel (try --help)".to_string())
    }
}

fn attach_jit_if_ready(
    board: &mut Board,
    use_jit: bool,
    jit: &mut Option<C674xJit>,
    recompile_budget: &mut u32,
) {
    if !use_jit || !ft891_sim_jit::jit_supported() {
        return;
    }
    let need_attach = match jit.as_ref() {
        None => true,
        Some(j) => j.stats().dirty && *recompile_budget > 0,
    };
    if !need_attach {
        return;
    }
    let entry_pc = board.dsp_entry_pc;
    let Some(dsp) = board.dsp.as_deref_mut() else {
        return;
    };
    // Wait until DRST is released and the DSP has finished c_int00 + armed ISTP/INT5
    // so Cranelift discovers the full interrupt vector table and steady-state DSP loops.
    if board.dsp_in_reset || dsp.state.int5_frames < 2 {
        return;
    }
    if jit.is_some() {
        *recompile_budget = recompile_budget.saturating_sub(1);
    }
    if let Some(old) = jit.take() {
        old.detach_from_cpu(&mut dsp.cpu);
    }
    let opts = JitOptions {
        entry_pc,
        verbose: false,
    };
    *jit = C674xJit::attach_dsp_board(dsp, &opts);
}

#[allow(clippy::too_many_lines)]
fn run_rig(cfg: &RigConfig) -> Result<(), String> {
    if cfg.show_help {
        print_usage();
        return Ok(());
    }
    if cfg.list_audio {
        return print_audio_devices();
    }
    if let (Some(bind), Some(target)) = (cfg.kiwi_relay.as_deref(), cfg.kiwisdr.as_deref()) {
        install_signal_handlers();
        return run_kiwi_ws_relay(bind, target, &CTRL_C_FLAG);
    }

    let fw = load_firmware(cfg)?;
    let mut board = Board::new_boxed();
    board.load_main_flash(&fw.main_flash);
    board.load_panel_flash(&fw.panel_flash);

    if let Some(fram_p) = cfg.fram_path.as_deref()
        && fram_p.exists()
    {
        let fram_bytes = fs::read(fram_p)
            .map_err(|e| format!("failed to read FRAM {}: {e}", fram_p.display()))?;
        if fram_bytes.len() != FRAM_SIZE {
            return Err(format!(
                "FRAM file {} must be {FRAM_SIZE} bytes (got {})",
                fram_p.display(),
                fram_bytes.len()
            ));
        }
        board.fram.data_mut().copy_from_slice(&fram_bytes);
    }

    let mut iq_player = if let Some(wav_path) = cfg.iq_wav_path.as_deref() {
        Some(IqWavPlayer::load(wav_path, cfg.iq_center_hz, cfg.swap_iq)?)
    } else {
        None
    };

    let mut eng = DspAudioEngine::new();
    eng.set_enabled(true);
    let external_rf = iq_player.is_some() || cfg.kiwisdr.is_some();
    let scene = if external_rf {
        AudioScene::Off
    } else {
        cfg.scene
    };
    let noise_pct = if external_rf {
        0
    } else {
        u32::from(cfg.noise_pct)
    };
    eng.set_scene(scene, noise_pct, cfg.qrn, cfg.tx_monitor);
    if let Some(player) = iq_player.as_mut() {
        player.configure_engine(&mut eng);
        player.pump(&mut eng, 4_096);
    }

    let mut has_dsp = false;
    if !cfg.no_dsp
        && let Some(dsp_img) = fw.dsp_image
    {
        let mut dsp = DspBoard::new_boxed();
        dsp.set_audio_handler(Some(Box::new(eng)));
        board.attach_dsp(dsp);
        let ok = match dsp_img {
            DspImage::Dat(bytes) => board.load_dsp_dat(&bytes),
            DspImage::RawBin(bytes) => board.load_dsp_bin(&bytes, DSP_ADDR_ENTRY),
        };
        if !ok {
            return Err("failed to load DSP firmware image".to_string());
        }
        has_dsp = true;
    }

    board.reset();
    board.set_meters(53, 138, 128, 32, 0x40, 0x55, 0x30);
    board.set_af_pot(140);

    let mut dsp_jit: Option<C674xJit> = None;
    let mut jit_recompile_budget = 1u32;
    attach_jit_if_ready(
        &mut board,
        cfg.use_jit,
        &mut dsp_jit,
        &mut jit_recompile_budget,
    );

    let mut cat = CatBridge::open(
        cfg.enable_pty,
        cfg.pty_link.as_deref(),
        cfg.tcp_cat.as_deref(),
    )?;
    let audio = AudioBridge::open(&cfg.audio_out, &cfg.audio_in)?;

    eprintln!(
        "ft891-rig: loaded MAIN={} PANEL={} DSP={}",
        fw.main_label,
        fw.panel_label,
        if has_dsp {
            fw.dsp_label.as_deref().unwrap_or("attached")
        } else {
            "mock"
        }
    );
    if let Some(pty) = cat.pty_path() {
        eprintln!("ft891-rig: CAT PTY ready at {pty} (Hamlib: rigctl -m 1036 -r {pty} -s 38400)");
    }
    if let Some(addr) = cat.tcp_addr() {
        eprintln!("ft891-rig: CAT TCP ready at {addr}");
    }
    eprintln!(
        "ft891-rig: Audio out={} | in={}",
        audio.out_label(),
        audio.in_label()
    );
    if let Some(player) = iq_player.as_ref() {
        eprintln!(
            "ft891-rig: I/Q WAV {} Hz, center {:.3} kHz ({:.1} s loop)",
            player.sample_rate_hz,
            f64::from(player.center_hz) / 1000.0,
            player.duration_secs()
        );
    }

    // Fast-forward radio power-on boot.
    if cfg.cat_baud_accurate {
        board.set_cat_baud_accurate(true);
    }
    let boot_start = Instant::now();
    let mut booted_ms = 0u32;
    while booted_ms < cfg.boot_ms && !CTRL_C_FLAG.load(Ordering::Relaxed) {
        let step = (cfg.boot_ms - booted_ms).min(20);
        attach_jit_if_ready(
            &mut board,
            cfg.use_jit,
            &mut dsp_jit,
            &mut jit_recompile_budget,
        );
        let aot: Option<&mut dyn C674xAotHook> =
            dsp_jit.as_mut().map(|j| j as &mut dyn C674xAotHook);
        board
            .step_ms_with_dsp_aot(step, aot)
            .map_err(|f| format!("simulator fault during boot: {f:?}"))?;
        if has_dsp {
            board.sync_dsp_audio_params();
            if let Some(eng) = audio_engine_mut(&mut board) {
                // Discard boot-transient audio so speakers start clean.
                let mut trash = [0.0f32; 512];
                while eng.drain_tx_f32(&mut trash) > 0 {}
            }
        }
        cat.poll(&mut board);
        booted_ms += step;
    }
    let jit_summary = match dsp_jit.as_ref() {
        Some(j) => {
            let st = j.stats();
            format!(
                "true (pkts={}, sploops={}, entries={}, fallbacks={}, dirty={})",
                st.packets_compiled, st.sploops_compiled, st.jit_entries, st.fallbacks, st.dirty
            )
        }
        None => "false".to_string(),
    };
    eprintln!(
        "ft891-rig: booted {} ms in {:.2} s (VFO {:.3} kHz, JIT={jit_summary})",
        booted_ms,
        boot_start.elapsed().as_secs_f64(),
        f64::from(board.active_vfo_hz()) / 1000.0,
    );

    let kiwi = if let Some(endpoint) = cfg.kiwisdr.as_deref() {
        let client = KiwiSdrClient::connect(
            endpoint,
            board.active_vfo_hz(),
            &cfg.kiwi_user,
            &cfg.kiwi_pass,
        )?;
        eprintln!("ft891-rig: connecting to KiwiSDR {endpoint}...");
        Some(client)
    } else {
        None
    };

    install_signal_handlers();
    let mut ui = TerminalUi::init(cfg.lcd);
    let mut last_ui_draw = Instant::now()
        .checked_sub(Duration::from_secs(1))
        .unwrap_or_else(Instant::now);
    let mut last_lcd_writes = u32::MAX;
    let mut last_kiwi_gen = u64::MAX;
    let mut kiwi_buf = Vec::with_capacity(2048);

    let mut input = RigInputController::new(140);

    let run_start = Instant::now();
    let mut next_tick = Instant::now();
    let mut sim_run_ms = 0u64;
    let mut rt_window_start = Instant::now();
    let mut rt_window_sim_ms = 0u64;
    let mut rt_pct = 100u32;

    while !CTRL_C_FLAG.load(Ordering::Relaxed) && !input.quit_requested() {
        if let Some(max_ms) = cfg.max_ms
            && sim_run_ms >= max_ms
        {
            break;
        }

        // Release any expired timed front-panel holds and CAT reply timeouts.
        input.tick(&mut board, sim_run_ms, cat.has_pending_local_rx());

        // Handle interactive cross-platform terminal keys (all 13 front-panel keys,
        // latchable chords, hold presets, dials, PTT/CW/FC-50/Scope, and `:` CAT prompt).
        while let Some(k) = ui.poll_key() {
            if let Some(cat_cmd) = input.handle_key(k, &mut board, sim_run_ms) {
                match cat.enqueue_rx(cat_cmd.as_bytes()) {
                    LocalEnqueueStatus::QueuedImmediate => {}
                    LocalEnqueueStatus::Deferred => input.mark_cat_deferred(),
                    LocalEnqueueStatus::QueueFull => input.mark_cat_enqueue_failed(&cat_cmd),
                }
            }
            if input.quit_requested() {
                CTRL_C_FLAG.store(true, Ordering::Relaxed);
                break;
            }
        }

        // Feed RF I/Q sources and sync board params -> DspAudioEngine.
        if has_dsp {
            let vfo_hz = board.active_vfo_hz();
            if let Some(eng) = audio_engine_mut(&mut board) {
                if let Some(player) = iq_player.as_mut() {
                    player.pump(eng, 4_096);
                }
                if let Some(k) = kiwi.as_ref() {
                    k.set_vfo_hz(vfo_hz);
                    let st = k.status();
                    if st.config_gen != last_kiwi_gen {
                        eng.set_rx_iq_config(st.center_hz, st.sample_rate_hz, cfg.swap_iq);
                        last_kiwi_gen = st.config_gen;
                    }
                    let room = 8_192usize.saturating_sub(eng.stats().iq_ring_avail as usize);
                    if room > 0 {
                        let got = k.drain_iq(&mut kiwi_buf, room.min(1_024));
                        if got > 0 {
                            let _ = eng.push_rx_iq_interleaved_f32(&kiwi_buf);
                        }
                    }
                }
            }
            board.sync_dsp_audio_params();
        }

        // Step full Tri-MCU simulator by 4 ms (one C6746 DSP audio frame).
        attach_jit_if_ready(
            &mut board,
            cfg.use_jit,
            &mut dsp_jit,
            &mut jit_recompile_budget,
        );
        let aot: Option<&mut dyn C674xAotHook> =
            dsp_jit.as_mut().map(|j| j as &mut dyn C674xAotHook);
        board.step_ms_with_dsp_aot(STEP_MS, aot).map_err(|f| {
            format!(
                "simulator fault at {} ms: {f:?}",
                run_start.elapsed().as_millis()
            )
        })?;
        sim_run_ms += u64::from(STEP_MS);
        rt_window_sim_ms += u64::from(STEP_MS);

        // Pump CAT PTY/TCP and OS audio rings, tapping replies for local `:` CAT commands.
        cat.poll_with_tx_tap(&mut board, |bytes| input.on_cat_tx_bytes(bytes));
        if has_dsp {
            let tx_active = board.dsp_mock.state.tx_active != 0;
            let muted = if tx_active {
                !cfg.tx_monitor
            } else {
                board.rx_hw_muted() || board.scope_active()
            };
            let af_gain = f32::from(board.af_dac_value()) / 255.0;
            if let Some(eng) = audio_engine_mut(&mut board) {
                audio.pump(eng, muted, af_gain);
            }
        }

        // Update real-time speed estimate every 500 ms.
        let rt_elapsed = rt_window_start.elapsed();
        if rt_elapsed >= Duration::from_millis(500) {
            let wall_ms = rt_elapsed.as_secs_f64() * 1000.0;
            #[allow(clippy::cast_precision_loss)]
            let pct = ((rt_window_sim_ms as f64 / wall_ms) * 100.0).round() as u32;
            rt_pct = pct.min(999);
            rt_window_start = Instant::now();
            rt_window_sim_ms = 0;
        }

        // Refresh live LCD UI at up to 20 Hz.
        if ui.is_active()
            && (last_ui_draw.elapsed() >= Duration::from_millis(50)
                || board.lcd_write_count != last_lcd_writes)
            && last_ui_draw.elapsed() >= Duration::from_millis(33)
        {
            let rf_label = if let Some(k) = kiwi.as_ref() {
                let st = k.status();
                format!(
                    "KiwiSDR {} ({} @ {:.1} kHz)",
                    st.endpoint,
                    st.state,
                    f64::from(st.center_hz) / 1000.0
                )
            } else if let Some(p) = iq_player.as_ref() {
                format!(
                    "I/Q WAV ({} kHz @ {:.1} kHz)",
                    p.sample_rate_hz / 1000,
                    f64::from(p.center_hz) / 1000.0
                )
            } else {
                format!("Virtual {:?}", cfg.scene)
            };
            let tcp_str = cat.tcp_addr().map(|a| a.to_string());
            let held_label = input.held_keys_label();
            let status = UiStatus {
                vfo_hz: board.active_vfo_hz(),
                mode_label: mode_name(board.dsp_mock.state.rx_mode),
                tx_active: board.dsp_mock.state.tx_active != 0,
                af_pct: ((u16::from(board.af_dac_value()) * 100) / 255) as u8,
                rf_source: &rf_label,
                pty_path: cat.pty_path(),
                tcp_cat: tcp_str.as_deref(),
                rt_pct,
                jit_active: dsp_jit.is_some(),
                cat_bytes: cat.byte_counts(),
                held_keys: &held_label,
                status_line: input.status_line(),
                cat_prompt: input.cat_prompt(),
                show_help: input.show_help(),
            };
            ui.draw(board.lcd_framebuffer(), &status);
            last_lcd_writes = board.lcd_write_count;
            last_ui_draw = Instant::now();
        }

        // Pace strictly to 1.0x real time (4 ms wall per 4 ms simulated).
        next_tick += Duration::from_millis(u64::from(STEP_MS));
        let now = Instant::now();
        if next_tick > now {
            thread::sleep(next_tick - now);
        } else if now.duration_since(next_tick) > Duration::from_millis(200) {
            // Re-anchor after system sleep or host pause without burst catch-up.
            next_tick = now;
        }
    }

    drop(ui);
    if let Some(fram_p) = cfg.fram_path.as_deref() {
        fs::write(fram_p, board.fram.data())
            .map_err(|e| format!("failed to save FRAM {}: {e}", fram_p.display()))?;
        eprintln!("ft891-rig: saved 32 KiB FRAM to {}", fram_p.display());
    }
    Ok(())
}

fn main() -> ExitCode {
    let cfg = match parse_args(env::args()) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("ft891-rig: {err}");
            return ExitCode::from(2);
        }
    };
    match run_rig(&cfg) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("ft891-rig: {err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;

    #[test]
    fn parses_cli_flags_and_frequency_units() {
        let cfg = parse_args([
            "ft891-rig".to_string(),
            "--zip".to_string(),
            "fw.zip".to_string(),
            "--iq-wav".to_string(),
            "cap.wav".to_string(),
            "--iq-center".to_string(),
            "14.074MHz".to_string(),
            "--tcp-cat".to_string(),
            "127.0.0.1:4532".to_string(),
            "--audio-out".to_string(),
            "BlackHole".to_string(),
            "--no-lcd".to_string(),
            "--max-ms".to_string(),
            "250".to_string(),
        ])
        .expect("valid args");

        assert_eq!(
            cfg.zip_path.as_deref(),
            Some(std::path::Path::new("fw.zip"))
        );
        assert_eq!(cfg.iq_center_hz, Some(14_074_000));
        assert_eq!(cfg.tcp_cat.as_deref(), Some("127.0.0.1:4532"));
        assert_eq!(cfg.audio_out, "BlackHole");
        assert!(!cfg.lcd);
        assert_eq!(cfg.max_ms, Some(250));
    }

    #[test]
    fn rejects_conflicting_iq_wav_and_kiwisdr() {
        let err = parse_args([
            "ft891-rig".to_string(),
            "--iq-wav".to_string(),
            "a.wav".to_string(),
            "--kiwisdr".to_string(),
            "kiwi.example:8073".to_string(),
        ])
        .unwrap_err();
        assert!(err.contains("cannot be used at the same time"));
    }

    fn ensure_outside_checkout(path: &Path) -> Result<PathBuf, String> {
        let canon_path = fs::canonicalize(path)
            .map_err(|e| format!("failed to canonicalize {}: {e}", path.display()))?;
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let checkout_root = manifest_dir
            .parent()
            .and_then(Path::parent)
            .unwrap_or(manifest_dir);
        let canon_root = fs::canonicalize(checkout_root)
            .map_err(|e| format!("failed to canonicalize checkout root: {e}"))?;
        if canon_path.starts_with(&canon_root) {
            return Err(format!(
                "refusing to load firmware inside repository checkout: {} (checkout {})",
                canon_path.display(),
                canon_root.display()
            ));
        }
        Ok(canon_path)
    }

    #[test]
    fn rejects_firmware_path_inside_checkout() {
        let inside = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
        let err = ensure_outside_checkout(&inside).unwrap_err();
        assert!(err.contains("inside repository checkout"));
    }

    #[test]
    fn stock_firmware_tri_mcu_smoke() {
        let Ok(zip_str) = std::env::var("FT891_STOCK_ZIP") else {
            eprintln!("skipping live stock firmware Tri-MCU smoke test (set FT891_STOCK_ZIP)");
            return;
        };
        if zip_str.trim().is_empty() {
            return;
        }
        let canon_zip = ensure_outside_checkout(Path::new(&zip_str))
            .expect("FT891_STOCK_ZIP must resolve outside repository checkout");
        let cfg = parse_args([
            "ft891-rig".to_string(),
            "--zip".to_string(),
            canon_zip.to_string_lossy().into_owned(),
        ])
        .expect("parse --zip");
        let fw = load_firmware(&cfg).expect("load stock .zip");
        assert!(
            fw.dsp_image.is_some(),
            "expected stock DSP .dat inside archive"
        );

        let mut board = Board::new_boxed();
        board.load_main_flash(&fw.main_flash);
        board.load_panel_flash(&fw.panel_flash);
        board.fram.seed_power_on();

        let dsp = DspBoard::new_boxed();
        board.attach_dsp(dsp);
        match fw.dsp_image.as_ref().unwrap() {
            DspImage::Dat(bytes) => assert!(board.load_dsp_dat(bytes)),
            DspImage::RawBin(bytes) => assert!(board.load_dsp_bin(bytes, DSP_ADDR_ENTRY)),
        }
        board.reset();
        board.set_meters(53, 138, 128, 32, 0x40, 0x55, 0x30);
        board.set_af_pot(140);

        let mut dsp_jit: Option<C674xJit> = None;
        let mut budget = 1u32;
        for _ in 0..310 {
            attach_jit_if_ready(&mut board, true, &mut dsp_jit, &mut budget);
            let aot: Option<&mut dyn C674xAotHook> =
                dsp_jit.as_mut().map(|j| j as &mut dyn C674xAotHook);
            board
                .step_ms_with_dsp_aot(20, aot)
                .expect("Tri-MCU boot cleanly");
        }
        assert!(
            board.dsp.as_deref().is_some_and(|d| d.state.reached_main),
            "C6746 DSP should reach main loop during Tri-MCU boot"
        );
        assert!(
            board.lcd_framebuffer().iter().any(|&b| b != 0),
            "PANEL LCD should render operating screen pixels"
        );

        let cat_cmd = |b: &mut Board, jit: &mut Option<C674xJit>, cmd: &str, wait_ms: u32| {
            let _ = b.cat_write(cmd.as_bytes());
            let aot: Option<&mut dyn C674xAotHook> =
                jit.as_mut().map(|j| j as &mut dyn C674xAotHook);
            b.step_ms_with_dsp_aot(wait_ms, aot)
                .expect("step after CAT");
            let mut buf = [0u8; 256];
            let n = b.cat_read(&mut buf);
            String::from_utf8_lossy(&buf[..n]).into_owned()
        };

        // Fast-mode CAT roundtrip.
        assert_eq!(cat_cmd(&mut board, &mut dsp_jit, "ID;", 100), "ID0650;");
        assert_eq!(cat_cmd(&mut board, &mut dsp_jit, "FA014250000;", 120), "");
        assert_eq!(cat_cmd(&mut board, &mut dsp_jit, "MD02;", 120), "");
        assert_eq!(
            cat_cmd(&mut board, &mut dsp_jit, "FA;", 100),
            "FA014250000;"
        );
        assert_eq!(cat_cmd(&mut board, &mut dsp_jit, "MD0;", 100), "MD02;");

        // Baud-accurate CAT pacing at default 4800 bps and live switch to 38400 bps.
        board.set_cat_baud_accurate(true);
        assert!((4700..=4900).contains(&board.cat_baud_rate_bps()));
        assert_eq!(cat_cmd(&mut board, &mut dsp_jit, "ID;", 220), "ID0650;");
        assert_eq!(cat_cmd(&mut board, &mut dsp_jit, "EX05063;", 160), "");
        assert_eq!(board.cat_baud_rate_bps(), 38_400);
        assert_eq!(cat_cmd(&mut board, &mut dsp_jit, "ID;", 120), "ID0650;");

        // F891SNAP v3 Tri-MCU snapshot export/import roundtrip.
        let mut snap = vec![0u8; ft891_sim_core::snapshot::SNAPSHOT_MAX_BYTES];
        let snap_len = board
            .export_snapshot_into(&mut snap)
            .expect("export Tri-MCU snapshot");
        let mut board2 = Board::new_boxed();
        board2.load_main_flash(&fw.main_flash);
        board2.load_panel_flash(&fw.panel_flash);
        board2.attach_dsp(DspBoard::new_boxed());
        board2
            .import_snapshot(&snap[..snap_len])
            .expect("import Tri-MCU snapshot");
        assert!(board2.cat_baud_accurate());
        assert_eq!(board2.cat_baud_rate_bps(), 38_400);
        let mut jit2: Option<C674xJit> = None;
        let mut budget2 = 1u32;
        attach_jit_if_ready(&mut board2, true, &mut jit2, &mut budget2);
        assert_eq!(cat_cmd(&mut board2, &mut jit2, "FA;", 120), "FA014250000;");
    }
}
