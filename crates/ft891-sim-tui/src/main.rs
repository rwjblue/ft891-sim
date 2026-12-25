//! Interactive pixel-LCD terminal simulator (`ft891-tui`) binary entrypoint.

#![forbid(unsafe_code)]

use std::fs;
use std::process::ExitCode;

use ft891_sim_session::{DspOptions, SimSession};
use ft891_sim_tui::cli::{CliArgs, CliError};
use ft891_sim_tui::controller::{
    TuiController, load_dsp_auto, load_fram_if_exists, save_fram_atomic, send_session_cat,
};
use ft891_sim_tui::terminal::run_terminal_with_tick;
use ft891_sim_tui::wav::{Wav96kMono16Writer, load_wav_96k_pairs};

fn drain_wav_into(
    sim: &mut SimSession,
    writer: &mut Option<Wav96kMono16Writer>,
) -> Result<(), String> {
    if let Some(w) = writer.as_mut() {
        let pairs = sim.drain_dsp_audio_tx_pcm(None);
        if !pairs.is_empty() {
            w.append_pairs(&pairs)?;
        }
    }
    Ok(())
}

fn run_session_with_persistence<F>(args: &CliArgs, interactive: F) -> Result<(), String>
where
    F: FnOnce(
        &mut TuiController,
        &mut dyn FnMut(&mut SimSession) -> Result<(), String>,
    ) -> Result<(), String>,
{
    let main_img = fs::read(&args.main)
        .map_err(|e| format!("failed to read --main {}: {e}", args.main.display()))?;
    let panel_img = fs::read(&args.panel)
        .map_err(|e| format!("failed to read --panel {}: {e}", args.panel.display()))?;
    let dsp_img = match &args.dsp {
        Some(path) => Some(
            fs::read(path).map_err(|e| format!("failed to read --dsp {}: {e}", path.display()))?,
        ),
        None => None,
    };
    let fram_data = match &args.fram {
        Some(path) => load_fram_if_exists(path)?,
        None => None,
    };
    let rx_wav_pairs = match &args.dsp_wav_in {
        Some(path) => Some(load_wav_96k_pairs(path)?),
        None => None,
    };

    let mut sim = SimSession::new();
    sim.set_dsp_options(DspOptions {
        enable_aot: !args.no_aot,
        allow_dvs_flash: args.allow_dvs_flash,
        fail_on_overrun: args.dsp_fail_on_overrun,
    });
    if let Some(fram) = &fram_data {
        sim.set_fram(fram);
    }
    sim.load_main(&main_img);
    sim.load_panel(&panel_img);
    if let Some(dsp) = &dsp_img {
        load_dsp_auto(&mut sim, dsp)?;
    }
    if let Some(pairs) = &rx_wav_pairs {
        if !sim.set_dsp_audio_rx_pcm(pairs) {
            return Err("failed to stage DSP WAV RX PCM buffer".to_string());
        }
    }
    let mut wav_writer = match &args.dsp_wav_out {
        Some(path) => Some(Wav96kMono16Writer::create(path)?),
        None => None,
    };
    if wav_writer.is_some() {
        sim.set_dsp_audio_tx_capture(true);
    }
    sim.reset();

    if fram_data.is_some() {
        sim.seed_fram_power_on();
        sim.reset();
    }

    let mut ctrl = TuiController::new(sim, args.resolved_label(), args.fram.clone(), args.braille);

    // Keep boot, startup CAT seeding, and the interactive loop inside one error scope so
    // WAV finalization and FRAM persistence always run even if startup or runtime faults.
    let run_result: Result<(), String> = (|| {
        ctrl.boot_to_operating().map_err(|e| e.to_string())?;
        drain_wav_into(&mut ctrl.sim, &mut wav_writer)?;
        if fram_data.is_none() {
            let _ = send_session_cat(&mut ctrl.sim, "EX04070;", 60).map_err(|e| e.to_string())?;
            let _ = send_session_cat(&mut ctrl.sim, "KM1CQ POTA DE N1RWJ N1RWJ K};", 80)
                .map_err(|e| e.to_string())?;
            drain_wav_into(&mut ctrl.sim, &mut wav_writer)?;
        }
        ctrl.apply_meters();
        let mut tick = |s: &mut SimSession| drain_wav_into(s, &mut wav_writer);
        interactive(&mut ctrl, &mut tick)
    })();

    // Always drain remaining captured WAV audio, finalize headers, and persist FRAM on exit.
    let mut cleanup_err: Option<String> = None;
    if let Err(err) = drain_wav_into(&mut ctrl.sim, &mut wav_writer) {
        cleanup_err = Some(err);
    }
    if let Some(writer) = wav_writer {
        if let Err(err) = writer.finish() {
            if cleanup_err.is_none() {
                cleanup_err = Some(err);
            }
        }
    }
    if let Some(fram_path) = &args.fram {
        let bytes = ctrl.sim.get_fram();
        if let Err(err) = save_fram_atomic(fram_path, &bytes) {
            if cleanup_err.is_none() {
                cleanup_err = Some(err);
            }
        }
    }

    run_result?;
    if let Some(err) = cleanup_err {
        return Err(err);
    }
    Ok(())
}

fn run(args: &CliArgs) -> Result<(), String> {
    run_session_with_persistence(args, |ctrl, tick| {
        run_terminal_with_tick(ctrl, tick).map_err(|e| e.to_string())
    })
}

fn main() -> ExitCode {
    let args = match CliArgs::parse_from(std::env::args().skip(1)) {
        Ok(args) => args,
        Err(CliError::Help(text)) => {
            print!("{text}");
            return ExitCode::SUCCESS;
        }
        Err(CliError::Message(msg)) => {
            eprintln!("error: {msg}");
            return ExitCode::from(2);
        }
    };

    if let Err(err) = run(&args) {
        eprintln!("error: {err}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;
    use ft891_sim_core::fram::FRAM_SIZE;

    #[test]
    fn startup_fault_still_finalizes_wav_and_saves_fram() {
        let dir = std::env::temp_dir().join(format!("ft891-tui-fault-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let main_path = dir.join("main.bin");
        let panel_path = dir.join("panel.bin");
        let fram_path = dir.join("state.fram");
        let wav_path = dir.join("out.wav");

        // All-0xff flash faults immediately on first unimplemented instruction during boot.
        fs::write(&main_path, vec![0xffu8; 0x1000]).unwrap();
        fs::write(&panel_path, vec![0xffu8; 0x1000]).unwrap();
        let _ = fs::remove_file(&fram_path);
        let _ = fs::remove_file(&wav_path);

        let args = CliArgs {
            main: main_path.clone(),
            panel: panel_path.clone(),
            dsp: None,
            no_aot: false,
            dsp_wav_in: None,
            dsp_wav_out: Some(wav_path.clone()),
            dsp_fail_on_overrun: false,
            allow_dvs_flash: false,
            fram: Some(fram_path.clone()),
            braille: false,
            label: None,
        };

        let err = run_session_with_persistence(&args, |_, _| {
            panic!("interactive loop must not run after startup fault");
        })
        .expect_err("expected boot fault");
        assert!(err.contains("FT-891 sim CPU fault"));

        let saved_fram = fs::read(&fram_path).expect("FRAM saved on startup fault");
        assert_eq!(saved_fram.len(), FRAM_SIZE);
        let saved_wav = fs::read(&wav_path).expect("WAV finalized on startup fault");
        assert_eq!(saved_wav.len(), 44);
        assert_eq!(&saved_wav[0..4], b"RIFF");
        assert_eq!(&saved_wav[8..12], b"WAVE");

        let _ = fs::remove_file(&main_path);
        let _ = fs::remove_file(&panel_path);
        let _ = fs::remove_file(&fram_path);
        let _ = fs::remove_file(&wav_path);
        let _ = fs::remove_dir(&dir);
    }
}
