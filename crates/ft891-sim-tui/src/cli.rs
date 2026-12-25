//! Command-line argument parsing for `ft891-tui`.

use std::fmt;
use std::path::PathBuf;

/// Parsed command-line options for the `ft891-tui` binary.
#[derive(Clone, Debug, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct CliArgs {
    /// Decoded `MAIN 01-10` `.bin` image (393,216 bytes, user-supplied).
    pub main: PathBuf,
    /// Decoded `PANEL 01-01` `.bin` image (393,216 bytes, user-supplied).
    pub panel: PathBuf,
    /// Optional `DSP 02-05` `.dat` boot-table or decoded 256 KiB L2 `.bin` image.
    pub dsp: Option<PathBuf>,
    /// Disable automatic native Tier 3 Cranelift AOT/JIT for the real C6746 DSP.
    pub no_aot: bool,
    /// Optional RIFF WAV file injected into real DSP `McASP0` RX.
    pub dsp_wav_in: Option<PathBuf>,
    /// Optional output RIFF WAV path capturing real DSP 96 kHz `McASP0` TX AF audio.
    pub dsp_wav_out: Option<PathBuf>,
    /// Fault if the real C6746 DSP reports any audio/INT5/4 ms overrun.
    pub dsp_fail_on_overrun: bool,
    /// Opt out of default fail-loudly DVS NOR flash guards.
    pub allow_dvs_flash: bool,
    /// Optional 32 KiB FRAM persistence file (loaded on boot if present, saved on exit).
    pub fram: Option<PathBuf>,
    /// Start in compact 80x12 Braille LCD mode (default auto-fits terminal width).
    pub braille: bool,
    /// Optional header banner label override (defaults to `STOCK` or `STOCK+DSP`).
    pub label: Option<String>,
}

/// Error or early-exit condition returned by [`CliArgs::parse_from`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CliError {
    /// User requested `--help` or `-h`; contains formatted usage text.
    Help(String),
    /// Invalid or missing CLI argument.
    Message(String),
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Help(text) | Self::Message(text) => f.write_str(text),
        }
    }
}

impl std::error::Error for CliError {}

impl CliArgs {
    /// Returns the formatted CLI help text.
    pub fn usage() -> String {
        "\
Interactive terminal FT-891 virtual radio simulator (dual/tri-MCU).

USAGE:
  ft891-tui --main <PATH> --panel <PATH> [OPTIONS]

REQUIRED:
  --main <PATH>           Decoded MAIN 01-10 .bin image (393,216 bytes, user-supplied)
  --panel <PATH>          Decoded PANEL 01-01 .bin image (393,216 bytes, user-supplied)

OPTIONS:
  --dsp <PATH>            Optional DSP 02-05 .dat boot-table or decoded 256 KiB L2 .bin (Tri-MCU)
  --no-aot                Disable automatic native Tier 3 AOT for the real C6746 DSP
  --dsp-wav-in <PATH>     Optional RIFF WAV file injected into real DSP McASP0 RX
  --dsp-wav-out <PATH>    Optional output RIFF WAV capturing real DSP 96 kHz McASP0 TX AF audio
  --dsp-fail-on-overrun   Fault if the real C6746 DSP reports any audio/INT5/4ms overrun
  --allow-dvs-flash       Opt out of default fail-loudly DVS NOR flash guards
  --fram <PATH>           Optional 32 KiB FRAM persistence file (loaded on boot, saved on exit)
  --braille               Start in compact 80x12 Braille LCD mode (default auto-fits width)
  --label <TEXT>          Optional banner label override (defaults to STOCK or STOCK+DSP)
  -h, --help              Print this help text and exit
"
        .to_string()
    }

    /// Resolves the display label for the header banner.
    pub fn resolved_label(&self) -> String {
        if let Some(label) = &self.label {
            return label.clone();
        }
        if self.dsp.is_some() {
            "STOCK+DSP".to_string()
        } else {
            "STOCK".to_string()
        }
    }

    /// Parses CLI arguments from an iterator (excluding `argv[0]`).
    pub fn parse_from<I, S>(args: I) -> Result<Self, CliError>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let mut main: Option<PathBuf> = None;
        let mut panel: Option<PathBuf> = None;
        let mut dsp: Option<PathBuf> = None;
        let mut no_aot = false;
        let mut dsp_wav_in: Option<PathBuf> = None;
        let mut dsp_wav_out: Option<PathBuf> = None;
        let mut dsp_fail_on_overrun = false;
        let mut allow_dvs_flash = false;
        let mut fram: Option<PathBuf> = None;
        let mut braille = false;
        let mut label: Option<String> = None;

        let mut iter = args.into_iter().map(Into::into);
        while let Some(arg) = iter.next() {
            if arg == "-h" || arg == "--help" {
                return Err(CliError::Help(Self::usage()));
            }

            let (flag, inline_val) = match arg.split_once('=') {
                Some((k, v)) if k.starts_with("--") => (k, Some(v.to_string())),
                _ => (arg.as_str(), None),
            };

            let mut take_val = |flag_name: &str| -> Result<String, CliError> {
                if let Some(v) = inline_val.clone() {
                    if v.is_empty() {
                        return Err(CliError::Message(format!("missing value for {flag_name}")));
                    }
                    return Ok(v);
                }
                iter.next()
                    .filter(|v| !v.is_empty())
                    .ok_or_else(|| CliError::Message(format!("missing value for {flag_name}")))
            };

            let reject_val = |flag_name: &str| -> Result<(), CliError> {
                if inline_val.is_some() {
                    return Err(CliError::Message(format!(
                        "{flag_name} does not take a value"
                    )));
                }
                Ok(())
            };

            match flag {
                "--main" => main = Some(PathBuf::from(take_val("--main")?)),
                "--panel" => panel = Some(PathBuf::from(take_val("--panel")?)),
                "--dsp" => dsp = Some(PathBuf::from(take_val("--dsp")?)),
                "--dsp-wav-in" => dsp_wav_in = Some(PathBuf::from(take_val("--dsp-wav-in")?)),
                "--dsp-wav-out" => dsp_wav_out = Some(PathBuf::from(take_val("--dsp-wav-out")?)),
                "--fram" => fram = Some(PathBuf::from(take_val("--fram")?)),
                "--label" => label = Some(take_val("--label")?),
                "--no-aot" => {
                    reject_val("--no-aot")?;
                    no_aot = true;
                }
                "--dsp-fail-on-overrun" => {
                    reject_val("--dsp-fail-on-overrun")?;
                    dsp_fail_on_overrun = true;
                }
                "--allow-dvs-flash" => {
                    reject_val("--allow-dvs-flash")?;
                    allow_dvs_flash = true;
                }
                "--braille" => {
                    reject_val("--braille")?;
                    braille = true;
                }
                _ => {
                    return Err(CliError::Message(format!(
                        "unrecognized argument: {arg}\n\n{}",
                        Self::usage()
                    )));
                }
            }
        }

        let main = main.ok_or_else(|| {
            CliError::Message(format!(
                "missing required argument --main <PATH>\n\n{}",
                Self::usage()
            ))
        })?;
        let panel = panel.ok_or_else(|| {
            CliError::Message(format!(
                "missing required argument --panel <PATH>\n\n{}",
                Self::usage()
            ))
        })?;

        Ok(Self {
            main,
            panel,
            dsp,
            no_aot,
            dsp_wav_in,
            dsp_wav_out,
            dsp_fail_on_overrun,
            allow_dvs_flash,
            fram,
            braille,
            label,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_flags_and_equals_syntax() {
        let args = CliArgs::parse_from([
            "--main",
            "/tmp/main.bin",
            "--panel=/tmp/panel.bin",
            "--dsp",
            "/tmp/dsp.dat",
            "--no-aot",
            "--dsp-wav-in=/tmp/in.wav",
            "--dsp-wav-out",
            "/tmp/out.wav",
            "--dsp-fail-on-overrun",
            "--allow-dvs-flash",
            "--fram",
            "/tmp/state.fram",
            "--braille",
            "--label=PATCHED (2)+DSP",
        ])
        .expect("valid args");

        assert_eq!(args.main, PathBuf::from("/tmp/main.bin"));
        assert_eq!(args.panel, PathBuf::from("/tmp/panel.bin"));
        assert_eq!(args.dsp, Some(PathBuf::from("/tmp/dsp.dat")));
        assert!(args.no_aot);
        assert_eq!(args.dsp_wav_in, Some(PathBuf::from("/tmp/in.wav")));
        assert_eq!(args.dsp_wav_out, Some(PathBuf::from("/tmp/out.wav")));
        assert!(args.dsp_fail_on_overrun);
        assert!(args.allow_dvs_flash);
        assert_eq!(args.fram, Some(PathBuf::from("/tmp/state.fram")));
        assert!(args.braille);
        assert_eq!(args.resolved_label(), "PATCHED (2)+DSP");
    }

    #[test]
    fn defaults_label_from_dsp_presence() {
        let dual = CliArgs::parse_from(["--main", "m.bin", "--panel", "p.bin"]).unwrap();
        assert_eq!(dual.resolved_label(), "STOCK");
        assert!(!dual.no_aot);
        assert!(!dual.braille);

        let tri =
            CliArgs::parse_from(["--main", "m.bin", "--panel", "p.bin", "--dsp", "d.bin"]).unwrap();
        assert_eq!(tri.resolved_label(), "STOCK+DSP");
    }

    #[test]
    fn rejects_missing_required_and_unknown_flags() {
        let err = CliArgs::parse_from(["--main", "m.bin"]).unwrap_err();
        assert!(matches!(err, CliError::Message(m) if m.contains("--panel")));

        let err = CliArgs::parse_from(["--panel", "p.bin"]).unwrap_err();
        assert!(matches!(err, CliError::Message(m) if m.contains("--main")));

        let err =
            CliArgs::parse_from(["--main", "m.bin", "--panel", "p.bin", "--bogus"]).unwrap_err();
        assert!(matches!(err, CliError::Message(m) if m.contains("--bogus")));

        let err = CliArgs::parse_from(["--main", "m.bin", "--panel", "p.bin", "--braille=1"])
            .unwrap_err();
        assert!(matches!(err, CliError::Message(m) if m.contains("does not take a value")));

        let help = CliArgs::parse_from(["--help"]).unwrap_err();
        assert!(matches!(help, CliError::Help(h) if h.contains("--dsp-wav-out")));
    }
}
