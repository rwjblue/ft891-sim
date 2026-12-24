//! Clean-room Rust ELF32-H8300 runner for the `H8SX/1653` CPU core.
//!
//! Implements the same CLI surface as `h8300-elf-run --h8300sx <elf>` and the
//! upstream C99 `sim/tools/h8sx_elf_run.c` runner (including magic syscall
//! `0xc7` `write()`, the `sleep` `r1=0xdead`/`r2=0xbeef` exit-code convention,
//! `--strict`, `--stack-floor`, `--watch-cycles-int`, `--watch-pc-int`, and
//! opt-in `--observe`/`--events` NDJSON execution tracing).

use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use ft891_sim_core::board::{IO_EXT_BASE, RAM_BASE, RAM_SIZE};
use ft891_sim_core::h8sx::{
    ADDR_MASK, CCR_I, H8sxBus, H8sxCpu, H8sxObserver, H8sxStatus, OBS_FLAG_DELAY_SLOT,
    OBS_FLAG_HAS_REGS, OBS_PROTOCOL_VERSION, OBS_WATCH_CONTROL, OBS_WATCH_CONTROL_ALL,
    OBS_WATCH_DEST, OBS_WATCH_EXC, OBS_WATCH_ORIGIN, OBS_WATCH_READ, OBS_WATCH_VECTOR,
    OBS_WATCH_WRITE, ObsBoard, ObsEvent, ObsEventKind, ObsRule, ObsSink, read32,
};

/// Full 16 MiB flat 24-bit address space (`0x000000..=0xffffff`).
const SPACE_SIZE: usize = 1 << 24;

const OBS_MAX_RULES: usize = 256;
const OBS_DEFAULT_MAX_EVENTS: u64 = 65_536;
const OBS_HARD_MAX_EVENTS: u64 = 1_048_576;
const OBS_BATCH_CAP: usize = 4096;
const DEFAULT_INSN_LIMIT: u64 = 500_000_000;
const SYSCALL_WRITE_PC: u32 = 0x0000_00c7;
const WATCH_LINE_MAX_LEN: usize = 1023;
const WATCH_MAX_TOKENS: usize = 8;

struct ElfMachine {
    mem: Vec<u8>,
    strict: bool,
    bad_write: bool,
    bad_addr: u32,
    exit_code: i32,
    done: bool,
}

impl ElfMachine {
    fn new(strict: bool) -> Self {
        Self {
            mem: vec![0u8; SPACE_SIZE],
            strict,
            bad_write: false,
            bad_addr: 0,
            exit_code: 0,
            done: false,
        }
    }
}

impl H8sxBus for ElfMachine {
    fn read8(&mut self, addr: u32) -> u8 {
        self.mem[(addr & ADDR_MASK) as usize]
    }

    fn write8(&mut self, addr: u32, val: u8) {
        let addr = addr & ADDR_MASK;
        let ram_end = RAM_BASE + RAM_SIZE as u32;
        if self.strict && !(RAM_BASE..ram_end).contains(&addr) && addr < IO_EXT_BASE {
            if !self.bad_write {
                self.bad_addr = addr;
            }
            self.bad_write = true;
            return;
        }
        self.mem[addr as usize] = val;
    }

    fn read16(&mut self, addr: u32) -> u16 {
        let a = addr & ADDR_MASK;
        let hi = u16::from(self.mem[a as usize]);
        let lo = u16::from(self.mem[((a + 1) & ADDR_MASK) as usize]);
        (hi << 8) | lo
    }

    fn write16(&mut self, addr: u32, val: u16) {
        self.write8(addr, (val >> 8) as u8);
        self.write8(addr.wrapping_add(1), val as u8);
    }

    fn on_sleep(&mut self, cpu: &mut H8sxCpu) -> bool {
        if cpu.get_r16(1) == 0xdead && cpu.get_r16(2) == 0xbeef {
            self.exit_code = i32::from(cpu.get_r8(0)); // r0h
        } else {
            self.exit_code = 0;
        }
        self.done = true;
        true
    }
}

fn be16(buf: &[u8]) -> u16 {
    u16::from_be_bytes([buf[0], buf[1]])
}

fn be32(buf: &[u8]) -> u32 {
    u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]])
}

fn load_elf32_bytes(
    buf: &[u8],
    path_display: &str,
    mem: &mut [u8],
    err: &mut impl Write,
) -> Result<u32, ()> {
    if buf.len() < 52 {
        return Err(());
    }
    if buf[0] != 0x7f
        || buf[1] != b'E'
        || buf[2] != b'L'
        || buf[3] != b'F'
        || buf[4] != 1
        || buf[5] != 2
    {
        let _ = writeln!(err, "{path_display}: not a 32-bit big-endian ELF");
        return Err(());
    }

    let entry = be32(&buf[24..28]) & ADDR_MASK;
    let phoff = be32(&buf[28..32]) as usize;
    let phentsize = usize::from(be16(&buf[42..44]));
    let phnum = usize::from(be16(&buf[44..46]));
    if phnum > 0
        && (phentsize < 32
            || phoff > buf.len()
            || (phnum as u64).saturating_mul(phentsize as u64) > (buf.len() - phoff) as u64)
    {
        let _ = writeln!(
            err,
            "{path_display}: invalid or truncated program header table"
        );
        return Err(());
    }

    for i in 0..phnum {
        let ph = &buf[phoff + i * phentsize..];
        let p_type = be32(&ph[0..4]);
        if p_type != 1 {
            continue; // PT_LOAD
        }
        let p_offset = be32(&ph[4..8]) as usize;
        let p_paddr = (be32(&ph[12..16]) & ADDR_MASK) as usize;
        let p_filesz = be32(&ph[16..20]) as usize;
        let p_memsz = be32(&ph[20..24]) as usize;
        if p_filesz > p_memsz
            || p_offset > buf.len()
            || p_filesz > buf.len() - p_offset
            || p_paddr > SPACE_SIZE
            || p_memsz > SPACE_SIZE - p_paddr
        {
            let _ = writeln!(err, "{path_display}: program header out of bounds");
            return Err(());
        }
        if p_filesz > 0 {
            mem[p_paddr..p_paddr + p_filesz].copy_from_slice(&buf[p_offset..p_offset + p_filesz]);
        }
        if p_memsz > p_filesz {
            mem[p_paddr + p_filesz..p_paddr + p_memsz].fill(0);
        }
    }

    Ok(entry)
}

fn load_elf32(path: &Path, mem: &mut [u8], err: &mut impl Write) -> Result<u32, ()> {
    let display = path.display().to_string();
    let buf = match fs::read(path) {
        Ok(b) => b,
        Err(e) => {
            let _ = writeln!(err, "{display}: {e}");
            return Err(());
        }
    };
    load_elf32_bytes(&buf, &display, mem, err)
}

// --- Opt-in observer config & NDJSON writer ---

#[derive(Clone, Debug, PartialEq, Eq)]
struct ObsConfig {
    board: ObsBoard,
    max_events: u64,
    rules: Vec<ObsRule>,
}

impl Default for ObsConfig {
    fn default() -> Self {
        Self {
            board: ObsBoard::Elf,
            max_events: OBS_DEFAULT_MAX_EVENTS,
            rules: Vec::new(),
        }
    }
}

const fn obs_board_name(board: ObsBoard) -> &'static str {
    match board {
        ObsBoard::Main => "main",
        ObsBoard::Panel => "panel",
        ObsBoard::Elf => "elf",
    }
}

const fn obs_kind_name(kind: ObsEventKind) -> &'static str {
    match kind {
        ObsEventKind::DataRead => "data_read",
        ObsEventKind::DataWrite => "data_write",
        ObsEventKind::VectorRead => "vector_read",
        ObsEventKind::ExcRead => "exc_read",
        ObsEventKind::ExcWrite => "exc_write",
        ObsEventKind::EdgeCall => "call",
        ObsEventKind::EdgeReturn => "return",
        ObsEventKind::EdgeJump => "jump",
        ObsEventKind::EdgeBraS => "bra_s",
        ObsEventKind::EdgeTrap => "trap",
        ObsEventKind::EdgeIrq => "irq",
        ObsEventKind::EdgeRte => "rte",
        ObsEventKind::EdgeSyscall => "syscall",
    }
}

fn is_c_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0b' | '\x0c')
}

fn parse_u64_strict(s: &str) -> Option<u64> {
    let bytes = s.as_bytes();
    if bytes.is_empty() || bytes[0] == b'+' || bytes[0] == b'-' || is_c_space(char::from(bytes[0]))
    {
        return None;
    }
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        u64::from_str_radix(hex, 16).ok()
    } else if bytes[0] == b'0' && bytes.len() > 1 {
        let oct = &s[1..];
        if !oct.bytes().all(|b| matches!(b, b'0'..=b'7')) {
            return None;
        }
        u64::from_str_radix(oct, 8).ok()
    } else {
        if !bytes.iter().all(u8::is_ascii_digit) {
            return None;
        }
        s.parse::<u64>().ok()
    }
}

fn parse_range_strict(lo_s: &str, hi_s: &str) -> Option<(u32, u32)> {
    let lo = parse_u64_strict(lo_s)?;
    let hi = parse_u64_strict(hi_s)?;
    if lo >= hi || hi > SPACE_SIZE as u64 {
        return None;
    }
    Some((lo as u32, hi as u32))
}

fn parse_mem_access_flags(kind: &str) -> u32 {
    match kind {
        "read" => OBS_WATCH_READ,
        "write" => OBS_WATCH_WRITE,
        "rw" => OBS_WATCH_READ | OBS_WATCH_WRITE,
        "vector" => OBS_WATCH_VECTOR,
        "exc" => OBS_WATCH_EXC,
        _ => 0,
    }
}

fn parse_watch_directive(
    toks: &[&str],
    cfg: &mut ObsConfig,
    path_display: &str,
    line_no: u32,
    err: &mut impl Write,
) -> Result<(), ()> {
    if cfg.rules.len() >= OBS_MAX_RULES {
        let _ = writeln!(
            err,
            "{path_display}:{line_no}: exceeded max rule count ({OBS_MAX_RULES})"
        );
        return Err(());
    }
    if let Some(&scope) = toks.get(1) {
        if scope == "origin" || scope == "dest" {
            if toks.len() != 5 {
                let _ = writeln!(
                    err,
                    "{path_display}:{line_no}: expected 'watch {scope} <kind> <lo> <hi>'"
                );
                return Err(());
            }
            let kind_flags = parse_mem_access_flags(toks[2]);
            let Some((lo, hi)) = parse_range_strict(toks[3], toks[4]) else {
                let _ = writeln!(err, "{path_display}:{line_no}: invalid {scope} watch rule");
                return Err(());
            };
            if kind_flags == 0 {
                let _ = writeln!(err, "{path_display}:{line_no}: invalid {scope} watch rule");
                return Err(());
            }
            let scope_flag = if scope == "origin" {
                OBS_WATCH_ORIGIN
            } else {
                OBS_WATCH_DEST
            };
            cfg.rules.push(ObsRule {
                lo,
                hi,
                flags: kind_flags | scope_flag,
            });
            return Ok(());
        }
        if scope == "control" {
            if toks.len() == 3 && toks[2] == "all" {
                cfg.rules.push(ObsRule {
                    lo: 0,
                    hi: 0,
                    flags: OBS_WATCH_CONTROL_ALL,
                });
                return Ok(());
            }
            if toks.len() == 5 && toks[2] == "range" {
                if let Some((lo, hi)) = parse_range_strict(toks[3], toks[4]) {
                    cfg.rules.push(ObsRule {
                        lo,
                        hi,
                        flags: OBS_WATCH_CONTROL,
                    });
                    return Ok(());
                }
            }
            let _ = writeln!(err, "{path_display}:{line_no}: invalid control watch rule");
            return Err(());
        }
    }
    let _ = writeln!(err, "{path_display}:{line_no}: unknown watch directive");
    Err(())
}

struct WatchParseState {
    seen_version: bool,
    seen_board: bool,
    seen_max_events: bool,
}

fn parse_watch_line(
    toks: &[&str],
    cfg: &mut ObsConfig,
    state: &mut WatchParseState,
    path_display: &str,
    line_no: u32,
    err: &mut impl Write,
) -> Result<(), ()> {
    match toks[0] {
        "version" => {
            let Some(ver) = (toks.len() == 2 && !state.seen_version)
                .then(|| parse_u64_strict(toks[1]))
                .flatten()
            else {
                let _ = writeln!(err, "{path_display}:{line_no}: invalid version directive");
                return Err(());
            };
            if ver != u64::from(OBS_PROTOCOL_VERSION) {
                let _ = writeln!(
                    err,
                    "{path_display}:{line_no}: unsupported observer version {ver} (expected {OBS_PROTOCOL_VERSION})"
                );
                return Err(());
            }
            state.seen_version = true;
            Ok(())
        }
        "board" => {
            if toks.len() != 2 || state.seen_board {
                let _ = writeln!(err, "{path_display}:{line_no}: invalid board directive");
                return Err(());
            }
            cfg.board = match toks[1] {
                "elf" => ObsBoard::Elf,
                "main" => ObsBoard::Main,
                "panel" => ObsBoard::Panel,
                other => {
                    let _ = writeln!(err, "{path_display}:{line_no}: unknown board '{other}'");
                    return Err(());
                }
            };
            state.seen_board = true;
            Ok(())
        }
        "max_events" => {
            let Some(cap) = (toks.len() == 2 && !state.seen_max_events)
                .then(|| parse_u64_strict(toks[1]))
                .flatten()
                .filter(|&v| v <= OBS_HARD_MAX_EVENTS)
            else {
                let _ = writeln!(
                    err,
                    "{path_display}:{line_no}: invalid max_events (must be 0..{OBS_HARD_MAX_EVENTS})"
                );
                return Err(());
            };
            cfg.max_events = cap;
            state.seen_max_events = true;
            Ok(())
        }
        "watch" => parse_watch_directive(toks, cfg, path_display, line_no, err),
        other => {
            let _ = writeln!(err, "{path_display}:{line_no}: unknown directive '{other}'");
            Err(())
        }
    }
}

fn parse_watch_reader(
    mut reader: impl BufRead,
    path_display: &str,
    err: &mut impl Write,
) -> Result<ObsConfig, ()> {
    let mut cfg = ObsConfig::default();
    let mut line = String::new();
    let mut line_no = 0u32;
    let mut state = WatchParseState {
        seen_version: false,
        seen_board: false,
        seen_max_events: false,
    };

    loop {
        line.clear();
        let n = match reader.read_line(&mut line) {
            Ok(n) => n,
            Err(e) => {
                let _ = writeln!(err, "{path_display}: {e}");
                return Err(());
            }
        };
        if n == 0 {
            break;
        }
        line_no += 1;

        let content_len = line.strip_suffix('\n').map_or(line.len(), str::len);
        if content_len > WATCH_LINE_MAX_LEN {
            let _ = writeln!(err, "{path_display}:{line_no}: line too long");
            return Err(());
        }

        let uncommented = line.split_once('#').map_or(line.as_str(), |(head, _)| head);
        let mut toks: Vec<&str> = Vec::with_capacity(WATCH_MAX_TOKENS);
        for tok in uncommented.split(is_c_space).filter(|t| !t.is_empty()) {
            if toks.len() >= WATCH_MAX_TOKENS {
                let _ = writeln!(err, "{path_display}:{line_no}: too many tokens");
                return Err(());
            }
            toks.push(tok);
        }
        if toks.is_empty() {
            continue;
        }

        parse_watch_line(&toks, &mut cfg, &mut state, path_display, line_no, err)?;
    }

    if !state.seen_version {
        let _ = writeln!(
            err,
            "{path_display}: missing required 'version {OBS_PROTOCOL_VERSION}' directive"
        );
        return Err(());
    }
    Ok(cfg)
}

fn parse_watch_file(path: &Path, err: &mut impl Write) -> Result<ObsConfig, ()> {
    let display = path.display().to_string();
    let f = match File::open(path) {
        Ok(f) => f,
        Err(e) => {
            let _ = writeln!(err, "{display}: {e}");
            return Err(());
        }
    };
    parse_watch_reader(BufReader::new(f), &display, err)
}

struct ObsWriter<W: Write> {
    writer: W,
    io_error: bool,
}

impl<W: Write> ObsWriter<W> {
    const fn new(writer: W) -> Self {
        Self {
            writer,
            io_error: false,
        }
    }

    fn write_header(&mut self, cfg: &ObsConfig, insn_limit: u64, entry: u32) {
        if self.io_error {
            return;
        }
        if writeln!(
            self.writer,
            "{{\"type\":\"header\",\"version\":{},\"board\":\"{}\",\
             \"limits\":{{\"max_events\":{},\"max_rules\":{},\"insn_limit\":{}}},\
             \"rule_count\":{},\"entry\":{}}}",
            OBS_PROTOCOL_VERSION,
            obs_board_name(cfg.board),
            cfg.max_events,
            OBS_MAX_RULES,
            insn_limit,
            cfg.rules.len(),
            entry,
        )
        .is_err()
        {
            self.io_error = true;
        }
    }

    fn write_event(&mut self, ev: &ObsEvent) -> io::Result<()> {
        let delay_str = if (ev.flags & OBS_FLAG_DELAY_SLOT) != 0 {
            "true"
        } else {
            "false"
        };

        if (ev.flags & OBS_FLAG_HAS_REGS) == 0 {
            return writeln!(
                self.writer,
                "{{\"type\":\"event\",\"board\":\"{}\",\"seq\":{},\"insn\":{},\
                 \"pc\":{},\"kind\":\"{}\",\"addr\":{},\"width\":{},\
                 \"value\":{},\"delay_slot\":{}}}",
                obs_board_name(ev.board),
                ev.seq,
                ev.insn,
                ev.pc,
                obs_kind_name(ev.kind),
                ev.addr,
                ev.width,
                ev.value,
                delay_str,
            );
        }

        write!(
            self.writer,
            "{{\"type\":\"event\",\"board\":\"{}\",\"seq\":{},\"insn\":{},\
             \"pc\":{},\"kind\":\"{}\",\"to_pc\":{},\
             \"er\":[{},{},{},{},{},{},{},{}],\
             \"sp\":{},\"ccr\":{},\"exr\":{}",
            obs_board_name(ev.board),
            ev.seq,
            ev.insn,
            ev.pc,
            obs_kind_name(ev.kind),
            ev.addr,
            ev.er[0],
            ev.er[1],
            ev.er[2],
            ev.er[3],
            ev.er[4],
            ev.er[5],
            ev.er[6],
            ev.er[7],
            ev.er[7] & ADDR_MASK,
            ev.ccr,
            ev.exr,
        )?;

        match ev.kind {
            ObsEventKind::EdgeCall => write!(self.writer, ",\"ret_pc\":{}", ev.value)?,
            ObsEventKind::EdgeBraS => write!(self.writer, ",\"delay_pc\":{}", ev.value)?,
            ObsEventKind::EdgeTrap => {
                write!(
                    self.writer,
                    ",\"vector\":{},\"ret_pc\":{}",
                    ev.aux, ev.value
                )?;
            }
            ObsEventKind::EdgeIrq => {
                write!(
                    self.writer,
                    ",\"vector\":{},\"priority\":{}",
                    ev.value, ev.aux
                )?;
            }
            ObsEventKind::EdgeSyscall => write!(self.writer, ",\"fd\":{}", ev.aux)?,
            _ => {}
        }

        writeln!(self.writer, ",\"delay_slot\":{delay_str}}}")
    }

    fn finish(
        mut self,
        obs: &mut H8sxObserver,
        cpu: &H8sxCpu,
        stop_reason: &str,
        completed: bool,
        exit_code: i32,
        err: &mut impl Write,
    ) -> bool {
        obs.flush(&mut self);
        if !self.io_error
            && writeln!(
                self.writer,
                "{{\"type\":\"summary\",\"version\":{},\"board\":\"{}\",\
                 \"completed\":{},\"stop_reason\":\"{}\",\"exit_code\":{},\
                 \"insns\":{},\"cycles\":{},\
                 \"events_emitted\":{},\"events_matched\":{},\
                 \"dropped\":{},\"overflow\":{},\"final_pc\":{}}}",
                OBS_PROTOCOL_VERSION,
                obs_board_name(obs.board),
                if completed { "true" } else { "false" },
                stop_reason,
                exit_code,
                cpu.insns,
                cpu.cycles,
                obs.emitted,
                obs.total_matched,
                obs.dropped,
                if obs.dropped > 0 { "true" } else { "false" },
                cpu.pc & ADDR_MASK,
            )
            .is_err()
        {
            self.io_error = true;
        }
        if self.writer.flush().is_err() {
            self.io_error = true;
        }
        if self.io_error {
            let _ = writeln!(err, "h8sx_elf_run: failed writing observer events");
            return false;
        }
        true
    }
}

impl<W: Write> ObsSink for ObsWriter<W> {
    fn on_event(&mut self, ev: ObsEvent) {
        if self.io_error {
            return;
        }
        if self.write_event(&ev).is_err() {
            self.io_error = true;
        }
    }
}

// --- CLI parsing ---

#[derive(Debug, PartialEq, Eq)]
struct CliArgs {
    strict: bool,
    stack_floor: u32,
    watch_cycles: Option<u64>,
    watch_pc: Option<u32>,
    observe_path: Option<PathBuf>,
    events_path: Option<PathBuf>,
    elf_path: PathBuf,
}

fn parse_u64_flag(
    args: &[OsString],
    idx: &mut usize,
    flag: &str,
    err: &mut impl Write,
) -> Result<u64, i32> {
    if *idx + 1 >= args.len() {
        let _ = writeln!(err, "h8sx_elf_run: {flag} requires a value");
        return Err(2);
    }
    *idx += 1;
    let raw = args[*idx].to_string_lossy();
    args[*idx]
        .to_str()
        .and_then(parse_u64_strict)
        .ok_or_else(|| {
            let _ = writeln!(err, "h8sx_elf_run: invalid {flag} {raw}");
            2
        })
}

fn parse_single_path_flag(
    args: &[OsString],
    idx: &mut usize,
    slot: &mut Option<PathBuf>,
    err_msg: &str,
    err: &mut impl Write,
) -> Result<(), i32> {
    if slot.is_some() || *idx + 1 >= args.len() || args[*idx + 1].is_empty() {
        let _ = writeln!(err, "{err_msg}");
        return Err(2);
    }
    *idx += 1;
    *slot = Some(PathBuf::from(&args[*idx]));
    Ok(())
}

fn parse_args(args: &[OsString], err: &mut impl Write) -> Result<CliArgs, i32> {
    let mut strict = false;
    let mut stack_floor = 0u32;
    let mut watch_cycles: Option<u64> = None;
    let mut watch_pc: Option<u32> = None;
    let mut observe_path: Option<PathBuf> = None;
    let mut events_path: Option<PathBuf> = None;
    let mut elf_path: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        let arg = &args[i];
        match arg.to_str() {
            Some("--h8300sx") => {}
            Some("--strict") => strict = true,
            Some("--stack-floor") => {
                i += 1;
                let floor = args
                    .get(i)
                    .and_then(|s| s.to_str())
                    .and_then(parse_u64_strict)
                    .filter(|&v| v > 0 && v < SPACE_SIZE as u64)
                    .ok_or(2)?;
                stack_floor = floor as u32;
            }
            Some("--watch-cycles-int") => {
                watch_cycles = Some(parse_u64_flag(args, &mut i, "--watch-cycles-int", err)?);
            }
            Some("--watch-pc-int") => {
                let pc = parse_u64_flag(args, &mut i, "--watch-pc-int", err)?;
                watch_pc = Some((pc as u32) & ADDR_MASK);
            }
            Some("--observe") => {
                parse_single_path_flag(
                    args,
                    &mut i,
                    &mut observe_path,
                    "h8sx_elf_run: --observe requires a single watches file path",
                    err,
                )?;
            }
            Some("--events") => {
                parse_single_path_flag(
                    args,
                    &mut i,
                    &mut events_path,
                    "h8sx_elf_run: --events requires a single output file path",
                    err,
                )?;
            }
            _ if arg.as_encoded_bytes().starts_with(b"-") => {
                let _ = writeln!(
                    err,
                    "h8sx_elf_run: unknown option {}",
                    arg.to_string_lossy()
                );
                return Err(2);
            }
            _ => elf_path = Some(PathBuf::from(arg)),
        }
        i += 1;
    }

    if observe_path.is_some() != events_path.is_some() {
        let _ = writeln!(
            err,
            "h8sx_elf_run: --observe and --events must be specified together"
        );
        return Err(2);
    }
    let Some(elf_path) = elf_path else {
        let _ = writeln!(
            err,
            "usage: h8sx_elf_run [--h8300sx] [--strict] [--stack-floor ADDR] \
             [--watch-cycles-int N] [--watch-pc-int ADDR] \
             [--observe WATCHES --events EVENTS] <elf>"
        );
        return Err(2);
    };

    Ok(CliArgs {
        strict,
        stack_floor,
        watch_cycles,
        watch_pc,
        observe_path,
        events_path,
        elf_path,
    })
}

// --- Execution driver ---

struct RunConfig {
    entry: u32,
    insn_limit: u64,
    stack_floor: u32,
    watch_cycles: Option<u64>,
    watch_pc: Option<u32>,
}

struct RunOutcome {
    stop_reason: &'static str,
    completed: bool,
    exit_code: i32,
}

fn handle_write_syscall<O: Write, E: Write, W: Write>(
    cpu: &mut H8sxCpu,
    mach: &mut ElfMachine,
    observer: &mut Option<(H8sxObserver, ObsWriter<W>)>,
    stdout: &mut O,
    stderr: &mut E,
) {
    let fd = cpu.er[0];
    let ptr = (cpu.er[1] & ADDR_MASK) as usize;
    let len = cpu.er[2] as usize;
    if (fd == 1 || fd == 2) && len <= SPACE_SIZE && ptr <= SPACE_SIZE - len {
        if len > 0 {
            let slice = &mach.mem[ptr..ptr + len];
            if fd == 1 {
                let _ = stdout.write_all(slice);
            } else {
                let _ = stderr.write_all(slice);
            }
        }
        cpu.er[0] = len as u32;
    } else {
        cpu.er[0] = u32::MAX;
    }
    // Return from jsr @0xc7:24
    let ret_pc = read32(mach, cpu.er[7]) & ADDR_MASK;
    cpu.pc = ret_pc;
    cpu.er[7] = cpu.er[7].wrapping_add(4);
    if let Some((obs, obs_w)) = observer.as_mut() {
        cpu.obs_record_syscall(obs, Some(obs_w), SYSCALL_WRITE_PC, ret_pc, fd);
    }
}

fn check_watch_traps<O: Write, E: Write>(
    cpu: &H8sxCpu,
    cfg: &RunConfig,
    stdout: &mut O,
    stderr: &mut E,
) -> Option<RunOutcome> {
    if cfg.watch_pc == Some(cpu.pc) {
        let _ = stdout.flush();
        let _ = writeln!(
            stderr,
            "program stopped with signal 5 (Trace/breakpoint trap)."
        );
        return Some(RunOutcome {
            stop_reason: "watch_pc",
            completed: false,
            exit_code: 5,
        });
    }
    if cfg.watch_cycles.is_some_and(|n| cpu.insns >= n) {
        let _ = stdout.flush();
        let _ = writeln!(
            stderr,
            "program stopped with signal 5 (Trace/breakpoint trap)."
        );
        return Some(RunOutcome {
            stop_reason: "watch_cycles",
            completed: false,
            exit_code: 5,
        });
    }
    None
}

fn run_loop<O: Write, E: Write, W: Write>(
    cpu: &mut H8sxCpu,
    mach: &mut ElfMachine,
    cfg: &RunConfig,
    observer: &mut Option<(H8sxObserver, ObsWriter<W>)>,
    stdout: &mut O,
    stderr: &mut E,
) -> RunOutcome {
    let mut stack_started = false;

    while !mach.done && cpu.insns < cfg.insn_limit {
        if let Some(outcome) = check_watch_traps(cpu, cfg, stdout, stderr) {
            return outcome;
        }
        // GNU sim magic write syscall at 0x0000c7: fd=er0, buf=er1, len=er2.
        if cpu.pc == SYSCALL_WRITE_PC {
            handle_write_syscall(cpu, mach, observer, stdout, stderr);
            continue;
        }

        let pc = cpu.pc;
        let st = if let Some((obs, obs_w)) = observer.as_mut() {
            cpu.step_observed(mach, Some(obs), Some(obs_w))
        } else {
            cpu.step(mach)
        };
        let sp = cpu.er[7] & ADDR_MASK;
        if sp != 0 {
            stack_started = true;
        }
        if mach.bad_write || (stack_started && sp < cfg.stack_floor) {
            let (kind, addr, reason) = if mach.bad_write {
                ("invalid write", mach.bad_addr, "strict_write")
            } else {
                ("stack below floor:", sp, "stack_floor")
            };
            let _ = writeln!(stderr, "h8sx_elf_run: {kind} 0x{addr:06x} at pc=0x{pc:06x}");
            return RunOutcome {
                stop_reason: reason,
                completed: false,
                exit_code: 99,
            };
        }
        if st == H8sxStatus::Sleep {
            break;
        }
        if st != H8sxStatus::Ok {
            let _ = writeln!(
                stderr,
                "h8sx_elf_run: fault status={} at pc=0x{:06x} word=0x{:04x} (insns={})",
                st as u8, cpu.fault_pc, cpu.fault_word, cpu.insns
            );
            return RunOutcome {
                stop_reason: "fault",
                completed: false,
                exit_code: 99,
            };
        }
    }

    if mach.done {
        RunOutcome {
            stop_reason: "sleep",
            completed: true,
            exit_code: mach.exit_code,
        }
    } else {
        let _ = writeln!(
            stderr,
            "h8sx_elf_run: exceeded instruction limit at pc=0x{:06x}",
            cpu.pc
        );
        RunOutcome {
            stop_reason: "insn_limit",
            completed: false,
            exit_code: 98,
        }
    }
}

fn run_machine<O: Write, E: Write, W: Write>(
    mach: &mut ElfMachine,
    cfg: &RunConfig,
    obs_state: Option<(ObsConfig, W)>,
    stdout: &mut O,
    stderr: &mut E,
) -> i32 {
    let mut cpu = H8sxCpu::new();
    cpu.pc = cfg.entry;
    cpu.ccr = CCR_I;

    let mut observer = obs_state.map(|(obs_cfg, writer)| {
        let mut obs_w = ObsWriter::new(writer);
        obs_w.write_header(&obs_cfg, cfg.insn_limit, cfg.entry);
        let obs = H8sxObserver::new(
            obs_cfg.board,
            obs_cfg.rules,
            OBS_BATCH_CAP,
            obs_cfg.max_events,
        );
        (obs, obs_w)
    });

    let outcome = run_loop(&mut cpu, mach, cfg, &mut observer, stdout, stderr);

    let _ = stdout.flush();
    let mut exit_code = outcome.exit_code;
    if let Some((mut obs, obs_w)) = observer {
        if !obs_w.finish(
            &mut obs,
            &cpu,
            outcome.stop_reason,
            outcome.completed,
            exit_code,
            stderr,
        ) {
            exit_code = 2;
        }
    }
    exit_code
}

fn run_cli(args: &[OsString]) -> i32 {
    let mut stdout = io::stdout().lock();
    let mut stderr = io::stderr().lock();

    let cli = match parse_args(args, &mut stderr) {
        Ok(c) => c,
        Err(code) => return code,
    };

    let obs_state = match (cli.observe_path.as_deref(), cli.events_path.as_deref()) {
        (Some(obs_path), Some(ev_path)) => {
            let Ok(obs_cfg) = parse_watch_file(obs_path, &mut stderr) else {
                return 2;
            };
            let ev_file = match File::create(ev_path) {
                Ok(f) => f,
                Err(e) => {
                    let _ = writeln!(stderr, "{}: {e}", ev_path.display());
                    return 2;
                }
            };
            Some((obs_cfg, BufWriter::new(ev_file)))
        }
        _ => None,
    };

    let mut mach = ElfMachine::new(cli.strict);
    let Ok(entry) = load_elf32(&cli.elf_path, &mut mach.mem, &mut stderr) else {
        return 2;
    };

    let run_cfg = RunConfig {
        entry,
        insn_limit: DEFAULT_INSN_LIMIT,
        stack_floor: cli.stack_floor,
        watch_cycles: cli.watch_cycles,
        watch_pc: cli.watch_pc,
    };
    run_machine(&mut mach, &run_cfg, obs_state, &mut stdout, &mut stderr)
}

fn main() -> ExitCode {
    let _ = ft891_sim_jit::jit_supported();
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    let code = run_cli(&args);
    ExitCode::from((code & 0xff) as u8)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_elf32(entry: u32, segments: &[(u32, &[u8], usize)]) -> Vec<u8> {
        let ehdr_size = 52u32;
        let phdr_size = 32u32;
        let phnum = segments.len() as u16;
        let data_off = ehdr_size + phdr_size * u32::from(phnum);

        let mut ehdr = Vec::with_capacity(ehdr_size as usize);
        ehdr.extend_from_slice(&[0x7f, b'E', b'L', b'F', 1, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        ehdr.extend_from_slice(&2u16.to_be_bytes()); // ET_EXEC
        ehdr.extend_from_slice(&46u16.to_be_bytes()); // EM_H8_300
        ehdr.extend_from_slice(&1u32.to_be_bytes()); // EV_CURRENT
        ehdr.extend_from_slice(&entry.to_be_bytes());
        ehdr.extend_from_slice(&ehdr_size.to_be_bytes()); // e_phoff
        ehdr.extend_from_slice(&0u32.to_be_bytes()); // e_shoff
        ehdr.extend_from_slice(&0u32.to_be_bytes()); // e_flags
        ehdr.extend_from_slice(&(ehdr_size as u16).to_be_bytes());
        ehdr.extend_from_slice(&(phdr_size as u16).to_be_bytes());
        ehdr.extend_from_slice(&phnum.to_be_bytes());
        ehdr.extend_from_slice(&0u16.to_be_bytes());
        ehdr.extend_from_slice(&0u16.to_be_bytes());
        ehdr.extend_from_slice(&0u16.to_be_bytes());

        let mut phdrs = Vec::new();
        let mut payload = Vec::new();
        let mut offset = data_off;
        for &(addr, blob, memsz) in segments {
            phdrs.extend_from_slice(&1u32.to_be_bytes()); // PT_LOAD
            phdrs.extend_from_slice(&offset.to_be_bytes());
            phdrs.extend_from_slice(&addr.to_be_bytes());
            phdrs.extend_from_slice(&addr.to_be_bytes());
            phdrs.extend_from_slice(&(blob.len() as u32).to_be_bytes());
            phdrs.extend_from_slice(&(memsz as u32).to_be_bytes());
            phdrs.extend_from_slice(&5u32.to_be_bytes()); // PF_R | PF_X
            phdrs.extend_from_slice(&2u32.to_be_bytes());
            payload.extend_from_slice(blob);
            offset += blob.len() as u32;
        }

        let mut out = Vec::with_capacity(ehdr.len() + phdrs.len() + payload.len());
        out.extend_from_slice(&ehdr);
        out.extend_from_slice(&phdrs);
        out.extend_from_slice(&payload);
        out
    }

    fn mov_l_imm(reg: u8, val: u32) -> Vec<u8> {
        let mut v = Vec::with_capacity(6);
        v.extend_from_slice(&(0x7a00u16 | u16::from(reg & 7)).to_be_bytes());
        v.extend_from_slice(&val.to_be_bytes());
        v
    }

    fn mov_w_imm(reg: u8, val: u16) -> Vec<u8> {
        let mut v = Vec::with_capacity(4);
        v.extend_from_slice(&(0x7900u16 | u16::from(reg & 0xf)).to_be_bytes());
        v.extend_from_slice(&val.to_be_bytes());
        v
    }

    fn mov_b_imm(reg: u8, val: u8) -> Vec<u8> {
        vec![0xf0 | (reg & 0xf), val]
    }

    fn mov_b_store32(reg: u8, addr: u32) -> Vec<u8> {
        let mut v = Vec::with_capacity(6);
        v.extend_from_slice(&(0x6aa0u16 | u16::from(reg & 0xf)).to_be_bytes());
        v.extend_from_slice(&(addr & ADDR_MASK).to_be_bytes());
        v
    }

    fn jsr24(addr: u32) -> Vec<u8> {
        (0x5e00_0000u32 | (addr & ADDR_MASK)).to_be_bytes().to_vec()
    }

    fn exit_seq(code: u8) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(&mov_w_imm(1, 0xdead));
        v.extend_from_slice(&mov_w_imm(2, 0xbeef));
        v.extend_from_slice(&mov_b_imm(0, code));
        v.extend_from_slice(&[0x01, 0x80]); // sleep
        v
    }

    #[test]
    fn elf_loader_loads_segments_and_zeros_bss() {
        let code = [0x01u8, 0x80];
        let elf = make_elf32(0x0000_1000, &[(0x0000_1000, &code, 8)]);
        let mut mach = ElfMachine::new(false);
        // Pre-fill BSS region with non-zero bytes to verify zeroing.
        mach.mem[0x1002..0x1008].fill(0xaa);

        let mut err = Vec::new();
        let entry = load_elf32_bytes(&elf, "test.elf", &mut mach.mem, &mut err).unwrap();
        assert_eq!(entry, 0x0000_1000);
        assert_eq!(err, b"");
        assert_eq!(&mach.mem[0x1000..0x1002], &[0x01, 0x80]);
        assert_eq!(&mach.mem[0x1002..0x1008], &[0, 0, 0, 0, 0, 0]);
    }

    #[test]
    fn elf_loader_rejects_bad_magic_and_bounds() {
        let mut mach = ElfMachine::new(false);
        let mut err = Vec::new();

        // Too short
        assert!(load_elf32_bytes(&[0u8; 10], "short.elf", &mut mach.mem, &mut err).is_err());

        // Little-endian ELF rejected
        let mut bad_elf = make_elf32(0x1000, &[]);
        bad_elf[5] = 1;
        err.clear();
        assert!(load_elf32_bytes(&bad_elf, "le.elf", &mut mach.mem, &mut err).is_err());
        assert!(
            String::from_utf8_lossy(&err).contains("not a 32-bit big-endian ELF"),
            "unexpected stderr: {}",
            String::from_utf8_lossy(&err)
        );

        // Out-of-bounds p_memsz > SPACE_SIZE - p_paddr
        let oob_elf = make_elf32(0x1000, &[(0x00ff_fffc, &[1, 2], 8)]);
        err.clear();
        assert!(load_elf32_bytes(&oob_elf, "oob.elf", &mut mach.mem, &mut err).is_err());
        assert!(String::from_utf8_lossy(&err).contains("program header out of bounds"));
    }

    #[test]
    fn sleep_exit_code_convention_and_default_zero() {
        let entry = 0x1000u32;
        let elf = make_elf32(entry, &[(entry, &exit_seq(42), exit_seq(42).len())]);
        let mut mach = ElfMachine::new(false);
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let entry = load_elf32_bytes(&elf, "exit42.elf", &mut mach.mem, &mut stderr).unwrap();
        let cfg = RunConfig {
            entry,
            insn_limit: 1000,
            stack_floor: 0,
            watch_cycles: None,
            watch_pc: None,
        };
        let code = run_machine::<_, _, Vec<u8>>(&mut mach, &cfg, None, &mut stdout, &mut stderr);
        assert_eq!(code, 42);
        assert_eq!(stderr, b"");

        // Bare sleep without 0xdead/0xbeef exits 0
        let bare_sleep = [0x01u8, 0x80];
        let elf2 = make_elf32(entry, &[(entry, &bare_sleep, bare_sleep.len())]);
        let mut mach2 = ElfMachine::new(false);
        let entry2 = load_elf32_bytes(&elf2, "sleep0.elf", &mut mach2.mem, &mut stderr).unwrap();
        let cfg2 = RunConfig {
            entry: entry2,
            ..cfg
        };
        let code2 = run_machine::<_, _, Vec<u8>>(&mut mach2, &cfg2, None, &mut stdout, &mut stderr);
        assert_eq!(code2, 0);
    }

    #[test]
    fn syscall_0xc7_writes_stdout_stderr_and_records_observer_edge() {
        let entry = 0x1000u32;
        let msg_out_addr = 0x1200u32;
        let msg_err_addr = 0x1210u32;
        let msg_out = b"hello\n";
        let msg_err = b"warn!";

        let mut prog = Vec::new();
        prog.extend_from_slice(&mov_l_imm(7, 0x00ff_c000));
        // fd=1 -> stdout
        prog.extend_from_slice(&mov_l_imm(0, 1));
        prog.extend_from_slice(&mov_l_imm(1, msg_out_addr));
        prog.extend_from_slice(&mov_l_imm(2, msg_out.len() as u32));
        prog.extend_from_slice(&jsr24(SYSCALL_WRITE_PC));
        // fd=2 -> stderr
        prog.extend_from_slice(&mov_l_imm(0, 2));
        prog.extend_from_slice(&mov_l_imm(1, msg_err_addr));
        prog.extend_from_slice(&mov_l_imm(2, msg_err.len() as u32));
        prog.extend_from_slice(&jsr24(SYSCALL_WRITE_PC));
        // fd=99 -> invalid fd returns -1 (u32::MAX) in er0
        prog.extend_from_slice(&mov_l_imm(0, 99));
        prog.extend_from_slice(&mov_l_imm(1, msg_out_addr));
        prog.extend_from_slice(&mov_l_imm(2, 1));
        prog.extend_from_slice(&jsr24(SYSCALL_WRITE_PC));
        prog.extend_from_slice(&exit_seq(7));

        let elf = make_elf32(
            entry,
            &[
                (entry, &prog, prog.len()),
                (msg_out_addr, msg_out, msg_out.len()),
                (msg_err_addr, msg_err, msg_err.len()),
            ],
        );

        let mut mach = ElfMachine::new(true);
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let entry = load_elf32_bytes(&elf, "sys.elf", &mut mach.mem, &mut stderr).unwrap();

        let obs_cfg = parse_watch_reader(
            io::Cursor::new("version 1\nboard main\nwatch control all\n"),
            "watches.txt",
            &mut stderr,
        )
        .unwrap();

        let mut events_buf = Vec::new();
        let cfg = RunConfig {
            entry,
            insn_limit: 10_000,
            stack_floor: 0x00ff_bf00,
            watch_cycles: None,
            watch_pc: None,
        };
        let code = run_machine(
            &mut mach,
            &cfg,
            Some((obs_cfg, &mut events_buf)),
            &mut stdout,
            &mut stderr,
        );

        assert_eq!(code, 7);
        assert_eq!(stdout, msg_out);
        assert_eq!(stderr, msg_err);

        let ndjson = String::from_utf8(events_buf).unwrap();
        let lines: Vec<&str> = ndjson.lines().collect();
        assert!(lines[0].starts_with("{\"type\":\"header\",\"version\":1,\"board\":\"main\""));
        assert!(lines.last().unwrap().contains("\"stop_reason\":\"sleep\""));
        assert!(lines.last().unwrap().contains("\"completed\":true"));
        assert!(lines.last().unwrap().contains("\"exit_code\":7"));
        // Verify three syscall events with fd=1, fd=2, fd=99 and return er0 values
        let syscall_lines: Vec<&&str> = lines
            .iter()
            .filter(|l| l.contains("\"kind\":\"syscall\""))
            .collect();
        assert_eq!(syscall_lines.len(), 3);
        assert!(syscall_lines[0].contains("\"fd\":1"));
        assert!(syscall_lines[0].contains("\"er\":[6,"));
        assert!(syscall_lines[1].contains("\"fd\":2"));
        assert!(syscall_lines[1].contains("\"er\":[5,"));
        assert!(syscall_lines[2].contains("\"fd\":99"));
        assert!(syscall_lines[2].contains(&format!("\"er\":[{},", u32::MAX)));
    }

    #[test]
    fn strict_write_and_stack_floor_abort_with_99() {
        let entry = 0x1000u32;

        // 1) --strict invalid write to ROM
        let mut prog_strict = Vec::new();
        prog_strict.extend_from_slice(&mov_b_imm(8, 0x99));
        prog_strict.extend_from_slice(&mov_b_store32(8, 0x0000_1800));
        prog_strict.extend_from_slice(&exit_seq(0));
        let elf = make_elf32(entry, &[(entry, &prog_strict, prog_strict.len())]);
        let mut mach = ElfMachine::new(true);
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        load_elf32_bytes(&elf, "strict.elf", &mut mach.mem, &mut stderr).unwrap();
        let code = run_machine::<_, _, Vec<u8>>(
            &mut mach,
            &RunConfig {
                entry,
                insn_limit: 1000,
                stack_floor: 0,
                watch_cycles: None,
                watch_pc: None,
            },
            None,
            &mut stdout,
            &mut stderr,
        );
        assert_eq!(code, 99);
        assert_eq!(
            String::from_utf8_lossy(&stderr),
            "h8sx_elf_run: invalid write 0x001800 at pc=0x001002\n"
        );

        // 2) --stack-floor violation
        let mut prog_sp = Vec::new();
        prog_sp.extend_from_slice(&mov_l_imm(7, 0x00ff_3000));
        prog_sp.extend_from_slice(&exit_seq(0));
        let elf = make_elf32(entry, &[(entry, &prog_sp, prog_sp.len())]);
        let mut mach = ElfMachine::new(false);
        stderr.clear();
        load_elf32_bytes(&elf, "sp.elf", &mut mach.mem, &mut stderr).unwrap();
        let code = run_machine::<_, _, Vec<u8>>(
            &mut mach,
            &RunConfig {
                entry,
                insn_limit: 1000,
                stack_floor: 0x00ff_3004,
                watch_cycles: None,
                watch_pc: None,
            },
            None,
            &mut stdout,
            &mut stderr,
        );
        assert_eq!(code, 99);
        assert_eq!(
            String::from_utf8_lossy(&stderr),
            "h8sx_elf_run: stack below floor: 0xff3000 at pc=0x001000\n"
        );
    }

    #[test]
    fn watch_pc_watch_cycles_and_insn_limit_stop_cleanly() {
        let entry = 0x1000u32;
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();

        // 1) --watch-pc-int
        let mut prog_pc = vec![0x00, 0x00]; // nop
        prog_pc.extend_from_slice(&exit_seq(0));
        let elf = make_elf32(entry, &[(entry, &prog_pc, prog_pc.len())]);
        let mut mach = ElfMachine::new(false);
        load_elf32_bytes(&elf, "pc.elf", &mut mach.mem, &mut stderr).unwrap();
        let code = run_machine::<_, _, Vec<u8>>(
            &mut mach,
            &RunConfig {
                entry,
                insn_limit: 1000,
                stack_floor: 0,
                watch_cycles: None,
                watch_pc: Some(0x1002),
            },
            None,
            &mut stdout,
            &mut stderr,
        );
        assert_eq!(code, 5);
        assert_eq!(
            String::from_utf8_lossy(&stderr),
            "program stopped with signal 5 (Trace/breakpoint trap).\n"
        );

        // 2) --watch-cycles-int
        let loop_code = [0x40u8, 0xfe]; // bra -2
        let elf = make_elf32(entry, &[(entry, &loop_code, loop_code.len())]);
        let mut mach = ElfMachine::new(false);
        stderr.clear();
        load_elf32_bytes(&elf, "loop.elf", &mut mach.mem, &mut stderr).unwrap();
        let code = run_machine::<_, _, Vec<u8>>(
            &mut mach,
            &RunConfig {
                entry,
                insn_limit: 1000,
                stack_floor: 0,
                watch_cycles: Some(3),
                watch_pc: None,
            },
            None,
            &mut stdout,
            &mut stderr,
        );
        assert_eq!(code, 5);
        assert_eq!(
            String::from_utf8_lossy(&stderr),
            "program stopped with signal 5 (Trace/breakpoint trap).\n"
        );

        // 3) insn_limit exceeded
        let mut mach = ElfMachine::new(false);
        stderr.clear();
        load_elf32_bytes(&elf, "loop.elf", &mut mach.mem, &mut stderr).unwrap();
        let code = run_machine::<_, _, Vec<u8>>(
            &mut mach,
            &RunConfig {
                entry,
                insn_limit: 5,
                stack_floor: 0,
                watch_cycles: None,
                watch_pc: None,
            },
            None,
            &mut stdout,
            &mut stderr,
        );
        assert_eq!(code, 98);
        assert_eq!(
            String::from_utf8_lossy(&stderr),
            "h8sx_elf_run: exceeded instruction limit at pc=0x001000\n"
        );
    }

    #[test]
    fn watch_file_parser_accepts_valid_directives_and_rejects_invalid() {
        let valid = "\
# comment line
version 1 # inline comment
board panel
max_events 2048
watch origin read 0x1000 0x2000
watch origin write 0x2000 0x3000
watch dest rw 0xff2000 0xffc000
watch dest vector 0x0 0x100
watch dest exc 0xffbf00 0xffc000
watch control all
watch control range 0x1000 0x2000
";
        let mut err = Vec::new();
        let cfg = parse_watch_reader(io::Cursor::new(valid), "good.txt", &mut err).unwrap();
        assert_eq!(err, b"");
        assert_eq!(cfg.board, ObsBoard::Panel);
        assert_eq!(cfg.max_events, 2048);
        assert_eq!(cfg.rules.len(), 7);
        assert_eq!(cfg.rules[0].flags, OBS_WATCH_READ | OBS_WATCH_ORIGIN);
        assert_eq!(cfg.rules[1].flags, OBS_WATCH_WRITE | OBS_WATCH_ORIGIN);
        assert_eq!(
            cfg.rules[2].flags,
            OBS_WATCH_READ | OBS_WATCH_WRITE | OBS_WATCH_DEST
        );
        assert_eq!(cfg.rules[3].flags, OBS_WATCH_VECTOR | OBS_WATCH_DEST);
        assert_eq!(cfg.rules[4].flags, OBS_WATCH_EXC | OBS_WATCH_DEST);
        assert_eq!(cfg.rules[5].flags, OBS_WATCH_CONTROL_ALL);
        assert_eq!(cfg.rules[6].flags, OBS_WATCH_CONTROL);

        let too_long = format!("version 1\n# {}\n", "a".repeat(1024));
        let invalid_cases = [
            "",
            "version 2\n",
            "version 1\nversion 1\n",
            "version 1\nboard dsp\n",
            "version 1\nboard main\nboard elf\n",
            "version 1\nmax_events -1\n",
            "version 1\nmax_events +10\n",
            "version 1\nmax_events 1048577\n",
            "version 1\nmax_events 10\nmax_events 20\n",
            "version 1\nwatch origin write 0x2000 0x1000\n",
            "version 1\nwatch dest rw 0x0 0x1000001\n",
            "version 1\nwatch dest bogus 0x1000 0x2000\n",
            "version 1\nwatch control range 0x1000 0x1000\n",
            "version 1\nwatch control extra all\n",
            "version 1\nwatch unknown\n",
            "version 1\nunknown_directive 1\n",
            "version 1\na b c d e f g h i\n",
            too_long.as_str(),
        ];
        for case in invalid_cases {
            err.clear();
            assert!(
                parse_watch_reader(io::Cursor::new(case), "bad.txt", &mut err).is_err(),
                "expected failure for watch spec: {case:?}"
            );
            assert!(!err.is_empty(), "expected stderr for watch spec: {case:?}");
        }
    }

    #[test]
    fn cli_arg_parsing_valid_and_invalid() {
        let mut err = Vec::new();
        let args: Vec<OsString> = [
            "--h8300sx",
            "--strict",
            "--stack-floor",
            "0xffbf00",
            "--watch-cycles-int",
            "100",
            "--watch-pc-int",
            "0x1002",
            "--observe",
            "w.txt",
            "--events",
            "e.ndjson",
            "prog.elf",
        ]
        .into_iter()
        .map(OsString::from)
        .collect();
        let parsed = parse_args(&args, &mut err).unwrap();
        assert!(parsed.strict);
        assert_eq!(parsed.stack_floor, 0x00ff_bf00);
        assert_eq!(parsed.watch_cycles, Some(100));
        assert_eq!(parsed.watch_pc, Some(0x1002));
        assert_eq!(parsed.observe_path, Some(PathBuf::from("w.txt")));
        assert_eq!(parsed.events_path, Some(PathBuf::from("e.ndjson")));
        assert_eq!(parsed.elf_path, PathBuf::from("prog.elf"));

        for bad in [
            &["--observe", "w.txt", "prog.elf"][..],
            &["--events", "e.ndjson", "prog.elf"][..],
            &["--unknown", "prog.elf"][..],
            &["--stack-floor", "0", "prog.elf"][..],
            &["--watch-cycles-int", "nope", "prog.elf"][..],
            &["--watch-pc-int"][..],
            &[][..],
        ] {
            err.clear();
            let v: Vec<OsString> = bad.iter().map(OsString::from).collect();
            assert_eq!(parse_args(&v, &mut err), Err(2));
        }
    }

    #[test]
    fn ndjson_writer_reports_io_error_with_exit_code_2() {
        struct FailingWriter;
        impl Write for FailingWriter {
            fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
                Err(io::Error::other("disk full"))
            }
            fn flush(&mut self) -> io::Result<()> {
                Err(io::Error::other("disk full"))
            }
        }

        let entry = 0x1000u32;
        let elf = make_elf32(entry, &[(entry, &exit_seq(0), exit_seq(0).len())]);
        let mut mach = ElfMachine::new(false);
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        load_elf32_bytes(&elf, "ok.elf", &mut mach.mem, &mut stderr).unwrap();
        let obs_cfg =
            parse_watch_reader(io::Cursor::new("version 1\n"), "w.txt", &mut stderr).unwrap();
        let code = run_machine(
            &mut mach,
            &RunConfig {
                entry,
                insn_limit: 1000,
                stack_floor: 0,
                watch_cycles: None,
                watch_pc: None,
            },
            Some((obs_cfg, FailingWriter)),
            &mut stdout,
            &mut stderr,
        );
        assert_eq!(code, 2);
        assert!(String::from_utf8_lossy(&stderr).contains("failed writing observer events"));
    }
}
