//! Isolated routine runner and interactive `DspBoard` probe for `TMS320C674x`
//! L2 images.
//!
//! Loads a 256 KiB L2 RAM image (synthetic in offline tests or user-supplied
//! decoded DSP binary) and processes newline-delimited commands on stdin,
//! emitting one JSON object per query command on stdout. Supports both
//! isolated CPU routine commands (`write16`, `read16`, `read_reg`, `call`,
//! etc.) and interactive `DspBoard` probe commands (`board_reset`,
//! `board_rx_unmuted`, `board_default_uart`, `board_uart_cmd`, `board_run`,
//! `board_read16`, `board_read32`).

use std::env;
use std::fs;
use std::io::{self, BufRead, Write};
use std::process::ExitCode;

use ft891_sim_core::c674x::{
    C674xBus, C674xCpu, C674xCtrlReg, C674xPktCache, C674xStatus, reg_a, reg_b,
};
use ft891_sim_core::dsp_board::{DSP_ADDR_ENTRY, DspBoard};
use ft891_sim_jit::{C674xJit, JitOptions, jit_supported};

const L2_BASE: u32 = 0x1180_0000;
const L2_SIZE: usize = 0x0004_0000;
const L2_SIZE_U32: u32 = 0x0004_0000;
const DEFAULT_RET_SENTINEL: u32 = 0x1183_ff80;
const DEFAULT_DP: u32 = 0x1183_5d28;
const DEFAULT_SP: u32 = 0x1183_5d20;

/// Minimal flat-L2 bus with zero-returning MMIO reads and no-op MMIO writes.
struct FlatL2Bus {
    l2: Vec<u8>,
}

impl FlatL2Bus {
    fn new(image: &[u8]) -> Self {
        Self { l2: image.to_vec() }
    }
}

impl C674xBus for FlatL2Bus {
    fn l2_ram(&self) -> &[u8] {
        &self.l2
    }

    fn l2_ram_mut(&mut self) -> &mut [u8] {
        &mut self.l2
    }

    fn l2_base(&self) -> u32 {
        L2_BASE
    }

    fn mmio_read(&mut self, _cpu: &mut C674xCpu, _addr: u32, _size: u32) -> u64 {
        0
    }

    fn mmio_write(&mut self, _cpu: &mut C674xCpu, _addr: u32, _size: u32, _val: u64) {}
}

fn rd_le16(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

fn wr_le16(buf: &mut [u8], off: usize, val: u16) {
    let bytes = val.to_le_bytes();
    buf[off..off + 2].copy_from_slice(&bytes);
}

fn rd_le32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn wr_le32(buf: &mut [u8], off: usize, val: u32) {
    let bytes = val.to_le_bytes();
    buf[off..off + 4].copy_from_slice(&bytes);
}

fn parse_hex_bytes(s: &str) -> Option<Vec<u8>> {
    if s.is_empty() || (s.len() & 1) != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let pair = std::str::from_utf8(&bytes[i..i + 2]).ok()?;
        out.push(u8::from_str_radix(pair, 16).ok()?);
        i += 2;
    }
    Some(out)
}

fn parse_u64_c_base(s: &str) -> Option<u64> {
    if s.is_empty() {
        return None;
    }
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        if hex.is_empty() {
            return None;
        }
        u64::from_str_radix(hex, 16).ok()
    } else if s.starts_with('0') && s.len() > 1 {
        u64::from_str_radix(&s[1..], 8).ok()
    } else {
        s.parse::<u64>().ok()
    }
}

fn parse_u32(s: Option<&str>) -> Option<u32> {
    let v = parse_u64_c_base(s?)?;
    u32::try_from(v).ok()
}

fn parse_u64(s: Option<&str>) -> Option<u64> {
    parse_u64_c_base(s?)
}

fn parse_gpr_slot(name: Option<&str>) -> Option<usize> {
    let name = name?;
    let mut bytes = name.bytes();
    let bank = bytes.next()?;
    let bank_off = match bank {
        b'A' | b'a' => 0usize,
        b'B' | b'b' => 32usize,
        _ => return None,
    };
    let rest = &name[1..];
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let idx: usize = rest.parse().ok()?;
    if idx >= 32 {
        return None;
    }
    Some(bank_off + idx)
}

fn parse_ctrl_idx(name: Option<&str>) -> Option<usize> {
    match name? {
        "AMR" => Some(C674xCtrlReg::Amr.idx()),
        "CSR" => Some(C674xCtrlReg::Csr.idx()),
        "IER" => Some(C674xCtrlReg::Ier.idx()),
        "ISTP" => Some(C674xCtrlReg::Istp.idx()),
        "FADCR" => Some(C674xCtrlReg::Fadcr.idx()),
        "FAUCR" => Some(C674xCtrlReg::Faucr.idx()),
        "FMCR" => Some(C674xCtrlReg::Fmcr.idx()),
        _ => None,
    }
}

fn maybe_rearm_board_uart(b: &mut DspBoard) {
    // Preserve DspBoard::run_with_aot's startup gate (GIE=1 and >= 3 INT5
    // frames) for commands queued before the initial script starts; only rearm
    // immediate injection when appending commands after prior commands drained.
    if b.state.next_uart_cmd > 0
        && b.state.next_uart_cmd < b.state.uart_cmd_count
        && b.state.active_uart_cmd < 0
        && b.state.next_uart_cmd_inject_cycle == u64::MAX
    {
        b.state.next_uart_cmd_inject_cycle = b.cpu.cycle.saturating_add(1000);
    }
}

fn queue_board_uart_cmd(b: &mut DspBoard, label: &str, bytes: &[u8], expected_reply: u8) -> bool {
    if !b.add_uart_cmd(label, bytes, expected_reply) {
        return false;
    }
    maybe_rearm_board_uart(b);
    true
}

fn reset_cpu(cpu: &mut C674xCpu, bus: &mut FlatL2Bus, base_l2: &[u8]) {
    bus.l2.copy_from_slice(base_l2);
    cpu.reset(L2_BASE);
    cpu.cache_invalidate();
    cpu.gpr[usize::from(reg_b(3))] = DEFAULT_RET_SENTINEL;
    cpu.gpr[usize::from(reg_b(14))] = DEFAULT_DP;
    cpu.gpr[usize::from(reg_b(15))] = DEFAULT_SP;
}

fn verify_cinit_cmd<W: Write>(
    stock_l2: &[u8],
    work_l2: &[u8],
    cinit_addr: u32,
    allow_lo: u32,
    allow_hi: u32,
    out: &mut W,
) -> io::Result<()> {
    let mut pos = cinit_addr;
    let mut records = 0u32;
    let mut total_bytes = 0u32;
    let mut mismatches = 0u32;
    let mut unexpected = 0u32;
    let mut cinit_mask = vec![0u8; L2_SIZE];

    if pos < L2_BASE || pos - L2_BASE > L2_SIZE_U32 - 4 || (pos & 3) != 0 {
        writeln!(out, "{{\"ok\":false,\"error\":\"invalid_cinit_addr\"}}")?;
        return Ok(());
    }

    loop {
        if pos < L2_BASE || pos - L2_BASE > L2_SIZE_U32 - 4 {
            writeln!(out, "{{\"ok\":false,\"error\":\"truncated_cinit_header\"}}")?;
            return Ok(());
        }
        let sz = rd_le32(stock_l2, (pos - L2_BASE) as usize);
        if sz == 0 {
            break;
        }
        if pos - L2_BASE > L2_SIZE_U32 - 8 {
            writeln!(out, "{{\"ok\":false,\"error\":\"truncated_cinit_dest\"}}")?;
            return Ok(());
        }
        let dst = rd_le32(stock_l2, (pos + 4 - L2_BASE) as usize);
        let src = pos + 8;
        if sz > L2_SIZE_U32 || src < L2_BASE || (src - L2_BASE) > L2_SIZE_U32 - sz {
            writeln!(out, "{{\"ok\":false,\"error\":\"cinit_src_oob\"}}")?;
            return Ok(());
        }
        if dst < L2_BASE || (dst - L2_BASE) > L2_SIZE_U32 - sz {
            writeln!(out, "{{\"ok\":false,\"error\":\"cinit_dst_oob\"}}")?;
            return Ok(());
        }
        let off_src = (src - L2_BASE) as usize;
        let off_dst = (dst - L2_BASE) as usize;
        records += 1;
        total_bytes = total_bytes.wrapping_add(sz);
        for i in 0..(sz as usize) {
            cinit_mask[off_dst + i] = 1;
            if work_l2[off_dst + i] != stock_l2[off_src + i] {
                mismatches += 1;
            }
        }
        // TI C6000 .cinit records are 8-byte aligned.
        pos = (src + sz + 7) & !7;
        if records > 65_536 {
            writeln!(out, "{{\"ok\":false,\"error\":\"cinit_loop_limit\"}}")?;
            return Ok(());
        }
    }

    for i in 0..L2_SIZE {
        if cinit_mask[i] != 0 {
            continue;
        }
        let addr = L2_BASE + i as u32;
        if allow_hi > allow_lo && addr >= allow_lo && addr < allow_hi {
            continue;
        }
        if work_l2[i] != stock_l2[i] {
            unexpected += 1;
        }
    }

    let ok = mismatches == 0 && unexpected == 0;
    writeln!(
        out,
        "{{\"ok\":{ok},\"records\":{records},\"bytes\":{total_bytes},\"mismatches\":{mismatches},\"unexpected_writes\":{unexpected}}}"
    )
}

#[allow(clippy::too_many_lines)]
fn process_commands<R: BufRead, W: Write, E: Write>(
    stock_l2: &[u8],
    input: R,
    out: &mut W,
    err: &mut E,
) -> Result<(), u8> {
    let mut base_l2 = stock_l2.to_vec();
    let mut bus = FlatL2Bus::new(stock_l2);
    let mut cpu = Box::new(C674xCpu::new(L2_BASE));
    cpu.attach_cache(C674xPktCache::new_boxed());
    reset_cpu(&mut cpu, &mut bus, &base_l2);
    let mut board: Option<Box<DspBoard>> = None;
    let mut board_jit: Option<C674xJit> = None;

    for line_res in input.lines() {
        let Ok(line) = line_res else {
            let _ = writeln!(err, "c674x_call: failed reading stdin");
            return Err(2);
        };
        let mut tokens = line.split_whitespace();
        let Some(tok0) = tokens.next() else {
            continue;
        };
        if tok0.starts_with('#') {
            continue;
        }

        match tok0 {
            "quit" => break,
            "reset" => reset_cpu(&mut cpu, &mut bus, &base_l2),
            "base_from_work" => base_l2.copy_from_slice(&bus.l2),
            "reg" => {
                let Some(slot) = parse_gpr_slot(tokens.next()) else {
                    let _ = writeln!(err, "c674x_call: invalid reg command");
                    return Err(2);
                };
                let Some(val) = parse_u32(tokens.next()) else {
                    let _ = writeln!(err, "c674x_call: invalid reg command");
                    return Err(2);
                };
                cpu.gpr[slot] = val;
            }
            "ctrl" => {
                let Some(idx) = parse_ctrl_idx(tokens.next()) else {
                    let _ = writeln!(err, "c674x_call: invalid ctrl command");
                    return Err(2);
                };
                let Some(val) = parse_u32(tokens.next()) else {
                    let _ = writeln!(err, "c674x_call: invalid ctrl command");
                    return Err(2);
                };
                cpu.ctrl[idx] = val;
            }
            "watch" => {
                let Some(addr) = parse_u32(tokens.next()) else {
                    let _ = writeln!(err, "c674x_call: invalid watch command");
                    return Err(2);
                };
                cpu.watch_pc = addr;
                cpu.watch_pc_hit = 0;
                cpu.watch_pc_cycle = -1;
            }
            "write16" => {
                let Some(addr) = parse_u32(tokens.next()) else {
                    let _ = writeln!(err, "c674x_call: invalid write16 command");
                    return Err(2);
                };
                let Some(val) = parse_u32(tokens.next()) else {
                    let _ = writeln!(err, "c674x_call: invalid write16 command");
                    return Err(2);
                };
                if val > u32::from(u16::MAX) || addr < L2_BASE || (addr - L2_BASE) > L2_SIZE_U32 - 2
                {
                    let _ = writeln!(err, "c674x_call: invalid write16 command");
                    return Err(2);
                }
                wr_le16(&mut bus.l2, (addr - L2_BASE) as usize, val as u16);
                cpu.cache_invalidate();
            }
            "read16" => {
                let Some(addr) = parse_u32(tokens.next()) else {
                    let _ = writeln!(err, "c674x_call: invalid read16 command");
                    return Err(2);
                };
                if addr < L2_BASE || (addr - L2_BASE) > L2_SIZE_U32 - 2 {
                    let _ = writeln!(err, "c674x_call: invalid read16 command");
                    return Err(2);
                }
                let val = rd_le16(&bus.l2, (addr - L2_BASE) as usize);
                if writeln!(out, "{{\"addr\":\"0x{addr:08x}\",\"val\":\"0x{val:04x}\"}}").is_err()
                    || out.flush().is_err()
                {
                    return Err(2);
                }
            }
            "read_reg" => {
                let Some(rname) = tokens.next() else {
                    let _ = writeln!(err, "c674x_call: invalid read_reg command");
                    return Err(2);
                };
                let Some(slot) = parse_gpr_slot(Some(rname)) else {
                    let _ = writeln!(err, "c674x_call: invalid read_reg command");
                    return Err(2);
                };
                let val = cpu.gpr[slot];
                if writeln!(out, "{{\"reg\":\"{rname}\",\"val\":\"0x{val:08x}\"}}").is_err()
                    || out.flush().is_err()
                {
                    return Err(2);
                }
            }
            "write32" => {
                let Some(addr) = parse_u32(tokens.next()) else {
                    let _ = writeln!(err, "c674x_call: invalid write32 command");
                    return Err(2);
                };
                let Some(val) = parse_u32(tokens.next()) else {
                    let _ = writeln!(err, "c674x_call: invalid write32 command");
                    return Err(2);
                };
                if addr < L2_BASE || (addr - L2_BASE) > L2_SIZE_U32 - 4 {
                    let _ = writeln!(err, "c674x_call: invalid write32 command");
                    return Err(2);
                }
                wr_le32(&mut bus.l2, (addr - L2_BASE) as usize, val);
                cpu.cache_invalidate();
            }
            "read32" => {
                let Some(addr) = parse_u32(tokens.next()) else {
                    let _ = writeln!(err, "c674x_call: invalid read32 command");
                    return Err(2);
                };
                if addr < L2_BASE || (addr - L2_BASE) > L2_SIZE_U32 - 4 {
                    let _ = writeln!(err, "c674x_call: invalid read32 command");
                    return Err(2);
                }
                let val = rd_le32(&bus.l2, (addr - L2_BASE) as usize);
                if writeln!(out, "{{\"addr\":\"0x{addr:08x}\",\"val\":\"0x{val:08x}\"}}").is_err()
                    || out.flush().is_err()
                {
                    return Err(2);
                }
            }
            "verify_cinit" => {
                let Some(caddr) = parse_u32(tokens.next()) else {
                    let _ = writeln!(err, "c674x_call: invalid verify_cinit command");
                    return Err(2);
                };
                let lo_tok = tokens.next();
                let hi_tok = tokens.next();
                let (allow_lo, allow_hi) = if lo_tok.is_some() || hi_tok.is_some() {
                    let (Some(lo), Some(hi)) = (parse_u32(lo_tok), parse_u32(hi_tok)) else {
                        let _ = writeln!(err, "c674x_call: invalid verify_cinit allow range");
                        return Err(2);
                    };
                    (lo, hi)
                } else {
                    (0, 0)
                };
                if verify_cinit_cmd(stock_l2, &bus.l2, caddr, allow_lo, allow_hi, out).is_err()
                    || out.flush().is_err()
                {
                    return Err(2);
                }
            }
            "run" => {
                let (Some(entry), Some(stop_pc), Some(max_cycles)) = (
                    parse_u32(tokens.next()),
                    parse_u32(tokens.next()),
                    parse_u64(tokens.next()),
                ) else {
                    let _ = writeln!(err, "c674x_call: invalid run command");
                    return Err(2);
                };
                if max_cycles == 0 {
                    let _ = writeln!(err, "c674x_call: invalid run command");
                    return Err(2);
                }
                cpu.pc = entry;
                cpu.stop_on_breakpoint = u8::from(stop_pc != 0);
                cpu.breakpoint_pc = stop_pc;
                let st = cpu.run_cycles(&mut bus, cpu.cycle.saturating_add(max_cycles));
                let stopped = stop_pc != 0 && st == C674xStatus::Ok && cpu.pc == stop_pc;
                if stopped {
                    cpu.drain_pipeline(&mut bus);
                }
                if writeln!(
                    out,
                    "{{\"status\":{},\"stopped\":{},\"pc\":\"0x{:08x}\",\"cycles\":{},\"watch_hit\":{},\"watch_cycle\":{},\"a4\":\"0x{:08x}\",\"a5\":\"0x{:08x}\",\"b3\":\"0x{:08x}\",\"b4\":\"0x{:08x}\",\"b5\":\"0x{:08x}\",\"b14\":\"0x{:08x}\",\"b15\":\"0x{:08x}\",\"fmcr\":\"0x{:08x}\",\"fadcr\":\"0x{:08x}\",\"faucr\":\"0x{:08x}\",\"fault_pc\":\"0x{:08x}\",\"fault_opcode\":\"0x{:08x}\"}}",
                    st as u8,
                    stopped,
                    cpu.pc,
                    cpu.cycle,
                    cpu.watch_pc_hit != 0,
                    cpu.watch_pc_cycle,
                    cpu.gpr[usize::from(reg_a(4))],
                    cpu.gpr[usize::from(reg_a(5))],
                    cpu.gpr[usize::from(reg_b(3))],
                    cpu.gpr[usize::from(reg_b(4))],
                    cpu.gpr[usize::from(reg_b(5))],
                    cpu.gpr[usize::from(reg_b(14))],
                    cpu.gpr[usize::from(reg_b(15))],
                    cpu.ctrl[C674xCtrlReg::Fmcr.idx()],
                    cpu.ctrl[C674xCtrlReg::Fadcr.idx()],
                    cpu.ctrl[C674xCtrlReg::Faucr.idx()],
                    cpu.fault_pc,
                    cpu.fault_opcode,
                )
                .is_err()
                    || out.flush().is_err()
                {
                    return Err(2);
                }
            }
            "board_reset" => {
                let mut b = DspBoard::new_boxed();
                b.cpu.attach_cache(C674xPktCache::new_boxed());
                b.load_l2(&base_l2);
                b.cpu.pc = DSP_ADDR_ENTRY;
                b.state.timer2_prescale = 100;
                board = Some(b);
                board_jit = None;
            }
            "board_rx_unmuted" => {
                let Some(b) = board.as_mut() else {
                    let _ = writeln!(
                        err,
                        "c674x_call: board_reset required before board_rx_unmuted"
                    );
                    return Err(2);
                };
                let Some(flag) = parse_u32(tokens.next()) else {
                    let _ = writeln!(err, "c674x_call: invalid board_rx_unmuted command");
                    return Err(2);
                };
                b.set_rx_unmuted(flag != 0);
            }
            "board_default_uart" => {
                let Some(b) = board.as_mut() else {
                    let _ = writeln!(
                        err,
                        "c674x_call: board_reset required before board_default_uart"
                    );
                    return Err(2);
                };
                b.add_default_uart_script();
                maybe_rearm_board_uart(b);
            }
            "board_uart_cmd" => {
                let Some(b) = board.as_mut() else {
                    let _ = writeln!(
                        err,
                        "c674x_call: board_reset required before board_uart_cmd"
                    );
                    return Err(2);
                };
                let (Some(label), Some(hex_str)) = (tokens.next(), tokens.next()) else {
                    let _ = writeln!(err, "c674x_call: invalid board_uart_cmd command");
                    return Err(2);
                };
                let Some(bytes) = parse_hex_bytes(hex_str) else {
                    let _ = writeln!(err, "c674x_call: invalid board_uart_cmd hex");
                    return Err(2);
                };
                let expected_reply = match tokens.next() {
                    Some(tok) => {
                        let Some(v) = parse_u32(Some(tok)) else {
                            let _ = writeln!(err, "c674x_call: invalid board_uart_cmd reply count");
                            return Err(2);
                        };
                        u8::try_from(v).unwrap_or(u8::MAX)
                    }
                    None => 1,
                };
                if !queue_board_uart_cmd(b, label, &bytes, expected_reply) {
                    let _ = writeln!(err, "c674x_call: board UART script queue full");
                    return Err(2);
                }
            }
            "board_run" => {
                let Some(b) = board.as_mut() else {
                    let _ = writeln!(err, "c674x_call: board_reset required before board_run");
                    return Err(2);
                };
                let (Some(min_int5), Some(max_cycles)) =
                    (parse_u64(tokens.next()), parse_u64(tokens.next()))
                else {
                    let _ = writeln!(err, "c674x_call: invalid board_run command");
                    return Err(2);
                };
                if max_cycles == 0 {
                    let _ = writeln!(err, "c674x_call: invalid board_run command");
                    return Err(2);
                }
                if let Some(prescale_tok) = tokens.next() {
                    let Some(prescale) = parse_u64(Some(prescale_tok)) else {
                        let _ = writeln!(err, "c674x_call: invalid board_run prescale");
                        return Err(2);
                    };
                    if prescale == 0 {
                        let _ = writeln!(err, "c674x_call: invalid board_run prescale");
                        return Err(2);
                    }
                    b.state.timer2_prescale = prescale;
                }
                b.state.target_min_int5 = i64::try_from(min_int5).unwrap_or(i64::MAX);
                b.state.max_cycles = max_cycles;
                if board_jit.is_none() && jit_supported() {
                    let opts = JitOptions {
                        entry_pc: b.cpu.pc,
                        verbose: false,
                    };
                    board_jit = C674xJit::attach_dsp_board(b, &opts);
                }
                let st = if let Some(jit) = board_jit.as_mut() {
                    b.run_with_aot(Some(jit))
                } else {
                    b.run()
                };
                if writeln!(
                    out,
                    "{{\"status\":{},\"total_cycles\":{},\"active_cycles\":{},\"idle_cycles\":{},\"megpd_sleep_cycles\":{},\"int5_frames\":{},\"audio_frame_overruns\":{},\"tx_audio_blocks\":{},\"tx_audio_checksum\":\"0x{:016x}\",\"emifa_writes\":{},\"emifa_sbl_faults\":{}}}",
                    st as u8,
                    b.cpu.cycle,
                    b.cpu.active_cycles,
                    b.cpu.idle_cycles,
                    b.state.megpd_sleep_cycles,
                    b.state.int5_frames,
                    b.state.audio_frame_overruns,
                    b.state.tx_audio_blocks,
                    b.state.tx_audio_checksum,
                    b.state.emifa_writes,
                    b.state.emifa_sbl_faults,
                )
                .is_err()
                    || out.flush().is_err()
                {
                    return Err(2);
                }
            }
            "board_read16" => {
                let Some(b) = board.as_ref() else {
                    let _ = writeln!(err, "c674x_call: board_reset required before board_read16");
                    return Err(2);
                };
                let Some(addr) = parse_u32(tokens.next()) else {
                    let _ = writeln!(err, "c674x_call: invalid board_read16 command");
                    return Err(2);
                };
                if addr < L2_BASE || (addr - L2_BASE) > L2_SIZE_U32 - 2 {
                    let _ = writeln!(err, "c674x_call: invalid board_read16 command");
                    return Err(2);
                }
                let val = rd_le16(b.l2_ram(), (addr - L2_BASE) as usize);
                if writeln!(out, "{{\"addr\":\"0x{addr:08x}\",\"val\":\"0x{val:04x}\"}}").is_err()
                    || out.flush().is_err()
                {
                    return Err(2);
                }
            }
            "board_read32" => {
                let Some(b) = board.as_ref() else {
                    let _ = writeln!(err, "c674x_call: board_reset required before board_read32");
                    return Err(2);
                };
                let Some(addr) = parse_u32(tokens.next()) else {
                    let _ = writeln!(err, "c674x_call: invalid board_read32 command");
                    return Err(2);
                };
                if addr < L2_BASE || (addr - L2_BASE) > L2_SIZE_U32 - 4 {
                    let _ = writeln!(err, "c674x_call: invalid board_read32 command");
                    return Err(2);
                }
                let val = rd_le32(b.l2_ram(), (addr - L2_BASE) as usize);
                if writeln!(out, "{{\"addr\":\"0x{addr:08x}\",\"val\":\"0x{val:08x}\"}}").is_err()
                    || out.flush().is_err()
                {
                    return Err(2);
                }
            }
            _ => {
                let _ = writeln!(err, "c674x_call: unknown command '{tok0}'");
                return Err(2);
            }
        }
    }

    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() != 2 {
        eprintln!("Usage: c674x_call <l2_256k_bin>");
        return ExitCode::from(2);
    }

    let stock_l2 = match fs::read(&args[1]) {
        Ok(data) => data,
        Err(err) => {
            eprintln!("c674x_call: failed to open '{}': {err}", args[1]);
            return ExitCode::from(2);
        }
    };
    if stock_l2.len() < L2_SIZE {
        eprintln!("c674x_call: expected {L2_SIZE}-byte L2 image");
        return ExitCode::from(2);
    }
    if stock_l2.len() > L2_SIZE {
        eprintln!("c674x_call: image larger than {L2_SIZE} bytes");
        return ExitCode::from(2);
    }

    let stdin = io::stdin();
    let stdout = io::stdout();
    let stderr = io::stderr();
    let mut out = io::BufWriter::new(stdout.lock());
    let mut err = stderr.lock();
    let res = process_commands(&stock_l2, stdin.lock(), &mut out, &mut err);
    let _ = out.flush();
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(code) => ExitCode::from(code),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn enc_add_imm_l1(scst5: i32, src2: u32, dst: u32) -> u32 {
        ((dst & 31) << 23) | ((src2 & 31) << 18) | (((scst5 as u32) & 31) << 13) | 0x0058
    }

    fn enc_b_reg_s2(src2: u32) -> u32 {
        ((src2 & 31) << 18) | 0x0362
    }

    fn enc_nop(count: u32) -> u32 {
        ((count - 1) & 0xf) << 13
    }

    #[test]
    fn runs_synthetic_routine_and_stops_at_sentinel() {
        let mut l2 = vec![0u8; L2_SIZE];
        let entry = L2_BASE + 0x1000;
        wr_le32(&mut l2, 0x1000, enc_add_imm_l1(7, 4, 4));
        wr_le32(&mut l2, 0x1004, enc_b_reg_s2(3));
        wr_le32(&mut l2, 0x1008, enc_nop(5));

        let cmds = format!(
            "reset\nreg A4 0x00000023\nrun 0x{entry:x} 0x{DEFAULT_RET_SENTINEL:x} 100\nquit\n"
        );
        let mut out = Vec::new();
        let mut err = Vec::new();
        process_commands(&l2, cmds.as_bytes(), &mut out, &mut err).expect("ok");
        assert_eq!(err, b"");
        let line = String::from_utf8(out).expect("utf8");
        assert!(line.contains("\"status\":0"));
        assert!(line.contains("\"stopped\":true"));
        assert!(line.contains(&format!("\"pc\":\"0x{DEFAULT_RET_SENTINEL:08x}\"")));
        assert!(line.contains("\"a4\":\"0x0000002a\""));
    }

    #[test]
    fn verifies_cinit_records_and_detects_mismatches_and_stray_writes() {
        let mut l2 = vec![0u8; L2_SIZE];
        let cinit = L2_BASE + 0x2000;
        let dst1 = L2_BASE + 0x3000;
        let dst2 = L2_BASE + 0x3010;
        wr_le32(&mut l2, 0x2000, 4);
        wr_le32(&mut l2, 0x2004, dst1);
        wr_le32(&mut l2, 0x2008, 0xaabb_ccdd);
        wr_le32(&mut l2, 0x2010, 4);
        wr_le32(&mut l2, 0x2014, dst2);
        wr_le32(&mut l2, 0x2018, 0x1122_3344);
        wr_le32(&mut l2, 0x2020, 0);

        let stray = L2_BASE + 0x3100;
        let cmds = format!(
            "reset\nverify_cinit 0x{cinit:x}\nwrite32 0x{dst1:x} 0xaabbccdd\nwrite32 0x{dst2:x} 0x11223344\nverify_cinit 0x{cinit:x}\nwrite32 0x{stray:x} 0xdeadbeef\nverify_cinit 0x{cinit:x}\nread32 0x{stray:x}\n"
        );
        let mut out = Vec::new();
        let mut err = Vec::new();
        process_commands(&l2, cmds.as_bytes(), &mut out, &mut err).expect("ok");
        assert_eq!(err, b"");
        let text = String::from_utf8(out).expect("utf8");
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 4);
        assert_eq!(
            lines[0],
            "{\"ok\":false,\"records\":2,\"bytes\":8,\"mismatches\":8,\"unexpected_writes\":0}"
        );
        assert_eq!(
            lines[1],
            "{\"ok\":true,\"records\":2,\"bytes\":8,\"mismatches\":0,\"unexpected_writes\":0}"
        );
        assert_eq!(
            lines[2],
            "{\"ok\":false,\"records\":2,\"bytes\":8,\"mismatches\":0,\"unexpected_writes\":4}"
        );
        assert_eq!(
            lines[3],
            format!("{{\"addr\":\"0x{stray:08x}\",\"val\":\"0xdeadbeef\"}}")
        );
    }

    #[test]
    fn rejects_invalid_commands_with_exit_code_2() {
        let l2 = vec![0u8; L2_SIZE];
        for bad in [
            "bogus\n",
            "reg C0 1\n",
            "ctrl NOPE 1\n",
            "write16 0x11800000 0x10000\n",
            "read16 0x1183ffff\n",
            "read_reg C0\n",
            "write32 0x0 1\n",
            "read32 0x1183fffe\n",
            "run 0x11800000 0 0\n",
            "board_run 1 100\n",
        ] {
            let mut out = Vec::new();
            let mut err = Vec::new();
            assert_eq!(
                process_commands(&l2, bad.as_bytes(), &mut out, &mut err),
                Err(2)
            );
            assert_ne!(err, b"");
        }
    }

    #[test]
    fn supports_16bit_mem_reg_read_and_dsp_board_probe_commands() {
        let mut l2 = vec![0u8; L2_SIZE];
        let entry_off = (DSP_ADDR_ENTRY - L2_BASE) as usize;
        // BNOP.S1 0, 5 (self-loop) at DSP_ADDR_ENTRY so board_run advances cleanly to max_cycles.
        wr_le32(&mut l2, entry_off, (5u32 << 13) | 0x0120);
        wr_le16(&mut l2, 0x2000, 0x1234);
        wr_le32(&mut l2, 0x2004, 0x89ab_cdef);

        let a16 = L2_BASE + 0x2000;
        let a32 = L2_BASE + 0x2004;
        let cmds = format!(
            "reset\nreg A10 0xdeadbeef\nread_reg A10\nwrite16 0x{a16:x} 0x5678\nread16 0x{a16:x}\n\
             board_reset\nboard_rx_unmuted 1\nboard_default_uart\nboard_uart_cmd dnr_on 450500 1\n\
             board_run 100 500 100\nboard_read16 0x{a16:x}\nboard_read32 0x{a32:x}\nquit\n"
        );
        let mut out = Vec::new();
        let mut err = Vec::new();
        process_commands(&l2, cmds.as_bytes(), &mut out, &mut err).expect("ok");
        assert_eq!(err, b"");
        let text = String::from_utf8(out).expect("utf8");
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 5);
        assert_eq!(lines[0], "{\"reg\":\"A10\",\"val\":\"0xdeadbeef\"}");
        assert_eq!(
            lines[1],
            format!("{{\"addr\":\"0x{a16:08x}\",\"val\":\"0x5678\"}}")
        );
        assert!(lines[2].contains("\"status\":0"));
        assert!(lines[2].contains("\"total_cycles\":500"));
        assert!(lines[2].contains("\"emifa_writes\":0"));
        assert_eq!(
            lines[3],
            format!("{{\"addr\":\"0x{a16:08x}\",\"val\":\"0x1234\"}}")
        );
        assert_eq!(
            lines[4],
            format!("{{\"addr\":\"0x{a32:08x}\",\"val\":\"0x89abcdef\"}}")
        );
    }

    #[test]
    fn board_uart_cmd_preserves_startup_gate_and_rearms_after_drain() {
        let mut b = DspBoard::new_boxed();
        assert!(queue_board_uart_cmd(
            &mut b,
            "preboot",
            &[0x45, 0x05, 0x00],
            1
        ));
        assert_eq!(b.state.next_uart_cmd_inject_cycle, u64::MAX);

        // Simulate initial script having already run and drained.
        b.cpu.cycle = 50_000;
        b.state.next_uart_cmd = 1;
        b.state.active_uart_cmd = -1;
        b.state.next_uart_cmd_inject_cycle = u64::MAX;

        assert!(queue_board_uart_cmd(
            &mut b,
            "dnr_on",
            &[0x45, 0x05, 0x00],
            1
        ));
        assert_eq!(b.state.next_uart_cmd_inject_cycle, 51_000);

        // Appending a second post-drain command preserves the already-armed cycle.
        b.cpu.cycle = 50_500;
        assert!(queue_board_uart_cmd(
            &mut b,
            "dnr_off",
            &[0x45, 0x00, 0x00],
            1
        ));
        assert_eq!(b.state.next_uart_cmd_inject_cycle, 51_000);

        // Appending the default script after drain also rearms injection.
        b.cpu.cycle = 80_000;
        b.state.next_uart_cmd = b.state.uart_cmd_count;
        b.state.active_uart_cmd = -1;
        b.state.next_uart_cmd_inject_cycle = u64::MAX;
        b.add_default_uart_script();
        maybe_rearm_board_uart(&mut b);
        assert_eq!(b.state.next_uart_cmd_inject_cycle, 81_000);
    }
}
