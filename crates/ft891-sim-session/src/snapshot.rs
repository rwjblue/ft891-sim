//! Deterministic, fixed-size little-endian binary snapshot/restore for dual-MCU [`Board`] state.
//!
//! Keeps `MAIN` flash, `PANEL` flash, and `MAIN` RAM at known compile-time byte offsets so
//! observed checkpoint snapshot/restore can verify flash equality, snapshot provenance, and
//! immediate in-place `MAIN` RAM edits deterministically.

use ft891_sim_core::board::{
    Atas, Board, CAT_FIFO_SIZE, FC50_FIFO_SIZE, FC50_MEM_SLOTS, FLASH_SIZE, Fc50, IO_EXT_SIZE,
    IO_SIZE, McuState, RAM_SIZE, SCI_FIFO_SIZE, Sci, Wdt,
};
use ft891_sim_core::dsp_mock::{
    DSP_DVS_CHANNELS, DSP_LOG_SIZE, DSP_TX_QUEUE_SIZE, DspCmdEntry, DspMock, DspMockRawState,
    DspState, DvsMode,
};
use ft891_sim_core::fram::{FRAM_SIZE, Fram, FramRawState, FramState};
use ft891_sim_core::h8sx::{H8sxCpu, H8sxStatus};

const MAGIC: [u8; 8] = *b"FT891SN4";

/// Error returned when decoding a malformed or incompatible board snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapshotError;

impl core::fmt::Display for SnapshotError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("invalid FT-891 board snapshot")
    }
}

impl std::error::Error for SnapshotError {}

/// Byte offset of the 384 KiB `MAIN` flash image inside a serialized board snapshot.
pub const MAIN_FLASH_OFFSET: usize = MAGIC.len();
/// Byte offset of the 384 KiB `PANEL` flash image inside a serialized board snapshot.
pub const PANEL_FLASH_OFFSET: usize = MAIN_FLASH_OFFSET + FLASH_SIZE;
/// Byte offset of the 40 KiB `MAIN` RAM bank inside a serialized board snapshot.
pub const MAIN_RAM_OFFSET: usize = PANEL_FLASH_OFFSET + FLASH_SIZE;
/// Byte offset of the 4 KiB `MAIN` extended I/O bank immediately following `MAIN` RAM.
pub const MAIN_IO_EXT_OFFSET: usize = MAIN_RAM_OFFSET + RAM_SIZE;
/// Byte offset of the 4 KiB `MAIN` I/O bank immediately following `MAIN` extended I/O.
pub const MAIN_IO_OFFSET: usize = MAIN_IO_EXT_OFFSET + IO_EXT_SIZE;

const WDT_SIZE: usize = 1 + 1 + 1 + 4 + 4 + 4 + 4 + 8 + 4 + 4 + 4 + 4 + 4; // 47
const MCU_SCALARS_SIZE: usize = WDT_SIZE + 4 + 1 + 1; // 53
const CPU_SIZE: usize =
    (8 * 4) + 4 + 4 + 4 + 4 + 4 + 1 + 1 + 1 + 1 + 1 + 1 + 4 + 2 + 8 + 8 + 4 + 1 + 2 + 8 + 8; // 103
const FRAM_RAW_SIZE: usize =
    1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 2 + 4 + 4 + 4 + 4 + 4 + 8 + 8 + 2 + 2 + 1 + 1 + 1 + 1; // 54
const DSP_STATE_SIZE: usize =
    8 + (3 * 2) + (7 * 2) + (13 * 2) + (9 * 2) + (8 * 2) + (128 * 2) + 1 + 1 + 2 + 4 + 4; // 356
const DSP_RAW_SIZE: usize = 3
    + 1
    + DSP_TX_QUEUE_SIZE
    + 1
    + 1
    + 1
    + (DSP_LOG_SIZE * 5)
    + 4
    + 4
    + 1
    + 1
    + 1
    + 1
    + 2
    + 4
    + 1
    + 1
    + 1
    + 1
    + 1
    + 1
    + 1
    + (DSP_DVS_CHANNELS * 4)
    + 4
    + 4
    + 4
    + 4
    + 4; // 456
const FC50_SIZE: usize = 1
    + 1
    + 1
    + 1
    + 3
    + 1
    + 1
    + 1
    + 1
    + 1
    + 1
    + 1
    + 1
    + 1
    + 4
    + 4
    + 4
    + 4
    + 4
    + 2
    + (FC50_MEM_SLOTS * 2)
    + FC50_FIFO_SIZE
    + 2
    + 2
    + 2; // 140
const ATAS_SIZE: usize = 1 + 1 + 1 + 1 + 1 + 4 + 4 + 4 + 4 + 4; // 25
const SCI_SIZE: usize = 4
    + 1
    + 1
    + 1
    + 1
    + 2
    + 7
    + 1
    + 1
    + 1
    + SCI_FIFO_SIZE
    + 2
    + 2
    + 2
    + SCI_FIFO_SIZE
    + 2
    + 2
    + 2
    + 4
    + 4
    + 1
    + 8
    + 8; // 1081
const BOARD_TAIL_SIZE: usize =
    CAT_FIFO_SIZE + 2 + 2 + 2 + 4 + 6 + (3 * 2) + 8 + 1 + 8 + 4 + 4 + 4 + 4 + 3; // 570

/// Exact serialized byte length returned by `ft891_sim_state_size`.
pub const STATE_SIZE: usize = MAIN_RAM_OFFSET
    + RAM_SIZE // main_mcu.ram
    + IO_EXT_SIZE // main_mcu.io_ext
    + IO_SIZE // main_mcu.io
    + RAM_SIZE // panel_mcu.ram
    + IO_EXT_SIZE // panel_mcu.io_ext
    + IO_SIZE // panel_mcu.io
    + MCU_SCALARS_SIZE * 2
    + CPU_SIZE * 2
    + FRAM_SIZE
    + FRAM_RAW_SIZE
    + DSP_STATE_SIZE
    + DSP_RAW_SIZE
    + FC50_SIZE
    + ATAS_SIZE
    + SCI_SIZE * 5
    + BOARD_TAIL_SIZE;

struct Writer<'a> {
    buf: &'a mut [u8],
    pos: usize,
}

impl<'a> Writer<'a> {
    const fn new(buf: &'a mut [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn write_bytes(&mut self, src: &[u8]) {
        let end = self.pos + src.len();
        self.buf[self.pos..end].copy_from_slice(src);
        self.pos = end;
    }

    fn write_u8(&mut self, v: u8) {
        self.buf[self.pos] = v;
        self.pos += 1;
    }

    fn write_bool(&mut self, v: bool) {
        self.write_u8(u8::from(v));
    }

    fn write_u16(&mut self, v: u16) {
        self.write_bytes(&v.to_le_bytes());
    }

    fn write_u32(&mut self, v: u32) {
        self.write_bytes(&v.to_le_bytes());
    }

    fn write_i32(&mut self, v: i32) {
        self.write_bytes(&v.to_le_bytes());
    }

    fn write_u64(&mut self, v: u64) {
        self.write_bytes(&v.to_le_bytes());
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn read_bytes(&mut self, dst: &mut [u8]) -> Result<(), ()> {
        let end = self.pos.checked_add(dst.len()).ok_or(())?;
        if end > self.buf.len() {
            return Err(());
        }
        dst.copy_from_slice(&self.buf[self.pos..end]);
        self.pos = end;
        Ok(())
    }

    fn read_u8(&mut self) -> Result<u8, ()> {
        if self.pos >= self.buf.len() {
            return Err(());
        }
        let v = self.buf[self.pos];
        self.pos += 1;
        Ok(v)
    }

    fn read_bool(&mut self) -> Result<bool, ()> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(()),
        }
    }

    fn read_u16(&mut self) -> Result<u16, ()> {
        let mut b = [0u8; 2];
        self.read_bytes(&mut b)?;
        Ok(u16::from_le_bytes(b))
    }

    fn read_u32(&mut self) -> Result<u32, ()> {
        let mut b = [0u8; 4];
        self.read_bytes(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    fn read_i32(&mut self) -> Result<i32, ()> {
        let mut b = [0u8; 4];
        self.read_bytes(&mut b)?;
        Ok(i32::from_le_bytes(b))
    }

    fn read_u64(&mut self) -> Result<u64, ()> {
        let mut b = [0u8; 8];
        self.read_bytes(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }
}

fn write_wdt(w: &mut Writer<'_>, wdt: &Wdt) {
    w.write_u8(wdt.tcsr);
    w.write_u8(wdt.tcnt);
    w.write_u8(wdt.rstcsr);
    w.write_u32(wdt.kick_count);
    w.write_u32(wdt.ms_since_kick);
    w.write_u32(wdt.max_gap_ms);
    w.write_u32(wdt.overflow_count);
    w.write_u64(wdt.slice_start);
    w.write_u32(wdt.slice_insns);
    w.write_u32(wdt.slice_units);
    w.write_u32(wdt.charged);
    w.write_u32(wdt.phase);
    w.write_u32(wdt.timeout_ms);
}

fn read_wdt(r: &mut Reader<'_>) -> Result<Wdt, ()> {
    Ok(Wdt {
        tcsr: r.read_u8()?,
        tcnt: r.read_u8()?,
        rstcsr: r.read_u8()?,
        kick_count: r.read_u32()?,
        ms_since_kick: r.read_u32()?,
        max_gap_ms: r.read_u32()?,
        overflow_count: r.read_u32()?,
        slice_start: r.read_u64()?,
        slice_insns: r.read_u32()?,
        slice_units: r.read_u32()?,
        charged: r.read_u32()?,
        phase: r.read_u32()?,
        timeout_ms: r.read_u32()?,
    })
}

fn write_mcu_scalars(w: &mut Writer<'_>, mcu: &McuState) {
    write_wdt(w, &mcu.wdt);
    w.write_u32(mcu.invalid_writes);
    w.write_bool(mcu.is_panel);
    w.write_u8(mcu.tpu_phase);
}

fn read_mcu_scalars(r: &mut Reader<'_>, mcu: &mut McuState) -> Result<(), ()> {
    mcu.wdt = read_wdt(r)?;
    mcu.invalid_writes = r.read_u32()?;
    mcu.is_panel = r.read_bool()?;
    mcu.tpu_phase = r.read_u8()?;
    Ok(())
}

fn write_cpu(w: &mut Writer<'_>, cpu: &H8sxCpu) {
    for &reg in &cpu.er {
        w.write_u32(reg);
    }
    w.write_u32(cpu.pc);
    w.write_u32(cpu.vbr);
    w.write_u32(cpu.sbr);
    w.write_u32(cpu.mach);
    w.write_u32(cpu.macl);
    w.write_u8(cpu.ccr);
    w.write_u8(cpu.exr);
    w.write_u8(cpu.intm);
    w.write_bool(cpu.sleeping);
    w.write_u8(cpu.status as u8);
    w.write_u8(cpu.last_trapa);
    w.write_u32(cpu.fault_pc);
    w.write_u16(cpu.fault_word);
    w.write_u64(cpu.cycles);
    w.write_u64(cpu.insns);
    w.write_u32(cpu.exec_pc);
    w.write_bool(cpu.in_delay_slot);
    w.write_u16(cpu.irq_depth);
    w.write_u64(cpu.fg_insns);
    w.write_u64(cpu.irq_insns);
}

const fn h8sx_status_from_u8(v: u8) -> Option<H8sxStatus> {
    match v {
        0 => Some(H8sxStatus::Ok),
        1 => Some(H8sxStatus::Sleep),
        2 => Some(H8sxStatus::Trapa),
        3 => Some(H8sxStatus::FaultUnimpl),
        4 => Some(H8sxStatus::FaultBus),
        5 => Some(H8sxStatus::FaultWdt),
        _ => None,
    }
}

#[allow(clippy::similar_names)]
fn read_cpu(r: &mut Reader<'_>) -> Result<H8sxCpu, ()> {
    let mut er = [0u32; 8];
    for slot in &mut er {
        *slot = r.read_u32()?;
    }
    let pc = r.read_u32()?;
    let vbr = r.read_u32()?;
    let sbr = r.read_u32()?;
    let mach = r.read_u32()?;
    let macl = r.read_u32()?;
    let ccr = r.read_u8()?;
    let exr = r.read_u8()?;
    let intm = r.read_u8()?;
    let sleeping = r.read_bool()?;
    let status = h8sx_status_from_u8(r.read_u8()?).ok_or(())?;
    let last_trapa = r.read_u8()?;
    let fault_pc = r.read_u32()?;
    let fault_word = r.read_u16()?;
    let cycles = r.read_u64()?;
    let insns = r.read_u64()?;
    let exec_pc = r.read_u32()?;
    let in_delay_slot = r.read_bool()?;
    let irq_depth = r.read_u16()?;
    let fg_insns = r.read_u64()?;
    let irq_insns = r.read_u64()?;
    Ok(H8sxCpu {
        er,
        pc,
        vbr,
        sbr,
        mach,
        macl,
        ccr,
        exr,
        intm,
        sleeping,
        status,
        last_trapa,
        fault_pc,
        fault_word,
        cycles,
        insns,
        exec_pc,
        in_delay_slot,
        irq_depth,
        fg_insns,
        irq_insns,
    })
}

fn write_fram(w: &mut Writer<'_>, fram: &Fram) {
    w.write_bytes(fram.data());
    let raw = fram.raw_state();
    w.write_u8(raw.status_reg);
    w.write_u8(raw.state.as_u8());
    w.write_bool(raw.prev_cs);
    w.write_bool(raw.prev_sck);
    w.write_u8(raw.miso);
    w.write_u8(raw.shift_in);
    w.write_u8(raw.shift_out);
    w.write_u8(raw.bit_cnt);
    w.write_u16(raw.addr);
    w.write_u32(raw.read_count);
    w.write_u32(raw.write_count);
    w.write_u32(raw.obs_tx_id);
    w.write_u32(raw.obs_init_pc);
    w.write_u32(raw.obs_pc);
    w.write_u64(raw.obs_insn);
    w.write_u64(raw.obs_fg_insn);
    w.write_u16(raw.obs_init_irq_depth);
    w.write_u16(raw.obs_irq_depth);
    w.write_bool(raw.obs_tx_active);
    w.write_u8(raw.obs_tx_cmd);
    w.write_bool(raw.obs_tx_data_seen);
    w.write_bool(raw.obs_tx_ambiguous);
}

fn read_fram(r: &mut Reader<'_>, fram: &mut Fram) -> Result<(), ()> {
    r.read_bytes(fram.data_mut())?;
    let status_reg = r.read_u8()?;
    let state = FramState::from_u8(r.read_u8()?).ok_or(())?;
    let prev_cs = r.read_bool()?;
    let prev_sck = r.read_bool()?;
    let miso = r.read_u8()?;
    let shift_in = r.read_u8()?;
    let shift_out = r.read_u8()?;
    let bit_cnt = r.read_u8()?;
    if bit_cnt > 8 {
        return Err(());
    }
    let addr = r.read_u16()?;
    let read_count = r.read_u32()?;
    let write_count = r.read_u32()?;
    let obs_tx_id = r.read_u32()?;
    let obs_init_pc = r.read_u32()?;
    let obs_pc = r.read_u32()?;
    let obs_insn = r.read_u64()?;
    let obs_fg_insn = r.read_u64()?;
    let obs_init_irq_depth = r.read_u16()?;
    let obs_irq_depth = r.read_u16()?;
    let obs_tx_active = r.read_bool()?;
    let obs_tx_cmd = r.read_u8()?;
    let obs_tx_data_seen = r.read_bool()?;
    let obs_tx_ambiguous = r.read_bool()?;
    fram.set_raw_state(FramRawState {
        status_reg,
        state,
        prev_cs,
        prev_sck,
        miso,
        shift_in,
        shift_out,
        bit_cnt,
        addr,
        read_count,
        write_count,
        obs_tx_id,
        obs_init_pc,
        obs_pc,
        obs_insn,
        obs_fg_insn,
        obs_init_irq_depth,
        obs_irq_depth,
        obs_tx_active,
        obs_tx_cmd,
        obs_tx_data_seen,
        obs_tx_ambiguous,
    });
    Ok(())
}

fn write_dsp_state(w: &mut Writer<'_>, s: &DspState) {
    w.write_u8(s.version_major);
    w.write_u8(s.version_minor);
    w.write_bool(s.link_ready);
    w.write_u8(s.tx_active);
    w.write_u8(s.rx_mode);
    w.write_u8(s.tx_mode);
    w.write_u8(s.agc_enable);
    w.write_u8(s.agc_mode);
    w.write_u16(s.agc_delay);
    w.write_u16(s.agc_atten);
    w.write_u16(s.band_gain);
    for &wc in &s.width_code {
        w.write_u16(wc);
    }
    w.write_u16(s.manual_notch);
    w.write_u16(s.rx_if_shift);
    w.write_u16(s.tx_if_shift);
    w.write_u16(s.cw_pitch_10hz);
    w.write_u16(s.dnr_level);
    w.write_u16(s.auto_notch);
    w.write_u16(s.contour_freq);
    w.write_u16(s.contour_level);
    w.write_u16(s.contour_width);
    w.write_u16(s.tx_passband);
    w.write_u16(s.tx_proc_level);
    w.write_u16(s.cw_wave_shape);
    w.write_u16(s.tx_tone);
    for &eq in &s.tx_eq {
        w.write_u16(eq);
    }
    w.write_u16(s.rx_hcut_freq);
    w.write_u16(s.rx_hcut_slope);
    w.write_u16(s.rx_lcut_freq);
    w.write_u16(s.rx_lcut_slope);
    w.write_u16(s.apf);
    w.write_u16(s.scope_gain);
    w.write_u16(s.nb_cfg);
    w.write_u16(s.nb_level);
    for &reg in &s.regs {
        w.write_u16(reg);
    }
    w.write_u8(s.smeter_raw);
    w.write_u8(s.tx_comp_raw);
    w.write_u16(s.zerobeat_status);
    w.write_u32(s.cmd_count);
    w.write_u32(s.poll_count);
}

fn read_dsp_state(r: &mut Reader<'_>) -> Result<DspState, ()> {
    let version_major = r.read_u8()?;
    let version_minor = r.read_u8()?;
    let link_ready = r.read_bool()?;
    let tx_active = r.read_u8()?;
    let rx_mode = r.read_u8()?;
    let tx_mode = r.read_u8()?;
    let agc_enable = r.read_u8()?;
    let agc_mode = r.read_u8()?;
    let agc_delay = r.read_u16()?;
    let agc_atten = r.read_u16()?;
    let band_gain = r.read_u16()?;
    let mut width_code = [0u16; 7];
    for slot in &mut width_code {
        *slot = r.read_u16()?;
    }
    let manual_notch = r.read_u16()?;
    let rx_if_shift = r.read_u16()?;
    let tx_if_shift = r.read_u16()?;
    let cw_pitch_10hz = r.read_u16()?;
    let dnr_level = r.read_u16()?;
    let auto_notch = r.read_u16()?;
    let contour_freq = r.read_u16()?;
    let contour_level = r.read_u16()?;
    let contour_width = r.read_u16()?;
    let tx_passband = r.read_u16()?;
    let tx_proc_level = r.read_u16()?;
    let cw_wave_shape = r.read_u16()?;
    let tx_tone = r.read_u16()?;
    let mut tx_eq = [0u16; 9];
    for slot in &mut tx_eq {
        *slot = r.read_u16()?;
    }
    let rx_hcut_freq = r.read_u16()?;
    let rx_hcut_slope = r.read_u16()?;
    let rx_lcut_freq = r.read_u16()?;
    let rx_lcut_slope = r.read_u16()?;
    let apf = r.read_u16()?;
    let scope_gain = r.read_u16()?;
    let nb_cfg = r.read_u16()?;
    let nb_level = r.read_u16()?;
    let mut regs = [0u16; 128];
    for slot in &mut regs {
        *slot = r.read_u16()?;
    }
    let smeter_raw = r.read_u8()?;
    let tx_comp_raw = r.read_u8()?;
    let zerobeat_status = r.read_u16()?;
    let cmd_count = r.read_u32()?;
    let poll_count = r.read_u32()?;
    Ok(DspState {
        version_major,
        version_minor,
        link_ready,
        tx_active,
        rx_mode,
        tx_mode,
        agc_enable,
        agc_mode,
        agc_delay,
        agc_atten,
        band_gain,
        width_code,
        manual_notch,
        rx_if_shift,
        tx_if_shift,
        cw_pitch_10hz,
        dnr_level,
        auto_notch,
        contour_freq,
        contour_level,
        contour_width,
        tx_passband,
        tx_proc_level,
        cw_wave_shape,
        tx_tone,
        tx_eq,
        rx_hcut_freq,
        rx_hcut_slope,
        rx_lcut_freq,
        rx_lcut_slope,
        apf,
        scope_gain,
        nb_cfg,
        nb_level,
        regs,
        smeter_raw,
        tx_comp_raw,
        zerobeat_status,
        cmd_count,
        poll_count,
    })
}

fn write_dsp_mock(w: &mut Writer<'_>, dsp: &DspMock) {
    write_dsp_state(w, &dsp.state);
    let raw = dsp.raw_state();
    w.write_bytes(&raw.rx_buf);
    w.write_u8(raw.rx_pos);
    w.write_bytes(&raw.tx_q);
    w.write_u8(raw.tx_head);
    w.write_u8(raw.tx_tail);
    w.write_u8(raw.tx_count);
    for entry in &raw.log {
        w.write_u8(entry.op);
        w.write_u8(entry.lo);
        w.write_u8(entry.hi);
        w.write_u16(entry.arg);
    }
    w.write_u32(raw.log_head);
    w.write_u32(raw.log_total);
    w.write_u8(raw.width_seen);
    w.write_bool(raw.mode_seen);
    w.write_u8(raw.filter_mode);
    w.write_u8(raw.filter_op);
    w.write_u16(raw.filter_code);
    w.write_u32(raw.filter_rebuilds);
    w.write_u8(raw.dvs_empty_mask);
    w.write_bool(raw.dvs_active);
    w.write_u8(raw.dvs_mode.as_u8());
    w.write_u8(raw.dvs_active_ch);
    w.write_u8(raw.dvs_active_status);
    w.write_bool(raw.dvs_pending_valid);
    w.write_u8(raw.dvs_pending_status);
    for &dur in &raw.dvs_duration_ms {
        w.write_u32(dur);
    }
    w.write_u32(raw.dvs_erase_delay_ms);
    w.write_u32(raw.dvs_error_delay_ms);
    w.write_u32(raw.dvs_elapsed_ms);
    w.write_u32(raw.dvs_remaining_ms);
    w.write_u32(raw.dvs_event_seq);
}

#[allow(clippy::similar_names)]
fn read_dsp_mock(r: &mut Reader<'_>, dsp: &mut DspMock) -> Result<(), ()> {
    let state = read_dsp_state(r)?;
    let mut rx_buf = [0u8; 3];
    r.read_bytes(&mut rx_buf)?;
    let rx_pos = r.read_u8()?;
    let mut tx_q = [0u8; DSP_TX_QUEUE_SIZE];
    r.read_bytes(&mut tx_q)?;
    let tx_head = r.read_u8()?;
    let tx_tail = r.read_u8()?;
    let tx_count = r.read_u8()?;
    let mut log = [DspCmdEntry::default(); DSP_LOG_SIZE];
    for entry in &mut log {
        entry.op = r.read_u8()?;
        entry.lo = r.read_u8()?;
        entry.hi = r.read_u8()?;
        entry.arg = r.read_u16()?;
    }
    let log_head = r.read_u32()?;
    let log_total = r.read_u32()?;
    let width_seen = r.read_u8()?;
    let mode_seen = r.read_bool()?;
    let filter_mode = r.read_u8()?;
    let filter_op = r.read_u8()?;
    let filter_code = r.read_u16()?;
    let filter_rebuilds = r.read_u32()?;
    let dvs_empty_mask = r.read_u8()?;
    let dvs_active = r.read_bool()?;
    let dvs_mode = DvsMode::from_u8(r.read_u8()?).ok_or(())?;
    let dvs_active_ch = r.read_u8()?;
    let dvs_active_status = r.read_u8()?;
    let dvs_pending_valid = r.read_bool()?;
    let dvs_pending_status = r.read_u8()?;
    let mut dvs_duration_ms = [0u32; DSP_DVS_CHANNELS];
    for dur in &mut dvs_duration_ms {
        *dur = r.read_u32()?;
    }
    let dvs_erase_delay_ms = r.read_u32()?;
    let dvs_error_delay_ms = r.read_u32()?;
    let dvs_elapsed_ms = r.read_u32()?;
    let dvs_remaining_ms = r.read_u32()?;
    let dvs_event_seq = r.read_u32()?;

    if rx_pos >= 3
        || usize::from(tx_head) >= DSP_TX_QUEUE_SIZE
        || usize::from(tx_tail) >= DSP_TX_QUEUE_SIZE
        || usize::from(tx_count) > DSP_TX_QUEUE_SIZE
        || (log_head as usize) >= DSP_LOG_SIZE
    {
        return Err(());
    }

    dsp.state = state;
    dsp.set_raw_state(&DspMockRawState {
        rx_buf,
        rx_pos,
        tx_q,
        tx_head,
        tx_tail,
        tx_count,
        log,
        log_head,
        log_total,
        width_seen,
        mode_seen,
        filter_mode,
        filter_op,
        filter_code,
        filter_rebuilds,
        dvs_empty_mask,
        dvs_active,
        dvs_mode,
        dvs_active_ch,
        dvs_active_status,
        dvs_pending_valid,
        dvs_pending_status,
        dvs_duration_ms,
        dvs_erase_delay_ms,
        dvs_error_delay_ms,
        dvs_elapsed_ms,
        dvs_remaining_ms,
        dvs_event_seq,
    });
    Ok(())
}

fn write_fc50(w: &mut Writer<'_>, fc50: &Fc50) {
    w.write_bool(fc50.attached);
    w.write_bool(fc50.wait_active);
    w.write_u8(fc50.rx_len);
    w.write_u8(fc50.last_cmd);
    w.write_bytes(&fc50.rx_buf);
    w.write_bool(fc50.announced);
    w.write_bool(fc50.bypassed);
    w.write_bool(fc50.matched);
    w.write_bool(fc50.tuning);
    w.write_u8(fc50.antenna_swr10);
    w.write_u8(fc50.matched_swr10);
    w.write_u8(fc50.swr10);
    w.write_u8(fc50.mem_count);
    w.write_u8(fc50.mem_write_idx);
    w.write_u32(fc50.wait_ms);
    w.write_u32(fc50.tune_ms);
    w.write_u32(fc50.pending_done_ms);
    w.write_u32(fc50.cmd_count);
    w.write_u32(fc50.tune_count);
    w.write_u16(fc50.cur_freq_key);
    for &k in &fc50.mem_keys {
        w.write_u16(k);
    }
    w.write_bytes(&fc50.tx_fifo);
    w.write_u16(fc50.tx_head);
    w.write_u16(fc50.tx_tail);
    w.write_u16(fc50.tx_count);
}

fn read_fc50(r: &mut Reader<'_>) -> Result<Fc50, ()> {
    let attached = r.read_bool()?;
    let wait_active = r.read_bool()?;
    let rx_len = r.read_u8()?;
    let last_cmd = r.read_u8()?;
    let mut rx_buf = [0u8; 3];
    r.read_bytes(&mut rx_buf)?;
    let announced = r.read_bool()?;
    let bypassed = r.read_bool()?;
    let matched = r.read_bool()?;
    let tuning = r.read_bool()?;
    let antenna_swr10 = r.read_u8()?;
    let matched_swr10 = r.read_u8()?;
    let swr10 = r.read_u8()?;
    let mem_count = r.read_u8()?;
    let mem_write_idx = r.read_u8()?;
    let wait_ms = r.read_u32()?;
    let tune_ms = r.read_u32()?;
    let pending_done_ms = r.read_u32()?;
    let cmd_count = r.read_u32()?;
    let tune_count = r.read_u32()?;
    let cur_freq_key = r.read_u16()?;
    let mut mem_keys = [0u16; FC50_MEM_SLOTS];
    for slot in &mut mem_keys {
        *slot = r.read_u16()?;
    }
    let mut tx_fifo = [0u8; FC50_FIFO_SIZE];
    r.read_bytes(&mut tx_fifo)?;
    let tx_head = r.read_u16()?;
    let tx_tail = r.read_u16()?;
    let tx_count = r.read_u16()?;

    if rx_len > 3
        || usize::from(mem_count) > FC50_MEM_SLOTS
        || usize::from(mem_write_idx) >= FC50_MEM_SLOTS
        || usize::from(tx_head) >= FC50_FIFO_SIZE
        || usize::from(tx_tail) >= FC50_FIFO_SIZE
        || usize::from(tx_count) > FC50_FIFO_SIZE
    {
        return Err(());
    }

    Ok(Fc50 {
        attached,
        wait_active,
        rx_len,
        last_cmd,
        rx_buf,
        announced,
        bypassed,
        matched,
        tuning,
        antenna_swr10,
        matched_swr10,
        swr10,
        mem_count,
        mem_write_idx,
        wait_ms,
        tune_ms,
        pending_done_ms,
        cmd_count,
        tune_count,
        cur_freq_key,
        mem_keys,
        tx_fifo,
        tx_head,
        tx_tail,
        tx_count,
    })
}

fn write_atas(w: &mut Writer<'_>, atas: &Atas) {
    w.write_bool(atas.attached);
    w.write_u8(atas.motor_dir);
    w.write_bool(atas.overcurrent);
    w.write_u8(atas.min_swr10);
    w.write_u8(atas.swr10);
    w.write_i32(atas.pos_um);
    w.write_i32(atas.target_um);
    w.write_i32(atas.vel_nm_ms);
    w.write_u32(atas.coast_ms);
    w.write_u32(atas.move_ms);
}

fn read_atas(r: &mut Reader<'_>) -> Result<Atas, ()> {
    Ok(Atas {
        attached: r.read_bool()?,
        motor_dir: r.read_u8()?,
        overcurrent: r.read_bool()?,
        min_swr10: r.read_u8()?,
        swr10: r.read_u8()?,
        pos_um: r.read_i32()?,
        target_um: r.read_i32()?,
        vel_nm_ms: r.read_i32()?,
        coast_ms: r.read_u32()?,
        move_ms: r.read_u32()?,
    })
}

fn write_sci(w: &mut Writer<'_>, sci: &Sci) {
    w.write_u32(sci.base_addr);
    w.write_u8(sci.vec_eri);
    w.write_u8(sci.vec_rxi);
    w.write_u8(sci.vec_txi);
    w.write_u8(sci.ipr_shift);
    w.write_u16(sci.ipr_offset);
    w.write_u8(sci.smr);
    w.write_u8(sci.brr);
    w.write_u8(sci.scr);
    w.write_u8(sci.tdr);
    w.write_u8(sci.ssr);
    w.write_u8(sci.rdr);
    w.write_u8(sci.scmr);
    w.write_bool(sci.tdr_written);
    w.write_bool(sci.tx_busy);
    w.write_u8(sci.tx_shift);
    w.write_bytes(&sci.rx_fifo);
    w.write_u16(sci.rx_head);
    w.write_u16(sci.rx_tail);
    w.write_u16(sci.rx_count);
    w.write_bytes(&sci.tx_fifo);
    w.write_u16(sci.tx_head);
    w.write_u16(sci.tx_tail);
    w.write_u16(sci.tx_count);
    w.write_u32(sci.tx_total);
    w.write_u32(sci.rx_total);
    w.write_bool(sci.baud_accurate);
    w.write_u64(sci.rx_baud_acc);
    w.write_u64(sci.tx_baud_acc);
}

#[allow(clippy::similar_names)]
fn read_sci(r: &mut Reader<'_>) -> Result<Sci, ()> {
    let base_addr = r.read_u32()?;
    let vec_eri = r.read_u8()?;
    let vec_rxi = r.read_u8()?;
    let vec_txi = r.read_u8()?;
    let ipr_shift = r.read_u8()?;
    let ipr_offset = r.read_u16()?;
    let smr = r.read_u8()?;
    let brr = r.read_u8()?;
    let scr = r.read_u8()?;
    let tdr = r.read_u8()?;
    let ssr = r.read_u8()?;
    let rdr = r.read_u8()?;
    let scmr = r.read_u8()?;
    let tdr_written = r.read_bool()?;
    let tx_busy = r.read_bool()?;
    let tx_shift = r.read_u8()?;
    let mut rx_fifo = [0u8; SCI_FIFO_SIZE];
    r.read_bytes(&mut rx_fifo)?;
    let rx_head = r.read_u16()?;
    let rx_tail = r.read_u16()?;
    let rx_count = r.read_u16()?;
    let mut tx_fifo = [0u8; SCI_FIFO_SIZE];
    r.read_bytes(&mut tx_fifo)?;
    let tx_head = r.read_u16()?;
    let tx_tail = r.read_u16()?;
    let tx_count = r.read_u16()?;
    let tx_total = r.read_u32()?;
    let rx_total = r.read_u32()?;
    let baud_accurate = r.read_bool()?;
    let rx_baud_acc = r.read_u64()?;
    let tx_baud_acc = r.read_u64()?;

    if usize::from(rx_head) >= SCI_FIFO_SIZE
        || usize::from(rx_tail) >= SCI_FIFO_SIZE
        || usize::from(rx_count) > SCI_FIFO_SIZE
        || usize::from(tx_head) >= SCI_FIFO_SIZE
        || usize::from(tx_tail) >= SCI_FIFO_SIZE
        || usize::from(tx_count) > SCI_FIFO_SIZE
    {
        return Err(());
    }

    Ok(Sci {
        base_addr,
        vec_eri,
        vec_rxi,
        vec_txi,
        ipr_shift,
        ipr_offset,
        smr,
        brr,
        scr,
        tdr,
        ssr,
        rdr,
        scmr,
        tdr_written,
        tx_busy,
        tx_shift,
        rx_fifo,
        rx_head,
        rx_tail,
        rx_count,
        tx_fifo,
        tx_head,
        tx_tail,
        tx_count,
        tx_total,
        rx_total,
        baud_accurate,
        rx_baud_acc,
        tx_baud_acc,
    })
}

/// Serialize the complete dual-MCU [`Board`] state into `out` (which must be at least [`STATE_SIZE`] bytes).
///
/// Returns [`STATE_SIZE`] on success or `0` if `out` is too small.
pub fn encode_board(board: &Board, out: &mut [u8]) -> usize {
    if out.len() < STATE_SIZE {
        return 0;
    }
    let mut w = Writer::new(&mut out[..STATE_SIZE]);
    w.write_bytes(&MAGIC);
    debug_assert_eq!(w.pos, MAIN_FLASH_OFFSET);
    w.write_bytes(&board.main_mcu.flash[..]);
    debug_assert_eq!(w.pos, PANEL_FLASH_OFFSET);
    w.write_bytes(&board.panel_mcu.flash[..]);
    debug_assert_eq!(w.pos, MAIN_RAM_OFFSET);
    w.write_bytes(&board.main_mcu.ram[..]);
    debug_assert_eq!(w.pos, MAIN_IO_EXT_OFFSET);
    w.write_bytes(&board.main_mcu.io_ext[..]);
    debug_assert_eq!(w.pos, MAIN_IO_OFFSET);
    w.write_bytes(&board.main_mcu.io[..]);
    w.write_bytes(&board.panel_mcu.ram[..]);
    w.write_bytes(&board.panel_mcu.io_ext[..]);
    w.write_bytes(&board.panel_mcu.io[..]);

    write_mcu_scalars(&mut w, &board.main_mcu);
    write_mcu_scalars(&mut w, &board.panel_mcu);
    write_cpu(&mut w, &board.main_cpu);
    write_cpu(&mut w, &board.panel_cpu);
    write_fram(&mut w, &board.fram);
    write_dsp_mock(&mut w, &board.dsp_mock);
    write_fc50(&mut w, &board.fc50);
    write_atas(&mut w, &board.atas);
    write_sci(&mut w, &board.main_sci5);
    write_sci(&mut w, &board.panel_sci4);
    write_sci(&mut w, &board.main_sci2);
    write_sci(&mut w, &board.main_sci4);
    write_sci(&mut w, &board.main_sci6);

    w.write_bytes(&board.cat_out);
    w.write_u16(board.cat_out_head);
    w.write_u16(board.cat_out_tail);
    w.write_u16(board.cat_out_count);

    w.write_u32(board.key_mask);
    w.write_bool(board.mic_ptt);
    w.write_bool(board.data_ptt);
    w.write_bool(board.cw_dot);
    w.write_bool(board.cw_dash);
    w.write_bool(board.tx_req);
    w.write_bool(board.dc_power_good);

    w.write_u16(board.enc1_count);
    w.write_u16(board.enc2_count);
    w.write_u16(board.enc3_count);

    w.write_u8(board.adc_alc);
    w.write_u8(board.adc_rev_power);
    w.write_u8(board.adc_fwd_power);
    w.write_u8(board.adc_fm_smeter);
    w.write_u8(board.adc_id_current);
    w.write_u8(board.adc_vdd);
    w.write_u8(board.adc_rem);
    w.write_u8(board.panel_adc_an0);
    w.write_bool(board.rf_scope_enabled);

    w.write_u64(board.sim_ms);
    w.write_u32(board.main_insns_per_slice);
    w.write_u32(board.panel_insns_per_slice);
    w.write_u32(board.slices_per_ms);
    w.write_u32(board.lcd_write_count);
    w.write_bool(board.main_tpu0_pending);
    w.write_bool(board.panel_tpu3_pending);
    w.write_bool(board.fast_bus_enabled);

    debug_assert_eq!(w.pos, STATE_SIZE);
    STATE_SIZE
}

/// Deserialize a complete dual-MCU [`Board`] snapshot atomically into `board`.
///
/// Returns `Ok(())` on success, or `Err(SnapshotError)` without mutating `board` if `buf` has the
/// wrong length, invalid header magic, invalid enum discriminants, or out-of-range FIFO indices.
pub fn decode_board(board: &mut Board, buf: &[u8]) -> Result<(), SnapshotError> {
    decode_board_inner(board, buf).map_err(|()| SnapshotError)
}

fn decode_board_inner(board: &mut Board, buf: &[u8]) -> Result<(), ()> {
    if buf.len() != STATE_SIZE {
        return Err(());
    }
    let mut r = Reader::new(buf);
    let mut magic = [0u8; 8];
    r.read_bytes(&mut magic)?;
    if magic != MAGIC {
        return Err(());
    }

    let mut next = Box::new(Board::new_zeroed());
    r.read_bytes(&mut next.main_mcu.flash[..])?;
    r.read_bytes(&mut next.panel_mcu.flash[..])?;
    r.read_bytes(&mut next.main_mcu.ram[..])?;
    r.read_bytes(&mut next.main_mcu.io_ext[..])?;
    r.read_bytes(&mut next.main_mcu.io[..])?;
    r.read_bytes(&mut next.panel_mcu.ram[..])?;
    r.read_bytes(&mut next.panel_mcu.io_ext[..])?;
    r.read_bytes(&mut next.panel_mcu.io[..])?;

    read_mcu_scalars(&mut r, &mut next.main_mcu)?;
    read_mcu_scalars(&mut r, &mut next.panel_mcu)?;
    next.main_cpu = read_cpu(&mut r)?;
    next.panel_cpu = read_cpu(&mut r)?;
    read_fram(&mut r, &mut next.fram)?;
    read_dsp_mock(&mut r, &mut next.dsp_mock)?;
    next.fc50 = read_fc50(&mut r)?;
    next.atas = read_atas(&mut r)?;
    next.main_sci5 = read_sci(&mut r)?;
    next.panel_sci4 = read_sci(&mut r)?;
    next.main_sci2 = read_sci(&mut r)?;
    next.main_sci4 = read_sci(&mut r)?;
    next.main_sci6 = read_sci(&mut r)?;

    r.read_bytes(&mut next.cat_out)?;
    next.cat_out_head = r.read_u16()?;
    next.cat_out_tail = r.read_u16()?;
    next.cat_out_count = r.read_u16()?;
    if usize::from(next.cat_out_head) >= CAT_FIFO_SIZE
        || usize::from(next.cat_out_tail) >= CAT_FIFO_SIZE
        || usize::from(next.cat_out_count) > CAT_FIFO_SIZE
    {
        return Err(());
    }

    next.key_mask = r.read_u32()?;
    next.mic_ptt = r.read_bool()?;
    next.data_ptt = r.read_bool()?;
    next.cw_dot = r.read_bool()?;
    next.cw_dash = r.read_bool()?;
    next.tx_req = r.read_bool()?;
    next.dc_power_good = r.read_bool()?;

    next.enc1_count = r.read_u16()?;
    next.enc2_count = r.read_u16()?;
    next.enc3_count = r.read_u16()?;

    next.adc_alc = r.read_u8()?;
    next.adc_rev_power = r.read_u8()?;
    next.adc_fwd_power = r.read_u8()?;
    next.adc_fm_smeter = r.read_u8()?;
    next.adc_id_current = r.read_u8()?;
    next.adc_vdd = r.read_u8()?;
    next.adc_rem = r.read_u8()?;
    next.panel_adc_an0 = r.read_u8()?;
    next.rf_scope_enabled = r.read_bool()?;

    next.sim_ms = r.read_u64()?;
    next.main_insns_per_slice = r.read_u32()?;
    next.panel_insns_per_slice = r.read_u32()?;
    next.slices_per_ms = r.read_u32()?;
    next.lcd_write_count = r.read_u32()?;
    next.main_tpu0_pending = r.read_bool()?;
    next.panel_tpu3_pending = r.read_bool()?;
    next.fast_bus_enabled = r.read_bool()?;

    if r.pos != STATE_SIZE {
        return Err(());
    }
    *board = *next;
    Ok(())
}
