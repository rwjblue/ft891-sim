//! Lossless, allocation-free binary snapshot export/import for [`Board`] and [`DspBoard`].
//!
//! Designed for both native harnesses and freestanding `wasm32-unknown-unknown` browser
//! caching (e.g. post-boot `IndexedDB` snapshots). External read-only flash ROMs
//! (`main_mcu.flash`, `panel_mcu.flash`), host audio handlers (`audio_handler`), and
//! optional flat DVS NOR buffers (`dvs_nor_buf`) are preserved in place across import
//! rather than embedded in the snapshot blob.

#![allow(clippy::similar_names)]

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use crate::board::{
    Atas, Board, CAT_FIFO_SIZE, FC50_FIFO_SIZE, FC50_MEM_SLOTS, Fc50, IO_EXT_SIZE, IO_SIZE,
    McuState, RAM_SIZE, SCI_FIFO_SIZE, Sci, Wdt,
};
use crate::c674x::{
    BR_QUEUE_CAP, C674xActiveLoop, C674xCpu, C674xDeferredEval, C674xInsn, C674xOp, C674xOpKind,
    C674xSploopTpl, C674xWbSlot, DEFERRED_CAP, LOOP_COLD_CAP, LOOP_MAX_CYC, LOOP_MAX_II,
    LOOP_MAX_OPS, LOOP_STEADY_CAP, MAX_GUARD_PCS, WB_RING_SIZE, WB_SLOT_CAP,
};
use crate::dsp_audio::RfScopeSpectrum;
use crate::dsp_board::{
    DSP_CFI_WBUF_MAX, DSP_DVS_STORE_CAP, DSP_L2_SIZE, DSP_MAX_GUARD_PCS, DSP_TIMED_CMD_MAX,
    DSP_UART_CMD_BYTES, DSP_UART_FIFO_CAP, DSP_UART_MAX_CMDS, DspBoard, DspBoardState, DspCfiState,
    DspDvsByte, DspFifo, DspGuardTrip, DspProfile, DspTimedCmd, DspUartCmd,
};
use crate::dsp_mock::{
    DSP_DVS_CHANNELS, DSP_LOG_SIZE, DSP_TX_QUEUE_SIZE, DspCmdEntry, DspMock, DspMockRawState,
    DspState, DvsMode,
};
use crate::fram::{FRAM_SIZE, Fram, FramRawState, FramState};
use crate::h8sx::{H8sxCpu, H8sxStatus};

/// 8-byte binary header magic for FT-891 simulator snapshots.
pub const SNAPSHOT_MAGIC: [u8; 8] = *b"F891SNAP";

/// Wire schema version for [`Board::export_snapshot_into`] / [`Board::import_snapshot`].
///
/// Bump whenever serialized fields or semantics change so stale cached snapshots
/// are rejected cleanly.
pub const SNAPSHOT_SCHEMA_VERSION: u32 = 4;

/// Upper bound (in bytes) for a single-slot Tri-MCU snapshot blob.
pub const SNAPSHOT_MAX_BYTES: usize = 512 * 1024;

const HEADER_BYTES: usize = 24;
const FLAG_HAS_DSP: u32 = 1 << 0;
/// Feature-independent maximum flattened steady-state ops per phase on the wire
/// (matches the full native `LOOP_STEADY_CAP`). Builds with smaller capacities
/// (e.g. `wasm-slim`) read and validate up to this cap and downgrade `steady_ready`
/// to `0` so the active loop finishes via exact non-flattened `cycles[].ops` execution.
const WIRE_LOOP_STEADY_CAP: usize = 48;
/// Feature-independent maximum cold instruction descriptors per `SPLOOP` template
/// on the wire (matches the full native `LOOP_COLD_CAP`).
const WIRE_LOOP_COLD_CAP: usize = 64;

/// Error returned by snapshot export or import operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnapshotError {
    /// Destination buffer is too small to hold the serialized snapshot.
    BufferTooSmall,
    /// Input does not start with [`SNAPSHOT_MAGIC`].
    InvalidMagic,
    /// Snapshot schema version does not match [`SNAPSHOT_SCHEMA_VERSION`].
    UnsupportedSchema(u32),
    /// Input ended before the expected payload completed.
    Truncated,
    /// Extra unread bytes remained after decoding the payload.
    TrailingBytes,
    /// IEEE CRC-32 payload integrity check failed.
    ChecksumMismatch,
    /// Snapshot `has_dsp` flag does not match whether [`Board::dsp`] is attached.
    DspAttachmentMismatch,
    /// An encoded enum tag, boolean, or count exceeded valid simulator bounds.
    InvalidData,
}

impl fmt::Display for SnapshotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BufferTooSmall => f.write_str("snapshot destination buffer too small"),
            Self::InvalidMagic => f.write_str("invalid snapshot header magic"),
            Self::UnsupportedSchema(v) => write!(f, "unsupported snapshot schema version {v}"),
            Self::Truncated => f.write_str("snapshot payload truncated"),
            Self::TrailingBytes => f.write_str("unexpected trailing bytes in snapshot"),
            Self::ChecksumMismatch => f.write_str("snapshot CRC-32 checksum mismatch"),
            Self::DspAttachmentMismatch => {
                f.write_str("snapshot DSP attachment mode does not match target board")
            }
            Self::InvalidData => {
                f.write_str("invalid field value or out-of-range count in snapshot")
            }
        }
    }
}

/// Standard IEEE 802.3 CRC-32 checksum (`0xedb8_8320`).
fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320u32 & mask);
        }
    }
    !crc
}

struct Writer<'a> {
    dst: &'a mut [u8],
    pos: usize,
}

impl<'a> Writer<'a> {
    fn new(dst: &'a mut [u8]) -> Self {
        Self { dst, pos: 0 }
    }

    #[inline]
    fn put_bytes(&mut self, src: &[u8]) -> Result<(), SnapshotError> {
        let end = self
            .pos
            .checked_add(src.len())
            .ok_or(SnapshotError::BufferTooSmall)?;
        if end > self.dst.len() {
            return Err(SnapshotError::BufferTooSmall);
        }
        self.dst[self.pos..end].copy_from_slice(src);
        self.pos = end;
        Ok(())
    }

    #[inline]
    fn put_u8(&mut self, v: u8) -> Result<(), SnapshotError> {
        self.put_bytes(&[v])
    }

    #[inline]
    fn put_i8(&mut self, v: i8) -> Result<(), SnapshotError> {
        self.put_u8(v as u8)
    }

    #[inline]
    fn put_bool(&mut self, v: bool) -> Result<(), SnapshotError> {
        self.put_u8(u8::from(v))
    }

    #[inline]
    fn put_u16(&mut self, v: u16) -> Result<(), SnapshotError> {
        self.put_bytes(&v.to_le_bytes())
    }

    #[inline]
    fn put_u32(&mut self, v: u32) -> Result<(), SnapshotError> {
        self.put_bytes(&v.to_le_bytes())
    }

    #[inline]
    fn put_i32(&mut self, v: i32) -> Result<(), SnapshotError> {
        self.put_bytes(&v.to_le_bytes())
    }

    #[inline]
    fn put_u64(&mut self, v: u64) -> Result<(), SnapshotError> {
        self.put_bytes(&v.to_le_bytes())
    }

    #[inline]
    fn put_i64(&mut self, v: i64) -> Result<(), SnapshotError> {
        self.put_bytes(&v.to_le_bytes())
    }

    fn put_u16_slice(&mut self, src: &[u16]) -> Result<(), SnapshotError> {
        for &v in src {
            self.put_u16(v)?;
        }
        Ok(())
    }

    fn put_u32_slice(&mut self, src: &[u32]) -> Result<(), SnapshotError> {
        for &v in src {
            self.put_u32(v)?;
        }
        Ok(())
    }

    fn put_u64_slice(&mut self, src: &[u64]) -> Result<(), SnapshotError> {
        for &v in src {
            self.put_u64(v)?;
        }
        Ok(())
    }
}

struct Reader<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(src: &'a [u8]) -> Self {
        Self { src, pos: 0 }
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.src.len().saturating_sub(self.pos)
    }

    #[inline]
    fn take_bytes(&mut self, len: usize) -> Result<&'a [u8], SnapshotError> {
        let end = self.pos.checked_add(len).ok_or(SnapshotError::Truncated)?;
        if end > self.src.len() {
            return Err(SnapshotError::Truncated);
        }
        let slice = &self.src[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    #[inline]
    fn read_u8(&mut self) -> Result<u8, SnapshotError> {
        Ok(self.take_bytes(1)?[0])
    }

    #[inline]
    fn read_i8(&mut self) -> Result<i8, SnapshotError> {
        Ok(self.read_u8()? as i8)
    }

    #[inline]
    fn read_bool(&mut self) -> Result<bool, SnapshotError> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(SnapshotError::InvalidData),
        }
    }

    #[inline]
    fn read_u16(&mut self) -> Result<u16, SnapshotError> {
        let b = self.take_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    #[inline]
    fn read_u32(&mut self) -> Result<u32, SnapshotError> {
        let b = self.take_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    fn read_i32(&mut self) -> Result<i32, SnapshotError> {
        let b = self.take_bytes(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    fn read_u64(&mut self) -> Result<u64, SnapshotError> {
        let b = self.take_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    #[inline]
    fn read_i64(&mut self) -> Result<i64, SnapshotError> {
        let b = self.take_bytes(8)?;
        Ok(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_u8_array<const N: usize>(
        &mut self,
        dst: Option<&mut [u8; N]>,
    ) -> Result<(), SnapshotError> {
        let bytes = self.take_bytes(N)?;
        if let Some(out) = dst {
            out.copy_from_slice(bytes);
        }
        Ok(())
    }

    fn read_u16_slice(&mut self, dst: Option<&mut [u16]>, len: usize) -> Result<(), SnapshotError> {
        if let Some(out) = dst {
            for slot in out.iter_mut().take(len) {
                *slot = self.read_u16()?;
            }
        } else {
            let _ = self.take_bytes(len * 2)?;
        }
        Ok(())
    }

    fn read_u32_slice(&mut self, dst: Option<&mut [u32]>, len: usize) -> Result<(), SnapshotError> {
        if let Some(out) = dst {
            for slot in out.iter_mut().take(len) {
                *slot = self.read_u32()?;
            }
        } else {
            let _ = self.take_bytes(len * 4)?;
        }
        Ok(())
    }

    fn read_u64_slice(&mut self, dst: Option<&mut [u64]>, len: usize) -> Result<(), SnapshotError> {
        if let Some(out) = dst {
            for slot in out.iter_mut().take(len) {
                *slot = self.read_u64()?;
            }
        } else {
            let _ = self.take_bytes(len * 8)?;
        }
        Ok(())
    }
}

fn h8sx_status_from_u8(v: u8) -> Result<H8sxStatus, SnapshotError> {
    match v {
        0 => Ok(H8sxStatus::Ok),
        1 => Ok(H8sxStatus::Sleep),
        2 => Ok(H8sxStatus::Trapa),
        3 => Ok(H8sxStatus::FaultUnimpl),
        4 => Ok(H8sxStatus::FaultBus),
        5 => Ok(H8sxStatus::FaultWdt),
        _ => Err(SnapshotError::InvalidData),
    }
}

fn cfi_state_from_u8(v: u8) -> Result<DspCfiState, SnapshotError> {
    match v {
        0 => Ok(DspCfiState::Idle),
        1 => Ok(DspCfiState::Unlock1),
        2 => Ok(DspCfiState::Unlock2),
        3 => Ok(DspCfiState::EraseSetup),
        4 => Ok(DspCfiState::EraseUnlock1),
        5 => Ok(DspCfiState::EraseUnlock2),
        6 => Ok(DspCfiState::WbufCount),
        7 => Ok(DspCfiState::WbufData),
        8 => Ok(DspCfiState::WbufConfirm),
        _ => Err(SnapshotError::InvalidData),
    }
}

fn write_h8sx_cpu(w: &mut Writer<'_>, cpu: &H8sxCpu) -> Result<(), SnapshotError> {
    w.put_u32_slice(&cpu.er)?;
    w.put_u32(cpu.pc)?;
    w.put_u32(cpu.vbr)?;
    w.put_u32(cpu.sbr)?;
    w.put_u32(cpu.mach)?;
    w.put_u32(cpu.macl)?;
    w.put_u8(cpu.ccr)?;
    w.put_u8(cpu.exr)?;
    w.put_u8(cpu.intm)?;
    w.put_bool(cpu.sleeping)?;
    w.put_u8(cpu.status as u8)?;
    w.put_u8(cpu.last_trapa)?;
    w.put_u32(cpu.fault_pc)?;
    w.put_u16(cpu.fault_word)?;
    w.put_u64(cpu.cycles)?;
    w.put_u64(cpu.insns)?;
    w.put_bool(cpu.in_delay_slot)?;
    #[cfg(feature = "observer")]
    {
        w.put_u32(cpu.exec_pc)?;
        w.put_u16(cpu.irq_depth)?;
        w.put_u64(cpu.fg_insns)?;
        w.put_u64(cpu.irq_insns)?;
    }
    #[cfg(not(feature = "observer"))]
    {
        w.put_u32(0)?;
        w.put_u16(0)?;
        w.put_u64(0)?;
        w.put_u64(0)?;
    }
    Ok(())
}

fn read_h8sx_cpu(r: &mut Reader<'_>, dst: Option<&mut H8sxCpu>) -> Result<(), SnapshotError> {
    let mut er = [0u32; 8];
    r.read_u32_slice(Some(&mut er), 8)?;
    let pc = r.read_u32()?;
    let vbr = r.read_u32()?;
    let sbr = r.read_u32()?;
    let mach = r.read_u32()?;
    let macl = r.read_u32()?;
    let ccr = r.read_u8()?;
    let exr = r.read_u8()?;
    let intm = r.read_u8()?;
    let sleeping = r.read_bool()?;
    let status = h8sx_status_from_u8(r.read_u8()?)?;
    let last_trapa = r.read_u8()?;
    let fault_pc = r.read_u32()?;
    let fault_word = r.read_u16()?;
    let cycles = r.read_u64()?;
    let insns = r.read_u64()?;
    let in_delay_slot = r.read_bool()?;
    let exec_pc = r.read_u32()?;
    let irq_depth = r.read_u16()?;
    let fg_insns = r.read_u64()?;
    let irq_insns = r.read_u64()?;
    if let Some(cpu) = dst {
        cpu.er = er;
        cpu.pc = pc;
        cpu.vbr = vbr;
        cpu.sbr = sbr;
        cpu.mach = mach;
        cpu.macl = macl;
        cpu.ccr = ccr;
        cpu.exr = exr;
        cpu.intm = intm;
        cpu.sleeping = sleeping;
        cpu.status = status;
        cpu.last_trapa = last_trapa;
        cpu.fault_pc = fault_pc;
        cpu.fault_word = fault_word;
        cpu.cycles = cycles;
        cpu.insns = insns;
        cpu.in_delay_slot = in_delay_slot;
        #[cfg(feature = "observer")]
        {
            cpu.exec_pc = exec_pc;
            cpu.irq_depth = irq_depth;
            cpu.fg_insns = fg_insns;
            cpu.irq_insns = irq_insns;
        }
        #[cfg(not(feature = "observer"))]
        {
            let _ = (exec_pc, irq_depth, fg_insns, irq_insns);
        }
    }
    Ok(())
}

fn write_wdt(w: &mut Writer<'_>, wdt: &Wdt) -> Result<(), SnapshotError> {
    w.put_u8(wdt.tcsr)?;
    w.put_u8(wdt.tcnt)?;
    w.put_u8(wdt.rstcsr)?;
    w.put_u32(wdt.kick_count)?;
    w.put_u32(wdt.ms_since_kick)?;
    w.put_u32(wdt.max_gap_ms)?;
    w.put_u32(wdt.overflow_count)?;
    w.put_u64(wdt.slice_start)?;
    w.put_u32(wdt.slice_insns)?;
    w.put_u32(wdt.slice_units)?;
    w.put_u32(wdt.charged)?;
    w.put_u32(wdt.phase)?;
    w.put_u32(wdt.timeout_ms)?;
    Ok(())
}

fn read_wdt(r: &mut Reader<'_>, dst: Option<&mut Wdt>) -> Result<(), SnapshotError> {
    let tcsr = r.read_u8()?;
    let tcnt = r.read_u8()?;
    let rstcsr = r.read_u8()?;
    let kick_count = r.read_u32()?;
    let ms_since_kick = r.read_u32()?;
    let max_gap_ms = r.read_u32()?;
    let overflow_count = r.read_u32()?;
    let slice_start = r.read_u64()?;
    let slice_insns = r.read_u32()?;
    let slice_units = r.read_u32()?;
    let charged = r.read_u32()?;
    let phase = r.read_u32()?;
    let timeout_ms = r.read_u32()?;
    if let Some(wdt) = dst {
        wdt.tcsr = tcsr;
        wdt.tcnt = tcnt;
        wdt.rstcsr = rstcsr;
        wdt.kick_count = kick_count;
        wdt.ms_since_kick = ms_since_kick;
        wdt.max_gap_ms = max_gap_ms;
        wdt.overflow_count = overflow_count;
        wdt.slice_start = slice_start;
        wdt.slice_insns = slice_insns;
        wdt.slice_units = slice_units;
        wdt.charged = charged;
        wdt.phase = phase;
        wdt.timeout_ms = timeout_ms;
    }
    Ok(())
}

fn write_mcu_state(w: &mut Writer<'_>, mcu: &McuState) -> Result<(), SnapshotError> {
    write_wdt(w, &mcu.wdt)?;
    w.put_u32(mcu.invalid_writes)?;
    w.put_bool(mcu.is_panel)?;
    w.put_u8(mcu.tpu_phase)?;
    w.put_bytes(&mcu.ram[..])?;
    w.put_bytes(&mcu.io_ext[..])?;
    w.put_bytes(&mcu.io[..])?;
    Ok(())
}

fn read_mcu_state(r: &mut Reader<'_>, dst: Option<&mut McuState>) -> Result<(), SnapshotError> {
    let mut tmp_wdt = Wdt::default();
    read_wdt(r, Some(&mut tmp_wdt))?;
    let invalid_writes = r.read_u32()?;
    let is_panel = r.read_bool()?;
    let tpu_phase = r.read_u8()?;
    let ram = r.take_bytes(RAM_SIZE)?;
    let io_ext = r.take_bytes(IO_EXT_SIZE)?;
    let io = r.take_bytes(IO_SIZE)?;
    if let Some(mcu) = dst {
        mcu.wdt = tmp_wdt;
        mcu.invalid_writes = invalid_writes;
        mcu.is_panel = is_panel;
        mcu.tpu_phase = tpu_phase;
        mcu.ram.copy_from_slice(ram);
        mcu.io_ext.copy_from_slice(io_ext);
        mcu.io.copy_from_slice(io);
    }
    Ok(())
}

fn write_fram(w: &mut Writer<'_>, fram: &Fram) -> Result<(), SnapshotError> {
    let raw = fram.raw_state();
    w.put_bytes(fram.data())?;
    w.put_u8(raw.status_reg)?;
    w.put_u8(raw.state.as_u8())?;
    w.put_bool(raw.prev_cs)?;
    w.put_bool(raw.prev_sck)?;
    w.put_u8(raw.miso)?;
    w.put_u8(raw.shift_in)?;
    w.put_u8(raw.shift_out)?;
    w.put_u8(raw.bit_cnt)?;
    w.put_u16(raw.addr)?;
    w.put_u32(raw.read_count)?;
    w.put_u32(raw.write_count)?;
    w.put_u32(raw.obs_tx_id)?;
    w.put_u32(raw.obs_init_pc)?;
    w.put_u32(raw.obs_pc)?;
    w.put_u64(raw.obs_insn)?;
    w.put_u64(raw.obs_fg_insn)?;
    w.put_u16(raw.obs_init_irq_depth)?;
    w.put_u16(raw.obs_irq_depth)?;
    w.put_bool(raw.obs_tx_active)?;
    w.put_u8(raw.obs_tx_cmd)?;
    w.put_bool(raw.obs_tx_data_seen)?;
    w.put_bool(raw.obs_tx_ambiguous)?;
    Ok(())
}

fn read_fram(r: &mut Reader<'_>, dst: Option<&mut Fram>) -> Result<(), SnapshotError> {
    let data = r.take_bytes(FRAM_SIZE)?;
    let status_reg = r.read_u8()?;
    let state = FramState::from_u8(r.read_u8()?).ok_or(SnapshotError::InvalidData)?;
    let prev_cs = r.read_bool()?;
    let prev_sck = r.read_bool()?;
    let miso = r.read_u8()?;
    let shift_in = r.read_u8()?;
    let shift_out = r.read_u8()?;
    let bit_cnt = r.read_u8()?;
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
    if let Some(fram) = dst {
        fram.data_mut().copy_from_slice(data);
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
    }
    Ok(())
}

fn write_dsp_mock(w: &mut Writer<'_>, mock: &DspMock) -> Result<(), SnapshotError> {
    let s = &mock.state;
    w.put_u8(s.version_major)?;
    w.put_u8(s.version_minor)?;
    w.put_bool(s.link_ready)?;
    w.put_u8(s.tx_active)?;
    w.put_u8(s.rx_mode)?;
    w.put_u8(s.tx_mode)?;
    w.put_u8(s.agc_enable)?;
    w.put_u8(s.agc_mode)?;
    w.put_u16(s.agc_delay)?;
    w.put_u16(s.agc_atten)?;
    w.put_u16(s.band_gain)?;
    w.put_u16_slice(&s.width_code)?;
    w.put_u16(s.manual_notch)?;
    w.put_u16(s.rx_if_shift)?;
    w.put_u16(s.tx_if_shift)?;
    w.put_u16(s.cw_pitch_10hz)?;
    w.put_u16(s.dnr_level)?;
    w.put_u16(s.auto_notch)?;
    w.put_u16(s.contour_freq)?;
    w.put_u16(s.contour_level)?;
    w.put_u16(s.contour_width)?;
    w.put_u16(s.tx_passband)?;
    w.put_u16(s.tx_proc_level)?;
    w.put_u16(s.cw_wave_shape)?;
    w.put_u16(s.tx_tone)?;
    w.put_u16_slice(&s.tx_eq)?;
    w.put_u16(s.rx_hcut_freq)?;
    w.put_u16(s.rx_hcut_slope)?;
    w.put_u16(s.rx_lcut_freq)?;
    w.put_u16(s.rx_lcut_slope)?;
    w.put_u16(s.apf)?;
    w.put_u16(s.scope_gain)?;
    w.put_u16(s.nb_cfg)?;
    w.put_u16(s.nb_level)?;
    w.put_u16_slice(&s.regs)?;
    w.put_u8(s.smeter_raw)?;
    w.put_u8(s.tx_comp_raw)?;
    w.put_u16(s.zerobeat_status)?;
    w.put_u32(s.cmd_count)?;
    w.put_u32(s.poll_count)?;

    let raw = mock.raw_state();
    w.put_bytes(&raw.rx_buf)?;
    w.put_u8(raw.rx_pos)?;
    w.put_bytes(&raw.tx_q)?;
    w.put_u8(raw.tx_head)?;
    w.put_u8(raw.tx_tail)?;
    w.put_u8(raw.tx_count)?;
    for entry in &raw.log {
        w.put_u8(entry.op)?;
        w.put_u8(entry.lo)?;
        w.put_u8(entry.hi)?;
        w.put_u16(entry.arg)?;
    }
    w.put_u32(raw.log_head)?;
    w.put_u32(raw.log_total)?;
    w.put_u8(raw.width_seen)?;
    w.put_bool(raw.mode_seen)?;
    w.put_u8(raw.filter_mode)?;
    w.put_u8(raw.filter_op)?;
    w.put_u16(raw.filter_code)?;
    w.put_u32(raw.filter_rebuilds)?;
    w.put_u8(raw.dvs_empty_mask)?;
    w.put_bool(raw.dvs_active)?;
    w.put_u8(raw.dvs_mode.as_u8())?;
    w.put_u8(raw.dvs_active_ch)?;
    w.put_u8(raw.dvs_active_status)?;
    w.put_bool(raw.dvs_pending_valid)?;
    w.put_u8(raw.dvs_pending_status)?;
    w.put_u32_slice(&raw.dvs_duration_ms)?;
    w.put_u32(raw.dvs_erase_delay_ms)?;
    w.put_u32(raw.dvs_error_delay_ms)?;
    w.put_u32(raw.dvs_elapsed_ms)?;
    w.put_u32(raw.dvs_remaining_ms)?;
    w.put_u32(raw.dvs_event_seq)?;
    Ok(())
}

#[allow(clippy::too_many_lines, clippy::field_reassign_with_default)]
fn read_dsp_mock(r: &mut Reader<'_>, dst: Option<&mut DspMock>) -> Result<(), SnapshotError> {
    let mut s = DspState::default();
    s.version_major = r.read_u8()?;
    s.version_minor = r.read_u8()?;
    s.link_ready = r.read_bool()?;
    s.tx_active = r.read_u8()?;
    s.rx_mode = r.read_u8()?;
    s.tx_mode = r.read_u8()?;
    s.agc_enable = r.read_u8()?;
    s.agc_mode = r.read_u8()?;
    s.agc_delay = r.read_u16()?;
    s.agc_atten = r.read_u16()?;
    s.band_gain = r.read_u16()?;
    r.read_u16_slice(Some(&mut s.width_code), 7)?;
    s.manual_notch = r.read_u16()?;
    s.rx_if_shift = r.read_u16()?;
    s.tx_if_shift = r.read_u16()?;
    s.cw_pitch_10hz = r.read_u16()?;
    s.dnr_level = r.read_u16()?;
    s.auto_notch = r.read_u16()?;
    s.contour_freq = r.read_u16()?;
    s.contour_level = r.read_u16()?;
    s.contour_width = r.read_u16()?;
    s.tx_passband = r.read_u16()?;
    s.tx_proc_level = r.read_u16()?;
    s.cw_wave_shape = r.read_u16()?;
    s.tx_tone = r.read_u16()?;
    r.read_u16_slice(Some(&mut s.tx_eq), 9)?;
    s.rx_hcut_freq = r.read_u16()?;
    s.rx_hcut_slope = r.read_u16()?;
    s.rx_lcut_freq = r.read_u16()?;
    s.rx_lcut_slope = r.read_u16()?;
    s.apf = r.read_u16()?;
    s.scope_gain = r.read_u16()?;
    s.nb_cfg = r.read_u16()?;
    s.nb_level = r.read_u16()?;
    r.read_u16_slice(Some(&mut s.regs), 128)?;
    s.smeter_raw = r.read_u8()?;
    s.tx_comp_raw = r.read_u8()?;
    s.zerobeat_status = r.read_u16()?;
    s.cmd_count = r.read_u32()?;
    s.poll_count = r.read_u32()?;

    let mut rx_buf = [0u8; 3];
    r.read_u8_array(Some(&mut rx_buf))?;
    let rx_pos = r.read_u8()?;
    if rx_pos >= 3 {
        return Err(SnapshotError::InvalidData);
    }
    let mut tx_q = [0u8; DSP_TX_QUEUE_SIZE];
    r.read_u8_array(Some(&mut tx_q))?;
    let tx_head = r.read_u8()?;
    let tx_tail = r.read_u8()?;
    let tx_count = r.read_u8()?;
    if usize::from(tx_head) >= DSP_TX_QUEUE_SIZE
        || usize::from(tx_tail) >= DSP_TX_QUEUE_SIZE
        || usize::from(tx_count) > DSP_TX_QUEUE_SIZE
    {
        return Err(SnapshotError::InvalidData);
    }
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
    let dvs_mode = DvsMode::from_u8(r.read_u8()?).ok_or(SnapshotError::InvalidData)?;
    let dvs_active_ch = r.read_u8()?;
    let dvs_active_status = r.read_u8()?;
    let dvs_pending_valid = r.read_bool()?;
    let dvs_pending_status = r.read_u8()?;
    let mut dvs_duration_ms = [0u32; DSP_DVS_CHANNELS];
    r.read_u32_slice(Some(&mut dvs_duration_ms), DSP_DVS_CHANNELS)?;
    let dvs_erase_delay_ms = r.read_u32()?;
    let dvs_error_delay_ms = r.read_u32()?;
    let dvs_elapsed_ms = r.read_u32()?;
    let dvs_remaining_ms = r.read_u32()?;
    let dvs_event_seq = r.read_u32()?;

    if let Some(mock) = dst {
        mock.state = s;
        mock.set_raw_state(&DspMockRawState {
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
    }
    Ok(())
}

fn write_sci(w: &mut Writer<'_>, sci: &Sci) -> Result<(), SnapshotError> {
    w.put_u32(sci.base_addr)?;
    w.put_u8(sci.vec_eri)?;
    w.put_u8(sci.vec_rxi)?;
    w.put_u8(sci.vec_txi)?;
    w.put_u8(sci.ipr_shift)?;
    w.put_u16(sci.ipr_offset)?;
    w.put_u8(sci.smr)?;
    w.put_u8(sci.brr)?;
    w.put_u8(sci.scr)?;
    w.put_u8(sci.tdr)?;
    w.put_u8(sci.ssr)?;
    w.put_u8(sci.rdr)?;
    w.put_u8(sci.scmr)?;
    w.put_bool(sci.tdr_written)?;
    w.put_bool(sci.tx_busy)?;
    w.put_u8(sci.tx_shift)?;
    w.put_bytes(&sci.rx_fifo)?;
    w.put_u16(sci.rx_head)?;
    w.put_u16(sci.rx_tail)?;
    w.put_u16(sci.rx_count)?;
    w.put_bytes(&sci.tx_fifo)?;
    w.put_u16(sci.tx_head)?;
    w.put_u16(sci.tx_tail)?;
    w.put_u16(sci.tx_count)?;
    w.put_u32(sci.tx_total)?;
    w.put_u32(sci.rx_total)?;
    w.put_bool(sci.baud_accurate)?;
    w.put_u64(sci.rx_baud_acc)?;
    w.put_u64(sci.tx_baud_acc)?;
    Ok(())
}

fn read_sci(r: &mut Reader<'_>, dst: Option<&mut Sci>) -> Result<(), SnapshotError> {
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
    let rx_fifo = r.take_bytes(SCI_FIFO_SIZE)?;
    let rx_head = r.read_u16()?;
    let rx_tail = r.read_u16()?;
    let rx_count = r.read_u16()?;
    let tx_fifo = r.take_bytes(SCI_FIFO_SIZE)?;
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
        return Err(SnapshotError::InvalidData);
    }
    if let Some(sci) = dst {
        sci.base_addr = base_addr;
        sci.vec_eri = vec_eri;
        sci.vec_rxi = vec_rxi;
        sci.vec_txi = vec_txi;
        sci.ipr_shift = ipr_shift;
        sci.ipr_offset = ipr_offset;
        sci.smr = smr;
        sci.brr = brr;
        sci.scr = scr;
        sci.tdr = tdr;
        sci.ssr = ssr;
        sci.rdr = rdr;
        sci.scmr = scmr;
        sci.tdr_written = tdr_written;
        sci.tx_busy = tx_busy;
        sci.tx_shift = tx_shift;
        sci.rx_fifo.copy_from_slice(rx_fifo);
        sci.rx_head = rx_head;
        sci.rx_tail = rx_tail;
        sci.rx_count = rx_count;
        sci.tx_fifo.copy_from_slice(tx_fifo);
        sci.tx_head = tx_head;
        sci.tx_tail = tx_tail;
        sci.tx_count = tx_count;
        sci.tx_total = tx_total;
        sci.rx_total = rx_total;
        sci.baud_accurate = baud_accurate;
        sci.rx_baud_acc = rx_baud_acc;
        sci.tx_baud_acc = tx_baud_acc;
    }
    Ok(())
}

fn write_fc50(w: &mut Writer<'_>, f: &Fc50) -> Result<(), SnapshotError> {
    w.put_bool(f.attached)?;
    w.put_bool(f.wait_active)?;
    w.put_u8(f.rx_len)?;
    w.put_u8(f.last_cmd)?;
    w.put_bytes(&f.rx_buf)?;
    w.put_bool(f.announced)?;
    w.put_bool(f.bypassed)?;
    w.put_bool(f.matched)?;
    w.put_bool(f.tuning)?;
    w.put_u8(f.antenna_swr10)?;
    w.put_u8(f.matched_swr10)?;
    w.put_u8(f.swr10)?;
    w.put_u8(f.mem_count)?;
    w.put_u8(f.mem_write_idx)?;
    w.put_u32(f.wait_ms)?;
    w.put_u32(f.tune_ms)?;
    w.put_u32(f.pending_done_ms)?;
    w.put_u32(f.cmd_count)?;
    w.put_u32(f.tune_count)?;
    w.put_u16(f.cur_freq_key)?;
    w.put_u16_slice(&f.mem_keys)?;
    w.put_bytes(&f.tx_fifo)?;
    w.put_u16(f.tx_head)?;
    w.put_u16(f.tx_tail)?;
    w.put_u16(f.tx_count)?;
    Ok(())
}

fn read_fc50(r: &mut Reader<'_>, dst: Option<&mut Fc50>) -> Result<(), SnapshotError> {
    let attached = r.read_bool()?;
    let wait_active = r.read_bool()?;
    let rx_len = r.read_u8()?;
    let last_cmd = r.read_u8()?;
    let mut rx_buf = [0u8; 3];
    r.read_u8_array(Some(&mut rx_buf))?;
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
    r.read_u16_slice(Some(&mut mem_keys), FC50_MEM_SLOTS)?;
    let tx_fifo = r.take_bytes(FC50_FIFO_SIZE)?;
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
        return Err(SnapshotError::InvalidData);
    }
    if let Some(f) = dst {
        f.attached = attached;
        f.wait_active = wait_active;
        f.rx_len = rx_len;
        f.last_cmd = last_cmd;
        f.rx_buf = rx_buf;
        f.announced = announced;
        f.bypassed = bypassed;
        f.matched = matched;
        f.tuning = tuning;
        f.antenna_swr10 = antenna_swr10;
        f.matched_swr10 = matched_swr10;
        f.swr10 = swr10;
        f.mem_count = mem_count;
        f.mem_write_idx = mem_write_idx;
        f.wait_ms = wait_ms;
        f.tune_ms = tune_ms;
        f.pending_done_ms = pending_done_ms;
        f.cmd_count = cmd_count;
        f.tune_count = tune_count;
        f.cur_freq_key = cur_freq_key;
        f.mem_keys = mem_keys;
        f.tx_fifo.copy_from_slice(tx_fifo);
        f.tx_head = tx_head;
        f.tx_tail = tx_tail;
        f.tx_count = tx_count;
    }
    Ok(())
}

fn write_atas(w: &mut Writer<'_>, a: &Atas) -> Result<(), SnapshotError> {
    w.put_bool(a.attached)?;
    w.put_u8(a.motor_dir)?;
    w.put_bool(a.overcurrent)?;
    w.put_u8(a.min_swr10)?;
    w.put_u8(a.swr10)?;
    w.put_i32(a.pos_um)?;
    w.put_i32(a.target_um)?;
    w.put_i32(a.vel_nm_ms)?;
    w.put_u32(a.coast_ms)?;
    w.put_u32(a.move_ms)?;
    Ok(())
}

fn read_atas(r: &mut Reader<'_>, dst: Option<&mut Atas>) -> Result<(), SnapshotError> {
    let attached = r.read_bool()?;
    let motor_dir = r.read_u8()?;
    let overcurrent = r.read_bool()?;
    let min_swr10 = r.read_u8()?;
    let swr10 = r.read_u8()?;
    let pos_um = r.read_i32()?;
    let target_um = r.read_i32()?;
    let vel_nm_ms = r.read_i32()?;
    let coast_ms = r.read_u32()?;
    let move_ms = r.read_u32()?;
    if let Some(a) = dst {
        a.attached = attached;
        a.motor_dir = motor_dir;
        a.overcurrent = overcurrent;
        a.min_swr10 = min_swr10;
        a.swr10 = swr10;
        a.pos_um = pos_um;
        a.target_um = target_um;
        a.vel_nm_ms = vel_nm_ms;
        a.coast_ms = coast_ms;
        a.move_ms = move_ms;
    }
    Ok(())
}

fn write_c674x_insn(w: &mut Writer<'_>, insn: &C674xInsn) -> Result<(), SnapshotError> {
    w.put_u32(insn.addr)?;
    w.put_u32(insn.raw)?;
    w.put_u32(insn.packet_next)?;
    w.put_u8(insn.length)?;
    w.put_u8(insn.is16)?;
    w.put_u8(insn.unit_bit)?;
    w.put_u8(insn.span)?;
    w.put_u8(insn.flags)?;
    w.put_u8(insn.hdr_rs)?;
    w.put_u8(insn.hdr_dsz)?;
    w.put_u8(insn.hdr_br_sat)?;
    w.put_u8(insn.loop_kind)?;
    w.put_u8(insn.loop_ii)?;
    w.put_u8(insn.spkernel_kfstg)?;
    w.put_u8(insn.spmask_bits)?;
    w.put_i8(insn.pred_reg)?;
    w.put_u8(insn.pred_inv)?;
    w.put_u8(insn.ready_cycles)?;
    w.put_u8(insn.late_count)?;
    w.put_bytes(&insn.late_regs)?;
    Ok(())
}

fn read_c674x_insn(r: &mut Reader<'_>) -> Result<C674xInsn, SnapshotError> {
    let addr = r.read_u32()?;
    let raw = r.read_u32()?;
    let packet_next = r.read_u32()?;
    let length = r.read_u8()?;
    let is16 = r.read_u8()?;
    let unit_bit = r.read_u8()?;
    let span = r.read_u8()?;
    let flags = r.read_u8()?;
    let hdr_rs = r.read_u8()?;
    let hdr_dsz = r.read_u8()?;
    let hdr_br_sat = r.read_u8()?;
    let loop_kind = r.read_u8()?;
    let loop_ii = r.read_u8()?;
    let spkernel_kfstg = r.read_u8()?;
    let spmask_bits = r.read_u8()?;
    let pred_reg = r.read_i8()?;
    let pred_inv = r.read_u8()?;
    let ready_cycles = r.read_u8()?;
    let late_count = r.read_u8()?;
    let mut late_regs = [0u8; 4];
    r.read_u8_array(Some(&mut late_regs))?;
    if late_count > 4 {
        return Err(SnapshotError::InvalidData);
    }
    Ok(C674xInsn {
        addr,
        raw,
        packet_next,
        length,
        is16,
        unit_bit,
        span,
        flags,
        hdr_rs,
        hdr_dsz,
        hdr_br_sat,
        loop_kind,
        loop_ii,
        spkernel_kfstg,
        spmask_bits,
        pred_reg,
        pred_inv,
        ready_cycles,
        late_count,
        late_regs,
    })
}

fn write_c674x_op(w: &mut Writer<'_>, op: &C674xOp) -> Result<(), SnapshotError> {
    w.put_u8(op.op)?;
    w.put_u8(op.pred_reg)?;
    w.put_u8(op.pred_inv)?;
    w.put_u8(op.dst)?;
    w.put_u8(op.src1)?;
    w.put_u8(op.src2)?;
    w.put_u8(op.aux)?;
    w.put_u8(op.unit_bit)?;
    w.put_u32(op.imm)?;
    w.put_u32(op.addr)?;
    Ok(())
}

fn read_c674x_op(r: &mut Reader<'_>) -> Result<C674xOp, SnapshotError> {
    Ok(C674xOp {
        op: r.read_u8()?,
        pred_reg: r.read_u8()?,
        pred_inv: r.read_u8()?,
        dst: r.read_u8()?,
        src1: r.read_u8()?,
        src2: r.read_u8()?,
        aux: r.read_u8()?,
        unit_bit: r.read_u8()?,
        imm: r.read_u32()?,
        addr: r.read_u32()?,
    })
}

fn write_sploop_tpl(w: &mut Writer<'_>, tpl: &C674xSploopTpl) -> Result<(), SnapshotError> {
    w.put_u32(tpl.body_start_pc)?;
    w.put_u32(tpl.post_body_pc)?;
    w.put_i32(tpl.fetch_delay)?;
    w.put_u8(tpl.valid)?;
    w.put_u8(tpl.ii)?;
    w.put_u8(tpl.immediate_reload)?;
    w.put_u8(tpl.dynlen)?;
    w.put_u8(tpl.steady_ready)?;
    w.put_u8(tpl.loop_cold_count)?;
    let ii = usize::from(tpl.ii).min(LOOP_MAX_II);
    for ph in 0..ii {
        let sc = usize::from(tpl.steady_count[ph]).min(LOOP_STEADY_CAP);
        w.put_u8(sc as u8)?;
        for op in &tpl.steady_ops[ph][..sc] {
            write_c674x_op(w, op)?;
        }
    }
    let cold_n = usize::from(tpl.loop_cold_count).min(LOOP_COLD_CAP);
    for insn in &tpl.loop_cold[..cold_n] {
        write_c674x_insn(w, insn)?;
    }
    let dynlen = usize::from(tpl.dynlen).min(LOOP_MAX_CYC);
    for c in &tpl.cycles[..dynlen] {
        let cnt = usize::from(c.count).min(LOOP_MAX_OPS);
        w.put_u8(cnt as u8)?;
        w.put_u8(c.mask)?;
        for j in 0..cnt {
            write_c674x_insn(w, &c.ops[j])?;
            write_c674x_op(w, &c.compiled[j])?;
        }
    }
    Ok(())
}

fn read_sploop_tpl(
    r: &mut Reader<'_>,
    mut dst: Option<&mut C674xSploopTpl>,
) -> Result<bool, SnapshotError> {
    let body_start_pc = r.read_u32()?;
    let post_body_pc = r.read_u32()?;
    let fetch_delay = r.read_i32()?;
    let valid = r.read_u8()?;
    let ii = r.read_u8()?;
    let immediate_reload = r.read_u8()?;
    let dynlen = r.read_u8()?;
    let steady_ready = r.read_u8()?;
    let loop_cold_count = r.read_u8()?;
    if usize::from(ii) > LOOP_MAX_II
        || usize::from(dynlen) > LOOP_MAX_CYC
        || usize::from(loop_cold_count) > WIRE_LOOP_COLD_CAP
    {
        return Err(SnapshotError::InvalidData);
    }
    let mut fits_local = usize::from(loop_cold_count) <= LOOP_COLD_CAP;
    if let Some(tpl) = dst.as_deref_mut() {
        tpl.body_start_pc = body_start_pc;
        tpl.post_body_pc = post_body_pc;
        tpl.fetch_delay = fetch_delay;
        tpl.valid = valid;
        tpl.ii = ii;
        tpl.immediate_reload = immediate_reload;
        tpl.dynlen = dynlen;
        tpl.steady_ready = steady_ready;
        tpl.loop_cold_count = if fits_local { loop_cold_count } else { 0 };
        tpl.steady_count = [0; LOOP_MAX_II];
    }
    for ph in 0..usize::from(ii) {
        let sc = r.read_u8()?;
        if usize::from(sc) > WIRE_LOOP_STEADY_CAP {
            return Err(SnapshotError::InvalidData);
        }
        if usize::from(sc) > LOOP_STEADY_CAP {
            fits_local = false;
        }
        if fits_local && let Some(tpl) = dst.as_deref_mut() {
            tpl.steady_count[ph] = sc;
        }
        for j in 0..usize::from(sc) {
            let op = read_c674x_op(r)?;
            if fits_local
                && j < LOOP_STEADY_CAP
                && let Some(tpl) = dst.as_deref_mut()
            {
                tpl.steady_ops[ph][j] = op;
            }
        }
        if fits_local
            && usize::from(sc) < LOOP_STEADY_CAP
            && let Some(tpl) = dst.as_deref_mut()
        {
            tpl.steady_ops[ph][usize::from(sc)].op = C674xOpKind::End as u8;
        }
    }
    for j in 0..usize::from(loop_cold_count) {
        let insn = read_c674x_insn(r)?;
        if fits_local
            && j < LOOP_COLD_CAP
            && let Some(tpl) = dst.as_deref_mut()
        {
            tpl.loop_cold[j] = insn;
        }
    }
    for cy in 0..usize::from(dynlen) {
        let cnt = r.read_u8()?;
        let mask = r.read_u8()?;
        if usize::from(cnt) > LOOP_MAX_OPS {
            return Err(SnapshotError::InvalidData);
        }
        if let Some(tpl) = dst.as_deref_mut() {
            tpl.cycles[cy].count = cnt;
            tpl.cycles[cy].mask = mask;
        }
        for j in 0..usize::from(cnt) {
            let insn = read_c674x_insn(r)?;
            let op = read_c674x_op(r)?;
            if let Some(tpl) = dst.as_deref_mut() {
                tpl.cycles[cy].ops[j] = insn;
                tpl.cycles[cy].compiled[j] = op;
            }
        }
    }
    let effective_steady = steady_ready != 0 && fits_local;
    if !effective_steady && let Some(tpl) = dst {
        tpl.steady_ready = 0;
        tpl.loop_cold_count = 0;
        tpl.steady_count = [0; LOOP_MAX_II];
    }
    Ok(effective_steady)
}

#[allow(clippy::too_many_lines)]
fn write_c674x_cpu(w: &mut Writer<'_>, cpu: &C674xCpu) -> Result<(), SnapshotError> {
    w.put_u32_slice(&cpu.gpr)?;
    w.put_u32_slice(&cpu.ctrl)?;
    w.put_u32(cpu.pipe_ilc)?;
    w.put_u32(cpu.pipe_rilc)?;
    w.put_u32(cpu.pc)?;
    w.put_u64(cpu.cycle)?;
    w.put_u64(cpu.active_cycles)?;
    w.put_u64(cpu.idle_cycles)?;
    w.put_u64(cpu.packets_executed)?;
    w.put_u32(cpu.nop_remaining)?;
    w.put_u8(cpu.tsc_enabled)?;
    w.put_u32(cpu.tsc_high_latch)?;
    w.put_u32(cpu.link_addr)?;
    w.put_u8(cpu.link_valid)?;
    w.put_u8(cpu.status)?;
    w.put_u8(cpu.in_idle)?;
    w.put_u32(cpu.fault_pc)?;
    w.put_u32(cpu.fault_opcode)?;
    w.put_u32(cpu.fault_addr)?;
    w.put_u64(cpu.gie_enabled_cycle)?;
    w.put_u32(cpu.watch_pc)?;
    w.put_i64(cpu.watch_pc_cycle)?;
    w.put_u8(cpu.watch_pc_hit)?;
    w.put_u8(cpu.stop_on_breakpoint)?;
    w.put_u32(cpu.breakpoint_pc)?;
    w.put_u32_slice(&cpu.guard_pcs)?;
    w.put_u32(cpu.guard_pc_min)?;
    w.put_u32(cpu.guard_pc_max)?;
    w.put_u8(cpu.guard_pc_count)?;
    w.put_u64(cpu.run_limit)?;

    w.put_u16(cpu.wb_mask)?;
    w.put_u16(cpu.wb_slow_mask)?;
    w.put_u32(cpu.total_pending_wb)?;
    for slot in &cpu.wb {
        let cnt = usize::from(slot.count).min(WB_SLOT_CAP);
        w.put_u8(cnt as u8)?;
        w.put_u8(slot.has_slow)?;
        w.put_u16(slot.port_mask)?;
        for i in 0..cnt {
            w.put_u8(slot.reg[i])?;
            w.put_u32(slot.val[i])?;
            w.put_u32(slot.mask[i])?;
        }
    }

    w.put_u8(cpu.deferred_count)?;
    for d in &cpu.deferred {
        w.put_u8(d.active)?;
        if d.active != 0 {
            write_c674x_insn(w, &d.insn)?;
            w.put_u64(d.issue_cycle)?;
            w.put_u64(d.eval_cycle)?;
            w.put_u32_slice(&d.snap_gpr)?;
            w.put_u32(d.mpydp_e2_s1_lo)?;
            w.put_u32(d.mpydp_e2_s2_hi)?;
            w.put_u32(d.mpydp_e3_s1_hi)?;
            w.put_u32(d.mpydp_e3_s2_lo)?;
        }
    }

    let br_cnt = usize::from(cpu.br_count).min(BR_QUEUE_CAP);
    w.put_u8(br_cnt as u8)?;
    for i in 0..br_cnt {
        w.put_u64(cpu.br_cycle[i])?;
        w.put_u32(cpu.br_target[i])?;
    }

    let ls = &cpu.loop_state;
    w.put_u8(ls.active)?;
    if ls.active != 0 {
        w.put_u8(ls.kind)?;
        w.put_u8(ls.ii)?;
        w.put_i8(ls.pred_reg)?;
        w.put_u8(ls.pred_inv)?;
        w.put_u8(ls.immediate_reload)?;
        w.put_u8(ls.initially_zero)?;
        w.put_u8(ls.post_body_started)?;
        w.put_u8(ls.dynlen)?;
        w.put_u8(ls.steady_ready)?;
        w.put_u8(ls.ph)?;
        w.put_u32(ls.post_body_pc)?;
        w.put_i32(ls.fetch_delay)?;
        w.put_i32(ls.t)?;
        w.put_u32(ls.ilc)?;
        w.put_i32(ls.final_iteration)?;
        w.put_i32(ls.drain_end)?;
        w.put_i32(ls.first_post_body_cycle)?;
        w.put_u32(ls.post_body_nop_remaining)?;
        let active_tpl: &C674xSploopTpl = if ls.tpl_in_cache != 0 {
            if let Some(cache) = cpu.cache.as_deref() {
                let idx = ls.tpl_cache_slot as usize;
                if idx < cache.sploop_tpls.len() {
                    &cache.sploop_tpls[idx]
                } else {
                    &ls.inline_tpl
                }
            } else {
                &ls.inline_tpl
            }
        } else {
            &ls.inline_tpl
        };
        write_sploop_tpl(w, active_tpl)?;
    }

    w.put_u32(cpu.bus_watch_write_lo)?;
    w.put_u32(cpu.bus_watch_write_hi)?;
    w.put_u32(cpu.bus_watch_write2_lo)?;
    w.put_u32(cpu.bus_watch_write2_hi)?;
    w.put_u8(u8::from(cpu.bus_has_on_l2_write != 0))?;
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn read_c674x_cpu(r: &mut Reader<'_>, mut dst: Option<&mut C674xCpu>) -> Result<(), SnapshotError> {
    let mut gpr = [0u32; 64];
    r.read_u32_slice(Some(&mut gpr), 64)?;
    let mut ctrl = [0u32; 32];
    r.read_u32_slice(Some(&mut ctrl), 32)?;
    let pipe_ilc = r.read_u32()?;
    let pipe_rilc = r.read_u32()?;
    let pc = r.read_u32()?;
    let cycle = r.read_u64()?;
    let active_cycles = r.read_u64()?;
    let idle_cycles = r.read_u64()?;
    let packets_executed = r.read_u64()?;
    let nop_remaining = r.read_u32()?;
    let tsc_enabled = r.read_u8()?;
    let tsc_high_latch = r.read_u32()?;
    let link_addr = r.read_u32()?;
    let link_valid = r.read_u8()?;
    let status = r.read_u8()?;
    let in_idle = r.read_u8()?;
    let fault_pc = r.read_u32()?;
    let fault_opcode = r.read_u32()?;
    let fault_addr = r.read_u32()?;
    let gie_enabled_cycle = r.read_u64()?;
    let watch_pc = r.read_u32()?;
    let watch_pc_cycle = r.read_i64()?;
    let watch_pc_hit = r.read_u8()?;
    let stop_on_breakpoint = r.read_u8()?;
    let breakpoint_pc = r.read_u32()?;
    let mut guard_pcs = [0u32; MAX_GUARD_PCS];
    r.read_u32_slice(Some(&mut guard_pcs), MAX_GUARD_PCS)?;
    let guard_pc_min = r.read_u32()?;
    let guard_pc_max = r.read_u32()?;
    let guard_pc_count = r.read_u8()?;
    if usize::from(guard_pc_count) > MAX_GUARD_PCS {
        return Err(SnapshotError::InvalidData);
    }
    let run_limit = r.read_u64()?;

    let wb_mask = r.read_u16()?;
    let wb_slow_mask = r.read_u16()?;
    let total_pending_wb = r.read_u32()?;
    if let Some(cpu) = dst.as_deref_mut() {
        cpu.gpr = gpr;
        cpu.ctrl = ctrl;
        cpu.pipe_ilc = pipe_ilc;
        cpu.pipe_rilc = pipe_rilc;
        cpu.pc = pc;
        cpu.cycle = cycle;
        cpu.active_cycles = active_cycles;
        cpu.idle_cycles = idle_cycles;
        cpu.packets_executed = packets_executed;
        cpu.nop_remaining = nop_remaining;
        cpu.tsc_enabled = tsc_enabled;
        cpu.tsc_high_latch = tsc_high_latch;
        cpu.link_addr = link_addr;
        cpu.link_valid = link_valid;
        cpu.status = status;
        cpu.in_idle = in_idle;
        cpu.fault_pc = fault_pc;
        cpu.fault_opcode = fault_opcode;
        cpu.fault_addr = fault_addr;
        cpu.gie_enabled_cycle = gie_enabled_cycle;
        cpu.watch_pc = watch_pc;
        cpu.watch_pc_cycle = watch_pc_cycle;
        cpu.watch_pc_hit = watch_pc_hit;
        cpu.stop_on_breakpoint = stop_on_breakpoint;
        cpu.breakpoint_pc = breakpoint_pc;
        cpu.guard_pcs = guard_pcs;
        cpu.guard_pc_min = guard_pc_min;
        cpu.guard_pc_max = guard_pc_max;
        cpu.guard_pc_count = guard_pc_count;
        cpu.run_limit = run_limit;
        cpu.wb_mask = wb_mask;
        cpu.wb_slow_mask = wb_slow_mask;
        cpu.total_pending_wb = total_pending_wb;
    }

    for slot_idx in 0..WB_RING_SIZE {
        let cnt = r.read_u8()?;
        let has_slow = r.read_u8()?;
        let port_mask = r.read_u16()?;
        if usize::from(cnt) > WB_SLOT_CAP {
            return Err(SnapshotError::InvalidData);
        }
        if let Some(cpu) = dst.as_deref_mut() {
            cpu.wb[slot_idx] = C674xWbSlot::default();
            cpu.wb[slot_idx].count = cnt;
            cpu.wb[slot_idx].has_slow = has_slow;
            cpu.wb[slot_idx].port_mask = if cnt == 0 { 0 } else { port_mask };
        }
        for i in 0..usize::from(cnt) {
            let reg = r.read_u8()?;
            let val = r.read_u32()?;
            let mask = r.read_u32()?;
            if let Some(cpu) = dst.as_deref_mut() {
                cpu.wb[slot_idx].reg[i] = reg;
                cpu.wb[slot_idx].val[i] = val;
                cpu.wb[slot_idx].mask[i] = mask;
            }
        }
    }

    let deferred_count = r.read_u8()?;
    if usize::from(deferred_count) > DEFERRED_CAP {
        return Err(SnapshotError::InvalidData);
    }
    if let Some(cpu) = dst.as_deref_mut() {
        cpu.deferred_count = deferred_count;
    }
    for i in 0..DEFERRED_CAP {
        let active = r.read_u8()?;
        if active != 0 {
            let insn = read_c674x_insn(r)?;
            let issue_cycle = r.read_u64()?;
            let eval_cycle = r.read_u64()?;
            let mut snap_gpr = [0u32; 64];
            r.read_u32_slice(Some(&mut snap_gpr), 64)?;
            let mpydp_e2_s1_lo = r.read_u32()?;
            let mpydp_e2_s2_hi = r.read_u32()?;
            let mpydp_e3_s1_hi = r.read_u32()?;
            let mpydp_e3_s2_lo = r.read_u32()?;
            if let Some(cpu) = dst.as_deref_mut() {
                cpu.deferred[i] = C674xDeferredEval {
                    insn,
                    issue_cycle,
                    eval_cycle,
                    snap_gpr,
                    mpydp_e2_s1_lo,
                    mpydp_e2_s2_hi,
                    mpydp_e3_s1_hi,
                    mpydp_e3_s2_lo,
                    active,
                };
            }
        } else if let Some(cpu) = dst.as_deref_mut() {
            cpu.deferred[i] = C674xDeferredEval::default();
        }
    }

    let br_count = r.read_u8()?;
    if usize::from(br_count) > BR_QUEUE_CAP {
        return Err(SnapshotError::InvalidData);
    }
    if let Some(cpu) = dst.as_deref_mut() {
        cpu.br_count = br_count;
        cpu.br_cycle = [0; BR_QUEUE_CAP];
        cpu.br_target = [0; BR_QUEUE_CAP];
    }
    for i in 0..usize::from(br_count) {
        let cyc = r.read_u64()?;
        let tgt = r.read_u32()?;
        if let Some(cpu) = dst.as_deref_mut() {
            cpu.br_cycle[i] = cyc;
            cpu.br_target[i] = tgt;
        }
    }

    let lp_active = r.read_u8()?;
    if lp_active != 0 {
        let kind = r.read_u8()?;
        let ii = r.read_u8()?;
        let pred_reg = r.read_i8()?;
        let pred_inv = r.read_u8()?;
        let immediate_reload = r.read_u8()?;
        let initially_zero = r.read_u8()?;
        let post_body_started = r.read_u8()?;
        let dynlen = r.read_u8()?;
        let steady_ready = r.read_u8()?;
        let ph = r.read_u8()?;
        let post_body_pc = r.read_u32()?;
        let fetch_delay = r.read_i32()?;
        let t = r.read_i32()?;
        let ilc = r.read_u32()?;
        let final_iteration = r.read_i32()?;
        let drain_end = r.read_i32()?;
        let first_post_body_cycle = r.read_i32()?;
        let post_body_nop_remaining = r.read_u32()?;
        if let Some(cpu) = dst.as_deref_mut() {
            let tpl_steady_ok = read_sploop_tpl(r, Some(cpu.loop_state.inline_tpl.as_mut()))?;
            let tpl_ptr = core::ptr::from_ref(cpu.loop_state.inline_tpl.as_ref()) as usize;
            let ls = &mut cpu.loop_state;
            ls.active = lp_active;
            ls.kind = kind;
            ls.ii = ii;
            ls.pred_reg = pred_reg;
            ls.pred_inv = pred_inv;
            ls.immediate_reload = immediate_reload;
            ls.initially_zero = initially_zero;
            ls.post_body_started = post_body_started;
            ls.dynlen = dynlen;
            ls.steady_ready = u8::from(steady_ready != 0 && tpl_steady_ok);
            ls.ph = ph;
            ls.post_body_pc = post_body_pc;
            ls.fetch_delay = fetch_delay;
            ls.t = t;
            ls.ilc = ilc;
            ls.final_iteration = final_iteration;
            ls.drain_end = drain_end;
            ls.first_post_body_cycle = first_post_body_cycle;
            ls.post_body_nop_remaining = post_body_nop_remaining;
            ls.tpl_in_cache = 0;
            ls.tpl_cache_slot = 0;
            ls.tpl_ptr = tpl_ptr;
        } else {
            let _ = read_sploop_tpl(r, None)?;
        }
    } else if let Some(cpu) = dst.as_deref_mut() {
        let ls: &mut C674xActiveLoop = &mut cpu.loop_state;
        ls.active = 0;
        ls.kind = 0;
        ls.ii = 0;
        ls.pred_reg = -1;
        ls.pred_inv = 0;
        ls.immediate_reload = 0;
        ls.initially_zero = 0;
        ls.post_body_started = 0;
        ls.dynlen = 0;
        ls.steady_ready = 0;
        ls.ph = 0;
        ls.post_body_pc = 0;
        ls.fetch_delay = 0;
        ls.t = 0;
        ls.ilc = 0;
        ls.final_iteration = 0;
        ls.drain_end = 0;
        ls.first_post_body_cycle = 0;
        ls.post_body_nop_remaining = 0;
        ls.tpl_in_cache = 0;
        ls.tpl_cache_slot = 0;
        ls.tpl_ptr = 0;
    }

    let bus_watch_write_lo = r.read_u32()?;
    let bus_watch_write_hi = r.read_u32()?;
    let bus_watch_write2_lo = r.read_u32()?;
    let bus_watch_write2_hi = r.read_u32()?;
    let bus_has_on_l2_write = r.read_bool()?;
    if let Some(cpu) = dst {
        cpu.bus_watch_write_lo = bus_watch_write_lo;
        cpu.bus_watch_write_hi = bus_watch_write_hi;
        cpu.bus_watch_write2_lo = bus_watch_write2_lo;
        cpu.bus_watch_write2_hi = bus_watch_write2_hi;
        cpu.bus_has_on_l2_write = usize::from(bus_has_on_l2_write);
        cpu.aot_active = 0;
        cpu.aot_code_page_mask = [0; crate::c674x::CODE_PG_WORDS];
        cpu.cache_invalidate();
    }
    Ok(())
}

fn write_dsp_fifo(w: &mut Writer<'_>, f: &DspFifo) -> Result<(), SnapshotError> {
    w.put_bytes(&f.buf)?;
    w.put_u8(f.head)?;
    w.put_u8(f.tail)?;
    w.put_u8(f.count)?;
    Ok(())
}

fn read_dsp_fifo(r: &mut Reader<'_>) -> Result<DspFifo, SnapshotError> {
    let mut buf = [0u8; DSP_UART_FIFO_CAP];
    r.read_u8_array(Some(&mut buf))?;
    let head = r.read_u8()?;
    let tail = r.read_u8()?;
    let count = r.read_u8()?;
    if usize::from(head) >= DSP_UART_FIFO_CAP
        || usize::from(tail) >= DSP_UART_FIFO_CAP
        || usize::from(count) > DSP_UART_FIFO_CAP
    {
        return Err(SnapshotError::InvalidData);
    }
    Ok(DspFifo {
        buf,
        head,
        tail,
        count,
    })
}

fn write_dsp_profile(w: &mut Writer<'_>, p: &DspProfile) -> Result<(), SnapshotError> {
    w.put_u64(p.int5_count)?;
    w.put_u64(p.int5_cycles_min)?;
    w.put_u64(p.int5_cycles_max)?;
    w.put_u64(p.int5_cycles_sum)?;
    w.put_u64(p.int5_overruns)?;
    w.put_u64(p.frame4ms_count)?;
    w.put_u64(p.frame4ms_active_min)?;
    w.put_u64(p.frame4ms_active_max)?;
    w.put_u64(p.frame4ms_active_sum)?;
    w.put_u64(p.frame4ms_overruns)?;
    w.put_u64(p.gp1_0_high_cycles)?;
    w.put_u64(p.gp1_1_high_cycles)?;
    w.put_u64(p.gp1_0_pulse_count)?;
    w.put_u64(p.gp1_0_cycles_min)?;
    w.put_u64(p.gp1_0_cycles_max)?;
    w.put_u64(p.gp1_0_cycles_sum)?;
    w.put_u64(p.gp1_1_pulse_count)?;
    w.put_u64(p.gp1_1_cycles_min)?;
    w.put_u64(p.gp1_1_cycles_max)?;
    w.put_u64(p.gp1_1_cycles_sum)?;
    w.put_bool(p.in_int5)?;
    w.put_u8(p.irq_depth)?;
    w.put_u8(p.int5_depth)?;
    w.put_bool(p.gp1_0_active)?;
    w.put_bool(p.gp1_1_active)?;
    w.put_bool(p.finalized)?;
    w.put_u64(p.int5_start_cycle)?;
    w.put_u64(p.dma_tick_count)?;
    w.put_u64(p.frame4ms_window_cycle_start)?;
    w.put_u64(p.frame4ms_window_active_start)?;
    w.put_u64(p.frame4ms_window_audio_overruns_start)?;
    w.put_u64(p.gp1_last_cycle)?;
    w.put_u64(p.gp1_0_rise_cycle)?;
    w.put_u64(p.gp1_1_rise_cycle)?;
    Ok(())
}

fn read_dsp_profile(r: &mut Reader<'_>) -> Result<DspProfile, SnapshotError> {
    Ok(DspProfile {
        int5_count: r.read_u64()?,
        int5_cycles_min: r.read_u64()?,
        int5_cycles_max: r.read_u64()?,
        int5_cycles_sum: r.read_u64()?,
        int5_overruns: r.read_u64()?,
        frame4ms_count: r.read_u64()?,
        frame4ms_active_min: r.read_u64()?,
        frame4ms_active_max: r.read_u64()?,
        frame4ms_active_sum: r.read_u64()?,
        frame4ms_overruns: r.read_u64()?,
        gp1_0_high_cycles: r.read_u64()?,
        gp1_1_high_cycles: r.read_u64()?,
        gp1_0_pulse_count: r.read_u64()?,
        gp1_0_cycles_min: r.read_u64()?,
        gp1_0_cycles_max: r.read_u64()?,
        gp1_0_cycles_sum: r.read_u64()?,
        gp1_1_pulse_count: r.read_u64()?,
        gp1_1_cycles_min: r.read_u64()?,
        gp1_1_cycles_max: r.read_u64()?,
        gp1_1_cycles_sum: r.read_u64()?,
        in_int5: r.read_bool()?,
        irq_depth: r.read_u8()?,
        int5_depth: r.read_u8()?,
        gp1_0_active: r.read_bool()?,
        gp1_1_active: r.read_bool()?,
        finalized: r.read_bool()?,
        int5_start_cycle: r.read_u64()?,
        dma_tick_count: r.read_u64()?,
        frame4ms_window_cycle_start: r.read_u64()?,
        frame4ms_window_active_start: r.read_u64()?,
        frame4ms_window_audio_overruns_start: r.read_u64()?,
        gp1_last_cycle: r.read_u64()?,
        gp1_0_rise_cycle: r.read_u64()?,
        gp1_1_rise_cycle: r.read_u64()?,
    })
}

#[allow(clippy::too_many_lines)]
fn write_dsp_board_state(w: &mut Writer<'_>, st: &DspBoardState) -> Result<(), SnapshotError> {
    w.put_bytes(&st.l2_ram[..])?;
    w.put_u32_slice(&st.intc_evtflag)?;
    w.put_u32_slice(&st.intc_evtmask)?;
    w.put_u32_slice(&st.intc_mux)?;
    w.put_u64_slice(&st.wakeups)?;

    w.put_u32(st.pdccmd)?;
    w.put_u64(st.megpd_sleep_cycles)?;
    w.put_u64(st.idle_entries)?;
    w.put_u64(st.megpd_idle_entries)?;
    w.put_bool(st.idle_megpd_armed)?;

    w.put_u32_slice(&st.edma_regs[..])?;
    w.put_u32_slice(&st.edma_param[..])?;
    w.put_u32(st.edma_eer)?;
    w.put_u32(st.edma_ier)?;
    w.put_u32(st.edma_ipr)?;
    w.put_u32(st.edma_emr)?;

    w.put_u32_slice(&st.psc0_mdctl)?;
    w.put_u32_slice(&st.psc0_mdstat)?;
    w.put_u32_slice(&st.psc1_mdctl)?;
    w.put_u32_slice(&st.psc1_mdstat)?;
    w.put_u32_slice(&st.pllc0_regs)?;
    w.put_u32_slice(&st.syscfg0_regs)?;

    write_dsp_fifo(w, &st.uart_rx)?;
    write_dsp_fifo(w, &st.uart_tx)?;
    w.put_u32(st.uart_ier)?;
    w.put_u32(st.uart_fcr)?;
    w.put_u32(st.uart_lcr)?;
    w.put_u32(st.uart_mcr)?;
    w.put_u32(st.uart_dll)?;
    w.put_u32(st.uart_dlh)?;
    w.put_u32(st.uart_pwremu)?;
    w.put_u32(st.uart_mdr)?;
    w.put_bool(st.uart_tx_busy)?;
    w.put_bool(st.uart_tx_int_pending)?;
    w.put_u64(st.next_uart_tx_done_cycle)?;
    w.put_u64(st.uart_tx_count)?;
    w.put_u64(st.uart_rx_count)?;
    let ucmd_n = usize::from(st.uart_cmd_count).min(DSP_UART_MAX_CMDS);
    w.put_u8(ucmd_n as u8)?;
    w.put_i8(st.active_uart_cmd)?;
    w.put_u8(st.next_uart_cmd)?;
    w.put_u64(st.next_uart_cmd_inject_cycle)?;
    w.put_u64(st.uart_max_reply_latency_cycles)?;
    for cmd in &st.uart_cmds[..ucmd_n] {
        w.put_bytes(&cmd.label)?;
        w.put_bytes(&cmd.tx)?;
        w.put_u8(cmd.tx_len)?;
        w.put_u8(cmd.expected_reply)?;
        w.put_bytes(&cmd.reply)?;
        w.put_u8(cmd.reply_len)?;
        w.put_i64(cmd.sent_cycle)?;
        w.put_i64(cmd.first_reply_cycle)?;
        w.put_i64(cmd.last_reply_cycle)?;
    }

    let tcmd_n = usize::from(st.timed_cmd_count).min(DSP_TIMED_CMD_MAX);
    w.put_u8(tcmd_n as u8)?;
    w.put_u8(st.timed_cmd_next)?;
    w.put_u64(st.timed_cmds_injected)?;
    w.put_u64(st.next_timed_cmd_cycle)?;
    w.put_u64(st.timed_cmd_settle_until_cycle)?;
    w.put_u64(st.timed_cmd_settle_until_int5)?;
    for tc in &st.timed_cmds[..tcmd_n] {
        w.put_u64(tc.trigger_cycle)?;
        w.put_bytes(&tc.bytes)?;
        w.put_u8(tc.len)?;
        w.put_bool(tc.injected)?;
    }

    w.put_u32_slice(&st.mcasp_regs[..])?;
    w.put_u32(st.mcasp_gblctl)?;
    w.put_u32(st.mcasp_rstat)?;
    w.put_u32(st.mcasp_xstat)?;
    w.put_bool(st.audio_stream_started)?;
    w.put_u64(st.next_audio_cycle)?;
    w.put_u64(st.int5_frames)?;
    w.put_u64(st.audio_frames_published)?;
    w.put_u64(st.audio_frames_consumed)?;
    w.put_u64(st.audio_frame_overruns)?;
    w.put_u64(st.tx_audio_blocks)?;
    w.put_u64(st.tx_audio_checksum)?;
    w.put_u64(st.rx_sample_counter)?;

    w.put_u32_slice(&st.gpio_regs)?;
    w.put_u32(st.gpio_out01)?;
    w.put_u32(st.gpio_in01)?;
    w.put_u32(st.gpio_out67)?;
    w.put_u32(st.gpio_in67)?;
    w.put_bool(st.tx_toggle_enabled)?;
    w.put_i64(st.tx_toggle_start_int5)?;
    w.put_i64(st.tx_toggle_end_int5)?;
    w.put_bool(st.tx_active_observed)?;
    w.put_bool(st.rx_return_observed)?;

    w.put_u16_slice(&st.epwm_regs)?;
    w.put_u64(st.epwm_cmpb_writes)?;
    w.put_u16(st.epwm_cmpb_last)?;

    w.put_u32_slice(&st.timer2_regs)?;
    w.put_u64(st.timer2_prescale)?;
    w.put_u64(st.next_timer2_cycle)?;

    w.put_u32_slice(&st.spi1_regs)?;
    w.put_u32(st.spi1_buf)?;
    w.put_u32(st.spi1_intvec1)?;
    w.put_u64(st.next_spi1_cycle)?;
    w.put_u64(st.spi1_transfers)?;
    w.put_u64(st.spi1_steady_transfers)?;
    w.put_i64(st.spi1_first_steady_cycle)?;
    w.put_i64(st.spi1_last_steady_cycle)?;
    w.put_u64(st.int7_wakeups)?;
    w.put_u32(st.mock_adc_sample)?;

    let dvs_n = (st.dvs_store_count as usize).min(DSP_DVS_STORE_CAP);
    w.put_u32(dvs_n as u32)?;
    for entry in &st.dvs_store[..dvs_n] {
        w.put_u32(entry.addr)?;
        w.put_u8(entry.val)?;
        w.put_bool(entry.valid)?;
    }
    w.put_bool(st.dvs_cfi_enabled)?;
    w.put_u8(st.dvs_cfi_state as u8)?;
    w.put_u8(st.dvs_cfi_wbuf_expected)?;
    w.put_u8(st.dvs_cfi_wbuf_loaded)?;
    w.put_u32(st.dvs_cfi_sector_base)?;
    w.put_u32(st.dvs_cfi_wbuf_page_base)?;
    w.put_u32_slice(&st.dvs_cfi_wbuf_addr)?;
    w.put_u16_slice(&st.dvs_cfi_wbuf_data)?;
    w.put_u64(st.dvs_cfi_sectors_erased)?;
    w.put_u64(st.dvs_cfi_wbuf_programs)?;
    w.put_u64(st.emifa_writes)?;
    w.put_u64(st.emifa_sbl_faults)?;

    w.put_bool(st.dvs_flash_guard)?;
    w.put_u8(st.dvs_guard_trip as u8)?;
    w.put_u32(st.dvs_guard_pc)?;
    w.put_u32(st.dvs_guard_addr)?;
    w.put_u32_slice(&st.dvs_writer_pcs)?;
    w.put_u8(st.dvs_writer_pc_count)?;
    w.put_u64(st.dvs_state_init_writes)?;
    w.put_u64(st.dvs_state_unexpected_writes)?;

    write_dsp_profile(w, &st.profile)?;

    w.put_u64(st.max_cycles)?;
    w.put_i64(st.target_min_int5)?;
    w.put_bool(st.reached_main)?;
    w.put_i64(st.reached_main_cycle)?;
    w.put_bool(st.stop_on_breakpoint)?;
    w.put_u32(st.breakpoint_pc)?;
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn read_dsp_board_state(
    r: &mut Reader<'_>,
    mut dst: Option<&mut DspBoardState>,
) -> Result<(), SnapshotError> {
    let l2 = r.take_bytes(DSP_L2_SIZE)?;
    if let Some(st) = dst.as_deref_mut() {
        st.l2_ram.copy_from_slice(l2);
    }
    r.read_u32_slice(dst.as_deref_mut().map(|s| &mut s.intc_evtflag[..]), 4)?;
    r.read_u32_slice(dst.as_deref_mut().map(|s| &mut s.intc_evtmask[..]), 4)?;
    r.read_u32_slice(dst.as_deref_mut().map(|s| &mut s.intc_mux[..]), 4)?;
    r.read_u64_slice(dst.as_deref_mut().map(|s| &mut s.wakeups[..]), 16)?;

    let pdccmd = r.read_u32()?;
    let megpd_sleep_cycles = r.read_u64()?;
    let idle_entries = r.read_u64()?;
    let megpd_idle_entries = r.read_u64()?;
    let idle_megpd_armed = r.read_bool()?;

    r.read_u32_slice(dst.as_deref_mut().map(|s| &mut s.edma_regs[..]), 0x1000)?;
    r.read_u32_slice(dst.as_deref_mut().map(|s| &mut s.edma_param[..]), 128 * 8)?;
    let edma_eer = r.read_u32()?;
    let edma_ier = r.read_u32()?;
    let edma_ipr = r.read_u32()?;
    let edma_emr = r.read_u32()?;

    r.read_u32_slice(dst.as_deref_mut().map(|s| &mut s.psc0_mdctl[..]), 32)?;
    r.read_u32_slice(dst.as_deref_mut().map(|s| &mut s.psc0_mdstat[..]), 32)?;
    r.read_u32_slice(dst.as_deref_mut().map(|s| &mut s.psc1_mdctl[..]), 32)?;
    r.read_u32_slice(dst.as_deref_mut().map(|s| &mut s.psc1_mdstat[..]), 32)?;
    r.read_u32_slice(dst.as_deref_mut().map(|s| &mut s.pllc0_regs[..]), 128)?;
    r.read_u32_slice(dst.as_deref_mut().map(|s| &mut s.syscfg0_regs[..]), 128)?;

    let uart_rx = read_dsp_fifo(r)?;
    let uart_tx = read_dsp_fifo(r)?;
    let uart_ier = r.read_u32()?;
    let uart_fcr = r.read_u32()?;
    let uart_lcr = r.read_u32()?;
    let uart_mcr = r.read_u32()?;
    let uart_dll = r.read_u32()?;
    let uart_dlh = r.read_u32()?;
    let uart_pwremu = r.read_u32()?;
    let uart_mdr = r.read_u32()?;
    let uart_tx_busy = r.read_bool()?;
    let uart_tx_int_pending = r.read_bool()?;
    let next_uart_tx_done_cycle = r.read_u64()?;
    let uart_tx_count = r.read_u64()?;
    let uart_rx_count = r.read_u64()?;
    let uart_cmd_count = r.read_u8()?;
    let active_uart_cmd = r.read_i8()?;
    let next_uart_cmd = r.read_u8()?;
    let next_uart_cmd_inject_cycle = r.read_u64()?;
    let uart_max_reply_latency_cycles = r.read_u64()?;
    if usize::from(uart_cmd_count) > DSP_UART_MAX_CMDS {
        return Err(SnapshotError::InvalidData);
    }
    if let Some(st) = dst.as_deref_mut() {
        st.uart_cmds = [DspUartCmd::default(); DSP_UART_MAX_CMDS];
    }
    for i in 0..usize::from(uart_cmd_count) {
        let mut label = [0u8; 32];
        r.read_u8_array(Some(&mut label))?;
        let mut tx = [0u8; DSP_UART_CMD_BYTES];
        r.read_u8_array(Some(&mut tx))?;
        let tx_len = r.read_u8()?;
        let expected_reply = r.read_u8()?;
        let mut reply = [0u8; DSP_UART_CMD_BYTES];
        r.read_u8_array(Some(&mut reply))?;
        let reply_len = r.read_u8()?;
        let sent_cycle = r.read_i64()?;
        let first_reply_cycle = r.read_i64()?;
        let last_reply_cycle = r.read_i64()?;
        if usize::from(tx_len) > DSP_UART_CMD_BYTES || usize::from(reply_len) > DSP_UART_CMD_BYTES {
            return Err(SnapshotError::InvalidData);
        }
        if let Some(st) = dst.as_deref_mut() {
            st.uart_cmds[i] = DspUartCmd {
                label,
                tx,
                tx_len,
                expected_reply,
                reply,
                reply_len,
                sent_cycle,
                first_reply_cycle,
                last_reply_cycle,
            };
        }
    }

    let timed_cmd_count = r.read_u8()?;
    let timed_cmd_next = r.read_u8()?;
    let timed_cmds_injected = r.read_u64()?;
    let next_timed_cmd_cycle = r.read_u64()?;
    let timed_cmd_settle_until_cycle = r.read_u64()?;
    let timed_cmd_settle_until_int5 = r.read_u64()?;
    if usize::from(timed_cmd_count) > DSP_TIMED_CMD_MAX {
        return Err(SnapshotError::InvalidData);
    }
    if let Some(st) = dst.as_deref_mut() {
        st.timed_cmds = [DspTimedCmd::default(); DSP_TIMED_CMD_MAX];
    }
    for i in 0..usize::from(timed_cmd_count) {
        let trigger_cycle = r.read_u64()?;
        let mut bytes = [0u8; DSP_UART_CMD_BYTES];
        r.read_u8_array(Some(&mut bytes))?;
        let len = r.read_u8()?;
        let injected = r.read_bool()?;
        if usize::from(len) > DSP_UART_CMD_BYTES {
            return Err(SnapshotError::InvalidData);
        }
        if let Some(st) = dst.as_deref_mut() {
            st.timed_cmds[i] = DspTimedCmd {
                trigger_cycle,
                bytes,
                len,
                injected,
            };
        }
    }

    r.read_u32_slice(dst.as_deref_mut().map(|s| &mut s.mcasp_regs[..]), 0x500)?;
    let mcasp_gblctl = r.read_u32()?;
    let mcasp_rstat = r.read_u32()?;
    let mcasp_xstat = r.read_u32()?;
    let audio_stream_started = r.read_bool()?;
    let next_audio_cycle = r.read_u64()?;
    let int5_frames = r.read_u64()?;
    let audio_frames_published = r.read_u64()?;
    let audio_frames_consumed = r.read_u64()?;
    let audio_frame_overruns = r.read_u64()?;
    let tx_audio_blocks = r.read_u64()?;
    let tx_audio_checksum = r.read_u64()?;
    let rx_sample_counter = r.read_u64()?;

    r.read_u32_slice(dst.as_deref_mut().map(|s| &mut s.gpio_regs[..]), 64)?;
    let gpio_out01 = r.read_u32()?;
    let gpio_in01 = r.read_u32()?;
    let gpio_out67 = r.read_u32()?;
    let gpio_in67 = r.read_u32()?;
    let tx_toggle_enabled = r.read_bool()?;
    let tx_toggle_start_int5 = r.read_i64()?;
    let tx_toggle_end_int5 = r.read_i64()?;
    let tx_active_observed = r.read_bool()?;
    let rx_return_observed = r.read_bool()?;

    r.read_u16_slice(dst.as_deref_mut().map(|s| &mut s.epwm_regs[..]), 64)?;
    let epwm_cmpb_writes = r.read_u64()?;
    let epwm_cmpb_last = r.read_u16()?;

    r.read_u32_slice(dst.as_deref_mut().map(|s| &mut s.timer2_regs[..]), 32)?;
    let timer2_prescale = r.read_u64()?;
    let next_timer2_cycle = r.read_u64()?;

    r.read_u32_slice(dst.as_deref_mut().map(|s| &mut s.spi1_regs[..]), 32)?;
    let spi1_buf = r.read_u32()?;
    let spi1_intvec1 = r.read_u32()?;
    let next_spi1_cycle = r.read_u64()?;
    let spi1_transfers = r.read_u64()?;
    let spi1_steady_transfers = r.read_u64()?;
    let spi1_first_steady_cycle = r.read_i64()?;
    let spi1_last_steady_cycle = r.read_i64()?;
    let int7_wakeups = r.read_u64()?;
    let mock_adc_sample = r.read_u32()?;

    let dvs_store_count = r.read_u32()?;
    if (dvs_store_count as usize) > DSP_DVS_STORE_CAP {
        return Err(SnapshotError::InvalidData);
    }
    if let Some(st) = dst.as_deref_mut() {
        st.dvs_store = [DspDvsByte::default(); DSP_DVS_STORE_CAP];
    }
    for i in 0..(dvs_store_count as usize) {
        let addr = r.read_u32()?;
        let val = r.read_u8()?;
        let valid = r.read_bool()?;
        if let Some(st) = dst.as_deref_mut() {
            st.dvs_store[i] = DspDvsByte { addr, val, valid };
        }
    }
    let dvs_cfi_enabled = r.read_bool()?;
    let dvs_cfi_state = cfi_state_from_u8(r.read_u8()?)?;
    let dvs_cfi_wbuf_expected = r.read_u8()?;
    let dvs_cfi_wbuf_loaded = r.read_u8()?;
    let dvs_cfi_sector_base = r.read_u32()?;
    let dvs_cfi_wbuf_page_base = r.read_u32()?;
    let mut dvs_cfi_wbuf_addr = [0u32; DSP_CFI_WBUF_MAX];
    r.read_u32_slice(Some(&mut dvs_cfi_wbuf_addr), DSP_CFI_WBUF_MAX)?;
    let mut dvs_cfi_wbuf_data = [0u16; DSP_CFI_WBUF_MAX];
    r.read_u16_slice(Some(&mut dvs_cfi_wbuf_data), DSP_CFI_WBUF_MAX)?;
    let dvs_cfi_sectors_erased = r.read_u64()?;
    let dvs_cfi_wbuf_programs = r.read_u64()?;
    let emifa_writes = r.read_u64()?;
    let emifa_sbl_faults = r.read_u64()?;

    let dvs_flash_guard = r.read_bool()?;
    let dvs_guard_trip = DspGuardTrip::from_u8(r.read_u8()?).ok_or(SnapshotError::InvalidData)?;
    let dvs_guard_pc = r.read_u32()?;
    let dvs_guard_addr = r.read_u32()?;
    let mut dvs_writer_pcs = [0u32; DSP_MAX_GUARD_PCS];
    r.read_u32_slice(Some(&mut dvs_writer_pcs), DSP_MAX_GUARD_PCS)?;
    let dvs_writer_pc_count = r.read_u8()?;
    if usize::from(dvs_writer_pc_count) > DSP_MAX_GUARD_PCS {
        return Err(SnapshotError::InvalidData);
    }
    let dvs_state_init_writes = r.read_u64()?;
    let dvs_state_unexpected_writes = r.read_u64()?;

    let profile = read_dsp_profile(r)?;

    let max_cycles = r.read_u64()?;
    let target_min_int5 = r.read_i64()?;
    let reached_main = r.read_bool()?;
    let reached_main_cycle = r.read_i64()?;
    let stop_on_breakpoint = r.read_bool()?;
    let breakpoint_pc = r.read_u32()?;

    if let Some(st) = dst {
        st.pdccmd = pdccmd;
        st.megpd_sleep_cycles = megpd_sleep_cycles;
        st.idle_entries = idle_entries;
        st.megpd_idle_entries = megpd_idle_entries;
        st.idle_megpd_armed = idle_megpd_armed;
        st.edma_eer = edma_eer;
        st.edma_ier = edma_ier;
        st.edma_ipr = edma_ipr;
        st.edma_emr = edma_emr;
        st.uart_rx = uart_rx;
        st.uart_tx = uart_tx;
        st.uart_ier = uart_ier;
        st.uart_fcr = uart_fcr;
        st.uart_lcr = uart_lcr;
        st.uart_mcr = uart_mcr;
        st.uart_dll = uart_dll;
        st.uart_dlh = uart_dlh;
        st.uart_pwremu = uart_pwremu;
        st.uart_mdr = uart_mdr;
        st.uart_tx_busy = uart_tx_busy;
        st.uart_tx_int_pending = uart_tx_int_pending;
        st.next_uart_tx_done_cycle = next_uart_tx_done_cycle;
        st.uart_tx_count = uart_tx_count;
        st.uart_rx_count = uart_rx_count;
        st.uart_cmd_count = uart_cmd_count;
        st.active_uart_cmd = active_uart_cmd;
        st.next_uart_cmd = next_uart_cmd;
        st.next_uart_cmd_inject_cycle = next_uart_cmd_inject_cycle;
        st.uart_max_reply_latency_cycles = uart_max_reply_latency_cycles;
        st.timed_cmd_count = timed_cmd_count;
        st.timed_cmd_next = timed_cmd_next;
        st.timed_cmds_injected = timed_cmds_injected;
        st.next_timed_cmd_cycle = next_timed_cmd_cycle;
        st.timed_cmd_settle_until_cycle = timed_cmd_settle_until_cycle;
        st.timed_cmd_settle_until_int5 = timed_cmd_settle_until_int5;
        st.mcasp_gblctl = mcasp_gblctl;
        st.mcasp_rstat = mcasp_rstat;
        st.mcasp_xstat = mcasp_xstat;
        st.audio_stream_started = audio_stream_started;
        st.next_audio_cycle = next_audio_cycle;
        st.int5_frames = int5_frames;
        st.audio_frames_published = audio_frames_published;
        st.audio_frames_consumed = audio_frames_consumed;
        st.audio_frame_overruns = audio_frame_overruns;
        st.tx_audio_blocks = tx_audio_blocks;
        st.tx_audio_checksum = tx_audio_checksum;
        st.rx_sample_counter = rx_sample_counter;
        st.gpio_out01 = gpio_out01;
        st.gpio_in01 = gpio_in01;
        st.gpio_out67 = gpio_out67;
        st.gpio_in67 = gpio_in67;
        st.tx_toggle_enabled = tx_toggle_enabled;
        st.tx_toggle_start_int5 = tx_toggle_start_int5;
        st.tx_toggle_end_int5 = tx_toggle_end_int5;
        st.tx_active_observed = tx_active_observed;
        st.rx_return_observed = rx_return_observed;
        st.epwm_cmpb_writes = epwm_cmpb_writes;
        st.epwm_cmpb_last = epwm_cmpb_last;
        st.timer2_prescale = timer2_prescale;
        st.next_timer2_cycle = next_timer2_cycle;
        st.spi1_buf = spi1_buf;
        st.spi1_intvec1 = spi1_intvec1;
        st.next_spi1_cycle = next_spi1_cycle;
        st.spi1_transfers = spi1_transfers;
        st.spi1_steady_transfers = spi1_steady_transfers;
        st.spi1_first_steady_cycle = spi1_first_steady_cycle;
        st.spi1_last_steady_cycle = spi1_last_steady_cycle;
        st.int7_wakeups = int7_wakeups;
        st.mock_adc_sample = mock_adc_sample;
        st.dvs_store_count = dvs_store_count;
        st.dvs_cfi_enabled = dvs_cfi_enabled;
        st.dvs_cfi_state = dvs_cfi_state;
        st.dvs_cfi_wbuf_expected = dvs_cfi_wbuf_expected;
        st.dvs_cfi_wbuf_loaded = dvs_cfi_wbuf_loaded;
        st.dvs_cfi_sector_base = dvs_cfi_sector_base;
        st.dvs_cfi_wbuf_page_base = dvs_cfi_wbuf_page_base;
        st.dvs_cfi_wbuf_addr = dvs_cfi_wbuf_addr;
        st.dvs_cfi_wbuf_data = dvs_cfi_wbuf_data;
        st.dvs_cfi_sectors_erased = dvs_cfi_sectors_erased;
        st.dvs_cfi_wbuf_programs = dvs_cfi_wbuf_programs;
        st.emifa_writes = emifa_writes;
        st.emifa_sbl_faults = emifa_sbl_faults;
        st.dvs_flash_guard = dvs_flash_guard;
        st.dvs_guard_trip = dvs_guard_trip;
        st.dvs_guard_pc = dvs_guard_pc;
        st.dvs_guard_addr = dvs_guard_addr;
        st.dvs_writer_pcs = dvs_writer_pcs;
        st.dvs_writer_pc_count = dvs_writer_pc_count;
        st.dvs_state_init_writes = dvs_state_init_writes;
        st.dvs_state_unexpected_writes = dvs_state_unexpected_writes;
        st.profile = profile;
        st.max_cycles = max_cycles;
        st.target_min_int5 = target_min_int5;
        st.reached_main = reached_main;
        st.reached_main_cycle = reached_main_cycle;
        st.stop_on_breakpoint = stop_on_breakpoint;
        st.breakpoint_pc = breakpoint_pc;
    }
    Ok(())
}

fn write_dsp_board(w: &mut Writer<'_>, dsp: &DspBoard) -> Result<(), SnapshotError> {
    write_c674x_cpu(w, &dsp.cpu)?;
    write_dsp_board_state(w, &dsp.state)?;
    Ok(())
}

fn read_dsp_board(r: &mut Reader<'_>, dst: Option<&mut DspBoard>) -> Result<(), SnapshotError> {
    if let Some(dsp) = dst {
        read_c674x_cpu(r, Some(&mut dsp.cpu))?;
        read_dsp_board_state(r, Some(&mut dsp.state))?;
    } else {
        read_c674x_cpu(r, None)?;
        read_dsp_board_state(r, None)?;
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn write_board_payload(w: &mut Writer<'_>, board: &Board) -> Result<(), SnapshotError> {
    write_h8sx_cpu(w, &board.main_cpu)?;
    write_h8sx_cpu(w, &board.panel_cpu)?;
    write_mcu_state(w, &board.main_mcu)?;
    write_mcu_state(w, &board.panel_mcu)?;
    write_fram(w, &board.fram)?;
    write_dsp_mock(w, &board.dsp_mock)?;
    write_fc50(w, &board.fc50)?;
    write_atas(w, &board.atas)?;
    write_sci(w, &board.main_sci5)?;
    write_sci(w, &board.panel_sci4)?;
    write_sci(w, &board.main_sci2)?;
    write_sci(w, &board.main_sci4)?;
    write_sci(w, &board.main_sci6)?;

    w.put_bytes(&board.cat_out)?;
    w.put_u16(board.cat_out_head)?;
    w.put_u16(board.cat_out_tail)?;
    w.put_u16(board.cat_out_count)?;

    w.put_u32(board.key_mask)?;
    w.put_bool(board.mic_ptt)?;
    w.put_bool(board.data_ptt)?;
    w.put_bool(board.cw_dot)?;
    w.put_bool(board.cw_dash)?;
    w.put_bool(board.tx_req)?;
    w.put_bool(board.dc_power_good)?;

    w.put_u16(board.enc1_count)?;
    w.put_u16(board.enc2_count)?;
    w.put_u16(board.enc3_count)?;

    w.put_u8(board.adc_alc)?;
    w.put_u8(board.adc_rev_power)?;
    w.put_u8(board.adc_fwd_power)?;
    w.put_u8(board.adc_fm_smeter)?;
    w.put_u8(board.adc_id_current)?;
    w.put_u8(board.adc_vdd)?;
    w.put_u8(board.adc_rem)?;
    w.put_u8(board.panel_adc_an0)?;
    w.put_bool(board.rf_scope_enabled)?;
    if let Some(spec) = &board.rf_scope_override {
        w.put_bool(true)?;
        w.put_u32(spec.center_hz)?;
        w.put_u32(spec.span_hz)?;
        w.put_bytes(&spec.bins)?;
    } else {
        w.put_bool(false)?;
    }

    w.put_u64(board.sim_ms)?;
    w.put_u32(board.main_insns_per_slice)?;
    w.put_u32(board.panel_insns_per_slice)?;
    w.put_u32(board.slices_per_ms)?;
    w.put_u32(board.lcd_write_count)?;
    w.put_bool(board.main_tpu0_pending)?;
    w.put_bool(board.panel_tpu3_pending)?;
    w.put_bool(board.fast_bus_enabled)?;

    w.put_u32(board.dsp_entry_pc)?;
    w.put_bool(board.dsp_in_reset)?;
    w.put_u8(board.dsp_f0_pending)?;
    w.put_bool(board.dsp_rx_unmuted)?;
    w.put_u8(board.dsp_sync_slices)?;
    w.put_u64(board.dsp_target_cycles)?;

    if let Some(dsp) = board.dsp.as_deref() {
        write_dsp_board(w, dsp)?;
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn read_board_payload(
    r: &mut Reader<'_>,
    has_dsp: bool,
    mut dst: Option<&mut Board>,
) -> Result<(), SnapshotError> {
    read_h8sx_cpu(r, dst.as_deref_mut().map(|b| &mut b.main_cpu))?;
    read_h8sx_cpu(r, dst.as_deref_mut().map(|b| &mut b.panel_cpu))?;
    read_mcu_state(r, dst.as_deref_mut().map(|b| &mut b.main_mcu))?;
    read_mcu_state(r, dst.as_deref_mut().map(|b| &mut b.panel_mcu))?;
    read_fram(r, dst.as_deref_mut().map(|b| &mut b.fram))?;
    read_dsp_mock(r, dst.as_deref_mut().map(|b| &mut b.dsp_mock))?;
    read_fc50(r, dst.as_deref_mut().map(|b| &mut b.fc50))?;
    read_atas(r, dst.as_deref_mut().map(|b| &mut b.atas))?;
    read_sci(r, dst.as_deref_mut().map(|b| &mut b.main_sci5))?;
    read_sci(r, dst.as_deref_mut().map(|b| &mut b.panel_sci4))?;
    read_sci(r, dst.as_deref_mut().map(|b| &mut b.main_sci2))?;
    read_sci(r, dst.as_deref_mut().map(|b| &mut b.main_sci4))?;
    read_sci(r, dst.as_deref_mut().map(|b| &mut b.main_sci6))?;

    let cat_out = r.take_bytes(CAT_FIFO_SIZE)?;
    let cat_out_head = r.read_u16()?;
    let cat_out_tail = r.read_u16()?;
    let cat_out_count = r.read_u16()?;
    if usize::from(cat_out_head) >= CAT_FIFO_SIZE
        || usize::from(cat_out_tail) >= CAT_FIFO_SIZE
        || usize::from(cat_out_count) > CAT_FIFO_SIZE
    {
        return Err(SnapshotError::InvalidData);
    }

    let key_mask = r.read_u32()?;
    let mic_ptt = r.read_bool()?;
    let data_ptt = r.read_bool()?;
    let cw_dot = r.read_bool()?;
    let cw_dash = r.read_bool()?;
    let tx_req = r.read_bool()?;
    let dc_power_good = r.read_bool()?;

    let enc1_count = r.read_u16()?;
    let enc2_count = r.read_u16()?;
    let enc3_count = r.read_u16()?;

    let adc_alc = r.read_u8()?;
    let adc_rev_power = r.read_u8()?;
    let adc_fwd_power = r.read_u8()?;
    let adc_fm_smeter = r.read_u8()?;
    let adc_id_current = r.read_u8()?;
    let adc_vdd = r.read_u8()?;
    let adc_rem = r.read_u8()?;
    let panel_adc_an0 = r.read_u8()?;
    let rf_scope_enabled = r.read_bool()?;
    let rf_scope_override = if r.read_bool()? {
        let center_hz = r.read_u32()?;
        let span_hz = r.read_u32()?;
        let mut bins = [0u8; 64];
        r.read_u8_array(Some(&mut bins))?;
        Some(RfScopeSpectrum {
            center_hz,
            span_hz,
            bins,
        })
    } else {
        None
    };

    let sim_ms = r.read_u64()?;
    let main_insns_per_slice = r.read_u32()?;
    let panel_insns_per_slice = r.read_u32()?;
    let slices_per_ms = r.read_u32()?;
    let lcd_write_count = r.read_u32()?;
    let main_tpu0_pending = r.read_bool()?;
    let panel_tpu3_pending = r.read_bool()?;
    let fast_bus_enabled = r.read_bool()?;

    let dsp_entry_pc = r.read_u32()?;
    let dsp_in_reset = r.read_bool()?;
    let dsp_f0_pending = r.read_u8()?;
    let dsp_rx_unmuted = r.read_bool()?;
    let dsp_sync_slices = r.read_u8()?;
    let dsp_target_cycles = r.read_u64()?;

    if let Some(b) = dst.as_deref_mut() {
        b.cat_out.copy_from_slice(cat_out);
        b.cat_out_head = cat_out_head;
        b.cat_out_tail = cat_out_tail;
        b.cat_out_count = cat_out_count;
        b.key_mask = key_mask;
        b.mic_ptt = mic_ptt;
        b.data_ptt = data_ptt;
        b.cw_dot = cw_dot;
        b.cw_dash = cw_dash;
        b.tx_req = tx_req;
        b.dc_power_good = dc_power_good;
        b.enc1_count = enc1_count;
        b.enc2_count = enc2_count;
        b.enc3_count = enc3_count;
        b.adc_alc = adc_alc;
        b.adc_rev_power = adc_rev_power;
        b.adc_fwd_power = adc_fwd_power;
        b.adc_fm_smeter = adc_fm_smeter;
        b.adc_id_current = adc_id_current;
        b.adc_vdd = adc_vdd;
        b.adc_rem = adc_rem;
        b.panel_adc_an0 = panel_adc_an0;
        b.rf_scope_enabled = rf_scope_enabled;
        b.rf_scope_override = rf_scope_override;
        b.sim_ms = sim_ms;
        b.main_insns_per_slice = main_insns_per_slice;
        b.panel_insns_per_slice = panel_insns_per_slice;
        b.slices_per_ms = slices_per_ms;
        b.lcd_write_count = lcd_write_count;
        b.main_tpu0_pending = main_tpu0_pending;
        b.panel_tpu3_pending = panel_tpu3_pending;
        b.fast_bus_enabled = fast_bus_enabled;
        b.dsp_entry_pc = dsp_entry_pc;
        b.dsp_in_reset = dsp_in_reset;
        b.dsp_f0_pending = dsp_f0_pending;
        b.dsp_rx_unmuted = dsp_rx_unmuted;
        b.dsp_sync_slices = dsp_sync_slices;
        b.dsp_target_cycles = dsp_target_cycles;
    }

    if has_dsp {
        read_dsp_board(r, dst.and_then(|b| b.dsp.as_deref_mut()))?;
    }

    if r.remaining() != 0 {
        return Err(SnapshotError::TrailingBytes);
    }
    Ok(())
}

impl Board {
    /// Serializes this board's complete mutable dual- or tri-MCU state into `dst`,
    /// returning the number of bytes written.
    ///
    /// Performs zero heap allocations. External read-only flash ROMs
    /// (`main_mcu.flash`, `panel_mcu.flash`), host `audio_handler`, and optional
    /// flat `dvs_nor_buf` are excluded so callers load matching firmware before
    /// invoking [`Board::import_snapshot`].
    pub fn export_snapshot_into(&self, dst: &mut [u8]) -> Result<usize, SnapshotError> {
        if dst.len() < HEADER_BYTES {
            return Err(SnapshotError::BufferTooSmall);
        }
        let flags = if self.dsp.is_some() { FLAG_HAS_DSP } else { 0 };
        let payload_len = {
            let mut w = Writer::new(&mut dst[HEADER_BYTES..]);
            write_board_payload(&mut w, self)?;
            w.pos
        };
        let payload_len_u32 =
            u32::try_from(payload_len).map_err(|_| SnapshotError::BufferTooSmall)?;
        let checksum = crc32(&dst[HEADER_BYTES..HEADER_BYTES + payload_len]);

        dst[0..8].copy_from_slice(&SNAPSHOT_MAGIC);
        dst[8..12].copy_from_slice(&SNAPSHOT_SCHEMA_VERSION.to_le_bytes());
        dst[12..16].copy_from_slice(&flags.to_le_bytes());
        dst[16..20].copy_from_slice(&payload_len_u32.to_le_bytes());
        dst[20..24].copy_from_slice(&checksum.to_le_bytes());
        Ok(HEADER_BYTES + payload_len)
    }

    /// Allocates and returns a serialized snapshot of this board's complete mutable state.
    pub fn export_snapshot(&self) -> Result<Vec<u8>, SnapshotError> {
        let mut buf = vec![0u8; SNAPSHOT_MAX_BYTES];
        let len = self.export_snapshot_into(&mut buf)?;
        buf.truncate(len);
        Ok(buf)
    }

    /// Restores mutable dual- or tri-MCU state in place from a snapshot produced by
    /// [`Board::export_snapshot_into`] or [`Board::export_snapshot`].
    ///
    /// Preserves `main_mcu.flash`, `panel_mcu.flash`, the pointer-stable [`DspBoard`]
    /// box address, `audio_handler`, and `dvs_nor_buf`. Validates header, CRC-32,
    /// DSP attachment mode, and all bounds before mutating `self` (atomic on error).
    pub fn import_snapshot(&mut self, src: &[u8]) -> Result<(), SnapshotError> {
        if src.len() < HEADER_BYTES {
            return Err(SnapshotError::Truncated);
        }
        if src[0..8] != SNAPSHOT_MAGIC {
            return Err(SnapshotError::InvalidMagic);
        }
        let version = u32::from_le_bytes([src[8], src[9], src[10], src[11]]);
        if version != SNAPSHOT_SCHEMA_VERSION {
            return Err(SnapshotError::UnsupportedSchema(version));
        }
        let flags = u32::from_le_bytes([src[12], src[13], src[14], src[15]]);
        if (flags & !FLAG_HAS_DSP) != 0 {
            return Err(SnapshotError::InvalidData);
        }
        let has_dsp = (flags & FLAG_HAS_DSP) != 0;
        if has_dsp != self.dsp.is_some() {
            return Err(SnapshotError::DspAttachmentMismatch);
        }
        let payload_len = u32::from_le_bytes([src[16], src[17], src[18], src[19]]) as usize;
        let expected_crc = u32::from_le_bytes([src[20], src[21], src[22], src[23]]);
        let payload = &src[HEADER_BYTES..];
        if payload.len() < payload_len {
            return Err(SnapshotError::Truncated);
        }
        if payload.len() > payload_len {
            return Err(SnapshotError::TrailingBytes);
        }
        if crc32(payload) != expected_crc {
            return Err(SnapshotError::ChecksumMismatch);
        }

        // Pass 1: validate every enum discriminant and array bound before mutating `self`.
        let mut dry = Reader::new(payload);
        read_board_payload(&mut dry, has_dsp, None)?;

        // Pass 2: commit validated state atomically in place.
        let mut apply = Reader::new(payload);
        read_board_payload(&mut apply, has_dsp, Some(self))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::FLASH_SIZE;
    use crate::dsp_board::DSP_L2_BASE;
    use alloc::boxed::Box;

    fn put_be32(buf: &mut [u8], off: usize, val: u32) {
        buf[off..off + 4].copy_from_slice(&val.to_be_bytes());
    }

    fn build_synthetic_roms() -> (Box<[u8; FLASH_SIZE]>, Box<[u8; FLASH_SIZE]>) {
        let mut main_rom = crate::alloc_byte_array::<FLASH_SIZE>(0xff);
        let mut panel_rom = crate::alloc_byte_array::<FLASH_SIZE>(0xff);
        put_be32(&mut main_rom[..], 0, 0x0000_0400);
        put_be32(&mut main_rom[..], 88 * 4, 0x0000_0500);
        put_be32(&mut panel_rom[..], 0, 0x0000_0400);
        put_be32(&mut panel_rom[..], 101 * 4, 0x0000_0500);

        // Minimal MAIN loop incrementing RAM[0xff2100] and echoing CAT + 1
        let mcode: &[u8] = &[
            0x7a, 0x07, 0x00, 0xff, 0xbf, 0x00, // MOV.L #0xffbf00, ER7
            0x01, 0x7d, 0x48, 0x20, 0x00, 0xff, 0xff, 0x32, // release DRST (PI7=0)
            0x01, 0x7d, 0x48, 0x01, 0x00, 0xff, 0xff, 0xc4, // TPU0 TIER
            0x01, 0x7d, 0x48, 0x01, 0x00, 0xff, 0xff, 0xbc, // TSTR
            0x01, 0x41, 0x07, 0x00, // LDC #0, EXR
            // 0x0422: loop
            0x01, 0x80, // SLEEP
            0x5a, 0x00, 0x04, 0x22, // JMP 0x0422
        ];
        main_rom[0x0400..0x0400 + mcode.len()].copy_from_slice(mcode);
        main_rom[0x0500..0x0502].copy_from_slice(&[0x56, 0x70]); // RTE

        let pcode: &[u8] = &[
            0x7a, 0x07, 0x00, 0xff, 0xbf, 0x00, // MOV.L #0xffbf00, ER7
            0x01, 0x7d, 0x48, 0x01, 0x00, 0xff, 0xff, 0xf4, // TPU3 TIER
            0x01, 0x7d, 0x48, 0x08, 0x00, 0xff, 0xff, 0xbc, // TSTR
            0x01, 0x7d, 0x48, 0x5a, 0x00, 0xff, 0x24, 0xf6, // LCD[0] = 0x5a
            0x01, 0x41, 0x07, 0x00, // LDC #0, EXR
            // 0x0422: loop
            0x01, 0x80, // SLEEP
            0x5a, 0x00, 0x04, 0x22, // JMP 0x0422
        ];
        panel_rom[0x0400..0x0400 + pcode.len()].copy_from_slice(pcode);
        panel_rom[0x0500..0x0502].copy_from_slice(&[0x56, 0x70]); // RTE
        (main_rom, panel_rom)
    }

    #[test]
    fn dual_mcu_snapshot_roundtrip_and_error_guards() {
        let (main_rom, panel_rom) = build_synthetic_roms();
        let mut orig = Box::new(Board::new());
        orig.load_main_flash(&main_rom[..]);
        orig.load_panel_flash(&panel_rom[..]);
        orig.reset();
        orig.fram.data_mut()[0x123] = 0xab;
        orig.set_rem_adc(0x6d);
        orig.step_ms(5).expect("orig step 5ms");

        let snap = orig.export_snapshot().expect("export dual-mcu snapshot");
        assert!(
            snap.len() < 200_000,
            "unexpectedly large dual-mcu snapshot: {}",
            snap.len()
        );

        // Restore into fresh board with same flash and verify identical continuation
        let mut restored = Box::new(Board::new());
        restored.load_main_flash(&main_rom[..]);
        restored.load_panel_flash(&panel_rom[..]);
        restored.reset();
        restored
            .import_snapshot(&snap)
            .expect("import dual-mcu snapshot");

        orig.step_ms(10).expect("orig continue 10ms");
        restored.step_ms(10).expect("restored continue 10ms");
        assert_eq!(restored.sim_ms, orig.sim_ms);
        assert_eq!(restored.main_cpu.pc, orig.main_cpu.pc);
        assert_eq!(restored.main_cpu.insns, orig.main_cpu.insns);
        assert_eq!(restored.panel_cpu.insns, orig.panel_cpu.insns);
        assert_eq!(restored.fram.data()[0x123], 0xab);
        assert_eq!(restored.rem_adc(), 0x6d);
        assert_eq!(restored.lcd_write_count, orig.lcd_write_count);

        // Corrupt payload must fail CRC without mutating board state
        let mut bad_crc = snap.clone();
        bad_crc[HEADER_BYTES + 10] ^= 0xff;
        let sim_ms_before = restored.sim_ms;
        assert_eq!(
            restored.import_snapshot(&bad_crc),
            Err(SnapshotError::ChecksumMismatch)
        );
        assert_eq!(restored.sim_ms, sim_ms_before);

        // Bad magic / version / truncation / trailing bytes
        let mut bad_magic = snap.clone();
        bad_magic[0] = b'X';
        assert_eq!(
            restored.import_snapshot(&bad_magic),
            Err(SnapshotError::InvalidMagic)
        );

        let mut bad_ver = snap.clone();
        bad_ver[8..12].copy_from_slice(&(SNAPSHOT_SCHEMA_VERSION + 1).to_le_bytes());
        assert_eq!(
            restored.import_snapshot(&bad_ver),
            Err(SnapshotError::UnsupportedSchema(
                SNAPSHOT_SCHEMA_VERSION + 1
            ))
        );
        assert_eq!(
            restored.import_snapshot(&snap[..snap.len() - 1]),
            Err(SnapshotError::Truncated)
        );
        let mut trailing = snap.clone();
        trailing.push(0);
        assert_eq!(
            restored.import_snapshot(&trailing),
            Err(SnapshotError::TrailingBytes)
        );

        // BufferTooSmall check
        let mut tiny = [0u8; 64];
        assert_eq!(
            orig.export_snapshot_into(&mut tiny),
            Err(SnapshotError::BufferTooSmall)
        );
    }

    #[test]
    fn tri_mcu_snapshot_roundtrip_preserves_dsp_and_active_sploop() {
        let (main_rom, panel_rom) = build_synthetic_roms();
        // Tiny C674x program with an active SPLOOP (ii=1, ILC=5000) incrementing A2 by 3
        let mut dsp_l2 = [0u8; 64];
        let words: [u32; 10] = [
            0x0000_0028 | (3 << 7) | (1 << 23),                  // MVK 3, A1
            0x0000_0028 | (2 << 23),                             // MVK 0, A2
            0x0000_002a | (5000 << 7),                           // MVK.S2 5000, B0
            (13 << 23) | 0x03a2,                                 // MVC B0, ILC
            0x0000_6000,                                         // NOP 4
            0x0003_8000,                                         // SPLOOP 1
            (2 << 23) | (2 << 18) | (1 << 13) | 0x0000_0078 | 1, // ADD.L1 A1, A2, A2 ||
            0x0003_4000,                                         // SPKERNEL 0
            0x0000_0010,                                         // B.S1 $+0
            0x0000_a000,                                         // NOP 5
        ];
        for (i, w) in words.iter().enumerate() {
            dsp_l2[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }

        let mut orig = Box::new(Board::new());
        orig.load_main_flash(&main_rom[..]);
        orig.load_panel_flash(&panel_rom[..]);
        orig.attach_dsp(DspBoard::new_boxed());
        assert!(orig.load_dsp_bin(&dsp_l2, DSP_L2_BASE));
        orig.reset();
        // Release DSP reset and step a few cycles directly into the middle of the SPLOOP!
        orig.dsp_in_reset = false;
        orig.dsp.as_deref_mut().expect("dsp").step_cycles(40);
        assert_ne!(
            orig.dsp.as_deref().expect("dsp").cpu.loop_state.active,
            0,
            "snapshot must capture mid-SPLOOP state"
        );

        let snap = orig.export_snapshot().expect("export tri-mcu snapshot");
        assert!(snap.len() <= SNAPSHOT_MAX_BYTES);

        // Dual-MCU board must reject a Tri-MCU snapshot
        let mut dual = Box::new(Board::new());
        assert_eq!(
            dual.import_snapshot(&snap),
            Err(SnapshotError::DspAttachmentMismatch)
        );

        // Restore into a fresh Tri-MCU board and verify pointer stability + bit-exact continuation
        let mut restored = Box::new(Board::new());
        restored.load_main_flash(&main_rom[..]);
        restored.load_panel_flash(&panel_rom[..]);
        restored.attach_dsp(DspBoard::new_boxed());
        let dsp_ptr_before = core::ptr::from_ref(restored.dsp.as_deref().expect("dsp")) as usize;
        restored
            .import_snapshot(&snap)
            .expect("import tri-mcu snapshot");
        let dsp_ptr_after = core::ptr::from_ref(restored.dsp.as_deref().expect("dsp")) as usize;
        assert_eq!(
            dsp_ptr_before, dsp_ptr_after,
            "DspBoard Box address must stay stable"
        );

        orig.dsp.as_deref_mut().expect("dsp").step_cycles(6000);
        restored.dsp.as_deref_mut().expect("dsp").step_cycles(6000);
        let c0 = &orig.dsp.as_deref().expect("dsp").cpu;
        let c1 = &restored.dsp.as_deref().expect("dsp").cpu;
        assert_eq!(c1.pc, c0.pc);
        assert_eq!(c1.cycle, c0.cycle);
        assert_eq!(c1.gpr, c0.gpr);
        assert_eq!(c1.ctrl, c0.ctrl);
        assert_eq!(c1.gpr[2], 3 * 5000);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn sploop_snapshot_downgrades_steady_ops_when_exceeding_local_capacity() {
        let (main_rom, panel_rom) = build_synthetic_roms();
        let mut dsp_l2 = [0u8; 64];
        let words: [u32; 10] = [
            0x0000_0028 | (3 << 7) | (1 << 23),
            0x0000_0028 | (2 << 23),
            0x0000_002a | (5000 << 7),
            (13 << 23) | 0x03a2,
            0x0000_6000,
            0x0003_8000,
            (2 << 23) | (2 << 18) | (1 << 13) | 0x0000_0078 | 1,
            0x0003_4000,
            0x0000_0010,
            0x0000_a000,
        ];
        for (i, w) in words.iter().enumerate() {
            dsp_l2[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }

        let mut orig = Box::new(Board::new());
        orig.load_main_flash(&main_rom[..]);
        orig.load_panel_flash(&panel_rom[..]);
        orig.attach_dsp(DspBoard::new_boxed());
        assert!(orig.load_dsp_bin(&dsp_l2, DSP_L2_BASE));
        orig.reset();
        orig.dsp_in_reset = false;
        orig.dsp.as_deref_mut().expect("dsp").step_cycles(40);

        let base_snap = orig.export_snapshot().expect("export base snapshot");

        // Locate the active SPLOOP template header inside the serialized payload:
        // body_start_pc (DSP_L2_BASE + 24), post_body_pc (DSP_L2_BASE + 32),
        // fetch_delay (0), valid (1), ii (1), immediate_reload (0), dynlen (1),
        // steady_ready (1), loop_cold_count (0), steady_count[0] (1).
        let mut needle = Vec::new();
        needle.extend_from_slice(&(DSP_L2_BASE + 24).to_le_bytes());
        needle.extend_from_slice(&(DSP_L2_BASE + 32).to_le_bytes());
        needle.extend_from_slice(&0i32.to_le_bytes());
        needle.extend_from_slice(&[1, 1, 0, 1, 1, 0, 1]);
        let tpl_pos = base_snap
            .windows(needle.len())
            .position(|w| w == needle.as_slice())
            .expect("serialized SPLOOP template header");

        // Helper that splices `extra_steady` Nop ops and `cold_cnt` cold descriptors
        // into the serialized template and refreshes the snapshot header length & CRC.
        let build_variant = |extra_steady: usize, cold_cnt: usize| -> Vec<u8> {
            let mut op_bytes = [0u8; 16];
            let nop_op = C674xOp {
                op: C674xOpKind::Nop as u8,
                pred_reg: 0xff,
                ..C674xOp::default()
            };
            {
                let mut w = Writer::new(&mut op_bytes);
                write_c674x_op(&mut w, &nop_op).expect("encode nop op");
            }
            let mut insn_bytes = [0u8; 64];
            let insn_len = {
                let mut w = Writer::new(&mut insn_bytes);
                write_c674x_insn(&mut w, &C674xInsn::default()).expect("encode cold insn");
                w.pos
            };

            let after_existing_op = tpl_pos + needle.len() + 16;
            let mut out =
                Vec::with_capacity(base_snap.len() + extra_steady * 16 + cold_cnt * insn_len);
            out.extend_from_slice(&base_snap[..after_existing_op]);
            out[tpl_pos + 17] = cold_cnt as u8;
            out[tpl_pos + 18] = (1 + extra_steady) as u8;
            for _ in 0..extra_steady {
                out.extend_from_slice(&op_bytes);
            }
            for _ in 0..cold_cnt {
                out.extend_from_slice(&insn_bytes[..insn_len]);
            }
            out.extend_from_slice(&base_snap[after_existing_op..]);
            let payload_len = (out.len() - HEADER_BYTES) as u32;
            let crc = crc32(&out[HEADER_BYTES..]);
            out[16..20].copy_from_slice(&payload_len.to_le_bytes());
            out[20..24].copy_from_slice(&crc.to_le_bytes());
            out
        };

        // Native-sized template (30 steady ops, 40 cold descriptors) exceeds wasm-slim
        // capacities (24 steady, 32 cold) but fits native wire maximums (48 steady, 64 cold).
        let native_wide = build_variant(29, 40);
        let mut restored = Box::new(Board::new());
        restored.load_main_flash(&main_rom[..]);
        restored.load_panel_flash(&panel_rom[..]);
        restored.attach_dsp(DspBoard::new_boxed());
        restored
            .import_snapshot(&native_wide)
            .expect("native-wide SPLOOP template must import on all feature builds");

        let restored_dsp = restored.dsp.as_deref_mut().expect("dsp");
        if LOOP_STEADY_CAP < 30 || LOOP_COLD_CAP < 40 {
            assert_eq!(restored_dsp.cpu.loop_state.steady_ready, 0);
            assert_eq!(restored_dsp.cpu.loop_state.inline_tpl.steady_ready, 0);
            assert_eq!(restored_dsp.cpu.loop_state.inline_tpl.loop_cold_count, 0);
        } else {
            assert_eq!(restored_dsp.cpu.loop_state.steady_ready, 1);
            assert_eq!(restored_dsp.cpu.loop_state.inline_tpl.loop_cold_count, 40);
        }

        // Continuing execution must produce bit-exact architectural results on both builds.
        orig.dsp.as_deref_mut().expect("dsp").step_cycles(6000);
        restored_dsp.step_cycles(6000);
        let c0 = &orig.dsp.as_deref().expect("dsp").cpu;
        let c1 = &restored_dsp.cpu;
        assert_eq!(c1.pc, c0.pc);
        assert_eq!(c1.cycle, c0.cycle);
        assert_eq!(c1.gpr, c0.gpr);
        assert_eq!(c1.gpr[2], 3 * 5000);

        // Counts exceeding the wire-format maximums must still be rejected.
        let bad_steady = build_variant(WIRE_LOOP_STEADY_CAP, 0);
        assert_eq!(
            restored.import_snapshot(&bad_steady),
            Err(SnapshotError::InvalidData)
        );
        let bad_cold = build_variant(0, WIRE_LOOP_COLD_CAP + 1);
        assert_eq!(
            restored.import_snapshot(&bad_cold),
            Err(SnapshotError::InvalidData)
        );
    }

    #[test]
    fn dsp_snapshot_preserves_inflight_write_port_mask() {
        use crate::c674x::C674xStatus;

        let (main_rom, panel_rom) = build_synthetic_roms();
        // Program:
        //   i+0: INTSP.L2 B4, B5 (retires at i+4 on .L2)
        //   i+1: NOP 1
        //   i+2: NOP 1
        //   i+3: ADD.L2 1, B6, B7 (retires at i+4 on .L2 -> FaultPipeline)
        let words: [u32; 5] = [
            (5 << 23) | (4 << 18) | 0x0958 | 2,             // INTSP.L2 B4, B5
            0x0000_0000,                                    // NOP 1
            0x0000_0000,                                    // NOP 1
            (7 << 23) | (6 << 18) | (1 << 13) | 0x0058 | 2, // ADD.L2 1, B6, B7
            0x0000_8000,                                    // NOP 5
        ];
        let mut l2_prog = [0u8; 20];
        for (i, w) in words.iter().enumerate() {
            l2_prog[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }

        let mut orig = Box::new(Board::new());
        orig.load_main_flash(&main_rom[..]);
        orig.load_panel_flash(&panel_rom[..]);
        orig.attach_dsp(DspBoard::new_boxed());
        assert!(orig.load_dsp_bin(&l2_prog, DSP_L2_BASE));
        orig.reset();
        orig.dsp_in_reset = false;

        // Execute 2 cycles (i+0 INTSP.L2 and i+1 NOP 1) so INTSP writeback is in flight.
        assert_eq!(
            orig.dsp.as_deref_mut().expect("dsp").step_cycles(2),
            C674xStatus::Ok
        );
        let snap = orig
            .export_snapshot()
            .expect("export mid-flight dsp snapshot");

        let mut restored = Box::new(Board::new());
        restored.load_main_flash(&main_rom[..]);
        restored.load_panel_flash(&panel_rom[..]);
        restored.attach_dsp(DspBoard::new_boxed());
        restored
            .import_snapshot(&snap)
            .expect("import mid-flight dsp snapshot");

        // Stepping through i+2 and i+3 must still fault with FaultPipeline on restored board.
        assert_eq!(
            restored.dsp.as_deref_mut().expect("dsp").step_cycles(4),
            C674xStatus::FaultPipeline
        );
    }
}
