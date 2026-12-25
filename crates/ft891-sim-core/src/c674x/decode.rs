//! Instruction metadata decoding, compact 16-bit fetch-packet expansion,
//! pre-decoded fast-op compilation, and halfword-indexed packet caching.

use crate::c674x::C674xBus;
use crate::c674x::fp::{bits_u32, sext32};
use crate::c674x::types::{
    C674xCachedPkt, C674xCpu, C674xCtrlReg, C674xInsn, C674xOp, C674xOpKind, C674xPacket,
    C674xPktCache, C674xStatus, COLD_POOL_CAP, IF_BNOP, IF_IDLE, IF_LOAD, IF_SPKERNEL,
    IF_SPKERNELR, IF_SPMASK, IF_STORE, L2_HW_COUNT, OP_POOL_CAP, PKT_POOL_CAP, UNIT_D1, UNIT_D2,
    UNIT_L1, UNIT_L2, UNIT_M1, UNIT_M2, UNIT_S1, UNIT_S2, reg_a, reg_b,
};

/// Maps a `MVC` source control register encoding `(crf, crhi)` to [`C674xCtrlReg`].
pub(crate) fn mvc_ctrl_read_idx(crf: u32, crhi: u32) -> Option<C674xCtrlReg> {
    match crf {
        0 => ((crhi & 16) == 0).then_some(C674xCtrlReg::Amr),
        1 => ((crhi & 16) == 0).then_some(C674xCtrlReg::Csr),
        2 => (crhi == 0 || crhi == 2).then_some(C674xCtrlReg::Ifr),
        4 => ((crhi & 16) == 0).then_some(C674xCtrlReg::Ier),
        5 => ((crhi & 16) == 0).then_some(C674xCtrlReg::Istp),
        6 => ((crhi & 16) == 0).then_some(C674xCtrlReg::Irp),
        7 => ((crhi & 16) == 0).then_some(C674xCtrlReg::Nrp),
        10 => (crhi == 0).then_some(C674xCtrlReg::Tscl),
        11 => (crhi == 0).then_some(C674xCtrlReg::Tsch),
        13 => (crhi == 0).then_some(C674xCtrlReg::Ilc),
        14 => (crhi == 0).then_some(C674xCtrlReg::Rilc),
        15 => (crhi == 0).then_some(C674xCtrlReg::Rep),
        16 => (crhi == 0 || crhi == 16).then_some(C674xCtrlReg::Pce1),
        17 => (crhi == 0).then_some(C674xCtrlReg::Dnum),
        18 => (crhi == 0).then_some(C674xCtrlReg::Fadcr),
        19 => (crhi == 0).then_some(C674xCtrlReg::Faucr),
        20 => (crhi == 0).then_some(C674xCtrlReg::Fmcr),
        21 => (crhi == 0).then_some(C674xCtrlReg::Ssr),
        22 => (crhi == 0).then_some(C674xCtrlReg::Gplya),
        23 => (crhi == 0).then_some(C674xCtrlReg::Gplyb),
        24 => (crhi == 0).then_some(C674xCtrlReg::Gfpgfr),
        25 => (crhi == 0).then_some(C674xCtrlReg::Dier),
        26 => (crhi == 0).then_some(C674xCtrlReg::Tsr),
        27 => (crhi == 0).then_some(C674xCtrlReg::Itsr),
        28 => (crhi == 0).then_some(C674xCtrlReg::Ntsr),
        29 => (crhi == 0).then_some(C674xCtrlReg::Efr),
        31 => (crhi == 0).then_some(C674xCtrlReg::Ierr),
        _ => None,
    }
}

/// Maps a `MVC` destination control register encoding `(crf, crhi)` to [`C674xCtrlReg`].
pub(crate) fn mvc_ctrl_write_idx(crf: u32, crhi: u32) -> Option<C674xCtrlReg> {
    match crf {
        0 => ((crhi & 16) == 0).then_some(C674xCtrlReg::Amr),
        1 => ((crhi & 16) == 0).then_some(C674xCtrlReg::Csr),
        2 => ((crhi & 16) == 0).then_some(C674xCtrlReg::Isr),
        3 => ((crhi & 16) == 0).then_some(C674xCtrlReg::Icr),
        4 => ((crhi & 16) == 0).then_some(C674xCtrlReg::Ier),
        5 => ((crhi & 16) == 0).then_some(C674xCtrlReg::Istp),
        6 => ((crhi & 16) == 0).then_some(C674xCtrlReg::Irp),
        7 => ((crhi & 16) == 0).then_some(C674xCtrlReg::Nrp),
        10 => (crhi == 0).then_some(C674xCtrlReg::Tscl),
        13 => (crhi == 0).then_some(C674xCtrlReg::Ilc),
        14 => (crhi == 0).then_some(C674xCtrlReg::Rilc),
        15 => (crhi == 0).then_some(C674xCtrlReg::Rep),
        18 => (crhi == 0).then_some(C674xCtrlReg::Fadcr),
        19 => (crhi == 0).then_some(C674xCtrlReg::Faucr),
        20 => (crhi == 0).then_some(C674xCtrlReg::Fmcr),
        21 => (crhi == 0).then_some(C674xCtrlReg::Ssr),
        22 => (crhi == 0).then_some(C674xCtrlReg::Gplya),
        23 => (crhi == 0).then_some(C674xCtrlReg::Gplyb),
        24 => (crhi == 0).then_some(C674xCtrlReg::Gfpgfr),
        25 => (crhi == 0).then_some(C674xCtrlReg::Dier),
        26 => (crhi == 0).then_some(C674xCtrlReg::Tsr),
        27 => (crhi == 0).then_some(C674xCtrlReg::Itsr),
        28 => (crhi == 0).then_some(C674xCtrlReg::Ntsr),
        29 => (crhi == 0).then_some(C674xCtrlReg::Ecr),
        31 => (crhi == 0).then_some(C674xCtrlReg::Ierr),
        _ => None,
    }
}

/// Decodes the 3-bit `creg` field of a 32-bit instruction into a predicate GPR slot, or `-1`.
#[inline]
pub(crate) const fn decode_creg_pred(creg: u32) -> i8 {
    match creg {
        1 => reg_b(0) as i8,
        2 => reg_b(1) as i8,
        3 => reg_b(2) as i8,
        4 => reg_a(1) as i8,
        5 => reg_a(2) as i8,
        6 => reg_a(0) as i8,
        _ => -1,
    }
}

/// Decodes a compact 3-bit register field (`side`, `rs`, `r3`) into a unified GPR slot.
#[inline]
pub(crate) const fn creg3(side: u32, rs: u32, r3: u32) -> u8 {
    ((if side != 0 { 32 } else { 0 }) + (if rs != 0 { 16 } else { 0 }) + (r3 & 7)) as u8
}

/// Decodes a compact 2-bit register-pair field (`side`, `rs`, `r2`) into an even GPR slot.
#[inline]
pub(crate) const fn creg_pair2(side: u32, rs: u32, r2: u32) -> u8 {
    ((if side != 0 { 32 } else { 0 }) + (if rs != 0 { 16 } else { 0 }) + ((r2 & 3) << 1)) as u8
}

#[inline]
const fn amr_flag_for_slot(slot: u8) -> u8 {
    let idx = slot & 31;
    if idx >= 4 && idx <= 7 { 4 } else { 0 }
}

/// Checks whether `[addr, addr + size)` lies completely inside L2 RAM.
#[inline]
pub(crate) fn in_l2_slice(l2: &[u8], l2_base: u32, addr: u32, size: u32) -> bool {
    if l2.is_empty() || addr < l2_base {
        return false;
    }
    let off = addr - l2_base;
    let l2_size = l2.len() as u32;
    off <= l2_size && size <= l2_size - off
}

/// Reads an aligned or unaligned little-endian `u32` from L2 RAM (caller checked bounds).
#[inline]
pub(crate) fn read_l2_u32(l2: &[u8], l2_base: u32, addr: u32) -> u32 {
    let off = (addr - l2_base) as usize;
    u32::from_le_bytes([l2[off], l2[off + 1], l2[off + 2], l2[off + 3]])
}

/// Decodes metadata for a 16-bit compact instruction.
#[allow(clippy::too_many_lines)]
pub(crate) fn decode_meta16(
    ci: &mut C674xInsn,
    hw: u16,
    rs: u8,
    dsz: u8,
    br: u8,
    sat: u8,
    prot: u8,
) {
    let h = u32::from(hw);
    let s = h & 1;
    let low2 = (h >> 1) & 3;

    ci.raw = h;
    ci.length = 2;
    ci.is16 = 1;
    ci.unit_bit = 0;
    ci.span = 1;
    ci.flags = 0;
    ci.hdr_rs = rs;
    ci.hdr_dsz = dsz;
    ci.hdr_br_sat = (br & 1) | ((sat & 1) << 1) | ((prot & 1) << 2) | 8;
    ci.loop_kind = 0;
    ci.loop_ii = 0;
    ci.spkernel_kfstg = 0;
    ci.spmask_bits = 0;
    ci.pred_reg = -1;
    ci.pred_inv = 0;
    ci.ready_cycles = 1;
    ci.late_count = 0;

    if low2 == 0 {
        ci.unit_bit = if s != 0 { UNIT_L2 } else { UNIT_L1 };
        return;
    }
    if low2 == 2 {
        let ldst = (h >> 3) & 1;
        ci.unit_bit = if s != 0 { UNIT_D2 } else { UNIT_D1 };
        if ldst != 0 {
            ci.flags |= IF_LOAD;
            if prot != 0 {
                ci.span = 5;
            }
        } else {
            ci.flags |= IF_STORE;
        }
        return;
    }
    if low2 == 1 {
        ci.unit_bit = if s != 0 { UNIT_S2 } else { UNIT_S1 };
        if ((h >> 3) & 1) != 0 && br != 0 {
            let j54 = (h >> 4) & 3;
            if j54 == 1 {
                ci.span = 6;
            } else {
                ci.flags |= IF_BNOP;
                if (h & 0xc03e) == 0xc00a || (h & 0xc02e) == 0xc02a {
                    ci.span = 6;
                } else {
                    ci.span = (1 + ((h >> 13) & 7)) as u8;
                }
                if ((h >> 5) & 1) != 0 {
                    ci.pred_reg = if s != 0 {
                        reg_b(0) as i8
                    } else {
                        reg_a(0) as i8
                    };
                    ci.pred_inv = ((h >> 4) & 1) as u8;
                }
            }
        }
        return;
    }

    // low2 == 3: M3, Dx*, Lx*, Sx*, LSD*, U*
    if (h & 0x001e) == 0x001e {
        ci.unit_bit = if s != 0 { UNIT_M2 } else { UNIT_M1 };
        return;
    }
    if (h & 0x087f) == 0x0077 {
        let j14 = (h >> 14) & 1;
        ci.unit_bit = UNIT_D2;
        if j14 != 0 {
            ci.flags |= IF_LOAD;
            if prot != 0 {
                ci.span = 5;
            }
        } else {
            ci.flags |= IF_STORE;
        }
        return;
    }
    if (h & 0x1fff) == 0x0c6e {
        ci.span = (1 + ((h >> 13) & 7)) as u8;
        return;
    }
    if (h & 0x0c7e) == 0x0c66 {
        let j13 = (h >> 13) & 1;
        let j12 = (h >> 12) & 1;
        if j13 == 0 && j12 == 0 {
            let j15 = (h >> 15) & 1;
            let ii = ((((h >> 14) & 1) << 3) | ((h >> 7) & 7)) + 1;
            ci.loop_ii = ii as u8;
            if j15 == 0 && s == 0 {
                ci.loop_kind = 1;
            } else {
                ci.loop_kind = 2;
                if j15 != 0 {
                    ci.pred_reg = if s != 0 {
                        reg_b(0) as i8
                    } else {
                        reg_a(0) as i8
                    };
                    ci.pred_inv = 0;
                }
            }
            return;
        }
        if j13 == 0 && j12 == 1 {
            ci.flags |= IF_SPKERNEL;
            ci.spkernel_kfstg = ((((h >> 14) & 3) << 3) | ((h >> 7) & 7) | ((h & 1) << 5)) as u8;
            return;
        }
        if j13 == 1 {
            ci.flags |= IF_SPMASK;
            ci.spmask_bits = ((((h >> 15) & 1) << 5)
                | (((h >> 14) & 1) << 4)
                | (((h >> 9) & 1) << 3)
                | (((h >> 8) & 1) << 2)
                | (((h >> 7) & 1) << 1)
                | (h & 1)) as u8;
            return;
        }
    }
    if (h & 0x187e) == 0x006e {
        ci.unit_bit = if s != 0 { UNIT_S2 } else { UNIT_S1 };
        ci.flags |= IF_BNOP;
        ci.span = (1 + ((h >> 13) & 7)) as u8;
        return;
    }
    if (h & 0x1c7e) == 0x0c76 {
        ci.unit_bit = UNIT_D2;
        return;
    }

    let u = (h >> 3) & 3;
    if u == 0 {
        ci.unit_bit = if s != 0 { UNIT_L2 } else { UNIT_L1 };
    } else if u == 1 {
        ci.unit_bit = if s != 0 { UNIT_S2 } else { UNIT_S1 };
    } else if u == 2 {
        ci.unit_bit = if s != 0 { UNIT_D2 } else { UNIT_D1 };
    }
    if (h & 0x1c66) == 0x0866 {
        let cc = (h >> 14) & 3;
        ci.pred_reg = if cc >= 2 {
            reg_b(0) as i8
        } else {
            reg_a(0) as i8
        };
        ci.pred_inv = (cc & 1) as u8;
    }
}

fn add_dp_late_regs(ci: &mut C674xInsn, reg_lo: u8, is_pair: bool) {
    if ci.late_count < 4 {
        ci.late_regs[ci.late_count as usize] = reg_lo;
        ci.late_count += 1;
    }
    if is_pair && ci.late_count < 4 {
        ci.late_regs[ci.late_count as usize] = reg_lo + 1;
        ci.late_count += 1;
    }
}

/// Decodes metadata for a standard 32-bit instruction.
#[allow(clippy::too_many_lines, clippy::many_single_char_names)]
pub(crate) fn decode_meta32(ci: &mut C674xInsn, w: u32, prot: u8, hdrpkt: u8) {
    let creg = (w >> 29) & 7;
    let z = (w >> 28) & 1;
    let s = (w >> 1) & 1;
    let x = (w >> 12) & 1;
    let low3 = (w >> 2) & 7;

    ci.raw = w;
    ci.length = 4;
    ci.is16 = 0;
    ci.unit_bit = 0;
    ci.span = 1;
    ci.flags = 0;
    ci.hdr_rs = 0;
    ci.hdr_dsz = 0;
    ci.hdr_br_sat = ((prot & 1) << 2) | ((hdrpkt & 1) << 3);
    ci.loop_kind = 0;
    ci.loop_ii = 0;
    ci.spkernel_kfstg = 0;
    ci.spmask_bits = 0;
    ci.pred_reg = if creg != 0 && creg != 7 {
        decode_creg_pred(creg)
    } else {
        -1
    };
    ci.pred_inv = if ci.pred_reg >= 0 { z as u8 } else { 0 };
    ci.ready_cycles = 1;
    ci.late_count = 0;

    match low3 {
        1 | 5 => {
            let y = (w >> 7) & 1;
            let op = (w >> 4) & 7;
            let bit8 = (w >> 8) & 1;
            ci.unit_bit = if y != 0 { UNIT_D2 } else { UNIT_D1 };
            let is_load = if low3 == 1 {
                !(bit8 != 0 && op == 4)
            } else {
                op == 1 || (bit8 != 0 && op == 3)
            };
            if is_load {
                ci.flags |= IF_LOAD;
                if prot != 0 {
                    ci.span = 5;
                }
            } else {
                ci.flags |= IF_STORE;
            }
        }
        3 => {
            ci.unit_bit = UNIT_D2;
            ci.flags |= IF_LOAD;
            if prot != 0 {
                ci.span = 5;
            }
        }
        7 => {
            if creg == 0 && z == 1 {
                ci.unit_bit = if s != 0 { UNIT_D2 } else { UNIT_D1 };
                return;
            }
            ci.unit_bit = UNIT_D2;
            if ((w >> 4) & 7) == 1 {
                ci.flags |= IF_LOAD;
                if prot != 0 {
                    ci.span = 5;
                }
            } else {
                ci.flags |= IF_STORE;
            }
        }
        2 => {
            ci.unit_bit = if s != 0 { UNIT_S2 } else { UNIT_S1 };
        }
        4 => {
            if (w & 0x0000_007c) == 0x0000_0010 {
                ci.unit_bit = if s != 0 { UNIT_S2 } else { UNIT_S1 };
                if creg == 0 && z == 1 {
                    ci.span = 6;
                }
                return;
            }
            if (w & 0x0000_007c) == 0x0000_0050 {
                ci.unit_bit = if s != 0 { UNIT_S2 } else { UNIT_S1 };
                return;
            }
            let op11_5 = (w >> 5) & 0x7f;
            if op11_5 < 0x40 {
                ci.unit_bit = if s != 0 { UNIT_M2 } else { UNIT_M1 };
                if (w & 0x0000_0ffc) == 0x0000_05b0 && !(creg == 0 && z == 1) {
                    let r1 = ((if s != 0 { 32 } else { 0 }) + bits_u32(w, 13, 5)) as u8;
                    let r2 =
                        ((if (s ^ x) != 0 { 32 } else { 0 }) + (bits_u32(w, 18, 5) & 0x1e)) as u8;
                    ci.ready_cycles = 2;
                    add_dp_late_regs(ci, r1, false);
                    add_dp_late_regs(ci, r2, true);
                }
            } else if op11_5 < 0x60 {
                ci.unit_bit = if s != 0 { UNIT_D2 } else { UNIT_D1 };
            } else {
                ci.unit_bit = if s != 0 { UNIT_S2 } else { UNIT_S1 };
            }
        }
        6 => {
            let op = w & 0x0000_0ffc;
            if matches!(
                op,
                0x0000_0e18 | 0x0000_0e38 | 0x0000_0e58 | 0x0000_0e78 | 0x0000_0eb8 | 0x0000_0ef8
            ) {
                ci.unit_bit = if s != 0 { UNIT_S2 } else { UNIT_S1 };
            } else {
                ci.unit_bit = if s != 0 { UNIT_L2 } else { UNIT_L1 };
            }
            if matches!(
                op,
                0x0000_0318 | 0x0000_0338 | 0x0000_0e58 | 0x0000_0e78 | 0x0000_0ef8
            ) {
                let r1 = ((if s != 0 { 32 } else { 0 }) + (bits_u32(w, 13, 5) & 0x1e)) as u8;
                let r2 = ((if (s ^ x) != 0 { 32 } else { 0 }) + (bits_u32(w, 18, 5) & 0x1e)) as u8;
                ci.ready_cycles = 2;
                add_dp_late_regs(ci, r1, true);
                add_dp_late_regs(ci, r2, true);
            } else if op == 0x0000_03b8 {
                let r1 = ((if (s ^ x) != 0 { 32 } else { 0 }) + (bits_u32(w, 13, 5) & 0x1e)) as u8;
                let r2 = ((if s != 0 { 32 } else { 0 }) + (bits_u32(w, 18, 5) & 0x1e)) as u8;
                ci.ready_cycles = 2;
                add_dp_late_regs(ci, r1, true);
                add_dp_late_regs(ci, r2, true);
            }
        }
        _ => {
            if (w & 0xffff_fffc) == 0x0001_e000 {
                ci.flags |= IF_IDLE;
                return;
            }
            if (w & 0xfffe_1ffc) == 0 {
                ci.span = (1 + bits_u32(w, 13, 4)) as u8;
                return;
            }
            if matches!(
                w & 0xffff_fffc,
                0x1000_4000 | 0x1000_6000 | 0x1000_0000 | 0x1000_2000
            ) {
                return;
            }
            if (w & 0x0003_1ffc) == 0x0003_0000 {
                let sub = (w >> 13) & 7;
                if (sub == 0 || sub == 1) && (w & 0xfc00_0000) == 0 {
                    ci.flags |= IF_SPMASK;
                    ci.spmask_bits = bits_u32(w, 18, 8) as u8;
                    return;
                }
                if sub == 2 && (w & 0xf03c_0000) == 0 {
                    ci.flags |= IF_SPKERNEL;
                    ci.spkernel_kfstg = bits_u32(w, 22, 6) as u8;
                    return;
                }
                if sub == 3 && (w & 0xfffc_0000) == 0 {
                    ci.flags |= IF_SPKERNELR;
                    return;
                }
                if sub == 4 && (w & 0x007c_0000) == 0 {
                    ci.loop_kind = 1;
                    ci.loop_ii = (bits_u32(w, 23, 5) + 1) as u8;
                    return;
                }
                if sub == 5 && (w & 0x007c_0000) == 0 {
                    ci.loop_kind = 2;
                    ci.loop_ii = (bits_u32(w, 23, 5) + 1) as u8;
                    return;
                }
                if sub == 7 && creg != 0 && (w & 0x007c_0000) == 0 {
                    ci.loop_kind = 3;
                    ci.loop_ii = (bits_u32(w, 23, 5) + 1) as u8;
                    return;
                }
            }
            if (w & 0x0000_1ffc) == 0x0000_0120 {
                ci.unit_bit = if s != 0 { UNIT_S2 } else { UNIT_S1 };
                ci.flags |= IF_BNOP;
                ci.span = (1 + bits_u32(w, 13, 3)) as u8;
                return;
            }
            if (w & 0x0f83_0ffe) == 0x0080_0362 {
                ci.unit_bit = UNIT_S2;
                ci.flags |= IF_BNOP;
                ci.span = (1 + bits_u32(w, 13, 3)) as u8;
                return;
            }
            if (w & 0x0000_1ffe) == 0x0000_0162 {
                ci.unit_bit = UNIT_S2;
                ci.span = (1 + bits_u32(w, 13, 3)) as u8;
                return;
            }
            let b65 = (w >> 5) & 3;
            if b65 == 0 {
                ci.unit_bit = if s != 0 { UNIT_M2 } else { UNIT_M1 };
                if (w & 0x0000_0ffc) == 0x0000_0700 {
                    let r1 = ((if s != 0 { 32 } else { 0 }) + (bits_u32(w, 13, 5) & 0x1e)) as u8;
                    let r2 =
                        ((if (s ^ x) != 0 { 32 } else { 0 }) + (bits_u32(w, 18, 5) & 0x1e)) as u8;
                    ci.ready_cycles = 4;
                    add_dp_late_regs(ci, r1, true);
                    add_dp_late_regs(ci, r2, true);
                }
            } else if (b65 & 1) != 0 {
                ci.unit_bit = if s != 0 { UNIT_S2 } else { UNIT_S1 };
                let op = w & 0x0000_0ffc;
                if matches!(op, 0x0000_0a20 | 0x0000_0a60 | 0x0000_0aa0) {
                    let r1 = ((if s != 0 { 32 } else { 0 }) + (bits_u32(w, 13, 5) & 0x1e)) as u8;
                    let r2 =
                        ((if (s ^ x) != 0 { 32 } else { 0 }) + (bits_u32(w, 18, 5) & 0x1e)) as u8;
                    ci.ready_cycles = 2;
                    add_dp_late_regs(ci, r1, true);
                    add_dp_late_regs(ci, r2, true);
                }
            } else {
                ci.unit_bit = if s != 0 { UNIT_D2 } else { UNIT_D1 };
            }
        }
    }
}

/// Advances past a compact fetch-packet header word at offset 28 if `hdr[31:28] == 0xE`.
#[inline]
pub(crate) fn skip_header_if_needed(l2: &[u8], l2_base: u32, cur: u32) -> u32 {
    if (cur & 31) == 28
        && in_l2_slice(l2, l2_base, cur, 4)
        && (read_l2_u32(l2, l2_base, cur) >> 28) == 0xe
    {
        return cur.wrapping_add(4);
    }
    cur
}

/// Fetches and orders one execute packet starting at `start_pc` from L2 RAM.
///
/// Returns `Ok(())` on success, or `Err((status, fault_pc, fault_opcode, fault_addr))`
/// on bus/decode error without mutating CPU state directly (callers record via `fault_insn`).
#[allow(clippy::too_many_lines)]
pub(crate) fn fetch_packet_raw(
    l2: &[u8],
    l2_base: u32,
    start_pc: u32,
    pkt: &mut C674xPacket,
) -> Result<(), (C674xStatus, u32, u32, u32)> {
    let mut raw_insns = [C674xInsn::default(); 8];
    let mut raw_count = 0usize;
    let mut cur = skip_header_if_needed(l2, l2_base, start_pc);

    loop {
        if !in_l2_slice(l2, l2_base, cur, 2) {
            return Err((C674xStatus::FaultBus, cur, 0, cur));
        }
        let base = cur & !31;
        let off = cur - base;
        let hdr_addr = base.wrapping_add(28);
        let mut hdr = 0u32;
        let mut is_hdrpkt = 0u8;
        let mut is16 = false;
        let mut rs = 0u8;
        let mut dsz = 0u8;
        let mut br = 0u8;
        let mut sat = 0u8;
        let mut prot = 0u8;

        if in_l2_slice(l2, l2_base, hdr_addr, 4) {
            hdr = read_l2_u32(l2, l2_base, hdr_addr);
            if (hdr >> 28) == 0xe {
                is_hdrpkt = 1;
                prot = ((hdr >> 20) & 1) as u8;
                rs = ((hdr >> 19) & 1) as u8;
                dsz = ((hdr >> 16) & 7) as u8;
                br = ((hdr >> 15) & 1) as u8;
                sat = ((hdr >> 14) & 1) as u8;
                is16 = off < 28 && (((hdr >> (21 + (off >> 2))) & 1) != 0);
            }
        }
        if raw_count >= 8 {
            return Err((C674xStatus::FaultDecode, start_pc, 0, start_pc));
        }
        let parallel;
        if is16 {
            let word = read_l2_u32(l2, l2_base, cur & !3);
            let hw = if (cur & 2) == 0 {
                (word & 0xffff) as u16
            } else {
                (word >> 16) as u16
            };
            raw_insns[raw_count].addr = cur;
            decode_meta16(&mut raw_insns[raw_count], hw, rs, dsz, br, sat, prot);
            parallel = ((hdr >> (off >> 1)) & 1) != 0;
            cur = cur.wrapping_add(2);
        } else {
            if (cur & 3) != 0 || !in_l2_slice(l2, l2_base, cur, 4) {
                return Err((C674xStatus::FaultBus, cur, 0, cur));
            }
            let word = read_l2_u32(l2, l2_base, cur);
            raw_insns[raw_count].addr = cur;
            decode_meta32(&mut raw_insns[raw_count], word, prot, is_hdrpkt);
            parallel = (word & 1) != 0;
            cur = cur.wrapping_add(4);
        }
        raw_count += 1;
        cur = skip_header_if_needed(l2, l2_base, cur);
        if !parallel {
            break;
        }
    }

    pkt.start_pc = start_pc;
    pkt.next_pc = cur;
    pkt.sploop_idx = -1;
    pkt.idle_idx = -1;
    let mut max_span = 1u8;
    let mut spmask_bits = 0u8;
    let mut out_idx = 0usize;

    // Order non-stores before stores so parallel loads read before stores write.
    for insn in &mut raw_insns[..raw_count] {
        if (insn.flags & IF_STORE) == 0 {
            insn.packet_next = cur;
            pkt.insns[out_idx] = *insn;
            if insn.span > max_span {
                max_span = insn.span;
            }
            if insn.loop_kind != 0 {
                pkt.sploop_idx = out_idx as i8;
            }
            if (insn.flags & IF_IDLE) != 0 {
                pkt.idle_idx = out_idx as i8;
            }
            if (insn.flags & IF_SPMASK) != 0 {
                spmask_bits |= insn.spmask_bits;
            }
            out_idx += 1;
        }
    }
    for insn in &mut raw_insns[..raw_count] {
        if (insn.flags & IF_STORE) != 0 {
            insn.packet_next = cur;
            pkt.insns[out_idx] = *insn;
            if insn.span > max_span {
                max_span = insn.span;
            }
            out_idx += 1;
        }
    }
    pkt.count = out_idx as u8;
    pkt.span = max_span;
    pkt.spmask_bits = spmask_bits;
    Ok(())
}

/// Fetches an execute packet from `bus`'s L2 RAM, recording any fault on `cpu`.
pub(crate) fn fetch_packet<B: C674xBus + ?Sized>(
    cpu: &mut C674xCpu,
    bus: &B,
    start_pc: u32,
    pkt: &mut C674xPacket,
) -> bool {
    match fetch_packet_raw(bus.l2_ram(), bus.l2_base(), start_pc, pkt) {
        Ok(()) => true,
        Err((status, pc, opcode, addr)) => {
            cpu.fault_insn(status, pc, opcode, addr);
            false
        }
    }
}

/// Compiles a single decoded instruction into a 16-byte dense [`C674xOp`],
/// falling back to `Cold16`/`Cold32` in `cold_pool` when needed.
#[allow(
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::similar_names
)]
pub(crate) fn compile_op(
    ci: &C674xInsn,
    out: &mut C674xOp,
    cold_pool: &mut [C674xInsn],
    cold_count: &mut u32,
    cold_cap: u32,
) -> bool {
    out.op = C674xOpKind::Nop as u8;
    out.pred_reg = if ci.pred_reg >= 0 {
        ci.pred_reg as u8
    } else {
        0xff
    };
    out.pred_inv = ci.pred_inv;
    out.dst = 0;
    out.src1 = 0;
    out.src2 = 0;
    out.aux = 0;
    out.unit_bit = ci.unit_bit;
    out.imm = 0;
    out.addr = ci.addr;

    if ci.loop_kind != 0 || (ci.flags & (IF_IDLE | IF_SPKERNEL | IF_SPKERNELR | IF_SPMASK)) != 0 {
        out.op = C674xOpKind::Nop as u8;
        return true;
    }

    if ci.is16 != 0 {
        let hw = ci.raw & 0xffff;
        let s = hw & 1;
        let low2 = (hw >> 1) & 3;
        let rs = u32::from(ci.hdr_rs);
        let br = u32::from(ci.hdr_br_sat & 1);
        let sat = u32::from((ci.hdr_br_sat >> 1) & 1);
        let t = (hw >> 12) & 1;
        let xside = s ^ t;

        if (hw & 0x1fff) == 0x0c6e {
            out.op = C674xOpKind::Nop as u8;
            return true;
        }
        // Dpp (Figure C-21)
        if (hw & 0x087f) == 0x0077 {
            let ucst2 = ((hw >> 13) & 1) + 1;
            let r4 = (hw >> 7) & 0xf;
            let j15 = (hw >> 15) & 1;
            let j14 = (hw >> 14) & 1;
            out.src2 = reg_b(15);
            if j15 == 0 {
                out.dst = ((if t != 0 { 32 } else { 0 }) + r4) as u8;
                if j14 == 0 {
                    out.op = C674xOpKind::StwImm as u8;
                    out.imm = 0u32.wrapping_sub(ucst2 << 2);
                    out.aux = 2;
                } else {
                    out.op = C674xOpKind::LdwImm as u8;
                    out.imm = ucst2 << 2;
                    out.aux = 1;
                }
            } else {
                out.dst = ((if t != 0 { 32 } else { 0 }) + (r4 & 0x0e)) as u8;
                if j14 == 0 {
                    out.op = C674xOpKind::StdwImm as u8;
                    out.imm = 0u32.wrapping_sub(ucst2 << 3);
                    out.aux = 2;
                } else {
                    out.op = C674xOpKind::LddwImm as u8;
                    out.imm = ucst2 << 3;
                    out.aux = 1;
                }
            }
            return true;
        }
        // Dstk (Figure C-16)
        if low2 == 2 && (hw & 0x8c07) == 0x8c05 {
            let ucst5 = (((hw >> 7) & 7) << 2) | ((hw >> 13) & 3);
            out.dst = creg3(t, rs, (hw >> 4) & 7);
            out.src2 = reg_b(15);
            out.imm = ucst5 << 2;
            out.aux = 0;
            out.op = if ((hw >> 3) & 1) != 0 {
                C674xOpKind::LdwImm as u8
            } else {
                C674xOpKind::StwImm as u8
            };
            return true;
        }
        // Doff4 / Dinc / Ddec (aligned word/half/byte/doubleword, non-Dind)
        if low2 == 2 {
            let sz = (hw >> 9) & 1;
            let dsz = u32::from(ci.hdr_dsz);
            let ldst = (hw >> 3) & 1;
            let j10 = (hw >> 10) & 1;
            let j11 = (hw >> 11) & 1;
            let is_dw = sz == 0 && dsz >= 4;
            if is_dw && (j10 == 0 || j11 != 0) && ((hw >> 4) & 1) == 0 {
                let ptr = ((if s != 0 { 32 } else { 0 }) + 4 + ((hw >> 7) & 3)) as u8;
                out.dst = creg_pair2(t, rs, (hw >> 5) & 3);
                out.src2 = ptr;
                out.op = if ldst != 0 {
                    C674xOpKind::LddwImm as u8
                } else {
                    C674xOpKind::StdwImm as u8
                };
                if j10 == 0 {
                    let ucst4 = (j11 << 3) | ((hw >> 13) & 7);
                    out.imm = ucst4 << 3;
                    out.aux = amr_flag_for_slot(ptr);
                    return true;
                }
                let ucst2 = ((hw >> 13) & 1) + 1;
                let j14 = (hw >> 14) & 1;
                let delta = ucst2 << 3;
                out.imm = if j14 != 0 {
                    0u32.wrapping_sub(delta)
                } else {
                    delta
                };
                out.aux = (if j14 != 0 { 1 } else { 2 }) | amr_flag_for_slot(ptr);
                return true;
            }
            if !is_dw && (j10 == 0 || j11 != 0) {
                let (kind, scale): (usize, u32) = if sz == 0 {
                    (0, 2)
                } else {
                    match dsz {
                        0 => (1, 0),
                        1 | 5 => (2, 0),
                        2 => (3, 1),
                        4 => (0, 2),
                        6 => (5, 2),
                        _ => (4, 1),
                    }
                };
                if kind <= 4 {
                    const LOPS: [u8; 5] = [
                        C674xOpKind::LdwImm as u8,
                        C674xOpKind::LdbuImm as u8,
                        C674xOpKind::LdbImm as u8,
                        C674xOpKind::LdhuImm as u8,
                        C674xOpKind::LdhImm as u8,
                    ];
                    const SOPS: [u8; 5] = [
                        C674xOpKind::StwImm as u8,
                        C674xOpKind::StbImm as u8,
                        C674xOpKind::StbImm as u8,
                        C674xOpKind::SthImm as u8,
                        C674xOpKind::SthImm as u8,
                    ];
                    let ptr = ((if s != 0 { 32 } else { 0 }) + 4 + ((hw >> 7) & 3)) as u8;
                    out.dst = creg3(t, rs, (hw >> 4) & 7);
                    out.src2 = ptr;
                    out.op = if ldst != 0 { LOPS[kind] } else { SOPS[kind] };
                    if j10 == 0 {
                        let ucst4 = (j11 << 3) | ((hw >> 13) & 7);
                        out.imm = ucst4 << scale;
                        out.aux = amr_flag_for_slot(ptr);
                        return true;
                    }
                    let ucst2 = ((hw >> 13) & 1) + 1;
                    let j14 = (hw >> 14) & 1;
                    let delta = ucst2 << scale;
                    out.imm = if j14 != 0 {
                        0u32.wrapping_sub(delta)
                    } else {
                        delta
                    };
                    out.aux = (if j14 != 0 { 1 } else { 2 }) | amr_flag_for_slot(ptr);
                    return true;
                }
            }
        }
        // Compact .L: L3 (non-sat), L3i, L2c
        if low2 == 0 {
            let j3 = (hw >> 3) & 1;
            let j10 = (hw >> 10) & 1;
            let j11 = (hw >> 11) & 1;
            if j3 == 0 && j10 == 0 && sat == 0 {
                out.src1 = creg3(s, rs, (hw >> 13) & 7);
                out.src2 = creg3(xside, rs, (hw >> 7) & 7);
                out.dst = creg3(s, rs, (hw >> 4) & 7);
                out.op = if j11 != 0 {
                    C674xOpKind::SubRr as u8
                } else {
                    C674xOpKind::AddRr as u8
                };
                return true;
            }
            if j3 == 0 && j10 == 1 {
                const IMM_TBL: [i32; 16] = [8, 1, 2, 3, 4, 5, 6, 7, -8, -7, -6, -5, -4, -3, -2, -1];
                out.src2 = creg3(xside, rs, (hw >> 7) & 7);
                out.dst = creg3(s, rs, (hw >> 4) & 7);
                out.imm = IMM_TBL[((j11 << 3) | ((hw >> 13) & 7)) as usize] as u32;
                out.op = C674xOpKind::AddRi as u8;
                return true;
            }
            if j3 == 1 && j10 == 1 {
                const L2C_OPS: [u8; 8] = [
                    C674xOpKind::AndRr as u8,
                    C674xOpKind::OrRr as u8,
                    C674xOpKind::XorRr as u8,
                    C674xOpKind::CmpeqRr as u8,
                    C674xOpKind::CmpltRr as u8,
                    C674xOpKind::CmpgtRr as u8,
                    C674xOpKind::CmpltuRr as u8,
                    C674xOpKind::CmpgtuRr as u8,
                ];
                out.src1 = creg3(s, rs, (hw >> 13) & 7);
                out.src2 = creg3(xside, rs, (hw >> 7) & 7);
                out.dst = ((if s != 0 { 32 } else { 0 }) + ((hw >> 4) & 1)) as u8;
                out.op = L2C_OPS[((j11 << 2) | ((hw >> 5) & 3)) as usize];
                return true;
            }
        }
        // Compact .S branches & ALU
        if low2 == 1 {
            let j3 = (hw >> 3) & 1;
            let j4 = (hw >> 4) & 1;
            let j5 = (hw >> 5) & 1;
            let j10 = (hw >> 10) & 1;
            let j11 = (hw >> 11) & 1;
            if j3 == 1 && br != 0 {
                let pce1 = ci.addr & !31;
                if j5 == 0 && j4 == 1 {
                    let disp = sext32((hw >> 6) & 0x3ff, 10);
                    out.op = C674xOpKind::Callp as u8;
                    out.dst = if s != 0 { reg_b(3) } else { reg_a(3) };
                    out.imm = pce1.wrapping_add((disp as u32) << 2);
                    out.addr = ci.packet_next;
                    return true;
                }
                if (hw & 0xc000) == 0xc000 {
                    out.imm = pce1.wrapping_add(((hw >> 6) & 0xff) << 1);
                } else {
                    let disp = sext32((hw >> 6) & 0x7f, 7);
                    out.imm = pce1.wrapping_add((disp as u32) << 1);
                }
                out.op = C674xOpKind::BImm as u8;
                return true;
            }
            if j3 == 1 && br == 0 && j10 == 0 && (sat == 0 || j11 != 0) {
                out.src1 = creg3(s, rs, (hw >> 13) & 7);
                out.src2 = creg3(xside, rs, (hw >> 7) & 7);
                out.dst = creg3(s, rs, (hw >> 4) & 7);
                out.op = if j11 != 0 {
                    C674xOpKind::SubRr as u8
                } else {
                    C674xOpKind::AddRr as u8
                };
                return true;
            }
            if j3 == 1 && br == 0 && j10 == 1 {
                const SH_TBL: [u32; 8] = [16, 1, 2, 3, 4, 5, 6, 8];
                out.src2 = creg3(xside, rs, (hw >> 7) & 7);
                out.dst = creg3(s, rs, (hw >> 4) & 7);
                out.imm = SH_TBL[((hw >> 13) & 7) as usize];
                out.op = if j11 != 0 {
                    C674xOpKind::ShrRi as u8
                } else {
                    C674xOpKind::ShlRi as u8
                };
                return true;
            }
            if j3 == 0 && j4 == 1 {
                let ucst8 = (((hw >> 5) & 3) << 5)
                    | (((hw >> 10) & 1) << 7)
                    | (((hw >> 11) & 3) << 3)
                    | ((hw >> 13) & 7);
                out.dst = creg3(s, rs, (hw >> 7) & 7);
                out.imm = ucst8;
                out.op = C674xOpKind::Mvk as u8;
                return true;
            }
            if j3 == 0 && j4 == 0 {
                let j6 = (hw >> 6) & 1;
                let op = (j6 << 1) | j5;
                let r97 = creg3(s, rs, (hw >> 7) & 7);
                if j10 == 1 {
                    if op < 3 && (op < 2 || sat == 0) {
                        let sh = (((hw >> 11) & 3) << 3) | ((hw >> 13) & 7);
                        out.dst = r97;
                        out.src2 = r97;
                        out.imm = sh;
                        out.op = match op {
                            0 => C674xOpKind::ShlRi as u8,
                            1 => C674xOpKind::ShrRi as u8,
                            _ => C674xOpKind::ShruRi as u8,
                        };
                        return true;
                    }
                } else if op == 3 {
                    let dst = creg3(s, rs, (hw >> 13) & 7);
                    let sub = (t << 1) | j11;
                    out.dst = dst;
                    out.src2 = r97;
                    match sub {
                        0 => {
                            out.op = C674xOpKind::ExtI as u8;
                            out.src1 = 16;
                            out.aux = 16;
                        }
                        1 => {
                            out.op = C674xOpKind::ExtI as u8;
                            out.src1 = 24;
                            out.aux = 24;
                        }
                        2 => {
                            out.op = C674xOpKind::AndRi as u8;
                            out.imm = 0xffff;
                        }
                        _ => {
                            out.op = C674xOpKind::AndRi as u8;
                            out.imm = 0xff;
                        }
                    }
                    return true;
                } else {
                    let bit = (((hw >> 11) & 3) << 3) | ((hw >> 13) & 7);
                    if op == 0 {
                        out.dst = if s != 0 { reg_b(0) } else { reg_a(0) };
                        out.src2 = r97;
                        out.src1 = bit as u8;
                        out.aux = 31;
                        out.op = C674xOpKind::ExtuI as u8;
                    } else if op == 1 {
                        out.dst = r97;
                        out.src2 = r97;
                        out.imm = 1u32 << bit;
                        out.op = C674xOpKind::OrRi as u8;
                    } else {
                        out.dst = r97;
                        out.src2 = r97;
                        out.imm = !(1u32 << bit);
                        out.op = C674xOpKind::AndRi as u8;
                    }
                    return true;
                }
            }
        }
        // Compact low2 == 3
        if low2 == 3 {
            if (hw & 0x001e) == 0x001e {
                if sat == 0 {
                    const M3_OPS: [u8; 4] = [
                        C674xOpKind::Mpy as u8,
                        C674xOpKind::Mpyh as u8,
                        C674xOpKind::Mpylh as u8,
                        C674xOpKind::Mpyhl as u8,
                    ];
                    out.src1 = creg3(s, rs, (hw >> 13) & 7);
                    out.src2 = creg3(xside, rs, (hw >> 7) & 7);
                    out.dst = creg_pair2(s, rs, (hw >> 10) & 3);
                    out.op = M3_OPS[((hw >> 5) & 3) as usize];
                    return true;
                }
                if *cold_count >= cold_cap {
                    return false;
                }
                out.op = C674xOpKind::Cold16 as u8;
                out.imm = *cold_count;
                cold_pool[*cold_count as usize] = *ci;
                *cold_count += 1;
                return true;
            }
            if (hw & 0x187e) == 0x006e {
                out.op = C674xOpKind::BReg as u8;
                out.src2 = (32 + ((hw >> 7) & 0xf)) as u8;
                return true;
            }
            if (hw & 0x1c7e) == 0x0c76 {
                let ucst5 = (((hw >> 8) & 3) << 3) | ((hw >> 13) & 7);
                let delta = ucst5 << 2;
                out.src2 = reg_b(15);
                out.dst = reg_b(15);
                out.imm = if ((hw >> 7) & 1) != 0 {
                    0u32.wrapping_sub(delta)
                } else {
                    delta
                };
                out.op = C674xOpKind::AddRi as u8;
                return true;
            }
            if ((hw >> 5) & 1) == 0 {
                if ((hw >> 6) & 1) == 0 {
                    out.src2 = ((if xside != 0 { 32 } else { 0 }) + ((hw >> 7) & 31)) as u8;
                    out.dst = creg3(s, rs, (hw >> 13) & 7);
                } else {
                    out.src2 = creg3(xside, rs, (hw >> 7) & 7);
                    out.dst = ((if s != 0 { 32 } else { 0 })
                        + ((((hw >> 10) & 3) << 3) | ((hw >> 13) & 7)))
                        as u8;
                }
                out.op = C674xOpKind::Mv as u8;
                return true;
            }
            let j6 = (hw >> 6) & 1;
            let u = (hw >> 3) & 3;
            let j10 = (hw >> 10) & 1;
            let j11 = (hw >> 11) & 1;
            if j6 == 0 {
                if u == 2 {
                    if j10 == 0 {
                        let r15 = creg3(s, rs, (hw >> 13) & 7);
                        out.src1 = r15;
                        out.src2 = creg3(xside, rs, (hw >> 7) & 7);
                        out.dst = r15;
                        out.op = if j11 != 0 {
                            C674xOpKind::SubRr as u8
                        } else {
                            C674xOpKind::AddRr as u8
                        };
                        return true;
                    }
                    let ucst5 = (((hw >> 11) & 3) << 3) | ((hw >> 13) & 7);
                    out.src2 = reg_b(15);
                    out.dst = creg3(s, rs, (hw >> 7) & 7);
                    out.imm = ucst5 << 2;
                    out.op = C674xOpKind::AddRi as u8;
                    return true;
                }
                if u == 0 && j10 == 1 {
                    let raw5 = (t << 4) | (j11 << 3) | ((hw >> 13) & 7);
                    out.dst = creg3(s, rs, (hw >> 7) & 7);
                    out.imm = sext32(raw5, 5) as u32;
                    out.op = C674xOpKind::Mvk as u8;
                    return true;
                }
                if u == 0 && j10 == 0 {
                    out.src2 = creg3(s, rs, (hw >> 7) & 7);
                    out.dst = ((if s != 0 { 32 } else { 0 }) + j11) as u8;
                    if t == 0 {
                        out.imm = (hw >> 13) & 7;
                        out.op = C674xOpKind::CmpeqRi as u8;
                    } else {
                        const CMP_OPS: [u8; 4] = [
                            C674xOpKind::CmpltRi as u8,
                            C674xOpKind::CmpgtRi as u8,
                            C674xOpKind::CmpltuRi as u8,
                            C674xOpKind::CmpgtuRi as u8,
                        ];
                        out.imm = (hw >> 13) & 1;
                        out.op = CMP_OPS[((hw >> 14) & 3) as usize];
                    }
                    return true;
                }
                if u == 1 {
                    if j10 == 0 {
                        let r15 = creg3(s, rs, (hw >> 13) & 7);
                        out.src1 = r15;
                        out.src2 = creg3(xside, rs, (hw >> 7) & 7);
                        out.dst = r15;
                        out.op = if j11 != 0 {
                            C674xOpKind::SubRr as u8
                        } else {
                            C674xOpKind::AddRr as u8
                        };
                        return true;
                    }
                    let ucst5 = (((hw >> 11) & 3) << 3) | ((hw >> 13) & 7);
                    let r97 = creg3(s, rs, (hw >> 7) & 7);
                    out.src2 = r97;
                    out.dst = r97;
                    out.imm = ucst5;
                    out.op = C674xOpKind::AddRi as u8;
                    return true;
                }
            } else {
                if t == 0 && j11 == 1 && j10 == 0 {
                    out.dst = creg3(s, rs, (hw >> 7) & 7);
                    out.imm = (hw >> 13) & 1;
                    out.op = C674xOpKind::Mvk as u8;
                    return true;
                }
                if t == 1 && j11 == 1 && j10 == 0 {
                    let op13 = (hw >> 13) & 7;
                    let r97 = creg3(s, rs, (hw >> 7) & 7);
                    if op13 == 0 || op13 == 1 {
                        out.dst = r97;
                        out.imm = op13;
                        out.op = C674xOpKind::Mvk as u8;
                        return true;
                    }
                    if op13 == 2 && (u == 0 || u == 1) {
                        out.dst = r97;
                        out.src2 = r97;
                        out.imm = 0;
                        out.op = C674xOpKind::SubIr as u8;
                        return true;
                    }
                    if op13 == 3 {
                        out.dst = r97;
                        out.src2 = r97;
                        out.imm = 0xffff_ffff;
                        out.op = C674xOpKind::AddRi as u8;
                        return true;
                    }
                    if op13 == 5 {
                        out.dst = r97;
                        out.src2 = r97;
                        out.imm = 1;
                        out.op = C674xOpKind::AddRi as u8;
                        return true;
                    }
                    if op13 == 7 {
                        out.dst = r97;
                        out.src2 = r97;
                        out.imm = 1;
                        out.op = C674xOpKind::XorRi as u8;
                        return true;
                    }
                }
            }
        }

        if *cold_count >= cold_cap {
            return false;
        }
        out.op = C674xOpKind::Cold16 as u8;
        out.imm = *cold_count;
        cold_pool[*cold_count as usize] = *ci;
        *cold_count += 1;
        return true;
    }

    // ---- Standard 32-bit Instruction Pre-Decode ----
    let w = ci.raw;
    let creg = (w >> 29) & 7;
    let z = (w >> 28) & 1;
    let s = (w >> 1) & 1;
    let x = (w >> 12) & 1;
    let low3 = (w >> 2) & 7;
    let rd_idx = bits_u32(w, 23, 5);
    let r2_idx = bits_u32(w, 18, 5);
    let r1_idx = bits_u32(w, 13, 5);
    let dst = ((if s != 0 { 32 } else { 0 }) + rd_idx) as u8;
    let s1_loc = ((if s != 0 { 32 } else { 0 }) + r1_idx) as u8;
    let s1_x = ((if (s ^ x) != 0 { 32 } else { 0 }) + r1_idx) as u8;
    let s2_loc = ((if s != 0 { 32 } else { 0 }) + r2_idx) as u8;
    let s2_x = ((if (s ^ x) != 0 { 32 } else { 0 }) + r2_idx) as u8;
    let p2_x = ((if (s ^ x) != 0 { 32 } else { 0 }) + (r2_idx & 0x1e)) as u8;
    let pdst = ((if s != 0 { 32 } else { 0 }) + (rd_idx & 0x1e)) as u8;
    let scst5 = sext32(r1_idx, 5);
    let ucst5 = r1_idx;
    let unpred_ext = creg == 0 && z == 1;

    if (w & 0xfffe_1ffc) == 0 {
        out.op = C674xOpKind::Nop as u8;
        return true;
    }
    if unpred_ext {
        out.pred_reg = 0xff;
        out.pred_inv = 0;
    }

    match low3 {
        1 | 5 => {
            let mode = (w >> 9) & 15;
            let op = (w >> 4) & 7;
            let bit8 = (w >> 8) & 1;
            if (mode & 4) == 0 && bit8 == 0 {
                let y = (w >> 7) & 1;
                let base = ((if y != 0 { 32 } else { 0 }) + r2_idx) as u8;
                let fast = if low3 == 1 {
                    match op {
                        0 => Some((C674xOpKind::LdhuImm as u8, 1u32)),
                        2 => Some((C674xOpKind::LdbImm as u8, 0u32)),
                        4 => Some((C674xOpKind::LdhImm as u8, 1u32)),
                        6 => Some((C674xOpKind::LdwImm as u8, 2u32)),
                        _ => None,
                    }
                } else {
                    match op {
                        1 => Some((C674xOpKind::LdbuImm as u8, 0u32)),
                        3 => Some((C674xOpKind::StbImm as u8, 0u32)),
                        5 => Some((C674xOpKind::SthImm as u8, 1u32)),
                        7 => Some((C674xOpKind::StwImm as u8, 2u32)),
                        _ => None,
                    }
                };
                if let Some((fast_op, scale)) = fast {
                    let delta = ucst5 << scale;
                    let amode = if (mode & 8) == 0 {
                        0u8
                    } else if (mode & 2) == 0 {
                        1u8
                    } else {
                        2u8
                    };
                    let neg = (mode & 1) == 0;
                    out.op = fast_op;
                    out.dst = dst;
                    out.src2 = base;
                    out.imm = if neg { 0u32.wrapping_sub(delta) } else { delta };
                    out.aux = amode | amr_flag_for_slot(base);
                    return true;
                }
            } else if (mode & 4) == 0 && bit8 == 1 && low3 == 1 && (op == 4 || op == 6) {
                let y = (w >> 7) & 1;
                let base = ((if y != 0 { 32 } else { 0 }) + r2_idx) as u8;
                let delta = ucst5 << 3;
                let amode = if (mode & 8) == 0 {
                    0u8
                } else if (mode & 2) == 0 {
                    1u8
                } else {
                    2u8
                };
                let neg = (mode & 1) == 0;
                out.op = if op == 6 {
                    C674xOpKind::LddwImm as u8
                } else {
                    C674xOpKind::StdwImm as u8
                };
                out.dst = pdst;
                out.src2 = base;
                out.imm = if neg { 0u32.wrapping_sub(delta) } else { delta };
                out.aux = amode | amr_flag_for_slot(base);
                return true;
            }
        }
        3 | 7 => {
            let base = if ((w >> 7) & 1) != 0 {
                reg_b(15)
            } else {
                reg_b(14)
            };
            let off15 = bits_u32(w, 8, 15);
            let op = (w >> 4) & 7;
            if low3 == 7 && unpred_ext {
                let sh = if op == 3 {
                    0
                } else if op == 5 {
                    1
                } else {
                    2
                };
                out.op = C674xOpKind::AddRi as u8;
                out.dst = dst;
                out.src2 = base;
                out.imm = off15 << sh;
                return true;
            }
            out.dst = dst;
            out.src2 = base;
            out.aux = 0;
            if low3 == 3 {
                match op {
                    0 => {
                        out.op = C674xOpKind::LdhuImm as u8;
                        out.imm = off15 << 1;
                        return true;
                    }
                    2 => {
                        out.op = C674xOpKind::LdbImm as u8;
                        out.imm = off15;
                        return true;
                    }
                    4 => {
                        out.op = C674xOpKind::LdhImm as u8;
                        out.imm = off15 << 1;
                        return true;
                    }
                    6 => {
                        out.op = C674xOpKind::LdwImm as u8;
                        out.imm = off15 << 2;
                        return true;
                    }
                    _ => {}
                }
            } else {
                match op {
                    1 => {
                        out.op = C674xOpKind::LdbuImm as u8;
                        out.imm = off15;
                        return true;
                    }
                    3 => {
                        out.op = C674xOpKind::StbImm as u8;
                        out.imm = off15;
                        return true;
                    }
                    5 => {
                        out.op = C674xOpKind::SthImm as u8;
                        out.imm = off15 << 1;
                        return true;
                    }
                    7 => {
                        out.op = C674xOpKind::StwImm as u8;
                        out.imm = off15 << 2;
                        return true;
                    }
                    _ => {}
                }
            }
        }
        2 => {
            let op7 = w & 0x0000_007c;
            if op7 == 0x28 {
                out.op = C674xOpKind::Mvk as u8;
                out.dst = dst;
                out.imm = sext32(bits_u32(w, 7, 16), 16) as u32;
                return true;
            }
            if op7 == 0x68 {
                out.op = C674xOpKind::Mvkh as u8;
                out.dst = dst;
                out.imm = bits_u32(w, 7, 16) << 16;
                return true;
            }
            let op8 = w & 0x0000_00fc;
            out.dst = dst;
            out.src2 = s2_loc;
            out.src1 = bits_u32(w, 13, 5) as u8;
            out.aux = bits_u32(w, 8, 5) as u8;
            match op8 {
                0x08 => {
                    out.op = C674xOpKind::ExtuI as u8;
                    return true;
                }
                0x48 => {
                    out.op = C674xOpKind::ExtI as u8;
                    return true;
                }
                0x88 => {
                    out.op = C674xOpKind::SetI as u8;
                    return true;
                }
                0xc8 => {
                    out.op = C674xOpKind::ClrI as u8;
                    return true;
                }
                _ => {}
            }
        }
        4 => {
            if (w & 0x0000_007c) == 0x0000_0010 {
                let disp = sext32(bits_u32(w, 7, 21), 21);
                out.imm = (ci.addr & !31).wrapping_add((disp as u32) << 2);
                if unpred_ext {
                    out.op = C674xOpKind::Callp as u8;
                    out.dst = if s != 0 { reg_b(3) } else { reg_a(3) };
                    out.addr = ci.packet_next;
                } else {
                    out.op = C674xOpKind::BImm as u8;
                }
                return true;
            }
            if (w & 0x0000_007c) == 0x0000_0050 {
                out.op = C674xOpKind::AddRi as u8;
                out.dst = dst;
                out.src2 = dst;
                out.imm = sext32(bits_u32(w, 7, 16), 16) as u32;
                return true;
            }
            if (w & 0x0000_0ffc) == 0x0000_0d70 {
                out.op = C674xOpKind::SubRr as u8;
                out.dst = dst;
                out.src1 = s2_x;
                out.src2 = s1_loc;
                return true;
            }
            if (w & 0x0000_0ffc) == 0x0000_05f0 && !unpred_ext {
                out.op = C674xOpKind::Mpysp2dp as u8;
                out.dst = pdst;
                out.src1 = s1_loc;
                out.src2 = s2_x;
                out.aux = if s != 0 { 16 } else { 0 };
                return true;
            }
        }
        6 => {
            let op = w & 0x0000_0ffc;
            out.dst = dst;
            out.src1 = s1_loc;
            out.src2 = s2_x;
            out.aux = if s != 0 { 16 } else { 0 };
            match op {
                0x0058 => {
                    if scst5 == 0 {
                        out.op = C674xOpKind::Mv as u8;
                        return true;
                    }
                    out.op = C674xOpKind::AddRi as u8;
                    out.imm = scst5 as u32;
                    return true;
                }
                0x0078 => {
                    out.op = C674xOpKind::AddRr as u8;
                    return true;
                }
                0x0098 => {
                    out.op = C674xOpKind::Sub2 as u8;
                    return true;
                }
                0x00b8 => {
                    out.op = C674xOpKind::Add2 as u8;
                    return true;
                }
                0x00d8 => {
                    out.op = C674xOpKind::SubIr as u8;
                    out.imm = scst5 as u32;
                    return true;
                }
                0x00f8 => {
                    out.op = C674xOpKind::SubRr as u8;
                    return true;
                }
                0x02f8 => {
                    out.op = C674xOpKind::SubRr as u8;
                    out.src1 = s1_x;
                    out.src2 = s2_loc;
                    return true;
                }
                0x0138 => {
                    out.op = C674xOpKind::Dpsp as u8;
                    out.src2 = p2_x;
                    return true;
                }
                0x0218 | 0x0e18 => {
                    out.op = C674xOpKind::Addsp as u8;
                    return true;
                }
                0x0238 | 0x0e38 => {
                    out.op = C674xOpKind::Subsp as u8;
                    return true;
                }
                0x02b8 => {
                    out.op = C674xOpKind::Subsp as u8;
                    out.src1 = s1_x;
                    out.src2 = s2_loc;
                    return true;
                }
                // 0x0eb8 (reverse SUBSP.S) falls through to Cold32 to preserve src1/src2 NaN/denormal FADCR flags.
                0x0358 if r1_idx == 5 => {
                    out.op = C674xOpKind::Mvk as u8;
                    out.imm = sext32(r2_idx, 5) as u32;
                    return true;
                }
                0x0738 => {
                    out.op = C674xOpKind::Intdp as u8;
                    out.dst = pdst;
                    return true;
                }
                0x0958 => {
                    out.op = C674xOpKind::Intsp as u8;
                    return true;
                }
                0x08d8 => {
                    out.op = C674xOpKind::CmpgtRi as u8;
                    out.imm = scst5 as u32;
                    return true;
                }
                0x08f8 => {
                    out.op = C674xOpKind::CmpgtRr as u8;
                    return true;
                }
                0x09d8 => {
                    out.op = C674xOpKind::CmpgtuRi as u8;
                    out.imm = ucst5;
                    return true;
                }
                0x09f8 => {
                    out.op = C674xOpKind::CmpgtuRr as u8;
                    return true;
                }
                0x0a58 => {
                    out.op = C674xOpKind::CmpeqRi as u8;
                    out.imm = scst5 as u32;
                    return true;
                }
                0x0a78 => {
                    out.op = C674xOpKind::CmpeqRr as u8;
                    return true;
                }
                0x0ad8 => {
                    out.op = C674xOpKind::CmpltRi as u8;
                    out.imm = scst5 as u32;
                    return true;
                }
                0x0af8 => {
                    out.op = C674xOpKind::CmpltRr as u8;
                    return true;
                }
                0x0bd8 => {
                    out.op = C674xOpKind::CmpltuRi as u8;
                    out.imm = ucst5;
                    return true;
                }
                0x0bf8 => {
                    out.op = C674xOpKind::CmpltuRr as u8;
                    return true;
                }
                0x0d58 => {
                    out.op = C674xOpKind::LmbdI as u8;
                    out.imm = ucst5 & 1;
                    return true;
                }
                0x0d78 => {
                    out.op = C674xOpKind::LmbdR as u8;
                    return true;
                }
                0x0dd8 => {
                    out.op = C674xOpKind::XorRi as u8;
                    out.imm = scst5 as u32;
                    return true;
                }
                0x0df8 => {
                    out.op = C674xOpKind::XorRr as u8;
                    return true;
                }
                0x0f58 => {
                    out.op = C674xOpKind::AndRi as u8;
                    out.imm = scst5 as u32;
                    return true;
                }
                0x0f78 => {
                    out.op = C674xOpKind::AndRr as u8;
                    return true;
                }
                0x0f98 => {
                    out.op = C674xOpKind::AndnRr as u8;
                    return true;
                }
                0x0fd8 => {
                    if scst5 == 0 {
                        out.op = C674xOpKind::Mv as u8;
                        return true;
                    }
                    out.op = C674xOpKind::OrRi as u8;
                    out.imm = scst5 as u32;
                    return true;
                }
                0x0ff8 => {
                    out.op = C674xOpKind::OrRr as u8;
                    return true;
                }
                _ => {}
            }
        }
        0 => {
            if (w & 0x0f83_effe) == 0x0000_0362 || (w & 0x0f83_0ffe) == 0x0080_0362 {
                out.op = C674xOpKind::BReg as u8;
                out.src2 = s2_x;
                return true;
            }
            if (w & 0x0000_1ffc) == 0x0000_0120 {
                let disp = sext32(bits_u32(w, 16, 12), 12);
                let sh = if (ci.hdr_br_sat & 8) != 0 { 1 } else { 2 };
                out.op = C674xOpKind::BImm as u8;
                out.imm = (ci.addr & !31).wrapping_add((disp as u32) << sh);
                return true;
            }
            if (w & 0x0000_1ffe) == 0x0000_0162 {
                let disp = sext32(bits_u32(w, 16, 7), 7);
                out.op = C674xOpKind::Mvk as u8;
                out.dst = dst;
                out.imm = (ci.addr & !31).wrapping_add((disp as u32) << 2);
                return true;
            }
            if (w & 0x007c_1ffc) == 0x0000_0040 {
                out.op = C674xOpKind::Mvk as u8;
                out.dst = dst;
                out.imm = scst5 as u32;
                return true;
            }
            let op = w & 0x0000_0ffc;
            out.dst = dst;
            out.src1 = s1_loc;
            out.src2 = s2_x;
            out.aux = if s != 0 { 16 } else { 0 };
            match op {
                0x0840 if x == 0 => {
                    out.op = C674xOpKind::AddRr as u8;
                    out.src2 = s2_loc;
                    return true;
                }
                0x08c0 if x == 0 => {
                    out.op = C674xOpKind::SubRr as u8;
                    out.src1 = s2_loc;
                    out.src2 = s1_loc;
                    return true;
                }
                0x0940 if x == 0 => {
                    out.op = C674xOpKind::AddRi as u8;
                    out.src2 = s2_loc;
                    out.imm = ucst5;
                    return true;
                }
                0x09c0 if x == 0 => {
                    out.op = C674xOpKind::AddRi as u8;
                    out.src2 = s2_loc;
                    out.imm = 0u32.wrapping_sub(ucst5);
                    return true;
                }
                0x0080 => {
                    out.op = C674xOpKind::Mpyh as u8;
                    return true;
                }
                0x0480 => {
                    out.op = C674xOpKind::Mpyhl as u8;
                    return true;
                }
                0x0800 => {
                    out.op = C674xOpKind::Mpy32 as u8;
                    return true;
                }
                0x0880 => {
                    out.op = C674xOpKind::Mpylh as u8;
                    return true;
                }
                0x0c80 => {
                    out.op = C674xOpKind::Mpy as u8;
                    return true;
                }
                0x0e00 => {
                    out.op = C674xOpKind::Mpysp as u8;
                    return true;
                }
                0x0f80 => {
                    out.op = C674xOpKind::Mpyu as u8;
                    return true;
                }
                0x0060 => {
                    out.op = C674xOpKind::Add2 as u8;
                    return true;
                }
                0x00a0 => {
                    out.op = C674xOpKind::Spdp as u8;
                    out.dst = pdst;
                    return true;
                }
                0x01a0 => {
                    if scst5 == 0 {
                        out.op = C674xOpKind::Mv as u8;
                        return true;
                    }
                    out.op = C674xOpKind::AddRi as u8;
                    out.imm = scst5 as u32;
                    return true;
                }
                0x01e0 => {
                    out.op = C674xOpKind::AddRr as u8;
                    return true;
                }
                0x02a0 => {
                    out.op = C674xOpKind::XorRi as u8;
                    out.imm = scst5 as u32;
                    return true;
                }
                0x02e0 => {
                    out.op = C674xOpKind::XorRr as u8;
                    return true;
                }
                0x0460 => {
                    out.op = C674xOpKind::Sub2 as u8;
                    return true;
                }
                0x05a0 => {
                    out.op = C674xOpKind::SubIr as u8;
                    out.imm = scst5 as u32;
                    return true;
                }
                0x05e0 => {
                    out.op = C674xOpKind::SubRr as u8;
                    return true;
                }
                0x06a0 => {
                    if scst5 == 0 {
                        out.op = C674xOpKind::Mv as u8;
                        return true;
                    }
                    out.op = C674xOpKind::OrRi as u8;
                    out.imm = scst5 as u32;
                    return true;
                }
                0x06e0 => {
                    out.op = C674xOpKind::OrRr as u8;
                    return true;
                }
                0x07a0 => {
                    out.op = C674xOpKind::AndRi as u8;
                    out.imm = scst5 as u32;
                    return true;
                }
                0x07e0 => {
                    out.op = C674xOpKind::AndRr as u8;
                    return true;
                }
                0x09a0 => {
                    out.op = C674xOpKind::ShruRi as u8;
                    out.imm = ucst5;
                    return true;
                }
                0x09e0 => {
                    out.op = C674xOpKind::ShruRr as u8;
                    return true;
                }
                0x0ca0 => {
                    out.op = C674xOpKind::ShlRi as u8;
                    out.imm = ucst5;
                    return true;
                }
                0x0ce0 => {
                    out.op = C674xOpKind::ShlRr as u8;
                    return true;
                }
                0x0da0 => {
                    out.op = C674xOpKind::ShrRi as u8;
                    out.imm = ucst5;
                    return true;
                }
                0x0de0 => {
                    out.op = C674xOpKind::ShrRr as u8;
                    return true;
                }
                _ => {}
            }
        }
        _ => {}
    }

    if *cold_count >= cold_cap {
        return false;
    }
    out.op = C674xOpKind::Cold32 as u8;
    out.imm = *cold_count;
    cold_pool[*cold_count as usize] = *ci;
    *cold_count += 1;
    true
}

/// Marks the 512-byte L2 page containing `addr` as holding cached code.
#[inline]
pub(crate) fn cache_mark_code_addr(cache: &mut C674xPktCache, l2_base: u32, addr: u32) {
    let off = addr.wrapping_sub(l2_base);
    let pg = off >> 9;
    if pg < 512 {
        cache.code_page_mask[(pg >> 6) as usize] |= 1u64 << (pg & 63);
    }
}

/// Compiles a cache-missing execute packet at `pc` into `cpu.cache`.
#[inline(never)]
pub(crate) fn cache_compile_miss<B: C674xBus + ?Sized>(
    cpu: &mut C674xCpu,
    bus: &mut B,
    pc: u32,
) -> Option<C674xCachedPkt> {
    let l2_base = bus.l2_base();
    let off = pc.wrapping_sub(l2_base);
    if cpu.cache.is_none() || (off & 1) != 0 || ((off >> 1) as usize) >= L2_HW_COUNT {
        return None;
    }
    let hw_idx = (off >> 1) as usize;

    let mut pkt = C674xPacket::default();
    if !fetch_packet(cpu, bus, pc, &mut pkt) {
        return None;
    }

    let need_flush = {
        let cache = cpu.cache.as_ref()?;
        (cache.pkt_count as usize) >= PKT_POOL_CAP
            || (cache.op_count as usize) + usize::from(pkt.count) * 2 + 2 > OP_POOL_CAP
            || (cache.cold_count as usize) + usize::from(pkt.count) + 2 > COLD_POOL_CAP
    };
    if need_flush {
        cpu.cache_invalidate_with_bus(bus);
    }

    let cache = cpu.cache.as_mut()?;
    let slot = cache.pkt_count as u16;
    cache.pkt_count += 1;

    let op_start = cache.op_count;
    let mut compile_failed = false;
    for &ci in &pkt.insns[..usize::from(pkt.count)] {
        let mut tmp = C674xOp::default();
        if !compile_op(
            &ci,
            &mut tmp,
            cache.cold_insns.as_mut_slice(),
            &mut cache.cold_count,
            COLD_POOL_CAP as u32,
        ) {
            compile_failed = true;
            break;
        }
        if tmp.op != C674xOpKind::Nop as u8 {
            if tmp.pred_reg != 0xff
                && tmp.op != C674xOpKind::Cold32 as u8
                && tmp.op != C674xOpKind::Cold16 as u8
            {
                let pred_idx = cache.op_count as usize;
                cache.op_count += 1;
                cache.ops[pred_idx] = C674xOp {
                    op: C674xOpKind::SkipIfFalse as u8,
                    pred_reg: tmp.pred_reg,
                    pred_inv: tmp.pred_inv,
                    ..C674xOp::default()
                };
                tmp.pred_reg = 0xff;
            }
            let idx = cache.op_count as usize;
            cache.op_count += 1;
            cache.ops[idx] = tmp;
        }
        cache_mark_code_addr(cache, l2_base, ci.addr);
        cache_mark_code_addr(cache, l2_base, (ci.addr & !31).wrapping_add(28));
    }
    if compile_failed {
        cpu.cache_invalidate_with_bus(bus);
        return None;
    }

    let count = (cache.op_count - op_start) as u8;
    let end_idx = cache.op_count as usize;
    cache.op_count += 1;
    cache.ops[end_idx].op = C674xOpKind::End as u8;

    let mut cold_ctrl_idx = 0u16;
    if pkt.sploop_idx >= 0 {
        cold_ctrl_idx = cache.cold_count as u16;
        cache.cold_insns[cache.cold_count as usize] = pkt.insns[pkt.sploop_idx as usize];
        cache.cold_count += 1;
    } else if pkt.idle_idx >= 0 {
        cold_ctrl_idx = cache.cold_count as u16;
        cache.cold_insns[cache.cold_count as usize] = pkt.insns[pkt.idle_idx as usize];
        cache.cold_count += 1;
    }

    let cp = C674xCachedPkt {
        next_pc: pkt.next_pc,
        op_start,
        count,
        span: pkt.span,
        spmask_bits: pkt.spmask_bits,
        sploop_idx: pkt.sploop_idx,
        idle_idx: pkt.idle_idx,
        has_ctrl: u8::from(pkt.idle_idx >= 0) | (u8::from(pkt.sploop_idx >= 0) << 1),
        cold_ctrl_idx,
    };
    cache.pkts[usize::from(slot)] = cp;
    cache_mark_code_addr(cache, l2_base, pc);
    cache.pkt_idx[hw_idx] = slot;
    Some(cp)
}

/// Looks up `pc` in the attached packet cache, compiling on miss.
#[inline]
pub(crate) fn cache_lookup_or_compile<B: C674xBus + ?Sized>(
    cpu: &mut C674xCpu,
    bus: &mut B,
    pc: u32,
) -> Option<C674xCachedPkt> {
    let l2_base = bus.l2_base();
    let l2_size = bus.l2_ram().len() as u32;
    let off = pc.wrapping_sub(l2_base);
    if let Some(cache) = cpu.cache.as_ref()
        && off < l2_size
        && (off & 1) == 0
    {
        let slot = cache.pkt_idx[(off >> 1) as usize];
        if slot != 0xffff {
            return Some(cache.pkts[usize::from(slot)]);
        }
    }
    cache_compile_miss(cpu, bus, pc)
}
