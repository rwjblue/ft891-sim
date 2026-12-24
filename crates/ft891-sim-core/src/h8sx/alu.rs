//! H8SX ALU, flag computation, shifts/rotates, bit operations, and generalized
//! effective-address decoding helpers.

#![allow(clippy::inline_always)]

use super::{ADDR_MASK, CCR_C, CCR_H, CCR_N, CCR_V, CCR_Z, H8sxBus, H8sxCpu, ObsHook};

/// Post-increment/decrement register update produced by [`H8sxCpu::decode_h8sx_ea`].
pub(crate) type PostUpdate = Option<(usize, i32)>;

#[inline(always)]
pub(crate) const fn sext16_addr(a: u16) -> u32 {
    (a as i16 as i32 as u32) & ADDR_MASK
}

impl H8sxCpu {
    #[inline(always)]
    pub(crate) const fn aa8_addr(&self, a: u8) -> u32 {
        ((self.sbr & 0xffff_ff00) | (a as u32)) & ADDR_MASK
    }

    #[inline(always)]
    pub(crate) fn set_nz_v0_8(&mut self, r: u8) {
        let mut f = self.ccr & !(CCR_N | CCR_Z | CCR_V);
        if (r & 0x80) != 0 {
            f |= CCR_N;
        }
        if r == 0 {
            f |= CCR_Z;
        }
        self.ccr = f;
    }

    #[inline(always)]
    pub(crate) fn set_nz_v0_16(&mut self, r: u16) {
        let mut f = self.ccr & !(CCR_N | CCR_Z | CCR_V);
        if (r & 0x8000) != 0 {
            f |= CCR_N;
        }
        if r == 0 {
            f |= CCR_Z;
        }
        self.ccr = f;
    }

    #[inline(always)]
    pub(crate) fn set_nz_v0_32(&mut self, r: u32) {
        let mut f = self.ccr & !(CCR_N | CCR_Z | CCR_V);
        if (r & 0x8000_0000) != 0 {
            f |= CCR_N;
        }
        if r == 0 {
            f |= CCR_Z;
        }
        self.ccr = f;
    }

    #[inline]
    pub(crate) fn alu_add8(&mut self, d: u8, s: u8, cin: u8, sticky_z: bool) -> u8 {
        let res = u16::from(d) + u16::from(s) + u16::from(cin);
        let r = res as u8;
        let mut f = self.ccr & !(CCR_H | CCR_N | CCR_Z | CCR_V | CCR_C);
        if ((d & 0x0f) + (s & 0x0f) + cin) > 0x0f {
            f |= CCR_H;
        }
        if (r & 0x80) != 0 {
            f |= CCR_N;
        }
        if sticky_z {
            if r == 0 && (self.ccr & CCR_Z) != 0 {
                f |= CCR_Z;
            }
        } else if r == 0 {
            f |= CCR_Z;
        }
        if (!(d ^ s) & (d ^ r) & 0x80) != 0 {
            f |= CCR_V;
        }
        if (res & 0x100) != 0 {
            f |= CCR_C;
        }
        self.ccr = f;
        r
    }

    #[inline]
    pub(crate) fn alu_add16(&mut self, d: u16, s: u16, cin: u16, sticky_z: bool) -> u16 {
        let res = u32::from(d) + u32::from(s) + u32::from(cin);
        let r = res as u16;
        let mut f = self.ccr & !(CCR_H | CCR_N | CCR_Z | CCR_V | CCR_C);
        if ((d & 0x0fff) + (s & 0x0fff) + cin) > 0x0fff {
            f |= CCR_H;
        }
        if (r & 0x8000) != 0 {
            f |= CCR_N;
        }
        if sticky_z {
            if r == 0 && (self.ccr & CCR_Z) != 0 {
                f |= CCR_Z;
            }
        } else if r == 0 {
            f |= CCR_Z;
        }
        if (!(d ^ s) & (d ^ r) & 0x8000) != 0 {
            f |= CCR_V;
        }
        if (res & 0x10000) != 0 {
            f |= CCR_C;
        }
        self.ccr = f;
        r
    }

    #[inline]
    pub(crate) fn alu_add32(&mut self, d: u32, s: u32, cin: u32, sticky_z: bool) -> u32 {
        let res = u64::from(d) + u64::from(s) + u64::from(cin);
        let r = res as u32;
        let mut f = self.ccr & !(CCR_H | CCR_N | CCR_Z | CCR_V | CCR_C);
        if ((d & 0x0fff_ffff) + (s & 0x0fff_ffff) + cin) > 0x0fff_ffff {
            f |= CCR_H;
        }
        if (r & 0x8000_0000) != 0 {
            f |= CCR_N;
        }
        if sticky_z {
            if r == 0 && (self.ccr & CCR_Z) != 0 {
                f |= CCR_Z;
            }
        } else if r == 0 {
            f |= CCR_Z;
        }
        if (!(d ^ s) & (d ^ r) & 0x8000_0000) != 0 {
            f |= CCR_V;
        }
        if (res >> 32) != 0 {
            f |= CCR_C;
        }
        self.ccr = f;
        r
    }

    #[inline]
    pub(crate) fn alu_sub8(&mut self, d: u8, s: u8, bin: u8, sticky_z: bool) -> u8 {
        let res = u16::from(d)
            .wrapping_sub(u16::from(s))
            .wrapping_sub(u16::from(bin));
        let r = res as u8;
        let mut f = self.ccr & !(CCR_H | CCR_N | CCR_Z | CCR_V | CCR_C);
        if i32::from(d & 0x0f) - i32::from(s & 0x0f) - i32::from(bin) < 0 {
            f |= CCR_H;
        }
        if (r & 0x80) != 0 {
            f |= CCR_N;
        }
        if sticky_z {
            if r == 0 && (self.ccr & CCR_Z) != 0 {
                f |= CCR_Z;
            }
        } else if r == 0 {
            f |= CCR_Z;
        }
        if ((d ^ s) & (d ^ r) & 0x80) != 0 {
            f |= CCR_V;
        }
        if (res & 0x100) != 0 {
            f |= CCR_C;
        }
        self.ccr = f;
        r
    }

    #[inline]
    pub(crate) fn alu_sub16(&mut self, d: u16, s: u16, bin: u16, sticky_z: bool) -> u16 {
        let res = u32::from(d)
            .wrapping_sub(u32::from(s))
            .wrapping_sub(u32::from(bin));
        let r = res as u16;
        let mut f = self.ccr & !(CCR_H | CCR_N | CCR_Z | CCR_V | CCR_C);
        if i32::from(d & 0x0fff) - i32::from(s & 0x0fff) - i32::from(bin) < 0 {
            f |= CCR_H;
        }
        if (r & 0x8000) != 0 {
            f |= CCR_N;
        }
        if sticky_z {
            if r == 0 && (self.ccr & CCR_Z) != 0 {
                f |= CCR_Z;
            }
        } else if r == 0 {
            f |= CCR_Z;
        }
        if ((d ^ s) & (d ^ r) & 0x8000) != 0 {
            f |= CCR_V;
        }
        if (res & 0x10000) != 0 {
            f |= CCR_C;
        }
        self.ccr = f;
        r
    }

    #[inline]
    pub(crate) fn alu_sub32(&mut self, d: u32, s: u32, bin: u32, sticky_z: bool) -> u32 {
        let res = u64::from(d)
            .wrapping_sub(u64::from(s))
            .wrapping_sub(u64::from(bin));
        let r = res as u32;
        let mut f = self.ccr & !(CCR_H | CCR_N | CCR_Z | CCR_V | CCR_C);
        if i64::from(d & 0x0fff_ffff) - i64::from(s & 0x0fff_ffff) - i64::from(bin) < 0 {
            f |= CCR_H;
        }
        if (r & 0x8000_0000) != 0 {
            f |= CCR_N;
        }
        if sticky_z {
            if r == 0 && (self.ccr & CCR_Z) != 0 {
                f |= CCR_Z;
            }
        } else if r == 0 {
            f |= CCR_Z;
        }
        if ((d ^ s) & (d ^ r) & 0x8000_0000) != 0 {
            f |= CCR_V;
        }
        if (res >> 32) != 0 {
            f |= CCR_C;
        }
        self.ccr = f;
        r
    }

    pub(crate) fn alu_daa(&mut self, mut v: u8) -> u8 {
        let hi = (v >> 4) & 0x0f;
        let lo = v & 0x0f;
        let cy = (self.ccr & CCR_C) != 0;
        let hf = (self.ccr & CCR_H) != 0;
        let mut add = 0u8;
        let mut new_c = cy;

        if !cy {
            if !hf {
                if hi <= 8 && lo >= 10 {
                    add = 0x06;
                } else if hi >= 10 && lo <= 9 {
                    add = 0x60;
                    new_c = true;
                } else if hi >= 9 && lo >= 10 {
                    add = 0x66;
                    new_c = true;
                }
            } else if hi <= 9 && lo <= 3 {
                add = 0x06;
            } else if hi >= 10 && lo <= 3 {
                add = 0x66;
                new_c = true;
            }
        } else if !hf {
            if hi <= 2 && lo <= 9 {
                add = 0x60;
                new_c = true;
            } else if hi <= 2 && lo >= 10 {
                add = 0x66;
                new_c = true;
            }
        } else if hi <= 3 && lo <= 3 {
            add = 0x66;
            new_c = true;
        }

        v = v.wrapping_add(add);
        self.ccr = (self.ccr & !(CCR_N | CCR_Z | CCR_C))
            | if (v & 0x80) != 0 { CCR_N } else { 0 }
            | if v == 0 { CCR_Z } else { 0 }
            | if new_c { CCR_C } else { 0 };
        v
    }

    pub(crate) fn alu_das(&mut self, mut v: u8) -> u8 {
        let cy = (self.ccr & CCR_C) != 0;
        let hf = (self.ccr & CCR_H) != 0;
        let sub = match (cy, hf) {
            (false, true) => 0x06u8,
            (true, false) => 0x60u8,
            (true, true) => 0x66u8,
            (false, false) => 0x00u8,
        };
        v = v.wrapping_sub(sub);
        self.ccr = (self.ccr & !(CCR_N | CCR_Z))
            | if (v & 0x80) != 0 { CCR_N } else { 0 }
            | if v == 0 { CCR_Z } else { 0 };
        v
    }

    #[inline(always)]
    pub(crate) const fn cond_true(&self, cc: u8) -> bool {
        let c = (self.ccr & CCR_C) != 0;
        let v = (self.ccr & CCR_V) != 0;
        let z = (self.ccr & CCR_Z) != 0;
        let n = (self.ccr & CCR_N) != 0;
        match cc & 0x0f {
            0x0 => true,           // BRA
            0x1 => false,          // BRN
            0x2 => !(c || z),      // BHI
            0x3 => c || z,         // BLS
            0x4 => !c,             // BCC / BHS
            0x5 => c,              // BCS / BLO
            0x6 => !z,             // BNE
            0x7 => z,              // BEQ
            0x8 => !v,             // BVC
            0x9 => v,              // BVS
            0xa => !n,             // BPL
            0xb => n,              // BMI
            0xc => n == v,         // BGE
            0xd => n != v,         // BLT
            0xe => !z && (n == v), // BGT
            0xf => z || (n != v),  // BLE
            _ => unreachable!(),
        }
    }

    /// Shift or rotate helper.
    ///
    /// `op`: `0=SHLL`, `1=SHAL`, `2=SHLR`, `3=SHAR`, `4=ROTXL`, `5=ROTL`, `6=ROTXR`, `7=ROTR`.
    pub(crate) fn do_shift(&mut self, mut val: u32, bits: u32, op: u8, count: u32) -> u32 {
        let mask = match bits {
            8 => 0xffu32,
            16 => 0xffffu32,
            _ => 0xffff_ffffu32,
        };
        let msb = 1u32 << (bits - 1);
        let mut carry = (self.ccr & CCR_C) != 0;
        let mut ovf = false;

        val &= mask;
        for _ in 0..count {
            let prev_msb = (val & msb) != 0;
            let prev_low_bit = (val & 1) != 0;
            match op {
                0 => {
                    // SHLL
                    carry = prev_msb;
                    val = (val << 1) & mask;
                }
                1 => {
                    // SHAL
                    carry = prev_msb;
                    val = (val << 1) & mask;
                    if ((val & msb) != 0) != prev_msb {
                        ovf = true;
                    }
                }
                2 => {
                    // SHLR
                    carry = prev_low_bit;
                    val = (val >> 1) & mask;
                }
                3 => {
                    // SHAR
                    carry = prev_low_bit;
                    val = ((val >> 1) | if prev_msb { msb } else { 0 }) & mask;
                }
                4 => {
                    // ROTXL
                    val = ((val << 1) | u32::from(carry)) & mask;
                    carry = prev_msb;
                }
                5 => {
                    // ROTL
                    carry = prev_msb;
                    val = ((val << 1) | u32::from(prev_msb)) & mask;
                }
                6 => {
                    // ROTXR
                    val = ((val >> 1) | if carry { msb } else { 0 }) & mask;
                    carry = prev_low_bit;
                }
                7 => {
                    // ROTR
                    carry = prev_low_bit;
                    val = ((val >> 1) | if prev_low_bit { msb } else { 0 }) & mask;
                }
                _ => {}
            }
        }

        let mut f = self.ccr & !(CCR_N | CCR_Z | CCR_V | CCR_C);
        if (val & msb) != 0 {
            f |= CCR_N;
        }
        if val == 0 {
            f |= CCR_Z;
        }
        if ovf {
            f |= CCR_V;
        }
        if carry {
            f |= CCR_C;
        }
        self.ccr = f;
        val
    }

    /// Execute a bit operation on an 8-bit value (`*val`), returning
    /// `Some(modified)` if recognized or `None` if unimplemented.
    pub(crate) fn exec_bitop_byte(&mut self, op: u8, b1: u8, val: &mut u8) -> Option<bool> {
        let inv = (b1 & 0x80) != 0;
        match op {
            0x60 => {
                // BSET Rn, dst
                let bit = self.get_r8((b1 >> 4) & 0x0f) & 7;
                *val |= 1u8 << bit;
                Some(true)
            }
            0x61 => {
                // BNOT Rn, dst
                let bit = self.get_r8((b1 >> 4) & 0x0f) & 7;
                *val ^= 1u8 << bit;
                Some(true)
            }
            0x62 => {
                // BCLR Rn, dst
                let bit = self.get_r8((b1 >> 4) & 0x0f) & 7;
                *val &= !(1u8 << bit);
                Some(true)
            }
            0x63 => {
                // BTST Rn, dst
                let bit = self.get_r8((b1 >> 4) & 0x0f) & 7;
                if (*val & (1u8 << bit)) != 0 {
                    self.ccr &= !CCR_Z;
                } else {
                    self.ccr |= CCR_Z;
                }
                Some(false)
            }
            0x67 => {
                // BST / BIST #imm3, dst
                let bit = (b1 >> 4) & 7;
                let mask = 1u8 << bit;
                if ((self.ccr & CCR_C) != 0) ^ inv {
                    *val |= mask;
                } else {
                    *val &= !mask;
                }
                Some(true)
            }
            0x70 => {
                // BSET #imm3, dst
                let bit = (b1 >> 4) & 7;
                *val |= 1u8 << bit;
                Some(true)
            }
            0x71 => {
                // BNOT #imm3, dst
                let bit = (b1 >> 4) & 7;
                *val ^= 1u8 << bit;
                Some(true)
            }
            0x72 => {
                // BCLR #imm3, dst
                let bit = (b1 >> 4) & 7;
                *val &= !(1u8 << bit);
                Some(true)
            }
            0x73 => {
                // BTST #imm3, dst
                let bit = (b1 >> 4) & 7;
                if (*val & (1u8 << bit)) != 0 {
                    self.ccr &= !CCR_Z;
                } else {
                    self.ccr |= CCR_Z;
                }
                Some(false)
            }
            0x74 => {
                // BOR / BIOR #imm3, src
                let bit = (b1 >> 4) & 7;
                if (((*val >> bit) & 1) != 0) ^ inv {
                    self.ccr |= CCR_C;
                }
                Some(false)
            }
            0x75 => {
                // BXOR / BIXOR #imm3, src
                let bit = (b1 >> 4) & 7;
                if (((*val >> bit) & 1) != 0) ^ inv {
                    self.ccr ^= CCR_C;
                }
                Some(false)
            }
            0x76 => {
                // BAND / BIAND #imm3, src
                let bit = (b1 >> 4) & 7;
                if !((((*val >> bit) & 1) != 0) ^ inv) {
                    self.ccr &= !CCR_C;
                }
                Some(false)
            }
            0x77 => {
                // BLD / BILD #imm3, src
                let bit = (b1 >> 4) & 7;
                if (((*val >> bit) & 1) != 0) ^ inv {
                    self.ccr |= CCR_C;
                } else {
                    self.ccr &= !CCR_C;
                }
                Some(false)
            }
            _ => None,
        }
    }

    /// Execute trailing 16-bit `op2` on a memory byte address (used by `7c..7f`
    /// and `6a 10/18/30/38` and `01 74`).
    #[allow(clippy::too_many_lines)]
    pub(crate) fn exec_mem_op2(
        &mut self,
        bus: &mut impl H8sxBus,
        obs: &mut impl ObsHook,
        addr: u32,
        op2: u16,
        rmw: bool,
    ) -> bool {
        let op = (op2 >> 8) as u8;
        let b1 = (op2 & 0xff) as u8;
        let mut v = self.bus_read8(bus, obs, addr);

        if let Some(modified) = self.exec_bitop_byte(op, b1, &mut v) {
            if modified {
                self.bus_write8(bus, obs, addr, v);
            }
            return true;
        }

        if rmw {
            match op {
                0xa0 => {
                    let _ = self.alu_sub8(v, b1, 0, false);
                    return true;
                }
                0x80 => {
                    let r = self.alu_add8(v, b1, 0, false);
                    self.bus_write8(bus, obs, addr, r);
                    return true;
                }
                0x90 => {
                    let cin = u8::from((self.ccr & CCR_C) != 0);
                    let r = self.alu_add8(v, b1, cin, true);
                    self.bus_write8(bus, obs, addr, r);
                    return true;
                }
                0xb0 => {
                    let bin = u8::from((self.ccr & CCR_C) != 0);
                    let r = self.alu_sub8(v, b1, bin, true);
                    self.bus_write8(bus, obs, addr, r);
                    return true;
                }
                0xc0 => {
                    v |= b1;
                    self.set_nz_v0_8(v);
                    self.bus_write8(bus, obs, addr, v);
                    return true;
                }
                0xd0 => {
                    v ^= b1;
                    self.set_nz_v0_8(v);
                    self.bus_write8(bus, obs, addr, v);
                    return true;
                }
                0xe0 => {
                    v &= b1;
                    self.set_nz_v0_8(v);
                    self.bus_write8(bus, obs, addr, v);
                    return true;
                }
                0x1c => {
                    let _ = self.alu_sub8(v, self.get_r8(b1 >> 4), 0, false);
                    return true;
                }
                0x08 => {
                    let r = self.alu_add8(v, self.get_r8(b1 >> 4), 0, false);
                    self.bus_write8(bus, obs, addr, r);
                    return true;
                }
                0x18 => {
                    let r = self.alu_sub8(v, self.get_r8(b1 >> 4), 0, false);
                    self.bus_write8(bus, obs, addr, r);
                    return true;
                }
                0x14 => {
                    v |= self.get_r8(b1 >> 4);
                    self.set_nz_v0_8(v);
                    self.bus_write8(bus, obs, addr, v);
                    return true;
                }
                0x15 => {
                    v ^= self.get_r8(b1 >> 4);
                    self.set_nz_v0_8(v);
                    self.bus_write8(bus, obs, addr, v);
                    return true;
                }
                0x16 => {
                    v &= self.get_r8(b1 >> 4);
                    self.set_nz_v0_8(v);
                    self.bus_write8(bus, obs, addr, v);
                    return true;
                }
                _ => {}
            }
        } else {
            let rd = b1 & 0x0f;
            let mut r = self.get_r8(rd);
            match op {
                0x1c => {
                    let _ = self.alu_sub8(r, v, 0, false);
                    return true;
                }
                0x08 => {
                    let res = self.alu_add8(r, v, 0, false);
                    self.set_r8(rd, res);
                    return true;
                }
                0x18 => {
                    let res = self.alu_sub8(r, v, 0, false);
                    self.set_r8(rd, res);
                    return true;
                }
                0x14 => {
                    r |= v;
                    self.set_nz_v0_8(r);
                    self.set_r8(rd, r);
                    return true;
                }
                0x15 => {
                    r ^= v;
                    self.set_nz_v0_8(r);
                    self.set_r8(rd, r);
                    return true;
                }
                0x16 => {
                    r &= v;
                    self.set_nz_v0_8(r);
                    self.set_r8(rd, r);
                    return true;
                }
                _ => {}
            }
        }
        false
    }

    /// Decode a generalized H8SX memory EA descriptor byte (used by `01 7d`,
    /// `01 78`, `79 74`, `7a 74`, `01 5e`, `01 0e`, etc.).
    pub(crate) fn decode_h8sx_ea(
        &mut self,
        bus: &mut impl H8sxBus,
        desc: u8,
        step: u32,
    ) -> Option<(u32, PostUpdate)> {
        let hi = (desc >> 4) & 0x0f;
        let reg = (desc & 7) as usize;
        match hi {
            0x0..=0x3 => {
                let addr = self.er[reg].wrapping_add(u32::from(hi).wrapping_mul(step)) & ADDR_MASK;
                Some((addr, None))
            }
            0x4 => match desc & 0x0f {
                0x0 => Some((sext16_addr(self.fetch16(bus)), None)),
                0x8 => Some((self.fetch32(bus) & ADDR_MASK, None)),
                _ => None,
            },
            0x8 => {
                let addr = self.er[reg] & ADDR_MASK;
                Some((addr, Some((reg, step as i32))))
            }
            0x9 => {
                let addr = self.er[reg] & ADDR_MASK;
                Some((addr, Some((reg, -(step as i32)))))
            }
            0xa => {
                self.er[reg] = self.er[reg].wrapping_add(step);
                Some((self.er[reg] & ADDR_MASK, None))
            }
            0xb => {
                self.er[reg] = self.er[reg].wrapping_sub(step);
                Some((self.er[reg] & ADDR_MASK, None))
            }
            0xc => {
                let disp = if (desc & 0x08) != 0 {
                    self.fetch32(bus)
                } else {
                    i32::from(self.fetch16(bus) as i16) as u32
                };
                Some((self.er[reg].wrapping_add(disp) & ADDR_MASK, None))
            }
            0xd | 0xe => {
                let index = self.er[reg] & if hi == 0xd { 0xff } else { 0xffff };
                let disp = if (desc & 8) != 0 {
                    self.fetch32(bus)
                } else {
                    i32::from(self.fetch16(bus) as i16) as u32
                };
                let addr = disp.wrapping_add(index.wrapping_mul(step)) & ADDR_MASK;
                Some((addr, None))
            }
            _ => None,
        }
    }

    #[inline(always)]
    pub(crate) fn apply_post(&mut self, post: PostUpdate) {
        if let Some((reg, delta)) = post {
            self.er[reg] = self.er[reg].wrapping_add(delta as u32);
        }
    }
}
