//! H8SX/1653 instruction decoder and execution engine.

#![allow(clippy::inline_always)]

#[cfg(feature = "observer")]
use super::ObsEventKind;
use super::alu::sext16_addr;
use super::{
    ADDR_MASK, CCR_C, CCR_I, CCR_N, CCR_V, CCR_Z, EXR_T, H8sxBus, H8sxCpu, H8sxStatus, ObsHook,
};

impl H8sxCpu {
    pub(crate) fn exec_rte(&mut self, bus: &mut impl H8sxBus, obs: &mut impl ObsHook) {
        if self.intm == 2 {
            let exr_word = self.exc_pop16(bus, obs);
            self.exr = (exr_word >> 8) as u8;
        }
        let ccr_pc = self.exc_pop32(bus, obs);
        self.ccr = (ccr_pc >> 24) as u8;
        self.pc = ccr_pc & ADDR_MASK;
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn fault_unimpl(&mut self, insn_pc: u32, w0: u16) -> H8sxStatus {
        self.fault_pc = insn_pc;
        self.fault_word = w0;
        self.pc = insn_pc;
        self.status = H8sxStatus::FaultUnimpl;
        H8sxStatus::FaultUnimpl
    }

    #[allow(clippy::too_many_lines)]
    fn exec_prefix_01_mul(
        &mut self,
        bus: &mut impl H8sxBus,
        insn_pc: u32,
        w0: u16,
        b1: u8,
    ) -> H8sxStatus {
        let is_unsigned = (b1 & 0x08) != 0;
        let is_imm4 = (b1 & 0x04) != 0;
        let is_same_w = (b1 & 0x02) != 0;
        let is_upper = (b1 & 0x01) != 0;
        // Reject unallocated 01 c8/c9 (unsigned reg-reg mulxu uses unprefixed 50/52)
        // and 01 c1/c5/cd (/u only valid with same-width 32-bit multiply).
        if (is_unsigned && !is_imm4 && !is_same_w) || (is_upper && !is_same_w) {
            return self.fault_unimpl(insn_pc, w0);
        }
        let w1 = self.fetch16(bus);
        let op = (w1 >> 8) as u8;
        let arg = (w1 & 0xff) as u8;
        let src_f = (arg >> 4) & 0x0f;
        let dst_f = arg & 0x0f;

        if op == 0x50 && !is_upper {
            if !is_same_w {
                // MULXS.B / MULXU.B
                let r = if is_unsigned {
                    let s = if is_imm4 {
                        u16::from(src_f)
                    } else {
                        u16::from(self.get_r8(src_f))
                    };
                    let d = self.get_r16(dst_f) & 0xff;
                    d.wrapping_mul(s)
                } else {
                    let s = if is_imm4 {
                        i16::from(src_f)
                    } else {
                        i16::from(self.get_r8(src_f) as i8)
                    };
                    let d = i16::from((self.get_r16(dst_f) & 0xff) as u8 as i8);
                    let r = d.wrapping_mul(s) as u16;
                    self.ccr = (self.ccr & !(CCR_N | CCR_Z))
                        | if (r & 0x8000) != 0 { CCR_N } else { 0 }
                        | if r == 0 { CCR_Z } else { 0 };
                    r
                };
                self.set_r16(dst_f, r);
                return H8sxStatus::Ok;
            }
            // MULS.W / MULU.W (16x16 -> 16)
            let s = if is_imm4 {
                u16::from(src_f)
            } else {
                self.get_r16(src_f)
            };
            let d = self.get_r16(dst_f);
            let r = u32::from(d).wrapping_mul(u32::from(s)) as u16;
            self.set_r16(dst_f, r);
            if !is_unsigned {
                self.ccr = (self.ccr & !(CCR_N | CCR_Z))
                    | if (r & 0x8000) != 0 { CCR_N } else { 0 }
                    | if r == 0 { CCR_Z } else { 0 };
            }
            return H8sxStatus::Ok;
        }

        if op == 0x52 {
            let rd = (dst_f & 7) as usize;
            if !is_same_w && !is_upper {
                // MULXS.W / MULXU.W (16x16 -> 32)
                let r = if is_unsigned {
                    let s = if is_imm4 {
                        u32::from(src_f)
                    } else {
                        u32::from(self.get_r16(src_f))
                    };
                    let d = self.er[rd] & 0xffff;
                    d.wrapping_mul(s)
                } else {
                    let s = if is_imm4 {
                        i32::from(src_f)
                    } else {
                        i32::from(self.get_r16(src_f) as i16)
                    };
                    let d = i32::from((self.er[rd] & 0xffff) as u16 as i16);
                    let r = d.wrapping_mul(s) as u32;
                    self.ccr = (self.ccr & !(CCR_N | CCR_Z))
                        | if (r & 0x8000_0000) != 0 { CCR_N } else { 0 }
                        | if r == 0 { CCR_Z } else { 0 };
                    r
                };
                self.er[rd] = r;
                return H8sxStatus::Ok;
            }
            if is_same_w {
                // MULS.L / MULU.L / MULS/U.L / MULU/U.L (32x32 -> low or high 32)
                let r = if is_unsigned {
                    let s = if is_imm4 {
                        u64::from(src_f)
                    } else {
                        u64::from(self.er[(src_f & 7) as usize])
                    };
                    let d = u64::from(self.er[rd]);
                    let p = d.wrapping_mul(s);
                    if is_upper { (p >> 32) as u32 } else { p as u32 }
                } else {
                    let s = if is_imm4 {
                        i64::from(src_f)
                    } else {
                        i64::from(self.er[(src_f & 7) as usize] as i32)
                    };
                    let d = i64::from(self.er[rd] as i32);
                    let p = d.wrapping_mul(s) as u64;
                    let r = if is_upper { (p >> 32) as u32 } else { p as u32 };
                    self.ccr = (self.ccr & !(CCR_N | CCR_Z))
                        | if (r & 0x8000_0000) != 0 { CCR_N } else { 0 }
                        | if r == 0 { CCR_Z } else { 0 };
                    r
                };
                self.er[rd] = r;
                return H8sxStatus::Ok;
            }
        }
        self.fault_unimpl(insn_pc, w0)
    }

    #[allow(clippy::too_many_lines)]
    fn exec_prefix_01_div(
        &mut self,
        bus: &mut impl H8sxBus,
        insn_pc: u32,
        w0: u16,
        b1: u8,
    ) -> H8sxStatus {
        let is_unsigned = (b1 & 0x08) != 0;
        let is_imm4 = (b1 & 0x04) != 0;
        let is_same_w = (b1 & 0x02) != 0;
        // Reject unallocated 01 d8 (unsigned reg-reg divxu uses unprefixed 51/53).
        if is_unsigned && !is_imm4 && !is_same_w {
            return self.fault_unimpl(insn_pc, w0);
        }
        let w1 = self.fetch16(bus);
        let op = (w1 >> 8) as u8;
        let arg = (w1 & 0xff) as u8;
        let src_f = (arg >> 4) & 0x0f;
        let dst_f = arg & 0x0f;

        if op == 0x51 {
            if !is_same_w {
                // DIVXS.B / DIVXU.B (16 / 8 -> rem8:q8)
                if is_unsigned {
                    let s = if is_imm4 { src_f } else { self.get_r8(src_f) };
                    let d = self.get_r16(dst_f);
                    self.ccr = (self.ccr & !(CCR_N | CCR_Z))
                        | if (s & 0x80) != 0 { CCR_N } else { 0 }
                        | if s == 0 { CCR_Z } else { 0 };
                    if s != 0 {
                        let q = d / u16::from(s);
                        let rem = d % u16::from(s);
                        self.set_r16(dst_f, (rem << 8) | (q & 0xff));
                    }
                } else {
                    let s = if is_imm4 {
                        src_f as i8
                    } else {
                        self.get_r8(src_f) as i8
                    };
                    let d = i32::from(self.get_r16(dst_f) as i16);
                    if s == 0 {
                        self.ccr = (self.ccr & !CCR_N) | CCR_Z;
                    } else {
                        let q = d.wrapping_div(i32::from(s));
                        let rem = d.wrapping_rem(i32::from(s));
                        self.ccr = (self.ccr & !(CCR_N | CCR_Z))
                            | if (d < 0) == (s < 0) { 0 } else { CCR_N };
                        self.set_r16(dst_f, (u16::from(rem as u8) << 8) | u16::from(q as u8));
                    }
                }
                return H8sxStatus::Ok;
            }
            // DIVS.W / DIVU.W (16 / 16 -> q16)
            if is_unsigned {
                let s = if is_imm4 {
                    u16::from(src_f)
                } else {
                    self.get_r16(src_f)
                };
                let d = self.get_r16(dst_f);
                self.ccr = (self.ccr & !(CCR_N | CCR_Z))
                    | if (s & 0x8000) != 0 { CCR_N } else { 0 }
                    | if s == 0 { CCR_Z } else { 0 };
                if let Some(q) = d.checked_div(s) {
                    self.set_r16(dst_f, q);
                }
            } else {
                let s = if is_imm4 {
                    i16::from(src_f)
                } else {
                    self.get_r16(src_f) as i16
                };
                let d = i32::from(self.get_r16(dst_f) as i16);
                if s == 0 {
                    self.ccr = (self.ccr & !CCR_N) | CCR_Z;
                } else {
                    let q = d.wrapping_div(i32::from(s));
                    self.ccr =
                        (self.ccr & !(CCR_N | CCR_Z)) | if (d < 0) == (s < 0) { 0 } else { CCR_N };
                    self.set_r16(dst_f, q as u16);
                }
            }
            return H8sxStatus::Ok;
        }

        if op == 0x53 {
            let rd = (dst_f & 7) as usize;
            if !is_same_w {
                // DIVXS.W / DIVXU.W (32 / 16 -> rem16:q16)
                if is_unsigned {
                    let s = if is_imm4 {
                        u16::from(src_f)
                    } else {
                        self.get_r16(src_f)
                    };
                    let d = self.er[rd];
                    self.ccr = (self.ccr & !(CCR_N | CCR_Z))
                        | if (s & 0x8000) != 0 { CCR_N } else { 0 }
                        | if s == 0 { CCR_Z } else { 0 };
                    if s != 0 {
                        let q = d / u32::from(s);
                        let rem = d % u32::from(s);
                        self.er[rd] = ((rem & 0xffff) << 16) | (q & 0xffff);
                    }
                } else {
                    let s = if is_imm4 {
                        i16::from(src_f)
                    } else {
                        self.get_r16(src_f) as i16
                    };
                    let d = i64::from(self.er[rd] as i32);
                    if s == 0 {
                        self.ccr = (self.ccr & !CCR_N) | CCR_Z;
                    } else {
                        let q = d.wrapping_div(i64::from(s));
                        let rem = d.wrapping_rem(i64::from(s));
                        self.ccr = (self.ccr & !(CCR_N | CCR_Z))
                            | if (d < 0) == (s < 0) { 0 } else { CCR_N };
                        self.er[rd] = (u32::from(rem as u16) << 16) | u32::from(q as u16);
                    }
                }
                return H8sxStatus::Ok;
            }
            // DIVS.L / DIVU.L (32 / 32 -> q32)
            if is_unsigned {
                let s = if is_imm4 {
                    u32::from(src_f)
                } else {
                    self.er[(src_f & 7) as usize]
                };
                let d = self.er[rd];
                self.ccr = (self.ccr & !(CCR_N | CCR_Z))
                    | if (s & 0x8000_0000) != 0 { CCR_N } else { 0 }
                    | if s == 0 { CCR_Z } else { 0 };
                if let Some(q) = d.checked_div(s) {
                    self.er[rd] = q;
                }
            } else {
                let s = if is_imm4 {
                    i64::from(src_f)
                } else {
                    i64::from(self.er[(src_f & 7) as usize] as i32)
                };
                let d = i64::from(self.er[rd] as i32);
                if s == 0 {
                    self.ccr = (self.ccr & !CCR_N) | CCR_Z;
                } else {
                    let q = d.wrapping_div(s);
                    self.ccr =
                        (self.ccr & !(CCR_N | CCR_Z)) | if (d < 0) == (s < 0) { 0 } else { CCR_N };
                    self.er[rd] = q as u32;
                }
            }
            return H8sxStatus::Ok;
        }

        self.fault_unimpl(insn_pc, w0)
    }

    #[allow(clippy::too_many_lines)]
    fn exec_prefix_01_post_mov(
        &mut self,
        bus: &mut impl H8sxBus,
        obs: &mut impl ObsHook,
        insn_pc: u32,
        w0: u16,
        b1: u8,
    ) -> H8sxStatus {
        let w1 = self.fetch16(bus);
        let kind = u32::from(b1 & 0x03); // 1=Rs,@ERd-  2=@ERs-,Rd  3=Rs,@ERd+
        let ra = ((w1 >> 4) & 7) as usize;
        let rb = (w1 & 0x0f) as u8;
        // GCC also uses these prefixes for scaled two-bit displacements.
        let width: u32 = if b1 >= 0x70 {
            1
        } else if b1 >= 0x50 {
            2
        } else {
            4
        };
        if (w1 >> 8) == if width == 1 { 0x68 } else { 0x69 } {
            let addr = self.er[ra].wrapping_add(kind * width);
            let is_store = (w1 & 0x80) != 0;
            if width == 1 {
                let v = if is_store {
                    let v = self.get_r8(rb);
                    self.bus_write8(bus, obs, addr, v);
                    v
                } else {
                    let v = self.bus_read8(bus, obs, addr);
                    self.set_r8(rb, v);
                    v
                };
                self.set_nz_v0_8(v);
            } else if width == 2 {
                let v = if is_store {
                    let v = self.get_r16(rb);
                    self.bus_write16(bus, obs, addr, v);
                    v
                } else {
                    let v = self.bus_read16(bus, obs, addr);
                    self.set_r16(rb, v);
                    v
                };
                self.set_nz_v0_16(v);
            } else {
                let r32 = (rb & 7) as usize;
                let v = if is_store {
                    let v = self.er[r32];
                    self.bus_write32(bus, obs, addr, v);
                    v
                } else {
                    let v = self.bus_read32(bus, obs, addr);
                    self.er[r32] = v;
                    v
                };
                self.set_nz_v0_32(v);
            }
            return H8sxStatus::Ok;
        }

        let op1 = (w1 >> 8) as u8;
        let bit7 = (w1 & 0x0080) != 0;
        if (b1 & 0xf0) == 0x70 && op1 == 0x6c {
            if kind == 3 && bit7 {
                let addr = self.er[ra];
                self.er[ra] = addr.wrapping_add(1);
                let v = self.get_r8(rb);
                self.set_nz_v0_8(v);
                self.bus_write8(bus, obs, addr, v);
                return H8sxStatus::Ok;
            }
            if kind == 1 && bit7 {
                let addr = self.er[ra];
                self.er[ra] = addr.wrapping_sub(1);
                let v = self.get_r8(rb);
                self.set_nz_v0_8(v);
                self.bus_write8(bus, obs, addr, v);
                return H8sxStatus::Ok;
            }
            if kind == 2 && !bit7 {
                let addr = self.er[ra];
                let v = self.bus_read8(bus, obs, addr);
                self.er[ra] = addr.wrapping_sub(1);
                self.set_nz_v0_8(v);
                self.set_r8(rb, v);
                return H8sxStatus::Ok;
            }
        }
        if (b1 & 0xf0) == 0x50 && op1 == 0x6d {
            if kind == 3 && bit7 {
                let addr = self.er[ra];
                self.er[ra] = addr.wrapping_add(2);
                let v = self.get_r16(rb);
                self.set_nz_v0_16(v);
                self.bus_write16(bus, obs, addr, v);
                return H8sxStatus::Ok;
            }
            if kind == 1 && bit7 {
                let addr = self.er[ra];
                self.er[ra] = addr.wrapping_sub(2);
                let v = self.get_r16(rb);
                self.set_nz_v0_16(v);
                self.bus_write16(bus, obs, addr, v);
                return H8sxStatus::Ok;
            }
            if kind == 2 && !bit7 {
                let addr = self.er[ra];
                let v = self.bus_read16(bus, obs, addr);
                self.er[ra] = addr.wrapping_sub(2);
                self.set_nz_v0_16(v);
                self.set_r16(rb, v);
                return H8sxStatus::Ok;
            }
        }
        if (b1 & 0xf0) == 0x00 && op1 == 0x6d {
            let r32 = (rb & 7) as usize;
            if kind == 3 && bit7 {
                let addr = self.er[ra];
                self.er[ra] = addr.wrapping_add(4);
                let v = self.er[r32];
                self.set_nz_v0_32(v);
                self.bus_write32(bus, obs, addr, v);
                return H8sxStatus::Ok;
            }
            if kind == 1 && bit7 {
                let addr = self.er[ra];
                self.er[ra] = addr.wrapping_sub(4);
                let v = self.er[r32];
                self.set_nz_v0_32(v);
                self.bus_write32(bus, obs, addr, v);
                return H8sxStatus::Ok;
            }
            if kind == 2 && !bit7 {
                let addr = self.er[ra];
                let v = self.bus_read32(bus, obs, addr);
                self.er[ra] = addr.wrapping_sub(4);
                self.set_nz_v0_32(v);
                self.er[r32] = v;
                return H8sxStatus::Ok;
            }
        }

        self.fault_unimpl(insn_pc, w0)
    }

    #[allow(clippy::too_many_lines)]
    #[inline(never)]
    fn exec_prefix_01(
        &mut self,
        bus: &mut impl H8sxBus,
        obs: &mut impl ObsHook,
        insn_pc: u32,
        w0: u16,
    ) -> H8sxStatus {
        let b1 = (w0 & 0xff) as u8;

        // 01 80: SLEEP
        if b1 == 0x80 {
            self.sleeping = true;
            self.status = H8sxStatus::Sleep;
            let _ = bus.on_sleep(self);
            return H8sxStatus::Sleep;
        }

        // 01 10 / 01 20 / 01 30: LDM.L / STM.L (2, 3, or 4 registers)
        if b1 == 0x10 || b1 == 0x20 || b1 == 0x30 {
            let w1 = self.fetch16(bus);
            let count = usize::from(b1 >> 4) + 1;
            if (w1 & 0xfff8) == 0x6d70 {
                let end_reg = (w1 & 7) as usize;
                for i in 0..count {
                    let val = self.pop32(bus, obs);
                    self.er[end_reg.wrapping_sub(i) & 7] = val;
                }
                return H8sxStatus::Ok;
            }
            if (w1 & 0xfff8) == 0x6df0 {
                let start_reg = (w1 & 7) as usize;
                for i in 0..count {
                    let val = self.er[(start_reg + i) & 7];
                    self.push32(bus, obs, val);
                }
                return H8sxStatus::Ok;
            }
            return self.fault_unimpl(insn_pc, w0);
        }

        // 01 00: 32-bit MOV.L memory transfers
        if b1 == 0x00 {
            let w1 = self.fetch16(bus);
            let op = (w1 >> 8) as u8;
            let arg = (w1 & 0xff) as u8;
            match op {
                0x69 => {
                    let ra = ((arg >> 4) & 7) as usize;
                    let rb = (arg & 7) as usize;
                    if (arg & 0x80) == 0 {
                        let v = self.bus_read32(bus, obs, self.er[ra]);
                        self.set_nz_v0_32(v);
                        self.er[rb] = v;
                    } else {
                        let v = self.er[rb];
                        self.set_nz_v0_32(v);
                        self.bus_write32(bus, obs, self.er[ra], v);
                    }
                    return H8sxStatus::Ok;
                }
                0x6b => {
                    let rd = (arg & 7) as usize;
                    let addr = if (arg & 0x20) != 0 {
                        self.fetch32(bus) & ADDR_MASK
                    } else {
                        sext16_addr(self.fetch16(bus))
                    };
                    if (arg & 0x80) == 0 {
                        let v = self.bus_read32(bus, obs, addr);
                        self.set_nz_v0_32(v);
                        self.er[rd] = v;
                    } else {
                        let v = self.er[rd];
                        self.set_nz_v0_32(v);
                        self.bus_write32(bus, obs, addr, v);
                    }
                    return H8sxStatus::Ok;
                }
                0x6d => {
                    let ra = ((arg >> 4) & 7) as usize;
                    let rb = (arg & 7) as usize;
                    if (arg & 0x80) == 0 {
                        let addr = self.er[ra];
                        let v = self.bus_read32(bus, obs, addr);
                        self.er[ra] = addr.wrapping_add(4);
                        self.set_nz_v0_32(v);
                        self.er[rb] = v;
                    } else {
                        self.er[ra] = self.er[ra].wrapping_sub(4);
                        let addr = self.er[ra];
                        let v = self.er[rb];
                        self.set_nz_v0_32(v);
                        self.bus_write32(bus, obs, addr, v);
                    }
                    return H8sxStatus::Ok;
                }
                0x6f => {
                    let ra = ((arg >> 4) & 7) as usize;
                    let rb = (arg & 7) as usize;
                    let disp = i32::from(self.fetch16(bus) as i16) as u32;
                    let addr = self.er[ra].wrapping_add(disp) & ADDR_MASK;
                    if (arg & 0x80) == 0 {
                        let v = self.bus_read32(bus, obs, addr);
                        self.set_nz_v0_32(v);
                        self.er[rb] = v;
                    } else {
                        let v = self.er[rb];
                        self.set_nz_v0_32(v);
                        self.bus_write32(bus, obs, addr, v);
                    }
                    return H8sxStatus::Ok;
                }
                0x78 => {
                    let ra = ((arg >> 4) & 7) as usize;
                    let w2 = self.fetch16(bus);
                    let disp = self.fetch32(bus);
                    let addr = self.er[ra].wrapping_add(disp) & ADDR_MASK;
                    let rb = (w2 & 7) as usize;
                    if (w2 & 0x0080) == 0 {
                        let v = self.bus_read32(bus, obs, addr);
                        self.set_nz_v0_32(v);
                        self.er[rb] = v;
                    } else {
                        let v = self.er[rb];
                        self.set_nz_v0_32(v);
                        self.bus_write32(bus, obs, addr, v);
                    }
                    return H8sxStatus::Ok;
                }
                _ => return self.fault_unimpl(insn_pc, w0),
            }
        }

        // 01 40 / 01 41: LDC / STC (CCR / EXR) with memory or immediate
        if b1 == 0x40 || b1 == 0x41 {
            let is_exr = b1 == 0x41;
            let w1 = self.fetch16(bus);
            let op = (w1 >> 8) as u8;
            let arg = (w1 & 0xff) as u8;
            let get_reg = |cpu: &Self| if is_exr { cpu.exr } else { cpu.ccr };
            let set_reg = |cpu: &mut Self, v: u8| {
                if is_exr {
                    cpu.exr = v;
                } else {
                    cpu.ccr = v;
                }
            };
            match op {
                0x04 => {
                    set_reg(self, get_reg(self) | arg);
                    return H8sxStatus::Ok;
                }
                0x05 => {
                    set_reg(self, get_reg(self) ^ arg);
                    return H8sxStatus::Ok;
                }
                0x06 => {
                    set_reg(self, get_reg(self) & arg);
                    return H8sxStatus::Ok;
                }
                0x07 => {
                    set_reg(self, arg);
                    return H8sxStatus::Ok;
                }
                0x69 => {
                    let ra = ((arg >> 4) & 7) as usize;
                    if (arg & 0x80) == 0 {
                        let v = (self.bus_read16(bus, obs, self.er[ra]) >> 8) as u8;
                        set_reg(self, v);
                    } else {
                        let v = u16::from(get_reg(self)) << 8;
                        self.bus_write16(bus, obs, self.er[ra], v);
                    }
                    return H8sxStatus::Ok;
                }
                0x6b => {
                    let addr = if (arg & 0x20) != 0 {
                        self.fetch32(bus) & ADDR_MASK
                    } else {
                        sext16_addr(self.fetch16(bus))
                    };
                    if (arg & 0x80) == 0 {
                        let v = (self.bus_read16(bus, obs, addr) >> 8) as u8;
                        set_reg(self, v);
                    } else {
                        let v = u16::from(get_reg(self)) << 8;
                        self.bus_write16(bus, obs, addr, v);
                    }
                    return H8sxStatus::Ok;
                }
                0x6d => {
                    let ra = ((arg >> 4) & 7) as usize;
                    if (arg & 0x80) == 0 {
                        let addr = self.er[ra];
                        let v = (self.bus_read16(bus, obs, addr) >> 8) as u8;
                        set_reg(self, v);
                        self.er[ra] = addr.wrapping_add(2);
                    } else {
                        self.er[ra] = self.er[ra].wrapping_sub(2);
                        let v = u16::from(get_reg(self)) << 8;
                        self.bus_write16(bus, obs, self.er[ra], v);
                    }
                    return H8sxStatus::Ok;
                }
                0x6f => {
                    let ra = ((arg >> 4) & 7) as usize;
                    let disp = i32::from(self.fetch16(bus) as i16) as u32;
                    let addr = self.er[ra].wrapping_add(disp) & ADDR_MASK;
                    if (arg & 0x80) == 0 {
                        let v = (self.bus_read16(bus, obs, addr) >> 8) as u8;
                        set_reg(self, v);
                    } else {
                        let v = u16::from(get_reg(self)) << 8;
                        self.bus_write16(bus, obs, addr, v);
                    }
                    return H8sxStatus::Ok;
                }
                _ => return self.fault_unimpl(insn_pc, w0),
            }
        }

        // 01 c0..01 cf: H8SX multiply family
        if (b1 & 0xf0) == 0xc0 {
            return self.exec_prefix_01_mul(bus, insn_pc, w0, b1);
        }

        // 01 d0..01 df (even): H8SX divide family
        if (b1 & 0xf0) == 0xd0 && (b1 & 0x01) == 0 {
            return self.exec_prefix_01_div(bus, insn_pc, w0, b1);
        }

        // 01 f0: 32-bit OR.L / XOR.L / AND.L (ERs, ERd)
        if b1 == 0xf0 {
            let w1 = self.fetch16(bus);
            let op = (w1 >> 8) as u8;
            let rs = ((w1 >> 4) & 7) as usize;
            let rd = (w1 & 7) as usize;
            let r = match op {
                0x64 => self.er[rd] | self.er[rs],
                0x65 => self.er[rd] ^ self.er[rs],
                0x66 => self.er[rd] & self.er[rs],
                _ => return self.fault_unimpl(insn_pc, w0),
            };
            self.set_nz_v0_32(r);
            self.er[rd] = r;
            return H8sxStatus::Ok;
        }

        // 01 7d <ea> <imm8> [disp/addr]: H8SX mov.b #imm8, dst_ea
        if b1 == 0x7d {
            let w1 = self.fetch16(bus);
            let ea_desc = (w1 >> 8) as u8;
            let imm = (w1 & 0xff) as u8;
            let Some((addr, post)) = self.decode_h8sx_ea(bus, ea_desc, 1) else {
                return self.fault_unimpl(insn_pc, w0);
            };
            self.set_nz_v0_8(imm);
            self.bus_write8(bus, obs, addr, imm);
            self.apply_post(post);
            return H8sxStatus::Ok;
        }

        // 01 78 <src_ea> <dst_ea> [src_disp] [dst_disp]: H8SX mov.b src_ea, dst_ea
        if b1 == 0x78 {
            let w1 = self.fetch16(bus);
            let src_desc = (w1 >> 8) as u8;
            let dst_desc = (w1 & 0xff) as u8;
            let Some((src_addr, src_post)) = self.decode_h8sx_ea(bus, src_desc, 1) else {
                return self.fault_unimpl(insn_pc, w0);
            };
            let v = self.bus_read8(bus, obs, src_addr);
            self.apply_post(src_post);
            let Some((dst_addr, dst_post)) = self.decode_h8sx_ea(bus, dst_desc, 1) else {
                return self.fault_unimpl(insn_pc, w0);
            };
            self.set_nz_v0_8(v);
            self.bus_write8(bus, obs, dst_addr, v);
            self.apply_post(dst_post);
            return H8sxStatus::Ok;
        }

        // 01 71..73, 01 51..53, 01 01..03: H8SX post-inc/dec & scaled 2-bit disp
        if matches!(
            b1,
            0x71 | 0x72 | 0x73 | 0x51 | 0x52 | 0x53 | 0x01 | 0x02 | 0x03
        ) {
            return self.exec_prefix_01_post_mov(bus, obs, insn_pc, w0, b1);
        }

        // 01 74 <6e/68>: H8SX ALU/cmp/bit op with disp16/indirect EA
        if b1 == 0x74 {
            let w1 = self.fetch16(bus);
            let op = (w1 >> 8) as u8;
            let arg = (w1 & 0xff) as u8;
            let rmw = (arg & 0x08) != 0;
            let ra = ((arg >> 4) & 7) as usize;
            if op == 0x6e {
                let disp = i32::from(self.fetch16(bus) as i16) as u32;
                let addr = self.er[ra].wrapping_add(disp) & ADDR_MASK;
                let op2 = self.fetch16(bus);
                if self.exec_mem_op2(bus, obs, addr, op2, rmw) {
                    return H8sxStatus::Ok;
                }
            } else if op == 0x68 {
                let addr = self.er[ra] & ADDR_MASK;
                let op2 = self.fetch16(bus);
                if self.exec_mem_op2(bus, obs, addr, op2, rmw) {
                    return H8sxStatus::Ok;
                }
            }
            return self.fault_unimpl(insn_pc, w0);
        }

        // 01 5e <ea> <op> [disp/addr] <imm16>: H8SX 16-bit imm ALU on memory
        if b1 == 0x5e {
            let w1 = self.fetch16(bus);
            let ea_desc = (w1 >> 8) as u8;
            let subop = (w1 & 0xff) as u8;
            let Some((addr, post)) = self.decode_h8sx_ea(bus, ea_desc, 2) else {
                return self.fault_unimpl(insn_pc, w0);
            };
            let imm = self.fetch16(bus);
            let cur = self.bus_read16(bus, obs, addr);
            match subop {
                0x20 => {
                    let _ = self.alu_sub16(cur, imm, 0, false);
                }
                0x10 => {
                    let r = self.alu_add16(cur, imm, 0, false);
                    self.bus_write16(bus, obs, addr, r);
                }
                0x30 => {
                    let r = self.alu_sub16(cur, imm, 0, false);
                    self.bus_write16(bus, obs, addr, r);
                }
                _ => return self.fault_unimpl(insn_pc, w0),
            }
            self.apply_post(post);
            return H8sxStatus::Ok;
        }

        // 01 0e <ea> <op> [disp/addr] <imm16|imm32>: long ALU on memory
        if b1 == 0x0e {
            let w1 = self.fetch16(bus);
            let ea_desc = (w1 >> 8) as u8;
            let subop = (w1 & 0xff) as u8;
            let Some((addr, post)) = self.decode_h8sx_ea(bus, ea_desc, 4) else {
                return self.fault_unimpl(insn_pc, w0);
            };
            let imm = if (subop & 8) != 0 {
                self.fetch32(bus)
            } else {
                u32::from(self.fetch16(bus))
            };
            let cur = self.bus_read32(bus, obs, addr);
            match subop {
                0x28 | 0x20 => {
                    let _ = self.alu_sub32(cur, imm, 0, false);
                }
                0x18 | 0x10 => {
                    let r = self.alu_add32(cur, imm, 0, false);
                    self.bus_write32(bus, obs, addr, r);
                }
                0x38 | 0x30 => {
                    let r = self.alu_sub32(cur, imm, 0, false);
                    self.bus_write32(bus, obs, addr, r);
                }
                _ => return self.fault_unimpl(insn_pc, w0),
            }
            self.apply_post(post);
            return H8sxStatus::Ok;
        }

        // 01 09 <ea> <op|reg> [disp/addr]: H8SX 32-bit reg-to-mem ALU
        if b1 == 0x09 {
            let w1 = self.fetch16(bus);
            let ea_desc = (w1 >> 8) as u8;
            let sub = (w1 & 0xff) as u8;
            let rs = (sub & 7) as usize;
            let Some((addr, post)) = self.decode_h8sx_ea(bus, ea_desc, 4) else {
                return self.fault_unimpl(insn_pc, w0);
            };
            let cur = self.bus_read32(bus, obs, addr);
            let src_val = self.er[rs];
            match sub & 0xf8 {
                0x20 => {
                    let _ = self.alu_sub32(cur, src_val, 0, false);
                }
                0x10 => {
                    let r = self.alu_add32(cur, src_val, 0, false);
                    self.bus_write32(bus, obs, addr, r);
                }
                0x30 => {
                    let r = self.alu_sub32(cur, src_val, 0, false);
                    self.bus_write32(bus, obs, addr, r);
                }
                _ => return self.fault_unimpl(insn_pc, w0),
            }
            self.apply_post(post);
            return H8sxStatus::Ok;
        }

        // 01 04: H8SX 32-bit memory-to-memory ALU
        if b1 == 0x04 {
            let w1 = self.fetch16(bus);
            let op = (w1 >> 8) as u8;
            let arg = (w1 & 0xff) as u8;
            let (src_addr, src_post) = if op == 0x69 && (arg & 0x8f) == 0x0c {
                (self.er[((arg >> 4) & 7) as usize] & ADDR_MASK, None)
            } else if op == 0x6d && (arg & 0x8f) == 0x0c {
                let rs = ((arg >> 4) & 7) as usize;
                (self.er[rs] & ADDR_MASK, Some((rs, 4)))
            } else if op == 0x6f && (arg & 0x8f) == 0x0c {
                let rs = ((arg >> 4) & 7) as usize;
                let disp = i32::from(self.fetch16(bus) as i16) as u32;
                (self.er[rs].wrapping_add(disp) & ADDR_MASK, None)
            } else if op == 0x6b && arg == 0x0c {
                (sext16_addr(self.fetch16(bus)), None)
            } else if op == 0x6b && arg == 0x2c {
                (self.fetch32(bus) & ADDR_MASK, None)
            } else {
                return self.fault_unimpl(insn_pc, w0);
            };
            let src_val = self.bus_read32(bus, obs, src_addr);
            self.apply_post(src_post);
            let w2 = self.fetch16(bus);
            let dst_desc = (w2 >> 8) as u8;
            let subop = (w2 & 0xff) as u8;
            let Some((dst_addr, dst_post)) = self.decode_h8sx_ea(bus, dst_desc, 4) else {
                return self.fault_unimpl(insn_pc, w0);
            };
            let dst_val = self.bus_read32(bus, obs, dst_addr);
            match subop {
                0x10 => {
                    let r = self.alu_add32(dst_val, src_val, 0, false);
                    self.bus_write32(bus, obs, dst_addr, r);
                }
                0x20 => {
                    let _ = self.alu_sub32(dst_val, src_val, 0, false);
                }
                0x30 => {
                    let r = self.alu_sub32(dst_val, src_val, 0, false);
                    self.bus_write32(bus, obs, dst_addr, r);
                }
                _ => return self.fault_unimpl(insn_pc, w0),
            }
            self.apply_post(dst_post);
            return H8sxStatus::Ok;
        }

        // 01 0a <ea> <op|reg> [disp/addr]: H8SX 32-bit mem-to-reg ALU
        if b1 == 0x0a {
            let w1 = self.fetch16(bus);
            let ea_desc = (w1 >> 8) as u8;
            let sub = (w1 & 0xff) as u8;
            let rd = (sub & 7) as usize;
            let Some((addr, post)) = self.decode_h8sx_ea(bus, ea_desc, 4) else {
                return self.fault_unimpl(insn_pc, w0);
            };
            let val = self.bus_read32(bus, obs, addr);
            match sub & 0xf8 {
                0x10 => self.er[rd] = self.alu_add32(self.er[rd], val, 0, false),
                0x20 => {
                    let _ = self.alu_sub32(self.er[rd], val, 0, false);
                }
                0x30 => self.er[rd] = self.alu_sub32(self.er[rd], val, 0, false),
                _ => return self.fault_unimpl(insn_pc, w0),
            }
            self.apply_post(post);
            return H8sxStatus::Ok;
        }

        self.fault_unimpl(insn_pc, w0)
    }

    #[allow(clippy::too_many_lines)]
    #[inline(always)]
    pub(crate) fn exec_one(
        &mut self,
        bus: &mut impl H8sxBus,
        obs: &mut impl ObsHook,
    ) -> H8sxStatus {
        let insn_pc = self.pc;
        #[cfg(feature = "observer")]
        {
            self.exec_pc = insn_pc;
        }

        let w0 = self.fetch16(bus);
        let b0 = (w0 >> 8) as u8;
        let b1 = (w0 & 0xff) as u8;
        let hi = (b1 >> 4) & 0x0f;
        let lo = b1 & 0x0f;

        self.insns = self.insns.wrapping_add(1);
        self.cycles = self.cycles.wrapping_add(2);
        #[cfg(feature = "observer")]
        if self.irq_depth == 0 {
            self.fg_insns = self.fg_insns.wrapping_add(1);
        } else {
            self.irq_insns = self.irq_insns.wrapping_add(1);
        }

        match b0 {
            0x00 => {
                if b1 == 0x00 {
                    return H8sxStatus::Ok;
                }
                self.fault_unimpl(insn_pc, w0)
            }

            0x01 => self.exec_prefix_01(bus, obs, insn_pc, w0),

            0x02 => {
                // STC CCR/EXR/VBR/SBR, STMAC MACH/MACL
                match hi {
                    0x0 => self.set_r8(lo, self.ccr),
                    0x1 => self.set_r8(lo, self.exr),
                    0x2 => self.er[(lo & 7) as usize] = self.mach,
                    0x3 => self.er[(lo & 7) as usize] = self.macl,
                    0x6 => self.er[(lo & 7) as usize] = self.vbr,
                    0x7 => self.er[(lo & 7) as usize] = self.sbr,
                    _ => return self.fault_unimpl(insn_pc, w0),
                }
                H8sxStatus::Ok
            }

            0x03 => {
                // LDC Rs, CCR/EXR/VBR/SBR, LDMAC, or H8SX 03 80..9f multi-bit shift prefix
                match hi {
                    0x0 => {
                        self.ccr = self.get_r8(lo);
                        return H8sxStatus::Ok;
                    }
                    0x1 => {
                        self.exr = self.get_r8(lo);
                        return H8sxStatus::Ok;
                    }
                    0x2 => {
                        self.mach = self.er[(lo & 7) as usize];
                        return H8sxStatus::Ok;
                    }
                    0x3 => {
                        self.macl = self.er[(lo & 7) as usize];
                        return H8sxStatus::Ok;
                    }
                    0x6 => {
                        self.vbr = self.er[(lo & 7) as usize];
                        return H8sxStatus::Ok;
                    }
                    0x7 => {
                        self.sbr = self.er[(lo & 7) as usize];
                        return H8sxStatus::Ok;
                    }
                    _ => {}
                }
                if (0x80..=0x9f).contains(&b1) {
                    let mut count = u32::from(b1 & 0x1f);
                    if count == 0 {
                        count = 32;
                    }
                    let w1 = self.fetch16(bus);
                    let sop = (w1 >> 8) as u8;
                    let shi = ((w1 >> 4) & 0x0f) as u8;
                    let slo = (w1 & 0x0f) as u8;
                    if (0x10..=0x13).contains(&sop) {
                        let is_alt = u8::from((shi & 0x8) != 0);
                        let op = (sop - 0x10) * 2 + is_alt;
                        let sz = shi & 0x3;
                        if sz == 0 {
                            let r = self.do_shift(u32::from(self.get_r8(slo)), 8, op, count) as u8;
                            self.set_r8(slo, r);
                            return H8sxStatus::Ok;
                        }
                        if sz == 1 {
                            let r =
                                self.do_shift(u32::from(self.get_r16(slo)), 16, op, count) as u16;
                            self.set_r16(slo, r);
                            return H8sxStatus::Ok;
                        }
                        if sz == 3 && (slo & 8) == 0 {
                            let idx = (slo & 7) as usize;
                            self.er[idx] = self.do_shift(self.er[idx], 32, op, count);
                            return H8sxStatus::Ok;
                        }
                    }
                }
                self.fault_unimpl(insn_pc, w0)
            }

            0x04 => {
                self.ccr |= b1;
                H8sxStatus::Ok
            }
            0x05 => {
                self.ccr ^= b1;
                H8sxStatus::Ok
            }
            0x06 => {
                self.ccr &= b1;
                H8sxStatus::Ok
            }
            0x07 => {
                self.ccr = b1;
                H8sxStatus::Ok
            }

            0x08 => {
                let r = self.alu_add8(self.get_r8(lo), self.get_r8(hi), 0, false);
                self.set_r8(lo, r);
                H8sxStatus::Ok
            }
            0x09 => {
                let r = self.alu_add16(self.get_r16(lo), self.get_r16(hi), 0, false);
                self.set_r16(lo, r);
                H8sxStatus::Ok
            }

            0x0a => {
                // INC.B / ADD.W #imm3 / ADD.L
                if hi == 0x0 {
                    let d = self.get_r8(lo);
                    let r = d.wrapping_add(1);
                    let mut f = self.ccr & !(CCR_N | CCR_Z | CCR_V);
                    if (r & 0x80) != 0 {
                        f |= CCR_N;
                    }
                    if r == 0 {
                        f |= CCR_Z;
                    }
                    if d == 0x7f {
                        f |= CCR_V;
                    }
                    self.ccr = f;
                    self.set_r8(lo, r);
                    return H8sxStatus::Ok;
                }
                if (1..=7).contains(&hi) {
                    let r = self.alu_add16(self.get_r16(lo), u16::from(hi), 0, false);
                    self.set_r16(lo, r);
                    return H8sxStatus::Ok;
                }
                if (hi & 0x8) != 0 && (lo & 0x8) == 0 {
                    let rs = (hi & 7) as usize;
                    let rd = (lo & 7) as usize;
                    self.er[rd] = self.alu_add32(self.er[rd], self.er[rs], 0, false);
                    return H8sxStatus::Ok;
                }
                if hi >= 9 && (lo & 0x8) != 0 {
                    let rd = (lo & 7) as usize;
                    self.er[rd] = self.alu_add32(self.er[rd], u32::from(hi & 7), 0, false);
                    return H8sxStatus::Ok;
                }
                self.fault_unimpl(insn_pc, w0)
            }

            0x0b => {
                // ADDS / INC.W / INC.L
                let rd = (lo & 7) as usize;
                match hi {
                    0x0 => {
                        self.er[rd] = self.er[rd].wrapping_add(1);
                        H8sxStatus::Ok
                    }
                    0x8 => {
                        self.er[rd] = self.er[rd].wrapping_add(2);
                        H8sxStatus::Ok
                    }
                    0x9 => {
                        self.er[rd] = self.er[rd].wrapping_add(4);
                        H8sxStatus::Ok
                    }
                    0x5 | 0xd => {
                        let step: u16 = if hi == 0x5 { 1 } else { 2 };
                        let d = self.get_r16(lo);
                        let r = d.wrapping_add(step);
                        let mut f = self.ccr & !(CCR_N | CCR_Z | CCR_V);
                        if (r & 0x8000) != 0 {
                            f |= CCR_N;
                        }
                        if r == 0 {
                            f |= CCR_Z;
                        }
                        if (!(d ^ step) & (d ^ r) & 0x8000) != 0 {
                            f |= CCR_V;
                        }
                        self.ccr = f;
                        self.set_r16(lo, r);
                        H8sxStatus::Ok
                    }
                    0x7 | 0xf => {
                        let step: u32 = if hi == 0x7 { 1 } else { 2 };
                        let d = self.er[rd];
                        let r = d.wrapping_add(step);
                        let mut f = self.ccr & !(CCR_N | CCR_Z | CCR_V);
                        if (r & 0x8000_0000) != 0 {
                            f |= CCR_N;
                        }
                        if r == 0 {
                            f |= CCR_Z;
                        }
                        if (!(d ^ step) & (d ^ r) & 0x8000_0000) != 0 {
                            f |= CCR_V;
                        }
                        self.ccr = f;
                        self.er[rd] = r;
                        H8sxStatus::Ok
                    }
                    _ => self.fault_unimpl(insn_pc, w0),
                }
            }

            0x0c => {
                let v = self.get_r8(hi);
                self.set_nz_v0_8(v);
                self.set_r8(lo, v);
                H8sxStatus::Ok
            }
            0x0d => {
                let v = self.get_r16(hi);
                self.set_nz_v0_16(v);
                self.set_r16(lo, v);
                H8sxStatus::Ok
            }
            0x0e => {
                let cin = u8::from((self.ccr & CCR_C) != 0);
                let r = self.alu_add8(self.get_r8(lo), self.get_r8(hi), cin, true);
                self.set_r8(lo, r);
                H8sxStatus::Ok
            }

            0x0f => {
                // DAA / MOV.W #imm3 / MOV.L ERs, ERd / MOV.L #imm3
                if hi == 0x0 {
                    let r = self.alu_daa(self.get_r8(lo));
                    self.set_r8(lo, r);
                    return H8sxStatus::Ok;
                }
                if (1..=7).contains(&hi) {
                    let v = u16::from(hi);
                    self.set_nz_v0_16(v);
                    self.set_r16(lo, v);
                    return H8sxStatus::Ok;
                }
                if (hi & 0x8) != 0 && (lo & 0x8) == 0 {
                    let v = self.er[(hi & 7) as usize];
                    self.set_nz_v0_32(v);
                    self.er[(lo & 7) as usize] = v;
                    return H8sxStatus::Ok;
                }
                if hi >= 9 && (lo & 0x8) != 0 {
                    let v = u32::from(hi & 7);
                    self.set_nz_v0_32(v);
                    self.er[(lo & 7) as usize] = v;
                    return H8sxStatus::Ok;
                }
                self.fault_unimpl(insn_pc, w0)
            }

            0x10..=0x13 => {
                if b0 == 0x10 || b0 == 0x11 {
                    let log_op = if b0 == 0x10 { 0 } else { 2 };
                    if hi == 0x2 {
                        let r = self.do_shift(u32::from(self.get_r16(lo)), 16, log_op, 4) as u16;
                        self.set_r16(lo, r);
                        return H8sxStatus::Ok;
                    }
                    if hi == 0x6 {
                        let r = self.do_shift(u32::from(self.get_r16(lo)), 16, log_op, 8) as u16;
                        self.set_r16(lo, r);
                        return H8sxStatus::Ok;
                    }
                    if hi == 0xa {
                        let r = self.do_shift(u32::from(self.get_r8(lo)), 8, log_op, 4) as u8;
                        self.set_r8(lo, r);
                        return H8sxStatus::Ok;
                    }
                    if matches!(hi, 0x3 | 0x7 | 0xf) && (lo & 8) != 0 {
                        let cnt = match hi {
                            0x3 => 4,
                            0x7 => 8,
                            _ => 16,
                        };
                        let idx = (lo & 7) as usize;
                        self.er[idx] = self.do_shift(self.er[idx], 32, log_op, cnt);
                        return H8sxStatus::Ok;
                    }
                }
                let count = if (hi & 0x4) != 0 { 2 } else { 1 };
                let is_alt = u8::from((hi & 0x8) != 0);
                let op = (b0 - 0x10) * 2 + is_alt;
                let sz = hi & 0x3;
                if sz == 0 {
                    let r = self.do_shift(u32::from(self.get_r8(lo)), 8, op, count) as u8;
                    self.set_r8(lo, r);
                    return H8sxStatus::Ok;
                }
                if sz == 1 {
                    let r = self.do_shift(u32::from(self.get_r16(lo)), 16, op, count) as u16;
                    self.set_r16(lo, r);
                    return H8sxStatus::Ok;
                }
                if sz == 3 && (lo & 8) == 0 {
                    let idx = (lo & 7) as usize;
                    self.er[idx] = self.do_shift(self.er[idx], 32, op, count);
                    return H8sxStatus::Ok;
                }
                self.fault_unimpl(insn_pc, w0)
            }

            0x14 => {
                let r = self.get_r8(lo) | self.get_r8(hi);
                self.set_nz_v0_8(r);
                self.set_r8(lo, r);
                H8sxStatus::Ok
            }
            0x15 => {
                let r = self.get_r8(lo) ^ self.get_r8(hi);
                self.set_nz_v0_8(r);
                self.set_r8(lo, r);
                H8sxStatus::Ok
            }
            0x16 => {
                let r = self.get_r8(lo) & self.get_r8(hi);
                self.set_nz_v0_8(r);
                self.set_r8(lo, r);
                H8sxStatus::Ok
            }

            0x17 => {
                // NOT / EXTU / NEG / EXTS (b/w/l)
                match hi {
                    0x0 => {
                        let r = !self.get_r8(lo);
                        self.set_nz_v0_8(r);
                        self.set_r8(lo, r);
                        H8sxStatus::Ok
                    }
                    0x1 => {
                        let r = !self.get_r16(lo);
                        self.set_nz_v0_16(r);
                        self.set_r16(lo, r);
                        H8sxStatus::Ok
                    }
                    0x3 if (lo & 8) == 0 => {
                        let idx = (lo & 7) as usize;
                        let r = !self.er[idx];
                        self.set_nz_v0_32(r);
                        self.er[idx] = r;
                        H8sxStatus::Ok
                    }
                    0x5 => {
                        let r = self.get_r16(lo) & 0x00ff;
                        self.set_nz_v0_16(r);
                        self.set_r16(lo, r);
                        H8sxStatus::Ok
                    }
                    0x7 if (lo & 8) == 0 => {
                        let idx = (lo & 7) as usize;
                        let r = self.er[idx] & 0x0000_ffff;
                        self.set_nz_v0_32(r);
                        self.er[idx] = r;
                        H8sxStatus::Ok
                    }
                    0x8 => {
                        let r = self.alu_sub8(0, self.get_r8(lo), 0, false);
                        self.set_r8(lo, r);
                        H8sxStatus::Ok
                    }
                    0x9 => {
                        let r = self.alu_sub16(0, self.get_r16(lo), 0, false);
                        self.set_r16(lo, r);
                        H8sxStatus::Ok
                    }
                    0xb if (lo & 8) == 0 => {
                        let idx = (lo & 7) as usize;
                        self.er[idx] = self.alu_sub32(0, self.er[idx], 0, false);
                        H8sxStatus::Ok
                    }
                    0xd => {
                        let r = i16::from((self.get_r16(lo) & 0xff) as u8 as i8) as u16;
                        self.set_nz_v0_16(r);
                        self.set_r16(lo, r);
                        H8sxStatus::Ok
                    }
                    0xf if (lo & 8) == 0 => {
                        let idx = (lo & 7) as usize;
                        let r = i32::from((self.er[idx] & 0xffff) as u16 as i16) as u32;
                        self.set_nz_v0_32(r);
                        self.er[idx] = r;
                        H8sxStatus::Ok
                    }
                    _ => self.fault_unimpl(insn_pc, w0),
                }
            }

            0x18 => {
                let r = self.alu_sub8(self.get_r8(lo), self.get_r8(hi), 0, false);
                self.set_r8(lo, r);
                H8sxStatus::Ok
            }
            0x19 => {
                let r = self.alu_sub16(self.get_r16(lo), self.get_r16(hi), 0, false);
                self.set_r16(lo, r);
                H8sxStatus::Ok
            }

            0x1a => {
                // DEC.B / SUB.W #imm3 / SUB.L
                if hi == 0x0 {
                    let d = self.get_r8(lo);
                    let r = d.wrapping_sub(1);
                    let mut f = self.ccr & !(CCR_N | CCR_Z | CCR_V);
                    if (r & 0x80) != 0 {
                        f |= CCR_N;
                    }
                    if r == 0 {
                        f |= CCR_Z;
                    }
                    if d == 0x80 {
                        f |= CCR_V;
                    }
                    self.ccr = f;
                    self.set_r8(lo, r);
                    return H8sxStatus::Ok;
                }
                if (1..=7).contains(&hi) {
                    let r = self.alu_sub16(self.get_r16(lo), u16::from(hi), 0, false);
                    self.set_r16(lo, r);
                    return H8sxStatus::Ok;
                }
                if (hi & 0x8) != 0 && (lo & 0x8) == 0 {
                    let rs = (hi & 7) as usize;
                    let rd = (lo & 7) as usize;
                    self.er[rd] = self.alu_sub32(self.er[rd], self.er[rs], 0, false);
                    return H8sxStatus::Ok;
                }
                if hi >= 9 && (lo & 0x8) != 0 {
                    let rd = (lo & 7) as usize;
                    self.er[rd] = self.alu_sub32(self.er[rd], u32::from(hi & 7), 0, false);
                    return H8sxStatus::Ok;
                }
                self.fault_unimpl(insn_pc, w0)
            }

            0x1b => {
                // SUBS / DEC.W / DEC.L
                let rd = (lo & 7) as usize;
                match hi {
                    0x0 => {
                        self.er[rd] = self.er[rd].wrapping_sub(1);
                        H8sxStatus::Ok
                    }
                    0x8 => {
                        self.er[rd] = self.er[rd].wrapping_sub(2);
                        H8sxStatus::Ok
                    }
                    0x9 => {
                        self.er[rd] = self.er[rd].wrapping_sub(4);
                        H8sxStatus::Ok
                    }
                    0x5 | 0xd => {
                        let step: u16 = if hi == 0x5 { 1 } else { 2 };
                        let d = self.get_r16(lo);
                        let r = d.wrapping_sub(step);
                        let mut f = self.ccr & !(CCR_N | CCR_Z | CCR_V);
                        if (r & 0x8000) != 0 {
                            f |= CCR_N;
                        }
                        if r == 0 {
                            f |= CCR_Z;
                        }
                        if ((d ^ step) & (d ^ r) & 0x8000) != 0 {
                            f |= CCR_V;
                        }
                        self.ccr = f;
                        self.set_r16(lo, r);
                        H8sxStatus::Ok
                    }
                    0x7 | 0xf => {
                        let step: u32 = if hi == 0x7 { 1 } else { 2 };
                        let d = self.er[rd];
                        let r = d.wrapping_sub(step);
                        let mut f = self.ccr & !(CCR_N | CCR_Z | CCR_V);
                        if (r & 0x8000_0000) != 0 {
                            f |= CCR_N;
                        }
                        if r == 0 {
                            f |= CCR_Z;
                        }
                        if ((d ^ step) & (d ^ r) & 0x8000_0000) != 0 {
                            f |= CCR_V;
                        }
                        self.ccr = f;
                        self.er[rd] = r;
                        H8sxStatus::Ok
                    }
                    _ => self.fault_unimpl(insn_pc, w0),
                }
            }

            0x1c => {
                let _ = self.alu_sub8(self.get_r8(lo), self.get_r8(hi), 0, false);
                H8sxStatus::Ok
            }
            0x1d => {
                let _ = self.alu_sub16(self.get_r16(lo), self.get_r16(hi), 0, false);
                H8sxStatus::Ok
            }
            0x1e => {
                let bin = u8::from((self.ccr & CCR_C) != 0);
                let r = self.alu_sub8(self.get_r8(lo), self.get_r8(hi), bin, true);
                self.set_r8(lo, r);
                H8sxStatus::Ok
            }

            0x1f => {
                // DAS / CMP.W #imm3 / CMP.L ERs, ERd / CMP.L #imm3
                if hi == 0x0 {
                    let r = self.alu_das(self.get_r8(lo));
                    self.set_r8(lo, r);
                    return H8sxStatus::Ok;
                }
                if (1..=7).contains(&hi) {
                    let _ = self.alu_sub16(self.get_r16(lo), u16::from(hi), 0, false);
                    return H8sxStatus::Ok;
                }
                if (hi & 0x8) != 0 && (lo & 0x8) == 0 {
                    let _ = self.alu_sub32(
                        self.er[(lo & 7) as usize],
                        self.er[(hi & 7) as usize],
                        0,
                        false,
                    );
                    return H8sxStatus::Ok;
                }
                if hi >= 9 && (lo & 0x8) != 0 {
                    let _ = self.alu_sub32(self.er[(lo & 7) as usize], u32::from(hi & 7), 0, false);
                    return H8sxStatus::Ok;
                }
                self.fault_unimpl(insn_pc, w0)
            }

            // 0x20..=0x2f: MOV.B @aa:8, Rd
            0x20..=0x2f => {
                let addr = self.aa8_addr(b1);
                let v = self.bus_read8(bus, obs, addr);
                self.set_nz_v0_8(v);
                self.set_r8(b0 & 0x0f, v);
                H8sxStatus::Ok
            }

            // 0x30..=0x3f: MOV.B Rs, @aa:8
            0x30..=0x3f => {
                let v = self.get_r8(b0 & 0x0f);
                self.set_nz_v0_8(v);
                let addr = self.aa8_addr(b1);
                self.bus_write8(bus, obs, addr, v);
                H8sxStatus::Ok
            }

            // 0x40: BRA d:8 (or odd disp = H8SX BRA/S delay-slot)
            0x40 => {
                if (b1 & 1) != 0 {
                    if self.in_delay_slot {
                        return self.fault_unimpl(insn_pc, w0);
                    }
                    let delay_pc = self.pc;
                    let disp = i32::from((b1 & 0xfe) as i8) as u32;
                    let target = delay_pc.wrapping_add(disp) & ADDR_MASK;
                    self.in_delay_slot = true;
                    let st = self.run_loop(bus, obs, 1).1;
                    self.in_delay_slot = false;
                    #[cfg(feature = "observer")]
                    {
                        self.exec_pc = insn_pc;
                    }
                    if st != H8sxStatus::Ok {
                        return st;
                    }
                    self.pc = target;
                    #[cfg(feature = "observer")]
                    obs.edge(
                        self,
                        ObsEventKind::EdgeBraS,
                        insn_pc,
                        target,
                        delay_pc,
                        0,
                        false,
                    );
                    return H8sxStatus::Ok;
                }
                let disp = i32::from(b1 as i8) as u32;
                self.pc = self.pc.wrapping_add(disp) & ADDR_MASK;
                #[cfg(feature = "observer")]
                obs.edge(self, ObsEventKind::EdgeJump, insn_pc, self.pc, 0, 0, true);
                H8sxStatus::Ok
            }

            // 0x41..=0x4f: Bcc d:8
            0x41..=0x4f => {
                if self.cond_true(b0 & 0x0f) {
                    let disp = i32::from(b1 as i8) as u32;
                    self.pc = self.pc.wrapping_add(disp) & ADDR_MASK;
                    #[cfg(feature = "observer")]
                    obs.edge(self, ObsEventKind::EdgeJump, insn_pc, self.pc, 0, 0, true);
                }
                H8sxStatus::Ok
            }

            0x50 => {
                // MULXU.B Rs, Rd
                let s = u16::from(self.get_r8(hi));
                let d = self.get_r16(lo) & 0x00ff;
                self.set_r16(lo, d.wrapping_mul(s));
                H8sxStatus::Ok
            }
            0x51 => {
                // DIVXU.B Rs, Rd
                let s = self.get_r8(hi);
                let d = self.get_r16(lo);
                self.ccr = (self.ccr & !(CCR_N | CCR_Z))
                    | if (s & 0x80) != 0 { CCR_N } else { 0 }
                    | if s == 0 { CCR_Z } else { 0 };
                if s != 0 {
                    let q = d / u16::from(s);
                    let r = d % u16::from(s);
                    self.set_r16(lo, (r << 8) | (q & 0xff));
                }
                H8sxStatus::Ok
            }
            0x52 => {
                // MULXU.W Rs, ERd
                let s = u32::from(self.get_r16(hi));
                let idx = (lo & 7) as usize;
                let d = self.er[idx] & 0xffff;
                self.er[idx] = d.wrapping_mul(s);
                H8sxStatus::Ok
            }
            0x53 => {
                // DIVXU.W Rs, ERd
                let s = self.get_r16(hi);
                let idx = (lo & 7) as usize;
                let d = self.er[idx];
                self.ccr = (self.ccr & !(CCR_N | CCR_Z))
                    | if (s & 0x8000) != 0 { CCR_N } else { 0 }
                    | if s == 0 { CCR_Z } else { 0 };
                if s != 0 {
                    let q = d / u32::from(s);
                    let r = d % u32::from(s);
                    self.er[idx] = ((r & 0xffff) << 16) | (q & 0xffff);
                }
                H8sxStatus::Ok
            }

            0x54 => {
                // RTS / RTS/L
                if b1 == 0x70 {
                    self.pc = self.pop32(bus, obs) & ADDR_MASK;
                    #[cfg(feature = "observer")]
                    obs.edge(
                        self,
                        ObsEventKind::EdgeReturn,
                        insn_pc,
                        self.pc,
                        0,
                        0,
                        false,
                    );
                    return H8sxStatus::Ok;
                }
                if hi <= 3 && lo <= 6 {
                    let count = usize::from(hi) + 1;
                    let end_reg = usize::from(lo);
                    for i in 0..count {
                        let val = self.pop32(bus, obs);
                        self.er[end_reg.wrapping_sub(i) & 7] = val;
                    }
                    self.pc = self.pop32(bus, obs) & ADDR_MASK;
                    #[cfg(feature = "observer")]
                    obs.edge(
                        self,
                        ObsEventKind::EdgeReturn,
                        insn_pc,
                        self.pc,
                        0,
                        0,
                        false,
                    );
                    return H8sxStatus::Ok;
                }
                self.fault_unimpl(insn_pc, w0)
            }

            0x55 => {
                // BSR d:8
                let ret_pc = self.pc;
                self.push32(bus, obs, ret_pc);
                let disp = i32::from(b1 as i8) as u32;
                self.pc = ret_pc.wrapping_add(disp) & ADDR_MASK;
                #[cfg(feature = "observer")]
                obs.edge(
                    self,
                    ObsEventKind::EdgeCall,
                    insn_pc,
                    self.pc,
                    ret_pc,
                    0,
                    false,
                );
                H8sxStatus::Ok
            }

            0x56 => {
                // RTE / RTE/L
                if b1 == 0x70 {
                    self.exec_rte(bus, obs);
                    #[cfg(feature = "observer")]
                    {
                        self.irq_depth = self.irq_depth.saturating_sub(1);
                        obs.edge(self, ObsEventKind::EdgeRte, insn_pc, self.pc, 0, 0, false);
                    }
                    return H8sxStatus::Ok;
                }
                if hi <= 3 && lo <= 6 {
                    let count = usize::from(hi) + 1;
                    let end_reg = usize::from(lo);
                    for i in 0..count {
                        let val = self.pop32(bus, obs);
                        self.er[end_reg.wrapping_sub(i) & 7] = val;
                    }
                    self.exec_rte(bus, obs);
                    #[cfg(feature = "observer")]
                    {
                        self.irq_depth = self.irq_depth.saturating_sub(1);
                        obs.edge(self, ObsEventKind::EdgeRte, insn_pc, self.pc, 0, 0, false);
                    }
                    return H8sxStatus::Ok;
                }
                self.fault_unimpl(insn_pc, w0)
            }

            0x57 => {
                // TRAPA #imm2
                let ret_pc = self.pc;
                let vec = (b1 >> 4) & 3;
                self.last_trapa = vec;
                if bus.on_trapa(self, vec) {
                    self.status = H8sxStatus::Trapa;
                    #[cfg(feature = "observer")]
                    obs.edge(
                        self,
                        ObsEventKind::EdgeTrap,
                        insn_pc,
                        insn_pc,
                        ret_pc,
                        u16::from(vec),
                        false,
                    );
                    return H8sxStatus::Trapa;
                }
                self.exc_push32(bus, obs, (u32::from(self.ccr) << 24) | (ret_pc & ADDR_MASK));
                if self.intm == 2 {
                    self.exc_push16(bus, obs, u16::from(self.exr) << 8);
                    self.exr &= !EXR_T;
                }
                self.ccr |= CCR_I;
                let vec_addr =
                    self.vbr.wrapping_add((8 + u32::from(self.last_trapa)) * 4) & ADDR_MASK;
                self.pc = self.vec_read32(bus, obs, vec_addr) & ADDR_MASK;
                #[cfg(feature = "observer")]
                {
                    self.irq_depth = self.irq_depth.wrapping_add(1);
                    obs.edge(
                        self,
                        ObsEventKind::EdgeTrap,
                        insn_pc,
                        self.pc,
                        ret_pc,
                        u16::from(self.last_trapa),
                        false,
                    );
                }
                H8sxStatus::Ok
            }

            0x58 => {
                // Bcc d:16
                let disp = i32::from(self.fetch16(bus) as i16) as u32;
                if self.cond_true(hi) {
                    self.pc = self.pc.wrapping_add(disp) & ADDR_MASK;
                    #[cfg(feature = "observer")]
                    obs.edge(self, ObsEventKind::EdgeJump, insn_pc, self.pc, 0, 0, true);
                }
                H8sxStatus::Ok
            }

            0x59 => {
                // JMP @ERn
                self.pc = self.er[(hi & 7) as usize] & ADDR_MASK;
                #[cfg(feature = "observer")]
                obs.edge(self, ObsEventKind::EdgeJump, insn_pc, self.pc, 0, 0, false);
                H8sxStatus::Ok
            }

            0x5a => {
                // JMP @aa:24
                let w1 = self.fetch16(bus);
                self.pc = ((u32::from(b1) << 16) | u32::from(w1)) & ADDR_MASK;
                #[cfg(feature = "observer")]
                obs.edge(self, ObsEventKind::EdgeJump, insn_pc, self.pc, 0, 0, false);
                H8sxStatus::Ok
            }

            0x5b => {
                // JMP @@aa:8
                self.pc = self.vec_read32(bus, obs, u32::from(b1)) & ADDR_MASK;
                #[cfg(feature = "observer")]
                obs.edge(self, ObsEventKind::EdgeJump, insn_pc, self.pc, 0, 0, false);
                H8sxStatus::Ok
            }

            0x5c => {
                // BSR d:16
                let disp = i32::from(self.fetch16(bus) as i16) as u32;
                let ret_pc = self.pc;
                self.push32(bus, obs, ret_pc);
                self.pc = ret_pc.wrapping_add(disp) & ADDR_MASK;
                #[cfg(feature = "observer")]
                obs.edge(
                    self,
                    ObsEventKind::EdgeCall,
                    insn_pc,
                    self.pc,
                    ret_pc,
                    0,
                    false,
                );
                H8sxStatus::Ok
            }

            0x5d => {
                // JSR @ERn (capture target before push32 in case ERn == ER7)
                let target = self.er[(hi & 7) as usize] & ADDR_MASK;
                let ret_pc = self.pc;
                self.push32(bus, obs, ret_pc);
                self.pc = target;
                #[cfg(feature = "observer")]
                obs.edge(
                    self,
                    ObsEventKind::EdgeCall,
                    insn_pc,
                    target,
                    ret_pc,
                    0,
                    false,
                );
                H8sxStatus::Ok
            }

            0x5e => {
                // JSR @aa:24
                let w1 = self.fetch16(bus);
                let ret_pc = self.pc;
                self.push32(bus, obs, ret_pc);
                self.pc = ((u32::from(b1) << 16) | u32::from(w1)) & ADDR_MASK;
                #[cfg(feature = "observer")]
                obs.edge(
                    self,
                    ObsEventKind::EdgeCall,
                    insn_pc,
                    self.pc,
                    ret_pc,
                    0,
                    false,
                );
                H8sxStatus::Ok
            }

            0x5f => {
                // JSR @@aa:8
                let ret_pc = self.pc;
                self.push32(bus, obs, ret_pc);
                self.pc = self.vec_read32(bus, obs, u32::from(b1)) & ADDR_MASK;
                #[cfg(feature = "observer")]
                obs.edge(
                    self,
                    ObsEventKind::EdgeCall,
                    insn_pc,
                    self.pc,
                    ret_pc,
                    0,
                    false,
                );
                H8sxStatus::Ok
            }

            // Register bit operations
            0x60..=0x63 | 0x67 | 0x70..=0x77 => {
                let mut v = self.get_r8(lo);
                let Some(modified) = self.exec_bitop_byte(b0, b1, &mut v) else {
                    return self.fault_unimpl(insn_pc, w0);
                };
                if modified {
                    self.set_r8(lo, v);
                }
                H8sxStatus::Ok
            }

            0x64 => {
                let r = self.get_r16(lo) | self.get_r16(hi);
                self.set_nz_v0_16(r);
                self.set_r16(lo, r);
                H8sxStatus::Ok
            }
            0x65 => {
                let r = self.get_r16(lo) ^ self.get_r16(hi);
                self.set_nz_v0_16(r);
                self.set_r16(lo, r);
                H8sxStatus::Ok
            }
            0x66 => {
                let r = self.get_r16(lo) & self.get_r16(hi);
                self.set_nz_v0_16(r);
                self.set_r16(lo, r);
                H8sxStatus::Ok
            }

            0x68 => {
                // MOV.B @ERs, Rd / Rs, @ERd
                let ra = (hi & 7) as usize;
                if (hi & 8) == 0 {
                    let v = self.bus_read8(bus, obs, self.er[ra]);
                    self.set_nz_v0_8(v);
                    self.set_r8(lo, v);
                } else {
                    let v = self.get_r8(lo);
                    self.set_nz_v0_8(v);
                    self.bus_write8(bus, obs, self.er[ra], v);
                }
                H8sxStatus::Ok
            }

            0x69 => {
                // MOV.W @ERs, Rd / Rs, @ERd
                let ra = (hi & 7) as usize;
                if (hi & 8) == 0 {
                    let v = self.bus_read16(bus, obs, self.er[ra]);
                    self.set_nz_v0_16(v);
                    self.set_r16(lo, v);
                } else {
                    let v = self.get_r16(lo);
                    self.set_nz_v0_16(v);
                    self.bus_write16(bus, obs, self.er[ra], v);
                }
                H8sxStatus::Ok
            }

            0x6a => {
                // MOV.B @aa:16/@aa:32, MOVFPE/MOVTPE, H8SX 6a 10/18/30/38/15/35 mem ops
                if b1 == 0x15 || b1 == 0x35 {
                    let src_addr = if (b1 & 0x20) != 0 {
                        self.fetch32(bus) & ADDR_MASK
                    } else {
                        sext16_addr(self.fetch16(bus))
                    };
                    let w1 = self.fetch16(bus);
                    let dst_desc = (w1 >> 8) as u8;
                    let alu_op = (w1 & 0xff) as u8;
                    let sv = self.bus_read8(bus, obs, src_addr);
                    let Some((dst_addr, dst_post)) = self.decode_h8sx_ea(bus, dst_desc, 1) else {
                        return self.fault_unimpl(insn_pc, w0);
                    };
                    let mut dv = self.bus_read8(bus, obs, dst_addr);
                    match alu_op {
                        0x10 => {
                            let r = self.alu_add8(dv, sv, 0, false);
                            self.bus_write8(bus, obs, dst_addr, r);
                        }
                        0x20 => {
                            let _ = self.alu_sub8(dv, sv, 0, false);
                        }
                        0x30 => {
                            let r = self.alu_sub8(dv, sv, 0, false);
                            self.bus_write8(bus, obs, dst_addr, r);
                        }
                        0x40 => {
                            dv |= sv;
                            self.set_nz_v0_8(dv);
                            self.bus_write8(bus, obs, dst_addr, dv);
                        }
                        0x50 => {
                            dv ^= sv;
                            self.set_nz_v0_8(dv);
                            self.bus_write8(bus, obs, dst_addr, dv);
                        }
                        0x60 => {
                            dv &= sv;
                            self.set_nz_v0_8(dv);
                            self.bus_write8(bus, obs, dst_addr, dv);
                        }
                        _ => return self.fault_unimpl(insn_pc, w0),
                    }
                    self.apply_post(dst_post);
                    return H8sxStatus::Ok;
                }
                if matches!(b1, 0x10 | 0x18 | 0x30 | 0x38) {
                    let addr = if (b1 & 0x20) != 0 {
                        self.fetch32(bus) & ADDR_MASK
                    } else {
                        sext16_addr(self.fetch16(bus))
                    };
                    let op2 = self.fetch16(bus);
                    if self.exec_mem_op2(bus, obs, addr, op2, (b1 & 0x08) != 0) {
                        return H8sxStatus::Ok;
                    }
                    return self.fault_unimpl(insn_pc, w0);
                }
                if matches!(hi, 0x0 | 0x2 | 0x4) {
                    let addr = if hi == 0x2 {
                        self.fetch32(bus) & ADDR_MASK
                    } else {
                        sext16_addr(self.fetch16(bus))
                    };
                    let v = self.bus_read8(bus, obs, addr);
                    if hi != 0x4 {
                        self.set_nz_v0_8(v);
                    }
                    self.set_r8(lo, v);
                    return H8sxStatus::Ok;
                }
                if matches!(hi, 0x8 | 0xa | 0xc) {
                    let addr = if hi == 0xa {
                        self.fetch32(bus) & ADDR_MASK
                    } else {
                        sext16_addr(self.fetch16(bus))
                    };
                    let v = self.get_r8(lo);
                    if hi != 0xc {
                        self.set_nz_v0_8(v);
                    }
                    self.bus_write8(bus, obs, addr, v);
                    return H8sxStatus::Ok;
                }
                if hi == 0xd || hi == 0xf {
                    let addr = if hi == 0xf {
                        self.fetch32(bus) & ADDR_MASK
                    } else {
                        sext16_addr(self.fetch16(bus))
                    };
                    let v = lo;
                    self.set_nz_v0_8(v);
                    self.bus_write8(bus, obs, addr, v);
                    return H8sxStatus::Ok;
                }
                self.fault_unimpl(insn_pc, w0)
            }

            0x6b => {
                // MOV.W @aa:16/@aa:32 <-> Rd, H8SX 6b 15/35 mem-to-mem, 6b d/f #imm4
                if b1 == 0x15 || b1 == 0x35 {
                    let src_addr = if (b1 & 0x20) != 0 {
                        self.fetch32(bus) & ADDR_MASK
                    } else {
                        sext16_addr(self.fetch16(bus))
                    };
                    let w1 = self.fetch16(bus);
                    let dst_desc = (w1 >> 8) as u8;
                    let alu_op = (w1 & 0xff) as u8;
                    let sv = self.bus_read16(bus, obs, src_addr);
                    let Some((dst_addr, dst_post)) = self.decode_h8sx_ea(bus, dst_desc, 2) else {
                        return self.fault_unimpl(insn_pc, w0);
                    };
                    let mut dv = self.bus_read16(bus, obs, dst_addr);
                    match alu_op {
                        0x10 => {
                            let r = self.alu_add16(dv, sv, 0, false);
                            self.bus_write16(bus, obs, dst_addr, r);
                        }
                        0x20 => {
                            let _ = self.alu_sub16(dv, sv, 0, false);
                        }
                        0x30 => {
                            let r = self.alu_sub16(dv, sv, 0, false);
                            self.bus_write16(bus, obs, dst_addr, r);
                        }
                        0x40 => {
                            dv |= sv;
                            self.set_nz_v0_16(dv);
                            self.bus_write16(bus, obs, dst_addr, dv);
                        }
                        0x50 => {
                            dv ^= sv;
                            self.set_nz_v0_16(dv);
                            self.bus_write16(bus, obs, dst_addr, dv);
                        }
                        0x60 => {
                            dv &= sv;
                            self.set_nz_v0_16(dv);
                            self.bus_write16(bus, obs, dst_addr, dv);
                        }
                        _ => return self.fault_unimpl(insn_pc, w0),
                    }
                    self.apply_post(dst_post);
                    return H8sxStatus::Ok;
                }
                if hi == 0x0 || hi == 0x2 {
                    let addr = if hi == 0x2 {
                        self.fetch32(bus) & ADDR_MASK
                    } else {
                        sext16_addr(self.fetch16(bus))
                    };
                    let v = self.bus_read16(bus, obs, addr);
                    self.set_nz_v0_16(v);
                    self.set_r16(lo, v);
                    return H8sxStatus::Ok;
                }
                if hi == 0x8 || hi == 0xa {
                    let addr = if hi == 0xa {
                        self.fetch32(bus) & ADDR_MASK
                    } else {
                        sext16_addr(self.fetch16(bus))
                    };
                    let v = self.get_r16(lo);
                    self.set_nz_v0_16(v);
                    self.bus_write16(bus, obs, addr, v);
                    return H8sxStatus::Ok;
                }
                if hi == 0xd || hi == 0xf {
                    let addr = if hi == 0xf {
                        self.fetch32(bus) & ADDR_MASK
                    } else {
                        sext16_addr(self.fetch16(bus))
                    };
                    let v = u16::from(lo);
                    self.set_nz_v0_16(v);
                    self.bus_write16(bus, obs, addr, v);
                    return H8sxStatus::Ok;
                }
                self.fault_unimpl(insn_pc, w0)
            }

            0x6c => {
                // MOV.B @ERs+, Rd / Rs, @-ERd
                let ra = (hi & 7) as usize;
                if (hi & 8) == 0 {
                    let addr = self.er[ra];
                    let v = self.bus_read8(bus, obs, addr);
                    self.er[ra] = addr.wrapping_add(1);
                    self.set_nz_v0_8(v);
                    self.set_r8(lo, v);
                } else {
                    self.er[ra] = self.er[ra].wrapping_sub(1);
                    let addr = self.er[ra];
                    let v = self.get_r8(lo);
                    self.set_nz_v0_8(v);
                    self.bus_write8(bus, obs, addr, v);
                }
                H8sxStatus::Ok
            }

            0x6d => {
                // MOV.W @ERs+, Rd / Rs, @-ERd
                let ra = (hi & 7) as usize;
                if (hi & 8) == 0 {
                    let addr = self.er[ra];
                    let v = self.bus_read16(bus, obs, addr);
                    self.er[ra] = addr.wrapping_add(2);
                    self.set_nz_v0_16(v);
                    self.set_r16(lo, v);
                } else {
                    self.er[ra] = self.er[ra].wrapping_sub(2);
                    let addr = self.er[ra];
                    let v = self.get_r16(lo);
                    self.set_nz_v0_16(v);
                    self.bus_write16(bus, obs, addr, v);
                }
                H8sxStatus::Ok
            }

            0x6e => {
                // MOV.B @(d:16, ERs), Rd / Rs, @(d:16, ERd)
                let ra = (hi & 7) as usize;
                let disp = i32::from(self.fetch16(bus) as i16) as u32;
                let addr = self.er[ra].wrapping_add(disp) & ADDR_MASK;
                if (hi & 8) == 0 {
                    let v = self.bus_read8(bus, obs, addr);
                    self.set_nz_v0_8(v);
                    self.set_r8(lo, v);
                } else {
                    let v = self.get_r8(lo);
                    self.set_nz_v0_8(v);
                    self.bus_write8(bus, obs, addr, v);
                }
                H8sxStatus::Ok
            }

            0x6f => {
                // MOV.W @(d:16, ERs), Rd / Rs, @(d:16, ERd)
                let ra = (hi & 7) as usize;
                let disp = i32::from(self.fetch16(bus) as i16) as u32;
                let addr = self.er[ra].wrapping_add(disp) & ADDR_MASK;
                if (hi & 8) == 0 {
                    let v = self.bus_read16(bus, obs, addr);
                    self.set_nz_v0_16(v);
                    self.set_r16(lo, v);
                } else {
                    let v = self.get_r16(lo);
                    self.set_nz_v0_16(v);
                    self.bus_write16(bus, obs, addr, v);
                }
                H8sxStatus::Ok
            }

            0x78 => {
                // @(d:32, ERn) MOV.B/MOV.W/MOV.L or H8SX MOVA prefix
                let w1 = self.fetch16(bus);
                let op = (w1 >> 8) as u8;
                let arg = (w1 & 0xff) as u8;
                let mut base = self.er[(hi & 7) as usize];
                if (op == 0x6a || op == 0x6b) && (lo == 1 || lo == 2) {
                    let scale: u32 = if op == 0x6a {
                        1
                    } else if (hi & 8) != 0 {
                        4
                    } else {
                        2
                    };
                    base = (base & if lo == 1 { 0xff } else { 0xffff }).wrapping_mul(scale);
                }
                if op == 0x6a {
                    let addr = base.wrapping_add(self.fetch32(bus)) & ADDR_MASK;
                    if (arg & 0x80) == 0 {
                        let v = self.bus_read8(bus, obs, addr);
                        self.set_nz_v0_8(v);
                        self.set_r8(arg & 0x0f, v);
                    } else {
                        let v = self.get_r8(arg & 0x0f);
                        self.set_nz_v0_8(v);
                        self.bus_write8(bus, obs, addr, v);
                    }
                    return H8sxStatus::Ok;
                }
                if op == 0x6b {
                    let addr = base.wrapping_add(self.fetch32(bus)) & ADDR_MASK;
                    if (hi & 8) != 0 {
                        let r32 = (arg & 7) as usize;
                        if (arg & 0x80) == 0 {
                            let v = self.bus_read32(bus, obs, addr);
                            self.set_nz_v0_32(v);
                            self.er[r32] = v;
                        } else {
                            let v = self.er[r32];
                            self.set_nz_v0_32(v);
                            self.bus_write32(bus, obs, addr, v);
                        }
                    } else if (arg & 0x80) == 0 {
                        let v = self.bus_read16(bus, obs, addr);
                        self.set_nz_v0_16(v);
                        self.set_r16(arg & 0x0f, v);
                    } else {
                        let v = self.get_r16(arg & 0x0f);
                        self.set_nz_v0_16(v);
                        self.bus_write16(bus, obs, addr, v);
                    }
                    return H8sxStatus::Ok;
                }
                if op == 0x7a && (0x80..0xe0).contains(&arg) {
                    let scale = u32::from((arg >> 5) & 3);
                    let is_disp16 = (arg & 0x08) != 0;
                    let rd = (arg & 7) as usize;
                    let idx = if (lo & 1) == 0 {
                        u32::from(self.get_r8(hi))
                    } else {
                        u32::from(self.get_r16(hi))
                    };
                    let disp = if is_disp16 {
                        i32::from(self.fetch16(bus) as i16) as u32
                    } else {
                        self.fetch32(bus)
                    };
                    self.er[rd] = disp.wrapping_add(idx << scale);
                    return H8sxStatus::Ok;
                }
                self.fault_unimpl(insn_pc, w0)
            }

            0x79 => {
                // 16-bit immediate ops & H8SX 79 74
                if b1 == 0x74 {
                    let imm = self.fetch16(bus);
                    let ea_word = self.fetch16(bus);
                    let Some((addr, post)) = self.decode_h8sx_ea(bus, (ea_word >> 8) as u8, 2)
                    else {
                        return self.fault_unimpl(insn_pc, w0);
                    };
                    self.set_nz_v0_16(imm);
                    self.bus_write16(bus, obs, addr, imm);
                    self.apply_post(post);
                    return H8sxStatus::Ok;
                }
                let imm = self.fetch16(bus);
                match hi {
                    0x0 => {
                        self.set_nz_v0_16(imm);
                        self.set_r16(lo, imm);
                        H8sxStatus::Ok
                    }
                    0x1 => {
                        let r = self.alu_add16(self.get_r16(lo), imm, 0, false);
                        self.set_r16(lo, r);
                        H8sxStatus::Ok
                    }
                    0x2 => {
                        let _ = self.alu_sub16(self.get_r16(lo), imm, 0, false);
                        H8sxStatus::Ok
                    }
                    0x3 => {
                        let r = self.alu_sub16(self.get_r16(lo), imm, 0, false);
                        self.set_r16(lo, r);
                        H8sxStatus::Ok
                    }
                    0x4 => {
                        let r = self.get_r16(lo) | imm;
                        self.set_nz_v0_16(r);
                        self.set_r16(lo, r);
                        H8sxStatus::Ok
                    }
                    0x5 => {
                        let r = self.get_r16(lo) ^ imm;
                        self.set_nz_v0_16(r);
                        self.set_r16(lo, r);
                        H8sxStatus::Ok
                    }
                    0x6 => {
                        let r = self.get_r16(lo) & imm;
                        self.set_nz_v0_16(r);
                        self.set_r16(lo, r);
                        H8sxStatus::Ok
                    }
                    _ => self.fault_unimpl(insn_pc, w0),
                }
            }

            0x7a => {
                // 32-bit immediate ops & H8SX 7a 74
                if b1 == 0x74 {
                    let imm = self.fetch32(bus);
                    let ea_word = self.fetch16(bus);
                    let Some((addr, post)) = self.decode_h8sx_ea(bus, (ea_word >> 8) as u8, 4)
                    else {
                        return self.fault_unimpl(insn_pc, w0);
                    };
                    self.set_nz_v0_32(imm);
                    self.bus_write32(bus, obs, addr, imm);
                    self.apply_post(post);
                    return H8sxStatus::Ok;
                }
                if hi <= 0x6 {
                    let imm = if (lo & 8) != 0 {
                        u32::from(self.fetch16(bus))
                    } else {
                        self.fetch32(bus)
                    };
                    let rd = (lo & 7) as usize;
                    match hi {
                        0x0 => {
                            self.set_nz_v0_32(imm);
                            self.er[rd] = imm;
                        }
                        0x1 => self.er[rd] = self.alu_add32(self.er[rd], imm, 0, false),
                        0x2 => {
                            let _ = self.alu_sub32(self.er[rd], imm, 0, false);
                        }
                        0x3 => self.er[rd] = self.alu_sub32(self.er[rd], imm, 0, false),
                        0x4 => {
                            self.er[rd] |= imm;
                            self.set_nz_v0_32(self.er[rd]);
                        }
                        0x5 => {
                            self.er[rd] ^= imm;
                            self.set_nz_v0_32(self.er[rd]);
                        }
                        0x6 => {
                            self.er[rd] &= imm;
                            self.set_nz_v0_32(self.er[rd]);
                        }
                        _ => unreachable!(),
                    }
                    return H8sxStatus::Ok;
                }
                self.fault_unimpl(insn_pc, w0)
            }

            0x7c | 0x7d => {
                // Bit ops on @ERd (0x7c read-only, 0x7d RMW)
                let addr = self.er[(hi & 7) as usize] & ADDR_MASK;
                let op2 = self.fetch16(bus);
                if self.exec_mem_op2(bus, obs, addr, op2, b0 == 0x7d) {
                    return H8sxStatus::Ok;
                }
                self.fault_unimpl(insn_pc, w0)
            }

            0x7e | 0x7f => {
                // Bit ops on @aa:8 (0x7e read-only, 0x7f RMW)
                let addr = self.aa8_addr(b1);
                let op2 = self.fetch16(bus);
                if self.exec_mem_op2(bus, obs, addr, op2, b0 == 0x7f) {
                    return H8sxStatus::Ok;
                }
                self.fault_unimpl(insn_pc, w0)
            }

            // 0x80..=0x8f: ADD.B #imm8, Rd
            0x80..=0x8f => {
                let rd = b0 & 0x0f;
                let r = self.alu_add8(self.get_r8(rd), b1, 0, false);
                self.set_r8(rd, r);
                H8sxStatus::Ok
            }

            // 0x90..=0x9f: ADDX #imm8, Rd
            0x90..=0x9f => {
                let rd = b0 & 0x0f;
                let cin = u8::from((self.ccr & CCR_C) != 0);
                let r = self.alu_add8(self.get_r8(rd), b1, cin, true);
                self.set_r8(rd, r);
                H8sxStatus::Ok
            }

            // 0xa0..=0xaf: CMP.B #imm8, Rd
            0xa0..=0xaf => {
                let rd = b0 & 0x0f;
                let _ = self.alu_sub8(self.get_r8(rd), b1, 0, false);
                H8sxStatus::Ok
            }

            // 0xb0..=0xbf: SUBX #imm8, Rd
            0xb0..=0xbf => {
                let rd = b0 & 0x0f;
                let bin = u8::from((self.ccr & CCR_C) != 0);
                let r = self.alu_sub8(self.get_r8(rd), b1, bin, true);
                self.set_r8(rd, r);
                H8sxStatus::Ok
            }

            // 0xc0..=0xcf: OR.B #imm8, Rd
            0xc0..=0xcf => {
                let rd = b0 & 0x0f;
                let r = self.get_r8(rd) | b1;
                self.set_nz_v0_8(r);
                self.set_r8(rd, r);
                H8sxStatus::Ok
            }

            // 0xd0..=0xdf: XOR.B #imm8, Rd
            0xd0..=0xdf => {
                let rd = b0 & 0x0f;
                let r = self.get_r8(rd) ^ b1;
                self.set_nz_v0_8(r);
                self.set_r8(rd, r);
                H8sxStatus::Ok
            }

            // 0xe0..=0xef: AND.B #imm8, Rd
            0xe0..=0xef => {
                let rd = b0 & 0x0f;
                let r = self.get_r8(rd) & b1;
                self.set_nz_v0_8(r);
                self.set_r8(rd, r);
                H8sxStatus::Ok
            }

            // 0xf0..=0xff: MOV.B #imm8, Rd
            0xf0..=0xff => {
                let rd = b0 & 0x0f;
                self.set_nz_v0_8(b1);
                self.set_r8(rd, b1);
                H8sxStatus::Ok
            }

            _ => self.fault_unimpl(insn_pc, w0),
        }
    }
}
