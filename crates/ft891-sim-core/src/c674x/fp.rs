//! Freestanding IEEE-754 single/double-precision floating-point, bitfield, and
//! saturating integer arithmetic helpers for the `TMS320C674x` core.
//!
//! Matches SPRUFE8B 2.10 / 3.12 (`FADCR`/`FAUCR`/`FMCR` rounding modes and
//! exception flags) with zero external crate dependencies (`#![no_std]`).

#![allow(clippy::float_cmp, clippy::verbose_bit_mask)]

/// Extracts an unsigned bitfield `v[lo + width - 1 : lo]`.
#[inline]
pub(crate) const fn bits_u32(v: u32, lo: u32, width: u32) -> u32 {
    (v >> lo) & ((1u32 << width) - 1)
}

/// Sign-extends the low `width` bits (`1..=32`) of `v` into an `i32`.
#[inline]
pub(crate) const fn sext32(v: u32, width: u32) -> i32 {
    let shift = 32 - width;
    ((v << shift) as i32) >> shift
}

/// Sign-extends a 40-bit integer stored in the low 40 bits of `v` into an `i64`.
#[inline]
pub(crate) const fn sext40(v: u64) -> i64 {
    ((v << 24) as i64) >> 24
}

/// Freestanding IEEE-754 double-precision square root (positive finite input).
///
/// Uses exact binary-exponent halving + 8 Newton-Raphson iterations to full
/// 53-bit precision, matching `c674x.c`'s `c674x_sqrt_dp` bit-for-bit.
#[allow(clippy::manual_midpoint)]
pub(crate) fn sqrt_dp(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let bits = x.to_bits();
    let exp = (((bits >> 52) & 0x7ff) as i32) - 1023;
    let seed_exp = ((exp >> 1) + 1023) as u64;
    let mut y = f64::from_bits((seed_exp << 52) | ((bits & 0x000f_ffff_ffff_ffff) >> 1));
    if y <= 0.0 {
        y = 1.0;
    }
    for _ in 0..8 {
        y = 0.5 * (y + x / y);
    }
    y
}

/// Rounds a finite double-precision value to single precision using C674x
/// rounding mode `rmode` (`0`=RN-even, `1`=RZ, `2`=+Inf, `3`=-Inf), updating
/// `flags_io` with `OVER`/`UNDER`/`INEX` bits.
pub(crate) fn fp_round_dp_to_sp(a_val: f64, rmode: u32, flags_io: &mut u32) -> u32 {
    let raw = a_val.to_bits();
    let mag = raw & 0x7fff_ffff_ffff_ffff;
    let sign_sp = ((raw >> 32) as u32) & 0x8000_0000;
    let neg = sign_sp != 0;
    let huge = mag >= 0x47f0_0000_0000_0000;
    let underflow = mag != 0 && mag < 0x3810_0000_0000_0000;

    if underflow {
        *flags_io |= 0x180;
        if (rmode == 2 && !neg) || (rmode == 3 && neg) {
            return sign_sp | 0x0080_0000;
        }
        return sign_sp;
    }
    if huge {
        *flags_io |= 0xc0;
        if rmode == 1 || (rmode == 2 && neg) || (rmode == 3 && !neg) {
            return sign_sp | 0x7f7f_ffff;
        }
        return sign_sp | 0x7f80_0000;
    }

    let nearest = (a_val as f32).to_bits();
    let rounded = f64::from(f32::from_bits(nearest));
    let mut res = nearest;
    if rounded != a_val {
        *flags_io |= 0x80;
        if rmode == 1 {
            if (!neg && rounded > a_val) || (neg && rounded < a_val) {
                res = res.wrapping_sub(1);
            }
        } else if rmode == 2 {
            if rounded < a_val {
                res = if neg {
                    res.wrapping_sub(1)
                } else {
                    res.wrapping_add(1)
                };
            }
        } else if rmode == 3 && rounded > a_val {
            res = if neg {
                res.wrapping_add(1)
            } else {
                res.wrapping_sub(1)
            };
        }
    }
    let overflow = (res & 0x7fff_ffff) == 0x7f80_0000;
    if overflow {
        *flags_io |= 0xc0;
        if rmode == 1 || (rmode == 2 && neg) || (rmode == 3 && !neg) {
            return sign_sp | 0x7f7f_ffff;
        }
        return sign_sp | 0x7f80_0000;
    }
    res
}

/// C674x single-precision floating-point add/sub (`ADDSP` / `SUBSP`).
#[allow(clippy::too_many_lines)]
pub(crate) fn fp_addsub_sp(
    a: u32,
    b: u32,
    rmode: u32,
    sub: bool,
    rev: bool,
    flags_out: &mut u32,
) -> u32 {
    let a_exp = (a >> 23) & 0xff;
    let a_frac = a & 0x7f_ffff;
    let b_exp = (b >> 23) & 0xff;
    let b_frac = b & 0x7f_ffff;
    let a_nan = a_exp == 255 && a_frac != 0;
    let b_nan = b_exp == 255 && b_frac != 0;
    let a_den = a_exp == 0 && a_frac != 0;
    let b_den = b_exp == 0 && b_frac != 0;
    let mut flags = 0u32;
    let ac = if a_den { a & 0x8000_0000 } else { a };
    let bc = if b_den { b & 0x8000_0000 } else { b };

    if a_nan {
        flags |= 1;
        if (a_frac & 0x40_0000) == 0 {
            flags |= 0x10;
        }
    }
    if b_nan {
        flags |= 2;
        if (b_frac & 0x40_0000) == 0 {
            flags |= 0x10;
        }
    }
    if a_den {
        flags |= 4;
        if b_exp != 255 {
            flags |= 0x80;
        }
    }
    if b_den {
        flags |= 8;
        if a_exp != 255 {
            flags |= 0x80;
        }
    }
    if a_nan || b_nan {
        *flags_out = flags;
        return 0x7fff_ffff;
    }

    let lraw = if rev { bc } else { ac };
    let mut rraw = if rev { ac } else { bc };
    if sub {
        rraw ^= 0x8000_0000;
    }

    let l_inf = ((lraw >> 23) & 0xff) == 255;
    let r_inf = ((rraw >> 23) & 0xff) == 255;
    let opp = ((lraw ^ rraw) & 0x8000_0000) != 0;
    if l_inf || r_inf {
        if l_inf && r_inf && opp {
            *flags_out = flags | 0x10;
            return 0x7fff_ffff;
        }
        *flags_out = flags | 0x20;
        return if l_inf { lraw } else { rraw };
    }

    let l_zero = (lraw & 0x7fff_ffff) == 0;
    let r_zero = (rraw & 0x7fff_ffff) == 0;
    if l_zero && r_zero {
        *flags_out = flags;
        if !opp {
            return lraw & 0x8000_0000;
        }
        return if rmode == 3 { 0x8000_0000 } else { 0 };
    }

    let ld = f64::from(f32::from_bits(lraw));
    let rd = f64::from(f32::from_bits(rraw));
    let sum = ld + rd;
    if sum == 0.0 {
        *flags_out = flags;
        return if rmode == 3 { 0x8000_0000 } else { 0 };
    }
    let mut res = fp_round_dp_to_sp(sum, rmode, &mut flags);
    if !l_zero && !r_zero && (sum == ld || sum == rd) {
        let lost_sign = if sum == ld {
            rraw & 0x8000_0000
        } else {
            lraw & 0x8000_0000
        };
        let res_sign = res & 0x8000_0000;
        flags |= 0x80;
        if (res & 0x7fff_ffff) == 0x7f7f_ffff
            && res_sign == lost_sign
            && ((rmode == 2 && res_sign == 0) || (rmode == 3 && res_sign != 0))
        {
            flags |= 0xc0;
            res = res_sign | 0x7f80_0000;
        } else if rmode == 1 && res_sign != lost_sign {
            res = res.wrapping_sub(1);
        } else if rmode == 2 && lost_sign == 0 {
            res = if res_sign == 0 {
                res.wrapping_add(1)
            } else {
                res.wrapping_sub(1)
            };
        } else if rmode == 3 && lost_sign != 0 {
            res = if res_sign == 0 {
                res.wrapping_sub(1)
            } else {
                res.wrapping_add(1)
            };
        }
    }
    *flags_out = flags;
    res
}

/// C674x single×single->double floating-point multiply (`MPYSP2DP`).
pub(crate) fn fp_mpysp2dp(a: u32, b: u32, flags_out: &mut u32) -> u64 {
    let a_exp = (a >> 23) & 0xff;
    let a_frac = a & 0x7f_ffff;
    let b_exp = (b >> 23) & 0xff;
    let b_frac = b & 0x7f_ffff;
    let sign = u64::from((a ^ b) & 0x8000_0000) << 32;
    let a_nan = a_exp == 255 && a_frac != 0;
    let b_nan = b_exp == 255 && b_frac != 0;
    let a_den = a_exp == 0 && a_frac != 0;
    let b_den = b_exp == 0 && b_frac != 0;
    let a_inf = a_exp == 255 && a_frac == 0;
    let b_inf = b_exp == 255 && b_frac == 0;
    let mut flags = 0u32;

    if a_nan {
        flags |= 1;
        if (a_frac & 0x40_0000) == 0 {
            flags |= 0x10;
        }
    }
    if b_nan {
        flags |= 2;
        if (b_frac & 0x40_0000) == 0 {
            flags |= 0x10;
        }
    }
    if a_den {
        flags |= 4;
        if b_exp != 255 && (b & 0x7fff_ffff) != 0 {
            flags |= 0x80;
        }
    }
    if b_den {
        flags |= 8;
        if a_exp != 255 && (a & 0x7fff_ffff) != 0 {
            flags |= 0x80;
        }
    }
    if a_nan || b_nan {
        *flags_out = flags;
        return sign | 0x7fff_ffff_ffff_ffff;
    }
    if (a_inf && b_exp == 0) || (b_inf && a_exp == 0) {
        *flags_out = flags | 0x10;
        return sign | 0x7fff_ffff_ffff_ffff;
    }
    if a_inf || b_inf {
        *flags_out = flags | 0x20;
        return sign | 0x7ff0_0000_0000_0000;
    }
    if a_exp == 0 || b_exp == 0 {
        *flags_out = flags;
        return sign;
    }
    *flags_out = flags;
    (f64::from(f32::from_bits(a)) * f64::from(f32::from_bits(b))).to_bits()
}

/// C674x single-precision floating-point multiply (`MPYSP`).
pub(crate) fn fp_mpysp(a: u32, b: u32, rmode: u32, flags_out: &mut u32) -> u32 {
    let mut flags = 0u32;
    let prod = fp_mpysp2dp(a, b, &mut flags);
    let exp = ((prod >> 52) & 0x7ff) as u32;
    let frac = prod & 0x000f_ffff_ffff_ffff;
    let sign_sp = ((prod >> 32) as u32) & 0x8000_0000;
    if exp == 2047 {
        *flags_out = flags;
        return if frac != 0 {
            sign_sp | 0x7fff_ffff
        } else {
            sign_sp | 0x7f80_0000
        };
    }
    let res = fp_round_dp_to_sp(f64::from_bits(prod), rmode, &mut flags);
    *flags_out = flags;
    res
}

/// Exact 64×64 -> (hi, lo) unsigned integer product.
#[inline]
const fn mul64_u128(a: u64, b: u64) -> (u64, u64) {
    let p = (a as u128) * (b as u128);
    ((p >> 64) as u64, p as u64)
}

/// C674x double-precision floating-point add/sub (`ADDDP` / `SUBDP`).
#[allow(clippy::too_many_lines)]
pub(crate) fn fp_addsub_dp(
    a: u64,
    b: u64,
    rmode: u32,
    sub: bool,
    rev: bool,
    flags_out: &mut u32,
) -> u64 {
    let a_exp = ((a >> 52) & 0x7ff) as u32;
    let b_exp = ((b >> 52) & 0x7ff) as u32;
    let a_frac = a & 0x000f_ffff_ffff_ffff;
    let b_frac = b & 0x000f_ffff_ffff_ffff;
    let a_nan = a_exp == 2047 && a_frac != 0;
    let b_nan = b_exp == 2047 && b_frac != 0;
    let a_den = a_exp == 0 && a_frac != 0;
    let b_den = b_exp == 0 && b_frac != 0;
    let mut flags = 0u32;
    let ac = if a_den { a & 0x8000_0000_0000_0000 } else { a };
    let bc = if b_den { b & 0x8000_0000_0000_0000 } else { b };

    if a_nan {
        flags |= 1;
        if (a_frac & 0x0008_0000_0000_0000) == 0 {
            flags |= 0x10;
        }
    }
    if b_nan {
        flags |= 2;
        if (b_frac & 0x0008_0000_0000_0000) == 0 {
            flags |= 0x10;
        }
    }
    if a_den {
        flags |= 4;
        if b_exp != 2047 {
            flags |= 0x80;
        }
    }
    if b_den {
        flags |= 8;
        if a_exp != 2047 {
            flags |= 0x80;
        }
    }
    if a_nan || b_nan {
        *flags_out = flags;
        return 0x7fff_ffff_ffff_ffff;
    }

    let lraw = if rev { bc } else { ac };
    let mut rraw = if rev { ac } else { bc };
    if sub {
        rraw ^= 0x8000_0000_0000_0000;
    }

    let l_inf = ((lraw >> 52) & 0x7ff) == 2047;
    let r_inf = ((rraw >> 52) & 0x7ff) == 2047;
    let opp = ((lraw ^ rraw) & 0x8000_0000_0000_0000) != 0;
    if l_inf || r_inf {
        if l_inf && r_inf && opp {
            *flags_out = flags | 0x10;
            return 0x7fff_ffff_ffff_ffff;
        }
        *flags_out = flags | 0x20;
        return if l_inf { lraw } else { rraw };
    }
    if (lraw & 0x7fff_ffff_ffff_ffff) == 0 && (rraw & 0x7fff_ffff_ffff_ffff) == 0 {
        *flags_out = flags;
        if !opp {
            return lraw & 0x8000_0000_0000_0000;
        }
        return if rmode == 3 { 0x8000_0000_0000_0000 } else { 0 };
    }

    let (hi_raw, lo_raw) = if (lraw & 0x7fff_ffff_ffff_ffff) >= (rraw & 0x7fff_ffff_ffff_ffff) {
        (lraw, rraw)
    } else {
        (rraw, lraw)
    };
    let hi = f64::from_bits(hi_raw);
    let lo = f64::from_bits(lo_raw);
    let sum = hi + lo;
    if sum == 0.0 {
        *flags_out = flags;
        return if rmode == 3 { 0x8000_0000_0000_0000 } else { 0 };
    }
    let mut res_bits = sum.to_bits();
    let res_exp = (res_bits >> 52) & 0x7ff;
    if res_exp != 2047 && res_exp != 0 {
        // FastTwoSum (|hi| >= |lo|) recovers exact rounding error in IEEE-754 RN-even.
        let err = lo - (sum - hi);
        if err != 0.0 {
            let neg = (res_bits >> 63) != 0;
            flags |= 0x80;
            if rmode == 1 {
                if (!neg && err < 0.0) || (neg && err > 0.0) {
                    res_bits = res_bits.wrapping_sub(1);
                }
            } else if rmode == 2 {
                if err > 0.0 {
                    res_bits = if neg {
                        res_bits.wrapping_sub(1)
                    } else {
                        res_bits.wrapping_add(1)
                    };
                }
            } else if rmode == 3 && err < 0.0 {
                res_bits = if neg {
                    res_bits.wrapping_add(1)
                } else {
                    res_bits.wrapping_sub(1)
                };
            }
        }
    }
    let final_exp = (res_bits >> 52) & 0x7ff;
    if final_exp == 2047 {
        let sign = res_bits & 0x8000_0000_0000_0000;
        flags |= 0xc0;
        if rmode == 1 || (rmode == 2 && sign != 0) || (rmode == 3 && sign == 0) {
            res_bits = sign | 0x7fef_ffff_ffff_ffff;
        }
    } else if final_exp == 0 && (res_bits & 0x000f_ffff_ffff_ffff) != 0 {
        let sign = res_bits & 0x8000_0000_0000_0000;
        flags |= 0x180;
        if (rmode == 2 && sign == 0) || (rmode == 3 && sign != 0) {
            res_bits = sign | 0x0010_0000_0000_0000;
        } else {
            res_bits = sign;
        }
    }
    *flags_out = flags;
    res_bits
}

/// Finishes rounding and packing a normalized 106-bit `MPYDP` significand product.
#[allow(clippy::too_many_arguments)]
fn fp_mpydp_finish(
    a_exp: u32,
    b_exp: u32,
    sign: u64,
    phi: u64,
    plo: u64,
    rmode: u32,
    mut flags: u32,
    flags_out: &mut u32,
) -> u64 {
    let (mut norm_exp, mut sig, rem, half) = if (phi & (1u64 << 41)) != 0 {
        (
            (a_exp as i32) + (b_exp as i32) - 1022,
            (phi << 11) | (plo >> 53),
            plo & ((1u64 << 53) - 1),
            1u64 << 52,
        )
    } else {
        (
            (a_exp as i32) + (b_exp as i32) - 1023,
            (phi << 12) | (plo >> 52),
            plo & ((1u64 << 52) - 1),
            1u64 << 51,
        )
    };
    if norm_exp <= 0 {
        flags |= 0x180;
        *flags_out = flags;
        return if (rmode == 2 && sign == 0) || (rmode == 3 && sign != 0) {
            sign | 0x0010_0000_0000_0000
        } else {
            sign
        };
    }
    if rem != 0 {
        flags |= 0x80;
        let inc = match rmode {
            0 => rem > half || (rem == half && (sig & 1) != 0),
            2 => sign == 0,
            3 => sign != 0,
            _ => false,
        };
        if inc {
            sig += 1;
            if sig == (1u64 << 53) {
                sig >>= 1;
                norm_exp += 1;
            }
        }
    }
    let res_bits = if norm_exp >= 2047 {
        flags |= 0xc0;
        if rmode == 1 || (rmode == 2 && sign != 0) || (rmode == 3 && sign == 0) {
            sign | 0x7fef_ffff_ffff_ffff
        } else {
            sign | 0x7ff0_0000_0000_0000
        }
    } else {
        sign | ((norm_exp as u64) << 52) | (sig & 0x000f_ffff_ffff_ffff)
    };
    *flags_out = flags;
    res_bits
}

/// C674x double-precision floating-point multiply (`MPYDP`).
pub(crate) fn fp_mpydp(a: u64, b: u64, rmode: u32, flags_out: &mut u32) -> u64 {
    let a_exp = ((a >> 52) & 0x7ff) as u32;
    let b_exp = ((b >> 52) & 0x7ff) as u32;
    let a_frac = a & 0x000f_ffff_ffff_ffff;
    let b_frac = b & 0x000f_ffff_ffff_ffff;
    let sign = (a ^ b) & 0x8000_0000_0000_0000;
    let a_nan = a_exp == 2047 && a_frac != 0;
    let b_nan = b_exp == 2047 && b_frac != 0;
    let a_den = a_exp == 0 && a_frac != 0;
    let b_den = b_exp == 0 && b_frac != 0;
    let mut flags = 0u32;
    let ac = if a_den { a & 0x8000_0000_0000_0000 } else { a };
    let bc = if b_den { b & 0x8000_0000_0000_0000 } else { b };

    if a_nan {
        flags |= 1;
        if (a_frac & 0x0008_0000_0000_0000) == 0 {
            flags |= 0x10;
        }
    }
    if b_nan {
        flags |= 2;
        if (b_frac & 0x0008_0000_0000_0000) == 0 {
            flags |= 0x10;
        }
    }
    if a_den {
        flags |= 4;
        if b_exp != 2047 && (b & 0x7fff_ffff_ffff_ffff) != 0 {
            flags |= 0x80;
        }
    }
    if b_den {
        flags |= 8;
        if a_exp != 2047 && (a & 0x7fff_ffff_ffff_ffff) != 0 {
            flags |= 0x80;
        }
    }
    if a_nan || b_nan {
        *flags_out = flags;
        return sign | 0x7fff_ffff_ffff_ffff;
    }
    if a_exp == 2047 || b_exp == 2047 {
        if (ac & 0x7fff_ffff_ffff_ffff) == 0 || (bc & 0x7fff_ffff_ffff_ffff) == 0 {
            *flags_out = flags | 0x10;
            return sign | 0x7fff_ffff_ffff_ffff;
        }
        *flags_out = flags | 0x20;
        return sign | 0x7ff0_0000_0000_0000;
    }
    if (ac & 0x7fff_ffff_ffff_ffff) == 0 || (bc & 0x7fff_ffff_ffff_ffff) == 0 {
        *flags_out = flags;
        return sign;
    }

    let ma = (1u64 << 52) | a_frac;
    let mb = (1u64 << 52) | b_frac;
    let (phi, plo) = mul64_u128(ma, mb);
    fp_mpydp_finish(a_exp, b_exp, sign, phi, plo, rmode, flags, flags_out)
}

/// `SPRUFE8B §4.2.14` 4-cycle phased `MPYDP` operand sampling:
/// - E1: `(s1_lo, s2_lo) -> p_ll`
/// - E2: `(s1_lo, s2_hi) -> p_lh`
/// - E3: `(s1_hi, s2_lo) -> p_hl`
/// - E4: `(s1_hi, s2_hi) -> p_hh`
#[allow(clippy::too_many_arguments, clippy::similar_names)]
pub(crate) fn fp_mpydp_phased(
    a_lo_e1: u32,
    a_lo_e2: u32,
    a_hi_e3: u32,
    a_hi_e4: u32,
    b_lo_e1: u32,
    b_hi_e2: u32,
    b_lo_e3: u32,
    b_hi_e4: u32,
    rmode: u32,
    flags_out: &mut u32,
) -> u64 {
    let a = (u64::from(a_hi_e4) << 32) | u64::from(a_lo_e2);
    let b = (u64::from(b_hi_e4) << 32) | u64::from(b_lo_e3);

    if a_lo_e1 == a_lo_e2 && a_hi_e3 == a_hi_e4 && b_lo_e1 == b_lo_e3 && b_hi_e2 == b_hi_e4 {
        return fp_mpydp(a, b, rmode, flags_out);
    }

    let a_exp = ((a >> 52) & 0x7ff) as u32;
    let b_exp = ((b >> 52) & 0x7ff) as u32;
    if a_exp == 0 || a_exp == 2047 || b_exp == 0 || b_exp == 2047 {
        return fp_mpydp(a, b, rmode, flags_out);
    }
    let sign = (a ^ b) & 0x8000_0000_0000_0000;

    let a_hi_e3_m = (1u64 << 20) | u64::from(a_hi_e3 & 0x000f_ffff);
    let a_hi_e4_m = (1u64 << 20) | u64::from(a_hi_e4 & 0x000f_ffff);
    let b_hi_e2_m = (1u64 << 20) | u64::from(b_hi_e2 & 0x000f_ffff);
    let b_hi_e4_m = (1u64 << 20) | u64::from(b_hi_e4 & 0x000f_ffff);

    let p_ll = u64::from(a_lo_e1) * u64::from(b_lo_e1);
    let p_lh = u64::from(a_lo_e2) * b_hi_e2_m;
    let p_hl = a_hi_e3_m * u64::from(b_lo_e3);
    let p_hh = a_hi_e4_m * b_hi_e4_m;

    let mid = p_lh.wrapping_add(p_hl);
    let mid_carry = u64::from(mid < p_lh);
    let plo = p_ll.wrapping_add(mid << 32);
    let lo_carry = u64::from(plo < p_ll);
    let phi = p_hh
        .wrapping_add(mid >> 32)
        .wrapping_add(mid_carry << 32)
        .wrapping_add(lo_carry);
    fp_mpydp_finish(a_exp, b_exp, sign, phi, plo, rmode, 0, flags_out)
}

/// C674x single×double->double floating-point multiply (`MPYSPDP`).
pub(crate) fn fp_mpyspdp(a: u32, b: u64, rmode: u32, flags_out: &mut u32) -> u64 {
    let a_exp = (a >> 23) & 0xff;
    let a_frac = a & 0x7f_ffff;
    let b_exp = ((b >> 52) & 0x7ff) as u32;
    let b_frac = b & 0x000f_ffff_ffff_ffff;
    let sign = (u64::from(a & 0x8000_0000) << 32) ^ (b & 0x8000_0000_0000_0000);
    let a_nan = a_exp == 255 && a_frac != 0;
    let b_nan = b_exp == 2047 && b_frac != 0;
    let a_den = a_exp == 0 && a_frac != 0;
    let b_den = b_exp == 0 && b_frac != 0;
    let mut flags = 0u32;
    let bc = if b_den { b & 0x8000_0000_0000_0000 } else { b };

    if a_nan {
        flags |= 1;
        if (a_frac & 0x40_0000) == 0 {
            flags |= 0x10;
        }
    }
    if b_nan {
        flags |= 2;
        if (b_frac & 0x0008_0000_0000_0000) == 0 {
            flags |= 0x10;
        }
    }
    if a_den {
        flags |= 4;
        if b_exp != 2047 && (b & 0x7fff_ffff_ffff_ffff) != 0 {
            flags |= 0x80;
        }
    }
    if b_den {
        flags |= 8;
        if a_exp != 255 && (a & 0x7fff_ffff) != 0 {
            flags |= 0x80;
        }
    }
    if a_nan || b_nan {
        *flags_out = flags;
        return sign | 0x7fff_ffff_ffff_ffff;
    }
    if a_exp == 255 || b_exp == 2047 {
        if a_exp == 0 || (bc & 0x7fff_ffff_ffff_ffff) == 0 {
            *flags_out = flags | 0x10;
            return sign | 0x7fff_ffff_ffff_ffff;
        }
        *flags_out = flags | 0x20;
        return sign | 0x7ff0_0000_0000_0000;
    }
    if a_exp == 0 || (bc & 0x7fff_ffff_ffff_ffff) == 0 {
        *flags_out = flags;
        return sign;
    }
    let ac_dp = f64::from(f32::from_bits(a)).to_bits();
    let mut mflags = 0u32;
    let res = fp_mpydp(ac_dp, bc, rmode, &mut mflags);
    *flags_out = flags | mflags;
    res
}

/// C674x single-precision reciprocal / reciprocal square root approximation (`RCPSP` / `RSQRSP`).
pub(crate) fn fp_recip_sp(a: u32, rsqrt: bool, flags_out: &mut u32) -> u32 {
    let sign = a & 0x8000_0000;
    let exp = (a >> 23) & 0xff;
    let frac = a & 0x7f_ffff;

    if exp == 255 {
        if frac != 0 {
            *flags_out = if (frac & 0x40_0000) != 0 { 2 } else { 0x12 };
            return 0x7fff_ffff;
        }
        if rsqrt && sign != 0 {
            *flags_out = 0x10;
            return 0x7fff_ffff;
        }
        *flags_out = 0;
        return if rsqrt { 0 } else { sign };
    }
    if exp == 0 {
        *flags_out = if frac == 0 {
            0x420
        } else if rsqrt {
            0x488
        } else {
            0x4e8
        };
        return sign | 0x7f80_0000;
    }
    if rsqrt {
        if sign != 0 {
            *flags_out = 0x10;
            return 0x7fff_ffff;
        }
    } else if exp > 253 || (exp == 253 && frac != 0) {
        *flags_out = 0x180;
        return sign;
    }
    let wide = f64::from(f32::from_bits(a));
    let val = if rsqrt {
        1.0 / sqrt_dp(wide)
    } else {
        1.0 / wide
    };
    let trunc_bits = val.to_bits() & 0xffff_f000_0000_0000;
    *flags_out = 0;
    (f64::from_bits(trunc_bits) as f32).to_bits()
}

/// C674x double-precision reciprocal / reciprocal square root approximation (`RCPDP` / `RSQRDP`).
pub(crate) fn fp_recip_dp(a: u64, rsqrt: bool, flags_out: &mut u32) -> u64 {
    let sign = a & 0x8000_0000_0000_0000;
    let exp = ((a >> 52) & 0x7ff) as u32;
    let frac = a & 0x000f_ffff_ffff_ffff;

    if exp == 2047 {
        if frac != 0 {
            *flags_out = if (frac & 0x0008_0000_0000_0000) != 0 {
                2
            } else {
                0x12
            };
            return 0x7fff_ffff_ffff_ffff;
        }
        if rsqrt && sign != 0 {
            *flags_out = 0x10;
            return 0x7fff_ffff_ffff_ffff;
        }
        *flags_out = 0;
        return if rsqrt { 0 } else { sign };
    }
    if exp == 0 {
        *flags_out = if frac == 0 {
            0x420
        } else if rsqrt {
            0x488
        } else {
            0x4e8
        };
        return sign | 0x7ff0_0000_0000_0000;
    }
    if rsqrt {
        if sign != 0 {
            *flags_out = 0x10;
            return 0x7fff_ffff_ffff_ffff;
        }
    } else if exp > 2045 || (exp == 2045 && frac != 0) {
        *flags_out = 0x180;
        return sign;
    }
    let val = if rsqrt {
        1.0 / sqrt_dp(f64::from_bits(a))
    } else {
        1.0 / f64::from_bits(a)
    };
    *flags_out = 0;
    val.to_bits() & 0xffff_f000_0000_0000
}

/// C674x single-precision float to signed 32-bit integer (`SPINT` / `SPTRUNC`).
#[allow(clippy::cast_precision_loss)]
pub(crate) fn fp_sp_to_int(a: u32, mut rmode: u32, force_trunc: bool, flags_out: &mut u32) -> u32 {
    let sign = a >> 31;
    let exp = (a >> 23) & 0xff;
    let frac = a & 0x7f_ffff;

    if force_trunc {
        rmode = 1;
    }
    if exp == 255 {
        *flags_out = if frac == 0 { 0xc0 } else { 0x12 };
        return if sign != 0 { 0x8000_0000 } else { 0x7fff_ffff };
    }
    if exp == 0 && frac != 0 {
        *flags_out = 0x88;
        return 0;
    }
    if exp > 158 || (exp == 158 && (sign == 0 || frac != 0)) {
        *flags_out = 0xc0;
        return if sign != 0 { 0x8000_0000 } else { 0x7fff_ffff };
    }
    let fv = f32::from_bits(a);
    let ti = fv as i32;
    let res = if rmode == 1 {
        ti
    } else if rmode == 2 {
        if (ti as f32) < fv {
            ti.wrapping_add(1)
        } else {
            ti
        }
    } else if rmode == 3 {
        if (ti as f32) > fv {
            ti.wrapping_sub(1)
        } else {
            ti
        }
    } else {
        let diff = fv - (ti as f32);
        let adiff = if diff < 0.0 { -diff } else { diff };
        if adiff > 0.5 || (adiff == 0.5 && ((ti as u32) & 1) != 0) {
            if fv < 0.0 {
                ti.wrapping_sub(1)
            } else {
                ti.wrapping_add(1)
            }
        } else {
            ti
        }
    };
    *flags_out = if (res as f32) == fv { 0 } else { 0x80 };
    res as u32
}

/// C674x double-precision float to signed 32-bit integer (`DPINT` / `DPTRUNC`).
pub(crate) fn fp_dp_to_int(a: u64, mut rmode: u32, force_trunc: bool, flags_out: &mut u32) -> u32 {
    let sign = (a >> 63) as u32;
    let exp = ((a >> 52) & 0x7ff) as u32;
    let frac = a & 0x000f_ffff_ffff_ffff;

    if force_trunc {
        rmode = 1;
    }
    if exp == 2047 {
        *flags_out = if frac == 0 { 0xc0 } else { 0x12 };
        return if sign != 0 { 0x8000_0000 } else { 0x7fff_ffff };
    }
    if exp == 0 && frac != 0 {
        *flags_out = 0x88;
        return 0;
    }
    if exp > 1054 || (exp == 1054 && (sign == 0 || frac != 0)) {
        *flags_out = 0xc0;
        return if sign != 0 { 0x8000_0000 } else { 0x7fff_ffff };
    }
    let dv = f64::from_bits(a);
    if dv > 2_147_483_647.0 {
        *flags_out = 0xc0;
        return 0x7fff_ffff;
    }
    let ti = dv as i32;
    let res = if rmode == 1 {
        ti
    } else if rmode == 2 {
        if f64::from(ti) < dv {
            ti.wrapping_add(1)
        } else {
            ti
        }
    } else if rmode == 3 {
        if f64::from(ti) > dv {
            ti.wrapping_sub(1)
        } else {
            ti
        }
    } else {
        let diff = dv - f64::from(ti);
        let adiff = if diff < 0.0 { -diff } else { diff };
        if adiff > 0.5 || (adiff == 0.5 && ((ti as u32) & 1) != 0) {
            if dv < 0.0 {
                ti.wrapping_sub(1)
            } else {
                ti.wrapping_add(1)
            }
        } else {
            ti
        }
    };
    *flags_out = if f64::from(res) == dv { 0 } else { 0x80 };
    res as u32
}

/// C674x single-precision compare (`kind`: `0`=EQ, `1`=GT, `2`=LT).
pub(crate) fn fp_compare_sp(mut a: u32, mut b: u32, kind: u32, flags_out: &mut u32) -> u32 {
    let le = (a >> 23) & 0xff;
    let lf = a & 0x7f_ffff;
    let re = (b >> 23) & 0xff;
    let rf = b & 0x7f_ffff;
    let mut flags = 0u32;

    if le == 255 && lf != 0 {
        flags |= 1;
    } else if le == 0 && lf != 0 {
        flags |= 4;
        a &= 0x8000_0000;
    }
    if re == 255 && rf != 0 {
        flags |= 2;
    } else if re == 0 && rf != 0 {
        flags |= 8;
        b &= 0x8000_0000;
    }
    if (flags & 3) != 0 {
        flags |= 0x200;
        if kind != 0 {
            flags |= 0x10;
        }
        *flags_out = flags;
        return 0;
    }
    *flags_out = flags;
    let fl = f32::from_bits(a);
    let fr = f32::from_bits(b);
    if kind == 0 {
        u32::from(fl == fr)
    } else if kind == 1 {
        u32::from(fl > fr)
    } else {
        u32::from(fl < fr)
    }
}

/// C674x double-precision compare (`kind`: `0`=EQ, `1`=GT, `2`=LT).
pub(crate) fn fp_compare_dp(mut a: u64, mut b: u64, kind: u32, flags_out: &mut u32) -> u32 {
    let le = ((a >> 52) & 0x7ff) as u32;
    let re = ((b >> 52) & 0x7ff) as u32;
    let lf = a & 0x000f_ffff_ffff_ffff;
    let rf = b & 0x000f_ffff_ffff_ffff;
    let mut flags = 0u32;

    if le == 2047 && lf != 0 {
        flags |= 1;
    } else if le == 0 && lf != 0 {
        flags |= 4;
        a &= 0x8000_0000_0000_0000;
    }
    if re == 2047 && rf != 0 {
        flags |= 2;
    } else if re == 0 && rf != 0 {
        flags |= 8;
        b &= 0x8000_0000_0000_0000;
    }
    if (flags & 3) != 0 {
        flags |= 0x200;
        if kind != 0 {
            flags |= 0x10;
        }
        *flags_out = flags;
        return 0;
    }
    *flags_out = flags;
    let dl = f64::from_bits(a);
    let dr = f64::from_bits(b);
    if kind == 0 {
        u32::from(dl == dr)
    } else if kind == 1 {
        u32::from(dl > dr)
    } else {
        u32::from(dl < dr)
    }
}

/// Saturates a signed 64-bit value to signed 32-bit range, setting `sat_out` on clamp.
#[inline]
pub(crate) fn sat_s32(v: i64, sat_out: &mut bool) -> u32 {
    if v > i64::from(i32::MAX) {
        *sat_out = true;
        return 0x7fff_ffff;
    }
    if v < i64::from(i32::MIN) {
        *sat_out = true;
        return 0x8000_0000;
    }
    v as u32
}

/// Saturates a signed 64-bit value to signed 40-bit range, setting `sat_out` on clamp.
#[inline]
pub(crate) fn sat_s40(v: i64, sat_out: &mut bool) -> u64 {
    if v > 0x007f_ffff_ffff {
        *sat_out = true;
        return 0x007f_ffff_ffff;
    }
    if v < -0x0080_0000_0000 {
        *sat_out = true;
        return 0x0080_0000_0000;
    }
    (v as u64) & 0x00ff_ffff_ffff
}

/// Clamps `v` to signed 16-bit range `[-32768, 32767]`.
#[inline]
pub(crate) const fn clamp_s16(v: i32) -> i32 {
    if v > 0x7fff {
        0x7fff
    } else if v < -0x8000 {
        -0x8000
    } else {
        v
    }
}

/// Clamps `v` to unsigned 16-bit range `[0, 65535]`.
#[inline]
pub(crate) const fn clamp_u16(v: i32) -> u32 {
    if v < 0 {
        0
    } else if v > 0xffff {
        0xffff
    } else {
        v as u32
    }
}

/// Clamps `v` to unsigned 8-bit range `[0, 255]`.
#[inline]
pub(crate) const fn clamp_u8(v: i32) -> u32 {
    if v < 0 {
        0
    } else if v > 0xff {
        0xff
    } else {
        v as u32
    }
}

/// Signed Q15 saturating 16×16 multiply (`(x * y) << 1` with `-32768 * -32768` clamped).
#[inline]
pub(crate) fn smpy16_op(x: i32, y: i32, sat_out: &mut bool) -> u32 {
    let shifted = (x.wrapping_mul(y) as u32) << 1;
    if shifted == 0x8000_0000 {
        *sat_out = true;
        return 0x7fff_ffff;
    }
    shifted
}
