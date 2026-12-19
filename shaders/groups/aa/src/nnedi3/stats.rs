#[derive(Copy, Clone)]
pub(crate) struct U64 {
    pub(crate) lo: u32,
    pub(crate) hi: u32,
}

impl U64 {
    pub(crate) const ZERO: Self = Self { lo: 0, hi: 0 };

    #[inline(always)]
    pub(crate) fn from_u32(value: u32) -> Self {
        Self { lo: value, hi: 0 }
    }

    #[inline(always)]
    pub(crate) fn add(self, rhs: Self) -> Self {
        let lo = self.lo.wrapping_add(rhs.lo);
        let carry = u32::from(lo < self.lo);
        let hi = self.hi.wrapping_add(rhs.hi).wrapping_add(carry);
        Self { lo, hi }
    }

    #[inline(always)]
    pub(crate) fn add_u32(self, rhs: u32) -> Self {
        let lo = self.lo.wrapping_add(rhs);
        let carry = u32::from(lo < self.lo);
        let hi = self.hi.wrapping_add(carry);
        Self { lo, hi }
    }

    #[inline(always)]
    pub(crate) fn sub(self, rhs: Self) -> Self {
        let borrow = u32::from(self.lo < rhs.lo);
        let lo = self.lo.wrapping_sub(rhs.lo);
        let hi = self.hi.wrapping_sub(rhs.hi).wrapping_sub(borrow);
        Self { lo, hi }
    }

    #[inline(always)]
    pub(crate) fn lt(self, rhs: Self) -> bool {
        if self.hi != rhs.hi {
            self.hi < rhs.hi
        } else {
            self.lo < rhs.lo
        }
    }

    #[inline(always)]
    pub(crate) fn shl(self, shift: u32) -> Self {
        if shift == 0 {
            self
        } else if shift < 32 {
            let hi = (self.hi << shift) | (self.lo >> (32 - shift));
            let lo = self.lo << shift;
            Self { lo, hi }
        } else if shift < 64 {
            let hi = self.lo << (shift - 32);
            Self { lo: 0, hi }
        } else {
            Self::ZERO
        }
    }

    #[inline(always)]
    pub(crate) fn shr(self, shift: u32) -> Self {
        if shift == 0 {
            self
        } else if shift < 32 {
            let lo = (self.lo >> shift) | (self.hi << (32 - shift));
            let hi = self.hi >> shift;
            Self { lo, hi }
        } else if shift < 64 {
            let lo = self.hi >> (shift - 32);
            Self { lo, hi: 0 }
        } else {
            Self::ZERO
        }
    }

    #[inline(always)]
    pub(crate) fn has_low_bits(self, shift: u32) -> bool {
        if shift == 0 {
            false
        } else if shift < 32 {
            let mask = (1u32 << shift) - 1;
            (self.lo & mask) != 0
        } else if shift == 32 {
            self.lo != 0
        } else if shift < 64 {
            let mask = (1u32 << (shift - 32)) - 1;
            self.lo != 0 || (self.hi & mask) != 0
        } else {
            self.lo != 0 || self.hi != 0
        }
    }

    #[inline(always)]
    pub(crate) fn bit_length(self) -> u32 {
        if self.hi != 0 {
            64 - self.hi.leading_zeros()
        } else {
            32 - self.lo.leading_zeros()
        }
    }

    #[inline(always)]
    pub(crate) fn mul_u32_wide(left: u32, right: u32) -> Self {
        let left_lo = left & 0xFFFF;
        let left_hi = left >> 16;
        let right_lo = right & 0xFFFF;
        let right_hi = right >> 16;

        let p0 = left_lo * right_lo;
        let p1 = left_lo * right_hi;
        let p2 = left_hi * right_lo;
        let p3 = left_hi * right_hi;

        let mid = (p0 >> 16) + (p1 & 0xFFFF) + (p2 & 0xFFFF);
        let lo = (p0 & 0xFFFF) | (mid << 16);
        let hi = p3 + (p1 >> 16) + (p2 >> 16) + (mid >> 16);
        Self { lo, hi }
    }

    #[inline(always)]
    pub(crate) fn mul_u32(self, rhs: u32) -> Self {
        let lo_prod = Self::mul_u32_wide(self.lo, rhs);
        let hi_prod = self.hi.wrapping_mul(rhs);
        let hi = lo_prod.hi.wrapping_add(hi_prod);
        Self { lo: lo_prod.lo, hi }
    }

    #[inline(always)]
    pub(crate) fn div_rem_u32_small<const DIVISOR: u32>(self) -> (u32, u32) {
        if DIVISOR.is_power_of_two() {
            let shift = DIVISOR.trailing_zeros();
            let mask = DIVISOR - 1;
            let quot = self.shr(shift).lo;
            let rem = self.lo & mask;
            (quot, rem)
        } else {
            let hi_part = (self.hi << 16) | (self.lo >> 16);
            let quot_hi = hi_part / DIVISOR;
            let rem_hi = hi_part % DIVISOR;

            let lo_part = (rem_hi << 16) | (self.lo & 0xFFFF);
            let quot_lo = lo_part / DIVISOR;
            let rem = lo_part % DIVISOR;

            let quot = (quot_hi << 16) | quot_lo;
            (quot, rem)
        }
    }

    #[inline(always)]
    pub(crate) fn to_f32(self) -> f32 {
        let length = self.bit_length();
        if length <= 24 {
            return self.lo as f32;
        }

        let shift = length - 24;
        let top = self.shr(shift).lo;
        let half_bit = self.shr(shift - 1).lo & 1;
        let lower_bits = self.has_low_bits(shift - 1);
        let round_up = half_bit != 0 && (lower_bits || (top & 1) != 0);
        let mantissa = top + u32::from(round_up);
        let scale = f32::from_bits((127 + shift) << 23);
        (mantissa as f32) * scale
    }
}

#[inline(always)]
fn ldexp_neg(value: f32, shift: u32) -> f32 {
    let scale = f32::from_bits((127 - shift) << 23);
    value * scale
}

#[derive(Copy, Clone)]
pub(crate) struct WindowStats {
    pub(crate) mean: f32,
    pub(crate) sigma: f32,
    pub(crate) rho: f32,
    pub(crate) flat: bool,
}

impl WindowStats {
    pub(crate) const ZERO: Self = Self {
        mean: 0.0,
        sigma: 0.0,
        rho: 0.0,
        flat: true,
    };
}

/// Computes the window's f32 mean, standard deviation, and flat flag using exact 64-bit integer
/// variance emulated with u32 pairs.
#[inline(always)]
pub(crate) fn window_stats_u32<const TAPS: u32>(sum: u32, sum_sq: U64) -> WindowStats {
    if sum == 0 {
        return WindowStats::ZERO;
    }

    let target = U64::from_u32(TAPS).shl(23);
    let sum_bits = 32 - sum.leading_zeros();
    let target_bits = (32 - TAPS.leading_zeros()) + 23;
    #[expect(clippy::implicit_saturating_sub)]
    let mut exponent = if target_bits > sum_bits {
        target_bits - sum_bits
    } else {
        0
    };
    let mut scaled = U64::from_u32(sum).shl(exponent);
    if scaled.lt(target) {
        scaled = scaled.shl(1);
        exponent += 1;
    }

    let (quot, rem) = scaled.div_rem_u32_small::<TAPS>();
    let twice_rem = rem * 2;
    let mut mantissa = quot;
    if twice_rem > TAPS || (twice_rem == TAPS && (mantissa & 1) != 0) {
        mantissa += 1;
    }

    let mean = ldexp_neg(mantissa as f32, exponent);

    let taps_sum_sq = sum_sq.mul_u32(TAPS);
    let sum_squared = U64::mul_u32_wide(sum, sum);
    let exact = taps_sum_sq.sub(sum_squared);

    let taps_mantissa = U64::mul_u32_wide(TAPS, mantissa);
    let r_neg = taps_mantissa.lt(scaled);
    let r_abs = if r_neg {
        scaled.sub(taps_mantissa).lo
    } else {
        taps_mantissa.sub(scaled).lo
    };

    let scaled_plus_tm = scaled.add(taps_mantissa);
    let c_abs = scaled_plus_tm.mul_u32(r_abs);

    let exact_bits = exact.bit_length();
    let max_shift = 61 - exact_bits;
    let twice_exp = 2 * exponent;
    let frac_bits = if twice_exp < max_shift {
        twice_exp
    } else {
        max_shift
    };
    let right_shift = twice_exp - frac_bits;

    let exact_shifted = exact.shl(frac_bits);
    let fixed = if r_neg && r_abs != 0 {
        let mut mag = c_abs.shr(right_shift);
        if c_abs.has_low_bits(right_shift) {
            mag = mag.add_u32(1);
        }

        exact_shifted.add(mag)
    } else {
        let c_shifted = c_abs.shr(right_shift);
        if !c_shifted.lt(exact_shifted) {
            return WindowStats {
                mean,
                sigma: 0.0,
                rho: 0.0,
                flat: true,
            };
        }

        exact_shifted.sub(c_shifted)
    };

    let taps_sq = TAPS * TAPS;
    let flat = if frac_bits >= 23 {
        let threshold = U64::from_u32(taps_sq).shl(frac_bits - 23);
        fixed.lt(threshold)
    } else {
        let down = 23 - frac_bits;
        let add = (1u32 << down) - 1;
        let threshold = U64::from_u32((taps_sq + add) >> down);
        fixed.lt(threshold)
    };

    if flat {
        return WindowStats {
            mean,
            sigma: 0.0,
            rho: 0.0,
            flat: true,
        };
    }

    let fixed_f32 = fixed.to_f32();
    let variance = ldexp_neg(fixed_f32, frac_bits) / (taps_sq as f32);
    let sigma = variance.sqrt();
    let rho = 1.0 / sigma;

    WindowStats {
        mean,
        sigma,
        rho,
        flat: false,
    }
}
