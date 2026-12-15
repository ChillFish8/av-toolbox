use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

const SIGN_BIT: u32 = 0x8000_0000;
const MAGNITUDE_MASK: u32 = 0x7FFF_FFFF;
const FRACTION_MASK: u32 = 0x007F_FFFF;
const LEADING_BIT: u32 = 0x0080_0000;
const LOW_MASK: u32 = 0x00FF_FFFF;
const INFINITY_BITS: u32 = 0x7F80_0000;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct MulExactPush {
    pub cases: u32,
    pub row_stride: u32,
}

#[derive(Copy, Clone)]
struct Unpacked {
    significand: u32,
    exponent: i32,
}

#[inline(always)]
fn unpack(magnitude: u32) -> Unpacked {
    let field = magnitude >> 23;
    let fraction = magnitude & FRACTION_MASK;

    let mut significand = fraction | LEADING_BIT;
    let mut exponent = field as i32;
    if field == 0 {
        let shift = fraction.leading_zeros() - 8;
        significand = fraction << shift;
        exponent = 1 - shift as i32;
    }

    Unpacked {
        significand,
        exponent,
    }
}

#[derive(Copy, Clone)]
struct WideProduct {
    high: u32,
    low: u32,
}

#[inline(always)]
fn wide_product(left: u32, right: u32) -> WideProduct {
    let left_high = left >> 12;
    let left_low = left & 0xFFF;
    let right_high = right >> 12;
    let right_low = right & 0xFFF;

    let middle = left_high * right_low + left_low * right_high;
    let low_sum = left_low * right_low + ((middle & 0xFFF) << 12);
    let high = left_high * right_high + (middle >> 12) + (low_sum >> 24);
    let low = low_sum & LOW_MASK;

    WideProduct { high, low }
}

#[inline(always)]
fn normal_bits(kept: u32, rest: u32, biased: i32) -> u32 {
    let odd = kept & 1 == 1;
    let round_up = rest > LEADING_BIT || (rest == LEADING_BIT && odd);

    let mut rounded = kept;
    let mut exponent = biased;
    if round_up {
        rounded += 1;
    }

    if rounded == LOW_MASK + 1 {
        rounded = LEADING_BIT;
        exponent += 1;
    }

    if exponent < 255 {
        ((exponent as u32) << 23) | (rounded & FRACTION_MASK)
    } else {
        INFINITY_BITS
    }
}

#[inline(always)]
fn subnormal_bits(kept: u32, rest: u32, biased: i32) -> u32 {
    let shift = (1 - biased) as u32;

    let mut bits = 0u32;
    if shift < 25 {
        let dropped = kept & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        let truncated = kept >> shift;
        let odd = truncated & 1 == 1;
        let round_up = dropped > half || (dropped == half && (rest != 0 || odd));

        bits = truncated;
        if round_up {
            bits += 1;
        }
    }

    bits
}

#[inline(always)]
fn product_magnitude(left: u32, right: u32) -> u32 {
    let left_parts = unpack(left);
    let right_parts = unpack(right);
    let product = wide_product(left_parts.significand, right_parts.significand);

    let mut biased = left_parts.exponent + right_parts.exponent - 126;
    let mut kept = product.high;
    let mut rest = product.low;
    if product.high < LEADING_BIT {
        kept = (product.high << 1) | (product.low >> 23);
        rest = (product.low << 1) & LOW_MASK;
        biased -= 1;
    }

    if biased >= 1 {
        normal_bits(kept, rest, biased)
    } else {
        subnormal_bits(kept, rest, biased)
    }
}

#[inline(always)]
pub(crate) fn mul_exact(left: f32, right: f32) -> f32 {
    let left_bits = left.to_bits();
    let right_bits = right.to_bits();
    let sign = (left_bits ^ right_bits) & SIGN_BIT;
    let left_magnitude = left_bits & MAGNITUDE_MASK;
    let right_magnitude = right_bits & MAGNITUDE_MASK;

    let magnitude = if left_magnitude != 0 && right_magnitude != 0 {
        product_magnitude(left_magnitude, right_magnitude)
    } else {
        0
    };

    f32::from_bits(sign | magnitude)
}

#[spirv(compute(threads(256)))]
pub fn eedi3_mul_exact_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &MulExactPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] left: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] right: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] products: &mut [f32],
) {
    let position = linear_id_2d(gid.x, gid.y, push.row_stride);
    if position >= push.cases {
        return;
    }

    let index = position as usize;
    let left_value = unsafe { *left.index_unchecked(index) };
    let right_value = unsafe { *right.index_unchecked(index) };
    let product = mul_exact(left_value, right_value);
    unsafe {
        *products.index_unchecked_mut(index) = product;
    }
}
