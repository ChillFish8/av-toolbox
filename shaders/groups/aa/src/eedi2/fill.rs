use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::directions::touches_edge;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct FillGapsPush {
    pub width: u32,
    pub gap_rows: u32,
    pub peak: f32,
    pub neutral: f32,
    pub eight: f32,
    pub reduce_quarter: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct FillRoundPush {
    pub cases: u32,
    pub row_stride: u32,
}

#[inline(always)]
fn round_to_even(kept: u32, guard: bool, sticky: bool) -> u32 {
    let odd = kept & 1 == 1;
    if guard && (sticky || odd) { kept + 1 } else { kept }
}

#[derive(Copy, Clone)]
struct Quotient {
    mantissa: u32,
    shift: u32,
}

#[inline(always)]
fn float_quotient(magnitude: u32, length: u32) -> Quotient {
    let mut quotient = magnitude / length;
    let mut remainder = magnitude % length;
    let mut shift = 0u32;

    while quotient < 8_388_608 {
        remainder *= 2;
        quotient *= 2;

        if remainder >= length {
            remainder -= length;
            quotient += 1;
        }

        shift += 1;
    }

    remainder *= 2;
    let guard = remainder >= length;
    if guard {
        remainder -= length;
    }

    let sticky = remainder != 0;
    let mantissa = round_to_even(quotient, guard, sticky);

    Quotient { mantissa, shift }
}

#[inline(always)]
fn bit_at(high: u32, low: u32, index: u32) -> bool {
    let (word, position) = if index >= 16 {
        (high, index - 16)
    } else {
        (low, index)
    };
    (word >> position) & 1 == 1
}

#[inline(always)]
fn any_below(high: u32, low: u32, index: u32) -> bool {
    let low_bits = index.min(16);
    let high_bits = index - low_bits;
    let low_mask = (1u32 << low_bits) - 1;
    let high_mask = (1u32 << high_bits) - 1;

    low & low_mask != 0 || high & high_mask != 0
}

#[derive(Copy, Clone)]
struct Product {
    mantissa: u32,
    dropped: u32,
}

#[inline(always)]
fn float_product(step: u32, mantissa: u32) -> Product {
    let low_product = step * (mantissa & 65535);
    let high = step * (mantissa >> 16) + (low_product >> 16);
    let low = low_product & 65535;

    let bits = if high != 0 {
        48 - high.leading_zeros()
    } else {
        32 - low.leading_zeros()
    };

    let mut rounded = (high << 16) | low;
    let mut dropped = 0u32;
    if bits > 24 {
        dropped = bits - 24;
        let low_shift = dropped.min(16);
        let high_shift = dropped - low_shift;
        let high_part = (high << (16 - low_shift)) >> high_shift;
        let kept = high_part | (low >> low_shift);
        let guard = bit_at(high, low, dropped - 1);
        let sticky = any_below(high, low, dropped - 1);
        rounded = round_to_even(kept, guard, sticky);
    }

    Product {
        mantissa: rounded,
        dropped,
    }
}

#[inline(always)]
fn fill_round(difference: i32, quotient: &Quotient, step: u32) -> i32 {
    let mut result = 0i32;

    if step != 0 {
        let product = float_product(step, quotient.mantissa);
        let exponent = product.dropped as i32 - quotient.shift as i32;

        let mut nearest = 0u32;
        if exponent >= 0 {
            nearest = product.mantissa << (exponent as u32);
        } else if exponent >= -25 {
            let shift = (-exponent) as u32;
            let half = 1u32 << (shift - 1);
            nearest = (product.mantissa + half) >> shift;
        }

        result = nearest as i32;
        if difference < 0 {
            result = -(result - 1).max(0);
        }
    }

    result
}

#[inline(always)]
fn is_missing_gap(source: &[f32], edges: &[f32], width: u32, gap: u32, column: u32, peak: f32) -> bool {
    let value = unsafe { *source.index_unchecked((gap * width + column) as usize) };
    value == peak && touches_edge(edges, width, gap, column)
}

#[derive(Copy, Clone)]
struct BackingSummary {
    supported: bool,
    spread: f32,
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "EEDI2 backing row scan helper")]
fn scan_backing(
    source: &[f32],
    edges: &[f32],
    width: u32,
    row: u32,
    exists: bool,
    first: u32,
    last: u32,
    peak: f32,
) -> BackingSummary {
    let mut supported = exists;
    let mut lowest = peak;
    let mut highest = 0.0f32;
    let row_start = row * width;

    let mut column = first;
    while supported && column <= last {
        let value = unsafe { *source.index_unchecked((row_start + column) as usize) };
        let on_edge = touches_edge(edges, width, row, column);

        if value == peak || !on_edge {
            supported = false;
        } else {
            lowest = lowest.min(value);
            highest = highest.max(value);
        }
        column += 1;
    }

    let spread = if supported { highest - lowest } else { 0.0 };

    BackingSummary { supported, spread }
}

#[inline(always)]
fn fill_gaps_body(gid: UVec3, push: &FillGapsPush, source: &[f32], edges: &[f32], destination: &mut [f32]) {
    let column = gid.x;
    let gap = gid.y;
    if column >= push.width || gap >= push.gap_rows {
        return;
    }

    let row_start = gap * push.width;
    let index = (row_start + column) as usize;
    let value = unsafe { *source.index_unchecked(index) };
    let mut result = value;

    let interior = column >= 1 && column + 1 < push.width;
    if interior && value == push.peak && touches_edge(edges, push.width, gap, column) {
        let mut first = column - 1;
        while first >= 1 && is_missing_gap(source, edges, push.width, gap, first, push.peak) {
            first -= 1;
        }

        let back = unsafe { *source.index_unchecked((row_start + first) as usize) };
        if first >= 1 && back != push.peak {
            let mut last = column + 1;
            while last < push.width && is_missing_gap(source, edges, push.width, gap, last, push.peak) {
                last += 1;
            }

            if last < push.width {
                let forward = unsafe { *source.index_unchecked((row_start + last) as usize) };
                if forward != push.peak {
                    let above_exists = gap >= 1;
                    let below_exists = gap + 1 < push.gap_rows;
                    let above_row = gap.max(1) - 1;
                    let below_row = gap + 1;

                    let above = scan_backing(
                        source,
                        edges,
                        push.width,
                        above_row,
                        above_exists,
                        first,
                        last,
                        push.peak,
                    );
                    let below = scan_backing(
                        source,
                        edges,
                        push.width,
                        below_row,
                        below_exists,
                        first,
                        last,
                        push.peak,
                    );

                    let forward_reach = (forward - push.neutral).abs();
                    let back_reach = (back - push.neutral).abs();
                    let reach = forward_reach.max(back_reach);
                    let quarter_reach = (reach * 0.25).floor();
                    let threshold = quarter_reach.max(push.eight).max(above.spread).max(below.spread);
                    let shifted_reach = (reach * push.reduce_quarter).floor();
                    let lim = shifted_reach.min(6.0);
                    let length = last - first;
                    let difference = forward - back;

                    let close = difference.abs() <= threshold;
                    let short = (length - 1) as f32 <= lim;
                    let supported = above.supported || below.supported;

                    if close && (short || supported) {
                        let whole_difference = difference as i32;
                        let magnitude = difference.abs() as u32;

                        if magnitude == 0 {
                            result = back;
                        } else {
                            let quotient = float_quotient(magnitude, length);
                            let step = column - first - 1;
                            let offset = fill_round(whole_difference, &quotient, step);
                            result = back + offset as f32;
                        }
                    }
                }
            }
        }
    }

    unsafe {
        *destination.index_unchecked_mut(index) = result;
    }
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn eedi2_fill_gaps_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &FillGapsPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] source: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] edges: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] destination: &mut [f32],
) {
    fill_gaps_body(gid, push, source, edges, destination);
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds both fields' buffers"
)]
pub fn eedi2_fill_gaps_both_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &FillGapsPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] even_source: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] even_edges: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] even_destination: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] odd_source: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] odd_edges: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] odd_destination: &mut [f32],
) {
    if wg_id.z == 0 {
        fill_gaps_body(gid, push, even_source, even_edges, even_destination);
    } else {
        fill_gaps_body(gid, push, odd_source, odd_edges, odd_destination);
    }
}

#[spirv(compute(threads(256)))]
pub fn eedi2_fill_round_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &FillRoundPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] differences: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] lengths: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] steps: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] results: &mut [f32],
) {
    let position = linear_id_2d(gid.x, gid.y, push.row_stride);
    if position >= push.cases {
        return;
    }

    let index = position as usize;
    let difference = unsafe { *differences.index_unchecked(index) } as i32;
    let length = unsafe { *lengths.index_unchecked(index) } as u32;
    let step = unsafe { *steps.index_unchecked(index) } as u32;
    let mut result = 0i32;

    if difference != 0 {
        let magnitude = if difference < 0 { -difference } else { difference } as u32;
        let quotient = float_quotient(magnitude, length);
        result = fill_round(difference, &quotient, step);
    }

    unsafe {
        *results.index_unchecked_mut(index) = result as f32;
    }
}
