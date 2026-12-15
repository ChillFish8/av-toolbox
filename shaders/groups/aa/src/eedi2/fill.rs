use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::directions::touches_edge;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct FillGapsPush {
    pub gap_rows: u32,
    pub row_stride: u32,
    pub width: u32,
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

#[derive(Copy, Clone)]
struct Backing {
    row: u32,
    width: u32,
    exists: bool,
    peak: f32,
    supported: bool,
    lowest: f32,
    highest: f32,
}

impl Backing {
    #[inline(always)]
    fn new(row: u32, width: u32, exists: bool, peak: f32) -> Self {
        Self {
            row,
            width,
            exists,
            peak,
            supported: false,
            lowest: peak,
            highest: 0.0,
        }
    }

    #[inline(always)]
    fn start(&mut self, source: &[f32], edges: &[f32], column: u32) {
        self.supported = self.exists;
        self.lowest = self.peak;
        self.highest = 0.0;
        self.take(source, edges, column);
    }

    #[inline(always)]
    fn take(&mut self, source: &[f32], edges: &[f32], column: u32) {
        if self.supported {
            let value = unsafe { *source.index_unchecked((self.row * self.width + column) as usize) };
            let on_edge = touches_edge(edges, self.width, self.row, column);

            if value == self.peak || !on_edge {
                self.supported = false;
            }

            self.lowest = self.lowest.min(value);
            self.highest = self.highest.max(value);
        }
    }

    #[inline(always)]
    fn spread(&self) -> f32 {
        if self.supported {
            self.highest - self.lowest
        } else {
            0.0
        }
    }
}

#[derive(Copy, Clone)]
struct Run {
    first: u32,
    last: u32,
    back: f32,
    forward: f32,
}

#[derive(Copy, Clone)]
struct FillScale {
    peak: f32,
    neutral: f32,
    eight: f32,
    reduce_quarter: f32,
}

#[inline(always)]
fn fill_run(
    destination: &mut [f32],
    row_start: u32,
    run: &Run,
    above: &Backing,
    below: &Backing,
    scale: &FillScale,
) {
    let back_found = run.first >= 1 && run.back != scale.peak;
    let forward_found = run.forward != scale.peak;

    if back_found && forward_found {
        let forward_reach = (run.forward - scale.neutral).abs();
        let back_reach = (run.back - scale.neutral).abs();
        let reach = forward_reach.max(back_reach);
        let quarter_reach = (reach * 0.25).floor();
        let threshold = quarter_reach
            .max(scale.eight)
            .max(above.spread())
            .max(below.spread());
        let shifted_reach = (reach * scale.reduce_quarter).floor();
        let lim = shifted_reach.min(6.0);
        let length = run.last - run.first;
        let difference = run.forward - run.back;

        let close = difference.abs() <= threshold;
        let short = (length - 1) as f32 <= lim;
        let supported = above.supported || below.supported;

        if close && (short || supported) {
            let whole_difference = difference as i32;
            let magnitude = difference.abs() as u32;

            if magnitude == 0 {
                let mut column = run.first + 1;
                while column < run.last {
                    unsafe {
                        *destination.index_unchecked_mut((row_start + column) as usize) = run.back;
                    }
                    column += 1;
                }
            } else {
                let quotient = float_quotient(magnitude, length);
                let mut column = run.first + 1;
                while column < run.last {
                    let step = column - run.first - 1;
                    let offset = fill_round(whole_difference, &quotient, step);
                    unsafe {
                        *destination.index_unchecked_mut((row_start + column) as usize) =
                            run.back + offset as f32;
                    }
                    column += 1;
                }
            }
        }
    }
}

#[spirv(compute(threads(1)))]
pub fn eedi2_fill_gaps_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &FillGapsPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] source: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] edges: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] destination: &mut [f32],
) {
    let gap = linear_id_2d(gid.x, gid.y, push.row_stride);
    if gap >= push.gap_rows {
        return;
    }

    let scale = FillScale {
        peak: push.peak,
        neutral: push.neutral,
        eight: push.eight,
        reduce_quarter: push.reduce_quarter,
    };
    let row_start = gap * push.width;
    let above_exists = gap >= 1;
    let below_exists = gap + 1 < push.gap_rows;
    let above_row = gap.max(1) - 1;
    let below_row = gap + 1;

    let mut above = Backing::new(above_row, push.width, above_exists, push.peak);
    let mut below = Backing::new(below_row, push.width, below_exists, push.peak);
    let mut in_run = false;
    let mut first = 0u32;
    let mut back = push.peak;
    let mut previous = push.peak;

    let mut column = 0u32;
    while column < push.width {
        let index = (row_start + column) as usize;
        let value = unsafe { *source.index_unchecked(index) };
        unsafe {
            *destination.index_unchecked_mut(index) = value;
        }

        let on_edge = touches_edge(edges, push.width, gap, column);
        let missing = value == push.peak && on_edge;
        let can_start = column >= 1 && column + 1 < push.width;

        if in_run {
            above.take(source, edges, column);
            below.take(source, edges, column);

            if !missing {
                let run = Run {
                    first,
                    last: column,
                    back,
                    forward: value,
                };
                fill_run(destination, row_start, &run, &above, &below, &scale);
                in_run = false;
            }
        } else if missing && can_start {
            in_run = true;
            first = column - 1;
            back = previous;
            above.start(source, edges, first);
            above.take(source, edges, column);
            below.start(source, edges, first);
            below.take(source, edges, column);
        }

        previous = value;
        column += 1;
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
