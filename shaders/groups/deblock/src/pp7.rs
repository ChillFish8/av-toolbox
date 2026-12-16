use av_toolbox_shader_common::border::reflect_index;
use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::rounding::rounded_product;
use crate::{load_u8, load_u16, store_u8_atomic, store_u16_atomic};

const SOFT: u32 = 1;
const MEDIUM: u32 = 2;

const TILE: u32 = 16;
const REACH: u32 = 3;
const LOADED: u32 = TILE + 2 * REACH;
const LOADED_SAMPLES: usize = (LOADED * LOADED) as usize;
const UNITS: u32 = TILE * TILE;
const LOAD_ROUNDS: u32 = (LOADED * LOADED).div_ceil(UNITS);

const WEIGHTS: [i32; 16] = [
    4096, 3276, 4096, 1638, 3276, 2621, 3276, 1310, 4096, 3276, 4096, 1638, 1638, 1310, 1638, 655,
];

const WEIGHT_BITS: i32 = 18;
const ROUNDING: i32 = 1 << (WEIGHT_BITS - 1);
const FLOAT_INPUT_SCALE: f32 = 255.0;
const FLOAT_OUTPUT_SCALE: f32 = (1.0 / (255.0 * (1u32 << 18) as f64)) as f32;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct Pp7IntegerPush {
    pub width: u32,
    pub height: u32,
    pub aligned_width: u32,
    pub aligned_height: u32,
    pub peak: i32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct Pp7FloatPush {
    pub width: u32,
    pub height: u32,
    pub aligned_width: u32,
    pub aligned_height: u32,
    pub opaque_zero: u32,
}

#[inline(always)]
fn extended(position: i32, length: u32, aligned: i32) -> u32 {
    let folded = if position >= aligned {
        2 * aligned - 1 - position
    } else {
        position
    };

    reflect_index(folded, length)
}

#[inline(always)]
fn transformed_i32(taps: [i32; 7]) -> [i32; 4] {
    let centre = taps[3] + taps[3];
    let near = taps[2] + taps[4];
    let middle = taps[1] + taps[5];
    let far = taps[0] + taps[6];
    let outer_sum = centre + far;
    let outer_difference = centre - far;
    let inner_sum = near + middle;
    let inner_difference = near - middle;

    [
        outer_sum + inner_sum,
        (outer_difference + outer_difference) + inner_difference,
        outer_sum - inner_sum,
        outer_difference - (inner_difference + inner_difference),
    ]
}

#[inline(always)]
fn transformed_f32(taps: [f32; 7]) -> [f32; 4] {
    let centre = taps[3] + taps[3];
    let near = taps[2] + taps[4];
    let middle = taps[1] + taps[5];
    let far = taps[0] + taps[6];
    let outer_sum = centre + far;
    let outer_difference = centre - far;
    let inner_sum = near + middle;
    let inner_difference = near - middle;

    [
        outer_sum + inner_sum,
        (outer_difference + outer_difference) + inner_difference,
        outer_sum - inner_sum,
        outer_difference - (inner_difference + inner_difference),
    ]
}

#[inline(always)]
fn kept_integer(value: i32, threshold: i32, mode: u32) -> i32 {
    let magnitude = value.abs();
    let mut kept = 0i32;

    if magnitude > threshold {
        kept = value;

        if mode == SOFT {
            let reduced = magnitude - threshold;
            kept = if value < 0 { -reduced } else { reduced };
        }

        if mode == MEDIUM && magnitude <= 2 * threshold {
            let scaled = 2 * (magnitude - threshold);
            kept = if value < 0 { -scaled } else { scaled };
        }
    }

    kept
}

#[inline(always)]
fn kept_float(value: f32, threshold: f32, mode: u32) -> f32 {
    let magnitude = value.abs();
    let decided = magnitude.floor();
    let mut kept = 0.0f32;

    if decided > threshold {
        kept = value;

        if mode == SOFT {
            let reduced = magnitude - threshold;
            kept = if value < 0.0 { -reduced } else { reduced };
        }

        if mode == MEDIUM && decided <= threshold + threshold {
            let excess = magnitude - threshold;
            let scaled = excess + excess;
            kept = if value < 0.0 { -scaled } else { scaled };
        }
    }

    kept
}

/// Exact 64-bit weighted sum and half-up shift by 18 using split 32-bit limbs (avoids Int64 capability).
#[inline(always)]
fn wide_sum(found: &[i32; 16], thresholds: &[i32], mode: u32) -> i32 {
    let mut sum_lo = 0u32;
    let mut sum_hi = 0i32;

    let mut place = 0usize;
    while place < 16 {
        let coefficient = if place == 0 {
            found[0]
        } else {
            let threshold = unsafe { *thresholds.index_unchecked(place) };
            kept_integer(found[place], threshold, mode)
        };
        let weight = WEIGHTS[place];
        let coeff_lo = (coefficient & 0xffff) as u32;
        let coeff_hi = coefficient >> 16;
        let prod_lo = coeff_lo * weight as u32;
        sum_lo += prod_lo & 0xffff;
        sum_hi += coeff_hi * weight + (prod_lo >> 16) as i32;
        place += 1;
    }

    let combined_hi = sum_hi + 2 + (sum_lo >> 16) as i32;
    combined_hi >> 2
}

#[inline(always)]
fn narrow_sum(found: &[i32; 16], thresholds: &[i32], mode: u32) -> i32 {
    let mut total = found[0] * WEIGHTS[0];

    let mut place = 1usize;
    while place < 16 {
        let threshold = unsafe { *thresholds.index_unchecked(place) };
        let kept = kept_integer(found[place], threshold, mode);
        total += kept * WEIGHTS[place];
        place += 1;
    }

    (total + ROUNDING) >> WEIGHT_BITS
}

#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds builtins, push constants, spec constants, buffers, and workgroup memory"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn pp7_integer(
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(push_constant)] push: &Pp7IntegerPush,
    #[spirv(spec_constant(id = 0, default = 0))] sample_kind: u32,
    #[spirv(spec_constant(id = 1, default = 0))] mode: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] thresholds: &[i32],
    #[spirv(workgroup)] tile: &mut [i32; LOADED_SAMPLES],
) {
    let left = workgroup_id.x * TILE;
    let top = workgroup_id.y * TILE;
    let unit_pos = local_id.y * TILE + local_id.x;

    let mut round = 0u32;
    while round < LOAD_ROUNDS {
        let slot = unit_pos + round * UNITS;
        if slot < LOADED * LOADED {
            let row = (top + slot / LOADED) as i32 - REACH as i32;
            let column = (left + slot % LOADED) as i32 - REACH as i32;
            let source_row = extended(row, push.height, push.aligned_height as i32);
            let source_column = extended(column, push.width, push.aligned_width as i32);
            let index = source_row * push.width + source_column;
            let value = if sample_kind == 0 {
                load_u8(input, index) as i32
            } else {
                load_u16(input, index) as i32
            };
            unsafe {
                *tile.index_unchecked_mut(slot as usize) = value;
            }
        }
        round += 1;
    }

    workgroup_memory_barrier_with_group_sync();

    let x = left + local_id.x;
    let y = top + local_id.y;

    if x < push.width && y < push.height {
        let mut down = [0i32; 28];
        let mut column = 0usize;
        while column < 7 {
            let mut taps = [0i32; 7];
            let mut row = 0usize;
            while row < 7 {
                let slot = (local_id.y + row as u32) * LOADED + local_id.x + column as u32;
                taps[row] = unsafe { *tile.index_unchecked(slot as usize) };
                row += 1;
            }

            let bands = transformed_i32(taps);
            down[column * 4] = bands[0];
            down[column * 4 + 1] = bands[1];
            down[column * 4 + 2] = bands[2];
            down[column * 4 + 3] = bands[3];
            column += 1;
        }

        let mut found = [0i32; 16];
        let mut band = 0usize;
        while band < 4 {
            let mut taps = [0i32; 7];
            let mut col = 0usize;
            while col < 7 {
                taps[col] = down[col * 4 + band];
                col += 1;
            }

            let bands = transformed_i32(taps);
            found[band * 4] = bands[0];
            found[band * 4 + 1] = bands[1];
            found[band * 4 + 2] = bands[2];
            found[band * 4 + 3] = bands[3];
            band += 1;
        }

        let rounded = if sample_kind == 0 {
            narrow_sum(&found, thresholds, mode)
        } else {
            wide_sum(&found, thresholds, mode)
        };
        let clamped = rounded.clamp(0, push.peak) as u32;
        let index = y * push.width + x;

        if sample_kind == 0 {
            store_u8_atomic(output, index, clamped);
        } else {
            store_u16_atomic(output, index, clamped);
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds builtins, push constants, spec constants, buffers, and workgroup memory"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn pp7_float(
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(push_constant)] push: &Pp7FloatPush,
    #[spirv(spec_constant(id = 0, default = 0))] mode: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] thresholds: &[i32],
    #[spirv(workgroup)] tile: &mut [f32; LOADED_SAMPLES],
) {
    let left = workgroup_id.x * TILE;
    let top = workgroup_id.y * TILE;
    let unit_pos = local_id.y * TILE + local_id.x;

    let mut round = 0u32;
    while round < LOAD_ROUNDS {
        let slot = unit_pos + round * UNITS;
        if slot < LOADED * LOADED {
            let row = (top + slot / LOADED) as i32 - REACH as i32;
            let column = (left + slot % LOADED) as i32 - REACH as i32;
            let source_row = extended(row, push.height, push.aligned_height as i32);
            let source_column = extended(column, push.width, push.aligned_width as i32);
            let index = source_row * push.width + source_column;
            let value = unsafe { *input.index_unchecked(index as usize) } * FLOAT_INPUT_SCALE;
            unsafe {
                *tile.index_unchecked_mut(slot as usize) = value;
            }
        }
        round += 1;
    }

    workgroup_memory_barrier_with_group_sync();

    let x = left + local_id.x;
    let y = top + local_id.y;

    if x < push.width && y < push.height {
        let mut down = [0.0f32; 28];
        let mut column = 0usize;
        while column < 7 {
            let mut taps = [0.0f32; 7];
            let mut row = 0usize;
            while row < 7 {
                let slot = (local_id.y + row as u32) * LOADED + local_id.x + column as u32;
                taps[row] = unsafe { *tile.index_unchecked(slot as usize) };
                row += 1;
            }

            let bands = transformed_f32(taps);
            down[column * 4] = bands[0];
            down[column * 4 + 1] = bands[1];
            down[column * 4 + 2] = bands[2];
            down[column * 4 + 3] = bands[3];
            column += 1;
        }

        let mut found = [0.0f32; 16];
        let mut band = 0usize;
        while band < 4 {
            let mut taps = [0.0f32; 7];
            let mut col = 0usize;
            while col < 7 {
                taps[col] = down[col * 4 + band];
                col += 1;
            }

            let bands = transformed_f32(taps);
            found[band * 4] = bands[0];
            found[band * 4 + 1] = bands[1];
            found[band * 4 + 2] = bands[2];
            found[band * 4 + 3] = bands[3];
            band += 1;
        }

        let mut total = rounded_product(found[0], WEIGHTS[0] as f32, push.opaque_zero);
        let mut place = 1usize;
        while place < 16 {
            let threshold = unsafe { *thresholds.index_unchecked(place) } as f32;
            let kept = kept_float(found[place], threshold, mode);
            total += rounded_product(kept, WEIGHTS[place] as f32, push.opaque_zero);
            place += 1;
        }

        let index = (y * push.width + x) as usize;
        unsafe {
            *output.index_unchecked_mut(index) = total * FLOAT_OUTPUT_SCALE;
        }
    }
}
