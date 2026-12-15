#![no_std]

pub mod chain;
pub mod compensate;
pub mod confidence;
pub mod mask;
pub mod normalise;
pub mod pyramid;
pub mod scene;
pub mod search;
pub mod subpel;

use spirv_std::arch::IndexUnchecked;
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;

#[inline(always)]
pub(crate) fn clamp_i32(value: i32, limit: i32) -> i32 {
    if value < 0 {
        0
    } else if value >= limit {
        limit - 1
    } else {
        value
    }
}

#[inline(always)]
pub(crate) fn half_pel_sample(plane: &[f32], x2: i32, y2: i32, width: u32, height: u32) -> f32 {
    let odd_x = x2 & 1;
    let odd_y = y2 & 1;
    let whole_x = (x2 - odd_x) / 2;
    let whole_y = (y2 - odd_y) / 2;

    let left = clamp_i32(whole_x, width as i32);
    let top = clamp_i32(whole_y, height as i32);
    let right = clamp_i32(whole_x + odd_x, width as i32);
    let bottom = clamp_i32(whole_y + odd_y, height as i32);

    let top_left = unsafe { *plane.index_unchecked((top * width as i32 + left) as usize) };
    let top_right = unsafe { *plane.index_unchecked((top * width as i32 + right) as usize) };
    let bottom_left = unsafe { *plane.index_unchecked((bottom * width as i32 + left) as usize) };
    let bottom_right = unsafe { *plane.index_unchecked((bottom * width as i32 + right) as usize) };

    if odd_x == 1 && odd_y == 0 {
        (top_left + top_right) * 0.5
    } else if odd_x == 0 && odd_y == 1 {
        (top_left + bottom_left) * 0.5
    } else if odd_x == 1 && odd_y == 1 {
        (top_left + top_right + bottom_left + bottom_right) * 0.25
    } else {
        top_left
    }
}

#[inline(always)]
pub(crate) fn window_weight(position: u32, length: u32, overlap: u32, first: bool, last: bool) -> f32 {
    let mut weight = 1.0f32;

    if overlap > 0 {
        if !first && position < overlap {
            let phase = (position as f32 + 0.5) / overlap as f32;
            weight *= 0.5 - 0.5 * (core::f32::consts::PI * phase).cos();
        }

        if !last && position >= length - overlap {
            let from_end = length - 1 - position;
            let phase = (from_end as f32 + 0.5) / overlap as f32;
            weight *= 0.5 - 0.5 * (core::f32::consts::PI * phase).cos();
        }
    }

    weight
}

#[inline(always)]
pub(crate) fn upper_block(position: u32, step: u32, count: u32, shift: u32) -> u32 {
    ((((position + 1) << shift) - 1) / step).min(count - 1)
}

#[inline(always)]
pub(crate) fn half_pel_component(vector: i32, shift: u32, pel: u32) -> i32 {
    let half_units = (2 / pel) as i32;
    (vector >> shift) * half_units
}

#[expect(
    clippy::too_many_arguments,
    reason = "block window helper takes explicit grid and shift parameters"
)]
#[inline(always)]
pub(crate) fn block_window(
    x: u32,
    y: u32,
    block_x: u32,
    block_y: u32,
    blksize: u32,
    step: u32,
    across: u32,
    down: u32,
    shift_x: u32,
    shift_y: u32,
) -> f32 {
    let overlap = blksize - step;
    let length_x = blksize >> shift_x;
    let length_y = blksize >> shift_y;
    let overlap_x = overlap >> shift_x;
    let overlap_y = overlap >> shift_y;

    let start_x = (block_x * step) >> shift_x;
    let start_y = (block_y * step) >> shift_y;

    let covered_x = x >= start_x && x < start_x + length_x;
    let covered_y = y >= start_y && y < start_y + length_y;
    if !covered_x || !covered_y {
        return 0.0;
    }

    let weight_x = window_weight(
        x - start_x,
        length_x,
        overlap_x,
        block_x == 0,
        block_x == across - 1,
    );
    let weight_y = window_weight(
        y - start_y,
        length_y,
        overlap_y,
        block_y == 0,
        block_y == down - 1,
    );

    weight_x * weight_y
}
