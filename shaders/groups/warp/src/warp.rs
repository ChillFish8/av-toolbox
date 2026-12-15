use av_toolbox_shader_common::coords::linear_id_2d;
use av_toolbox_shader_common::packed::{pack_u8x4, pack_u16x2, unpack_u8, unpack_u16};
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::average;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct EdgeMaskPush {
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    pub row_stride: u32,
    pub peak: i32,
    pub thresh: i32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct WarpPush {
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    pub row_stride: u32,
    pub extra_bits: i32,
    pub depth: i32,
    pub peak: i32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct CopyPush {
    pub samples: u32,
    pub row_stride: u32,
}

#[inline(always)]
fn load_sample(input: &[u32], index: u32, element: u32) -> i32 {
    if element == 0 {
        let word = unsafe { *input.index_unchecked((index >> 2) as usize) };
        unpack_u8(word, index & 3) as i32
    } else {
        let word = unsafe { *input.index_unchecked((index >> 1) as usize) };
        unpack_u16(word, index & 1) as i32
    }
}

#[inline(always)]
fn sample_at(input: &[u32], width: u32, column: i32, row: i32, element: u32) -> i32 {
    let index = row as u32 * width + column as u32;
    load_sample(input, index, element)
}

#[inline(always)]
fn mask_at(mask: &[u32], width: u32, column: i32, row: i32) -> i32 {
    let index = (row as u32 * width + column as u32) as usize;
    unsafe { *mask.index_unchecked(index) as i32 }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn edge_mask(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &EdgeMaskPush,
    #[spirv(spec_constant(id = 0, default = 0))] element: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] mask: &mut [u32],
) {
    let position = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    if push.width < 3 || push.height < 3 {
        unsafe {
            *mask.index_unchecked_mut(position as usize) = 0;
        }
        return;
    }

    let width = push.width;
    let column_position = (position % width) as i32;
    let row_position = (position / width) as i32;
    let last_inner_column = width as i32 - 2;
    let last_inner_row = push.height as i32 - 2;
    let x = column_position.clamp(1, last_inner_column);
    let y = row_position.clamp(1, last_inner_row);

    let top_left = sample_at(input, width, x - 1, y - 1, element);
    let top = sample_at(input, width, x, y - 1, element);
    let top_right = sample_at(input, width, x + 1, y - 1, element);
    let left = sample_at(input, width, x - 1, y, element);
    let right = sample_at(input, width, x + 1, y, element);
    let bottom_left = sample_at(input, width, x - 1, y + 1, element);
    let bottom = sample_at(input, width, x, y + 1, element);
    let bottom_right = sample_at(input, width, x + 1, y + 1, element);

    let top_corners = average(top_left, top_right);
    let bottom_corners = average(bottom_left, bottom_right);
    let left_corners = average(bottom_left, top_left);
    let right_corners = average(bottom_right, top_right);
    let above = average(top, top_corners);
    let below = average(bottom, bottom_corners);
    let before = average(left, left_corners);
    let after = average(right, right_corners);

    let vertical = (above - below).abs();
    let horizontal = (before - after).abs();
    let strongest = horizontal.max(vertical);
    let summed = (vertical + horizontal).min(push.peak);
    let boosted = (summed + strongest).min(push.peak);
    let doubled = (boosted * 2).min(push.peak);
    let tripled = (doubled + boosted).min(push.peak);
    let edge = (tripled * 2).min(push.peak);
    let capped = edge.min(push.thresh);

    unsafe {
        *mask.index_unchecked_mut(position as usize) = capped as u32;
    }
}

#[inline(always)]
fn warp_sample(input: &[u32], mask: &[u32], position: u32, push: &WarpPush, element: u32) -> u32 {
    if position >= push.samples {
        return 0;
    }

    let width = push.width;
    let x = (position % width) as i32;
    let y = (position / width) as i32;
    let last_column = width as i32 - 1;
    let last_row = push.height as i32 - 1;

    let row_above = (y - 1).max(0);
    let row_below = (y + 1).min(last_row);
    let column_before = (x - 1).max(0);
    let column_after = (x + 1).min(last_column);
    let above = mask_at(mask, width, x, row_above);
    let below = mask_at(mask, width, x, row_below);
    let before = mask_at(mask, width, column_before, y);
    let after = mask_at(mask, width, column_after, y);

    let scaled_depth = push.depth << 8;
    let horizontal_shifted = (before - after) >> push.extra_bits;
    let vertical_shifted = (above - below) >> push.extra_bits;
    let horizontal_fixed = ((horizontal_shifted << 7) * scaled_depth) >> 16;
    let vertical_fixed = ((vertical_shifted << 7) * scaled_depth) >> 16;

    let lowest = -y * 128;
    let highest = (push.height as i32 - y) * 128 - 129;
    let vertical_raised = vertical_fixed.max(lowest);
    let vertical_limited = vertical_raised.min(highest);

    let fraction_across = horizontal_fixed & 127;
    let fraction_down = vertical_limited & 127;
    let column_unclamped = x + (horizontal_fixed >> 7);
    let row_unclamped = y + (vertical_limited >> 7);

    let weight_across = if column_unclamped >= last_column || column_unclamped < 0 {
        0
    } else {
        fraction_across
    };

    let column = column_unclamped.clamp(0, last_column);
    let next_column = (column + 1).min(last_column);
    let row = row_unclamped.clamp(0, last_row);
    let next_row = (row_unclamped + 1).clamp(0, last_row);

    let top_left = sample_at(input, width, column, row, element);
    let top_right = sample_at(input, width, next_column, row, element);
    let bottom_left = sample_at(input, width, column, next_row, element);
    let bottom_right = sample_at(input, width, next_column, next_row, element);

    let top_mix = (top_left * (128 - weight_across) + top_right * weight_across + 64) >> 7;
    let bottom_mix = (bottom_left * (128 - weight_across) + bottom_right * weight_across + 64) >> 7;
    let blended = (top_mix * (128 - fraction_down) + bottom_mix * fraction_down + 64) >> 7;

    blended.clamp(0, push.peak) as u32
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn warp_plane(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &WarpPush,
    #[spirv(spec_constant(id = 0, default = 0))] element: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] mask: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [u32],
) {
    let word_index = linear_id_2d(global_id.x, global_id.y, push.row_stride);

    if element == 0 {
        let base = word_index * 4;
        if base >= push.samples {
            return;
        }

        let first = warp_sample(input, mask, base, push, 0);
        let second = warp_sample(input, mask, base + 1, push, 0);
        let third = warp_sample(input, mask, base + 2, push, 0);
        let fourth = warp_sample(input, mask, base + 3, push, 0);
        let packed = pack_u8x4(first, second, third, fourth);
        unsafe {
            *output.index_unchecked_mut(word_index as usize) = packed;
        }
    } else {
        let base = word_index * 2;
        if base >= push.samples {
            return;
        }

        let low = warp_sample(input, mask, base, push, 1);
        let high = warp_sample(input, mask, base + 1, push, 1);
        let packed = pack_u16x2(low, high);
        unsafe {
            *output.index_unchecked_mut(word_index as usize) = packed;
        }
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn copy_u32(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &CopyPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [u32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let value = unsafe { *input.index_unchecked(index as usize) };
    unsafe {
        *output.index_unchecked_mut(index as usize) = value;
    }
}
