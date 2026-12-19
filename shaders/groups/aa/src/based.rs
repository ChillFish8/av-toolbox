use av_toolbox_shader_common::border::{clamp_index, mirror_index};
use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::transpose::{TILE, TILE_LEN, TILE_ROWS, TILE_STRIDE, write_turned_tile};

#[repr(C)]
#[derive(Copy, Clone)]
pub struct BinarizePrewittPush {
    pub samples: u32,
    pub row_stride: u32,
    pub width: u32,
    pub height: u32,
    pub threshold: u32,
    pub peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct DoubleMclipPush {
    pub samples: u32,
    pub row_stride: u32,
    pub width: u32,
    pub height: u32,
    pub mask_peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct PscaleBlendPush {
    pub samples: u32,
    pub row_stride: u32,
    pub keep: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ScatterEvenRowsPush {
    pub samples: u32,
    pub row_stride: u32,
    pub width: u32,
}

#[inline(always)]
fn tap(input: &[f32], width: u32, height: u32, column: i32, row: i32) -> f32 {
    let x = mirror_index(column, width);
    let y = mirror_index(row, height);
    let index = (y * width + x) as usize;
    unsafe { *input.index_unchecked(index) }
}

#[inline(always)]
fn prewitt_across(
    top_left: f32,
    left: f32,
    bottom_left: f32,
    top_right: f32,
    right: f32,
    bottom_right: f32,
) -> f32 {
    top_right + right + bottom_right - top_left - left - bottom_left
}

#[inline(always)]
fn prewitt_down(
    top_left: f32,
    top: f32,
    top_right: f32,
    bottom_left: f32,
    bottom: f32,
    bottom_right: f32,
) -> f32 {
    bottom_left + bottom + bottom_right - top_left - top - top_right
}

#[spirv(compute(threads(256)))]
pub fn binarize_prewitt_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &BinarizePrewittPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    let position = linear_id_2d(gid.x, gid.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let x = (position % push.width) as i32;
    let y = (position / push.width) as i32;

    let top_left = tap(input, push.width, push.height, x - 1, y - 1);
    let top = tap(input, push.width, push.height, x, y - 1);
    let top_right = tap(input, push.width, push.height, x + 1, y - 1);
    let left = tap(input, push.width, push.height, x - 1, y);
    let right = tap(input, push.width, push.height, x + 1, y);
    let bottom_left = tap(input, push.width, push.height, x - 1, y + 1);
    let bottom = tap(input, push.width, push.height, x, y + 1);
    let bottom_right = tap(input, push.width, push.height, x + 1, y + 1);

    let across = prewitt_across(top_left, left, bottom_left, top_right, right, bottom_right);
    let down = prewitt_down(top_left, top, top_right, bottom_left, bottom, bottom_right);
    let gx = (across as i32).abs();
    let gy = (down as i32).abs();

    let mut set = gx >= 65536 || gy >= 65536;
    let gx_capped = (gx as u32).min(65535);
    let gy_capped = (gy as u32).min(65535);
    let gx_squared = gx_capped * gx_capped;
    let gy_squared = gy_capped * gy_capped;
    let sum = gx_squared.wrapping_add(gy_squared);
    if sum < gx_squared || sum >= push.threshold {
        set = true;
    }

    let value = if set { push.peak } else { 0.0 };
    unsafe {
        *output.index_unchecked_mut(position as usize) = value;
    }
}

#[inline(always)]
fn tap_start(doubled: u32) -> i32 {
    let half = doubled / 2;
    let odd = doubled % 2;

    (half + odd) as i32 - 1
}

#[inline(always)]
fn first_weight(doubled: u32) -> f32 {
    if doubled.is_multiple_of(2) { 0.25 } else { 0.75 }
}

#[inline(always)]
fn doubled_clip(mask: &[f32], column: u32, row: u32, width: u32, height: u32, mask_peak: f32) -> f32 {
    let column_start = tap_start(column);
    let row_start = tap_start(row);
    let left = clamp_index(column_start, width);
    let right = clamp_index(column_start + 1, width);
    let top = clamp_index(row_start, height);
    let bottom = clamp_index(row_start + 1, height);
    let left_weight = first_weight(column);
    let right_weight = 1.0 - left_weight;
    let top_weight = first_weight(row);
    let bottom_weight = 1.0 - top_weight;

    let top_left = unsafe { *mask.index_unchecked((top * width + left) as usize) };
    let top_right = unsafe { *mask.index_unchecked((top * width + right) as usize) };
    let bottom_left = unsafe { *mask.index_unchecked((bottom * width + left) as usize) };
    let bottom_right = unsafe { *mask.index_unchecked((bottom * width + right) as usize) };
    let upper = left_weight * top_left + right_weight * top_right;
    let lower = left_weight * bottom_left + right_weight * bottom_right;
    let value = top_weight * upper + bottom_weight * lower;

    if 510.0 * value > mask_peak { 255.0 } else { 0.0 }
}

#[spirv(compute(threads(256)))]
pub fn double_mclip_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &DoubleMclipPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] mask: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    let position = linear_id_2d(gid.x, gid.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let out_width = push.width * 2;
    let column = position % out_width;
    let row = position / out_width;
    let clipped = doubled_clip(mask, column, row, push.width, push.height, push.mask_peak);
    unsafe {
        *output.index_unchecked_mut(position as usize) = clipped;
    }
}

#[spirv(compute(threads(32, 8)))]
pub fn double_mclip_turned_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &DoubleMclipPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] mask: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] turned: &mut [f32],
    #[spirv(workgroup)] tile: &mut [f32; TILE_LEN],
) {
    let out_width = push.width * 2;
    let out_height = push.height * 2;
    let first_column = wg_id.x * TILE;
    let first_row = wg_id.y * TILE;
    let column = first_column + lid.x;

    let mut step = 0u32;
    while step < TILE / TILE_ROWS {
        let local_row = lid.y + step * TILE_ROWS;
        let row = first_row + local_row;
        if column < out_width && row < out_height {
            let clipped = doubled_clip(mask, column, row, push.width, push.height, push.mask_peak);
            let output_index = (row * out_width + column) as usize;
            let tile_index = (local_row * TILE_STRIDE + lid.x) as usize;
            unsafe {
                *output.index_unchecked_mut(output_index) = clipped;
                *tile.index_unchecked_mut(tile_index) = clipped;
            }
        }
        step += 1;
    }

    workgroup_memory_barrier_with_group_sync();

    write_turned_tile(tile, turned, lid, first_column, first_row, out_width, out_height);
}

#[spirv(compute(threads(256)))]
pub fn pscale_blend_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &PscaleBlendPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] aa: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] luma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] down: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
) {
    let position = linear_id_2d(gid.x, gid.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let index = position as usize;
    let aa_sample = unsafe { *aa.index_unchecked(index) };
    let luma_sample = unsafe { *luma.index_unchecked(index) };
    let down_sample = unsafe { *down.index_unchecked(index) };
    let difference = luma_sample - down_sample;
    let kept = push.keep * difference;
    unsafe {
        *output.index_unchecked_mut(index) = aa_sample + kept;
    }
}

#[spirv(compute(threads(256)))]
pub fn scatter_even_rows_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &ScatterEvenRowsPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    let position = linear_id_2d(gid.x, gid.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let row = position / push.width;
    let column = position % push.width;
    let value = if row.is_multiple_of(2) {
        let source_row = row / 2;
        let source_index = (source_row * push.width + column) as usize;
        unsafe { *input.index_unchecked(source_index) }
    } else {
        0.0
    };

    unsafe {
        *output.index_unchecked_mut(position as usize) = value;
    }
}
