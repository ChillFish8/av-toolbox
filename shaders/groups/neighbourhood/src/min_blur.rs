use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::median::{median_of_9, median_of_25_from_tile};
use crate::{PlanePush, load_tile};

const R1_DIM: u32 = 18;
const R1_STRIDE: u32 = 19;
const R1_LEN: usize = (R1_DIM * R1_STRIDE) as usize;

const R2_DIM: u32 = 20;
const R2_STRIDE: u32 = 21;
const R2_IN_LEN: usize = (R2_DIM * R2_STRIDE) as usize;
const R2_HORIZ_STRIDE: u32 = 17;
const R2_HORIZ_LEN: usize = (R2_DIM * R2_HORIZ_STRIDE) as usize;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct LinearPush {
    pub samples: u32,
    pub row_stride: u32,
}

#[inline(always)]
fn pick_min_blur(source: f32, smoothed: f32, middle: f32) -> f32 {
    let toward_blur = source - smoothed;
    let toward_median = source - middle;
    let blur_distance = toward_blur.abs();
    let median_distance = toward_median.abs();

    if toward_blur * toward_median < 0.0 {
        source
    } else if blur_distance < median_distance {
        smoothed
    } else {
        middle
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn median_of_three(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] first: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] second: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] third: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
    #[spirv(push_constant)] push: &LinearPush,
) {
    let position = linear_id_2d(gid.x, gid.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let index = position as usize;
    let source = unsafe { *first.index_unchecked(index) };
    let smoothed = unsafe { *second.index_unchecked(index) };
    let middle = unsafe { *third.index_unchecked(index) };
    let picked = pick_min_blur(source, smoothed, middle);

    unsafe {
        *output.index_unchecked_mut(index) = picked;
    }
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn min_blur_r1(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(workgroup)] tile: &mut [f32; R1_LEN],
    #[spirv(push_constant)] push: &PlanePush,
) {
    load_tile::<1, R1_DIM, R1_STRIDE, R1_LEN>(input, tile, wg_id, lid, push.width, push.height, 0);
    workgroup_memory_barrier_with_group_sync();

    let gx = wg_id.x * 16 + lid.x;
    let gy = wg_id.y * 16 + lid.y;
    if gx >= push.width || gy >= push.height {
        return;
    }

    let row0 = (lid.y * R1_STRIDE + lid.x) as usize;
    let row1 = ((lid.y + 1) * R1_STRIDE + lid.x) as usize;
    let row2 = ((lid.y + 2) * R1_STRIDE + lid.x) as usize;

    let v0 = unsafe { *tile.index_unchecked(row0) };
    let v1 = unsafe { *tile.index_unchecked(row0 + 1) };
    let v2 = unsafe { *tile.index_unchecked(row0 + 2) };
    let v3 = unsafe { *tile.index_unchecked(row1) };
    let v4 = unsafe { *tile.index_unchecked(row1 + 1) };
    let v5 = unsafe { *tile.index_unchecked(row1 + 2) };
    let v6 = unsafe { *tile.index_unchecked(row2) };
    let v7 = unsafe { *tile.index_unchecked(row2 + 1) };
    let v8 = unsafe { *tile.index_unchecked(row2 + 2) };

    let sum_top = v0 + 2.0 * v1 + v2;
    let sum_mid = v3 + 2.0 * v4 + v5;
    let sum_bot = v6 + 2.0 * v7 + v8;
    let blurred = (sum_top + 2.0 * sum_mid + sum_bot) * 0.0625;
    let middle = median_of_9(v0, v1, v2, v3, v4, v5, v6, v7, v8);
    let picked = pick_min_blur(v4, blurred, middle);

    let out_index = (gy * push.width + gx) as usize;
    unsafe {
        *output.index_unchecked_mut(out_index) = picked;
    }
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn min_blur_r2(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(workgroup)] shared_in: &mut [f32; R2_IN_LEN],
    #[spirv(workgroup)] shared_h: &mut [f32; R2_HORIZ_LEN],
    #[spirv(push_constant)] push: &PlanePush,
) {
    load_tile::<2, R2_DIM, R2_STRIDE, R2_IN_LEN>(input, shared_in, wg_id, lid, push.width, push.height, 0);
    workgroup_memory_barrier_with_group_sync();

    let flat_id = lid.y * 16 + lid.x;
    let mut item = flat_id;
    while item < R2_DIM * 16 {
        let row = item / 16;
        let col = item % 16;
        let base = (row * R2_STRIDE + col) as usize;
        let s0 = unsafe { *shared_in.index_unchecked(base) };
        let s1 = unsafe { *shared_in.index_unchecked(base + 1) };
        let s2 = unsafe { *shared_in.index_unchecked(base + 2) };
        let s3 = unsafe { *shared_in.index_unchecked(base + 3) };
        let s4 = unsafe { *shared_in.index_unchecked(base + 4) };
        let horiz = (s0 + 3.0 * s1 + 4.0 * s2 + 3.0 * s3 + s4) * (1.0 / 12.0);
        let horiz_index = (row * R2_HORIZ_STRIDE + col) as usize;
        unsafe {
            *shared_h.index_unchecked_mut(horiz_index) = horiz;
        }
        item += 256;
    }
    workgroup_memory_barrier_with_group_sync();

    let gx = wg_id.x * 16 + lid.x;
    let gy = wg_id.y * 16 + lid.y;
    if gx >= push.width || gy >= push.height {
        return;
    }

    let h0 = unsafe { *shared_h.index_unchecked((lid.y * R2_HORIZ_STRIDE + lid.x) as usize) };
    let h1 = unsafe { *shared_h.index_unchecked(((lid.y + 1) * R2_HORIZ_STRIDE + lid.x) as usize) };
    let h2 = unsafe { *shared_h.index_unchecked(((lid.y + 2) * R2_HORIZ_STRIDE + lid.x) as usize) };
    let h3 = unsafe { *shared_h.index_unchecked(((lid.y + 3) * R2_HORIZ_STRIDE + lid.x) as usize) };
    let h4 = unsafe { *shared_h.index_unchecked(((lid.y + 4) * R2_HORIZ_STRIDE + lid.x) as usize) };
    let blurred = (h0 + 3.0 * h1 + 4.0 * h2 + 3.0 * h3 + h4) * (1.0 / 12.0);

    let source_index = ((lid.y + 2) * R2_STRIDE + (lid.x + 2)) as usize;
    let source = unsafe { *shared_in.index_unchecked(source_index) };
    let middle = median_of_25_from_tile(shared_in, lid.x, lid.y);
    let picked = pick_min_blur(source, blurred, middle);

    let out_index = (gy * push.width + gx) as usize;
    unsafe {
        *output.index_unchecked_mut(out_index) = picked;
    }
}
