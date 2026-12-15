#![no_std]

use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct CopyPush {
    pub samples: u32,
    pub row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct DegrainInitPush {
    pub width: u32,
    pub samples: u32,
    pub row_stride: u32,
    pub blksize: u32,
    pub step: u32,
    pub across: u32,
    pub down: u32,
    pub shift_x: u32,
    pub shift_y: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct DegrainAccumulatePush {
    pub flag_index: u32,
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    pub row_stride: u32,
    pub blksize: u32,
    pub step: u32,
    pub across: u32,
    pub down: u32,
    pub pel: u32,
    pub shift_x: u32,
    pub shift_y: u32,
    pub threshold: f32,
}

#[inline(always)]
fn clamp_i32(value: i32, limit: i32) -> i32 {
    if value < 0 {
        0
    } else if value >= limit {
        limit - 1
    } else {
        value
    }
}

#[inline(always)]
fn half_pel_sample(plane: &[f32], x2: i32, y2: i32, width: u32, height: u32) -> f32 {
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
fn window_weight(position: u32, length: u32, overlap: u32, first: bool, last: bool) -> f32 {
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
fn upper_block(position: u32, step: u32, count: u32, shift: u32) -> u32 {
    ((((position + 1) << shift) - 1) / step).min(count - 1)
}

#[inline(always)]
fn half_pel_component(vector: i32, shift: u32, pel: u32) -> i32 {
    let half_units = (2 / pel) as i32;
    (vector >> shift) * half_units
}

#[expect(
    clippy::too_many_arguments,
    reason = "block window helper takes explicit grid and shift parameters"
)]
#[inline(always)]
fn block_window(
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

#[inline(always)]
fn degrain_weight(sad: f32, threshold: f32) -> f32 {
    if sad >= threshold {
        return 0.0;
    }

    let threshold_squared = threshold * threshold;
    let sad_squared = sad * sad;
    256.0 * (threshold_squared - sad_squared) / (threshold_squared + sad_squared)
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn degrain_copy(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &CopyPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let sample = unsafe { *input.index_unchecked(index as usize) };
    unsafe {
        *output.index_unchecked_mut(index as usize) = sample;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn degrain_init(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &DegrainInitPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] centre: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] value_sum: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] weight_sum: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let x = index % push.width;
    let y = index / push.width;
    let upper_x = upper_block(x, push.step, push.across, push.shift_x);
    let upper_y = upper_block(y, push.step, push.down, push.shift_y);
    let centre_value = unsafe { *centre.index_unchecked(index as usize) };

    let mut total_weight = 0.0f32;
    let mut total_value = 0.0f32;
    let mut back_y = 0u32;
    while back_y < 2 {
        let mut back_x = 0u32;
        while back_x < 2 {
            if upper_x >= back_x && upper_y >= back_y {
                let block_x = upper_x - back_x;
                let block_y = upper_y - back_y;
                let window = block_window(
                    x,
                    y,
                    block_x,
                    block_y,
                    push.blksize,
                    push.step,
                    push.across,
                    push.down,
                    push.shift_x,
                    push.shift_y,
                );
                if window > 0.0 {
                    let centre_weight = 256.0 * window;
                    total_weight += centre_weight;
                    total_value += centre_weight * centre_value;
                }
            }
            back_x += 1;
        }
        back_y += 1;
    }

    unsafe {
        *value_sum.index_unchecked_mut(index as usize) = total_value;
        *weight_sum.index_unchecked_mut(index as usize) = total_weight;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds each storage buffer explicitly"
)]
#[spirv(compute(threads(256, 1, 1)))]
pub fn degrain_accumulate(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &DegrainAccumulatePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] neighbour: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] vectors: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] sads: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] flags: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] value_sum: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] weight_sum: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let flagged = unsafe { *flags.index_unchecked(push.flag_index as usize) };
    if flagged != 0 {
        return;
    }

    let x = index % push.width;
    let y = index / push.width;
    let upper_x = upper_block(x, push.step, push.across, push.shift_x);
    let upper_y = upper_block(y, push.step, push.down, push.shift_y);

    let mut total_value = unsafe { *value_sum.index_unchecked(index as usize) };
    let mut total_weight = unsafe { *weight_sum.index_unchecked(index as usize) };
    let mut back_y = 0u32;
    while back_y < 2 {
        let mut back_x = 0u32;
        while back_x < 2 {
            if upper_x >= back_x && upper_y >= back_y {
                let block_x = upper_x - back_x;
                let block_y = upper_y - back_y;
                let window = block_window(
                    x,
                    y,
                    block_x,
                    block_y,
                    push.blksize,
                    push.step,
                    push.across,
                    push.down,
                    push.shift_x,
                    push.shift_y,
                );
                if window > 0.0 {
                    let block = (block_y * push.across + block_x) as usize;
                    let sad = unsafe { *sads.index_unchecked(block) };
                    let weight = window * degrain_weight(sad, push.threshold);
                    let raw_x = unsafe { *vectors.index_unchecked(block * 2) };
                    let raw_y = unsafe { *vectors.index_unchecked(block * 2 + 1) };
                    let vector_x = half_pel_component(raw_x, push.shift_x, push.pel);
                    let vector_y = half_pel_component(raw_y, push.shift_y, push.pel);
                    let value = half_pel_sample(
                        neighbour,
                        2 * x as i32 + vector_x,
                        2 * y as i32 + vector_y,
                        push.width,
                        push.height,
                    );
                    total_weight += weight;
                    total_value += weight * value;
                }
            }
            back_x += 1;
        }
        back_y += 1;
    }

    unsafe {
        *value_sum.index_unchecked_mut(index as usize) = total_value;
        *weight_sum.index_unchecked_mut(index as usize) = total_weight;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn degrain_finalise(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &CopyPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] value_sum: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weight_sum: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let total_value = unsafe { *value_sum.index_unchecked(index as usize) };
    let total_weight = unsafe { *weight_sum.index_unchecked(index as usize) };
    unsafe {
        *output.index_unchecked_mut(index as usize) = total_value / total_weight;
    }
}
