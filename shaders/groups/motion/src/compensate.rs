use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::{block_window, half_pel_component, half_pel_sample, upper_block};

#[repr(C)]
#[derive(Copy, Clone)]
pub struct CompensatePush {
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
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn compensate(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &CompensatePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] centre: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] neighbour: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] vectors: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] flags: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let flagged = unsafe { *flags.index_unchecked(push.flag_index as usize) };
    if flagged != 0 {
        let centre_value = unsafe { *centre.index_unchecked(index as usize) };
        unsafe {
            *output.index_unchecked_mut(index as usize) = centre_value;
        }
        return;
    }

    let x = index % push.width;
    let y = index / push.width;

    let upper_x = upper_block(x, push.step, push.across, push.shift_x);
    let upper_y = upper_block(y, push.step, push.down, push.shift_y);

    let mut weight_sum = 0.0f32;
    let mut value_sum = 0.0f32;
    let mut back_y = 0u32;
    while back_y < 2 {
        let mut back_x = 0u32;
        while back_x < 2 {
            if upper_x >= back_x && upper_y >= back_y {
                let block_x = upper_x - back_x;
                let block_y = upper_y - back_y;
                let weight = block_window(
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

                if weight > 0.0 {
                    let slot = ((block_y * push.across + block_x) * 2) as usize;
                    let raw_x = unsafe { *vectors.index_unchecked(slot) };
                    let raw_y = unsafe { *vectors.index_unchecked(slot + 1) };
                    let vector_x = half_pel_component(raw_x, push.shift_x, push.pel);
                    let vector_y = half_pel_component(raw_y, push.shift_y, push.pel);
                    let value = half_pel_sample(
                        neighbour,
                        2 * x as i32 + vector_x,
                        2 * y as i32 + vector_y,
                        push.width,
                        push.height,
                    );

                    weight_sum += weight;
                    value_sum += weight * value;
                }
            }
            back_x += 1;
        }
        back_y += 1;
    }

    unsafe {
        *output.index_unchecked_mut(index as usize) = value_sum / weight_sum;
    }
}
