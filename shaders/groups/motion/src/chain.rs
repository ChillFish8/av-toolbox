use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::clamp_i32;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ChainPush {
    pub step: u32,
    pub across: u32,
    pub down: u32,
    pub blocks: u32,
    pub row_stride: u32,
}

#[inline(always)]
fn block_at(position: i32, span: u32, step: u32, count: u32) -> u32 {
    let clamped = clamp_i32(position, span as i32) as u32;
    (clamped / step).min(count - 1)
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn chain(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ChainPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] first: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] second: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] seed: &mut [i32],
) {
    let block = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if block >= push.blocks {
        return;
    }

    let bx = block % push.across;
    let by = block / push.across;
    let span_x = push.across * push.step;
    let span_y = push.down * push.step;

    let mut pos_x = (bx * push.step + push.step / 2) as i32;
    let mut pos_y = (by * push.step + push.step / 2) as i32;

    let first_x = block_at(pos_x, span_x, push.step, push.across);
    let first_y = block_at(pos_y, span_y, push.step, push.down);
    let first_base = ((first_y * push.across + first_x) * 2) as usize;
    let first_dx = unsafe { *first.index_unchecked(first_base) };
    let first_dy = unsafe { *first.index_unchecked(first_base + 1) };

    pos_x += first_dx;
    pos_y += first_dy;

    let second_x = block_at(pos_x, span_x, push.step, push.across);
    let second_y = block_at(pos_y, span_y, push.step, push.down);
    let second_base = ((second_y * push.across + second_x) * 2) as usize;
    let second_dx = unsafe { *second.index_unchecked(second_base) };
    let second_dy = unsafe { *second.index_unchecked(second_base + 1) };

    let slot = (block * 2) as usize;
    unsafe {
        *seed.index_unchecked_mut(slot) = first_dx + second_dx;
        *seed.index_unchecked_mut(slot + 1) = first_dy + second_dy;
    }
}
