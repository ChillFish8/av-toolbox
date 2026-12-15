use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::{clamp_i32, half_pel_sample};

#[repr(C)]
#[derive(Copy, Clone)]
pub struct HalfPelPush {
    pub width: u32,
    pub height: u32,
    pub blksize: u32,
    pub step: u32,
    pub across: u32,
    pub blocks: u32,
    pub row_stride: u32,
}

#[expect(
    clippy::too_many_arguments,
    reason = "half-pel SAD helper takes explicit block and plane dimensions"
)]
#[inline(always)]
fn half_pel_sad(
    centre: &[f32],
    neighbour: &[f32],
    origin_x: i32,
    origin_y: i32,
    vector_x: i32,
    vector_y: i32,
    width: u32,
    height: u32,
    blksize: u32,
) -> f32 {
    let mut sad = 0.0f32;
    let mut iy = 0u32;
    while iy < blksize {
        let mut ix = 0u32;
        while ix < blksize {
            let cx = origin_x + ix as i32;
            let cy = origin_y + iy as i32;
            let clamped_x = clamp_i32(cx, width as i32);
            let clamped_y = clamp_i32(cy, height as i32);
            let centre_value =
                unsafe { *centre.index_unchecked((clamped_y * width as i32 + clamped_x) as usize) };

            let neighbour_value =
                half_pel_sample(neighbour, 2 * cx + vector_x, 2 * cy + vector_y, width, height);
            let diff = centre_value - neighbour_value;
            let abs_diff = if diff < 0.0 { -diff } else { diff };
            sad += abs_diff;
            ix += 1;
        }
        iy += 1;
    }

    sad
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn refine_half_pel(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &HalfPelPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] centre: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] neighbour: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] vectors: &mut [i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] sads: &mut [f32],
) {
    let block = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if block >= push.blocks {
        return;
    }

    let origin_x = (block % push.across * push.step) as i32;
    let origin_y = (block / push.across * push.step) as i32;
    let slot = (block * 2) as usize;

    let start_x = unsafe { *vectors.index_unchecked(slot) } * 2;
    let start_y = unsafe { *vectors.index_unchecked(slot + 1) } * 2;

    let mut best_x = start_x;
    let mut best_y = start_y;
    let mut best_sad = half_pel_sad(
        centre,
        neighbour,
        origin_x,
        origin_y,
        start_x,
        start_y,
        push.width,
        push.height,
        push.blksize,
    );

    let mut candidate = 0u32;
    while candidate < 8 {
        let cell = if candidate >= 4 { candidate + 1 } else { candidate };
        let vector_x = start_x + (cell % 3) as i32 - 1;
        let vector_y = start_y + (cell / 3) as i32 - 1;
        let sad = half_pel_sad(
            centre,
            neighbour,
            origin_x,
            origin_y,
            vector_x,
            vector_y,
            push.width,
            push.height,
            push.blksize,
        );
        if sad < best_sad {
            best_sad = sad;
            best_x = vector_x;
            best_y = vector_y;
        }
        candidate += 1;
    }

    unsafe {
        *vectors.index_unchecked_mut(slot) = best_x;
        *vectors.index_unchecked_mut(slot + 1) = best_y;
        *sads.index_unchecked_mut(block as usize) = best_sad;
    }
}
