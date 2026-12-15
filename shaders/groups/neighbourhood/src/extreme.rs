use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::{PlanePush, read_edge, read_reflected};

#[inline(always)]
fn in_shape(shape: u32, offset_x: i32, offset_y: i32) -> bool {
    let square = shape == 0;
    let plus = shape == 1 && (offset_x == 0 || offset_y == 0);
    let horizontal = shape == 2 && offset_y == 0;
    let vertical = shape == 3 && offset_x == 0;
    let corners = shape == 4 && offset_x != 0 && offset_y != 0;

    square || plus || horizontal || vertical || corners
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn extreme(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(push_constant)] push: &PlanePush,
    #[spirv(spec_constant(id = 0, default = 0))] shape: u32,
    #[spirv(spec_constant(id = 1, default = 0))] maximum: u32,
) {
    if gid.x >= push.width || gid.y >= push.height {
        return;
    }

    let x = gid.x as i32;
    let y = gid.y as i32;
    let index = (gid.y * push.width + gid.x) as usize;
    let mut best = unsafe { *input.index_unchecked(index) };

    for step_y in 0..3u32 {
        for step_x in 0..3u32 {
            let offset_x = step_x as i32 - 1;
            let offset_y = step_y as i32 - 1;

            if in_shape(shape, offset_x, offset_y) {
                let value = read_reflected(input, push.width, push.height, x + offset_x, y + offset_y);
                best = if maximum != 0 {
                    best.max(value)
                } else {
                    best.min(value)
                };
            }
        }
    }

    unsafe {
        *output.index_unchecked_mut(index) = best;
    }
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn spread(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(push_constant)] push: &PlanePush,
    #[spirv(spec_constant(id = 0, default = 0))] inflate: u32,
    #[spirv(spec_constant(id = 1, default = 0))] clamp: u32,
) {
    if gid.x >= push.width || gid.y >= push.height {
        return;
    }

    let x = gid.x as i32;
    let y = gid.y as i32;
    let index = (gid.y * push.width + gid.x) as usize;
    let centre = unsafe { *input.index_unchecked(index) };
    let mut total = 0.0f32;

    for step_y in 0..3u32 {
        for step_x in 0..3u32 {
            let offset_x = step_x as i32 - 1;
            let offset_y = step_y as i32 - 1;

            if offset_x != 0 || offset_y != 0 {
                total += read_edge(input, push.width, push.height, x + offset_x, y + offset_y, clamp);
            }
        }
    }

    let mean = total / 8.0f32;
    let picked = if inflate != 0 {
        mean.max(centre)
    } else {
        mean.min(centre)
    };

    unsafe {
        *output.index_unchecked_mut(index) = picked;
    }
}
