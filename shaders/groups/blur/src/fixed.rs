use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::{Sample, fold};

const UNITS_ACROSS: u32 = 32;
const UNITS_DOWN: u32 = 8;
const OUTPUTS_DOWN: u32 = 8;
const TILE_WIDTH: u32 = UNITS_ACROSS;
const TILE_HEIGHT: u32 = UNITS_DOWN * OUTPUTS_DOWN;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct FixedPush {
    pub width: u32,
    pub height: u32,
}

#[inline(always)]
fn row_sum<T: Sample>(
    input: &[T],
    width: u32,
    left: u32,
    centre: u32,
    right: u32,
    row: u32,
    binomial: u32,
) -> f32 {
    let row_start = row * width;
    let left_value = unsafe { *input.index_unchecked((row_start + left) as usize) }.to_f32();
    let centre_value = unsafe { *input.index_unchecked((row_start + centre) as usize) }.to_f32();
    let right_value = unsafe { *input.index_unchecked((row_start + right) as usize) }.to_f32();

    if binomial != 0 {
        left_value + 2.0 * centre_value + right_value
    } else {
        left_value + centre_value + right_value
    }
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "internal shader helper")]
fn smooth_run<T: Sample>(
    input: &[T],
    output: &mut [T],
    width: u32,
    height: u32,
    column: u32,
    first_row: u32,
    binomial: u32,
    clamp: u32,
) {
    let left = fold(column as i32 - 1, width, clamp);
    let right = fold(column as i32 + 1, width, clamp);

    let above_row = fold(first_row as i32 - 1, height, clamp);
    let centre_row = fold(first_row as i32, height, clamp);
    let mut above = row_sum(input, width, left, column, right, above_row, binomial);
    let mut centre = row_sum(input, width, left, column, right, centre_row, binomial);

    for step in 0..OUTPUTS_DOWN {
        let row = first_row + step;
        let below_row = fold(row as i32 + 1, height, clamp);
        let below = row_sum(input, width, left, column, right, below_row, binomial);

        if row < height {
            let blurred = if binomial != 0 {
                (above + 2.0 * centre + below) / 16.0
            } else {
                (above + centre + below) / 9.0
            };
            unsafe {
                *output.index_unchecked_mut((row * width + column) as usize) = T::from_f32(blurred);
            }
        }

        above = centre;
        centre = below;
    }
}

#[inline(always)]
fn vertical_run<T: Sample>(
    input: &[T],
    output: &mut [T],
    width: u32,
    height: u32,
    column: u32,
    first_row: u32,
    clamp: u32,
) {
    let above_row = fold(first_row as i32 - 1, height, clamp);
    let centre_row = fold(first_row as i32, height, clamp);
    let mut above = unsafe { *input.index_unchecked((above_row * width + column) as usize) }.to_f32();
    let mut centre = unsafe { *input.index_unchecked((centre_row * width + column) as usize) }.to_f32();

    for step in 0..OUTPUTS_DOWN {
        let row = first_row + step;
        let below_row = fold(row as i32 + 1, height, clamp);
        let below = unsafe { *input.index_unchecked((below_row * width + column) as usize) }.to_f32();

        if row < height {
            let blurred = (above + 2.0 * centre + below) / 4.0;
            unsafe {
                *output.index_unchecked_mut((row * width + column) as usize) = T::from_f32(blurred);
            }
        }

        above = centre;
        centre = below;
    }
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "internal shader helper")]
fn run_smooth<T: Sample>(
    wg_id: UVec3,
    lid: UVec3,
    num_wg: UVec3,
    input: &[T],
    output: &mut [T],
    push: &FixedPush,
    binomial: u32,
    clamp: u32,
) {
    let mut tile_down = wg_id.y;
    while tile_down * TILE_HEIGHT < push.height {
        let first_row = tile_down * TILE_HEIGHT + lid.y * OUTPUTS_DOWN;
        let mut tile_across = wg_id.x;

        while tile_across * TILE_WIDTH < push.width {
            let column = tile_across * TILE_WIDTH + lid.x;
            if column < push.width && first_row < push.height {
                smooth_run(
                    input,
                    output,
                    push.width,
                    push.height,
                    column,
                    first_row,
                    binomial,
                    clamp,
                );
            }

            tile_across += num_wg.x;
        }

        tile_down += num_wg.y;
    }
}

#[inline(always)]
fn run_vertical<T: Sample>(
    wg_id: UVec3,
    lid: UVec3,
    num_wg: UVec3,
    input: &[T],
    output: &mut [T],
    push: &FixedPush,
    clamp: u32,
) {
    let mut tile_down = wg_id.y;
    while tile_down * TILE_HEIGHT < push.height {
        let first_row = tile_down * TILE_HEIGHT + lid.y * OUTPUTS_DOWN;
        let mut tile_across = wg_id.x;

        while tile_across * TILE_WIDTH < push.width {
            let column = tile_across * TILE_WIDTH + lid.x;
            if column < push.width && first_row < push.height {
                vertical_run(input, output, push.width, push.height, column, first_row, clamp);
            }

            tile_across += num_wg.x;
        }

        tile_down += num_wg.y;
    }
}

#[spirv(compute(threads(32, 8, 1)))]
#[expect(clippy::too_many_arguments, reason = "spirv entry point signature")]
pub fn smooth_f32(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(num_workgroups)] num_wg: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(push_constant)] push: &FixedPush,
    #[spirv(spec_constant(id = 0, default = 0))] binomial: u32,
    #[spirv(spec_constant(id = 1, default = 0))] clamp: u32,
) {
    run_smooth(wg_id, lid, num_wg, input, output, push, binomial, clamp);
}

#[spirv(compute(threads(32, 8, 1)))]
#[expect(clippy::too_many_arguments, reason = "spirv entry point signature")]
pub fn smooth_f16(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(num_workgroups)] num_wg: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f16],
    #[spirv(push_constant)] push: &FixedPush,
    #[spirv(spec_constant(id = 0, default = 0))] binomial: u32,
    #[spirv(spec_constant(id = 1, default = 0))] clamp: u32,
) {
    run_smooth(wg_id, lid, num_wg, input, output, push, binomial, clamp);
}

#[spirv(compute(threads(32, 8, 1)))]
pub fn vertical_121_f32(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(num_workgroups)] num_wg: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(push_constant)] push: &FixedPush,
    #[spirv(spec_constant(id = 0, default = 0))] clamp: u32,
) {
    run_vertical(wg_id, lid, num_wg, input, output, push, clamp);
}

#[spirv(compute(threads(32, 8, 1)))]
pub fn vertical_121_f16(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(num_workgroups)] num_wg: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f16],
    #[spirv(push_constant)] push: &FixedPush,
    #[spirv(spec_constant(id = 0, default = 0))] clamp: u32,
) {
    run_vertical(wg_id, lid, num_wg, input, output, push, clamp);
}
