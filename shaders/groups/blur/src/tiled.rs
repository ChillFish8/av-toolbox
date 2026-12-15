use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::{Sample, fold};

const UNITS_ACROSS: u32 = 16;
const UNITS_DOWN: u32 = 16;
const OUTPUTS_ACROSS: u32 = 2;
const OUTPUTS_DOWN: u32 = 2;
const TILE_WIDTH: u32 = UNITS_ACROSS * OUTPUTS_ACROSS;
const TILE_HEIGHT: u32 = UNITS_DOWN * OUTPUTS_DOWN;
const MAX_RADIUS: u32 = 16;
const MAX_LOADED_WIDTH: usize = (TILE_WIDTH + 2 * MAX_RADIUS) as usize;
const MAX_LOADED_HEIGHT: usize = (TILE_HEIGHT + 2 * MAX_RADIUS) as usize;
const MAX_TAPS: usize = (2 * MAX_RADIUS + 1) as usize;
const LOADED_LEN: usize = MAX_LOADED_WIDTH * MAX_LOADED_HEIGHT;
const ACROSS_LEN: usize = TILE_WIDTH as usize * MAX_LOADED_HEIGHT;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct TiledPush {
    pub width: u32,
    pub height: u32,
    pub radius: u32,
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "internal shader helper")]
fn run_tiled<T: Sample>(
    wg_id: UVec3,
    lid: UVec3,
    input: &[T],
    weights: &[f32],
    output: &mut [T],
    loaded: &mut [f32; LOADED_LEN],
    across: &mut [f32; ACROSS_LEN],
    taps: &mut [f32; MAX_TAPS],
    push: &TiledPush,
    clamp: u32,
) {
    let radius = push.radius;
    let tap_count = 2 * radius + 1;
    let loaded_width = (TILE_WIDTH + 2 * radius).div_ceil(UNITS_ACROSS) * UNITS_ACROSS;
    let loaded_height = (TILE_HEIGHT + 2 * radius).div_ceil(UNITS_DOWN) * UNITS_DOWN;

    let flat_id = lid.y * UNITS_ACROSS + lid.x;
    if flat_id < tap_count {
        let weight = unsafe { *weights.index_unchecked(flat_id as usize) };
        unsafe {
            *taps.index_unchecked_mut(flat_id as usize) = weight;
        }
    }

    let reach = radius as i32;
    let first_column = (wg_id.x * TILE_WIDTH) as i32 - reach;
    let first_row = (wg_id.y * TILE_HEIGHT) as i32 - reach;
    let row_steps = loaded_height / UNITS_DOWN;
    let column_steps = loaded_width / UNITS_ACROSS;

    for row_step in 0..row_steps {
        let local_row = lid.y + row_step * UNITS_DOWN;
        let source_row = fold(first_row + local_row as i32, push.height, clamp);
        let row_start = source_row * push.width;

        for column_step in 0..column_steps {
            let local_column = lid.x + column_step * UNITS_ACROSS;
            let source_column = fold(first_column + local_column as i32, push.width, clamp);
            let sample = unsafe { *input.index_unchecked((row_start + source_column) as usize) }.to_f32();
            let slot = local_row * loaded_width + local_column;
            unsafe {
                *loaded.index_unchecked_mut(slot as usize) = sample;
            }
        }
    }

    workgroup_memory_barrier_with_group_sync();

    for row_step in 0..row_steps {
        let local_row = lid.y + row_step * UNITS_DOWN;

        for column_step in 0..OUTPUTS_ACROSS {
            let local_column = lid.x + column_step * UNITS_ACROSS;
            let window_start = local_row * loaded_width + local_column;

            let mut total = 0.0f32;
            for tap in 0..tap_count {
                let sample = unsafe { *loaded.index_unchecked((window_start + tap) as usize) };
                let weight = unsafe { *taps.index_unchecked(tap as usize) };
                total += sample * weight;
            }

            let slot = local_row * TILE_WIDTH + local_column;
            unsafe {
                *across.index_unchecked_mut(slot as usize) = total;
            }
        }
    }

    workgroup_memory_barrier_with_group_sync();

    let out_first_column = wg_id.x * TILE_WIDTH;
    let out_first_row = wg_id.y * TILE_HEIGHT;

    for row_step in 0..OUTPUTS_DOWN {
        let local_row = lid.y + row_step * UNITS_DOWN;
        let row = out_first_row + local_row;

        for column_step in 0..OUTPUTS_ACROSS {
            let local_column = lid.x + column_step * UNITS_ACROSS;
            let column = out_first_column + local_column;

            let mut total = 0.0f32;
            for tap in 0..tap_count {
                let slot = (local_row + tap) * TILE_WIDTH + local_column;
                let sample = unsafe { *across.index_unchecked(slot as usize) };
                let weight = unsafe { *taps.index_unchecked(tap as usize) };
                total += sample * weight;
            }

            if row < push.height && column < push.width {
                unsafe {
                    *output.index_unchecked_mut((row * push.width + column) as usize) = T::from_f32(total);
                }
            }
        }
    }
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(clippy::too_many_arguments, reason = "spirv entry point signature")]
pub fn blur_tiled_f32(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
    #[spirv(workgroup)] loaded: &mut [f32; LOADED_LEN],
    #[spirv(workgroup)] across: &mut [f32; ACROSS_LEN],
    #[spirv(workgroup)] taps: &mut [f32; MAX_TAPS],
    #[spirv(push_constant)] push: &TiledPush,
    #[spirv(spec_constant(id = 0, default = 0))] clamp: u32,
) {
    run_tiled(
        wg_id, lid, input, weights, output, loaded, across, taps, push, clamp,
    );
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(clippy::too_many_arguments, reason = "spirv entry point signature")]
pub fn blur_tiled_f16(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f16],
    #[spirv(workgroup)] loaded: &mut [f32; LOADED_LEN],
    #[spirv(workgroup)] across: &mut [f32; ACROSS_LEN],
    #[spirv(workgroup)] taps: &mut [f32; MAX_TAPS],
    #[spirv(push_constant)] push: &TiledPush,
    #[spirv(spec_constant(id = 0, default = 0))] clamp: u32,
) {
    run_tiled(
        wg_id, lid, input, weights, output, loaded, across, taps, push, clamp,
    );
}
