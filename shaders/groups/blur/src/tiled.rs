use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::{Sample, fold};

const UNITS_ACROSS: u32 = 16;
const UNITS_DOWN: u32 = 16;
const UNITS: u32 = UNITS_ACROSS * UNITS_DOWN;
const OUTPUTS_ACROSS: u32 = 2;
const TILE_WIDTH: u32 = UNITS_ACROSS * OUTPUTS_ACROSS;
const ACROSS_STRIDE: u32 = TILE_WIDTH | 1;

const LARGE_OUTPUTS_DOWN: u32 = 2;
const LARGE_TILE_HEIGHT: u32 = UNITS_DOWN * LARGE_OUTPUTS_DOWN;
const LARGE_MAX_RADIUS: u32 = 16;
const LARGE_LOADED_STRIDE: u32 = (TILE_WIDTH + 2 * LARGE_MAX_RADIUS) | 1;
const LARGE_MAX_LOADED_HEIGHT: u32 = LARGE_TILE_HEIGHT + 2 * LARGE_MAX_RADIUS;
const LARGE_LOADED_LEN: usize = (LARGE_MAX_LOADED_HEIGHT * LARGE_LOADED_STRIDE) as usize;
const LARGE_ACROSS_LEN: usize = (LARGE_MAX_LOADED_HEIGHT * ACROSS_STRIDE) as usize;
const LARGE_TAPS_LEN: usize = (2 * LARGE_MAX_RADIUS + 1) as usize;

const SMALL_OUTPUTS_DOWN: u32 = 1;
const SMALL_TILE_HEIGHT: u32 = UNITS_DOWN * SMALL_OUTPUTS_DOWN;
const SMALL_MAX_RADIUS: u32 = 4;
const SMALL_LOADED_STRIDE: u32 = (TILE_WIDTH + 2 * SMALL_MAX_RADIUS) | 1;
const SMALL_MAX_LOADED_HEIGHT: u32 = SMALL_TILE_HEIGHT + 2 * SMALL_MAX_RADIUS;
const SMALL_LOADED_LEN: usize = (SMALL_MAX_LOADED_HEIGHT * SMALL_LOADED_STRIDE) as usize;
const SMALL_ACROSS_LEN: usize = (SMALL_MAX_LOADED_HEIGHT * ACROSS_STRIDE) as usize;
const SMALL_TAPS_LEN: usize = (2 * SMALL_MAX_RADIUS + 1) as usize;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct TiledPush {
    pub width: u32,
    pub height: u32,
    pub radius: u32,
}

#[inline(always)]
fn fast_fold(index: i32, limit: u32, clamp: u32) -> u32 {
    if index >= 0 && (index as u32) < limit {
        index as u32
    } else {
        fold(index, limit, clamp)
    }
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "internal shader helper")]
fn run_tiled<
    T: Sample,
    const OUTPUTS_DOWN: u32,
    const LOADED_STRIDE: u32,
    const ACROSS_STRIDE_C: u32,
    const LOADED_LEN: usize,
    const ACROSS_LEN: usize,
    const TAPS_LEN: usize,
>(
    wg_id: UVec3,
    lid: UVec3,
    input: &[T],
    weights: &[f32],
    output: &mut [T],
    loaded: &mut [f32; LOADED_LEN],
    across: &mut [f32; ACROSS_LEN],
    taps: &mut [f32; TAPS_LEN],
    push: &TiledPush,
    clamp: u32,
) {
    let tile_height = UNITS_DOWN * OUTPUTS_DOWN;
    let radius = push.radius;
    let tap_count = 2 * radius + 1;
    let loaded_width = TILE_WIDTH + 2 * radius;
    let loaded_height = tile_height + 2 * radius;

    let flat_id = lid.y * UNITS_ACROSS + lid.x;
    if flat_id < tap_count {
        let weight = unsafe { *weights.index_unchecked(flat_id as usize) };
        unsafe {
            *taps.index_unchecked_mut(flat_id as usize) = weight;
        }
    }

    let reach = radius as i32;
    let first_column = (wg_id.x * TILE_WIDTH) as i32 - reach;
    let first_row = (wg_id.y * tile_height) as i32 - reach;
    let total = loaded_width * loaded_height;

    let mut index = flat_id;
    while index < total {
        let local_column = index % loaded_width;
        let local_row = index / loaded_width;
        let source_row = fast_fold(first_row + local_row as i32, push.height, clamp);
        let source_column = fast_fold(first_column + local_column as i32, push.width, clamp);
        let sample =
            unsafe { *input.index_unchecked((source_row * push.width + source_column) as usize) }.to_f32();
        let slot = local_row * LOADED_STRIDE + local_column;
        unsafe {
            *loaded.index_unchecked_mut(slot as usize) = sample;
        }
        index += UNITS;
    }

    workgroup_memory_barrier_with_group_sync();

    let row_steps = loaded_height.div_ceil(UNITS_DOWN);
    for row_step in 0..row_steps {
        let local_row = lid.y + row_step * UNITS_DOWN;
        if local_row < loaded_height {
            for column_step in 0..OUTPUTS_ACROSS {
                let local_column = lid.x + column_step * UNITS_ACROSS;
                let window_start = local_row * LOADED_STRIDE + local_column;

                let mut total = 0.0f32;
                for tap in 0..tap_count {
                    let sample = unsafe { *loaded.index_unchecked((window_start + tap) as usize) };
                    let weight = unsafe { *taps.index_unchecked(tap as usize) };
                    total += sample * weight;
                }

                let slot = local_row * ACROSS_STRIDE_C + local_column;
                unsafe {
                    *across.index_unchecked_mut(slot as usize) = total;
                }
            }
        }
    }

    workgroup_memory_barrier_with_group_sync();

    let out_first_column = wg_id.x * TILE_WIDTH;
    let out_first_row = wg_id.y * tile_height;

    for row_step in 0..OUTPUTS_DOWN {
        let local_row = lid.y + row_step * UNITS_DOWN;
        let row = out_first_row + local_row;

        for column_step in 0..OUTPUTS_ACROSS {
            let local_column = lid.x + column_step * UNITS_ACROSS;
            let column = out_first_column + local_column;

            let mut total = 0.0f32;
            for tap in 0..tap_count {
                let slot = (local_row + tap) * ACROSS_STRIDE_C + local_column;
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
    #[spirv(workgroup)] loaded: &mut [f32; LARGE_LOADED_LEN],
    #[spirv(workgroup)] across: &mut [f32; LARGE_ACROSS_LEN],
    #[spirv(workgroup)] taps: &mut [f32; LARGE_TAPS_LEN],
    #[spirv(push_constant)] push: &TiledPush,
    #[spirv(spec_constant(id = 0, default = 0))] clamp: u32,
) {
    run_tiled::<
        f32,
        LARGE_OUTPUTS_DOWN,
        LARGE_LOADED_STRIDE,
        ACROSS_STRIDE,
        LARGE_LOADED_LEN,
        LARGE_ACROSS_LEN,
        LARGE_TAPS_LEN,
    >(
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
    #[spirv(workgroup)] loaded: &mut [f32; LARGE_LOADED_LEN],
    #[spirv(workgroup)] across: &mut [f32; LARGE_ACROSS_LEN],
    #[spirv(workgroup)] taps: &mut [f32; LARGE_TAPS_LEN],
    #[spirv(push_constant)] push: &TiledPush,
    #[spirv(spec_constant(id = 0, default = 0))] clamp: u32,
) {
    run_tiled::<
        f16,
        LARGE_OUTPUTS_DOWN,
        LARGE_LOADED_STRIDE,
        ACROSS_STRIDE,
        LARGE_LOADED_LEN,
        LARGE_ACROSS_LEN,
        LARGE_TAPS_LEN,
    >(
        wg_id, lid, input, weights, output, loaded, across, taps, push, clamp,
    );
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(clippy::too_many_arguments, reason = "spirv entry point signature")]
pub fn blur_tiled_small_f32(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
    #[spirv(workgroup)] loaded: &mut [f32; SMALL_LOADED_LEN],
    #[spirv(workgroup)] across: &mut [f32; SMALL_ACROSS_LEN],
    #[spirv(workgroup)] taps: &mut [f32; SMALL_TAPS_LEN],
    #[spirv(push_constant)] push: &TiledPush,
    #[spirv(spec_constant(id = 0, default = 0))] clamp: u32,
) {
    run_tiled::<
        f32,
        SMALL_OUTPUTS_DOWN,
        SMALL_LOADED_STRIDE,
        ACROSS_STRIDE,
        SMALL_LOADED_LEN,
        SMALL_ACROSS_LEN,
        SMALL_TAPS_LEN,
    >(
        wg_id, lid, input, weights, output, loaded, across, taps, push, clamp,
    );
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(clippy::too_many_arguments, reason = "spirv entry point signature")]
pub fn blur_tiled_small_f16(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f16],
    #[spirv(workgroup)] loaded: &mut [f32; SMALL_LOADED_LEN],
    #[spirv(workgroup)] across: &mut [f32; SMALL_ACROSS_LEN],
    #[spirv(workgroup)] taps: &mut [f32; SMALL_TAPS_LEN],
    #[spirv(push_constant)] push: &TiledPush,
    #[spirv(spec_constant(id = 0, default = 0))] clamp: u32,
) {
    run_tiled::<
        f16,
        SMALL_OUTPUTS_DOWN,
        SMALL_LOADED_STRIDE,
        ACROSS_STRIDE,
        SMALL_LOADED_LEN,
        SMALL_ACROSS_LEN,
        SMALL_TAPS_LEN,
    >(
        wg_id, lid, input, weights, output, loaded, across, taps, push, clamp,
    );
}
