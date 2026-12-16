use av_toolbox_shader_common::border::clamp_index;
use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::UVec3;
use spirv_std::spirv;

const REACH: u32 = 4;
const TAP_COUNT: u32 = 2 * REACH + 1;
const LOADED_BORDER: u32 = REACH + 1;

const UNITS_ACROSS: u32 = 32;
const UNITS_DOWN: u32 = 8;
const UNITS: u32 = UNITS_ACROSS * UNITS_DOWN;
const OUTPUTS_DOWN: u32 = 4;
const TILE_WIDTH: u32 = UNITS_ACROSS;
const TILE_HEIGHT: u32 = UNITS_DOWN * OUTPUTS_DOWN;

const LOADED_WIDTH: u32 = TILE_WIDTH + 2 * LOADED_BORDER;
const LOADED_HEIGHT: u32 = TILE_HEIGHT + 2 * LOADED_BORDER;
const BLURRED_WIDTH: u32 = TILE_WIDTH + 2 * REACH;
const BLURRED_HEIGHT: u32 = TILE_HEIGHT + 2 * REACH;

const LOADED_LEN: usize = (LOADED_WIDTH * LOADED_HEIGHT) as usize;
const BLURRED_LEN: usize = (BLURRED_WIDTH * BLURRED_HEIGHT) as usize;
const ACROSS_LEN: usize = (TILE_WIDTH * BLURRED_HEIGHT) as usize;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct SpreadPush {
    pub width: u32,
    pub height: u32,
}

#[inline(always)]
fn load_tile(
    unit_pos: u32,
    input: &[f32],
    loaded: &mut [f32; LOADED_LEN],
    width: u32,
    height: u32,
    first_column: u32,
    first_row: u32,
) {
    let samples = LOADED_WIDTH * LOADED_HEIGHT;
    let border = LOADED_BORDER as i32;
    let top = first_row as i32 - border;
    let left = first_column as i32 - border;
    let steps = samples.div_ceil(UNITS);

    let mut step = 0u32;
    while step < steps {
        let slot = unit_pos + step * UNITS;
        if slot < samples {
            let row = clamp_index(top + (slot / LOADED_WIDTH) as i32, height);
            let column = clamp_index(left + (slot % LOADED_WIDTH) as i32, width);
            let sample = unsafe { *input.index_unchecked((row * width + column) as usize) };
            unsafe {
                *loaded.index_unchecked_mut(slot as usize) = sample;
            }
        }
        step += 1;
    }
}

#[inline(always)]
fn row_sum(loaded: &[f32; LOADED_LEN], row: u32, column: u32) -> f32 {
    let centre = row * LOADED_WIDTH + column;
    let left = unsafe { *loaded.index_unchecked((centre - 1) as usize) };
    let middle = unsafe { *loaded.index_unchecked(centre as usize) };
    let right = unsafe { *loaded.index_unchecked((centre + 1) as usize) };

    left + 2.0 * middle + right
}

#[inline(always)]
fn smooth_tile(
    unit_pos: u32,
    loaded: &[f32; LOADED_LEN],
    blurred: &mut [f32; BLURRED_LEN],
    width: u32,
    height: u32,
    first_column: u32,
    first_row: u32,
) {
    let samples = BLURRED_WIDTH * BLURRED_HEIGHT;
    let reach = REACH as i32;
    let top = first_row as i32 - reach;
    let left = first_column as i32 - reach;
    let steps = samples.div_ceil(UNITS);

    let mut step = 0u32;
    while step < steps {
        let slot = unit_pos + step * UNITS;
        if slot < samples {
            let row = clamp_index(top + (slot / BLURRED_WIDTH) as i32, height);
            let column = clamp_index(left + (slot % BLURRED_WIDTH) as i32, width);
            let loaded_row = row + LOADED_BORDER - first_row;
            let loaded_column = column + LOADED_BORDER - first_column;

            let above = row_sum(loaded, loaded_row - 1, loaded_column);
            let centre = row_sum(loaded, loaded_row, loaded_column);
            let below = row_sum(loaded, loaded_row + 1, loaded_column);
            let value = (above + 2.0 * centre + below) / 16.0;
            unsafe {
                *blurred.index_unchecked_mut(slot as usize) = value;
            }
        }
        step += 1;
    }
}

#[inline(always)]
fn spread_across(
    lid_x: u32,
    lid_y: u32,
    blurred: &[f32; BLURRED_LEN],
    weights: &[f32],
    across: &mut [f32; ACROSS_LEN],
    width: u32,
    first_column: u32,
) {
    let column = (first_column + lid_x).min(width - 1);
    let mut taps = [0.0f32; TAP_COUNT as usize];
    let mut tap = 0u32;
    while tap < TAP_COUNT {
        let weight = unsafe { *weights.index_unchecked((column * TAP_COUNT + tap) as usize) };
        unsafe {
            *taps.index_unchecked_mut(tap as usize) = weight;
        }
        tap += 1;
    }

    let steps = BLURRED_HEIGHT.div_ceil(UNITS_DOWN);
    let mut step = 0u32;
    while step < steps {
        let row = lid_y + step * UNITS_DOWN;
        if row < BLURRED_HEIGHT {
            let window_start = row * BLURRED_WIDTH + lid_x;
            let mut total = 0.0f32;
            let mut tap_index = 0u32;
            while tap_index < TAP_COUNT {
                let sample = unsafe { *blurred.index_unchecked((window_start + tap_index) as usize) };
                let weight = unsafe { *taps.index_unchecked(tap_index as usize) };
                total += sample * weight;
                tap_index += 1;
            }
            unsafe {
                *across.index_unchecked_mut((row * TILE_WIDTH + lid_x) as usize) = total;
            }
        }
        step += 1;
    }
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "internal tiled spread helper")]
fn spread_down(
    lid_x: u32,
    lid_y: u32,
    across: &[f32; ACROSS_LEN],
    weights: &[f32],
    output: &mut [f32],
    width: u32,
    height: u32,
    first_column: u32,
    first_row: u32,
) {
    let column = first_column + lid_x;
    let mut step = 0u32;
    while step < OUTPUTS_DOWN {
        let local_row = lid_y + step * UNITS_DOWN;
        let row = first_row + local_row;
        let weight_start = row.min(height - 1) * TAP_COUNT;

        let mut total = 0.0f32;
        let mut tap = 0u32;
        while tap < TAP_COUNT {
            let slot = (local_row + tap) * TILE_WIDTH + lid_x;
            let sample = unsafe { *across.index_unchecked(slot as usize) };
            let weight = unsafe { *weights.index_unchecked((weight_start + tap) as usize) };
            total += sample * weight;
            tap += 1;
        }

        if row < height && column < width {
            unsafe {
                *output.index_unchecked_mut((row * width + column) as usize) = total;
            }
        }
        step += 1;
    }
}

#[spirv(compute(threads(32, 8, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "tiled kernel takes workgroup buffers, builtins, and 4 storage bindings"
)]
pub fn blur_and_spread(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(num_workgroups)] num_wgs: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &SpreadPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] across_weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] down_weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
    #[spirv(workgroup)] loaded: &mut [f32; LOADED_LEN],
    #[spirv(workgroup)] blurred: &mut [f32; BLURRED_LEN],
    #[spirv(workgroup)] across: &mut [f32; ACROSS_LEN],
) {
    let unit_pos = lid.y * UNITS_ACROSS + lid.x;

    let mut tile_down = wg_id.y;
    while tile_down * TILE_HEIGHT < push.height {
        let first_row = tile_down * TILE_HEIGHT;
        let mut tile_across = wg_id.x;

        while tile_across * TILE_WIDTH < push.width {
            let first_column = tile_across * TILE_WIDTH;

            load_tile(
                unit_pos,
                input,
                loaded,
                push.width,
                push.height,
                first_column,
                first_row,
            );
            workgroup_memory_barrier_with_group_sync();

            smooth_tile(
                unit_pos,
                loaded,
                blurred,
                push.width,
                push.height,
                first_column,
                first_row,
            );
            workgroup_memory_barrier_with_group_sync();

            spread_across(
                lid.x,
                lid.y,
                blurred,
                across_weights,
                across,
                push.width,
                first_column,
            );
            workgroup_memory_barrier_with_group_sync();

            spread_down(
                lid.x,
                lid.y,
                across,
                down_weights,
                output,
                push.width,
                push.height,
                first_column,
                first_row,
            );
            workgroup_memory_barrier_with_group_sync();

            tile_across += num_wgs.x;
        }

        tile_down += num_wgs.y;
    }
}
