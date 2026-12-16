use av_toolbox_shader_common::border::mirror_index;
use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::{IndexUnchecked, atomic_i_add, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::UVec3;
use spirv_std::memory::{Scope, Semantics};
use spirv_std::spirv;

const TILES: u32 = 8;
const LEVELS: u32 = 256;
const LEVEL_COUNT: f32 = LEVELS as f32;
const TOP_LEVEL: f32 = (LEVELS - 1) as f32;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ClaheTablesPush {
    pub width: u32,
    pub height: u32,
    pub tile_width: u32,
    pub tile_height: u32,
    pub limit: f32,
    pub tile_samples: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct EqualiseFromLightPush {
    pub samples: u32,
    pub width: u32,
    pub tile_width: u32,
    pub tile_height: u32,
    pub row_stride: u32,
}

#[inline(always)]
fn divide_light_sample(denoised_value: f32, blurred_value: f32) -> f32 {
    let epsilon = 1.0_f32 / 255.0_f32;
    let target = 128.0_f32 / 255.0_f32;
    let evened = denoised_value / (blurred_value + epsilon) * target;
    evened.clamp(0.0, 1.0)
}

#[inline(always)]
fn level_of(value: f32) -> u32 {
    let rounded = (value * TOP_LEVEL).round();
    let clamped = rounded.clamp(0.0, TOP_LEVEL);
    clamped as u32
}

#[inline(always)]
fn table_at(tables: &[f32], tile_x: u32, tile_y: u32, level: u32) -> f32 {
    let tile = tile_y * TILES + tile_x;
    unsafe { *tables.index_unchecked((tile * LEVELS + level) as usize) }
}

#[inline(always)]
fn tile_before(position: f32) -> u32 {
    let floored = position.floor();
    let clamped = floored.max(0.0);
    let tile = clamped as u32;
    tile.min(TILES - 1)
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn clahe_tables_from_light(
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(push_constant)] push: &ClaheTablesPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] denoised: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] blurred: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] tables: &mut [f32],
    #[spirv(workgroup)] shared_hist: &mut [u32; LEVELS as usize],
) {
    let tile = workgroup_id.x;
    let lane = local_id.x;

    unsafe {
        *shared_hist.index_unchecked_mut(lane as usize) = 0;
    }

    workgroup_memory_barrier_with_group_sync();

    let tile_x = tile % TILES;
    let tile_y = tile / TILES;
    let origin_x = tile_x * push.tile_width;
    let origin_y = tile_y * push.tile_height;
    let tile_pixel_count = push.tile_width * push.tile_height;

    let mut pixel_index = lane;
    while pixel_index < tile_pixel_count {
        let local_x = pixel_index % push.tile_width;
        let local_y = pixel_index / push.tile_width;
        let source_column = mirror_index((origin_x + local_x) as i32, push.width);
        let source_row = mirror_index((origin_y + local_y) as i32, push.height);
        let source = (source_row * push.width + source_column) as usize;
        let denoised_value = unsafe { *denoised.index_unchecked(source) };
        let blurred_value = unsafe { *blurred.index_unchecked(source) };
        let evened = divide_light_sample(denoised_value, blurred_value);
        let level = level_of(evened);

        unsafe {
            let slot = shared_hist.index_unchecked_mut(level as usize);
            atomic_i_add::<u32, { Scope::Workgroup as u32 }, { Semantics::NONE.bits() }>(slot, 1);
        }

        pixel_index += 256;
    }

    workgroup_memory_barrier_with_group_sync();

    if lane == 0 {
        let base = tile * LEVELS;
        let mut excess = 0.0f32;
        let mut level = 0u32;
        while level < LEVELS {
            let count = unsafe { *shared_hist.index_unchecked(level as usize) } as f32;
            excess += (count - push.limit).max(0.0);
            level += 1;
        }

        let share = excess / LEVEL_COUNT;
        let mut running = 0.0f32;
        level = 0;
        while level < LEVELS {
            let count = unsafe { *shared_hist.index_unchecked(level as usize) } as f32;
            running += count.min(push.limit) + share;

            unsafe {
                *tables.index_unchecked_mut((base + level) as usize) = running / push.tile_samples;
            }

            level += 1;
        }
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn equalise_from_light(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &EqualiseFromLightPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] denoised: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] blurred: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] tables: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
) {
    let position = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let column = position % push.width;
    let row = position / push.width;
    let denoised_value = unsafe { *denoised.index_unchecked(position as usize) };
    let blurred_value = unsafe { *blurred.index_unchecked(position as usize) };
    let evened = divide_light_sample(denoised_value, blurred_value);
    let level = level_of(evened);

    let across = (column as f32 + 0.5) / (push.tile_width as f32) - 0.5;
    let down = (row as f32 + 0.5) / (push.tile_height as f32) - 0.5;
    let left = tile_before(across);
    let top = tile_before(down);
    let right = (left + 1).min(TILES - 1);
    let bottom = (top + 1).min(TILES - 1);
    let blend_x = (across - left as f32).clamp(0.0, 1.0);
    let blend_y = (down - top as f32).clamp(0.0, 1.0);

    let top_left = table_at(tables, left, top, level);
    let top_right = table_at(tables, right, top, level);
    let bottom_left = table_at(tables, left, bottom, level);
    let bottom_right = table_at(tables, right, bottom, level);
    let upper = (1.0 - blend_x) * top_left + blend_x * top_right;
    let lower = (1.0 - blend_x) * bottom_left + blend_x * bottom_right;

    unsafe {
        *output.index_unchecked_mut(position as usize) = (1.0 - blend_y) * upper + blend_y * lower;
    }
}
