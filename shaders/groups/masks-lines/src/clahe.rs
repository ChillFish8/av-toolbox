use av_toolbox_shader_common::border::mirror_index;
use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::{IndexUnchecked, atomic_i_add};
use spirv_std::glam::UVec3;
use spirv_std::memory::{Scope, Semantics};
use spirv_std::spirv;

const TILES: u32 = 8;
const LEVELS: u32 = 256;
const LEVEL_COUNT: f32 = LEVELS as f32;
const TOP_LEVEL: f32 = (LEVELS - 1) as f32;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ClearHistogramsPush {
    pub entries: u32,
    pub row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct CountLevelsPush {
    pub width: u32,
    pub height: u32,
    pub tile_width: u32,
    pub tile_height: u32,
    pub row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct BuildTablesPush {
    pub limit: f32,
    pub tile_samples: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct EqualiseSamplesPush {
    pub samples: u32,
    pub width: u32,
    pub tile_width: u32,
    pub tile_height: u32,
    pub row_stride: u32,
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
pub fn clear_histograms(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ClearHistogramsPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] histograms: &mut [u32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.entries {
        return;
    }

    unsafe {
        *histograms.index_unchecked_mut(index as usize) = 0;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn count_levels(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &CountLevelsPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] histograms: &mut [u32],
) {
    let extended_width = push.tile_width * TILES;
    let extended_samples = extended_width * push.tile_height * TILES;
    let position = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if position >= extended_samples {
        return;
    }

    let column = position % extended_width;
    let row = position / extended_width;
    let source_column = mirror_index(column as i32, push.width);
    let source_row = mirror_index(row as i32, push.height);
    let source = source_row * push.width + source_column;
    let tile = (row / push.tile_height) * TILES + column / push.tile_width;
    let sample = unsafe { *input.index_unchecked(source as usize) };
    let level = level_of(sample);

    unsafe {
        let slot = histograms.index_unchecked_mut((tile * LEVELS + level) as usize);
        atomic_i_add::<u32, { Scope::Device as u32 }, { Semantics::NONE.bits() }>(slot, 1);
    }
}

#[spirv(compute(threads(64, 1, 1)))]
pub fn build_tables(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &BuildTablesPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] histograms: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] tables: &mut [f32],
) {
    let tile = global_id.x;
    if tile >= TILES * TILES {
        return;
    }

    let base = tile * LEVELS;
    let mut excess = 0.0f32;
    let mut level = 0u32;
    while level < LEVELS {
        let count = unsafe { *histograms.index_unchecked((base + level) as usize) } as f32;
        excess += (count - push.limit).max(0.0);
        level += 1;
    }

    let share = excess / LEVEL_COUNT;
    let mut running = 0.0f32;
    level = 0;
    while level < LEVELS {
        let count = unsafe { *histograms.index_unchecked((base + level) as usize) } as f32;
        running += count.min(push.limit) + share;
        unsafe {
            *tables.index_unchecked_mut((base + level) as usize) = running / push.tile_samples;
        }
        level += 1;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn equalise_samples(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &EqualiseSamplesPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] tables: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
) {
    let position = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let column = position % push.width;
    let row = position / push.width;
    let sample = unsafe { *input.index_unchecked(position as usize) };
    let level = level_of(sample);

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
