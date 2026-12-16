#![no_std]

pub mod extreme;
pub mod median;
pub mod min_blur;
pub mod prewitt;
pub mod rgvs;

use av_toolbox_shader_common::border::{clamp_index, mirror_index};
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct PlanePush {
    pub width: u32,
    pub height: u32,
}

#[inline(always)]
pub(crate) fn fast_mirror(index: i32, limit: u32) -> u32 {
    if index >= 0 && (index as u32) < limit {
        index as u32
    } else {
        mirror_index(index, limit)
    }
}

#[inline(always)]
pub(crate) fn fast_edge(index: i32, limit: u32, clamp: u32) -> u32 {
    if index >= 0 && (index as u32) < limit {
        index as u32
    } else if clamp != 0 {
        clamp_index(index, limit)
    } else {
        mirror_index(index, limit)
    }
}

#[inline(always)]
pub(crate) fn read_reflected(input: &[f32], width: u32, height: u32, column: i32, row: i32) -> f32 {
    let sample_x = fast_mirror(column, width);
    let sample_y = fast_mirror(row, height);
    unsafe { *input.index_unchecked((sample_y * width + sample_x) as usize) }
}

#[inline(always)]
pub(crate) fn load_tile<const RADIUS: u32, const DIM: u32, const STRIDE: u32, const LEN: usize>(
    input: &[f32],
    tile: &mut [f32; LEN],
    wg_id: UVec3,
    lid: UVec3,
    width: u32,
    height: u32,
    clamp: u32,
) {
    let flat_id = lid.y * 16 + lid.x;
    let total = DIM * DIM;
    let base_x = (wg_id.x * 16) as i32 - RADIUS as i32;
    let base_y = (wg_id.y * 16) as i32 - RADIUS as i32;

    let mut offset = flat_id;
    while offset < total {
        let local_x = offset % DIM;
        let local_y = offset / DIM;
        let sample_x = fast_edge(base_x + local_x as i32, width, clamp);
        let sample_y = fast_edge(base_y + local_y as i32, height, clamp);
        let source_index = (sample_y * width + sample_x) as usize;
        let tile_index = (local_y * STRIDE + local_x) as usize;
        unsafe {
            *tile.index_unchecked_mut(tile_index) = *input.index_unchecked(source_index);
        }
        offset += 256;
    }
}
