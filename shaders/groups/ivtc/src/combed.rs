use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::{IndexUnchecked, atomic_i_add, atomic_u_max};
use spirv_std::glam::UVec3;
use spirv_std::memory::{Scope, Semantics};
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ClearU32Push {
    pub count: u32,
    pub row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct CombMaskPush {
    pub samples: u32,
    pub width: u32,
    pub height: u32,
    pub cthresh: i32,
    pub row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ChromaIntoLumaPush {
    pub samples: u32,
    pub chroma_width: u32,
    pub chroma_height: u32,
    pub luma_width: u32,
    pub shift_x: u32,
    pub shift_y: u32,
    pub row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct BlockCountsPush {
    pub units: u32,
    pub width: u32,
    pub block_x: u32,
    pub block_y: u32,
    pub blocks_across: u32,
    pub row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct MaxCountPush {
    pub count_len: u32,
    pub slot: u32,
    pub row_stride: u32,
}

#[inline(always)]
pub(crate) fn tap(input: &[f32], width: u32, x: u32, y: u32) -> i32 {
    let index = (y * width + x) as usize;
    unsafe { *input.index_unchecked(index) as i32 }
}

#[inline(always)]
fn combed_at(input: &[f32], width: u32, height: u32, x: u32, y: u32, cthresh: i32) -> bool {
    let cthresh6 = cthresh * 6;
    let last = height - 1;
    let here = tap(input, width, x, y);
    let mut combed = false;

    if y == 0 {
        let below = tap(input, width, x, 1);
        let first = here - below;
        if first > cthresh || first < -cthresh {
            let two_below = tap(input, width, x, 2);
            let curve = two_below + here * 4 + two_below - below * 6;
            combed = curve.abs() > cthresh6;
        }
    } else if y == last {
        let above = tap(input, width, x, y - 1);
        let first = here - above;
        if first > cthresh || first < -cthresh {
            let two_above = tap(input, width, x, y - 2);
            let curve = two_above * 2 + here * 4 - above * 6;
            combed = curve.abs() > cthresh6;
        }
    } else {
        let above = tap(input, width, x, y - 1);
        let below = tap(input, width, x, y + 1);
        let first = here - above;
        let second = here - below;
        let peak = first > cthresh && second > cthresh;
        let trough = first < -cthresh && second < -cthresh;

        if peak || trough {
            let mut outer_above_row = 3u32;
            let mut outer_below_row = 3u32;
            if y > 1 {
                outer_above_row = y - 2;
                outer_below_row = y + 2;
                if y == last - 1 {
                    outer_below_row = y - 2;
                }
            }

            let outer_above = tap(input, width, x, outer_above_row);
            let outer_below = tap(input, width, x, outer_below_row);
            let curve = outer_above + here * 4 + outer_below - (above + below) * 3;
            combed = curve.abs() > cthresh6;
        }
    }

    combed
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn clear_u32(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ClearU32Push,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] values: &mut [u32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.count {
        return;
    }

    unsafe {
        *values.index_unchecked_mut(index as usize) = 0;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn comb_mask(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &CombMaskPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] mask: &mut [u32],
) {
    let position = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let x = position % push.width;
    let y = position / push.width;

    let mut combed = true;
    if push.cthresh >= 0 {
        combed = combed_at(input, push.width, push.height, x, y, push.cthresh);
    }

    let value = if combed { 255u32 } else { 0u32 };
    unsafe {
        *mask.index_unchecked_mut(position as usize) = value;
    }
}

#[inline(always)]
fn clustered(mask: &[u32], width: u32, x: u32, y: u32) -> bool {
    let centre = unsafe { *mask.index_unchecked((y * width + x) as usize) } == 255u32;

    let mut set_count = 0u32;
    let mut row_offset = 0u32;
    while row_offset < 3 {
        let row = y + row_offset - 1;
        let mut column_offset = 0u32;
        while column_offset < 3 {
            let column = x + column_offset - 1;
            let index = (row * width + column) as usize;
            if unsafe { *mask.index_unchecked(index) } == 255u32 {
                set_count += 1;
            }
            column_offset += 1;
        }
        row_offset += 1;
    }

    centre && set_count > 1
}

#[inline(always)]
fn mark(luma: &mut [u32], luma_width: u32, row: u32, column: u32, shift_x: u32) {
    let start = row * luma_width + column;
    unsafe {
        *luma.index_unchecked_mut(start as usize) = 255u32;
        if shift_x > 0 {
            *luma.index_unchecked_mut((start + 1) as usize) = 255u32;
        }
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn chroma_into_luma(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ChromaIntoLumaPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] u: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] v: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] luma: &mut [u32],
) {
    let position = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let x = position % push.chroma_width;
    let y = position / push.chroma_width;
    let inside = x >= 1 && x < push.chroma_width - 1 && y >= 1 && y < push.chroma_height - 1;
    if !inside {
        return;
    }

    let combed = clustered(u, push.chroma_width, x, y) || clustered(v, push.chroma_width, x, y);
    if combed {
        let row = y << push.shift_y;
        let column = x << push.shift_x;
        mark(luma, push.luma_width, row, column, push.shift_x);

        if push.shift_y > 0 {
            mark(luma, push.luma_width, row + 1, column, push.shift_x);
            if y % 2 == 1 {
                mark(luma, push.luma_width, row - 1, column, push.shift_x);
            } else {
                mark(luma, push.luma_width, row + 2, column, push.shift_x);
            }
        }
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn block_counts(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &BlockCountsPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] mask: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] counts: &mut [u32],
) {
    let position = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if position >= push.units {
        return;
    }

    let x = position % push.width;
    let y = position / push.width + 1;
    let above = unsafe { *mask.index_unchecked(((y - 1) * push.width + x) as usize) } == 255u32;
    let here = unsafe { *mask.index_unchecked((y * push.width + x) as usize) } == 255u32;
    let below = unsafe { *mask.index_unchecked(((y + 1) * push.width + x) as usize) } == 255u32;

    if above && here && below {
        let half_x = push.block_x / 2;
        let half_y = push.block_y / 2;
        let row_stride = push.blocks_across * 4;
        let first_row = (y / push.block_y) * row_stride;
        let second_row = ((y + half_y) / push.block_y) * row_stride;
        let first_column = (x / push.block_x) * 4;
        let second_column = ((x + half_x) / push.block_x) * 4;

        unsafe {
            let slot0 = counts.index_unchecked_mut((first_row + first_column) as usize);
            atomic_i_add::<u32, { Scope::Device as u32 }, { Semantics::NONE.bits() }>(slot0, 1);

            let slot1 = counts.index_unchecked_mut((first_row + second_column + 1) as usize);
            atomic_i_add::<u32, { Scope::Device as u32 }, { Semantics::NONE.bits() }>(slot1, 1);

            let slot2 = counts.index_unchecked_mut((second_row + first_column + 2) as usize);
            atomic_i_add::<u32, { Scope::Device as u32 }, { Semantics::NONE.bits() }>(slot2, 1);

            let slot3 = counts.index_unchecked_mut((second_row + second_column + 3) as usize);
            atomic_i_add::<u32, { Scope::Device as u32 }, { Semantics::NONE.bits() }>(slot3, 1);
        }
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn max_count(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &MaxCountPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] counts: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] results: &mut [u32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.count_len {
        return;
    }

    let value = unsafe { *counts.index_unchecked(index as usize) };
    unsafe {
        let slot = results.index_unchecked_mut(push.slot as usize);
        atomic_u_max::<u32, { Scope::Device as u32 }, { Semantics::NONE.bits() }>(slot, value);
    }
}
