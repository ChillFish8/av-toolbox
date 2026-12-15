use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::UVec3;
use spirv_std::spirv;

pub(crate) const TILE: u32 = 32;
pub(crate) const TILE_ROWS: u32 = 8;
pub(crate) const TILE_STRIDE: u32 = TILE + 1;
pub(crate) const TILE_LEN: usize = (TILE * TILE_STRIDE) as usize;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct TransposePush {
    pub input_width: u32,
    pub input_height: u32,
    pub samples: u32,
    pub row_stride: u32,
}

#[inline(always)]
pub(crate) fn write_turned_tile(
    tile: &[f32; TILE_LEN],
    output: &mut [f32],
    lid: UVec3,
    first_column: u32,
    first_row: u32,
    width: u32,
    height: u32,
) {
    let output_column = first_row + lid.x;

    let mut step = 0u32;
    while step < TILE / TILE_ROWS {
        let local_column = lid.y + step * TILE_ROWS;
        let output_row = first_column + local_column;
        if output_column < height && output_row < width {
            let staged_index = (lid.x * TILE_STRIDE + local_column) as usize;
            let staged = unsafe { *tile.index_unchecked(staged_index) };
            let output_index = (output_row * height + output_column) as usize;
            unsafe {
                *output.index_unchecked_mut(output_index) = staged;
            }
        }
        step += 1;
    }
}

#[spirv(compute(threads(256)))]
pub fn transpose_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &TransposePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    let position = linear_id_2d(gid.x, gid.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let column = position % push.input_height;
    let row = position / push.input_height;
    let input_index = (column * push.input_width + row) as usize;
    let sample = unsafe { *input.index_unchecked(input_index) };
    unsafe {
        *output.index_unchecked_mut(position as usize) = sample;
    }
}

#[spirv(compute(threads(32, 8)))]
pub fn tiled_transpose_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &TransposePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(workgroup)] tile: &mut [f32; TILE_LEN],
) {
    let first_column = wg_id.x * TILE;
    let first_row = wg_id.y * TILE;
    let column = first_column + lid.x;

    let mut step = 0u32;
    while step < TILE / TILE_ROWS {
        let local_row = lid.y + step * TILE_ROWS;
        let row = first_row + local_row;
        if column < push.input_width && row < push.input_height {
            let input_index = (row * push.input_width + column) as usize;
            let sample = unsafe { *input.index_unchecked(input_index) };
            let tile_index = (local_row * TILE_STRIDE + lid.x) as usize;
            unsafe {
                *tile.index_unchecked_mut(tile_index) = sample;
            }
        }
        step += 1;
    }

    workgroup_memory_barrier_with_group_sync();

    write_turned_tile(
        tile,
        output,
        lid,
        first_column,
        first_row,
        push.input_width,
        push.input_height,
    );
}
