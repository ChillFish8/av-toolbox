use av_toolbox_shader_common::border::mirror_index;
use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::UVec3;
use spirv_std::spirv;

const TILE_SIDE: u32 = 16;
const TILE_DIM: u32 = TILE_SIDE + 2;
const TILE_STRIDE: u32 = TILE_DIM + 1;
const TILE_LEN: usize = (TILE_DIM * TILE_STRIDE) as usize;
const TILE_SAMPLES: u32 = TILE_DIM * TILE_DIM;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct EdgesPush {
    pub width: u32,
    pub height: u32,
    pub multi: f32,
    pub low: f32,
    pub high: f32,
    pub peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct BinarizePush {
    pub samples: u32,
    pub row_stride: u32,
    pub threshold: f32,
    pub peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct AddCappedPush {
    pub samples: u32,
    pub row_stride: u32,
    pub peak: f32,
}

#[inline(always)]
fn tap(input: &[f32], width: u32, height: u32, column: i32, row: i32) -> f32 {
    let x = mirror_index(column, width);
    let y = mirror_index(row, height);
    let index = (y * width + x) as usize;
    unsafe { *input.index_unchecked(index) }
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "8-neighbour Kirsch operator")]
fn kirsch_magnitude(
    top_left: f32,
    top: f32,
    top_right: f32,
    right: f32,
    bottom_right: f32,
    bottom: f32,
    bottom_left: f32,
    left: f32,
) -> f32 {
    let ring_total = top_left + top + top_right + right + bottom_right + bottom + bottom_left + left;
    let bias = 3.0 * ring_total;

    let m0 = (8.0 * (top_left + top + top_right) - bias).abs();
    let m1 = (8.0 * (top + top_right + right) - bias).abs();
    let m2 = (8.0 * (top_right + right + bottom_right) - bias).abs();
    let m3 = (8.0 * (right + bottom_right + bottom) - bias).abs();
    let m4 = (8.0 * (bottom_right + bottom + bottom_left) - bias).abs();
    let m5 = (8.0 * (bottom + bottom_left + left) - bias).abs();
    let m6 = (8.0 * (bottom_left + left + top_left) - bias).abs();
    let m7 = (8.0 * (left + top_left + top) - bias).abs();

    let pair_0 = m0.max(m1);
    let pair_1 = m2.max(m3);
    let pair_2 = m4.max(m5);
    let pair_3 = m6.max(m7);

    pair_0.max(pair_1).max(pair_2.max(pair_3))
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn edges_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &EdgesPush,
    #[spirv(spec_constant(id = 0, default = 0))] operator: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(workgroup)] tile: &mut [f32; TILE_LEN],
) {
    let tile_x = (wg_id.x * TILE_SIDE) as i32 - 1;
    let tile_y = (wg_id.y * TILE_SIDE) as i32 - 1;
    let tid = lid.y * TILE_SIDE + lid.x;

    let mut slot = tid;
    while slot < TILE_SAMPLES {
        let local_x = slot % TILE_DIM;
        let local_y = slot / TILE_DIM;
        let sample = tap(
            input,
            push.width,
            push.height,
            tile_x + local_x as i32,
            tile_y + local_y as i32,
        );
        let tile_index = (local_y * TILE_STRIDE + local_x) as usize;
        unsafe {
            *tile.index_unchecked_mut(tile_index) = sample;
        }

        slot += TILE_SIDE * TILE_SIDE;
    }

    workgroup_memory_barrier_with_group_sync();

    let out_x = wg_id.x * TILE_SIDE + lid.x;
    let out_y = wg_id.y * TILE_SIDE + lid.y;
    if out_x >= push.width || out_y >= push.height {
        return;
    }

    let row_above = lid.y * TILE_STRIDE;
    let row_centre = (lid.y + 1) * TILE_STRIDE;
    let row_below = (lid.y + 2) * TILE_STRIDE;
    let col_left = lid.x;
    let col_centre = lid.x + 1;
    let col_right = lid.x + 2;

    let top_left = unsafe { *tile.index_unchecked((row_above + col_left) as usize) };
    let top = unsafe { *tile.index_unchecked((row_above + col_centre) as usize) };
    let top_right = unsafe { *tile.index_unchecked((row_above + col_right) as usize) };
    let left = unsafe { *tile.index_unchecked((row_centre + col_left) as usize) };
    let right = unsafe { *tile.index_unchecked((row_centre + col_right) as usize) };
    let bottom_left = unsafe { *tile.index_unchecked((row_below + col_left) as usize) };
    let bottom = unsafe { *tile.index_unchecked((row_below + col_centre) as usize) };
    let bottom_right = unsafe { *tile.index_unchecked((row_below + col_right) as usize) };

    let magnitude = if operator == 0 {
        let gx = top_left + left + bottom_left - top_right - right - bottom_right;
        let gy = top_left + top + top_right - bottom_left - bottom - bottom_right;
        (gx * gx + gy * gy).sqrt()
    } else if operator == 1 {
        let gx = top_left + 2.0 * left + bottom_left - top_right - 2.0 * right - bottom_right;
        let gy = top_left + 2.0 * top + top_right - bottom_left - 2.0 * bottom - bottom_right;
        (gx * gx + gy * gy).sqrt()
    } else {
        kirsch_magnitude(
            top_left,
            top,
            top_right,
            right,
            bottom_right,
            bottom,
            bottom_left,
            left,
        )
    };

    let scaled = magnitude * push.multi;
    let limited = if scaled < push.low {
        0.0
    } else if scaled > push.high {
        push.peak
    } else {
        scaled
    };

    let clamped = limited.clamp(0.0, push.peak);
    let out_index = (out_y * push.width + out_x) as usize;
    unsafe {
        *output.index_unchecked_mut(out_index) = clamped;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn binarize_kernel(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &BinarizePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let value = unsafe { *input.index_unchecked(index as usize) };
    let binarized = if value < push.threshold { 0.0 } else { push.peak };
    unsafe {
        *output.index_unchecked_mut(index as usize) = binarized;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn add_capped_kernel(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &AddCappedPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] first: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] second: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let left = unsafe { *first.index_unchecked(index as usize) };
    let right = unsafe { *second.index_unchecked(index as usize) };
    let combined = (left + right).min(push.peak);
    unsafe {
        *output.index_unchecked_mut(index as usize) = combined;
    }
}
