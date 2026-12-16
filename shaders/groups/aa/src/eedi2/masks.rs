use av_toolbox_shader_common::border::clamp_index;
use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::field_sample;

const MASK_TILE_DIM: u32 = 18;
const MASK_TILE_STRIDE: u32 = 19;
const MASK_TILE_LEN: usize = (MASK_TILE_DIM * MASK_TILE_STRIDE) as usize;

const REFINE_TILE_W: u32 = 28;
const REFINE_TILE_H: u32 = 22;
const REFINE_TILE_LEN: usize = (REFINE_TILE_W * REFINE_TILE_H) as usize;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct EdgeMaskPush {
    pub width: u32,
    pub rows: u32,
    pub offset: u32,
    pub reduce: f32,
    pub ten: f32,
    pub mthresh_squared: f32,
    pub lthresh: f32,
    pub vthresh_81: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct RefineEdgesPush {
    pub width: u32,
    pub rows: u32,
    pub estr: f32,
    pub dstr: f32,
}

#[derive(Copy, Clone)]
struct MaskThresholds {
    reduce: f32,
    ten: f32,
    mthresh_squared: f32,
    lthresh: f32,
    vthresh_81: f32,
}

#[inline(always)]
fn is_flat_column(above: f32, centre: f32, below: f32, ten: f32) -> bool {
    let above_centre = (above - centre).abs() < ten;
    let centre_below = (centre - below).abs() < ten;
    let above_below = (above - below).abs() < ten;

    above_centre && centre_below && above_below
}

#[inline(always)]
fn is_edge_from_tile(tile: &[f32; MASK_TILE_LEN], lx: u32, ly: u32, settings: &MaskThresholds) -> bool {
    let row0 = ly * MASK_TILE_STRIDE + lx;
    let row1 = (ly + 1) * MASK_TILE_STRIDE + lx;
    let row2 = (ly + 2) * MASK_TILE_STRIDE + lx;

    let s00 = unsafe { *tile.index_unchecked(row0 as usize) };
    let s01 = unsafe { *tile.index_unchecked((row0 + 1) as usize) };
    let s02 = unsafe { *tile.index_unchecked((row0 + 2) as usize) };
    let s10 = unsafe { *tile.index_unchecked(row1 as usize) };
    let s11 = unsafe { *tile.index_unchecked((row1 + 1) as usize) };
    let s12 = unsafe { *tile.index_unchecked((row1 + 2) as usize) };
    let s20 = unsafe { *tile.index_unchecked(row2 as usize) };
    let s21 = unsafe { *tile.index_unchecked((row2 + 1) as usize) };
    let s22 = unsafe { *tile.index_unchecked((row2 + 2) as usize) };

    let flat_here = is_flat_column(s01, s11, s21, settings.ten);
    let flat_before = is_flat_column(s00, s10, s20, settings.ten);
    let flat_after = is_flat_column(s02, s12, s22, settings.ten);
    let mut edge = false;

    if !(flat_here || (flat_before && flat_after)) {
        let reduce = settings.reduce;
        let sum = (((((((s00 + s01) + s02) + s10) + s11) + s12) + s20) + s21) + s22;
        let r00 = (s00 * reduce).floor();
        let r01 = (s01 * reduce).floor();
        let r02 = (s02 * reduce).floor();
        let r10 = (s10 * reduce).floor();
        let r11 = (s11 * reduce).floor();
        let r12 = (s12 * reduce).floor();
        let r20 = (s20 * reduce).floor();
        let r21 = (s21 * reduce).floor();
        let r22 = (s22 * reduce).floor();
        let sum_of_squares = r00 * r00
            + r01 * r01
            + r02 * r02
            + r10 * r10
            + r11 * r11
            + r12 * r12
            + r20 * r20
            + r21 * r21
            + r22 * r22;
        let reduced_sum = (sum * reduce).floor();
        let variance = 9.0 * sum_of_squares - reduced_sum * reduced_sum;
        let low_variance = variance >= 0.0 && variance < settings.vthresh_81;

        if !low_variance {
            let horizontal_step = (s12 - s10).abs();
            let horizontal = (horizontal_step * reduce).floor();
            let above_below = (s01 - s21).abs();
            let above_centre = (s01 - s11).abs();
            let centre_below = (s11 - s21).abs();
            let vertical_step = above_below.max(above_centre).max(centre_below);
            let vertical = (vertical_step * reduce).floor();
            let gradient = horizontal * horizontal + vertical * vertical;

            let horizontal_bend = (s10 - 2.0 * s11 + s12).abs();
            let vertical_bend = (s01 - 2.0 * s11 + s21).abs();
            let horizontal_curve = (horizontal_bend * reduce).floor();
            let vertical_curve = (vertical_bend * reduce).floor();
            let curve = horizontal_curve + vertical_curve;

            edge = gradient >= settings.mthresh_squared || curve >= settings.lthresh;
        }
    }

    edge
}

#[inline(always)]
fn edge_mask_body(
    wg_id: UVec3,
    lid: UVec3,
    push: &EdgeMaskPush,
    offset: u32,
    input: &[f32],
    mask: &mut [f32],
    tile: &mut [f32; MASK_TILE_LEN],
) {
    let flat_id = lid.y * 16 + lid.x;
    let base_x = (wg_id.x * 16) as i32 - 1;
    let base_y = (wg_id.y * 16) as i32 - 1;
    let total = MASK_TILE_DIM * MASK_TILE_DIM;

    let mut idx = flat_id;
    while idx < total {
        let local_x = idx % MASK_TILE_DIM;
        let local_y = idx / MASK_TILE_DIM;
        let src_x = clamp_index(base_x + local_x as i32, push.width);
        let src_y = clamp_index(base_y + local_y as i32, push.rows);
        let sample = field_sample(input, push.width, offset, src_y, src_x);
        unsafe {
            *tile.index_unchecked_mut((local_y * MASK_TILE_STRIDE + local_x) as usize) = sample;
        }
        idx += 256;
    }

    workgroup_memory_barrier_with_group_sync();

    let column = wg_id.x * 16 + lid.x;
    let row = wg_id.y * 16 + lid.y;
    if column >= push.width || row >= push.rows {
        return;
    }

    let settings = MaskThresholds {
        reduce: push.reduce,
        ten: push.ten,
        mthresh_squared: push.mthresh_squared,
        lthresh: push.lthresh,
        vthresh_81: push.vthresh_81,
    };

    let interior = row >= 1 && row + 1 < push.rows && column >= 1 && column + 1 < push.width;
    let value = if interior && is_edge_from_tile(tile, lid.x, lid.y, &settings) {
        1.0f32
    } else {
        0.0f32
    };

    let position = (row * push.width + column) as usize;
    unsafe {
        *mask.index_unchecked_mut(position) = value;
    }
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn eedi2_edge_mask_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &EdgeMaskPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] mask: &mut [f32],
    #[spirv(workgroup)] tile: &mut [f32; MASK_TILE_LEN],
) {
    edge_mask_body(wg_id, lid, push, push.offset, input, mask, tile);
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn eedi2_edge_mask_both_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &EdgeMaskPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] even_mask: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] odd_mask: &mut [f32],
    #[spirv(workgroup)] tile: &mut [f32; MASK_TILE_LEN],
) {
    if wg_id.z == 0 {
        edge_mask_body(wg_id, lid, push, 0, input, even_mask, tile);
    } else {
        edge_mask_body(wg_id, lid, push, 1, input, odd_mask, tile);
    }
}

#[inline(always)]
fn neighbours_u32(tile: &[u32; REFINE_TILE_LEN], lx: u32, ly: u32) -> u32 {
    let above = (ly - 1) * REFINE_TILE_W + lx;
    let centre = ly * REFINE_TILE_W + lx;
    let below = (ly + 1) * REFINE_TILE_W + lx;

    let top = unsafe {
        *tile.index_unchecked((above - 1) as usize)
            + *tile.index_unchecked(above as usize)
            + *tile.index_unchecked((above + 1) as usize)
    };
    let mid = unsafe {
        *tile.index_unchecked((centre - 1) as usize) + *tile.index_unchecked((centre + 1) as usize)
    };
    let bot = unsafe {
        *tile.index_unchecked((below - 1) as usize)
            + *tile.index_unchecked(below as usize)
            + *tile.index_unchecked((below + 1) as usize)
    };

    top + mid + bot
}

#[inline(always)]
fn is_in_bounds(gx: i32, gy: i32, width: u32, rows: u32) -> bool {
    gx >= 0 && (gx as u32) < width && gy >= 0 && (gy as u32) < rows
}

#[inline(always)]
fn is_interior_2d(gx: i32, gy: i32, width: u32, rows: u32) -> bool {
    gx >= 1 && (gx as u32) + 1 < width && gy >= 1 && (gy as u32) + 1 < rows
}

#[inline(always)]
fn refine_edges_body(
    wg_id: UVec3,
    lid: UVec3,
    push: &RefineEdgesPush,
    source: &[f32],
    destination: &mut [f32],
    buf_a: &mut [u32; REFINE_TILE_LEN],
    buf_b: &mut [u32; REFINE_TILE_LEN],
) {
    let flat_id = lid.y * 16 + lid.x;
    let base_x = (wg_id.x * 16) as i32 - 6;
    let base_y = (wg_id.y * 16) as i32 - 3;

    let mut idx = flat_id;
    while idx < REFINE_TILE_W * REFINE_TILE_H {
        let lx = idx % REFINE_TILE_W;
        let ly = idx / REFINE_TILE_W;
        let gx = base_x + lx as i32;
        let gy = base_y + ly as i32;
        let value = if is_in_bounds(gx, gy, push.width, push.rows) {
            let pos = (gy as u32 * push.width + gx as u32) as usize;
            u32::from(unsafe { *source.index_unchecked(pos) } == 1.0)
        } else {
            0u32
        };
        unsafe {
            *buf_a.index_unchecked_mut(idx as usize) = value;
        }
        idx += 256;
    }
    workgroup_memory_barrier_with_group_sync();

    let mut idx1 = flat_id;
    while idx1 < 26 * 20 {
        let lx = 1 + idx1 % 26;
        let ly = 1 + idx1 / 26;
        let gx = base_x + lx as i32;
        let gy = base_y + ly as i32;
        let tile_idx = (ly * REFINE_TILE_W + lx) as usize;
        let mut value = if is_in_bounds(gx, gy, push.width, push.rows) {
            unsafe { *buf_a.index_unchecked(tile_idx) }
        } else {
            0u32
        };
        if value == 1 && is_interior_2d(gx, gy, push.width, push.rows) {
            let count = neighbours_u32(buf_a, lx, ly);
            if (count as f32) < push.estr {
                value = 0;
            }
        }
        unsafe {
            *buf_b.index_unchecked_mut(tile_idx) = value;
        }
        idx1 += 256;
    }
    workgroup_memory_barrier_with_group_sync();

    let mut idx2 = flat_id;
    while idx2 < 24 * 18 {
        let lx = 2 + idx2 % 24;
        let ly = 2 + idx2 / 24;
        let gx = base_x + lx as i32;
        let gy = base_y + ly as i32;
        let tile_idx = (ly * REFINE_TILE_W + lx) as usize;
        let mut value = if is_in_bounds(gx, gy, push.width, push.rows) {
            unsafe { *buf_b.index_unchecked(tile_idx) }
        } else {
            0u32
        };
        if value == 0 && is_interior_2d(gx, gy, push.width, push.rows) {
            let count = neighbours_u32(buf_b, lx, ly);
            if (count as f32) >= push.dstr {
                value = 1;
            }
        }
        unsafe {
            *buf_a.index_unchecked_mut(tile_idx) = value;
        }
        idx2 += 256;
    }
    workgroup_memory_barrier_with_group_sync();

    let mut idx3 = flat_id;
    while idx3 < 22 * 16 {
        let lx = 3 + idx3 % 22;
        let ly = 3 + idx3 / 22;
        let gx = base_x + lx as i32;
        let gy = base_y + ly as i32;
        let tile_idx = (ly * REFINE_TILE_W + lx) as usize;
        let mut value = if is_in_bounds(gx, gy, push.width, push.rows) {
            unsafe { *buf_a.index_unchecked(tile_idx) }
        } else {
            0u32
        };
        if value == 1 && is_interior_2d(gx, gy, push.width, push.rows) {
            let count = neighbours_u32(buf_a, lx, ly);
            if (count as f32) < push.estr {
                value = 0;
            }
        }
        unsafe {
            *buf_b.index_unchecked_mut(tile_idx) = value;
        }
        idx3 += 256;
    }
    workgroup_memory_barrier_with_group_sync();

    let column = wg_id.x * 16 + lid.x;
    let row = wg_id.y * 16 + lid.y;
    if column >= push.width || row >= push.rows {
        return;
    }

    let lx = lid.x + 6;
    let ly = lid.y + 3;
    let centre_idx = ly * REFINE_TILE_W + lx;
    let mut value = unsafe { *buf_b.index_unchecked(centre_idx as usize) };
    let inside = row >= 1 && row + 1 < push.rows && column >= 3 && column + 3 < push.width;

    if inside {
        let back_3 = unsafe { *buf_b.index_unchecked((centre_idx - 3) as usize) } == 1;
        let back_2 = unsafe { *buf_b.index_unchecked((centre_idx - 2) as usize) } == 1;
        let back_1 = unsafe { *buf_b.index_unchecked((centre_idx - 1) as usize) } == 1;
        let forward_1 = unsafe { *buf_b.index_unchecked((centre_idx + 1) as usize) } == 1;
        let forward_2 = unsafe { *buf_b.index_unchecked((centre_idx + 2) as usize) } == 1;
        let forward_3 = unsafe { *buf_b.index_unchecked((centre_idx + 3) as usize) } == 1;

        if value == 1 {
            let alone = !(back_3 || back_2 || back_1 || forward_1 || forward_2 || forward_3);
            if alone {
                value = 0;
            }
        } else {
            let bridged_1 = forward_1 && (back_1 || back_2 || back_3);
            let bridged_2 = forward_2 && (back_1 || back_2);
            let bridged_3 = forward_3 && back_1;

            if bridged_1 || bridged_2 || bridged_3 {
                value = 1;
            }
        }
    }

    let out_pos = (row * push.width + column) as usize;
    unsafe {
        *destination.index_unchecked_mut(out_pos) = if value == 1 { 1.0 } else { 0.0 };
    }
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn eedi2_refine_edges_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &RefineEdgesPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] source: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] destination: &mut [f32],
    #[spirv(workgroup)] buf_a: &mut [u32; REFINE_TILE_LEN],
    #[spirv(workgroup)] buf_b: &mut [u32; REFINE_TILE_LEN],
) {
    refine_edges_body(wg_id, lid, push, source, destination, buf_a, buf_b);
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds both fields' buffers and scratch"
)]
pub fn eedi2_refine_edges_both_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &RefineEdgesPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] even_source: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] even_destination: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] odd_source: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] odd_destination: &mut [f32],
    #[spirv(workgroup)] buf_a: &mut [u32; REFINE_TILE_LEN],
    #[spirv(workgroup)] buf_b: &mut [u32; REFINE_TILE_LEN],
) {
    if wg_id.z == 0 {
        refine_edges_body(wg_id, lid, push, even_source, even_destination, buf_a, buf_b);
    } else {
        refine_edges_body(wg_id, lid, push, odd_source, odd_destination, buf_a, buf_b);
    }
}
