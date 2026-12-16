use av_toolbox_shader_common::border::mirror_index;
use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::common::{LinearPush, PlanePush, load_tile_18x18, load_tile_20x20, repair_mode1_from_tile};

#[repr(C)]
#[derive(Copy, Clone)]
pub struct HaloMaskPush {
    pub samples: u32,
    pub row_stride: u32,
    pub full: f32,
    pub low: f32,
    pub offset: f32,
    pub span: f32,
    pub high: f32,
    pub peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct HaloMask2DPush {
    pub width: u32,
    pub height: u32,
    pub full: f32,
    pub low: f32,
    pub offset: f32,
    pub span: f32,
    pub high: f32,
    pub peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct StrengthPush {
    pub samples: u32,
    pub row_stride: u32,
    pub darkstr: f32,
    pub brightstr: f32,
    pub peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct RepairStrengthPush {
    pub width: u32,
    pub height: u32,
    pub darkstr: f32,
    pub brightstr: f32,
    pub peak: f32,
}

#[inline(always)]
fn tile_min_max_3x3(tile: &[f32; 18 * 18], lx: u32, ly: u32) -> (f32, f32) {
    let col = lx as usize;
    let row = ly as usize;
    let mut lowest = unsafe { *tile.index_unchecked(row * 18 + col) };
    let mut highest = lowest;

    for step_y in 0..3usize {
        let row_base = (row + step_y - 1) * 18;
        for step_x in 0..3usize {
            let neighbour = unsafe { *tile.index_unchecked(row_base + col + step_x - 1) };
            lowest = lowest.min(neighbour);
            highest = highest.max(neighbour);
        }
    }

    (lowest, highest)
}

#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds each storage buffer explicitly"
)]
#[spirv(compute(threads(256, 1, 1)))]
pub fn halo_mask(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &HaloMaskPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] clip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] halos: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] clip_max: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] clip_min: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] halo_max: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] halo_min: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let slot = index as usize;
    let clip_high = unsafe { *clip_max.index_unchecked(slot) };
    let clip_low = unsafe { *clip_min.index_unchecked(slot) };
    let halo_high = unsafe { *halo_max.index_unchecked(slot) };
    let halo_low = unsafe { *halo_min.index_unchecked(slot) };
    let estimate = unsafe { *halos.index_unchecked(slot) };
    let clip_value = unsafe { *clip.index_unchecked(slot) };

    let clip_range = clip_high - clip_low;
    let halo_range = halo_high - halo_low;
    let contrast = (clip_range - halo_range) / (clip_range + 0.000001);
    let sensitivity = contrast * push.full - push.low;
    let weight = (clip_range + push.offset) / push.span + push.high;
    let mask = (sensitivity * weight).clamp(0.0, push.peak);
    let blended = estimate + (clip_value - estimate) * mask / push.peak;

    unsafe {
        *output.index_unchecked_mut(slot) = blended;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn clamp_between(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &LinearPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] clip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] highest: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] lowest: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let slot = index as usize;
    let clip_value = unsafe { *clip.index_unchecked(slot) };
    let high_value = unsafe { *highest.index_unchecked(slot) };
    let low_value = unsafe { *lowest.index_unchecked(slot) };
    let capped = clip_value.min(high_value);
    let clamped = capped.max(low_value);

    unsafe {
        *output.index_unchecked_mut(slot) = clamped;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn apply_strength(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &StrengthPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] clip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] remove: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let slot = index as usize;
    let value = unsafe { *clip.index_unchecked(slot) };
    let target = unsafe { *remove.index_unchecked(slot) };
    let strength = if value < target {
        push.darkstr
    } else {
        push.brightstr
    };
    let pulled = value - (value - target) * strength;
    let clamped = pulled.clamp(0.0, push.peak);

    unsafe {
        *output.index_unchecked_mut(slot) = clamped;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup tiles and storage buffers explicitly"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn halo_mask_3x3(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &HaloMask2DPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] clip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] halos: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
    #[spirv(workgroup)] shared_clip: &mut [f32; 18 * 18],
    #[spirv(workgroup)] shared_halos: &mut [f32; 18 * 18],
) {
    load_tile_18x18(clip, push.width, push.height, wg_id, lid, shared_clip);
    load_tile_18x18(halos, push.width, push.height, wg_id, lid, shared_halos);
    workgroup_memory_barrier_with_group_sync();

    if gid.x >= push.width || gid.y >= push.height {
        return;
    }

    let lx = lid.x + 1;
    let ly = lid.y + 1;
    let centre = (ly * 18 + lx) as usize;
    let clip_value = unsafe { *shared_clip.index_unchecked(centre) };
    let estimate = unsafe { *shared_halos.index_unchecked(centre) };
    let (clip_low, clip_high) = tile_min_max_3x3(shared_clip, lx, ly);
    let (halo_low, halo_high) = tile_min_max_3x3(shared_halos, lx, ly);

    let clip_range = clip_high - clip_low;
    let halo_range = halo_high - halo_low;
    let contrast = (clip_range - halo_range) / (clip_range + 0.000001);
    let sensitivity = contrast * push.full - push.low;
    let weight = (clip_range + push.offset) / push.span + push.high;
    let mask = (sensitivity * weight).clamp(0.0, push.peak);
    let blended = estimate + (clip_value - estimate) * mask / push.peak;

    let slot = (gid.y * push.width + gid.x) as usize;
    unsafe {
        *output.index_unchecked_mut(slot) = blended;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup tile and storage buffers explicitly"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn dual_extreme_3x3(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &PlanePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output_max: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output_min: &mut [f32],
    #[spirv(workgroup)] shared_in: &mut [f32; 18 * 18],
) {
    load_tile_18x18(input, push.width, push.height, wg_id, lid, shared_in);
    workgroup_memory_barrier_with_group_sync();

    if gid.x >= push.width || gid.y >= push.height {
        return;
    }

    let (lowest, highest) = tile_min_max_3x3(shared_in, lid.x + 1, lid.y + 1);
    let slot = (gid.y * push.width + gid.x) as usize;

    unsafe {
        *output_max.index_unchecked_mut(slot) = highest;
        *output_min.index_unchecked_mut(slot) = lowest;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup tile and storage buffers explicitly"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn repair1_strength(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &RepairStrengthPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] clip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] reference: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
    #[spirv(workgroup)] shared_ref: &mut [f32; 18 * 18],
) {
    load_tile_18x18(reference, push.width, push.height, wg_id, lid, shared_ref);
    workgroup_memory_barrier_with_group_sync();

    if gid.x >= push.width || gid.y >= push.height {
        return;
    }

    let slot = (gid.y * push.width + gid.x) as usize;
    let value = unsafe { *clip.index_unchecked(slot) };
    let target = repair_mode1_from_tile(
        value,
        shared_ref,
        lid.x + 1,
        lid.y + 1,
        gid.x,
        gid.y,
        push.width,
        push.height,
    );
    let strength = if value < target {
        push.darkstr
    } else {
        push.brightstr
    };
    let pulled = value - (value - target) * strength;
    let clamped = pulled.clamp(0.0, push.peak);

    unsafe {
        *output.index_unchecked_mut(slot) = clamped;
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ResizeColsTripleClampPush {
    pub width: u32,
    pub in_height: u32,
    pub out_height: u32,
    pub clip_count: u32,
    pub mask_count: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ResizeColsStrengthPush {
    pub width: u32,
    pub in_height: u32,
    pub out_height: u32,
    pub count: u32,
    pub darkstr: f32,
    pub brightstr: f32,
    pub peak: f32,
}

#[inline(always)]
fn fast_mirror(index: i32, limit: u32) -> u32 {
    if index >= 0 && (index as u32) < limit {
        index as u32
    } else {
        mirror_index(index, limit)
    }
}

#[inline(always)]
fn tile_min_max_3x3_strided<const STRIDE: usize, const N: usize>(
    tile: &[f32; N],
    lx: u32,
    ly: u32,
) -> (f32, f32) {
    let col = lx as usize;
    let row = ly as usize;
    let mut lowest = unsafe { *tile.index_unchecked(row * STRIDE + col) };
    let mut highest = lowest;

    for step_y in 0..3usize {
        let row_base = (row + step_y - 1) * STRIDE;
        for step_x in 0..3usize {
            let neighbour = unsafe { *tile.index_unchecked(row_base + col + step_x - 1) };
            lowest = lowest.min(neighbour);
            highest = highest.max(neighbour);
        }
    }

    (lowest, highest)
}

#[inline(always)]
fn halo_mask_from_tiles_20x20(
    shared_clip: &[f32; 20 * 20],
    shared_halos: &[f32; 20 * 20],
    lx: u32,
    ly: u32,
    push: &HaloMask2DPush,
) -> f32 {
    let centre = (ly * 20 + lx) as usize;
    let clip_value = unsafe { *shared_clip.index_unchecked(centre) };
    let estimate = unsafe { *shared_halos.index_unchecked(centre) };
    let (clip_low, clip_high) = tile_min_max_3x3_strided::<20, { 20 * 20 }>(shared_clip, lx, ly);
    let (halo_low, halo_high) = tile_min_max_3x3_strided::<20, { 20 * 20 }>(shared_halos, lx, ly);

    let clip_range = clip_high - clip_low;
    let halo_range = halo_high - halo_low;
    let contrast = (clip_range - halo_range) / (clip_range + 0.000001);
    let sensitivity = contrast * push.full - push.low;
    let weight = (clip_range + push.offset) / push.span + push.high;
    let mask = (sensitivity * weight).clamp(0.0, push.peak);

    estimate + (clip_value - estimate) * mask / push.peak
}

#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup tiles and storage buffers explicitly"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn halo_mask_dual_extreme_3x3(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &HaloMask2DPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] clip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] halos: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output_max: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output_min: &mut [f32],
    #[spirv(workgroup)] shared_clip: &mut [f32; 20 * 20],
    #[spirv(workgroup)] shared_halos: &mut [f32; 20 * 20],
    #[spirv(workgroup)] shared_lets: &mut [f32; 18 * 18],
) {
    load_tile_20x20(clip, push.width, push.height, wg_id, lid, shared_clip);
    load_tile_20x20(halos, push.width, push.height, wg_id, lid, shared_halos);
    workgroup_memory_barrier_with_group_sync();

    let local_index = lid.y * 16 + lid.x;

    let first_row = local_index / 18;
    let first_col = local_index % 18;
    let first_lets =
        halo_mask_from_tiles_20x20(shared_clip, shared_halos, first_col + 1, first_row + 1, push);
    unsafe {
        *shared_lets.index_unchecked_mut(local_index as usize) = first_lets;
    }

    let second = local_index + 256;
    if second < 18 * 18 {
        let second_row = second / 18;
        let second_col = second % 18;
        let second_lets =
            halo_mask_from_tiles_20x20(shared_clip, shared_halos, second_col + 1, second_row + 1, push);
        unsafe {
            *shared_lets.index_unchecked_mut(second as usize) = second_lets;
        }
    }

    workgroup_memory_barrier_with_group_sync();

    if gid.x >= push.width || gid.y >= push.height {
        return;
    }

    let (lowest, highest) = tile_min_max_3x3(shared_lets, lid.x + 1, lid.y + 1);
    let slot = (gid.y * push.width + gid.x) as usize;

    unsafe {
        *output_max.index_unchecked_mut(slot) = highest;
        *output_min.index_unchecked_mut(slot) = lowest;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds each storage buffer explicitly"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn resize_cols_triple_clamp(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &ResizeColsTripleClampPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] clip_rows: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] max_rows: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] min_rows: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] clip_starts: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] clip_weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] mask_starts: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] mask_weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] output: &mut [f32],
) {
    let column = gid.x;
    let row = gid.y;
    if column >= push.width || row >= push.out_height {
        return;
    }

    let clip_start = unsafe { *clip_starts.index_unchecked(row as usize) };
    let clip_weight_base = row * push.clip_count;
    let mut clip_total = 0.0f32;
    for step in 0..push.clip_count {
        let source = fast_mirror(clip_start + step as i32, push.in_height);
        let sample = unsafe { *clip_rows.index_unchecked((source * push.width + column) as usize) };
        let weight = unsafe { *clip_weights.index_unchecked((clip_weight_base + step) as usize) };
        clip_total += sample * weight;
    }

    let mask_start = unsafe { *mask_starts.index_unchecked(row as usize) };
    let mask_weight_base = row * push.mask_count;
    let mut max_total = 0.0f32;
    let mut min_total = 0.0f32;
    for step in 0..push.mask_count {
        let source = fast_mirror(mask_start + step as i32, push.in_height);
        let index = (source * push.width + column) as usize;
        let weight = unsafe { *mask_weights.index_unchecked((mask_weight_base + step) as usize) };
        let high_sample = unsafe { *max_rows.index_unchecked(index) };
        let low_sample = unsafe { *min_rows.index_unchecked(index) };
        max_total += high_sample * weight;
        min_total += low_sample * weight;
    }

    let capped = clip_total.min(max_total);
    let clamped = capped.max(min_total);
    let slot = (row * push.width + column) as usize;

    unsafe {
        *output.index_unchecked_mut(slot) = clamped;
    }
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn resize_cols_apply_strength(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &ResizeColsStrengthPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] rows: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] starts: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] clip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] output: &mut [f32],
) {
    let column = gid.x;
    let row = gid.y;
    if column >= push.width || row >= push.out_height {
        return;
    }

    let start = unsafe { *starts.index_unchecked(row as usize) };
    let weight_base = row * push.count;
    let mut target = 0.0f32;
    for step in 0..push.count {
        let source = fast_mirror(start + step as i32, push.in_height);
        let sample = unsafe { *rows.index_unchecked((source * push.width + column) as usize) };
        let weight = unsafe { *weights.index_unchecked((weight_base + step) as usize) };
        target += sample * weight;
    }

    let slot = (row * push.width + column) as usize;
    let value = unsafe { *clip.index_unchecked(slot) };
    let strength = if value < target {
        push.darkstr
    } else {
        push.brightstr
    };
    let pulled = value - (value - target) * strength;
    let clamped = pulled.clamp(0.0, push.peak);

    unsafe {
        *output.index_unchecked_mut(slot) = clamped;
    }
}
