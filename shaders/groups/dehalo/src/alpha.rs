use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::common::{LinearPush, PlanePush, load_tile_18x18, repair_mode1_from_tile};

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
