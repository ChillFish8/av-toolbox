use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::UVec3;
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;
use spirv_std::spirv;

use super::common::{
    box_3x3_from_tile,
    load_tile_18x18,
    load_tile_20x20,
    prewitt_4dir_from_tile,
    threshold_sample,
};

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ThresholdPush {
    pub samples: u32,
    pub row_stride: u32,
    pub low: f32,
    pub high: f32,
    pub peak: f32,
    pub invert: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct LevelsPush {
    pub samples: u32,
    pub row_stride: u32,
    pub low: f32,
    pub span: f32,
    pub exponent: f32,
    pub peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct OffsetDifferencePush {
    pub samples: u32,
    pub row_stride: u32,
    pub offset: f32,
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn threshold_mask(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ThresholdPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let slot = index as usize;
    let value = unsafe { *input.index_unchecked(slot) };
    let clamped = if value < push.low {
        0.0
    } else if value > push.high {
        push.peak
    } else {
        value
    };
    let result = if push.invert == 1 {
        push.peak - clamped
    } else {
        clamped
    };

    unsafe {
        *output.index_unchecked_mut(slot) = result;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn levels(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &LevelsPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let slot = index as usize;
    let value = unsafe { *input.index_unchecked(slot) };
    let stretched = ((value - push.low) / push.span).clamp(0.0, 1.0);
    let curved = stretched.powf(push.exponent);
    let result = curved * push.peak;

    unsafe {
        *output.index_unchecked_mut(slot) = result;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn offset_difference(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &OffsetDifferencePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] first: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] second: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let slot = index as usize;
    let left = unsafe { *first.index_unchecked(slot) };
    let right = unsafe { *second.index_unchecked(slot) };

    unsafe {
        *output.index_unchecked_mut(slot) = left - right + push.offset;
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct PrewittThresholdMergePush {
    pub width: u32,
    pub height: u32,
    pub low: f32,
    pub high: f32,
    pub peak: f32,
    pub invert: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct OffsetDiffLevelsPush {
    pub samples: u32,
    pub row_stride: u32,
    pub offset: f32,
    pub low: f32,
    pub span: f32,
    pub exponent: f32,
    pub peak: f32,
}

#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup tiles and storage buffers explicitly"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn prewitt_threshold_box_merge(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &PrewittThresholdMergePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] clip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] filtered: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
    #[spirv(workgroup)] shared_in: &mut [f32; 20 * 20],
    #[spirv(workgroup)] shared_thr: &mut [f32; 18 * 18],
) {
    load_tile_20x20(clip, push.width, push.height, wg_id, lid, shared_in);
    workgroup_memory_barrier_with_group_sync();

    let local_index = lid.y * 16 + lid.x;

    let first_row = local_index / 18;
    let first_col = local_index % 18;
    let first_edge =
        prewitt_4dir_from_tile::<20, { 20 * 20 }>(shared_in, first_col + 1, first_row + 1, push.peak);
    let first_thr = threshold_sample(first_edge, push.low, push.high, push.peak, push.invert);
    unsafe {
        *shared_thr.index_unchecked_mut(local_index as usize) = first_thr;
    }

    let second = local_index + 256;
    if second < 18 * 18 {
        let second_row = second / 18;
        let second_col = second % 18;
        let second_edge =
            prewitt_4dir_from_tile::<20, { 20 * 20 }>(shared_in, second_col + 1, second_row + 1, push.peak);
        let second_thr = threshold_sample(second_edge, push.low, push.high, push.peak, push.invert);
        unsafe {
            *shared_thr.index_unchecked_mut(second as usize) = second_thr;
        }
    }

    workgroup_memory_barrier_with_group_sync();

    if gid.x >= push.width || gid.y >= push.height {
        return;
    }

    let mask = box_3x3_from_tile(shared_thr, lid.x + 1, lid.y + 1);
    let centre_in = ((lid.y + 2) * 20 + (lid.x + 2)) as usize;
    let clip_value = unsafe { *shared_in.index_unchecked(centre_in) };
    let slot = (gid.y * push.width + gid.x) as usize;
    let target = unsafe { *filtered.index_unchecked(slot) };
    let merged = clip_value + (target - clip_value) * mask / push.peak;

    unsafe {
        *output.index_unchecked_mut(slot) = merged;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn offset_diff_levels(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &OffsetDiffLevelsPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] first: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] second: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let slot = index as usize;
    let left = unsafe { *first.index_unchecked(slot) };
    let right = unsafe { *second.index_unchecked(slot) };
    let diff = left - right + push.offset;
    let stretched = ((diff - push.low) / push.span).clamp(0.0, 1.0);
    let curved = stretched.powf(push.exponent);
    let result = curved * push.peak;

    unsafe {
        *output.index_unchecked_mut(slot) = result;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup tile and storage buffers explicitly"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn prewitt_threshold_merge(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &PrewittThresholdMergePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] mask_source: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] clip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] filtered: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
    #[spirv(workgroup)] shared_src: &mut [f32; 18 * 18],
) {
    load_tile_18x18(mask_source, push.width, push.height, wg_id, lid, shared_src);
    workgroup_memory_barrier_with_group_sync();

    if gid.x >= push.width || gid.y >= push.height {
        return;
    }

    let edge = prewitt_4dir_from_tile::<18, { 18 * 18 }>(shared_src, lid.x + 1, lid.y + 1, push.peak);
    let mask = threshold_sample(edge, push.low, push.high, push.peak, push.invert);
    let slot = (gid.y * push.width + gid.x) as usize;
    let clip_value = unsafe { *clip.index_unchecked(slot) };
    let target = unsafe { *filtered.index_unchecked(slot) };
    let merged = clip_value + (target - clip_value) * mask / push.peak;

    unsafe {
        *output.index_unchecked_mut(slot) = merged;
    }
}
