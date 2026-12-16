use av_toolbox_shader_common::coords::linear_id_2d;
use av_toolbox_shader_common::packed::pack_u8x4;
use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::UVec3;
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct DogReducePush {
    pub samples: u32,
    pub row_stride: u32,
    pub wg_row_stride: u32,
    pub tau: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct FinalizeReducePush {
    pub wg_count: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ResolveParametersPush {
    pub fixed_eps: f32,
    pub fixed_phi: f32,
    pub automatic_eps: u32,
    pub automatic_phi: u32,
    pub samples: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct SoftThresholdReducePush {
    pub samples: u32,
    pub row_stride: u32,
    pub wg_row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct StretchIntoMaskPush {
    pub samples: u32,
    pub row_stride: u32,
}

#[inline(always)]
fn reduce_stats_256(
    lane: usize,
    shared_min: &mut [f32; 256],
    shared_max: &mut [f32; 256],
    shared_sum: &mut [f32; 256],
    shared_sum_sq: &mut [f32; 256],
) {
    let mut stride = 128usize;
    while stride > 0 {
        workgroup_memory_barrier_with_group_sync();

        if lane < stride {
            let partner = lane + stride;
            let other_min = unsafe { *shared_min.index_unchecked(partner) };
            let other_max = unsafe { *shared_max.index_unchecked(partner) };
            let other_sum = unsafe { *shared_sum.index_unchecked(partner) };
            let other_sum_sq = unsafe { *shared_sum_sq.index_unchecked(partner) };

            let cur_min = unsafe { *shared_min.index_unchecked(lane) };
            let cur_max = unsafe { *shared_max.index_unchecked(lane) };
            let cur_sum = unsafe { *shared_sum.index_unchecked(lane) };
            let cur_sum_sq = unsafe { *shared_sum_sq.index_unchecked(lane) };

            unsafe {
                *shared_min.index_unchecked_mut(lane) = cur_min.min(other_min);
                *shared_max.index_unchecked_mut(lane) = cur_max.max(other_max);
                *shared_sum.index_unchecked_mut(lane) = cur_sum + other_sum;
                *shared_sum_sq.index_unchecked_mut(lane) = cur_sum_sq + other_sum_sq;
            }
        }

        stride >>= 1;
    }
}

#[inline(always)]
fn reduce_extremes_256(lane: usize, shared_min: &mut [f32; 256], shared_max: &mut [f32; 256]) {
    let mut stride = 128usize;
    while stride > 0 {
        workgroup_memory_barrier_with_group_sync();

        if lane < stride {
            let partner = lane + stride;
            let other_min = unsafe { *shared_min.index_unchecked(partner) };
            let other_max = unsafe { *shared_max.index_unchecked(partner) };
            let cur_min = unsafe { *shared_min.index_unchecked(lane) };
            let cur_max = unsafe { *shared_max.index_unchecked(lane) };

            unsafe {
                *shared_min.index_unchecked_mut(lane) = cur_min.min(other_min);
                *shared_max.index_unchecked_mut(lane) = cur_max.max(other_max);
            }
        }

        stride >>= 1;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point bindings and LDS"
)]
pub fn dog_and_reduce(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(push_constant)] push: &DogReducePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] near: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] far: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] difference: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] partials: &mut [f32],
    #[spirv(workgroup)] shared_min: &mut [f32; 256],
    #[spirv(workgroup)] shared_max: &mut [f32; 256],
    #[spirv(workgroup)] shared_sum: &mut [f32; 256],
    #[spirv(workgroup)] shared_sum_sq: &mut [f32; 256],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    let lane = local_id.x as usize;

    let (lane_min, lane_max, lane_sum, lane_sum_sq) = if index < push.samples {
        let near_value = unsafe { *near.index_unchecked(index as usize) };
        let far_value = unsafe { *far.index_unchecked(index as usize) };
        let diff = near_value - push.tau * far_value;

        unsafe {
            *difference.index_unchecked_mut(index as usize) = diff;
        }

        (diff, diff, diff, diff * diff)
    } else {
        (f32::MAX, -f32::MAX, 0.0f32, 0.0f32)
    };

    unsafe {
        *shared_min.index_unchecked_mut(lane) = lane_min;
        *shared_max.index_unchecked_mut(lane) = lane_max;
        *shared_sum.index_unchecked_mut(lane) = lane_sum;
        *shared_sum_sq.index_unchecked_mut(lane) = lane_sum_sq;
    }

    reduce_stats_256(lane, shared_min, shared_max, shared_sum, shared_sum_sq);

    if lane == 0 {
        let wg_linear = workgroup_id.y * push.wg_row_stride + workgroup_id.x;
        let out_base = (wg_linear * 4) as usize;

        unsafe {
            *partials.index_unchecked_mut(out_base) = *shared_min.index_unchecked(0);
            *partials.index_unchecked_mut(out_base + 1) = *shared_max.index_unchecked(0);
            *partials.index_unchecked_mut(out_base + 2) = *shared_sum.index_unchecked(0);
            *partials.index_unchecked_mut(out_base + 3) = *shared_sum_sq.index_unchecked(0);
        }
    }
}

#[spirv(compute(threads(256, 1, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point bindings and LDS"
)]
pub fn finalize_dog_stats(
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(push_constant)] push: &FinalizeReducePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] partials: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] range: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] totals: &mut [f32],
    #[spirv(workgroup)] shared_min: &mut [f32; 256],
    #[spirv(workgroup)] shared_max: &mut [f32; 256],
    #[spirv(workgroup)] shared_sum: &mut [f32; 256],
    #[spirv(workgroup)] shared_sum_sq: &mut [f32; 256],
) {
    let lane = local_id.x as usize;
    let mut acc_min = f32::MAX;
    let mut acc_max = -f32::MAX;
    let mut acc_sum = 0.0f32;
    let mut acc_sum_sq = 0.0f32;

    let mut wg_index = local_id.x;
    while wg_index < push.wg_count {
        let base = (wg_index * 4) as usize;
        let part_min = unsafe { *partials.index_unchecked(base) };
        let part_max = unsafe { *partials.index_unchecked(base + 1) };
        let part_sum = unsafe { *partials.index_unchecked(base + 2) };
        let part_sum_sq = unsafe { *partials.index_unchecked(base + 3) };

        acc_min = acc_min.min(part_min);
        acc_max = acc_max.max(part_max);
        acc_sum += part_sum;
        acc_sum_sq += part_sum_sq;
        wg_index += 256;
    }

    unsafe {
        *shared_min.index_unchecked_mut(lane) = acc_min;
        *shared_max.index_unchecked_mut(lane) = acc_max;
        *shared_sum.index_unchecked_mut(lane) = acc_sum;
        *shared_sum_sq.index_unchecked_mut(lane) = acc_sum_sq;
    }

    reduce_stats_256(lane, shared_min, shared_max, shared_sum, shared_sum_sq);

    if lane == 0 {
        unsafe {
            *range.index_unchecked_mut(0) = *shared_min.index_unchecked(0);
            *range.index_unchecked_mut(1) = *shared_max.index_unchecked(0);
            *totals.index_unchecked_mut(0) = *shared_sum.index_unchecked(0);
            *totals.index_unchecked_mut(1) = *shared_sum_sq.index_unchecked(0);
        }
    }
}

#[spirv(compute(threads(1, 1, 1)))]
pub fn resolve_parameters(
    #[spirv(push_constant)] push: &ResolveParametersPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] found_eps: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] totals: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] parameters: &mut [f32],
) {
    let eps = if push.automatic_eps == 1 {
        unsafe { *found_eps.index_unchecked(0) }
    } else {
        push.fixed_eps
    };

    let phi = if push.automatic_phi == 1 {
        let sum = unsafe { *totals.index_unchecked(0) };
        let sum_squares = unsafe { *totals.index_unchecked(1) };
        let mean = sum / push.samples;
        let variance = (sum_squares / push.samples - mean * mean).max(0.0);
        4.0 / (variance.sqrt() + 0.000001)
    } else {
        push.fixed_phi
    };

    unsafe {
        *parameters.index_unchecked_mut(0) = eps;
        *parameters.index_unchecked_mut(1) = phi;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point bindings and LDS"
)]
pub fn soft_threshold_and_reduce(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(push_constant)] push: &SoftThresholdReducePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] difference: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] parameters: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] edges: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] partials: &mut [f32],
    #[spirv(workgroup)] shared_min: &mut [f32; 256],
    #[spirv(workgroup)] shared_max: &mut [f32; 256],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    let lane = local_id.x as usize;

    let (lane_min, lane_max) = if index < push.samples {
        let eps = unsafe { *parameters.index_unchecked(0) };
        let phi = unsafe { *parameters.index_unchecked(1) };
        let value = unsafe { *difference.index_unchecked(index as usize) };

        let mut edge = 1.0f32;
        if value < eps {
            edge = 1.0 + (phi * (value - eps)).tanh();
        }

        let clamped = edge.clamp(0.0, 1.0);
        unsafe {
            *edges.index_unchecked_mut(index as usize) = clamped;
        }

        (clamped, clamped)
    } else {
        (f32::MAX, -f32::MAX)
    };

    unsafe {
        *shared_min.index_unchecked_mut(lane) = lane_min;
        *shared_max.index_unchecked_mut(lane) = lane_max;
    }

    reduce_extremes_256(lane, shared_min, shared_max);

    if lane == 0 {
        let wg_linear = workgroup_id.y * push.wg_row_stride + workgroup_id.x;
        let out_base = (wg_linear * 2) as usize;

        unsafe {
            *partials.index_unchecked_mut(out_base) = *shared_min.index_unchecked(0);
            *partials.index_unchecked_mut(out_base + 1) = *shared_max.index_unchecked(0);
        }
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn finalize_extremes(
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(push_constant)] push: &FinalizeReducePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] partials: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] range: &mut [f32],
    #[spirv(workgroup)] shared_min: &mut [f32; 256],
    #[spirv(workgroup)] shared_max: &mut [f32; 256],
) {
    let lane = local_id.x as usize;
    let mut acc_min = f32::MAX;
    let mut acc_max = -f32::MAX;

    let mut wg_index = local_id.x;
    while wg_index < push.wg_count {
        let base = (wg_index * 2) as usize;
        let part_min = unsafe { *partials.index_unchecked(base) };
        let part_max = unsafe { *partials.index_unchecked(base + 1) };

        acc_min = acc_min.min(part_min);
        acc_max = acc_max.max(part_max);
        wg_index += 256;
    }

    unsafe {
        *shared_min.index_unchecked_mut(lane) = acc_min;
        *shared_max.index_unchecked_mut(lane) = acc_max;
    }

    reduce_extremes_256(lane, shared_min, shared_max);

    if lane == 0 {
        unsafe {
            *range.index_unchecked_mut(0) = *shared_min.index_unchecked(0);
            *range.index_unchecked_mut(1) = *shared_max.index_unchecked(0);
        }
    }
}

#[inline(always)]
fn stretch_lane(edges: &[f32], index: u32, samples: u32, low: f32, high: f32) -> u32 {
    if index >= samples {
        return 0;
    }

    let mut edge = unsafe { *edges.index_unchecked(index as usize) };
    if high > low {
        edge = (edge - low) / (high - low);
    }

    let rounded = ((1.0 - edge) * 255.0).round();
    rounded.clamp(0.0, 255.0) as u32
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn stretch_into_mask(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &StretchIntoMaskPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] edges: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] range: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [u32],
) {
    let word_index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    let base = word_index * 4;
    if base >= push.samples {
        return;
    }

    let low = unsafe { *range.index_unchecked(0) };
    let high = unsafe { *range.index_unchecked(1) };

    let lane0 = stretch_lane(edges, base, push.samples, low, high);
    let lane1 = stretch_lane(edges, base + 1, push.samples, low, high);
    let lane2 = stretch_lane(edges, base + 2, push.samples, low, high);
    let lane3 = stretch_lane(edges, base + 3, push.samples, low, high);
    let packed = pack_u8x4(lane0, lane1, lane2, lane3);

    unsafe {
        *output.index_unchecked_mut(word_index as usize) = packed;
    }
}
