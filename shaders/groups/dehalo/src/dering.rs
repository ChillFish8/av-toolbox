use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::common::LinearPush;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct LimitPush {
    pub samples: u32,
    pub row_stride: u32,
    pub thr: f32,
    pub darkthr: f32,
    pub elast: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct RingMaskPush {
    pub samples: u32,
    pub row_stride: u32,
    pub incedge: u32,
    pub peak: f32,
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn contra_limit(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &LinearPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] smoothed: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] sharpened: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] repaired: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let slot = index as usize;
    let smoothed_value = unsafe { *smoothed.index_unchecked(slot) };
    let sharp_value = unsafe { *sharpened.index_unchecked(slot) };
    let repair_value = unsafe { *repaired.index_unchecked(slot) };

    let chosen = if repair_value.abs() > sharp_value.abs() {
        sharp_value
    } else {
        repair_value
    };

    unsafe {
        *output.index_unchecked_mut(slot) = smoothed_value + chosen;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn limit_filter(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &LimitPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] plane: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] filtered: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let slot = index as usize;
    let plane_value = unsafe { *plane.index_unchecked(slot) };
    let filtered_value = unsafe { *filtered.index_unchecked(slot) };
    let difference = filtered_value - plane_value;
    let threshold = if difference > 0.0 { push.darkthr } else { push.thr };
    let size = difference.abs();
    let elastic_threshold = threshold * push.elast;

    let result = if size <= threshold {
        filtered_value
    } else if size >= elastic_threshold {
        plane_value
    } else {
        plane_value + difference * (elastic_threshold - size) / (elastic_threshold - threshold)
    };

    unsafe {
        *output.index_unchecked_mut(slot) = result;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn ring_mask(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &RingMaskPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] outer: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] inner: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let slot = index as usize;
    let outer_value = unsafe { *outer.index_unchecked(slot) };
    let inner_value = unsafe { *inner.index_unchecked(slot) };
    let result = if push.incedge == 1 {
        outer_value
    } else {
        outer_value * (push.peak - inner_value) / push.peak
    };

    unsafe {
        *output.index_unchecked_mut(slot) = result;
    }
}
