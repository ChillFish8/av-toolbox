use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::common::LinearPush;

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
pub struct StrengthPush {
    pub samples: u32,
    pub row_stride: u32,
    pub darkstr: f32,
    pub brightstr: f32,
    pub peak: f32,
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
