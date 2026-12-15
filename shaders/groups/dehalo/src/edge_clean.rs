use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;
use spirv_std::spirv;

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
