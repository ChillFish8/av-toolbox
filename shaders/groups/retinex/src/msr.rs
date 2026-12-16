use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct LinearPush {
    pub samples: u32,
    pub row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ScalarPush {
    pub samples: u32,
    pub row_stride: u32,
    pub value: f32,
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn normalise(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &LinearPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] range: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] normalised: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let low = unsafe { *range.index_unchecked(0) };
    let high = unsafe { *range.index_unchecked(1) };

    let mut value = 0.0f32;
    if high > low {
        let sample = unsafe { *input.index_unchecked(index as usize) };
        value = (sample - low) / (high - low);
    }

    unsafe {
        *normalised.index_unchecked_mut(index as usize) = value;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn fill(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ScalarPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] msr: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    unsafe {
        *msr.index_unchecked_mut(index as usize) = push.value;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn accumulate(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &LinearPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] normalised: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] blurred: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] msr: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let intensity = unsafe { *normalised.index_unchecked(index as usize) };
    let gaussian = unsafe { *blurred.index_unchecked(index as usize) };

    let mut factor = 1.0f32;
    if gaussian > 0.0 {
        factor = intensity / gaussian + 1.0;
    }

    let current = unsafe { *msr.index_unchecked(index as usize) };
    unsafe {
        *msr.index_unchecked_mut(index as usize) = current + factor.ln();
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn finish(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ScalarPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] msr: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let current = unsafe { *msr.index_unchecked(index as usize) };
    unsafe {
        *msr.index_unchecked_mut(index as usize) = current / push.value;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn stretch(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ScalarPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] msr: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] low: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] high: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let low_value = unsafe { *low.index_unchecked(0) };
    let high_value = unsafe { *high.index_unchecked(0) };

    let mut stretched = 0.0f32;
    if high_value > low_value {
        let value = unsafe { *msr.index_unchecked(index as usize) };
        let fraction = (value - low_value) / (high_value - low_value);
        stretched = fraction.clamp(0.0, 1.0);
    }

    unsafe {
        *output.index_unchecked_mut(index as usize) = stretched * push.value;
    }
}
