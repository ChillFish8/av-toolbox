use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ShimmerRestorePush {
    pub samples: u32,
    pub row_stride: u32,
    pub above: f32,
    pub below: f32,
    pub peak: f32,
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn shimmer_restore(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ShimmerRestorePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] difference: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] positive: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] negative: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] output: &mut [f32],
) {
    let position = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let index = position as usize;
    let original = unsafe { *difference.index_unchecked(index) };

    let mut restored = original;
    if original >= push.above {
        let positive_sample = unsafe { *positive.index_unchecked(index) };
        restored = positive_sample.max(0.0);
    }

    let mut result = restored;
    if restored <= push.below {
        let negative_sample = unsafe { *negative.index_unchecked(index) };
        result = negative_sample.min(0.0);
    }

    let input_sample = unsafe { *input.index_unchecked(index) };
    let clamped = (input_sample + result).clamp(0.0, push.peak);

    unsafe {
        *output.index_unchecked_mut(index) = clamped;
    }
}
