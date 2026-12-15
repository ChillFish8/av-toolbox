use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct LinearPush {
    pub samples: u32,
    pub row_stride: u32,
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn median_of_three(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] first: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] second: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] third: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
    #[spirv(push_constant)] push: &LinearPush,
) {
    let position = linear_id_2d(gid.x, gid.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let index = position as usize;
    let source = unsafe { *first.index_unchecked(index) };
    let smoothed = unsafe { *second.index_unchecked(index) };
    let middle = unsafe { *third.index_unchecked(index) };
    let toward_blur = source - smoothed;
    let toward_median = source - middle;
    let blur_distance = toward_blur.abs();
    let median_distance = toward_median.abs();

    let picked = if toward_blur * toward_median < 0.0 {
        source
    } else if blur_distance < median_distance {
        smoothed
    } else {
        middle
    };

    unsafe {
        *output.index_unchecked_mut(index) = picked;
    }
}
