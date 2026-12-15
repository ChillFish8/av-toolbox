use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ElementwisePush {
    pub samples: u32,
    pub row_stride: u32,
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn subtract(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ElementwisePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] maximum: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let max_value = unsafe { *maximum.index_unchecked(index as usize) };
    let min_value = unsafe { *output.index_unchecked(index as usize) };

    unsafe {
        *output.index_unchecked_mut(index as usize) = max_value - min_value;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn join_maximum(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ElementwisePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] first: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] second: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let first_value = unsafe { *first.index_unchecked(index as usize) };
    let second_value = unsafe { *second.index_unchecked(index as usize) };

    unsafe {
        *output.index_unchecked_mut(index as usize) = first_value.max(second_value);
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn excess_over(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ElementwisePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] first: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] second: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let first_value = unsafe { *first.index_unchecked(index as usize) };
    let second_value = unsafe { *second.index_unchecked(index as usize) };

    unsafe {
        *output.index_unchecked_mut(index as usize) = (first_value - second_value).max(0.0);
    }
}
