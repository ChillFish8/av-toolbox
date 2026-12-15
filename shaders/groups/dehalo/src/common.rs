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

#[repr(C)]
#[derive(Copy, Clone)]
pub struct MergeMaskedPush {
    pub samples: u32,
    pub row_stride: u32,
    pub peak: f32,
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn merge_masked(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &MergeMaskedPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] clip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] filtered: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] mask: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let slot = index as usize;
    let value = unsafe { *clip.index_unchecked(slot) };
    let target = unsafe { *filtered.index_unchecked(slot) };
    let weight = unsafe { *mask.index_unchecked(slot) };
    let change = target - value;
    let merged = value + change * weight / push.peak;

    unsafe {
        *output.index_unchecked_mut(slot) = merged;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn difference(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &LinearPush,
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
        *output.index_unchecked_mut(slot) = left - right;
    }
}
