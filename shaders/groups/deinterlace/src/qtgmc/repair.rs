use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct RepairBlendPush {
    pub samples: u32,
    pub row_stride: u32,
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn repair_blend(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &RepairBlendPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] original: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] rebuilt: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] mask: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
) {
    let position = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let index = position as usize;
    let kept = unsafe { *original.index_unchecked(index) };
    let rebuilt_sample = unsafe { *rebuilt.index_unchecked(index) };
    let mask_sample = unsafe { *mask.index_unchecked(index) };
    let blended = kept + (rebuilt_sample - kept) * mask_sample;

    unsafe {
        *output.index_unchecked_mut(index) = blended;
    }
}
