use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct MergeFieldsPush {
    pub samples: u32,
    pub row_stride: u32,
}

#[spirv(compute(threads(256)))]
pub fn merge_fields_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &MergeFieldsPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] first: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] second: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
) {
    let position = linear_id_2d(gid.x, gid.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let index = position as usize;
    let first_sample = unsafe { *first.index_unchecked(index) };
    let second_sample = unsafe { *second.index_unchecked(index) };
    let total = first_sample + second_sample + 1.0;
    let averaged = (total * 0.5).floor();
    unsafe {
        *output.index_unchecked_mut(index) = averaged;
    }
}
