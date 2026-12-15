use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ScaleOutPush {
    pub samples: u32,
    pub row_stride: u32,
    pub multi: f32,
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn scale_out(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ScaleOutPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let sample = unsafe { *input.index_unchecked(index as usize) };
    unsafe {
        *output.index_unchecked_mut(index as usize) = sample * push.multi;
    }
}
