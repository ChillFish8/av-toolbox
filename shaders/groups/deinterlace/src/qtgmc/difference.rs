use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ClampedDifferencePush {
    pub samples: u32,
    pub row_stride: u32,
    pub lowest: f32,
    pub highest: f32,
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn clamped_difference(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ClampedDifferencePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] first: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] second: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
) {
    let position = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let index = position as usize;
    let difference = unsafe { *first.index_unchecked(index) } - unsafe { *second.index_unchecked(index) };
    let clamped = difference.clamp(push.lowest, push.highest);

    unsafe {
        *output.index_unchecked_mut(index) = clamped;
    }
}
