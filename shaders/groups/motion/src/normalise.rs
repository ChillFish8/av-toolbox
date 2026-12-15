use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct NormalisePush {
    pub samples: u32,
    pub row_stride: u32,
    pub black: f32,
    pub inverse_range: f32,
    pub stretch: f32,
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn normalise(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &NormalisePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let sample = unsafe { *input.index_unchecked(index as usize) };
    let stretched = (sample - push.black) * push.inverse_range;
    let clamped = stretched.clamp(0.0, 1.0);
    unsafe {
        *output.index_unchecked_mut(index as usize) = clamped * push.stretch;
    }
}
