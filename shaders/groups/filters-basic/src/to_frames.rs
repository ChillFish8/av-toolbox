use av_toolbox_shader_common::coords::linear_id_2d;
use av_toolbox_shader_common::packed::unpack_u8;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ToFramesPush {
    pub samples: u32,
    pub row_stride: u32,
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn share_of_peak(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ToFramesPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] mask: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let word = unsafe { *mask.index_unchecked((index >> 2) as usize) };
    let sample = unpack_u8(word, index & 3);

    unsafe {
        *output.index_unchecked_mut(index as usize) = sample as f32 / 255.0;
    }
}
