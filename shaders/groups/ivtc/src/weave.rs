use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct WeavePush {
    pub samples: u32,
    pub width: u32,
    pub matching_parity: u32,
    pub row_stride: u32,
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn weave(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &WeavePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] matching: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] other: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
) {
    let position = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let row = position / push.width;
    let index = position as usize;
    let value = if row % 2 == push.matching_parity {
        unsafe { *matching.index_unchecked(index) }
    } else {
        unsafe { *other.index_unchecked(index) }
    };

    unsafe {
        *output.index_unchecked_mut(index) = value;
    }
}
