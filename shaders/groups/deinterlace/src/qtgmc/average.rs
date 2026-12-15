use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct WeightedSumPush {
    pub samples: u32,
    pub row_stride: u32,
    pub w0: f32,
    pub w1: f32,
    pub w2: f32,
    pub w3: f32,
    pub w4: f32,
}

#[spirv(compute(threads(256, 1, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "weighted_sum binds up to 5 input planes"
)]
pub fn weighted_sum(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(spec_constant(id = 0, default = 1))] count: u32,
    #[spirv(push_constant)] push: &WeightedSumPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] plane0: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] plane1: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] plane2: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] plane3: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] plane4: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] output: &mut [f32],
) {
    let position = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let index = position as usize;
    let mut total = 0.0f32;
    if count >= 1 {
        total += unsafe { *plane0.index_unchecked(index) } * push.w0;
    }
    if count >= 2 {
        total += unsafe { *plane1.index_unchecked(index) } * push.w1;
    }
    if count >= 3 {
        total += unsafe { *plane2.index_unchecked(index) } * push.w2;
    }
    if count >= 4 {
        total += unsafe { *plane3.index_unchecked(index) } * push.w3;
    }
    if count >= 5 {
        total += unsafe { *plane4.index_unchecked(index) } * push.w4;
    }

    unsafe {
        *output.index_unchecked_mut(index) = total;
    }
}
