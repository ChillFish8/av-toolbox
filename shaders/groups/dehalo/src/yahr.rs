use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::common::LinearPush;

#[spirv(compute(threads(256, 1, 1)))]
pub fn yahr_combine(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &LinearPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] clip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] detail: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] limited: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let slot = index as usize;
    let clip_value = unsafe { *clip.index_unchecked(slot) };
    let detail_value = unsafe { *detail.index_unchecked(slot) };
    let limited_value = unsafe { *limited.index_unchecked(slot) };
    let change = detail_value - limited_value;

    unsafe {
        *output.index_unchecked_mut(slot) = clip_value - change;
    }
}
