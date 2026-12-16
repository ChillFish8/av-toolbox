use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::common::{
    LinearPush,
    PlanePush,
    binomial_3x3_from_tile,
    load_tile_18x18,
    repair_mode13_from_tile,
};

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

#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup tile and storage buffers explicitly"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn smooth_binomial_diff(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &PlanePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] clip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] picked: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
    #[spirv(workgroup)] shared_picked: &mut [f32; 18 * 18],
) {
    load_tile_18x18(picked, push.width, push.height, wg_id, lid, shared_picked);
    workgroup_memory_barrier_with_group_sync();

    if gid.x >= push.width || gid.y >= push.height {
        return;
    }

    let slot = (gid.y * push.width + gid.x) as usize;
    let clip_value = unsafe { *clip.index_unchecked(slot) };
    let blurred = binomial_3x3_from_tile(shared_picked, lid.x + 1, lid.y + 1);

    unsafe {
        *output.index_unchecked_mut(slot) = clip_value - blurred;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup tile and storage buffers explicitly"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn repair13_yahr_combine(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &PlanePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] clip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] detail: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] warped_detail: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
    #[spirv(workgroup)] shared_warped: &mut [f32; 18 * 18],
) {
    load_tile_18x18(warped_detail, push.width, push.height, wg_id, lid, shared_warped);
    workgroup_memory_barrier_with_group_sync();

    if gid.x >= push.width || gid.y >= push.height {
        return;
    }

    let slot = (gid.y * push.width + gid.x) as usize;
    let clip_value = unsafe { *clip.index_unchecked(slot) };
    let detail_value = unsafe { *detail.index_unchecked(slot) };
    let limited_value = repair_mode13_from_tile(
        detail_value,
        shared_warped,
        lid.x + 1,
        lid.y + 1,
        gid.x,
        gid.y,
        push.width,
        push.height,
    );
    let change = detail_value - limited_value;

    unsafe {
        *output.index_unchecked_mut(slot) = clip_value - change;
    }
}
