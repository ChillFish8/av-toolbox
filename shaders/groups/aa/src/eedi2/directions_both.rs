use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::directions::{
    CleanDirectionsPush,
    DirectionMapPush,
    GAP_DIR_TILE_LEN,
    RAW_EDGES_LEN,
    RAW_IN_LEN,
    RawDirectionsPush,
    VOTE_TILE_LEN,
    clean_directions_body,
    expand_directions_body,
    expand_gaps_body,
    filter_directions_body,
    filter_gaps_body,
    gap_directions_body,
    raw_directions_body,
};

#[spirv(compute(threads(128, 1, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds both fields' buffers and workgroup scratch"
)]
pub fn eedi2_raw_directions_both_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &RawDirectionsPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] even_edges: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] even_directions: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] odd_edges: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] odd_directions: &mut [f32],
    #[spirv(workgroup)] shared_in: &mut [f32; RAW_IN_LEN],
    #[spirv(workgroup)] shared_edges: &mut [u32; RAW_EDGES_LEN],
    #[spirv(workgroup)] shared_active: &mut [u32; 1],
) {
    if wg_id.z == 0 {
        raw_directions_body(
            wg_id,
            lid,
            push,
            0,
            input,
            even_edges,
            even_directions,
            shared_in,
            shared_edges,
            shared_active,
        );
    } else {
        raw_directions_body(
            wg_id,
            lid,
            push,
            1,
            input,
            odd_edges,
            odd_directions,
            shared_in,
            shared_edges,
            shared_active,
        );
    }
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds both fields' buffers and tile"
)]
pub fn eedi2_filter_directions_both_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &DirectionMapPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] even_source: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] even_edges: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] even_destination: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] odd_source: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] odd_edges: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] odd_destination: &mut [f32],
    #[spirv(workgroup)] tile: &mut [f32; VOTE_TILE_LEN],
) {
    if wg_id.z == 0 {
        filter_directions_body(wg_id, lid, push, even_source, even_edges, even_destination, tile);
    } else {
        filter_directions_body(wg_id, lid, push, odd_source, odd_edges, odd_destination, tile);
    }
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds both fields' buffers and tile"
)]
pub fn eedi2_expand_directions_both_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &DirectionMapPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] even_source: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] even_edges: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] even_destination: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] odd_source: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] odd_edges: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] odd_destination: &mut [f32],
    #[spirv(workgroup)] tile: &mut [f32; VOTE_TILE_LEN],
) {
    if wg_id.z == 0 {
        expand_directions_body(wg_id, lid, push, even_source, even_edges, even_destination, tile);
    } else {
        expand_directions_body(wg_id, lid, push, odd_source, odd_edges, odd_destination, tile);
    }
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds both fields' buffers"
)]
pub fn eedi2_clean_directions_both_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &CleanDirectionsPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] even_source: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] even_edges: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] even_destination: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] odd_source: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] odd_edges: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] odd_destination: &mut [f32],
) {
    if wg_id.z == 0 {
        clean_directions_body(gid, push, even_source, even_edges, even_destination);
    } else {
        clean_directions_body(gid, push, odd_source, odd_edges, odd_destination);
    }
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds both fields' buffers and tile"
)]
pub fn eedi2_gap_directions_both_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &DirectionMapPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] even_directions: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] even_edges: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] even_gaps: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] odd_directions: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] odd_edges: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] odd_gaps: &mut [f32],
    #[spirv(workgroup)] tile: &mut [f32; GAP_DIR_TILE_LEN],
) {
    if wg_id.z == 0 {
        gap_directions_body(wg_id, lid, push, even_directions, even_edges, even_gaps, tile);
    } else {
        gap_directions_body(wg_id, lid, push, odd_directions, odd_edges, odd_gaps, tile);
    }
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds both fields' buffers and tile"
)]
pub fn eedi2_filter_gaps_both_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &DirectionMapPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] even_source: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] even_edges: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] even_destination: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] odd_source: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] odd_edges: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] odd_destination: &mut [f32],
    #[spirv(workgroup)] tile: &mut [f32; VOTE_TILE_LEN],
) {
    if wg_id.z == 0 {
        filter_gaps_body(wg_id, lid, push, even_source, even_edges, even_destination, tile);
    } else {
        filter_gaps_body(wg_id, lid, push, odd_source, odd_edges, odd_destination, tile);
    }
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds both fields' buffers and tile"
)]
pub fn eedi2_expand_gaps_both_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &DirectionMapPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] even_source: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] even_edges: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] even_destination: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] odd_source: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] odd_edges: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] odd_destination: &mut [f32],
    #[spirv(workgroup)] tile: &mut [f32; VOTE_TILE_LEN],
) {
    if wg_id.z == 0 {
        expand_gaps_body(wg_id, lid, push, even_source, even_edges, even_destination, tile);
    } else {
        expand_gaps_body(wg_id, lid, push, odd_source, odd_edges, odd_destination, tile);
    }
}
