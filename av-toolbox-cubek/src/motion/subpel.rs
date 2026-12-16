use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::search::assert_pyramids;
use super::{MotionField, Pyramid, assert_field, assert_whole_pel_field};
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::shaders::motion as motion_shaders;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct HalfPelPush {
    width: u32,
    height: u32,
    blksize: u32,
    step: u32,
    across: u32,
    blocks: u32,
    row_stride: u32,
}

/// Refines the whole pixel vectors in `field` to half pixels at full resolution.
///
/// Each vector is doubled, then moved by up to one half pixel in each direction to the position that
/// matches best. `vectors` is replaced with the result in half pixels and `sads` with its SAD. The
/// confidence is left as the whole pixel search wrote it. `field` must have `pel` 1, and its planes
/// are then a field with `pel` 2.
///
/// On a chained field, run it after [refine_seed](crate::motion::refine_seed).
pub fn refine_half_pel(
    client: &GpuClient,
    centre: &Pyramid<'_>,
    neighbour: &Pyramid<'_>,
    field: &MotionField<'_>,
) -> Result<(), GpuError> {
    assert_pyramids(centre, neighbour, 1);
    assert_field(field);
    assert_whole_pel_field(field, "refine_half_pel");

    let grid = &field.grid;
    let blocks = grid.blocks();
    let centre_plane = centre.levels[0];
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(
        blocks,
        motion_shaders::REFINE_HALF_PEL.workgroup[0],
        max_workgroups,
    );
    let push = HalfPelPush {
        width: centre_plane.width(),
        height: centre_plane.height(),
        blksize: grid.blksize,
        step: grid.step,
        across: grid.across,
        blocks: blocks as u32,
        row_stride,
    };
    let bindings = [
        centre_plane.range(),
        neighbour.levels[0].range(),
        field.planes.vectors.range(),
        field.planes.sads.range(),
    ];

    launch_groups(
        client,
        &motion_shaders::REFINE_HALF_PEL,
        &[],
        &push,
        &bindings,
        groups,
    )
}
