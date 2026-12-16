use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::{MotionField, assert_field, assert_whole_pel_field};
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::shaders::motion as motion_shaders;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ChainPush {
    step: u32,
    across: u32,
    down: u32,
    blocks: u32,
    row_stride: u32,
}

/// Joins `first`, the field from frame `a` to `b`, with `second`, from `b` to `c`, into a seed from `a`
/// to `c` in `seed`'s vectors.
///
/// Each block follows `first` from its centre, then adds the vector of the block of `second` it lands
/// in. All three fields share one grid and hold whole pixel vectors, so each has `pel` 1.
pub fn chain(
    client: &GpuClient,
    first: &MotionField<'_>,
    second: &MotionField<'_>,
    seed: &MotionField<'_>,
) -> Result<(), GpuError> {
    assert_field(first);
    assert_field(second);
    assert_field(seed);
    assert_whole_pel_field(first, "chain");
    assert_whole_pel_field(second, "chain");
    assert_whole_pel_field(seed, "chain");
    assert_eq!(
        first.grid, seed.grid,
        "the first field's grid differs from the seed's"
    );
    assert_eq!(
        second.grid, seed.grid,
        "the second field's grid differs from the seed's"
    );

    let grid = &seed.grid;
    let blocks = grid.blocks();
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(blocks, motion_shaders::CHAIN.workgroup[0], max_workgroups);
    let push = ChainPush {
        step: grid.step,
        across: grid.across,
        down: grid.down,
        blocks: blocks as u32,
        row_stride,
    };
    let bindings = [
        first.planes.vectors.range(),
        second.planes.vectors.range(),
        seed.planes.vectors.range(),
    ];

    launch_groups(client, &motion_shaders::CHAIN, &[], &push, &bindings, groups)
}
