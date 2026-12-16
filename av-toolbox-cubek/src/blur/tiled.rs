use av_toolbox_gpu::{BufferRange, GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::{FilterPlanes, MAX_SHARED_BYTES, MAX_WORKGROUPS_PER_AXIS, Storage, TILED_MAX_RADIUS};
use crate::Edge;
use crate::dispatch::launch_groups;
use crate::shaders::blur as blur_shaders;

const UNITS_ACROSS: u32 = 16;
const UNITS_DOWN: u32 = 16;
const OUTPUTS_ACROSS: u32 = 2;
const OUTPUTS_DOWN: u32 = 2;
const TILE_WIDTH: u32 = UNITS_ACROSS * OUTPUTS_ACROSS;
const TILE_HEIGHT: u32 = UNITS_DOWN * OUTPUTS_DOWN;
const ACROSS_STRIDE: u32 = TILE_WIDTH | 1;

const SMALL_TILE_HEIGHT: u32 = UNITS_DOWN;
const SMALL_TILED_MAX_RADIUS: u32 = 4;

const fn shared_bytes(tile_height: u32, radius: u32) -> u32 {
    let loaded_stride = (TILE_WIDTH + 2 * radius) | 1;
    let loaded_height = tile_height + 2 * radius;
    let samples = loaded_stride * loaded_height + ACROSS_STRIDE * loaded_height + (2 * radius + 1);

    samples * size_of::<f32>() as u32
}

const _: () = assert!(shared_bytes(TILE_HEIGHT, TILED_MAX_RADIUS) <= MAX_SHARED_BYTES);
const _: () = assert!(shared_bytes(SMALL_TILE_HEIGHT, SMALL_TILED_MAX_RADIUS) <= MAX_SHARED_BYTES);

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct TiledPush {
    width: u32,
    height: u32,
    radius: u32,
}

/// The workgroups giving each output tile of a `width` by `height` plane a workgroup of its own.
///
/// It is `None` when a plane needs more workgroups along an axis than every device allows.
pub(super) fn tile_workgroups(width: u32, height: u32) -> Option<[u32; 3]> {
    let tiles_across = width.div_ceil(TILE_WIDTH);
    let tiles_down = height.div_ceil(TILE_HEIGHT);
    if tiles_across > MAX_WORKGROUPS_PER_AXIS || tiles_down > MAX_WORKGROUPS_PER_AXIS {
        return None;
    }

    Some([tiles_across, tiles_down, 1])
}

/// Blurs `planes.input` into `planes.output` in one dispatch, one output tile a workgroup.
///
/// It reads past the edge as `edge` says. It panics when the plane needs more workgroups than
/// [tile_workgroups](crate::blur::tiled::tile_workgroups) allows.
pub(super) fn blur_tiled(
    client: &GpuClient,
    weights: BufferRange<'_>,
    planes: FilterPlanes<'_>,
    radius: u32,
    edge: Edge,
    storage: Storage,
) -> Result<(), GpuError> {
    let width = planes.output.width();
    let height = planes.output.height();
    let regular_groups =
        tile_workgroups(width, height).expect("the plane should fit the tiled blur's workgroup count");
    let small_tiles_down = height.div_ceil(SMALL_TILE_HEIGHT);
    let use_small = radius <= SMALL_TILED_MAX_RADIUS && small_tiles_down <= MAX_WORKGROUPS_PER_AXIS;
    let groups = if use_small {
        [regular_groups[0], small_tiles_down, 1]
    } else {
        regular_groups
    };
    let push = TiledPush {
        width,
        height,
        radius,
    };
    let spec = [edge.as_spec()];
    let bindings = [planes.input.range(), weights, planes.output.range()];
    let kernel = match (use_small, storage) {
        (true, Storage::F32) => &blur_shaders::BLUR_TILED_SMALL_F32,
        (true, Storage::F16) => &blur_shaders::BLUR_TILED_SMALL_F16,
        (false, Storage::F32) => &blur_shaders::BLUR_TILED_F32,
        (false, Storage::F16) => &blur_shaders::BLUR_TILED_F16,
    };

    launch_groups(client, kernel, &spec, &push, &bindings, groups)
}
