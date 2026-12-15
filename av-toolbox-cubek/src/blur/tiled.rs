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

const fn loaded_width(radius: u32) -> u32 {
    let bordered = TILE_WIDTH + 2 * radius;

    bordered.div_ceil(UNITS_ACROSS) * UNITS_ACROSS
}

const fn loaded_height(radius: u32) -> u32 {
    let bordered = TILE_HEIGHT + 2 * radius;

    bordered.div_ceil(UNITS_DOWN) * UNITS_DOWN
}

const fn shared_bytes(radius: u32) -> u32 {
    let loaded_width = loaded_width(radius);
    let loaded_height = loaded_height(radius);
    let samples = loaded_width * loaded_height + TILE_WIDTH * loaded_height + (2 * radius + 1);

    samples * size_of::<f32>() as u32
}

const _: () = assert!(shared_bytes(TILED_MAX_RADIUS) <= MAX_SHARED_BYTES);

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
    let groups =
        tile_workgroups(width, height).expect("the plane should fit the tiled blur's workgroup count");
    let push = TiledPush {
        width,
        height,
        radius,
    };
    let spec = [edge.as_spec()];
    let bindings = [planes.input.range(), weights, planes.output.range()];
    let kernel = match storage {
        Storage::F32 => &blur_shaders::BLUR_TILED_F32,
        Storage::F16 => &blur_shaders::BLUR_TILED_F16,
    };

    launch_groups(client, kernel, &spec, &push, &bindings, groups)
}
