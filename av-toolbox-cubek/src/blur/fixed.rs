use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::{FilterPlanes, Storage, capped_tile_workgroups};
use crate::dispatch::launch_groups;
use crate::shaders::blur as blur_shaders;
use crate::{Edge, assert_plane_sized};

/// The threads along a workgroup's rows.
pub(crate) const UNITS_ACROSS: u32 = 32;
/// The threads down a workgroup's columns.
pub(crate) const UNITS_DOWN: u32 = 8;
/// The outputs each thread writes down its column.
pub(crate) const OUTPUTS_DOWN: u32 = 8;
/// The width of the output tile a workgroup writes.
pub(crate) const TILE_WIDTH: u32 = UNITS_ACROSS;
/// The height of the output tile a workgroup writes.
pub(crate) const TILE_HEIGHT: u32 = UNITS_DOWN * OUTPUTS_DOWN;

/// A 3x3 blur.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum Smooth {
    /// `1 2 1 / 2 4 2 / 1 2 1` over 16.
    Binomial,
    /// Every weight 1, over 9.
    Box,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct FixedPush {
    width: u32,
    height: u32,
}

/// The workgroups covering a `width` by `height` plane, one tile each, capped at what every device allows.
pub(crate) fn fixed_workgroups(width: u32, height: u32) -> [u32; 3] {
    capped_tile_workgroups(width, height, TILE_WIDTH, TILE_HEIGHT)
}

fn assert_filter_planes(planes: &FilterPlanes<'_>, storage: Storage) {
    let width = planes.output.width();
    let height = planes.output.height();
    let bytes = storage.bytes();

    assert_plane_sized(&planes.input, width, height, bytes, "filter input");
    assert_plane_sized(&planes.output, width, height, bytes, "filter output");
}

/// Blurs `planes.input` into `planes.output` with a 3x3 kernel, reading past the edge as `edge` says.
///
/// Both planes hold samples of `storage`. The sums stay f32 either way.
pub fn smooth(
    client: &GpuClient,
    planes: FilterPlanes<'_>,
    smooth: Smooth,
    edge: Edge,
    storage: Storage,
) -> Result<(), GpuError> {
    assert_filter_planes(&planes, storage);

    let width = planes.output.width();
    let height = planes.output.height();
    let groups = fixed_workgroups(width, height);
    let push = FixedPush { width, height };
    let binomial = u32::from(smooth == Smooth::Binomial);
    let clamp = edge.as_spec();
    let spec = [binomial, clamp];
    let bindings = [planes.input.range(), planes.output.range()];
    let kernel = match storage {
        Storage::F32 => &blur_shaders::SMOOTH_F32,
        Storage::F16 => &blur_shaders::SMOOTH_F16,
    };

    launch_groups(client, kernel, &spec, &push, &bindings, groups)
}

/// The vertical `1 2 1` blur over 4, reading past the top and bottom as `edge` says.
///
/// Both planes hold samples of `storage`. The sums stay f32 either way.
pub fn vertical_121(
    client: &GpuClient,
    planes: FilterPlanes<'_>,
    edge: Edge,
    storage: Storage,
) -> Result<(), GpuError> {
    assert_filter_planes(&planes, storage);

    let width = planes.output.width();
    let height = planes.output.height();
    let groups = fixed_workgroups(width, height);
    let push = FixedPush { width, height };
    let spec = [edge.as_spec()];
    let bindings = [planes.input.range(), planes.output.range()];
    let kernel = match storage {
        Storage::F32 => &blur_shaders::VERTICAL_121_F32,
        Storage::F16 => &blur_shaders::VERTICAL_121_F16,
    };

    launch_groups(client, kernel, &spec, &push, &bindings, groups)
}
