use av_toolbox_cubek::DevicePlane;
use av_toolbox_gpu::{FrameContext, GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use crate::dispatch::{launch_groups, row_stride_1d};
use crate::shaders::lines as lines_shaders;
use crate::sizing::Scratch;

/// Tiles across and down the grid.
const TILES: u32 = 8;

/// How many levels a sample is binned into.
const LEVELS: u32 = 256;

/// [LEVELS] as a float, for spreading clipped counts.
const LEVEL_COUNT: f32 = LEVELS as f32;

#[derive(Debug, Clone, Copy)]
pub(super) struct EqualiseLightPlanes<'a> {
    pub(super) denoised: DevicePlane<'a>,
    pub(super) blurred: DevicePlane<'a>,
    pub(super) output: DevicePlane<'a>,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ClaheTablesPush {
    width: u32,
    height: u32,
    tile_width: u32,
    tile_height: u32,
    limit: f32,
    tile_samples: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct EqualiseFromLightPush {
    samples: u32,
    width: u32,
    tile_width: u32,
    tile_height: u32,
    row_stride: u32,
}

/// Divides `denoised` by `blurred` lighting and equalises contrast tile by tile.
///
/// The image is split into an 8 by 8 grid of equal tiles, extended with reflect-101 samples on the
/// right and bottom until each side divides by the grid. Each tile's histogram is clipped at `clip`
/// times its average bin, rounded down and at least 1.
pub(super) fn equalise_from_light(
    client: &GpuClient,
    context: &FrameContext,
    planes: EqualiseLightPlanes<'_>,
    clip: f32,
) -> Result<(), GpuError> {
    let width = planes.denoised.width();
    let height = planes.denoised.height();
    let samples = planes.denoised.samples();
    let tile_width = width.div_ceil(TILES);
    let tile_height = height.div_ceil(TILES);
    let tile_samples = (tile_width * tile_height) as f32;
    let limit = (clip * tile_samples / LEVEL_COUNT).floor().max(1.0);

    let entries = (TILES * TILES * LEVELS) as usize;
    let tables = Scratch::line::<f32>(context, entries);
    let max_workgroups = client.properties().max_workgroups;

    let tables_kernel = &lines_shaders::CLAHE_TABLES_FROM_LIGHT;
    let tables_push = ClaheTablesPush {
        width,
        height,
        tile_width,
        tile_height,
        limit,
        tile_samples,
    };
    let tables_bindings = [
        planes.denoised.range(),
        planes.blurred.range(),
        tables.plane().range(),
    ];
    launch_groups(
        client,
        tables_kernel,
        &[],
        &tables_push,
        &tables_bindings,
        [TILES * TILES, 1, 1],
    )?;

    let equalise_kernel = &lines_shaders::EQUALISE_FROM_LIGHT;
    let (equalise_groups, equalise_stride) =
        row_stride_1d(samples, equalise_kernel.workgroup[0], max_workgroups);
    let equalise_push = EqualiseFromLightPush {
        samples: samples as u32,
        width,
        tile_width,
        tile_height,
        row_stride: equalise_stride,
    };
    let equalise_bindings = [
        planes.denoised.range(),
        planes.blurred.range(),
        tables.plane().range(),
        planes.output.range(),
    ];
    launch_groups(
        client,
        equalise_kernel,
        &[],
        &equalise_push,
        &equalise_bindings,
        equalise_groups,
    )
}
