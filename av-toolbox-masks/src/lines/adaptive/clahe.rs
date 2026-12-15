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
pub(super) struct EqualisePlanes<'a> {
    pub(super) input: DevicePlane<'a>,
    pub(super) output: DevicePlane<'a>,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ClearHistogramsPush {
    entries: u32,
    row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct CountLevelsPush {
    width: u32,
    height: u32,
    tile_width: u32,
    tile_height: u32,
    row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct BuildTablesPush {
    limit: f32,
    tile_samples: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct EqualiseSamplesPush {
    samples: u32,
    width: u32,
    tile_width: u32,
    tile_height: u32,
    row_stride: u32,
}

/// Equalises contrast tile by tile.
///
/// The image is split into an 8 by 8 grid of equal tiles, extended with reflect-101 samples on the
/// right and bottom until each side divides by the grid. Each tile's histogram is clipped at `clip`
/// times its average bin, rounded down and at least 1.
pub(super) fn equalise(
    client: &GpuClient,
    context: &FrameContext,
    planes: EqualisePlanes<'_>,
    clip: f32,
) -> Result<(), GpuError> {
    let width = planes.input.width();
    let height = planes.input.height();
    let samples = planes.input.samples();
    let tile_width = width.div_ceil(TILES);
    let tile_height = height.div_ceil(TILES);
    let extended_samples = (tile_width * TILES * tile_height * TILES) as usize;
    let tile_samples = (tile_width * tile_height) as f32;
    let limit = (clip * tile_samples / LEVEL_COUNT).floor().max(1.0);

    let entries = (TILES * TILES * LEVELS) as usize;
    let histograms = Scratch::line::<u32>(context, entries);
    let tables = Scratch::line::<f32>(context, entries);
    let max_workgroups = client.properties().max_workgroups;

    let clear_kernel = &lines_shaders::CLEAR_HISTOGRAMS;
    let (clear_groups, clear_stride) = row_stride_1d(entries, clear_kernel.workgroup[0], max_workgroups);
    let clear_push = ClearHistogramsPush {
        entries: entries as u32,
        row_stride: clear_stride,
    };
    let clear_bindings = [histograms.plane().range()];
    launch_groups(
        client,
        clear_kernel,
        &[],
        &clear_push,
        &clear_bindings,
        clear_groups,
    )?;

    let count_kernel = &lines_shaders::COUNT_LEVELS;
    let (count_groups, count_stride) =
        row_stride_1d(extended_samples, count_kernel.workgroup[0], max_workgroups);
    let count_push = CountLevelsPush {
        width,
        height,
        tile_width,
        tile_height,
        row_stride: count_stride,
    };
    let count_bindings = [planes.input.range(), histograms.plane().range()];
    launch_groups(
        client,
        count_kernel,
        &[],
        &count_push,
        &count_bindings,
        count_groups,
    )?;

    let build_kernel = &lines_shaders::BUILD_TABLES;
    let build_push = BuildTablesPush { limit, tile_samples };
    let build_bindings = [histograms.plane().range(), tables.plane().range()];
    launch_groups(client, build_kernel, &[], &build_push, &build_bindings, [1, 1, 1])?;

    let equalise_kernel = &lines_shaders::EQUALISE_SAMPLES;
    let (equalise_groups, equalise_stride) =
        row_stride_1d(samples, equalise_kernel.workgroup[0], max_workgroups);
    let equalise_push = EqualiseSamplesPush {
        samples: samples as u32,
        width,
        tile_width,
        tile_height,
        row_stride: equalise_stride,
    };
    let equalise_bindings = [
        planes.input.range(),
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
