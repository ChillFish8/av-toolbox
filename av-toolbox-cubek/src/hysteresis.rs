use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use crate::dispatch::{launch_groups, row_stride_1d};
use crate::labels::{CountPlanes, KeepPlanes, LabelPlanes, count, keep, label};
use crate::shaders::analysis as analysis_shaders;
use crate::{DevicePlane, assert_plane, assert_plane_sized};

/// Every plane [hysteresis] touches, all one size.
#[derive(Debug, Clone, Copy)]
pub struct HysteresisPlanes<'a> {
    pub seeds_from: DevicePlane<'a>,
    pub region: DevicePlane<'a>,
    pub marks: DevicePlane<'a>,
    pub seeds: DevicePlane<'a>,
    pub labels: DevicePlane<'a>,
    pub counts: DevicePlane<'a>,
    pub kept: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct HysteresisMarkPush {
    samples: u32,
    words: u32,
    row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct HysteresisSpreadPush {
    samples: u32,
    row_stride: u32,
    peak: f32,
}

/// Keeps the 8-connected components of `region` that hold at least one seed.
///
/// A seed only counts where it is set in both `seeds_from` and `region`. A kept component becomes
/// `peak` in `output`, everything else 0.
pub fn hysteresis(client: &GpuClient, planes: HysteresisPlanes<'_>, peak: f32) -> Result<(), GpuError> {
    let width = planes.region.width();
    let height = planes.region.height();
    assert_plane(&planes.seeds_from, width, height, "hysteresis seeds_from");
    assert_plane(&planes.region, width, height, "hysteresis region");
    assert_plane_sized(&planes.marks, width, height, 1, "hysteresis marks");
    assert_plane_sized(&planes.seeds, width, height, 1, "hysteresis seeds");
    assert_plane_sized(&planes.labels, width, height, 4, "hysteresis labels");
    assert_plane_sized(&planes.counts, width, height, 4, "hysteresis counts");
    assert_plane_sized(&planes.kept, width, height, 1, "hysteresis kept");
    assert_plane(&planes.output, width, height, "hysteresis output");

    let samples = planes.region.samples();
    let words = samples.div_ceil(4);
    let max_workgroups = client.properties().max_workgroups;

    let region_kernel = &analysis_shaders::HYSTERESIS_MARK_REGION;
    let (region_groups, region_stride) = row_stride_1d(words, region_kernel.workgroup[0], max_workgroups);
    let region_push = HysteresisMarkPush {
        samples: samples as u32,
        words: words as u32,
        row_stride: region_stride,
    };
    let region_bindings = [planes.region.range(), planes.marks.range()];
    launch_groups(
        client,
        region_kernel,
        &[],
        &region_push,
        &region_bindings,
        region_groups,
    )?;

    let seeds_kernel = &analysis_shaders::HYSTERESIS_MARK_SEEDS;
    let (seeds_groups, seeds_stride) = row_stride_1d(words, seeds_kernel.workgroup[0], max_workgroups);
    let seeds_push = HysteresisMarkPush {
        samples: samples as u32,
        words: words as u32,
        row_stride: seeds_stride,
    };
    let seeds_bindings = [
        planes.seeds_from.range(),
        planes.region.range(),
        planes.seeds.range(),
    ];
    launch_groups(
        client,
        seeds_kernel,
        &[],
        &seeds_push,
        &seeds_bindings,
        seeds_groups,
    )?;

    let label_planes = LabelPlanes {
        marks: planes.marks,
        labels: planes.labels,
    };
    label(client, label_planes)?;

    let count_planes = CountPlanes {
        labels: planes.labels,
        marks: planes.seeds,
        counts: planes.counts,
    };
    count(client, count_planes)?;

    let keep_planes = KeepPlanes {
        labels: planes.labels,
        counts: planes.counts,
        output: planes.kept,
    };
    keep(client, keep_planes, 1)?;

    let spread_kernel = &analysis_shaders::HYSTERESIS_SPREAD_KEPT;
    let (spread_groups, spread_stride) = row_stride_1d(samples, spread_kernel.workgroup[0], max_workgroups);
    let spread_push = HysteresisSpreadPush {
        samples: samples as u32,
        row_stride: spread_stride,
        peak,
    };
    let spread_bindings = [planes.kept.range(), planes.output.range()];
    launch_groups(
        client,
        spread_kernel,
        &[],
        &spread_push,
        &spread_bindings,
        spread_groups,
    )
}
