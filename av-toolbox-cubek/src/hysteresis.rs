use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use crate::dispatch::{launch_groups, row_stride_1d};
use crate::labels::{LabelPlanes, label};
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
struct HysteresisSeedPush {
    samples: u32,
    row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct HysteresisApplyPush {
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

    let mark_kernel = &analysis_shaders::HYSTERESIS_MARK_REGION_AND_CLEAR;
    let (mark_groups, mark_stride) = row_stride_1d(words, mark_kernel.workgroup[0], max_workgroups);
    let mark_push = HysteresisMarkPush {
        samples: samples as u32,
        words: words as u32,
        row_stride: mark_stride,
    };
    let mark_bindings = [planes.region.range(), planes.marks.range(), planes.counts.range()];
    launch_groups(client, mark_kernel, &[], &mark_push, &mark_bindings, mark_groups)?;

    let label_planes = LabelPlanes {
        marks: planes.marks,
        labels: planes.labels,
    };
    label(client, label_planes)?;

    let seed_kernel = &analysis_shaders::HYSTERESIS_MARK_SEEDED_ROOTS;
    let (seed_groups, seed_stride) = row_stride_1d(samples, seed_kernel.workgroup[0], max_workgroups);
    let seed_push = HysteresisSeedPush {
        samples: samples as u32,
        row_stride: seed_stride,
    };
    let seed_bindings = [
        planes.labels.range(),
        planes.seeds_from.range(),
        planes.region.range(),
        planes.counts.range(),
    ];
    launch_groups(client, seed_kernel, &[], &seed_push, &seed_bindings, seed_groups)?;

    let apply_kernel = &analysis_shaders::HYSTERESIS_APPLY_KEPT;
    let (apply_groups, apply_stride) = row_stride_1d(samples, apply_kernel.workgroup[0], max_workgroups);
    let apply_push = HysteresisApplyPush {
        samples: samples as u32,
        row_stride: apply_stride,
        peak,
    };
    let apply_bindings = [
        planes.labels.range(),
        planes.counts.range(),
        planes.output.range(),
    ];
    launch_groups(
        client,
        apply_kernel,
        &[],
        &apply_push,
        &apply_bindings,
        apply_groups,
    )
}
