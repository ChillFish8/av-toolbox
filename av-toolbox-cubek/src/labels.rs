use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use crate::dispatch::{launch_groups, row_stride_1d};
use crate::shaders::analysis as analysis_shaders;
use crate::{DevicePlane, assert_plane_sized};

/// The label of a pixel that is not set.
pub const UNSET: u32 = u32::MAX;

#[derive(Debug, Clone, Copy)]
pub struct LabelPlanes<'a> {
    pub marks: DevicePlane<'a>,
    pub labels: DevicePlane<'a>,
}

#[derive(Debug, Clone, Copy)]
pub struct CountPlanes<'a> {
    pub labels: DevicePlane<'a>,
    pub marks: DevicePlane<'a>,
    pub counts: DevicePlane<'a>,
}

#[derive(Debug, Clone, Copy)]
pub struct KeepPlanes<'a> {
    pub labels: DevicePlane<'a>,
    pub counts: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct LabelsCountPush {
    samples: u32,
    row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct LabelsMergePush {
    samples: u32,
    row_stride: u32,
    width: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct LabelsKeepPush {
    samples: u32,
    words: u32,
    row_stride: u32,
    minimum: u32,
}

fn clear(client: &GpuClient, plane: DevicePlane<'_>) -> Result<(), GpuError> {
    let samples = plane.samples();
    let kernel = &analysis_shaders::LABELS_CLEAR_U32;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = LabelsCountPush {
        samples: samples as u32,
        row_stride,
    };
    let bindings = [plane.range()];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}

/// Labels every 8-connected component of the set marks with the smallest index inside it.
///
/// Unset pixels are labelled [UNSET]. It runs a fixed three launches whatever the marks hold.
pub fn label(client: &GpuClient, planes: LabelPlanes<'_>) -> Result<(), GpuError> {
    let width = planes.labels.width();
    let height = planes.labels.height();
    assert_plane_sized(&planes.marks, width, height, 1, "label marks");
    assert_plane_sized(&planes.labels, width, height, 4, "label labels");

    let samples = planes.labels.samples();
    let max_workgroups = client.properties().max_workgroups;

    let seed_kernel = &analysis_shaders::LABELS_SEED;
    let (seed_groups, seed_stride) = row_stride_1d(samples, seed_kernel.workgroup[0], max_workgroups);
    let seed_push = LabelsCountPush {
        samples: samples as u32,
        row_stride: seed_stride,
    };
    let seed_bindings = [planes.marks.range(), planes.labels.range()];
    launch_groups(client, seed_kernel, &[], &seed_push, &seed_bindings, seed_groups)?;

    let merge_kernel = &analysis_shaders::LABELS_MERGE;
    let (merge_groups, merge_stride) = row_stride_1d(samples, merge_kernel.workgroup[0], max_workgroups);
    let merge_push = LabelsMergePush {
        samples: samples as u32,
        row_stride: merge_stride,
        width,
    };
    let merge_bindings = [planes.marks.range(), planes.labels.range()];
    launch_groups(
        client,
        merge_kernel,
        &[],
        &merge_push,
        &merge_bindings,
        merge_groups,
    )?;

    let compress_kernel = &analysis_shaders::LABELS_COMPRESS;
    let (compress_groups, compress_stride) =
        row_stride_1d(samples, compress_kernel.workgroup[0], max_workgroups);
    let compress_push = LabelsCountPush {
        samples: samples as u32,
        row_stride: compress_stride,
    };
    let compress_bindings = [planes.labels.range()];
    launch_groups(
        client,
        compress_kernel,
        &[],
        &compress_push,
        &compress_bindings,
        compress_groups,
    )
}

/// Counts, per label, the pixels whose mark is set.
pub fn count(client: &GpuClient, planes: CountPlanes<'_>) -> Result<(), GpuError> {
    let width = planes.labels.width();
    let height = planes.labels.height();
    assert_plane_sized(&planes.labels, width, height, 4, "count labels");
    assert_plane_sized(&planes.marks, width, height, 1, "count marks");
    assert_plane_sized(&planes.counts, width, height, 4, "count counts");

    clear(client, planes.counts)?;

    let samples = planes.labels.samples();
    let kernel = &analysis_shaders::LABELS_COUNT_MARKED;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = LabelsCountPush {
        samples: samples as u32,
        row_stride,
    };
    let bindings = [planes.labels.range(), planes.marks.range(), planes.counts.range()];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}

/// Selects the pixels whose label counted at least `minimum`.
pub fn keep(client: &GpuClient, planes: KeepPlanes<'_>, minimum: u32) -> Result<(), GpuError> {
    let width = planes.output.width();
    let height = planes.output.height();
    assert_plane_sized(&planes.labels, width, height, 4, "keep labels");
    assert_plane_sized(&planes.counts, width, height, 4, "keep counts");
    assert_plane_sized(&planes.output, width, height, 1, "keep output");

    let samples = planes.output.samples();
    let words = samples.div_ceil(4);
    let kernel = &analysis_shaders::LABELS_KEEP_COUNTED;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(words, kernel.workgroup[0], max_workgroups);
    let push = LabelsKeepPush {
        samples: samples as u32,
        words: words as u32,
        row_stride,
        minimum,
    };
    let bindings = [
        planes.labels.range(),
        planes.counts.range(),
        planes.output.range(),
    ];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}
