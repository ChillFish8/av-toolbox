use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use crate::dispatch::{launch_2d, launch_groups, row_stride_1d};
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
struct LabelsGridPush {
    width: u32,
    height: u32,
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
/// Unset pixels are labelled [UNSET].
pub fn label(client: &GpuClient, planes: LabelPlanes<'_>) -> Result<(), GpuError> {
    let width = planes.labels.width();
    let height = planes.labels.height();
    assert_plane_sized(&planes.marks, width, height, 1, "label marks");
    assert_plane_sized(&planes.labels, width, height, 4, "label labels");

    let grid_push = LabelsGridPush { width, height };
    let pair_bindings = [planes.marks.range(), planes.labels.range()];

    let tile_kernel = &analysis_shaders::LABELS_TILE_LOCAL;
    launch_2d(
        client,
        tile_kernel,
        &[],
        &grid_push,
        &pair_bindings,
        width,
        height,
    )?;

    if height > 16 {
        let seam_kernel = &analysis_shaders::LABELS_MERGE_H_SEAMS;
        let seam_groups = [
            width.div_ceil(seam_kernel.workgroup[0]),
            height.div_ceil(16) - 1,
            1,
        ];
        launch_groups(client, seam_kernel, &[], &grid_push, &pair_bindings, seam_groups)?;
    }

    if width > 16 {
        let seam_kernel = &analysis_shaders::LABELS_MERGE_V_SEAMS;
        let seam_groups = [
            height.div_ceil(seam_kernel.workgroup[0]),
            width.div_ceil(16) - 1,
            1,
        ];
        launch_groups(client, seam_kernel, &[], &grid_push, &pair_bindings, seam_groups)?;
    }

    if width > 16 || height > 16 {
        let samples = planes.labels.samples();
        let max_workgroups = client.properties().max_workgroups;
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
        )?;
    }

    Ok(())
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
