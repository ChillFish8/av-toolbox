use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use crate::dispatch::{launch_groups, row_stride_1d};
use crate::shaders::ivtc as shader;
use crate::{DevicePlane, assert_plane};

/// How many columns one partial sum covers.
///
/// A sum of 1024 values, each up to 6 × 65535 = 393 210, still fits a `u32`.
pub const SEGMENT: u32 = 1024;

/// How many partial sums cover one row `width` samples across.
pub const fn segments(width: u32) -> u32 {
    width.div_ceil(SEGMENT)
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct DifferenceSumsPush {
    units: u32,
    width: u32,
    segments: u32,
    row_stride: u32,
}

/// The planes one difference sum reads and the partial sums it writes.
///
/// `sums` holds `height * segments(width)` `u32` values, row by row.
#[derive(Debug, Clone, Copy)]
pub struct DifferencePlanes<'a> {
    pub first: DevicePlane<'a>,
    pub second: DevicePlane<'a>,
    pub sums: DevicePlane<'a>,
}

/// Sums `|first - second|` over every [SEGMENT] columns of every row.
pub fn difference_sums(client: &GpuClient, planes: DifferencePlanes<'_>) -> Result<(), GpuError> {
    let width = planes.first.width();
    let height = planes.first.height();
    assert_plane(&planes.first, width, height, "first");
    assert_plane(&planes.second, width, height, "second");

    let segment_count = segments(width);
    let units = height as usize * segment_count as usize;
    assert!(
        planes.sums.samples() == units,
        "the sums hold {} values, expected {units}",
        planes.sums.samples(),
    );

    let kernel = &shader::DIFFERENCE_SUMS;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(units, kernel.workgroup[0], max_workgroups);
    let push = DifferenceSumsPush {
        units: units as u32,
        width,
        segments: segment_count,
        row_stride,
    };
    let bindings = [planes.first.range(), planes.second.range(), planes.sums.range()];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}
