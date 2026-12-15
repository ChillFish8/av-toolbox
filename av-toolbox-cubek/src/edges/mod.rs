#[cfg(test)]
mod tests;

use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use crate::dispatch::{launch_groups, row_stride_1d};
use crate::neighbourhood::NeighbourPlanes;
use crate::shaders::analysis as analysis_shaders;
use crate::{DevicePlane, assert_plane, reflect};

/// Which edge operator computes a magnitude.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum Operator {
    Prewitt,
    Sobel,
    Kirsch,
}

impl Operator {
    const fn code(self) -> u32 {
        match self {
            Self::Prewitt => 0,
            Self::Sobel => 1,
            Self::Kirsch => 2,
        }
    }
}

/// How an edge magnitude is scaled and cut, in the plane's own code values.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct EdgeLimits {
    /// Scales the magnitude before it is cut.
    pub multi: f32,
    /// A magnitude below this becomes 0.
    pub low: f32,
    /// A magnitude above this becomes `peak`.
    pub high: f32,
    /// The ceiling every value is clamped to.
    pub peak: f32,
}

impl EdgeLimits {
    /// Limits that scale and cut nothing, up to `peak`.
    pub const fn open(peak: f32) -> Self {
        Self {
            multi: 1.0,
            low: 0.0,
            high: peak,
            peak,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct EdgesPush {
    samples: u32,
    row_stride: u32,
    width: u32,
    height: u32,
    multi: f32,
    low: f32,
    high: f32,
    peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct BinarizePush {
    samples: u32,
    row_stride: u32,
    threshold: f32,
    peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct AddCappedPush {
    samples: u32,
    row_stride: u32,
    peak: f32,
}

#[expect(dead_code, reason = "shared with upcoming antialiasing kernels")]
pub(crate) fn tap(input: &[f32], width: u32, height: u32, column: i32, row: i32) -> f32 {
    let x = reflect(column, width as i32);
    let y = reflect(row, height as i32);
    let index = y as u32 * width + x as u32;

    input[index as usize]
}

/// The Prewitt gradient across a 3x3 window, its left column less its right column.
#[expect(dead_code, reason = "shared with upcoming antialiasing kernels")]
pub(crate) fn prewitt_across(
    top_left: f32,
    left: f32,
    bottom_left: f32,
    top_right: f32,
    right: f32,
    bottom_right: f32,
) -> f32 {
    top_left + left + bottom_left - top_right - right - bottom_right
}

/// The Prewitt gradient down a 3x3 window, its top row less its bottom row.
#[expect(dead_code, reason = "shared with upcoming antialiasing kernels")]
pub(crate) fn prewitt_down(
    top_left: f32,
    top: f32,
    top_right: f32,
    bottom_left: f32,
    bottom: f32,
    bottom_right: f32,
) -> f32 {
    top_left + top + top_right - bottom_left - bottom - bottom_right
}

/// Writes the edge strength of each sample, cut and filled by the limits.
pub fn edges(
    client: &GpuClient,
    planes: NeighbourPlanes<'_>,
    operator: Operator,
    limits: EdgeLimits,
) -> Result<(), GpuError> {
    let width = planes.input.width();
    let height = planes.input.height();
    assert_plane(&planes.input, width, height, "edges input");
    assert_plane(&planes.output, width, height, "edges output");

    let samples = planes.output.samples();
    let kernel = &analysis_shaders::EDGES_KERNEL;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = EdgesPush {
        samples: samples as u32,
        row_stride,
        width,
        height,
        multi: limits.multi,
        low: limits.low,
        high: limits.high,
        peak: limits.peak,
    };
    let spec = [operator.code()];
    let bindings = [planes.input.range(), planes.output.range()];

    launch_groups(client, kernel, &spec, &push, &bindings, groups)
}

/// Writes `peak` where a sample is at least `threshold`, otherwise 0.
pub fn binarize(
    client: &GpuClient,
    planes: NeighbourPlanes<'_>,
    threshold: f32,
    peak: f32,
) -> Result<(), GpuError> {
    let width = planes.input.width();
    let height = planes.input.height();
    assert_plane(&planes.input, width, height, "binarize input");
    assert_plane(&planes.output, width, height, "binarize output");

    let samples = planes.output.samples();
    let kernel = &analysis_shaders::BINARIZE_KERNEL;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = BinarizePush {
        samples: samples as u32,
        row_stride,
        threshold,
        peak,
    };
    let bindings = [planes.input.range(), planes.output.range()];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}

/// Writes `min(first + second, peak)`.
pub fn add_capped(
    client: &GpuClient,
    first: DevicePlane<'_>,
    second: DevicePlane<'_>,
    output: DevicePlane<'_>,
    peak: f32,
) -> Result<(), GpuError> {
    let width = output.width();
    let height = output.height();
    assert_plane(&first, width, height, "add_capped first");
    assert_plane(&second, width, height, "add_capped second");
    assert_plane(&output, width, height, "add_capped output");

    let samples = output.samples();
    let kernel = &analysis_shaders::ADD_CAPPED_KERNEL;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = AddCappedPush {
        samples: samples as u32,
        row_stride,
        peak,
    };
    let bindings = [first.range(), second.range(), output.range()];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}
