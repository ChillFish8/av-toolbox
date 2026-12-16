pub mod alpha;
pub mod dering;
pub mod edge_clean;
pub mod fine;
#[cfg(test)]
mod tests;
pub mod yahr;

use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use crate::DevicePlane;
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::shaders::dehalo as dehalo_shaders;

/// The amount the dehalo filters pad a plane by before warping it, as havsfunc does.
pub const PADDING: u32 = 6;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(crate) struct LinearPush {
    pub(crate) samples: u32,
    pub(crate) row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(crate) struct PlanePush {
    pub(crate) width: u32,
    pub(crate) height: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct MergeMaskedPush {
    samples: u32,
    row_stride: u32,
    peak: f32,
}

/// The planes one masked merge reads and writes, all f32 and one size.
#[derive(Debug, Clone, Copy)]
pub struct MergePlanes<'a> {
    pub clip: DevicePlane<'a>,
    pub filtered: DevicePlane<'a>,
    pub mask: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
}

/// Moves `clip` toward `filtered` by `mask / peak` at each sample.
pub fn merge_masked(client: &GpuClient, planes: MergePlanes<'_>, peak: f32) -> Result<(), GpuError> {
    let samples = planes.output.samples();
    let kernel = &dehalo_shaders::MERGE_MASKED;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = MergeMaskedPush {
        samples: samples as u32,
        row_stride,
        peak,
    };
    let bindings = [
        planes.clip.range(),
        planes.filtered.range(),
        planes.mask.range(),
        planes.output.range(),
    ];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}

/// The planes one difference reads and writes, all f32 and one size.
#[derive(Debug, Clone, Copy)]
pub struct DifferencePlanes<'a> {
    pub first: DevicePlane<'a>,
    pub second: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
}

/// Writes `first - second` at each sample, which may be negative.
pub fn difference(client: &GpuClient, planes: DifferencePlanes<'_>) -> Result<(), GpuError> {
    let samples = planes.output.samples();
    let kernel = &dehalo_shaders::DIFFERENCE;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = LinearPush {
        samples: samples as u32,
        row_stride,
    };
    let bindings = [planes.first.range(), planes.second.range(), planes.output.range()];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}
