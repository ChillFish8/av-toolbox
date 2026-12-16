use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use crate::dispatch::{launch_groups, row_stride_1d};
use crate::shaders::ivtc as shader;
use crate::{DevicePlane, assert_plane};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct WeavePush {
    samples: u32,
    width: u32,
    matching_parity: u32,
    row_stride: u32,
}

/// The planes one weave reads and writes, f32 code values of one size.
#[derive(Debug, Clone, Copy)]
pub struct WeavePlanes<'a> {
    pub matching: DevicePlane<'a>,
    pub other: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
}

/// Builds `planes.output` from the rows of parity `matching_parity` of `planes.matching` and the other
/// rows of `planes.other`.
pub fn weave(client: &GpuClient, planes: WeavePlanes<'_>, matching_parity: u32) -> Result<(), GpuError> {
    let width = planes.output.width();
    let height = planes.output.height();
    assert_plane(&planes.matching, width, height, "matching");
    assert_plane(&planes.other, width, height, "other");
    assert_plane(&planes.output, width, height, "output");

    let samples = planes.output.samples();
    let kernel = &shader::WEAVE;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = WeavePush {
        samples: samples as u32,
        width,
        matching_parity,
        row_stride,
    };
    let bindings = [
        planes.matching.range(),
        planes.other.range(),
        planes.output.range(),
    ];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}
