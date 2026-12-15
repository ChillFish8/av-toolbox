use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use crate::dispatch::{launch_groups, row_stride_1d};
use crate::shaders::analysis as analysis_shaders;
use crate::{DevicePlane, assert_plane};

/// A plane and where its horizontal and vertical gradients land. All are f32 and of one size.
#[derive(Debug, Clone, Copy)]
pub struct SobelPlanes<'a> {
    pub input: DevicePlane<'a>,
    pub horizontal: DevicePlane<'a>,
    pub vertical: DevicePlane<'a>,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct SobelPush {
    samples: u32,
    row_stride: u32,
    width: u32,
    height: u32,
}

/// Writes the 3x3 Sobel gradients of `input`.
pub fn sobel(client: &GpuClient, planes: SobelPlanes<'_>) -> Result<(), GpuError> {
    let width = planes.input.width();
    let height = planes.input.height();
    assert_plane(&planes.input, width, height, "sobel input");
    assert_plane(&planes.horizontal, width, height, "sobel horizontal");
    assert_plane(&planes.vertical, width, height, "sobel vertical");

    let samples = planes.input.samples();
    let kernel = &analysis_shaders::SOBEL_GRADIENTS;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = SobelPush {
        samples: samples as u32,
        row_stride,
        width,
        height,
    };
    let bindings = [
        planes.input.range(),
        planes.horizontal.range(),
        planes.vertical.range(),
    ];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}
