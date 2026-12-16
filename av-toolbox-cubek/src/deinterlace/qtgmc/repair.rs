use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use crate::blur::{self, FilterPlanes, Storage};
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::shaders::deinterlace as shader;
use crate::{DevicePlane, Edge, assert_plane};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct RepairBlendPush {
    samples: u32,
    row_stride: u32,
}

/// `(above + 2 × centre + below) / 4`, the border clamped.
///
/// This is `std.Convolution(matrix=[1, 2, 1], mode='v')` without its rounding.
pub fn vertical_blur(
    client: &GpuClient,
    input: DevicePlane<'_>,
    output: DevicePlane<'_>,
) -> Result<(), GpuError> {
    let planes = FilterPlanes { input, output };

    blur::vertical_121(client, planes, Edge::Clamp, Storage::F32)
}

/// `original + (rebuilt − original) × mask`.
pub fn repair_blend(
    client: &GpuClient,
    original: DevicePlane<'_>,
    rebuilt: DevicePlane<'_>,
    mask: DevicePlane<'_>,
    output: DevicePlane<'_>,
) -> Result<(), GpuError> {
    let (width, height) = (output.width(), output.height());
    assert_plane(&original, width, height, "original");
    assert_plane(&rebuilt, width, height, "rebuilt");
    assert_plane(&mask, width, height, "mask");
    assert_plane(&output, width, height, "output");

    let samples = output.samples();
    let kernel = &shader::REPAIR_BLEND;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = RepairBlendPush {
        samples: samples as u32,
        row_stride,
    };
    let bindings = [original.range(), rebuilt.range(), mask.range(), output.range()];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}
