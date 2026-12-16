use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::assert_bits;
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::shaders::deinterlace as shader;
use crate::{DevicePlane, assert_plane};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ClampedDifferencePush {
    samples: u32,
    row_stride: u32,
    lowest: f32,
    highest: f32,
}

/// `first − second` clamped to `−(peak + 1) / 2..=(peak − 1) / 2`, as `std.MakeDiff` stores it.
///
/// `peak` is the largest code value of `bits` deep samples, and `bits` is between 8 and 16.
pub fn clamped_difference(
    client: &GpuClient,
    first: DevicePlane<'_>,
    second: DevicePlane<'_>,
    output: DevicePlane<'_>,
    bits: u32,
) -> Result<(), GpuError> {
    assert_bits(bits);

    let (width, height) = (output.width(), output.height());
    assert_plane(&first, width, height, "first");
    assert_plane(&second, width, height, "second");
    assert_plane(&output, width, height, "output");

    let neutral = (1u32 << (bits - 1)) as f32;
    let peak = ((1u32 << bits) - 1) as f32;
    let samples = output.samples();
    let kernel = &shader::CLAMPED_DIFFERENCE;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = ClampedDifferencePush {
        samples: samples as u32,
        row_stride,
        lowest: -neutral,
        highest: peak - neutral,
    };
    let bindings = [first.range(), second.range(), output.range()];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}
