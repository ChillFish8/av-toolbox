use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use crate::DevicePlane;
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::shaders::motion as motion_shaders;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct NormalisePush {
    samples: u32,
    row_stride: u32,
    black: f32,
    inverse_range: f32,
    stretch: f32,
}

/// Stretches TV-range luma code values to between 0 and 1, as `DitherLumaRebuild(s0 = 1)` and a division by
/// the peak do.
///
/// `input` holds code values of `bits` bits as f32. Values under black or over white clamp to the ends.
/// The ends are scaled by `256 / 255`, so white is a little over 1. It multiplies by the reciprocal of the
/// range, as devices divide with different rounding, so white can sit an ulp off `256 / 255`.
pub fn normalise(
    client: &GpuClient,
    input: DevicePlane<'_>,
    output: DevicePlane<'_>,
    bits: u32,
) -> Result<(), GpuError> {
    assert!((8..=16).contains(&bits), "bits is {bits}, expected 8..=16");

    let width = input.width();
    let height = input.height();
    crate::assert_plane(&input, width, height, "input");
    crate::assert_plane(&output, width, height, "output");

    let scale = (1u32 << (bits - 8)) as f32;
    let black = 16.0 * scale;
    let inverse_range = 1.0 / (219.0 * scale);
    let stretch = 256.0f32 / 255.0;

    let samples = output.samples();
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, motion_shaders::NORMALISE.workgroup[0], max_workgroups);
    let push = NormalisePush {
        samples: samples as u32,
        row_stride,
        black,
        inverse_range,
        stretch,
    };
    let bindings = [input.range(), output.range()];

    launch_groups(client, &motion_shaders::NORMALISE, &[], &push, &bindings, groups)
}
