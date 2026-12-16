use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use crate::DevicePlane;
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::plane::assert_plane;
use crate::shaders::aa::{TILED_TRANSPOSE_KERNEL, TRANSPOSE_KERNEL};

pub(super) const TILE: u32 = 32;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct TransposePush {
    input_width: u32,
    input_height: u32,
    samples: u32,
    row_stride: u32,
}

/// Returns workgroup counts giving each `TILE` square of a `width` by `height` plane its own workgroup.
pub(super) fn tile_groups(width: u32, height: u32, max_workgroups: [u32; 3]) -> Option<[u32; 3]> {
    let tiles_across = width.div_ceil(TILE);
    let tiles_down = height.div_ceil(TILE);
    if tiles_across > max_workgroups[0] || tiles_down > max_workgroups[1] {
        return None;
    }

    Some([tiles_across, tiles_down, 1])
}

/// Swaps the axes of `input`, so `output[x][y] = input[y][x]`.
///
/// The output is `input.height()` wide and `input.width()` tall.
pub fn transpose(
    client: &GpuClient,
    input: DevicePlane<'_>,
    output: DevicePlane<'_>,
) -> Result<(), GpuError> {
    let input_width = input.width();
    let input_height = input.height();

    assert_plane(&input, input_width, input_height, "input");
    assert_plane(&output, input_height, input_width, "output");

    let max_workgroups = client.properties().max_workgroups;
    let bindings = [input.range(), output.range()];

    if let Some(groups) = tile_groups(input_width, input_height, max_workgroups) {
        let push = TransposePush {
            input_width,
            input_height,
            samples: output.samples() as u32,
            row_stride: 0,
        };
        return launch_groups(client, &TILED_TRANSPOSE_KERNEL, &[], &push, &bindings, groups);
    }

    let samples = output.samples();
    let (groups, row_stride) = row_stride_1d(samples, TRANSPOSE_KERNEL.workgroup[0], max_workgroups);
    let push = TransposePush {
        input_width,
        input_height,
        samples: samples as u32,
        row_stride,
    };

    launch_groups(client, &TRANSPOSE_KERNEL, &[], &push, &bindings, groups)
}
