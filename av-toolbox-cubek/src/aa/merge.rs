use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use crate::DevicePlane;
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::plane::assert_plane;
use crate::shaders::aa::MERGE_FIELDS_KERNEL;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct MergeFieldsPush {
    samples: u32,
    row_stride: u32,
}

/// Averages two planes of integer code values as `floor((first + second + 1) / 2)`.
///
/// The result is exact for values held in f32 up to 65535. `output` may be `first`, which merges in place.
pub fn merge_fields(
    client: &GpuClient,
    first: DevicePlane<'_>,
    second: DevicePlane<'_>,
    output: DevicePlane<'_>,
) -> Result<(), GpuError> {
    let width = output.width();
    let height = output.height();

    assert_plane(&first, width, height, "first");
    assert_plane(&second, width, height, "second");
    assert_plane(&output, width, height, "output");

    let samples = output.samples();
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, MERGE_FIELDS_KERNEL.workgroup[0], max_workgroups);
    let push = MergeFieldsPush {
        samples: samples as u32,
        row_stride,
    };
    let bindings = [first.range(), second.range(), output.range()];

    launch_groups(client, &MERGE_FIELDS_KERNEL, &[], &push, &bindings, groups)
}
