use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use crate::DevicePlane;
use crate::depth::Element;
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::shaders::core_ops;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct CopyPush {
    output_samples: u32,
    available: u32,
    row_stride: u32,
}

/// Copies `input` into `output` sample by sample, zeroing every sample of `output` past the end of `input`.
///
/// `output` may be larger than `input`, to pad a plane out to whole words, or smaller, to take a padded
/// plane back to its own size.
pub fn copy_plane(
    client: &GpuClient,
    input: DevicePlane<'_>,
    output: DevicePlane<'_>,
    element: Element,
) -> Result<(), GpuError> {
    let output_samples = output.samples();
    let words = match element {
        Element::U8 => output_samples.div_ceil(4),
        Element::U16 => output_samples.div_ceil(2),
    };
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(words, core_ops::COPY_PLANE.workgroup[0], max_workgroups);
    let push = CopyPush {
        output_samples: output_samples as u32,
        available: input.samples() as u32,
        row_stride,
    };
    let spec = [element.as_spec()];
    let bindings = [input.range(), output.range()];

    launch_groups(client, &core_ops::COPY_PLANE, &spec, &push, &bindings, groups)
}
