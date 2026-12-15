mod mask;
mod neo;
mod range;

use av_toolbox_cubek::DevicePlane;
use av_toolbox_cubek::neighbourhood::{ChainPlanes, Expansion, Extreme, Step, chain, expansion_passes};
use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

pub(crate) use self::mask::DetailMask;
pub(crate) use self::neo::Neo;
pub(crate) use self::range::Range;
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::shaders::detail as detail_shaders;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ElementwisePush {
    samples: u32,
    row_stride: u32,
}

/// Writes `maximum - output` into `output`.
fn subtract(client: &GpuClient, maximum: DevicePlane<'_>, output: DevicePlane<'_>) -> Result<(), GpuError> {
    let samples = output.samples();
    let kernel = &detail_shaders::SUBTRACT;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = ElementwisePush {
        samples: samples as u32,
        row_stride,
    };
    let bindings = [maximum.range(), output.range()];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}

/// Writes the larger of `first` and `second` at each sample into `output`.
fn join_maximum(
    client: &GpuClient,
    first: DevicePlane<'_>,
    second: DevicePlane<'_>,
    output: DevicePlane<'_>,
) -> Result<(), GpuError> {
    let samples = output.samples();
    let kernel = &detail_shaders::JOIN_MAXIMUM;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = ElementwisePush {
        samples: samples as u32,
        row_stride,
    };
    let bindings = [first.range(), second.range(), output.range()];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}

/// Writes how far `first` rises above `second` at each sample into `output`, or 0 where it does not.
fn excess_over(
    client: &GpuClient,
    first: DevicePlane<'_>,
    second: DevicePlane<'_>,
    output: DevicePlane<'_>,
) -> Result<(), GpuError> {
    let samples = output.samples();
    let kernel = &detail_shaders::EXCESS_OVER;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = ElementwisePush {
        samples: samples as u32,
        row_stride,
    };
    let bindings = [first.range(), second.range(), output.range()];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}

/// Writes the local maximum minus the local minimum of `input` over `radius` into `output`.
///
/// Overwrites `scratch`, `maximum` and `output`, and leaves `input` untouched. `radius` must be at
/// least 1, since with no passes nothing is written.
pub(crate) fn range(
    client: &GpuClient,
    input: DevicePlane<'_>,
    scratch: DevicePlane<'_>,
    maximum: DevicePlane<'_>,
    output: DevicePlane<'_>,
    radius: u32,
) -> Result<(), GpuError> {
    debug_assert!(radius >= 1, "range needs a radius of at least 1");

    let passes = expansion_passes(radius, radius, Expansion::Ellipse);
    let maximum_steps: Vec<Step> = passes
        .iter()
        .map(|shape| Step::Extreme(Extreme::Maximum, *shape))
        .collect();
    let minimum_steps: Vec<Step> = passes
        .iter()
        .map(|shape| Step::Extreme(Extreme::Minimum, *shape))
        .collect();

    let maximum_planes = ChainPlanes {
        input,
        scratch,
        output: maximum,
    };
    chain(client, maximum_planes, &maximum_steps)?;

    let minimum_planes = ChainPlanes {
        input,
        scratch,
        output,
    };
    chain(client, minimum_planes, &minimum_steps)?;

    subtract(client, maximum, output)
}
