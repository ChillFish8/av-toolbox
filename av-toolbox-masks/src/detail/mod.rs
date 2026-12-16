mod mask;
mod neo;
mod range;

use av_toolbox_cubek::DevicePlane;
use av_toolbox_cubek::neighbourhood::{
    ChainPlanes,
    Expansion,
    Extreme,
    Shape,
    Step,
    chain,
    expansion_passes,
};
use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

pub(crate) use self::mask::DetailMask;
pub(crate) use self::neo::Neo;
pub(crate) use self::range::Range;
use crate::dispatch::{launch_2d, launch_groups, row_stride_1d};
use crate::shaders::detail as detail_shaders;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ElementwisePush {
    samples: u32,
    row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PlanePush {
    width: u32,
    height: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PrewittFusedPush {
    width: u32,
    height: u32,
    peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct BinarizeAddPush {
    samples: u32,
    row_stride: u32,
    detail_threshold: f32,
    lines_threshold: f32,
    has_detail_brz: u32,
    has_lines_brz: u32,
    peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct RangeEllipsePush {
    width: u32,
    height: u32,
    steps: u32,
    shape_bits: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct KirschJoinPush {
    width: u32,
    height: u32,
    range_threshold: f32,
    edge_threshold: f32,
    peak: f32,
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

/// Computes `(guided - luma).max(0.0)` and applies a 3x3 deflate in one pass.
pub(super) fn excess_deflate(
    client: &GpuClient,
    guided: DevicePlane<'_>,
    luma: DevicePlane<'_>,
    output: DevicePlane<'_>,
) -> Result<(), GpuError> {
    let width = output.width();
    let height = output.height();
    let push = PlanePush { width, height };
    let bindings = [guided.range(), luma.range(), output.range()];

    launch_2d(
        client,
        &detail_shaders::EXCESS_DEFLATE_FUSED,
        &[],
        &push,
        &bindings,
        width,
        height,
    )
}

/// Applies two consecutive 3x3 inflate passes in one dispatch.
pub(super) fn inflate_2x(
    client: &GpuClient,
    input: DevicePlane<'_>,
    output: DevicePlane<'_>,
) -> Result<(), GpuError> {
    let width = output.width();
    let height = output.height();
    let push = PlanePush { width, height };
    let bindings = [input.range(), output.range()];

    launch_2d(
        client,
        &detail_shaders::INFLATE_2X_FUSED,
        &[],
        &push,
        &bindings,
        width,
        height,
    )
}

/// Runs Euclidean L2 Prewitt, deflate and inflate in one dispatch.
pub(super) fn prewitt_deflate_inflate(
    client: &GpuClient,
    luma: DevicePlane<'_>,
    output: DevicePlane<'_>,
    peak: f32,
) -> Result<(), GpuError> {
    let width = output.width();
    let height = output.height();
    let push = PrewittFusedPush { width, height, peak };
    let bindings = [luma.range(), output.range()];

    launch_2d(
        client,
        &detail_shaders::PREWITT_DEFLATE_INFLATE_FUSED,
        &[],
        &push,
        &bindings,
        width,
        height,
    )
}

/// Optionally binarizes `detail` and `lines` and writes `(detail + lines).min(peak)` into `output`.
pub(super) fn binarize_add_capped(
    client: &GpuClient,
    detail: DevicePlane<'_>,
    lines: DevicePlane<'_>,
    output: DevicePlane<'_>,
    detail_threshold: Option<f32>,
    lines_threshold: Option<f32>,
    peak: f32,
) -> Result<(), GpuError> {
    let samples = output.samples();
    let kernel = &detail_shaders::BINARIZE_ADD_CAPPED_FUSED;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = BinarizeAddPush {
        samples: samples as u32,
        row_stride,
        detail_threshold: detail_threshold.unwrap_or(0.0),
        lines_threshold: lines_threshold.unwrap_or(0.0),
        has_detail_brz: u32::from(detail_threshold.is_some()),
        has_lines_brz: u32::from(lines_threshold.is_some()),
        peak,
    };
    let bindings = [detail.range(), lines.range(), output.range()];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}

/// Computes Kirsch edges on `base`, binarizes both `range` and Kirsch, and writes their maximum.
pub(super) fn kirsch_binarize_join(
    client: &GpuClient,
    base: DevicePlane<'_>,
    range: DevicePlane<'_>,
    output: DevicePlane<'_>,
    range_threshold: f32,
    edge_threshold: f32,
    peak: f32,
) -> Result<(), GpuError> {
    let width = output.width();
    let height = output.height();
    let push = KirschJoinPush {
        width,
        height,
        range_threshold,
        edge_threshold,
        peak,
    };
    let bindings = [base.range(), range.range(), output.range()];

    launch_2d(
        client,
        &detail_shaders::KIRSCH_BINARIZE_JOIN_FUSED,
        &[],
        &push,
        &bindings,
        width,
        height,
    )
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

    if radius <= 3 {
        let mut shape_bits = 0u32;
        for (step, shape) in passes.iter().enumerate() {
            if *shape == Shape::Plus {
                shape_bits |= 1u32 << step;
            }
        }

        let width = output.width();
        let height = output.height();
        let push = RangeEllipsePush {
            width,
            height,
            steps: radius,
            shape_bits,
        };
        let bindings = [input.range(), output.range()];

        return launch_2d(
            client,
            &detail_shaders::RANGE_ELLIPSE_FUSED,
            &[],
            &push,
            &bindings,
            width,
            height,
        );
    }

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
