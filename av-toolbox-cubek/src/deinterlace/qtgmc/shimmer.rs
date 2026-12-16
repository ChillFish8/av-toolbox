use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::{assert_bits, clamped_difference, havsfunc_scale};
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::neighbourhood::{ChainPlanes, Edge, Extreme, Shape, Spread, Step, chain_with_edge};
use crate::plane::are_distinct;
use crate::shaders::deinterlace as shader;
use crate::{DevicePlane, assert_plane};

/// The passes that erode positive differences, then grow what survives back.
pub(crate) const POSITIVE_STEPS: [Step; 5] = [
    Step::Extreme(Extreme::Minimum, Shape::Vertical),
    Step::Extreme(Extreme::Minimum, Shape::Vertical),
    Step::Spread(Spread::Deflate),
    Step::Extreme(Extreme::Maximum, Shape::Vertical),
    Step::Extreme(Extreme::Maximum, Shape::Vertical),
];

/// The passes that erode negative differences, then grow what survives back.
pub(crate) const NEGATIVE_STEPS: [Step; 5] = [
    Step::Extreme(Extreme::Maximum, Shape::Vertical),
    Step::Extreme(Extreme::Maximum, Shape::Vertical),
    Step::Spread(Spread::Inflate),
    Step::Extreme(Extreme::Minimum, Shape::Vertical),
    Step::Extreme(Extreme::Minimum, Shape::Vertical),
];

/// The planes one shimmer repair reads, passes through and writes, all one size and all separate.
#[derive(Debug, Clone, Copy)]
pub struct ShimmerPlanes<'a> {
    pub input: DevicePlane<'a>,
    pub reference: DevicePlane<'a>,
    pub difference: DevicePlane<'a>,
    pub first: DevicePlane<'a>,
    pub positive_choke: DevicePlane<'a>,
    pub negative_choke: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
}

impl ShimmerPlanes<'_> {
    /// Whether every plane is held by a separate buffer range.
    fn are_distinct(&self) -> bool {
        are_distinct(&[
            self.input.range(),
            self.reference.range(),
            self.difference.range(),
            self.first.range(),
            self.positive_choke.range(),
            self.negative_choke.range(),
            self.output.range(),
        ])
    }
}

/// The signed differences below and above which a difference is left as it is, for `bits` deep samples.
///
/// Positive differences under the first and negative differences over the second are restored.
pub(crate) fn restore_limits(bits: u32) -> (f32, f32) {
    let neutral = (1u32 << (bits - 1)) as f32;
    let peak = ((1u32 << bits) - 1) as f32;

    (
        havsfunc_scale(129.0, peak) - neutral,
        havsfunc_scale(127.0, peak) - neutral,
    )
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ShimmerRestorePush {
    samples: u32,
    row_stride: u32,
    above: f32,
    below: f32,
    peak: f32,
}

/// Keeps only thin horizontal differences between `input` and `reference`, as QTGMC's
/// `KeepOnlyBobShimmerFixes` does at Rep 4.
///
/// Differences more than a couple of rows high are restored to `reference`. `bits` is the sample depth
/// the planes hold values for, between 8 and 16.
pub fn shimmer(client: &GpuClient, planes: ShimmerPlanes<'_>, bits: u32) -> Result<(), GpuError> {
    assert_bits(bits);

    let width = planes.input.width();
    let height = planes.input.height();
    assert_plane(&planes.input, width, height, "input");
    assert_plane(&planes.reference, width, height, "reference");
    assert_plane(&planes.difference, width, height, "difference");
    assert_plane(&planes.first, width, height, "first");
    assert_plane(&planes.positive_choke, width, height, "positive choke");
    assert_plane(&planes.negative_choke, width, height, "negative choke");
    assert_plane(&planes.output, width, height, "output");
    debug_assert!(planes.are_distinct(), "the shimmer planes must all be separate");

    let peak = ((1u32 << bits) - 1) as f32;
    let (above, below) = restore_limits(bits);

    clamped_difference(client, planes.reference, planes.input, planes.difference, bits)?;

    let positive = ChainPlanes {
        input: planes.difference,
        scratch: planes.first,
        output: planes.positive_choke,
    };
    chain_with_edge(client, positive, &POSITIVE_STEPS, Edge::Clamp)?;

    let negative = ChainPlanes {
        input: planes.difference,
        scratch: planes.first,
        output: planes.negative_choke,
    };
    chain_with_edge(client, negative, &NEGATIVE_STEPS, Edge::Clamp)?;

    let samples = planes.output.samples();
    let kernel = &shader::SHIMMER_RESTORE;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = ShimmerRestorePush {
        samples: samples as u32,
        row_stride,
        above,
        below,
        peak,
    };
    let bindings = [
        planes.input.range(),
        planes.difference.range(),
        planes.positive_choke.range(),
        planes.negative_choke.range(),
        planes.output.range(),
    ];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}
