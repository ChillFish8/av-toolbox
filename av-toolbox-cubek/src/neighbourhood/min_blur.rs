use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::{NeighbourPlanes, PlanePush, Smooth, median, smooth};
use crate::blur::{FilterPlanes, Separable, Storage};
use crate::dispatch::{launch_2d, launch_groups, row_stride_1d};
use crate::plane::assert_plane;
use crate::shaders::neighbourhood as nbhd_shaders;
use crate::{DevicePlane, Edge};

/// The 5 taps a binomial then one box pass add up to.
const RADIUS_2_WEIGHTS: [f32; 5] = [1.0, 3.0, 4.0, 3.0, 1.0];
/// The 7 taps a binomial then two box passes add up to.
const RADIUS_3_WEIGHTS: [f32; 7] = [1.0, 4.0, 8.0, 10.0, 8.0, 4.0, 1.0];

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct LinearPush {
    samples: u32,
    row_stride: u32,
}

/// The planes one MinBlur reads, passes through and writes, all f32 and one size.
#[derive(Debug, Clone, Copy)]
pub struct MinBlurPlanes<'a> {
    pub input: DevicePlane<'a>,
    pub blurred: DevicePlane<'a>,
    pub median: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
}

/// The median of the source, its blur and its median, the way MinBlur picks.
pub fn median_of_three_sample(source: f32, blurred: f32, median: f32) -> f32 {
    let toward_blur = source - blurred;
    let toward_median = source - median;

    if toward_blur * toward_median < 0.0 {
        return source;
    }

    if toward_blur.abs() < toward_median.abs() {
        blurred
    } else {
        median
    }
}

/// A 3x3 binomial blur followed by `radius - 1` 3x3 box blurs, as a single pass.
///
/// Radius 1 runs the binomial alone. Radius 2 and 3 run the 5 and 7 tap
/// [Separable](crate::blur::Separable) the chain adds up to. Edges reflect.
#[derive(Debug)]
pub struct BinomialChain {
    radius: u32,
    separable: Option<Separable>,
}

impl BinomialChain {
    /// Builds the chain for `radius`, which is 1, 2 or 3.
    ///
    /// It panics when `radius` is outside `1..=3`.
    pub fn new(client: &GpuClient, radius: u32) -> Result<Self, GpuError> {
        let separable = match radius {
            1 => None,
            2 => Some(Separable::new(client, &RADIUS_2_WEIGHTS)?),
            3 => Some(Separable::new(client, &RADIUS_3_WEIGHTS)?),
            _ => panic!("a binomial chain has radius 1, 2 or 3, not {radius}"),
        };

        Ok(Self { radius, separable })
    }

    pub const fn radius(&self) -> u32 {
        self.radius
    }

    /// Blurs `planes.input` into `planes.output`, both f32.
    pub fn apply(&self, client: &GpuClient, planes: NeighbourPlanes<'_>) -> Result<(), GpuError> {
        let Some(separable) = &self.separable else {
            return smooth(client, planes, Smooth::Binomial);
        };

        let filter_planes = FilterPlanes {
            input: planes.input,
            output: planes.output,
        };
        separable.apply_as(client, filter_planes, Edge::Reflect, Storage::F32)
    }
}

/// Runs havsfunc's MinBlur, picking the median of each sample, its blur and its median.
///
/// `planes.blurred` and `planes.median` are scratch planes used when a radius runs unfused.
pub fn min_blur(client: &GpuClient, planes: MinBlurPlanes<'_>, blur: &BinomialChain) -> Result<(), GpuError> {
    let width = planes.output.width();
    let height = planes.output.height();
    assert_plane(&planes.input, width, height, "input");
    assert_plane(&planes.blurred, width, height, "blurred");
    assert_plane(&planes.median, width, height, "median");
    assert_plane(&planes.output, width, height, "output");

    let radius = blur.radius();
    if radius == 1 || radius == 2 {
        let kernel = if radius == 1 {
            &nbhd_shaders::MIN_BLUR_R1
        } else {
            &nbhd_shaders::MIN_BLUR_R2
        };
        let push = PlanePush { width, height };
        let bindings = [planes.input.range(), planes.output.range()];

        return launch_2d(client, kernel, &[], &push, &bindings, width, height);
    }

    let blur_planes = NeighbourPlanes {
        input: planes.input,
        output: planes.blurred,
    };
    blur.apply(client, blur_planes)?;

    let median_planes = NeighbourPlanes {
        input: planes.input,
        output: planes.median,
    };
    median(client, median_planes, radius)?;

    median_of_three(client, planes.input, planes.blurred, planes.median, planes.output)
}

/// Writes the median of `first`, `second` and `third` at each sample.
pub fn median_of_three(
    client: &GpuClient,
    first: DevicePlane<'_>,
    second: DevicePlane<'_>,
    third: DevicePlane<'_>,
    output: DevicePlane<'_>,
) -> Result<(), GpuError> {
    let width = output.width();
    let height = output.height();

    assert_plane(&first, width, height, "first");
    assert_plane(&second, width, height, "second");
    assert_plane(&third, width, height, "third");
    assert_plane(&output, width, height, "output");

    let samples = output.samples();
    let max_workgroups = client.properties().max_workgroups;
    let kernel = &nbhd_shaders::MEDIAN_OF_THREE;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = LinearPush {
        samples: samples as u32,
        row_stride,
    };
    let bindings = [first.range(), second.range(), third.range(), output.range()];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}
