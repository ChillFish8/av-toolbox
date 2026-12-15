use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::recursive::{RecursiveGaussian, RecursivePlanes, recursive_gaussian};
use crate::blur::{BlurPlanes, Gaussian, MAX_SIGMA, Storage};
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::histogram::{PercentilePlanes, percentile};
use crate::reduce::{ReducePlanes, extremes};
use crate::shaders::retinex as shader;
use crate::{DevicePlane, Edge};

/// The widest sigma retinex blurs with the shared [Gaussian](crate::blur::Gaussian).
///
/// Wider sigmas run the [RecursiveGaussian](crate::retinex::RecursiveGaussian), whose cost does not
/// grow with sigma.
pub const GAUSSIAN_MAX_SIGMA: f32 = 500.0;

const _: () = assert!(GAUSSIAN_MAX_SIGMA <= MAX_SIGMA);

/// Whether retinex blurs at `sigma` with the shared [Gaussian](crate::blur::Gaussian) rather than the
/// [RecursiveGaussian](crate::retinex::RecursiveGaussian).
pub fn uses_gaussian(sigma: f32) -> bool {
    sigma <= GAUSSIAN_MAX_SIGMA
}

/// The multi-scale retinex's settings.
#[derive(Debug, Clone, PartialEq)]
pub struct RetinexSettings {
    sigmas: Vec<f32>,
    /// The fraction of samples clipped from the dark end of the response, not a percent.
    pub lower: f32,
    /// The fraction of samples clipped from the bright end of the response, not a percent.
    pub upper: f32,
    /// The value the stretched response is scaled up to.
    pub scale: f32,
}

impl RetinexSettings {
    /// Settings that blur at each of `sigmas`.
    ///
    /// `lower` and `upper` are the fractions of samples clipped from each end of the response, and
    /// `scale` is the value the stretched response is scaled up to.
    pub fn new(sigmas: Vec<f32>, lower: f32, upper: f32, scale: f32) -> Self {
        Self {
            sigmas,
            lower,
            upper,
            scale,
        }
    }

    /// The deviations the input is blurred at.
    pub fn sigmas(&self) -> &[f32] {
        &self.sigmas
    }
}

/// How retinex blurs at one sigma.
#[derive(Debug)]
enum ScaleBlur {
    Gaussian(Gaussian),
    Recursive(RecursiveGaussian),
}

/// The blurs retinex runs, one for each of its settings' sigmas, built once for the device.
///
/// Each sigma up to [GAUSSIAN_MAX_SIGMA] blurs with the shared [Gaussian](crate::blur::Gaussian) and
/// replicate edges. Wider ones run the [RecursiveGaussian](crate::retinex::RecursiveGaussian).
#[derive(Debug)]
pub struct RetinexBlurs {
    sigmas: Vec<f32>,
    blurs: Vec<ScaleBlur>,
}

impl RetinexBlurs {
    pub fn new(client: &GpuClient, settings: &RetinexSettings) -> Result<Self, GpuError> {
        let mut blurs = Vec::with_capacity(settings.sigmas.len());
        for sigma in &settings.sigmas {
            let blur = scale_blur(client, *sigma)?;
            blurs.push(blur);
        }
        let sigmas = settings.sigmas.clone();

        Ok(Self { sigmas, blurs })
    }
}

fn scale_blur(client: &GpuClient, sigma: f32) -> Result<ScaleBlur, GpuError> {
    if uses_gaussian(sigma) {
        let gaussian = Gaussian::new(client, sigma)?;
        return Ok(ScaleBlur::Gaussian(gaussian));
    }

    let recursive = RecursiveGaussian::new(sigma);

    Ok(ScaleBlur::Recursive(recursive))
}

/// Every plane the retinex works through. Plane-sized planes are f32 and the input's size.
#[derive(Debug, Clone, Copy)]
pub struct RetinexPlanes<'a> {
    pub input: DevicePlane<'a>,
    pub normalised: DevicePlane<'a>,
    pub blurred: DevicePlane<'a>,
    pub msr: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
    /// Each holds `reduce::scratch_len(samples)` f32 values.
    pub first: DevicePlane<'a>,
    pub second: DevicePlane<'a>,
    /// Holds 2 f32 values.
    pub range: DevicePlane<'a>,
    /// Holds `histogram::BINS` u32 values.
    pub bins: DevicePlane<'a>,
    /// Each holds 1 f32 value.
    pub low: DevicePlane<'a>,
    pub high: DevicePlane<'a>,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct LinearPush {
    samples: u32,
    row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ScalarPush {
    samples: u32,
    row_stride: u32,
    value: f32,
}

/// Blurs `planes.normalised` into `planes.blurred` with `blur`.
///
/// The gaussian passes through `planes.output`, which is free until the response is stretched.
fn blur_scale(client: &GpuClient, planes: RetinexPlanes<'_>, blur: &ScaleBlur) -> Result<(), GpuError> {
    match blur {
        ScaleBlur::Gaussian(gaussian) => {
            let blur_planes = BlurPlanes {
                input: planes.normalised,
                scratch: planes.output,
                output: planes.blurred,
            };
            gaussian.apply_with_edge(client, blur_planes, Edge::Clamp, Storage::F32)
        },
        ScaleBlur::Recursive(filter) => {
            let recursive_planes = RecursivePlanes {
                input: planes.normalised,
                output: planes.blurred,
            };
            recursive_gaussian(client, recursive_planes, *filter)
        },
    }
}

/// Runs the multi-scale retinex of `planes.input` into `planes.output`.
///
/// The input is normalised by its own extremes, then blurred with each of `blurs` and combined into
/// a log response. The response is stretched between its `settings.lower` and `settings.upper`
/// percentiles and scaled by `settings.scale`. A flat input or crossed percentiles give 0
/// everywhere. `blurs` must be built from `settings`.
pub fn retinex(
    client: &GpuClient,
    planes: RetinexPlanes<'_>,
    settings: &RetinexSettings,
    blurs: &RetinexBlurs,
) -> Result<(), GpuError> {
    debug_assert!(!settings.sigmas.is_empty(), "sigmas must not be empty");
    assert_eq!(
        settings.sigmas, blurs.sigmas,
        "the blurs must be built from the settings"
    );

    let samples = planes.input.samples();
    let max_workgroups = client.properties().max_workgroups;

    let input_range_planes = ReducePlanes {
        input: planes.input,
        first: planes.first,
        second: planes.second,
        result: planes.range,
    };
    extremes(client, input_range_planes)?;

    let (groups, row_stride) = row_stride_1d(samples, shader::NORMALISE.workgroup[0], max_workgroups);
    let linear_push = LinearPush {
        samples: samples as u32,
        row_stride,
    };
    let normalise_bindings = [
        planes.input.range(),
        planes.range.range(),
        planes.normalised.range(),
    ];
    launch_groups(
        client,
        &shader::NORMALISE,
        &[],
        &linear_push,
        &normalise_bindings,
        groups,
    )?;

    let fill_push = ScalarPush {
        samples: samples as u32,
        row_stride,
        value: 0.0,
    };
    let msr_binding = [planes.msr.range()];
    launch_groups(client, &shader::FILL, &[], &fill_push, &msr_binding, groups)?;

    for blur in &blurs.blurs {
        blur_scale(client, planes, blur)?;

        let accumulate_bindings = [
            planes.normalised.range(),
            planes.blurred.range(),
            planes.msr.range(),
        ];
        launch_groups(
            client,
            &shader::ACCUMULATE,
            &[],
            &linear_push,
            &accumulate_bindings,
            groups,
        )?;
    }

    let count = settings.sigmas.len() as f32;
    let finish_push = ScalarPush {
        samples: samples as u32,
        row_stride,
        value: count,
    };
    launch_groups(client, &shader::FINISH, &[], &finish_push, &msr_binding, groups)?;

    let msr_range_planes = ReducePlanes {
        input: planes.msr,
        first: planes.first,
        second: planes.second,
        result: planes.range,
    };
    extremes(client, msr_range_planes)?;

    let lower_percentile = settings.lower * 100.0;
    let low_planes = PercentilePlanes {
        input: planes.msr,
        range: planes.range,
        bins: planes.bins,
        result: planes.low,
    };
    percentile(client, low_planes, lower_percentile)?;

    let upper_percentile = (1.0 - settings.upper) * 100.0;
    let high_planes = PercentilePlanes {
        input: planes.msr,
        range: planes.range,
        bins: planes.bins,
        result: planes.high,
    };
    percentile(client, high_planes, upper_percentile)?;

    let stretch_push = ScalarPush {
        samples: samples as u32,
        row_stride,
        value: settings.scale,
    };
    let stretch_bindings = [
        planes.msr.range(),
        planes.low.range(),
        planes.high.range(),
        planes.output.range(),
    ];
    launch_groups(
        client,
        &shader::STRETCH,
        &[],
        &stretch_push,
        &stretch_bindings,
        groups,
    )
}
