use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::{assert_bits, havsfunc_scale};
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::resize::Taps;
use crate::shaders::deinterlace as shader;
use crate::{DevicePlane, assert_plane};

/// How many samples each side of a sample fmtc's gaussian reaches at its default `taps` of 4.
const GAUSS_REACH: f64 = 4.0;

/// The `sw` and `sh` slack havsfunc's `Resize` adds so that fmtc resamples at an identity scale.
const GAUSS_SLACK: f64 = 1e-6;

/// fmtc's `gauss` kernel with `a1 = p` at an identity scale, as havsfunc's `Resize(..., kernel='gauss')`
/// runs it.
///
/// A sample `x` away is weighed by `2^(-p / 10 * x^2)` with `p` limited to `1..=100`, and zero beyond
/// `x` of 4 (`ContFirGauss.cpp`, constructor and `do_get_val`, and the default `taps` of 4 in
/// `Resample_vs.cpp`).
///
/// Each output's weights are scaled to sum to 1. Taps past the plane's edge count toward the edge sample, so
/// apply these with a clamped edge.
///
/// havsfunc's `sw = w + 1e-6` makes `Scaler.cpp` read 9 taps, with the kernel stretched by
/// `1 + 1e-6 / length`. That moves where each output sits by a hair, which only decides whether the 9th
/// sample, exactly 4 away, falls inside the kernel. It does for the first 4 outputs and not for the rest, so
/// away from the start the kernel reads from 3 samples before to 4 after.
pub fn fmtc_gauss_taps(length: u32, p: f32) -> Taps {
    let sharpness = f64::from(p).clamp(1.0, 100.0) / 10.0;
    let step = (f64::from(length) + GAUSS_SLACK) / f64::from(length);
    let support = GAUSS_REACH * step;
    let count = (support * 2.0).ceil() as i32;

    let mut starts = Vec::with_capacity(length as usize);
    let mut weights = Vec::with_capacity((length as i32 * count) as usize);
    for index in 0..length {
        let position = step * (f64::from(index) + 0.5) - 0.5;
        let start = (position + support).floor() as i32 - count + 1;

        let raw: Vec<f64> = (0..count)
            .map(|tap| {
                let distance = (position - f64::from(start + tap)) / step;
                if distance.abs() <= GAUSS_REACH {
                    2.0f64.powf(-sharpness * distance * distance)
                } else {
                    0.0
                }
            })
            .collect();
        let total: f64 = raw.iter().sum();

        starts.push(start);
        weights.extend(raw.iter().map(|weight| (weight / total) as f32));
    }

    Taps {
        starts,
        weights,
        count: count as u32,
    }
}

/// QTGMC's `sharpAdj` with temporal sharpness limiting and SMode 2.
///
/// `sharpness * 2 * (0.2 + tr1 * 0.15 + tr2 * 0.25)`.
pub fn sharpness_strength(sharpness: f32, tr1: u32, tr2: u32) -> f32 {
    let smoothing = 0.2 + tr1 as f32 * 0.15 + tr2 as f32 * 0.25;

    sharpness * 2.0 * smoothing
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct SearchClipPush {
    samples: u32,
    row_stride: u32,
    tolerance: f32,
    near: f32,
    far: f32,
    peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ResharpenPush {
    samples: u32,
    row_stride: u32,
    strength: f32,
    peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct VerticalMidpointPush {
    samples: u32,
    width: u32,
    height: u32,
    row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct SubtractPush {
    samples: u32,
    row_stride: u32,
    peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ClampBetweenPush {
    samples: u32,
    row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct MergePush {
    samples: u32,
    row_stride: u32,
    weight: f32,
}

/// The code values `scale(3)`, `scale(7)` and `scale(2)` for `bits` deep samples.
pub(crate) fn search_levels(bits: u32) -> (f32, f32, f32) {
    let peak = ((1u32 << bits) - 1) as f32;

    (
        havsfunc_scale(3.0, peak),
        havsfunc_scale(7.0, peak),
        havsfunc_scale(2.0, peak),
    )
}

/// The search clip's final expressions, as QTGMC builds the clip motion is searched on.
///
/// `blur` is the smoothed clip already merged with `repaired`. It is nudged toward `bob` where they are
/// far apart and averaged with it where they are close.
pub fn search_clip(
    client: &GpuClient,
    blur: DevicePlane<'_>,
    repaired: DevicePlane<'_>,
    bob: DevicePlane<'_>,
    output: DevicePlane<'_>,
    bits: u32,
) -> Result<(), GpuError> {
    assert_bits(bits);

    let (width, height) = (output.width(), output.height());
    assert_plane(&blur, width, height, "blur");
    assert_plane(&repaired, width, height, "repaired");
    assert_plane(&bob, width, height, "bob");
    assert_plane(&output, width, height, "output");

    let peak = ((1u32 << bits) - 1) as f32;
    let (tolerance, far, near) = search_levels(bits);
    let samples = output.samples();
    let kernel = &shader::SEARCH_CLIP;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = SearchClipPush {
        samples: samples as u32,
        row_stride,
        tolerance,
        near,
        far,
        peak,
    };
    let bindings = [blur.range(), repaired.range(), bob.range(), output.range()];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}

/// `x + (x − blurred) × strength`, clamped to the code values of `bits` deep samples.
pub fn resharpen(
    client: &GpuClient,
    input: DevicePlane<'_>,
    blurred: DevicePlane<'_>,
    output: DevicePlane<'_>,
    strength: f32,
    bits: u32,
) -> Result<(), GpuError> {
    assert_bits(bits);

    let (width, height) = (output.width(), output.height());
    assert_plane(&input, width, height, "input");
    assert_plane(&blurred, width, height, "blurred");
    assert_plane(&output, width, height, "output");

    let peak = ((1u32 << bits) - 1) as f32;
    let samples = output.samples();
    let kernel = &shader::RESHARPEN;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = ResharpenPush {
        samples: samples as u32,
        row_stride,
        strength,
        peak,
    };
    let bindings = [input.range(), blurred.range(), output.range()];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}

/// `(vmax(x) + vmin(x)) / 2` rounded half up to a whole code value, the plane SMode 2 blurs before
/// resharpening.
///
/// `vmax` and `vmin` are the largest and smallest of a sample and the samples above and below it. The
/// rounding is how `std.Merge` stores the midpoint, and sharpening amplifies it.
pub fn vertical_midpoint(
    client: &GpuClient,
    input: DevicePlane<'_>,
    output: DevicePlane<'_>,
) -> Result<(), GpuError> {
    let (width, height) = (output.width(), output.height());
    assert_plane(&input, width, height, "input");
    assert_plane(&output, width, height, "output");

    let samples = output.samples();
    let kernel = &shader::VERTICAL_MIDPOINT;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = VerticalMidpointPush {
        samples: samples as u32,
        width,
        height,
        row_stride,
    };
    let bindings = [input.range(), output.range()];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}

/// `x − blurred`, the back-blend's final subtraction, clamped to the code values of `bits` deep samples.
pub fn subtract(
    client: &GpuClient,
    input: DevicePlane<'_>,
    blurred: DevicePlane<'_>,
    output: DevicePlane<'_>,
    bits: u32,
) -> Result<(), GpuError> {
    assert_bits(bits);

    let (width, height) = (output.width(), output.height());
    assert_plane(&input, width, height, "input");
    assert_plane(&blurred, width, height, "blurred");
    assert_plane(&output, width, height, "output");

    let peak = ((1u32 << bits) - 1) as f32;
    let samples = output.samples();
    let kernel = &shader::SUBTRACT;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = SubtractPush {
        samples: samples as u32,
        row_stride,
        peak,
    };
    let bindings = [input.range(), blurred.range(), output.range()];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}

/// Clamps `input` between `lower` and `upper`, with `lower` winning where they cross.
pub fn clamp_between(
    client: &GpuClient,
    input: DevicePlane<'_>,
    upper: DevicePlane<'_>,
    lower: DevicePlane<'_>,
    output: DevicePlane<'_>,
) -> Result<(), GpuError> {
    let (width, height) = (output.width(), output.height());
    assert_plane(&input, width, height, "input");
    assert_plane(&upper, width, height, "upper");
    assert_plane(&lower, width, height, "lower");
    assert_plane(&output, width, height, "output");

    let samples = output.samples();
    let kernel = &shader::CLAMP_BETWEEN;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = ClampBetweenPush {
        samples: samples as u32,
        row_stride,
    };
    let bindings = [input.range(), upper.range(), lower.range(), output.range()];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}

/// `first × (1 − weight) + second × weight`.
pub fn merge(
    client: &GpuClient,
    first: DevicePlane<'_>,
    second: DevicePlane<'_>,
    output: DevicePlane<'_>,
    weight: f32,
) -> Result<(), GpuError> {
    let (width, height) = (output.width(), output.height());
    assert_plane(&first, width, height, "first");
    assert_plane(&second, width, height, "second");
    assert_plane(&output, width, height, "output");

    let samples = output.samples();
    let kernel = &shader::MERGE;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = MergePush {
        samples: samples as u32,
        row_stride,
        weight,
    };
    let bindings = [first.range(), second.range(), output.range()];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}
