mod pattern;
#[cfg(test)]
mod tests;

use av_toolbox_gpu::{GpuBuffer, GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

pub use self::pattern::{Shift, Thresholds, bayer_ranks, blue_noise_ranks, plane_shift};
use crate::DevicePlane;
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::matrix::{MatrixSamples, SampleRange, scaling};
use crate::shaders::core_ops;

/// How a plane's samples are stored.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum Element {
    U8,
    U16,
}

impl Element {
    fn for_bits(bits: u32) -> Self {
        if bits == 8 { Self::U8 } else { Self::U16 }
    }

    pub(crate) const fn as_spec(self) -> u32 {
        match self {
            Self::U8 => 0,
            Self::U16 => 1,
        }
    }
}

/// How the samples a conversion reads are stored.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum Source {
    U8,
    U16,
    F32,
}

impl Source {
    pub(crate) const fn as_spec(self) -> u32 {
        match self {
            Self::U8 => 0,
            Self::U16 => 1,
            Self::F32 => 2,
        }
    }
}

impl From<Element> for Source {
    fn from(element: Element) -> Self {
        match element {
            Element::U8 => Self::U8,
            Element::U16 => Self::U16,
        }
    }
}

/// How the samples a conversion writes are stored.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum Destination {
    U8,
    U16,
    F32,
}

impl From<Element> for Destination {
    fn from(element: Element) -> Self {
        match element {
            Element::U8 => Self::U8,
            Element::U16 => Self::U16,
        }
    }
}

/// Everything one change of depth needs besides its rounding.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct Conversion {
    pub input: Source,
    pub output: Destination,
    /// What each input sample is multiplied by.
    pub multiplier: f32,
    /// What is added to each sample after multiplying.
    pub offset: f32,
    /// What each sample is divided by after the offset. It is 1 unless the output is `F32`.
    pub divisor: f32,
    /// The largest output sample.
    pub largest: f32,
}

impl Conversion {
    /// A change from `input_bits` to `output_bits` integers in `range`.
    ///
    /// Full range stretches so the largest input becomes the largest output, with `chroma` staying
    /// centred on the middle value. Limited range shifts, which keeps black and white where video
    /// expects them.
    pub fn new(input_bits: u32, output_bits: u32, range: SampleRange, chroma: bool) -> Self {
        let input = Element::for_bits(input_bits);
        let output = Element::for_bits(output_bits);

        let input_samples = integer_samples(input, input_bits);
        let output_samples = integer_samples(output, output_bits);
        let (input_offset, input_scale) = scaling(input_samples, range, chroma);
        let (output_offset, output_scale) = scaling(output_samples, range, chroma);

        let multiplier = output_scale / input_scale;
        let offset = output_offset - input_offset * multiplier;
        let output_peak = ((1u32 << output_bits) - 1) as f32;

        Self {
            input: Source::from(input),
            output: Destination::from(output),
            multiplier: multiplier as f32,
            offset: offset as f32,
            divisor: 1.0,
            largest: output_peak,
        }
    }

    /// A change from full range float samples to `output_bits` integers in `range`.
    ///
    /// Float samples run between 0 and 1, or between -0.5 and 0.5 for `chroma`, which is centred on
    /// the middle output value. A NaN sample reads as 0.
    pub fn from_float(output_bits: u32, range: SampleRange, chroma: bool) -> Self {
        let element = Element::for_bits(output_bits);
        let samples = integer_samples(element, output_bits);
        let (offset, scale) = scaling(samples, range, chroma);
        let output_peak = ((1u32 << output_bits) - 1) as f32;

        Self {
            input: Source::F32,
            output: Destination::from(element),
            multiplier: scale as f32,
            offset: offset as f32,
            divisor: 1.0,
            largest: output_peak,
        }
    }

    /// A change from `input_bits` integers in `range` to full range float samples.
    ///
    /// Floats run between 0 and 1, or between -0.5 and 0.5 for `chroma`. The result is neither
    /// rounded nor clamped. Dividing by the range's span, rather than multiplying by its
    /// inverse, keeps black and white on 0 and 1 to within f32 rounding.
    pub fn to_float(input_bits: u32, range: SampleRange, chroma: bool) -> Self {
        let element = Element::for_bits(input_bits);
        let samples = integer_samples(element, input_bits);
        let (offset, scale) = scaling(samples, range, chroma);

        Self {
            input: Source::from(element),
            output: Destination::F32,
            multiplier: 1.0,
            offset: -offset as f32,
            divisor: scale as f32,
            largest: 1.0,
        }
    }
}

fn integer_samples(element: Element, bits: u32) -> MatrixSamples {
    match element {
        Element::U8 => MatrixSamples::U8,
        Element::U16 => MatrixSamples::U16 { bits },
    }
}

/// Converts one sample on the CPU, exactly as the kernel does.
pub fn convert_sample(value: f32, conversion: &Conversion, threshold: f32) -> u16 {
    let defined = if value.is_nan() { 0.0 } else { value };
    let scaled = defined * conversion.multiplier + conversion.offset;
    let rounded = (scaled + threshold).floor();

    rounded.clamp(0.0, conversion.largest) as u16
}

/// Converts one sample to a float on the CPU, exactly as the kernel does.
pub fn convert_to_float_sample(value: f32, conversion: &Conversion) -> f32 {
    (value * conversion.multiplier + conversion.offset) / conversion.divisor
}

/// A threshold grid on the device.
#[derive(Debug)]
pub struct Pattern {
    values: GpuBuffer,
    size: u32,
}

pub fn upload_pattern(client: &GpuClient, thresholds: &Thresholds) -> Result<Pattern, GpuError> {
    let values = client.upload_read_only(&thresholds.values)?;

    Ok(Pattern {
        values,
        size: thresholds.size,
    })
}

/// The plane one conversion reads and the plane it writes, both the same size.
#[derive(Debug, Clone, Copy)]
pub struct DepthPlanes<'a> {
    pub input: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ConvertDepthPush {
    samples: u32,
    row_stride: u32,
    width: u32,
    size: u32,
    across: u32,
    down: u32,
    multiplier: f32,
    offset: f32,
    largest: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ConvertToFloatPush {
    samples: u32,
    row_stride: u32,
    multiplier: f32,
    offset: f32,
    divisor: f32,
}

/// Converts `planes.input` into `planes.output`, rounding through `pattern` moved by `shift`.
pub fn convert(
    client: &GpuClient,
    planes: DepthPlanes<'_>,
    conversion: &Conversion,
    pattern: &Pattern,
    shift: Shift,
) -> Result<(), GpuError> {
    match conversion.output {
        Destination::U8 => launch_integer(client, planes, conversion, pattern, shift, Element::U8),
        Destination::U16 => launch_integer(client, planes, conversion, pattern, shift, Element::U16),
        Destination::F32 => launch_to_float(client, planes, conversion),
    }
}

fn launch_to_float(
    client: &GpuClient,
    planes: DepthPlanes<'_>,
    conversion: &Conversion,
) -> Result<(), GpuError> {
    let samples = planes.output.samples();
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) =
        row_stride_1d(samples, core_ops::CONVERT_TO_FLOAT.workgroup[0], max_workgroups);
    let push = ConvertToFloatPush {
        samples: samples as u32,
        row_stride,
        multiplier: conversion.multiplier,
        offset: conversion.offset,
        divisor: conversion.divisor,
    };
    let spec = [conversion.input.as_spec()];
    let bindings = [planes.input.range(), planes.output.range()];

    launch_groups(
        client,
        &core_ops::CONVERT_TO_FLOAT,
        &spec,
        &push,
        &bindings,
        groups,
    )
}

fn launch_integer(
    client: &GpuClient,
    planes: DepthPlanes<'_>,
    conversion: &Conversion,
    pattern: &Pattern,
    shift: Shift,
    output: Element,
) -> Result<(), GpuError> {
    let samples = planes.output.samples();
    let words = match output {
        Element::U8 => samples.div_ceil(4),
        Element::U16 => samples.div_ceil(2),
    };
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(words, core_ops::CONVERT_DEPTH.workgroup[0], max_workgroups);
    let push = ConvertDepthPush {
        samples: samples as u32,
        row_stride,
        width: planes.input.width(),
        size: pattern.size,
        across: shift.across,
        down: shift.down,
        multiplier: conversion.multiplier,
        offset: conversion.offset,
        largest: conversion.largest,
    };
    let spec = [conversion.input.as_spec(), output.as_spec()];
    let bindings = [
        planes.input.range(),
        pattern.values.whole(),
        planes.output.range(),
    ];

    launch_groups(client, &core_ops::CONVERT_DEPTH, &spec, &push, &bindings, groups)
}
