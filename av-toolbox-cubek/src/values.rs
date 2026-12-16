use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use crate::DevicePlane;
use crate::depth::{Element, Source};
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::matrix::{MatrixSamples, SampleRange, scaling};
use crate::shaders::core_ops;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct LinearPush {
    samples: u32,
    row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct NarrowPush {
    samples: u32,
    row_stride: u32,
    peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct OffsetPush {
    samples: u32,
    row_stride: u32,
    amount: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct FloatCodesPush {
    samples: u32,
    row_stride: u32,
    offset: f32,
    scale: f32,
    peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct CodesToFloatPush {
    samples: u32,
    row_stride: u32,
    offset: f32,
    scale: f32,
}

/// Copies an integer plane into f32 code values.
pub fn widen(
    client: &GpuClient,
    input: DevicePlane<'_>,
    output: DevicePlane<'_>,
    element: Element,
) -> Result<(), GpuError> {
    let samples = output.samples();
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, core_ops::WIDEN.workgroup[0], max_workgroups);
    let push = LinearPush {
        samples: samples as u32,
        row_stride,
    };
    let spec = [element.as_spec()];
    let bindings = [input.range(), output.range()];

    launch_groups(client, &core_ops::WIDEN, &spec, &push, &bindings, groups)
}

/// Rounds f32 code values to nearest, clamped to `0..=peak`, into an integer plane.
pub fn narrow(
    client: &GpuClient,
    input: DevicePlane<'_>,
    output: DevicePlane<'_>,
    element: Element,
    peak: f32,
) -> Result<(), GpuError> {
    let samples = output.samples();
    let words = match element {
        Element::U8 => samples.div_ceil(4),
        Element::U16 => samples.div_ceil(2),
    };
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(words, core_ops::NARROW.workgroup[0], max_workgroups);
    let push = NarrowPush {
        samples: samples as u32,
        row_stride,
        peak,
    };
    let spec = [element.as_spec()];
    let bindings = [input.range(), output.range()];

    launch_groups(client, &core_ops::NARROW, &spec, &push, &bindings, groups)
}

/// Adds `amount` to every sample of an f32 plane, writing the result into `output`.
pub fn offset(
    client: &GpuClient,
    input: DevicePlane<'_>,
    output: DevicePlane<'_>,
    amount: f32,
) -> Result<(), GpuError> {
    let samples = output.samples();
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, core_ops::OFFSET.workgroup[0], max_workgroups);
    let push = OffsetPush {
        samples: samples as u32,
        row_stride,
        amount,
    };
    let bindings = [input.range(), output.range()];

    launch_groups(client, &core_ops::OFFSET, &[], &push, &bindings, groups)
}

/// How full range float samples map onto the code values of a plane.
///
/// A code is `sample * scale + offset`, and `peak` is the largest code.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct FloatCodes {
    pub offset: f32,
    pub scale: f32,
    pub peak: f32,
}

impl FloatCodes {
    /// The mapping onto `bits` deep codes in `range`, for a chroma plane when `chroma` is set.
    pub fn new(bits: u32, range: SampleRange, chroma: bool) -> Self {
        let samples = MatrixSamples::U16 { bits };
        let (offset, scale) = scaling(samples, range, chroma);
        let peak = ((1u32 << bits) - 1) as f32;

        Self {
            offset: offset as f32,
            scale: scale as f32,
            peak,
        }
    }

    /// The same mapping for floats holding `code / peak` rather than codes.
    pub fn per_unit(self) -> Self {
        Self {
            offset: self.offset / self.peak,
            scale: self.scale / self.peak,
            peak: 1.0,
        }
    }
}

/// Maps float samples to f32 code values held to `0..=peak`, without rounding. A NaN sample reads as 0.
pub fn float_to_codes(
    client: &GpuClient,
    input: DevicePlane<'_>,
    output: DevicePlane<'_>,
    codes: FloatCodes,
) -> Result<(), GpuError> {
    let samples = output.samples();
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, core_ops::FLOAT_TO_CODES.workgroup[0], max_workgroups);
    let push = FloatCodesPush {
        samples: samples as u32,
        row_stride,
        offset: codes.offset,
        scale: codes.scale,
        peak: codes.peak,
    };
    let bindings = [input.range(), output.range()];

    launch_groups(client, &core_ops::FLOAT_TO_CODES, &[], &push, &bindings, groups)
}

/// Maps float samples to the nearest whole code value, held to `0..=peak`. A NaN sample reads as 0.
///
/// It suits kernels defined on integer codes. Without it, an F32 sample a hair below its code would read one
/// code lower.
pub fn float_to_whole_codes(
    client: &GpuClient,
    input: DevicePlane<'_>,
    output: DevicePlane<'_>,
    codes: FloatCodes,
) -> Result<(), GpuError> {
    let samples = output.samples();
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(
        samples,
        core_ops::FLOAT_TO_WHOLE_CODES.workgroup[0],
        max_workgroups,
    );
    let push = FloatCodesPush {
        samples: samples as u32,
        row_stride,
        offset: codes.offset,
        scale: codes.scale,
        peak: codes.peak,
    };
    let bindings = [input.range(), output.range()];

    launch_groups(
        client,
        &core_ops::FLOAT_TO_WHOLE_CODES,
        &[],
        &push,
        &bindings,
        groups,
    )
}

/// Maps code values held as `source` samples back to float samples, neither rounded nor clamped.
///
/// It divides by the scale rather than multiplying by its inverse, which keeps black and white on 0 and 1.
pub fn codes_to_float(
    client: &GpuClient,
    input: DevicePlane<'_>,
    output: DevicePlane<'_>,
    source: Source,
    codes: FloatCodes,
) -> Result<(), GpuError> {
    let samples = output.samples();
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, core_ops::CODES_TO_FLOAT.workgroup[0], max_workgroups);
    let push = CodesToFloatPush {
        samples: samples as u32,
        row_stride,
        offset: codes.offset,
        scale: codes.scale,
    };
    let spec = [source.as_spec()];
    let bindings = [input.range(), output.range()];

    launch_groups(client, &core_ops::CODES_TO_FLOAT, &spec, &push, &bindings, groups)
}
