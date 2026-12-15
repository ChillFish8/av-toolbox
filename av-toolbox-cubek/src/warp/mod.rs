mod blur;
#[cfg(test)]
mod tests;

use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

pub use self::blur::{blur_mask, blur_mask_passes};
use crate::DevicePlane;
use crate::depth::Element;
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::shaders::warp as shader;

/// Which blur smooths an edge mask.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum BlurKind {
    /// Reaches 6 samples either side.
    R6,
    /// Reaches 2 samples either side.
    R2,
}

/// Everything one aWarpSharp2 warp needs.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct WarpParams {
    pub element: Element,
    /// The bits one sample holds, between 8 and 16.
    pub bits: u32,
    /// The most an edge can weigh in the mask, on the 8-bit scale.
    pub thresh: u32,
    pub blur: BlurKind,
    /// How many times the blur runs.
    pub passes: u32,
    /// How far samples move toward edges, between -128 and 127. A negative depth moves them away.
    pub depth: i32,
}

impl WarpParams {
    /// The largest sample value.
    pub fn peak(&self) -> i32 {
        let levels = 1i32 << self.bits;

        levels - 1
    }

    /// `thresh` at the sample's own depth.
    pub fn scaled_thresh(&self) -> i32 {
        let shift = self.bits - 8;
        let scaled = self.thresh << shift;

        scaled as i32
    }
}

/// The planes one warp sharpen reads, passes through and writes.
///
/// `mask` and `scratch` hold u32 values. Every plane is one size.
#[derive(Debug, Clone, Copy)]
pub struct WarpPlanes<'a> {
    pub input: DevicePlane<'a>,
    pub mask: DevicePlane<'a>,
    pub scratch: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct EdgeMaskPush {
    width: u32,
    height: u32,
    samples: u32,
    row_stride: u32,
    peak: i32,
    thresh: i32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct WarpPush {
    width: u32,
    height: u32,
    samples: u32,
    row_stride: u32,
    extra_bits: i32,
    depth: i32,
    peak: i32,
}

fn element_spec(element: Element) -> u32 {
    match element {
        Element::U8 => 0,
        Element::U16 => 1,
    }
}

fn samples_per_word(element: Element) -> usize {
    match element {
        Element::U8 => 4,
        Element::U16 => 2,
    }
}

/// Writes aWarpSharp2's edge mask of `input` into `mask`, which holds u32 values.
///
/// Every plane is one size. A plane under 3 samples across or down gets an all-zero mask.
pub fn edge_mask(
    client: &GpuClient,
    input: DevicePlane<'_>,
    mask: DevicePlane<'_>,
    params: &WarpParams,
) -> Result<(), GpuError> {
    let width = input.width();
    let height = input.height();
    let samples = mask.samples();
    let kernel = &shader::EDGE_MASK;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = EdgeMaskPush {
        width,
        height,
        samples: samples as u32,
        row_stride,
        peak: params.peak(),
        thresh: params.scaled_thresh(),
    };
    let bindings = [input.range(), mask.range()];
    let spec = [element_spec(params.element)];

    launch_groups(client, kernel, &spec, &push, &bindings, groups)
}

/// Moves each sample of `input` along the slope of `mask` into `output`.
///
/// Every plane is one size.
pub fn warp_plane(
    client: &GpuClient,
    input: DevicePlane<'_>,
    mask: DevicePlane<'_>,
    output: DevicePlane<'_>,
    params: &WarpParams,
) -> Result<(), GpuError> {
    let width = input.width();
    let height = input.height();
    let samples = output.samples();
    let words = samples.div_ceil(samples_per_word(params.element));
    let kernel = &shader::WARP_PLANE;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(words, kernel.workgroup[0], max_workgroups);
    let push = WarpPush {
        width,
        height,
        samples: samples as u32,
        row_stride,
        extra_bits: params.bits as i32 - 8,
        depth: params.depth,
        peak: params.peak(),
    };
    let bindings = [input.range(), mask.range(), output.range()];
    let spec = [element_spec(params.element)];

    launch_groups(client, kernel, &spec, &push, &bindings, groups)
}

/// Runs the whole aWarpSharp2 warp on one plane.
///
/// It builds the edge mask, blurs it `params.passes` times, then warps the input along it. The blurred
/// mask may end in either `mask` or `scratch`.
pub fn warp_sharp(client: &GpuClient, planes: WarpPlanes<'_>, params: &WarpParams) -> Result<(), GpuError> {
    edge_mask(client, planes.input, planes.mask, params)?;

    let blurred = blur_mask_passes(client, planes.mask, planes.scratch, params.blur, params.passes)?;

    warp_plane(client, planes.input, blurred, planes.output, params)
}
