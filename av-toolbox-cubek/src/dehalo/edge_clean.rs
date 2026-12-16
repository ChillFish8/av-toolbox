use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::fine::RampPlanes;
use super::{DifferencePlanes, MergePlanes};
use crate::DevicePlane;
use crate::depth::Element;
use crate::dispatch::{launch_2d, launch_groups, row_stride_1d};
use crate::rgvs::RepairMode;
use crate::shaders::dehalo as dehalo_shaders;
use crate::warp::{BlurKind, WarpParams};

/// Everything havsfunc's EdgeCleaner runs with.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct EdgeCleanParams {
    /// How far samples move in the warp.
    pub strength: u32,
    /// Whether the warp is repaired against the clip before merging.
    pub rep: bool,
    /// The repair mode `rep` runs, when set.
    pub rmode: RepairMode,
    /// Whether the particle-cleaning pass runs.
    pub smode: bool,
    /// Whether the merged result is repaired against hot pixels.
    pub hot: bool,
    /// How the plane's samples are stored.
    pub element: Element,
    /// The bits one sample holds.
    pub bits: u32,
}

impl EdgeCleanParams {
    pub fn peak(&self) -> f32 {
        let levels = 1u32 << self.bits;

        (levels - 1) as f32
    }

    /// `value` on the 8-bit scale, moved to this depth.
    pub fn scale(&self, value: f32) -> f32 {
        let shift = self.bits - 8;
        let factor = (1u32 << shift) as f32;

        value * factor
    }

    /// The warp EdgeCleaner runs, with a depth of half `strength`, plus 4 in `smode`, rounded half
    /// up.
    pub fn warp_params(&self) -> WarpParams {
        let smode_bonus = 4 * u32::from(self.smode);
        let depth = (self.strength + smode_bonus).div_ceil(2);

        WarpParams {
            element: self.element,
            bits: self.bits,
            thresh: 128,
            blur: BlurKind::R6,
            passes: 1,
            depth: depth as i32,
        }
    }
}

/// Zeroes edges weaker than `low`, fills edges stronger than `high`, and passes the rest through,
/// then flips around `peak` when `invert` is set.
pub fn threshold_sample(value: f32, low: f32, high: f32, peak: f32, invert: bool) -> f32 {
    let clamped = if value < low {
        0.0
    } else if value > high {
        peak
    } else {
        value
    };

    if invert { peak - clamped } else { clamped }
}

/// Stretches `value` from the window `low..low + span` to `0..1`, curves it by `exponent`, then
/// scales it back up to `peak`.
pub fn levels_sample(value: f32, low: f32, span: f32, exponent: f32, peak: f32) -> f32 {
    let stretched = ((value - low) / span).clamp(0.0, 1.0);
    let curved = f32::powf(stretched, exponent);

    curved * peak
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ThresholdPush {
    samples: u32,
    row_stride: u32,
    low: f32,
    high: f32,
    peak: f32,
    invert: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct LevelsPush {
    samples: u32,
    row_stride: u32,
    low: f32,
    span: f32,
    exponent: f32,
    peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct OffsetDifferencePush {
    samples: u32,
    row_stride: u32,
    offset: f32,
}

/// Writes `threshold_sample` at each sample.
pub fn threshold_mask(
    client: &GpuClient,
    planes: RampPlanes<'_>,
    low: f32,
    high: f32,
    peak: f32,
    invert: bool,
) -> Result<(), GpuError> {
    let samples = planes.output.samples();
    let kernel = &dehalo_shaders::THRESHOLD_MASK;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = ThresholdPush {
        samples: samples as u32,
        row_stride,
        low,
        high,
        peak,
        invert: u32::from(invert),
    };
    let bindings = [planes.input.range(), planes.output.range()];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}

/// Writes `levels_sample` at each sample.
pub fn levels(
    client: &GpuClient,
    planes: RampPlanes<'_>,
    low: f32,
    span: f32,
    exponent: f32,
    peak: f32,
) -> Result<(), GpuError> {
    let samples = planes.output.samples();
    let kernel = &dehalo_shaders::LEVELS;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = LevelsPush {
        samples: samples as u32,
        row_stride,
        low,
        span,
        exponent,
        peak,
    };
    let bindings = [planes.input.range(), planes.output.range()];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}

/// Writes `first - second + offset` at each sample.
pub fn offset_difference(
    client: &GpuClient,
    planes: DifferencePlanes<'_>,
    offset: f32,
) -> Result<(), GpuError> {
    let samples = planes.output.samples();
    let kernel = &dehalo_shaders::OFFSET_DIFFERENCE;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = OffsetDifferencePush {
        samples: samples as u32,
        row_stride,
        offset,
    };
    let bindings = [planes.first.range(), planes.second.range(), planes.output.range()];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PrewittThresholdMergePush {
    width: u32,
    height: u32,
    low: f32,
    high: f32,
    peak: f32,
    invert: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct OffsetDiffLevelsPush {
    samples: u32,
    row_stride: u32,
    offset: f32,
    low: f32,
    span: f32,
    exponent: f32,
    peak: f32,
}

/// The planes one fused Prewitt, threshold, box-smooth, and merge pass reads and writes.
#[derive(Debug, Clone, Copy)]
pub struct PrewittBoxMergePlanes<'a> {
    pub clip: DevicePlane<'a>,
    pub filtered: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
}

/// Fuses `prewitt(clip)` + `threshold_mask` + 3x3 box smooth + `merge_masked` into one pass.
pub fn prewitt_threshold_box_merge(
    client: &GpuClient,
    planes: PrewittBoxMergePlanes<'_>,
    low: f32,
    high: f32,
    peak: f32,
    invert: bool,
) -> Result<(), GpuError> {
    let width = planes.output.width();
    let height = planes.output.height();
    let push = PrewittThresholdMergePush {
        width,
        height,
        low,
        high,
        peak,
        invert: u32::from(invert),
    };
    let bindings = [
        planes.clip.range(),
        planes.filtered.range(),
        planes.output.range(),
    ];

    launch_2d(
        client,
        &dehalo_shaders::PREWITT_THRESHOLD_BOX_MERGE,
        &[],
        &push,
        &bindings,
        width,
        height,
    )
}

/// Fuses `offset_difference` and `levels` into one pass.
pub fn offset_diff_levels(
    client: &GpuClient,
    planes: DifferencePlanes<'_>,
    offset: f32,
    low: f32,
    span: f32,
    exponent: f32,
    peak: f32,
) -> Result<(), GpuError> {
    let samples = planes.output.samples();
    let kernel = &dehalo_shaders::OFFSET_DIFF_LEVELS;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = OffsetDiffLevelsPush {
        samples: samples as u32,
        row_stride,
        offset,
        low,
        span,
        exponent,
        peak,
    };
    let bindings = [planes.first.range(), planes.second.range(), planes.output.range()];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}

/// Fuses `prewitt(mask)` + `threshold_mask` + `merge_masked` into one pass.
pub fn prewitt_threshold_merge(
    client: &GpuClient,
    planes: MergePlanes<'_>,
    low: f32,
    high: f32,
    peak: f32,
    invert: bool,
) -> Result<(), GpuError> {
    let width = planes.output.width();
    let height = planes.output.height();
    let push = PrewittThresholdMergePush {
        width,
        height,
        low,
        high,
        peak,
        invert: u32::from(invert),
    };
    let bindings = [
        planes.mask.range(),
        planes.clip.range(),
        planes.filtered.range(),
        planes.output.range(),
    ];

    launch_2d(
        client,
        &dehalo_shaders::PREWITT_THRESHOLD_MERGE,
        &[],
        &push,
        &bindings,
        width,
        height,
    )
}
