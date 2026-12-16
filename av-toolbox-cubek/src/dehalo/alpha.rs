use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::{LinearPush, PlanePush};
use crate::dispatch::{launch_2d, launch_groups, row_stride_1d};
use crate::resize::{Weights, apply_rows_float, apply_rows_float_pair};
use crate::shaders::dehalo as dehalo_shaders;
use crate::{DevicePlane, assert_plane};

/// Everything `dehalo/alpha` runs with, on one plane of `bits`-bit samples.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct AlphaParams {
    /// How far a halo reaches across, in samples.
    pub rx: f32,
    /// How far a halo reaches down, in samples.
    pub ry: f32,
    /// How strongly dark halos are removed, at least 0.
    pub darkstr: f32,
    /// How strongly bright halos are removed, at least 0.
    pub brightstr: f32,
    /// Raising this protects more low-contrast detail.
    pub lowsens: f32,
    /// Raising this removes more high-contrast halos.
    pub highsens: f32,
    /// How far the clamp supersamples. 1 clamps with Repair mode 1 instead.
    pub ss: f32,
    /// The bits one sample holds.
    pub bits: u32,
}

impl AlphaParams {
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
}

/// The largest width or height `dehalo/alpha` will supersample a plane to.
pub const MAX_SUPERSAMPLED: u32 = 16384;

/// 16 below 16, otherwise `value` rounded to the nearest multiple of 4.
///
/// `None` when `value` is not finite, or when rounding it up to a multiple of 4 would overflow `u32`.
pub fn m4(value: f32) -> Option<u32> {
    if !value.is_finite() {
        return None;
    }

    if value < 16.0 {
        return Some(16);
    }

    let quarters = (value / 4.0).round() as u32;

    quarters.checked_mul(4)
}

/// The sizes `dehalo/alpha` resizes one plane through.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct AlphaSizes {
    /// The halo-free estimate's size.
    pub small: (u32, u32),
    /// The clamp's size, when it supersamples.
    pub supersampled: Option<(u32, u32)>,
}

/// The sizes for one plane of `width` by `height`, or `None` when a size cannot be computed or a
/// supersampled axis would exceed [MAX_SUPERSAMPLED].
pub fn alpha_sizes(width: u32, height: u32, params: &AlphaParams) -> Option<AlphaSizes> {
    let small_width = m4(width as f32 / params.rx)?;
    let small_height = m4(height as f32 / params.ry)?;

    let supersampled = if params.ss <= 1.0 {
        None
    } else {
        let large_width = m4(width as f32 * params.ss)?;
        let large_height = m4(height as f32 * params.ss)?;

        if large_width > MAX_SUPERSAMPLED || large_height > MAX_SUPERSAMPLED {
            return None;
        }

        Some((large_width, large_height))
    };

    Some(AlphaSizes {
        small: (small_width, small_height),
        supersampled,
    })
}

/// The halo mask's constants at this depth.
#[derive(Debug, Copy, Clone, PartialEq)]
pub(crate) struct HaloConstants {
    pub(crate) full: f32,
    pub(crate) low: f32,
    pub(crate) offset: f32,
    pub(crate) span: f32,
    pub(crate) high: f32,
    pub(crate) peak: f32,
}

impl HaloConstants {
    pub(crate) fn new(params: &AlphaParams) -> Self {
        Self {
            full: params.scale(255.0),
            low: params.scale(params.lowsens),
            offset: params.scale(256.0),
            span: params.scale(512.0),
            high: params.highsens / 100.0,
            peak: params.peak(),
        }
    }
}

/// Moves the halo-free estimate toward the clip where the clip's local range outweighs the estimate's.
///
/// `clip_range` and `halo_range` are each plane's 3x3 maximum minus its minimum.
pub fn halo_mask_sample(
    clip: f32,
    halos: f32,
    clip_range: f32,
    halo_range: f32,
    params: &AlphaParams,
) -> f32 {
    let constants = HaloConstants::new(params);
    let contrast = (clip_range - halo_range) / (clip_range + 0.000001);
    let sensitivity = contrast * constants.full - constants.low;
    let weight = (clip_range + constants.offset) / constants.span + constants.high;
    let mask = (sensitivity * weight).clamp(0.0, constants.peak);

    halos + (clip - halos) * mask / constants.peak
}

/// Pulls `clip` toward `remove`.
///
/// It moves by `darkstr` where the clip is darker than `remove`, and by `brightstr` otherwise.
pub fn strength_sample(clip: f32, remove: f32, params: &AlphaParams) -> f32 {
    let strength = if clip < remove {
        params.darkstr
    } else {
        params.brightstr
    };
    let pulled = clip - (clip - remove) * strength;

    pulled.clamp(0.0, params.peak())
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct HaloMaskPush {
    samples: u32,
    row_stride: u32,
    full: f32,
    low: f32,
    offset: f32,
    span: f32,
    high: f32,
    peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct StrengthPush {
    samples: u32,
    row_stride: u32,
    darkstr: f32,
    brightstr: f32,
    peak: f32,
}

/// The planes one halo mask blend reads and writes, all f32 and one size.
#[derive(Debug, Clone, Copy)]
pub struct HaloPlanes<'a> {
    pub clip: DevicePlane<'a>,
    pub halos: DevicePlane<'a>,
    pub clip_max: DevicePlane<'a>,
    pub clip_min: DevicePlane<'a>,
    pub halo_max: DevicePlane<'a>,
    pub halo_min: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
}

/// Writes `lets`, the halo-free estimate moved toward the clip where the clip holds real detail.
pub fn blend_halo_mask(
    client: &GpuClient,
    planes: HaloPlanes<'_>,
    params: &AlphaParams,
) -> Result<(), GpuError> {
    let constants = HaloConstants::new(params);
    let samples = planes.output.samples();
    let kernel = &dehalo_shaders::HALO_MASK;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = HaloMaskPush {
        samples: samples as u32,
        row_stride,
        full: constants.full,
        low: constants.low,
        offset: constants.offset,
        span: constants.span,
        high: constants.high,
        peak: constants.peak,
    };
    let bindings = [
        planes.clip.range(),
        planes.halos.range(),
        planes.clip_max.range(),
        planes.clip_min.range(),
        planes.halo_max.range(),
        planes.halo_min.range(),
        planes.output.range(),
    ];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}

/// The planes one clamp reads and writes, all f32 and one size.
#[derive(Debug, Clone, Copy)]
pub struct ClampPlanes<'a> {
    pub clip: DevicePlane<'a>,
    pub highest: DevicePlane<'a>,
    pub lowest: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
}

/// Writes `max(min(clip, highest), lowest)` at each sample.
pub fn clamp_between(client: &GpuClient, planes: ClampPlanes<'_>) -> Result<(), GpuError> {
    let samples = planes.output.samples();
    let kernel = &dehalo_shaders::CLAMP_BETWEEN;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = LinearPush {
        samples: samples as u32,
        row_stride,
    };
    let bindings = [
        planes.clip.range(),
        planes.highest.range(),
        planes.lowest.range(),
        planes.output.range(),
    ];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}

/// The planes one strength step reads and writes, all f32 and one size.
#[derive(Debug, Clone, Copy)]
pub struct StrengthPlanes<'a> {
    pub clip: DevicePlane<'a>,
    pub remove: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
}

/// Pulls the clip toward `remove` by `darkstr` or `brightstr`, clamped to `0..=peak`.
pub fn apply_strength(
    client: &GpuClient,
    planes: StrengthPlanes<'_>,
    params: &AlphaParams,
) -> Result<(), GpuError> {
    let peak = params.peak();
    let samples = planes.output.samples();
    let kernel = &dehalo_shaders::APPLY_STRENGTH;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = StrengthPush {
        samples: samples as u32,
        row_stride,
        darkstr: params.darkstr,
        brightstr: params.brightstr,
        peak,
    };
    let bindings = [planes.clip.range(), planes.remove.range(), planes.output.range()];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct HaloMask2DPush {
    width: u32,
    height: u32,
    full: f32,
    low: f32,
    offset: f32,
    span: f32,
    high: f32,
    peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct RepairStrengthPush {
    width: u32,
    height: u32,
    darkstr: f32,
    brightstr: f32,
    peak: f32,
}

/// The planes one fused 3x3 halo mask blend reads and writes, all f32 and one size.
#[derive(Debug, Clone, Copy)]
pub struct FusedHaloPlanes<'a> {
    pub clip: DevicePlane<'a>,
    pub halos: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
}

/// Computes local 3x3 extremes of `clip` and `halos` in shared memory and writes `lets` directly.
pub fn blend_halo_mask_3x3(
    client: &GpuClient,
    planes: FusedHaloPlanes<'_>,
    params: &AlphaParams,
) -> Result<(), GpuError> {
    let constants = HaloConstants::new(params);
    let width = planes.output.width();
    let height = planes.output.height();
    let push = HaloMask2DPush {
        width,
        height,
        full: constants.full,
        low: constants.low,
        offset: constants.offset,
        span: constants.span,
        high: constants.high,
        peak: constants.peak,
    };
    let bindings = [planes.clip.range(), planes.halos.range(), planes.output.range()];

    launch_2d(
        client,
        &dehalo_shaders::HALO_MASK_3X3,
        &[],
        &push,
        &bindings,
        width,
        height,
    )
}

/// The planes one fused 3x3 dual extreme pass reads and writes, all f32 and one size.
#[derive(Debug, Clone, Copy)]
pub struct DualExtremePlanes<'a> {
    pub input: DevicePlane<'a>,
    pub maximum: DevicePlane<'a>,
    pub minimum: DevicePlane<'a>,
}

/// Writes both the 3x3 square maximum and minimum of `input` in one pass.
pub fn dual_extreme_3x3(client: &GpuClient, planes: DualExtremePlanes<'_>) -> Result<(), GpuError> {
    let width = planes.input.width();
    let height = planes.input.height();
    let push = PlanePush { width, height };
    let bindings = [
        planes.input.range(),
        planes.maximum.range(),
        planes.minimum.range(),
    ];

    launch_2d(
        client,
        &dehalo_shaders::DUAL_EXTREME_3X3,
        &[],
        &push,
        &bindings,
        width,
        height,
    )
}

/// Repairs `clip` against `reference` with Repair mode 1 and applies halo strength in one pass.
pub fn repair1_apply_strength(
    client: &GpuClient,
    planes: StrengthPlanes<'_>,
    params: &AlphaParams,
) -> Result<(), GpuError> {
    let width = planes.output.width();
    let height = planes.output.height();
    let push = RepairStrengthPush {
        width,
        height,
        darkstr: params.darkstr,
        brightstr: params.brightstr,
        peak: params.peak(),
    };
    let bindings = [planes.clip.range(), planes.remove.range(), planes.output.range()];

    launch_2d(
        client,
        &dehalo_shaders::REPAIR1_STRENGTH,
        &[],
        &push,
        &bindings,
        width,
        height,
    )
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ResizeColsTripleClampPush {
    width: u32,
    in_height: u32,
    out_height: u32,
    clip_count: u32,
    mask_count: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ResizeColsStrengthPush {
    width: u32,
    in_height: u32,
    out_height: u32,
    count: u32,
    darkstr: f32,
    brightstr: f32,
    peak: f32,
}

/// The planes one fused 3x3 halo mask and dual extreme pass reads and writes.
#[derive(Debug, Clone, Copy)]
pub struct HaloDualExtremePlanes<'a> {
    pub clip: DevicePlane<'a>,
    pub halos: DevicePlane<'a>,
    pub maximum: DevicePlane<'a>,
    pub minimum: DevicePlane<'a>,
}

/// Computes `lets` via 3x3 halo mask and emits its 3x3 maximum and minimum in one pass.
pub fn halo_mask_dual_extreme_3x3(
    client: &GpuClient,
    planes: HaloDualExtremePlanes<'_>,
    params: &AlphaParams,
) -> Result<(), GpuError> {
    let constants = HaloConstants::new(params);
    let width = planes.clip.width();
    let height = planes.clip.height();
    let push = HaloMask2DPush {
        width,
        height,
        full: constants.full,
        low: constants.low,
        offset: constants.offset,
        span: constants.span,
        high: constants.high,
        peak: constants.peak,
    };
    let bindings = [
        planes.clip.range(),
        planes.halos.range(),
        planes.maximum.range(),
        planes.minimum.range(),
    ];

    launch_2d(
        client,
        &dehalo_shaders::HALO_MASK_DUAL_EXTREME_3X3,
        &[],
        &push,
        &bindings,
        width,
        height,
    )
}

/// The row-resized planes one fused triple column resize and clamp pass reads and writes.
#[derive(Debug, Clone, Copy)]
pub struct ResizeColsTripleClampPlanes<'a> {
    pub clip_rows: DevicePlane<'a>,
    pub max_rows: DevicePlane<'a>,
    pub min_rows: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
}

/// Resizes `clip_rows` with `clip_down` and `(max_rows, min_rows)` with `mask_down`, clamping in place.
pub fn resize_cols_triple_clamp(
    client: &GpuClient,
    planes: ResizeColsTripleClampPlanes<'_>,
    clip_down: &Weights,
    mask_down: &Weights,
) -> Result<(), GpuError> {
    let width = planes.output.width();
    let in_height = planes.clip_rows.height();
    let out_height = planes.output.height();
    assert_plane(&planes.clip_rows, width, in_height, "clip_rows");
    assert_plane(&planes.max_rows, width, in_height, "max_rows");
    assert_plane(&planes.min_rows, width, in_height, "min_rows");
    assert_plane(&planes.output, width, out_height, "output");
    assert_eq!(
        clip_down.outputs(),
        out_height,
        "the clip down table has {} outputs, expected {out_height}",
        clip_down.outputs()
    );
    assert_eq!(
        mask_down.outputs(),
        out_height,
        "the mask down table has {} outputs, expected {out_height}",
        mask_down.outputs()
    );

    let push = ResizeColsTripleClampPush {
        width,
        in_height,
        out_height,
        clip_count: clip_down.count(),
        mask_count: mask_down.count(),
    };
    let bindings = [
        planes.clip_rows.range(),
        planes.max_rows.range(),
        planes.min_rows.range(),
        clip_down.starts(),
        clip_down.weights(),
        mask_down.starts(),
        mask_down.weights(),
        planes.output.range(),
    ];

    launch_2d(
        client,
        &dehalo_shaders::RESIZE_COLS_TRIPLE_CLAMP,
        &[],
        &push,
        &bindings,
        width,
        out_height,
    )
}

/// The planes one supersampled triple resize and clamp stage reads, stages, and writes.
#[derive(Debug, Clone, Copy)]
pub struct ResizeTripleClampPlanes<'a> {
    pub clip: DevicePlane<'a>,
    pub maximum: DevicePlane<'a>,
    pub minimum: DevicePlane<'a>,
    pub clip_rows: DevicePlane<'a>,
    pub max_rows: DevicePlane<'a>,
    pub min_rows: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
}

/// Row-resizes `clip`, `maximum`, and `minimum` then runs their column passes and clamps in one pass.
pub fn resize_triple_clamp(
    client: &GpuClient,
    planes: ResizeTripleClampPlanes<'_>,
    clip_across: &Weights,
    clip_down: &Weights,
    mask_across: &Weights,
    mask_down: &Weights,
) -> Result<(), GpuError> {
    apply_rows_float(client, planes.clip, planes.clip_rows, clip_across)?;
    apply_rows_float_pair(
        client,
        planes.maximum,
        planes.minimum,
        planes.max_rows,
        planes.min_rows,
        mask_across,
    )?;

    let col_planes = ResizeColsTripleClampPlanes {
        clip_rows: planes.clip_rows,
        max_rows: planes.max_rows,
        min_rows: planes.min_rows,
        output: planes.output,
    };

    resize_cols_triple_clamp(client, col_planes, clip_down, mask_down)
}

/// The row-resized planes one fused column resize and strength pass reads and writes.
#[derive(Debug, Clone, Copy)]
pub struct ResizeColsStrengthPlanes<'a> {
    pub rows: DevicePlane<'a>,
    pub clip: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
}

/// Resizes `rows` vertically with `down` and blends `clip` toward the result with halo strength.
pub fn resize_cols_apply_strength(
    client: &GpuClient,
    planes: ResizeColsStrengthPlanes<'_>,
    down: &Weights,
    params: &AlphaParams,
) -> Result<(), GpuError> {
    let width = planes.output.width();
    let in_height = planes.rows.height();
    let out_height = planes.output.height();
    assert_plane(&planes.rows, width, in_height, "rows");
    assert_plane(&planes.clip, width, out_height, "clip");
    assert_plane(&planes.output, width, out_height, "output");
    assert_eq!(
        down.outputs(),
        out_height,
        "the down table has {} outputs, expected {out_height}",
        down.outputs()
    );

    let push = ResizeColsStrengthPush {
        width,
        in_height,
        out_height,
        count: down.count(),
        darkstr: params.darkstr,
        brightstr: params.brightstr,
        peak: params.peak(),
    };
    let bindings = [
        planes.rows.range(),
        down.starts(),
        down.weights(),
        planes.clip.range(),
        planes.output.range(),
    ];

    launch_2d(
        client,
        &dehalo_shaders::RESIZE_COLS_APPLY_STRENGTH,
        &[],
        &push,
        &bindings,
        width,
        out_height,
    )
}

/// The planes one downscale-and-strength stage reads, stages, and writes.
#[derive(Debug, Clone, Copy)]
pub struct ResizeStrengthPlanes<'a> {
    pub input: DevicePlane<'a>,
    pub rows: DevicePlane<'a>,
    pub clip: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
}

/// Row-resizes `input` then fuses its vertical resize with halo strength blending against `clip`.
pub fn resize_apply_strength(
    client: &GpuClient,
    planes: ResizeStrengthPlanes<'_>,
    across: &Weights,
    down: &Weights,
    params: &AlphaParams,
) -> Result<(), GpuError> {
    apply_rows_float(client, planes.input, planes.rows, across)?;

    let col_planes = ResizeColsStrengthPlanes {
        rows: planes.rows,
        clip: planes.clip,
        output: planes.output,
    };

    resize_cols_apply_strength(client, col_planes, down, params)
}
