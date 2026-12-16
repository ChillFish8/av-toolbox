use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::fine::RampPlanes;
use super::{LinearPush, PlanePush};
use crate::DevicePlane;
use crate::dispatch::{launch_2d, launch_groups, row_stride_1d};
use crate::rgvs::RepairMode;
use crate::shaders::dehalo as dehalo_shaders;

/// Everything havsfunc's HQDeringmod runs with.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct DeringParams {
    /// How many square maximum passes grow the ring mask's outer edge.
    pub mrad: u32,
    /// How many inflate passes soften the ring mask's outer edge, after `mrad`.
    pub msmooth: u32,
    /// Whether the ring mask keeps the edge itself, rather than cutting it out with `minp`.
    pub incedge: bool,
    /// Edges weaker than this, once scaled, are not part of the ring mask.
    pub mthr: f32,
    /// Which combination of inflate and square minimum passes shrinks the ring mask's inner edge.
    pub minp: u32,
    /// The MinBlur radius the smoothing pass runs.
    pub nrmode: u32,
    /// How many contrasharpening passes run. 0 skips contrasharpening.
    pub sharp: u32,
    /// The repair mode the smoothed plane is repaired against the clip with, when set.
    pub drrep: Option<RepairMode>,
    /// How far a darkening sample may move before it is limited back toward the plane.
    pub thr: f32,
    /// How far a brightening sample may move before it is limited back toward the plane.
    pub darkthr: f32,
    /// How far past `thr`/`darkthr` a sample blends rather than falling straight back.
    pub elast: f32,
    /// The bits one sample holds.
    pub bits: u32,
}

impl DeringParams {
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

/// Moves `smoothed` by whichever of `sharpened` or `repaired` changes it least.
pub fn contra_limit_sample(smoothed: f32, sharpened: f32, repaired: f32) -> f32 {
    let chosen = if repaired.abs() > sharpened.abs() {
        sharpened
    } else {
        repaired
    };

    smoothed + chosen
}

/// Limits `filtered` back toward `plane` once it moves past `thr`/`darkthr`, blending between them
/// and `elast` times them.
pub fn limit_sample(plane: f32, filtered: f32, thr: f32, darkthr: f32, elast: f32) -> f32 {
    let difference = filtered - plane;
    let threshold = if difference > 0.0 { darkthr } else { thr };
    let size = difference.abs();
    let elastic_threshold = threshold * elast;

    if size <= threshold {
        filtered
    } else if size >= elastic_threshold {
        plane
    } else {
        plane + difference * (elastic_threshold - size) / (elastic_threshold - threshold)
    }
}

/// Cuts `inner` out of `outer`, or passes `outer` through unchanged when `incedge` is set.
pub fn ring_mask_sample(outer: f32, inner: f32, incedge: bool, peak: f32) -> f32 {
    if incedge {
        outer
    } else {
        outer * (peak - inner) / peak
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct LimitPush {
    samples: u32,
    row_stride: u32,
    thr: f32,
    darkthr: f32,
    elast: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct RingMaskPush {
    samples: u32,
    row_stride: u32,
    incedge: u32,
    peak: f32,
}

/// The planes one contra-limit reads and writes, all f32 and one size.
#[derive(Debug, Clone, Copy)]
pub struct ContraPlanes<'a> {
    pub smoothed: DevicePlane<'a>,
    pub sharpened: DevicePlane<'a>,
    pub repaired: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
}

/// The planes one limit-filter reads and writes, all f32 and one size.
#[derive(Debug, Clone, Copy)]
pub struct LimitPlanes<'a> {
    pub plane: DevicePlane<'a>,
    pub filtered: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
}

/// The planes one ring-mask reads and writes, all f32 and one size.
#[derive(Debug, Clone, Copy)]
pub struct RingPlanes<'a> {
    pub outer: DevicePlane<'a>,
    pub inner: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
}

/// Writes `contra_limit_sample` at each sample.
pub fn contra_limit(client: &GpuClient, planes: ContraPlanes<'_>) -> Result<(), GpuError> {
    let samples = planes.output.samples();
    let kernel = &dehalo_shaders::CONTRA_LIMIT;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = LinearPush {
        samples: samples as u32,
        row_stride,
    };
    let bindings = [
        planes.smoothed.range(),
        planes.sharpened.range(),
        planes.repaired.range(),
        planes.output.range(),
    ];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}

/// Writes `limit_sample` at each sample.
pub fn limit_filter(
    client: &GpuClient,
    planes: LimitPlanes<'_>,
    thr: f32,
    darkthr: f32,
    elast: f32,
) -> Result<(), GpuError> {
    let samples = planes.output.samples();
    let kernel = &dehalo_shaders::LIMIT_FILTER;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = LimitPush {
        samples: samples as u32,
        row_stride,
        thr,
        darkthr,
        elast,
    };
    let bindings = [
        planes.plane.range(),
        planes.filtered.range(),
        planes.output.range(),
    ];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}

/// Writes `ring_mask_sample` at each sample.
pub fn ring_mask(
    client: &GpuClient,
    planes: RingPlanes<'_>,
    incedge: bool,
    peak: f32,
) -> Result<(), GpuError> {
    let samples = planes.output.samples();
    let kernel = &dehalo_shaders::RING_MASK;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = RingMaskPush {
        samples: samples as u32,
        row_stride,
        incedge: u32::from(incedge),
        peak,
    };
    let bindings = [planes.outer.range(), planes.inner.range(), planes.output.range()];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PrewittThresholdPush {
    width: u32,
    height: u32,
    low: f32,
    high: f32,
    peak: f32,
    invert: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct LimitRingMergePush {
    samples: u32,
    row_stride: u32,
    thr: f32,
    darkthr: f32,
    elast: f32,
    incedge: u32,
    peak: f32,
}

/// The planes one fused contra-sharpen step reads and writes, all f32 and one size.
#[derive(Debug, Clone, Copy)]
pub struct ContraSharpenFusedPlanes<'a> {
    pub input: DevicePlane<'a>,
    pub min_blurred: DevicePlane<'a>,
    pub pre: DevicePlane<'a>,
    pub method: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
}

/// Fuses the two differences, Repair mode 1, and `contra_limit` in `dering/hq` into one pass.
pub fn contra_sharpen_fused(
    client: &GpuClient,
    planes: ContraSharpenFusedPlanes<'_>,
) -> Result<(), GpuError> {
    let width = planes.output.width();
    let height = planes.output.height();
    let push = PlanePush { width, height };
    let bindings = [
        planes.input.range(),
        planes.min_blurred.range(),
        planes.pre.range(),
        planes.method.range(),
        planes.output.range(),
    ];

    launch_2d(
        client,
        &dehalo_shaders::CONTRA_SHARPEN_FUSED,
        &[],
        &push,
        &bindings,
        width,
        height,
    )
}

/// Fuses `prewitt` and `threshold_mask` into one pass.
pub fn prewitt_threshold(
    client: &GpuClient,
    planes: RampPlanes<'_>,
    low: f32,
    high: f32,
    peak: f32,
    invert: bool,
) -> Result<(), GpuError> {
    let width = planes.output.width();
    let height = planes.output.height();
    let push = PrewittThresholdPush {
        width,
        height,
        low,
        high,
        peak,
        invert: u32::from(invert),
    };
    let bindings = [planes.input.range(), planes.output.range()];

    launch_2d(
        client,
        &dehalo_shaders::PREWITT_THRESHOLD,
        &[],
        &push,
        &bindings,
        width,
        height,
    )
}

/// The planes one fused limit-filter, ring-mask, and merge step reads and writes.
#[derive(Debug, Clone, Copy)]
pub struct LimitRingMergePlanes<'a> {
    pub input: DevicePlane<'a>,
    pub repaired: DevicePlane<'a>,
    pub outer: DevicePlane<'a>,
    pub inner: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
}

/// Fuses `limit_filter`, `ring_mask`, and `merge_masked` into one pass.
pub fn limit_ring_merge(
    client: &GpuClient,
    planes: LimitRingMergePlanes<'_>,
    thr: f32,
    darkthr: f32,
    elast: f32,
    incedge: bool,
    peak: f32,
) -> Result<(), GpuError> {
    let samples = planes.output.samples();
    let kernel = &dehalo_shaders::LIMIT_RING_MERGE;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = LimitRingMergePush {
        samples: samples as u32,
        row_stride,
        thr,
        darkthr,
        elast,
        incedge: u32::from(incedge),
        peak,
    };
    let bindings = [
        planes.input.range(),
        planes.repaired.range(),
        planes.outer.range(),
        planes.inner.range(),
        planes.output.range(),
    ];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct RingMaskLimitMerge2DPush {
    width: u32,
    height: u32,
    thr: f32,
    darkthr: f32,
    elast: f32,
    incedge: u32,
    peak: f32,
}

/// The planes one fused Prewitt threshold + 3x3 median pass reads and writes.
#[derive(Debug, Clone, Copy)]
pub struct PrewittThresholdMedianPlanes<'a> {
    pub input: DevicePlane<'a>,
    pub pm: DevicePlane<'a>,
    pub pm_median: DevicePlane<'a>,
}

/// Computes Prewitt edges, thresholds into `pm`, and writes the 3x3 median into `pm_median` in one pass.
pub fn prewitt_threshold_median_lds(
    client: &GpuClient,
    planes: PrewittThresholdMedianPlanes<'_>,
    low: f32,
    high: f32,
    peak: f32,
    invert: bool,
) -> Result<(), GpuError> {
    let width = planes.pm.width();
    let height = planes.pm.height();
    let push = PrewittThresholdPush {
        width,
        height,
        low,
        high,
        peak,
        invert: u32::from(invert),
    };
    let bindings = [planes.input.range(), planes.pm.range(), planes.pm_median.range()];

    launch_2d(
        client,
        &dehalo_shaders::PREWITT_THRESHOLD_MEDIAN_LDS,
        &[],
        &push,
        &bindings,
        width,
        height,
    )
}

/// The planes one fused `sharp == 1` contra-sharpen pass reads and writes.
#[derive(Debug, Clone, Copy)]
pub struct ContraSharpenS1Planes<'a> {
    pub input: DevicePlane<'a>,
    pub min_blurred: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
}

/// Fuses 3x3 median, 3x3 binomial, differences, Repair mode 1, and `contra_limit` for `sharp == 1`.
pub fn contra_sharpen_s1_lds(client: &GpuClient, planes: ContraSharpenS1Planes<'_>) -> Result<(), GpuError> {
    let width = planes.output.width();
    let height = planes.output.height();
    let push = PlanePush { width, height };
    let bindings = [
        planes.input.range(),
        planes.min_blurred.range(),
        planes.output.range(),
    ];

    launch_2d(
        client,
        &dehalo_shaders::CONTRA_SHARPEN_S1_LDS,
        &[],
        &push,
        &bindings,
        width,
        height,
    )
}

/// The planes one fused default ring-mask morphology and limit-ring-merge pass reads and writes.
#[derive(Debug, Clone, Copy)]
pub struct RingMaskLimitMergePlanes<'a> {
    pub input: DevicePlane<'a>,
    pub repaired: DevicePlane<'a>,
    pub fmask: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
}

/// Fuses outer `inflate(max(fmask))`, inner `min(inflate(fmask))`, and `limit_ring_merge` in one pass.
pub fn ring_mask_limit_merge_lds(
    client: &GpuClient,
    planes: RingMaskLimitMergePlanes<'_>,
    thr: f32,
    darkthr: f32,
    elast: f32,
    incedge: bool,
    peak: f32,
) -> Result<(), GpuError> {
    let width = planes.output.width();
    let height = planes.output.height();
    let push = RingMaskLimitMerge2DPush {
        width,
        height,
        thr,
        darkthr,
        elast,
        incedge: u32::from(incedge),
        peak,
    };
    let bindings = [
        planes.input.range(),
        planes.repaired.range(),
        planes.fmask.range(),
        planes.output.range(),
    ];

    launch_2d(
        client,
        &dehalo_shaders::RING_MASK_LIMIT_MERGE_LDS,
        &[],
        &push,
        &bindings,
        width,
        height,
    )
}
