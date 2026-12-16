use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::PlanePush;
use super::alpha::AlphaParams;
use crate::DevicePlane;
use crate::dispatch::{launch_2d, launch_groups, row_stride_1d};
use crate::neighbourhood::{Extreme, Shape};
use crate::shaders::dehalo as dehalo_shaders;

/// Everything `dehalo/fine` runs with.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct FineParams {
    /// The inner `dehalo/alpha`, with `rx`, `ry`, `darkstr` and `brightstr` from `dehalo/fine`.
    pub alpha: AlphaParams,
    /// Edges weaker than this are not strong edges.
    pub thmi: f32,
    /// Edges stronger than this are fully strong edges.
    pub thma: f32,
    /// Edges weaker than this are not light edges.
    pub thlimi: f32,
    /// Edges stronger than this are fully light edges.
    pub thlima: f32,
    /// How far the dehaloed plane is contrasharpened back toward the clip. 0 skips it.
    pub contra: f32,
    /// Whether light edges are kept out of the mask as well as strong ones.
    pub excl: bool,
    /// How much of the strong edges themselves the mask takes in. 0 takes none.
    pub edgeproc: f32,
}

impl FineParams {
    /// The morphology radii, `rx` and `ry` rounded half away from zero.
    pub fn radii(&self) -> (u32, u32) {
        let across = self.alpha.rx.round() as u32;
        let down = self.alpha.ry.round() as u32;

        (across, down)
    }
}

/// Adds back the part of the blur's detail the dehalo took away, where the two agree in sign.
pub fn contrast_sample(dehaloed: f32, blurred: f32, repaired: f32, clip: f32, level: f32) -> f32 {
    let detail = (blurred - repaired) * 2.49 * level;
    let removed = clip - dehaloed;

    let restored = if detail * removed < 0.0 {
        0.0
    } else if detail.abs() < removed.abs() {
        detail
    } else {
        removed
    };

    dehaloed + restored
}

/// The band around strong edges the dehalo is kept to.
pub fn outside_sample(large: f32, strong: f32, shrink: f32, excl: bool, edgeproc: f32, peak: f32) -> f32 {
    let inside = if excl { strong.max(shrink) } else { strong };
    let band = ((large - inside) * 2.0).clamp(0.0, peak);

    if edgeproc <= 0.0 {
        return band;
    }

    let widened = band + strong * edgeproc * 0.66;

    widened.clamp(0.0, peak)
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ContrastPush {
    samples: u32,
    row_stride: u32,
    level: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct RampPush {
    samples: u32,
    row_stride: u32,
    low: f32,
    range: f32,
    peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ScalePush {
    samples: u32,
    row_stride: u32,
    factor: f32,
    peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct OutsidePush {
    samples: u32,
    row_stride: u32,
    excl: u32,
    edgeproc: f32,
    peak: f32,
}

/// The planes one contrasharpen step reads and writes, all f32 and one size.
#[derive(Debug, Clone, Copy)]
pub struct ContrastPlanes<'a> {
    pub dehaloed: DevicePlane<'a>,
    pub blurred: DevicePlane<'a>,
    pub repaired: DevicePlane<'a>,
    pub clip: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
}

/// Adds back the part of the blur's detail the dehalo took away, where the two agree in sign.
pub fn contrasharpen(client: &GpuClient, planes: ContrastPlanes<'_>, level: f32) -> Result<(), GpuError> {
    let samples = planes.output.samples();
    let kernel = &dehalo_shaders::CONTRASHARPEN;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = ContrastPush {
        samples: samples as u32,
        row_stride,
        level,
    };
    let bindings = [
        planes.dehaloed.range(),
        planes.blurred.range(),
        planes.repaired.range(),
        planes.clip.range(),
        planes.output.range(),
    ];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}

/// The plane one ramp or scale step reads and the plane it writes, both f32 and one size.
#[derive(Debug, Clone, Copy)]
pub struct RampPlanes<'a> {
    pub input: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
}

/// Writes `clamp((x - low) / range * 255, 0, peak)` at each sample.
pub fn ramp(
    client: &GpuClient,
    planes: RampPlanes<'_>,
    low: f32,
    range: f32,
    peak: f32,
) -> Result<(), GpuError> {
    let samples = planes.output.samples();
    let kernel = &dehalo_shaders::RAMP;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = RampPush {
        samples: samples as u32,
        row_stride,
        low,
        range,
        peak,
    };
    let bindings = [planes.input.range(), planes.output.range()];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}

/// Writes `clamp(x * factor, 0, peak)` at each sample.
pub fn scale_values(
    client: &GpuClient,
    planes: RampPlanes<'_>,
    factor: f32,
    peak: f32,
) -> Result<(), GpuError> {
    let samples = planes.output.samples();
    let kernel = &dehalo_shaders::SCALE_VALUES;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = ScalePush {
        samples: samples as u32,
        row_stride,
        factor,
        peak,
    };
    let bindings = [planes.input.range(), planes.output.range()];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}

/// The planes one outside-mask step reads and writes, all f32 and one size.
#[derive(Debug, Clone, Copy)]
pub struct OutsidePlanes<'a> {
    pub large: DevicePlane<'a>,
    pub strong: DevicePlane<'a>,
    pub shrink: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
}

/// Writes the band around strong edges the dehalo is kept to.
pub fn outside_mask(
    client: &GpuClient,
    planes: OutsidePlanes<'_>,
    excl: bool,
    edgeproc: f32,
    peak: f32,
) -> Result<(), GpuError> {
    let samples = planes.output.samples();
    let kernel = &dehalo_shaders::OUTSIDE_MASK;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = OutsidePush {
        samples: samples as u32,
        row_stride,
        excl: u32::from(excl),
        edgeproc,
        peak,
    };
    let bindings = [
        planes.large.range(),
        planes.strong.range(),
        planes.shrink.range(),
        planes.output.range(),
    ];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PrewittDualRampPush {
    width: u32,
    height: u32,
    strong_low: f32,
    strong_range: f32,
    light_low: f32,
    light_range: f32,
    peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ScaledExtremePush {
    width: u32,
    height: u32,
    factor: f32,
    peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct OutsideBoxScaleMergePush {
    width: u32,
    height: u32,
    excl: u32,
    edgeproc: f32,
    peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct RepairContrasharpenPush {
    width: u32,
    height: u32,
    level: f32,
}

fn shape_code(shape: Shape) -> u32 {
    match shape {
        Shape::Square => 0,
        Shape::Plus => 1,
        Shape::Horizontal => 2,
        Shape::Vertical => 3,
        Shape::Corners => 4,
    }
}

/// The planes one fused Prewitt dual-ramp pass reads and writes, all f32 and one size.
#[derive(Debug, Clone, Copy)]
pub struct PrewittDualRampPlanes<'a> {
    pub input: DevicePlane<'a>,
    pub strong: DevicePlane<'a>,
    pub light: DevicePlane<'a>,
}

/// Computes Prewitt edges in shared memory and writes both `strong` and `light` ramps in one pass.
pub fn prewitt_dual_ramp(
    client: &GpuClient,
    planes: PrewittDualRampPlanes<'_>,
    strong_low: f32,
    strong_range: f32,
    light_low: f32,
    light_range: f32,
    peak: f32,
) -> Result<(), GpuError> {
    let width = planes.input.width();
    let height = planes.input.height();
    let push = PrewittDualRampPush {
        width,
        height,
        strong_low,
        strong_range,
        light_low,
        light_range,
        peak,
    };
    let bindings = [planes.input.range(), planes.strong.range(), planes.light.range()];

    launch_2d(
        client,
        &dehalo_shaders::PREWITT_DUAL_RAMP,
        &[],
        &push,
        &bindings,
        width,
        height,
    )
}

/// Scales `input` by `factor` clamped to `0..=peak` and applies one 3x3 extreme pass in shared memory.
pub fn scaled_extreme_3x3(
    client: &GpuClient,
    planes: RampPlanes<'_>,
    factor: f32,
    peak: f32,
    which: Extreme,
    shape: Shape,
) -> Result<(), GpuError> {
    let width = planes.input.width();
    let height = planes.input.height();
    let push = ScaledExtremePush {
        width,
        height,
        factor,
        peak,
    };
    let spec = [shape_code(shape), u32::from(which == Extreme::Maximum)];
    let bindings = [planes.input.range(), planes.output.range()];

    launch_2d(
        client,
        &dehalo_shaders::SCALED_EXTREME_3X3,
        &spec,
        &push,
        &bindings,
        width,
        height,
    )
}

/// The planes one fused outside-mask, box smooth, scale, and merge pass reads and writes.
#[derive(Debug, Clone, Copy)]
pub struct OutsideMergePlanes<'a> {
    pub large: DevicePlane<'a>,
    pub strong: DevicePlane<'a>,
    pub shrink: DevicePlane<'a>,
    pub clip: DevicePlane<'a>,
    pub sharpened: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
}

/// Computes `outside_mask`, 3x3 box smooth, 2x scale, and masked merge into `output` in one pass.
pub fn outside_box_scale_merge(
    client: &GpuClient,
    planes: OutsideMergePlanes<'_>,
    excl: bool,
    edgeproc: f32,
    peak: f32,
) -> Result<(), GpuError> {
    let width = planes.output.width();
    let height = planes.output.height();
    let push = OutsideBoxScaleMergePush {
        width,
        height,
        excl: u32::from(excl),
        edgeproc,
        peak,
    };
    let bindings = [
        planes.large.range(),
        planes.strong.range(),
        planes.shrink.range(),
        planes.clip.range(),
        planes.sharpened.range(),
        planes.output.range(),
    ];

    launch_2d(
        client,
        &dehalo_shaders::OUTSIDE_BOX_SCALE_MERGE,
        &[],
        &push,
        &bindings,
        width,
        height,
    )
}

/// Fuses Repair mode 1 (`blurred` against `first`) with `contrasharpen` in one pass.
pub fn repair1_contrasharpen(
    client: &GpuClient,
    planes: ContrastPlanes<'_>,
    level: f32,
) -> Result<(), GpuError> {
    let width = planes.output.width();
    let height = planes.output.height();
    let push = RepairContrasharpenPush { width, height, level };
    let bindings = [
        planes.dehaloed.range(),
        planes.blurred.range(),
        planes.repaired.range(),
        planes.clip.range(),
        planes.output.range(),
    ];

    launch_2d(
        client,
        &dehalo_shaders::REPAIR1_CONTRASHARPEN,
        &[],
        &push,
        &bindings,
        width,
        height,
    )
}

/// Applies a single-pass 5x5 square or 21-tap octagon extreme in shared memory, optionally scaling input.
pub fn extreme_5x5_lds(
    client: &GpuClient,
    planes: RampPlanes<'_>,
    octagon: bool,
    which: Extreme,
    scale: Option<(f32, f32)>,
) -> Result<(), GpuError> {
    let width = planes.input.width();
    let height = planes.input.height();
    let (scaled, factor, peak) = match scale {
        Some((factor, peak)) => (1u32, factor, peak),
        None => (0u32, 1.0, 0.0),
    };
    let push = ScaledExtremePush {
        width,
        height,
        factor,
        peak,
    };
    let spec = [u32::from(octagon), u32::from(which == Extreme::Maximum), scaled];
    let bindings = [planes.input.range(), planes.output.range()];

    launch_2d(
        client,
        &dehalo_shaders::EXTREME_5X5_LDS,
        &spec,
        &push,
        &bindings,
        width,
        height,
    )
}

/// Applies the separable 5x5 `[1, 2, 3, 2, 1] / 9` shrink blur in one shared-memory pass.
pub fn shrink_blur_5x5_lds(client: &GpuClient, planes: RampPlanes<'_>) -> Result<(), GpuError> {
    let width = planes.input.width();
    let height = planes.input.height();
    let push = PlanePush { width, height };
    let bindings = [planes.input.range(), planes.output.range()];

    launch_2d(
        client,
        &dehalo_shaders::SHRINK_BLUR_5X5_LDS,
        &[],
        &push,
        &bindings,
        width,
        height,
    )
}

/// Fuses double Repair mode 1 (`blurred` against `median_plane`, then against `first`) with `contrasharpen`.
pub fn repair1_double_contra_lds(
    client: &GpuClient,
    planes: ContrastPlanes<'_>,
    level: f32,
) -> Result<(), GpuError> {
    let width = planes.output.width();
    let height = planes.output.height();
    let push = RepairContrasharpenPush { width, height, level };
    let bindings = [
        planes.dehaloed.range(),
        planes.blurred.range(),
        planes.repaired.range(),
        planes.clip.range(),
        planes.output.range(),
    ];

    launch_2d(
        client,
        &dehalo_shaders::REPAIR1_DOUBLE_CONTRA_LDS,
        &[],
        &push,
        &bindings,
        width,
        height,
    )
}
