use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::alpha::AlphaParams;
use crate::DevicePlane;
use crate::dispatch::{launch_groups, row_stride_1d};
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
