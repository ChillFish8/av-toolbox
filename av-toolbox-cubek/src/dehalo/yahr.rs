use av_toolbox_gpu::{GpuClient, GpuError};

use super::{DifferencePlanes, LinearPush, PlanePush};
use crate::DevicePlane;
use crate::depth::Element;
use crate::dispatch::{launch_2d, launch_groups, row_stride_1d};
use crate::shaders::dehalo as dehalo_shaders;
use crate::warp::{BlurKind, WarpParams};

/// Everything havsfunc's YAHR runs its warp with.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct YahrParams {
    /// How many times YAHR's edge mask is blurred before it warps.
    pub blur: u32,
    /// How far samples move toward edges. A negative depth moves them away.
    pub depth: i32,
    /// How the plane's samples are stored.
    pub element: Element,
    /// The bits one sample holds.
    pub bits: u32,
}

impl YahrParams {
    /// The warp YAHR runs its own edge-aware pass through, with an r6 blur and a threshold of 128.
    pub fn warp_params(&self) -> WarpParams {
        WarpParams {
            element: self.element,
            bits: self.bits,
            thresh: 128,
            blur: BlurKind::R6,
            passes: self.blur,
            depth: self.depth,
        }
    }
}

/// The planes one YAHR combine reads and writes, all f32 and one size.
#[derive(Debug, Clone, Copy)]
pub struct YahrPlanes<'a> {
    pub clip: DevicePlane<'a>,
    pub detail: DevicePlane<'a>,
    pub limited: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
}

/// Writes `clip - (detail - limited)` at each sample.
pub fn yahr_combine(client: &GpuClient, planes: YahrPlanes<'_>) -> Result<(), GpuError> {
    let samples = planes.output.samples();
    let kernel = &dehalo_shaders::YAHR_COMBINE;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = LinearPush {
        samples: samples as u32,
        row_stride,
    };
    let bindings = [
        planes.clip.range(),
        planes.detail.range(),
        planes.limited.range(),
        planes.output.range(),
    ];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}

/// Computes a 3x3 binomial smooth of `second` and writes `first - blurred` into `output`.
pub fn smooth_binomial_diff(client: &GpuClient, planes: DifferencePlanes<'_>) -> Result<(), GpuError> {
    let width = planes.output.width();
    let height = planes.output.height();
    let push = PlanePush { width, height };
    let bindings = [planes.first.range(), planes.second.range(), planes.output.range()];

    launch_2d(
        client,
        &dehalo_shaders::SMOOTH_BINOMIAL_DIFF,
        &[],
        &push,
        &bindings,
        width,
        height,
    )
}

/// Fuses Repair mode 13 (`detail` against `limited` as warped detail) with `yahr_combine`.
pub fn repair13_yahr_combine(client: &GpuClient, planes: YahrPlanes<'_>) -> Result<(), GpuError> {
    let width = planes.output.width();
    let height = planes.output.height();
    let push = PlanePush { width, height };
    let bindings = [
        planes.clip.range(),
        planes.detail.range(),
        planes.limited.range(),
        planes.output.range(),
    ];

    launch_2d(
        client,
        &dehalo_shaders::REPAIR13_YAHR_COMBINE,
        &[],
        &push,
        &bindings,
        width,
        height,
    )
}
