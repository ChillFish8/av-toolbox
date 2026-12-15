use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::NeighbourPlanes;
use crate::dispatch::launch_2d;
use crate::shaders::neighbourhood as nbhd_shaders;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PrewittPush {
    width: u32,
    height: u32,
    peak: f32,
}

/// Writes havsfunc's `AvsPrewitt` edge strength, the largest absolute response of four compass kernels.
///
/// Each response is clamped to `peak`, as the integer convolution it mirrors is.
pub fn prewitt(client: &GpuClient, planes: NeighbourPlanes<'_>, peak: f32) -> Result<(), GpuError> {
    let width = planes.input.width();
    let height = planes.input.height();
    let push = PrewittPush { width, height, peak };
    let bindings = [planes.input.range(), planes.output.range()];

    launch_2d(
        client,
        &nbhd_shaders::PREWITT,
        &[],
        &push,
        &bindings,
        width,
        height,
    )
}
