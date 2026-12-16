use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::fmtc_gauss_taps;
use crate::blur::capped_tile_workgroups;
use crate::dispatch::launch_groups;
use crate::plane::are_distinct;
use crate::resize::{Taps, Weights, upload};
use crate::shaders::deinterlace as shader;
use crate::{DevicePlane, assert_plane_sized};

/// How many samples each side of a sample the gaussian reaches.
const REACH: u32 = 4;
/// How many samples each output of the gaussian reads along an axis.
const TAP_COUNT: u32 = 2 * REACH + 1;

/// The width of the output tile a workgroup writes.
const TILE_WIDTH: u32 = 32;
/// The height of the output tile a workgroup writes.
const TILE_HEIGHT: u32 = 32;

/// The gaussian tables of one plane size and sharpness, on the device.
///
/// Output `i` of a line reads the 9 samples from `i - 4`, each with its own weights.
#[derive(Debug)]
pub struct GaussTables {
    across: Weights,
    down: Weights,
}

impl GaussTables {
    /// Builds the tables of a `size` plane, as `(width, height)`, for fmtc's gaussian of `a1 = sharpness`.
    pub fn new(client: &GpuClient, size: (u32, u32), sharpness: f32) -> Result<Self, GpuError> {
        let across = fmtc_gauss_taps(size.0, sharpness);
        let down = fmtc_gauss_taps(size.1, sharpness);
        assert_centred(&across);
        assert_centred(&down);

        let across_weights = upload(client, &across)?;
        let down_weights = upload(client, &down)?;

        Ok(Self {
            across: across_weights,
            down: down_weights,
        })
    }
}

/// Asserts that output `i` of `taps` reads [TAP_COUNT] samples from `i - REACH`.
fn assert_centred(taps: &Taps) {
    assert_eq!(
        taps.count, TAP_COUNT,
        "the gaussian reads {} taps, expected {TAP_COUNT}",
        taps.count
    );

    for (index, start) in taps.starts.iter().enumerate() {
        let expected = index as i32 - REACH as i32;
        assert_eq!(
            *start, expected,
            "gaussian output {index} starts at {start}, expected {expected}"
        );
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct SpreadPush {
    width: u32,
    height: u32,
}

/// Blurs `input` into `output` with the 3x3 binomial and then fmtc's gaussian from `gauss`, in one launch.
///
/// Both blurs clamp at the border, and the gaussian keeps each output's own weights. The planes must be
/// separate.
pub fn blur_and_spread(
    client: &GpuClient,
    gauss: &GaussTables,
    input: DevicePlane<'_>,
    output: DevicePlane<'_>,
) -> Result<(), GpuError> {
    let width = output.width();
    let height = output.height();
    let bytes = size_of::<f32>();
    assert_plane_sized(&input, width, height, bytes, "spread input");
    assert_plane_sized(&output, width, height, bytes, "spread output");
    assert!(
        are_distinct(&[input.range(), output.range()]),
        "the spread input and output must be separate planes"
    );
    assert_eq!(
        gauss.across.outputs(),
        width,
        "the across table does not match the plane width"
    );
    assert_eq!(
        gauss.down.outputs(),
        height,
        "the down table does not match the plane height"
    );

    let groups = capped_tile_workgroups(width, height, TILE_WIDTH, TILE_HEIGHT);
    let push = SpreadPush { width, height };
    let bindings = [
        input.range(),
        gauss.across.weights(),
        gauss.down.weights(),
        output.range(),
    ];

    launch_groups(client, &shader::BLUR_AND_SPREAD, &[], &push, &bindings, groups)
}
