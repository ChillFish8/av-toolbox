use av_toolbox_gpu::{GpuClient, GpuError};

use super::{
    QtgmcTables,
    blur_and_spread,
    clamped_difference,
    merge,
    resharpen,
    search_clip,
    subtract,
    vertical_midpoint,
};
use crate::DevicePlane;
use crate::neighbourhood::{Edge, NeighbourPlanes, Smooth, smooth_with_edge};
use crate::plane::are_distinct;

/// Scratch planes the composite steps pass through, all of one plane size.
#[derive(Debug, Clone, Copy)]
pub struct StepScratch<'a> {
    pub first: DevicePlane<'a>,
    pub second: DevicePlane<'a>,
}

/// The weight of `repaired` in the search clip's blur.
const SEARCH_REPAIRED_WEIGHT: f32 = 0.1;

/// The planes the search clip is built from, all of one size and all separate.
#[derive(Debug, Clone, Copy)]
pub struct SearchPlanes<'a> {
    pub repaired: DevicePlane<'a>,
    pub bob: DevicePlane<'a>,
    pub scratch: StepScratch<'a>,
    pub output: DevicePlane<'a>,
}

/// Builds the clip motion is searched on from `repaired` and the `bob`.
pub fn search_clip_from_repaired(
    client: &GpuClient,
    tables: &QtgmcTables,
    planes: SearchPlanes<'_>,
    bits: u32,
) -> Result<(), GpuError> {
    let SearchPlanes {
        repaired,
        bob,
        scratch,
        output,
    } = planes;
    let StepScratch { first, second } = scratch;
    debug_assert!(
        are_distinct(&[
            repaired.range(),
            bob.range(),
            first.range(),
            second.range(),
            output.range(),
        ]),
        "the search clip planes must all be separate"
    );

    blur_and_spread(client, &tables.narrow, repaired, first)?;
    merge(client, first, repaired, second, SEARCH_REPAIRED_WEIGHT)?;
    search_clip(client, second, repaired, bob, output, bits)
}

/// Resharpens `input` as SMode 2 does, by `strength`.
pub fn smode2_resharpen(
    client: &GpuClient,
    input: DevicePlane<'_>,
    scratch: StepScratch<'_>,
    output: DevicePlane<'_>,
    strength: f32,
    bits: u32,
) -> Result<(), GpuError> {
    let StepScratch { first, second } = scratch;
    debug_assert!(
        are_distinct(&[input.range(), first.range(), second.range(), output.range()]),
        "the resharpen planes must all be separate"
    );

    vertical_midpoint(client, input, first)?;

    let smoothing = NeighbourPlanes {
        input: first,
        output: second,
    };
    smooth_with_edge(client, smoothing, Smooth::Binomial, Edge::Clamp)?;

    resharpen(client, input, second, output, strength, bits)
}

/// The planes the back-blend is built from, all of one size and all separate.
#[derive(Debug, Clone, Copy)]
pub struct BackBlendPlanes<'a> {
    pub sharpened: DevicePlane<'a>,
    pub unsharpened: DevicePlane<'a>,
    pub scratch: StepScratch<'a>,
    pub output: DevicePlane<'a>,
}

/// Removes the blur of what sharpening added to luma from `sharpened`.
pub fn back_blend(
    client: &GpuClient,
    tables: &QtgmcTables,
    planes: BackBlendPlanes<'_>,
    bits: u32,
) -> Result<(), GpuError> {
    let BackBlendPlanes {
        sharpened,
        unsharpened,
        scratch,
        output,
    } = planes;
    let StepScratch { first, second } = scratch;
    debug_assert!(
        are_distinct(&[
            sharpened.range(),
            unsharpened.range(),
            first.range(),
            second.range(),
            output.range(),
        ]),
        "the back-blend planes must all be separate"
    );

    clamped_difference(client, sharpened, unsharpened, first, bits)?;
    blur_and_spread(client, &tables.wide, first, second)?;
    subtract(client, sharpened, second, output, bits)
}
