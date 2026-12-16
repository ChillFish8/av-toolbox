use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::BlurKind;
use crate::blur::{MAX_SHARED_BYTES, capped_tile_workgroups};
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::plane::are_distinct;
use crate::shaders::warp as shader;
use crate::{DevicePlane, assert_plane_sized};

/// The width of the output tile a workgroup writes.
const TILE_WIDTH: u32 = 32;
/// The u32 values a workgroup's two staged buffers hold together.
const SHARED_VALUES: u32 = MAX_SHARED_BYTES / size_of::<u32>() as u32;

const fn reach_of(wide: bool) -> u32 {
    if wide { 6 } else { 2 }
}

/// How far the staged square reaches past the tile, a reach for every pass.
const fn border_of(wide: bool, passes: u32) -> u32 {
    reach_of(wide) * passes
}

/// The slots between two staged rows, odd so threads reading down a column hit distinct banks.
const fn staged_stride_of(wide: bool, passes: u32) -> u32 {
    let staged_width = TILE_WIDTH + 2 * border_of(wide, passes);

    staged_width | 1
}

/// The slots between two horizontally-blurred rows.
const fn across_stride_of(wide: bool, passes: u32) -> u32 {
    if passes == 1 {
        TILE_WIDTH | 1
    } else {
        staged_stride_of(wide, passes)
    }
}

/// The height of the output tile a workgroup writes.
const fn tile_height_of(wide: bool, passes: u32) -> u32 {
    if wide {
        16
    } else if passes == 1 {
        32
    } else {
        16
    }
}

const fn staged_height_of(wide: bool, passes: u32) -> u32 {
    tile_height_of(wide, passes) + 2 * border_of(wide, passes)
}

/// The most passes one launch runs.
///
/// A launch of several r6 passes is slower than one launch for each, as its border grows by 6 every pass.
const fn passes_per_launch(wide: bool) -> u32 {
    if wide { 1 } else { 2 }
}

/// Whether every launch of `wide` keeps a tile and fits its staged buffers in [SHARED_VALUES].
const fn fits(wide: bool) -> bool {
    let mut passes = 1;
    let mut fitting = true;

    while passes <= passes_per_launch(wide) {
        let height = staged_height_of(wide, passes);
        let staged = staged_stride_of(wide, passes) * height;
        let across = across_stride_of(wide, passes) * height;
        fitting = fitting && tile_height_of(wide, passes) > 0 && staged + across <= SHARED_VALUES;
        passes += 1;
    }

    fitting
}

const _: () = assert!(fits(true) && fits(false));

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct BlurStagedPush {
    width: u32,
    height: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct CopyPush {
    samples: u32,
    row_stride: u32,
}

/// Blurs `input` into `output` `passes` times in one launch.
fn launch_staged(
    client: &GpuClient,
    input: DevicePlane<'_>,
    output: DevicePlane<'_>,
    kind: BlurKind,
    passes: u32,
) -> Result<(), GpuError> {
    let width = output.width();
    let height = output.height();
    let bytes = size_of::<u32>();
    assert_plane_sized(&input, width, height, bytes, "mask blur input");
    assert_plane_sized(&output, width, height, bytes, "mask blur output");
    assert!(
        are_distinct(&[input.range(), output.range()]),
        "the mask blur input and output must be separate planes"
    );
    assert!(
        output.samples() <= i32::MAX as usize,
        "the mask blur takes at most i32::MAX samples"
    );

    let wide = kind == BlurKind::R6;
    let tile_height = tile_height_of(wide, passes);
    let groups = capped_tile_workgroups(width, height, TILE_WIDTH, tile_height);
    let kernel = match (kind, passes) {
        (BlurKind::R6, 1) => &shader::BLUR_STAGED_R6_1,
        (BlurKind::R2, 1) => &shader::BLUR_STAGED_R2_1,
        (BlurKind::R2, 2) => &shader::BLUR_STAGED_R2_2,
        _ => unreachable!("unsupported mask blur pass count {passes} for {kind:?}"),
    };
    let push = BlurStagedPush { width, height };
    let bindings = [input.range(), output.range()];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}

/// Blurs `mask` `passes` times with `kind`, passing between `mask` and `scratch`, and hands back the plane
/// holding the result.
///
/// Both planes hold u32 values and are one size. Every pass gives the same result as [blur_mask].
///
/// # Panics
///
/// Panics when the planes differ in size, share a buffer, or hold more than `i32::MAX` samples.
pub fn blur_mask_passes<'a>(
    client: &GpuClient,
    mask: DevicePlane<'a>,
    scratch: DevicePlane<'a>,
    kind: BlurKind,
    passes: u32,
) -> Result<DevicePlane<'a>, GpuError> {
    let most = passes_per_launch(kind == BlurKind::R6);
    let mut source = mask;
    let mut target = scratch;
    let mut remaining = passes;

    while remaining > 0 {
        let chunk = remaining.min(most);
        launch_staged(client, source, target, kind, chunk)?;

        remaining -= chunk;
        std::mem::swap(&mut source, &mut target);
    }

    Ok(source)
}

/// Blurs `mask` once with `kind`, passing through `scratch`.
///
/// Both planes hold u32 values and are one size. The pass lands in `scratch` and is copied back into `mask`.
pub fn blur_mask(
    client: &GpuClient,
    mask: DevicePlane<'_>,
    scratch: DevicePlane<'_>,
    kind: BlurKind,
) -> Result<(), GpuError> {
    let blurred = blur_mask_passes(client, mask, scratch, kind, 1)?;

    let samples = mask.samples();
    let kernel = &shader::COPY_U32;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = CopyPush {
        samples: samples as u32,
        row_stride,
    };
    let bindings = [blurred.range(), mask.range()];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}
