use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use crate::dispatch::{launch_groups, row_stride_1d};
use crate::shaders::ivtc as shader;
use crate::{DevicePlane, assert_plane};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ClearU32Push {
    count: u32,
    row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct CombMaskPush {
    samples: u32,
    width: u32,
    height: u32,
    cthresh: i32,
    row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ChromaIntoLumaPush {
    samples: u32,
    chroma_width: u32,
    chroma_height: u32,
    luma_width: u32,
    shift_x: u32,
    shift_y: u32,
    row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct BlockCountsPush {
    units: u32,
    width: u32,
    block_x: u32,
    block_y: u32,
    blocks_across: u32,
    row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct MaxCountPush {
    count_len: u32,
    slot: u32,
    row_stride: u32,
}

pub(super) fn clear(client: &GpuClient, plane: DevicePlane<'_>) -> Result<(), GpuError> {
    let samples = plane.samples();
    let kernel = &shader::CLEAR_U32;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = ClearU32Push {
        count: samples as u32,
        row_stride,
    };
    let bindings = [plane.range()];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}

/// A plane of f32 code values and the u32 comb mask it builds, both of one size.
#[derive(Debug, Clone, Copy)]
pub struct CombPlanes<'a> {
    pub input: DevicePlane<'a>,
    pub mask: DevicePlane<'a>,
}

/// Writes 255 into `planes.mask` where `planes.input` is combed and 0 elsewhere, as VIVTC's `calcMI` does.
///
/// `cthresh` is already scaled to the input's bit depth. A negative `cthresh` marks every sample. The plane
/// must be at least 4 rows tall.
pub fn comb_mask(client: &GpuClient, planes: CombPlanes<'_>, cthresh: i32) -> Result<(), GpuError> {
    let width = planes.input.width();
    let height = planes.input.height();
    assert!(height >= 4, "the comb mask needs 4 rows, the plane has {height}");
    assert_plane(&planes.input, width, height, "input");
    assert_plane(&planes.mask, width, height, "mask");

    let samples = planes.mask.samples();
    let kernel = &shader::COMB_MASK;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = CombMaskPush {
        samples: samples as u32,
        width,
        height,
        cthresh,
        row_stride,
    };
    let bindings = [planes.input.range(), planes.mask.range()];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}

/// The U and V comb masks and the luma comb mask they mark into.
#[derive(Debug, Clone, Copy)]
pub struct ChromaMasks<'a> {
    pub u: DevicePlane<'a>,
    pub v: DevicePlane<'a>,
    pub luma: DevicePlane<'a>,
}

/// Marks 255 into `masks.luma` under every chroma sample set in U or V along with one of its 8 neighbours.
///
/// `shift_x` and `shift_y` are the chroma subsampling, so the chroma planes are the luma plane shifted down
/// by them. Chroma samples on the plane's edge are never tested, though they still count as neighbours.
pub fn chroma_into_luma(
    client: &GpuClient,
    masks: ChromaMasks<'_>,
    shift_x: u32,
    shift_y: u32,
) -> Result<(), GpuError> {
    let luma_width = masks.luma.width();
    let luma_height = masks.luma.height();
    let chroma_width = masks.u.width();
    let chroma_height = masks.u.height();
    assert!(
        chroma_width == luma_width >> shift_x && chroma_height == luma_height >> shift_y,
        "the {chroma_width}x{chroma_height} chroma masks do not subsample the \
         {luma_width}x{luma_height} luma mask",
    );
    assert_plane(&masks.u, chroma_width, chroma_height, "U mask");
    assert_plane(&masks.v, chroma_width, chroma_height, "V mask");
    assert_plane(&masks.luma, luma_width, luma_height, "luma mask");

    let samples = masks.u.samples();
    let kernel = &shader::CHROMA_INTO_LUMA;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = ChromaIntoLumaPush {
        samples: samples as u32,
        chroma_width,
        chroma_height,
        luma_width,
        shift_x,
        shift_y,
        row_stride,
    };
    let bindings = [masks.u.range(), masks.v.range(), masks.luma.range()];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}

/// The width and height of one block a mic counts.
#[derive(Debug, Clone, Copy)]
pub struct MicBlocks {
    pub x: u32,
    pub y: u32,
}

fn blocks_across(width: u32, blocks: MicBlocks) -> u32 {
    (width + blocks.x / 2) / blocks.x + 1
}

/// How many `u32` counts one mic of a `width` by `height` mask needs.
///
/// The counts hold four offset grids of blocks, interleaved.
pub fn mic_count_len(width: u32, height: u32, blocks: MicBlocks) -> usize {
    let across = blocks_across(width, blocks) as usize;
    let down = (height + blocks.y / 2) / blocks.y + 1;

    across * down as usize * 4
}

/// The luma comb mask, the counts one mic works in and the results it writes into.
///
/// `counts` holds [mic_count_len] `u32` values and `results` one `u32` per slot.
#[derive(Debug, Clone, Copy)]
pub struct MicPlanes<'a> {
    pub mask: DevicePlane<'a>,
    pub counts: DevicePlane<'a>,
    pub results: DevicePlane<'a>,
}

/// Zeroes every slot of `results`.
pub fn clear_mics(client: &GpuClient, results: DevicePlane<'_>) -> Result<(), GpuError> {
    clear(client, results)
}

/// Raises `results[slot]` to the mic of `planes.mask`, as VIVTC's `calcMI` counts it.
///
/// The mic is the highest count of samples in any block of four offset grids whose mask is set on their own
/// row and the rows above and below. Each side of a block must be a power of 2. `results[slot]` must be
/// cleared first, with [clear_mics].
pub fn mic(client: &GpuClient, planes: MicPlanes<'_>, blocks: MicBlocks, slot: u32) -> Result<(), GpuError> {
    let width = planes.mask.width();
    let height = planes.mask.height();
    assert!(height >= 3, "a mic needs 3 rows, the mask has {height}");
    assert!(
        blocks.x.is_power_of_two() && blocks.y.is_power_of_two(),
        "a mic counts as calcMI does only with power of 2 blocks, not {} by {}",
        blocks.x,
        blocks.y,
    );
    assert_plane(&planes.mask, width, height, "mask");

    let count_len = mic_count_len(width, height, blocks);
    assert!(
        planes.counts.samples() == count_len,
        "the counts hold {} values, expected {count_len}",
        planes.counts.samples(),
    );
    assert!(
        (slot as usize) < planes.results.samples(),
        "the results hold {} slots, not slot {slot}",
        planes.results.samples(),
    );

    clear(client, planes.counts)?;

    let max_workgroups = client.properties().max_workgroups;
    let units = width as usize * (height as usize - 2);
    let counts_kernel = &shader::BLOCK_COUNTS;
    let (counts_groups, counts_stride) = row_stride_1d(units, counts_kernel.workgroup[0], max_workgroups);
    let counts_push = BlockCountsPush {
        units: units as u32,
        width,
        block_x: blocks.x,
        block_y: blocks.y,
        blocks_across: blocks_across(width, blocks),
        row_stride: counts_stride,
    };
    let counts_bindings = [planes.mask.range(), planes.counts.range()];
    launch_groups(
        client,
        counts_kernel,
        &[],
        &counts_push,
        &counts_bindings,
        counts_groups,
    )?;

    let max_kernel = &shader::MAX_COUNT;
    let (max_groups, max_stride) = row_stride_1d(count_len, max_kernel.workgroup[0], max_workgroups);
    let max_push = MaxCountPush {
        count_len: count_len as u32,
        slot,
        row_stride: max_stride,
    };
    let max_bindings = [planes.counts.range(), planes.results.range()];

    launch_groups(client, max_kernel, &[], &max_push, &max_bindings, max_groups)
}
