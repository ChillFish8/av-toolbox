use av_toolbox_gpu::{GpuBuffer, GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use crate::DevicePlane;
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::plane::{assert_holds, assert_plane};
use crate::shaders::aa::{SANGNOM_CHOOSE_KERNEL, SANGNOM_SMOOTH_STRIP_KERNEL};

const DIRECTIONS: u32 = 9;
const STRIP_ROWS: u32 = 24;
const TILE_W: u32 = 112;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct SangnomSmoothStripPush {
    width: u32,
    field_height: u32,
    offset: u32,
    gap_start: u32,
    strip_rows: u32,
    max: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct SangnomChoosePush {
    samples: u32,
    row_stride: u32,
    width: u32,
    height: u32,
    offset: u32,
    aaf: f32,
    max: f32,
}

/// The planes one SangNom field pass reads and writes, with its scratch.
///
/// `input` and `output` are f32 code values of one size. `smoothed` holds `9 * (height / 2) * width`
/// f32 values, as [sangnom_scratch](crate::aa::sangnom_scratch) gives.
#[derive(Debug, Clone, Copy)]
pub struct SangnomPlanes<'a> {
    pub input: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
    pub smoothed: &'a GpuBuffer,
}

/// SangNom's direction threshold for `aa` on a plane of `bits` per sample.
///
/// It is `trunc(aa * 21 / 16 * 2^(bits - 8))`, so 48 gives 63 at 8 bits and 252 at 10 bits.
pub fn sangnom_aaf(aa: u32, bits: u32) -> f32 {
    assert!(
        (8..=16).contains(&bits),
        "SangNom takes 8 to 16 bits per sample, not {bits}"
    );
    assert!(aa <= 128, "SangNom's aa is at most 128, not {aa}");

    let scale = 1u32 << (bits - 8);
    let scaled = aa * 21 * scale;
    let threshold = scaled / 16;

    threshold as f32
}

/// The most a SangNom field pass may rebuild a sample to on a plane of `bits` per sample.
///
/// It is 255 at 8 bits and 65535 from 9 to 16 bits, so a rebuilt sample may pass the format's peak.
pub fn sangnom_max(bits: u32) -> f32 {
    assert!(
        (8..=16).contains(&bits),
        "SangNom takes 8 to 16 bits per sample, not {bits}"
    );

    if bits == 8 { 255.0 } else { 65535.0 }
}

/// The byte size of the `smoothed` scratch a `width` by `height` field pass needs.
///
/// Each direction holds one row per gap between kept lines, `height / 2` rows in all.
pub fn sangnom_scratch(width: u32, height: u32) -> usize {
    let directions = DIRECTIONS as usize;
    let field_height = height as usize / 2;
    let samples = width as usize * field_height;

    directions * samples * size_of::<f32>()
}

/// One SangNom field pass, keeping the rows of parity `offset` and rebuilding the others.
///
/// The planes hold integer code values. `aaf` is the direction threshold from
/// [sangnom_aaf](crate::aa::sangnom_aaf), and `max` the cap from [sangnom_max](crate::aa::sangnom_max),
/// so a rebuilt sample may pass the format's peak. The row with no kept row on one side copies its kept
/// neighbour. The plane's height must be even.
pub fn sangnom_field(
    client: &GpuClient,
    planes: SangnomPlanes<'_>,
    offset: u32,
    aaf: f32,
    max: f32,
) -> Result<(), GpuError> {
    let width = planes.input.width();
    let height = planes.input.height();

    assert!(offset <= 1, "a SangNom field offset is 0 or 1, not {offset}");
    assert_plane(&planes.input, width, height, "input");
    assert_plane(&planes.output, width, height, "output");
    assert!(
        width >= 1 && height >= 2 && height.is_multiple_of(2),
        "a SangNom plane needs an even height and a width, not {width}x{height}"
    );

    let smoothed_bytes = sangnom_scratch(width, height);
    let smoothed_range = planes.smoothed.whole();
    assert_holds(smoothed_range, smoothed_bytes, "smoothed scratch");

    let field_height = height / 2;
    let max_workgroups = client.properties().max_workgroups;
    let strip_groups = [width.div_ceil(TILE_W), DIRECTIONS, 1];
    let smooth_bindings = [planes.input.range(), smoothed_range];

    let mut gap_start = 1;
    while gap_start < field_height {
        let strip_rows = (field_height - gap_start).min(STRIP_ROWS);
        let push = SangnomSmoothStripPush {
            width,
            field_height,
            offset,
            gap_start,
            strip_rows,
            max,
        };
        launch_groups(
            client,
            &SANGNOM_SMOOTH_STRIP_KERNEL,
            &[],
            &push,
            &smooth_bindings,
            strip_groups,
        )?;
        gap_start += strip_rows;
    }

    let samples = planes.input.samples();
    let (choose_groups, choose_stride) =
        row_stride_1d(samples, SANGNOM_CHOOSE_KERNEL.workgroup[0], max_workgroups);
    let choose_push = SangnomChoosePush {
        samples: samples as u32,
        row_stride: choose_stride,
        width,
        height,
        offset,
        aaf,
        max,
    };
    let choose_bindings = [planes.input.range(), smoothed_range, planes.output.range()];

    launch_groups(
        client,
        &SANGNOM_CHOOSE_KERNEL,
        &[],
        &choose_push,
        &choose_bindings,
        choose_groups,
    )
}
