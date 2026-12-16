use av_toolbox_gpu::{GpuBuffer, GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use crate::DevicePlane;
use crate::dispatch::{launch_2d, launch_3d, launch_groups};
use crate::plane::{assert_holds, assert_plane};
use crate::shaders::aa::{
    SANGNOM_CHOOSE_BOTH_KERNEL,
    SANGNOM_CHOOSE_KERNEL,
    SANGNOM_SMOOTH_STRIP_BOTH_KERNEL,
    SANGNOM_SMOOTH_STRIP_KERNEL,
};
#[cfg(feature = "vulkan")]
use crate::shaders::aa::{
    SANGNOM_CHOOSE_BOTH_U8_KERNEL,
    SANGNOM_CHOOSE_U8_KERNEL,
    SANGNOM_SMOOTH_STRIP_BOTH_U8_KERNEL,
    SANGNOM_SMOOTH_STRIP_U8_KERNEL,
};

const DIRECTIONS: u32 = 9;
const STRIP_ROWS: u32 = 24;
const TILE_W: u32 = 112;

#[cfg(feature = "vulkan")]
fn supports_subgroup_size_64(client: &GpuClient) -> bool {
    let properties = client.properties();
    if let Some(sizes) = properties.pinnable_subgroup_sizes {
        return sizes.min <= 64 && sizes.max >= 64;
    }

    properties.subgroup_size == 64
}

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
struct SangnomSmoothStripBothPush {
    width: u32,
    field_height: u32,
    gap_start: u32,
    strip_rows: u32,
    max: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct SangnomChoosePush {
    width: u32,
    height: u32,
    offset: u32,
    aaf: f32,
    max: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct SangnomChooseBothPush {
    width: u32,
    height: u32,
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

/// The planes a paired even-and-odd SangNom pass reads and writes, with its scratch buffers.
#[derive(Debug, Clone, Copy)]
pub struct SangnomBothPlanes<'a> {
    pub input: DevicePlane<'a>,
    pub even_output: DevicePlane<'a>,
    pub odd_output: DevicePlane<'a>,
    pub even_smoothed: &'a GpuBuffer,
    pub odd_smoothed: &'a GpuBuffer,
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
    let strip_groups = [width.div_ceil(TILE_W), DIRECTIONS, 1];
    let smooth_bindings = [planes.input.range(), smoothed_range];
    let (smooth_kernel, choose_kernel) = {
        #[cfg(feature = "vulkan")]
        {
            if max <= 255.0 && supports_subgroup_size_64(client) {
                (&SANGNOM_SMOOTH_STRIP_U8_KERNEL, &SANGNOM_CHOOSE_U8_KERNEL)
            } else {
                (&SANGNOM_SMOOTH_STRIP_KERNEL, &SANGNOM_CHOOSE_KERNEL)
            }
        }

        #[cfg(not(feature = "vulkan"))]
        {
            (&SANGNOM_SMOOTH_STRIP_KERNEL, &SANGNOM_CHOOSE_KERNEL)
        }
    };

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
        launch_groups(client, smooth_kernel, &[], &push, &smooth_bindings, strip_groups)?;
        gap_start += strip_rows;
    }

    let choose_push = SangnomChoosePush {
        width,
        height,
        offset,
        aaf,
        max,
    };
    let choose_bindings = [planes.input.range(), smoothed_range, planes.output.range()];

    launch_2d(
        client,
        choose_kernel,
        &[],
        &choose_push,
        &choose_bindings,
        width,
        height,
    )
}

/// Runs both SangNom field passes together, keeping even rows into `even_output` and odd rows into `odd_output`.
pub fn sangnom_fields(
    client: &GpuClient,
    planes: SangnomBothPlanes<'_>,
    aaf: f32,
    max: f32,
) -> Result<(), GpuError> {
    let width = planes.input.width();
    let height = planes.input.height();

    assert_plane(&planes.input, width, height, "input");
    assert_plane(&planes.even_output, width, height, "even_output");
    assert_plane(&planes.odd_output, width, height, "odd_output");
    assert!(
        width >= 1 && height >= 2 && height.is_multiple_of(2),
        "a SangNom plane needs an even height and a width, not {width}x{height}"
    );

    let smoothed_bytes = sangnom_scratch(width, height);
    let even_smoothed = planes.even_smoothed.whole();
    let odd_smoothed = planes.odd_smoothed.whole();
    assert_holds(even_smoothed, smoothed_bytes, "even smoothed scratch");
    assert_holds(odd_smoothed, smoothed_bytes, "odd smoothed scratch");

    let field_height = height / 2;
    let strip_groups = [width.div_ceil(TILE_W), DIRECTIONS, 2];
    let smooth_bindings = [planes.input.range(), even_smoothed, odd_smoothed];
    let (smooth_kernel, choose_kernel) = {
        #[cfg(feature = "vulkan")]
        {
            if max <= 255.0 && supports_subgroup_size_64(client) {
                (
                    &SANGNOM_SMOOTH_STRIP_BOTH_U8_KERNEL,
                    &SANGNOM_CHOOSE_BOTH_U8_KERNEL,
                )
            } else {
                (&SANGNOM_SMOOTH_STRIP_BOTH_KERNEL, &SANGNOM_CHOOSE_BOTH_KERNEL)
            }
        }

        #[cfg(not(feature = "vulkan"))]
        {
            (&SANGNOM_SMOOTH_STRIP_BOTH_KERNEL, &SANGNOM_CHOOSE_BOTH_KERNEL)
        }
    };

    let mut gap_start = 1;
    while gap_start < field_height {
        let strip_rows = (field_height - gap_start).min(STRIP_ROWS);
        let push = SangnomSmoothStripBothPush {
            width,
            field_height,
            gap_start,
            strip_rows,
            max,
        };
        launch_groups(client, smooth_kernel, &[], &push, &smooth_bindings, strip_groups)?;
        gap_start += strip_rows;
    }

    let choose_push = SangnomChooseBothPush {
        width,
        height,
        aaf,
        max,
    };
    let choose_bindings = [
        planes.input.range(),
        even_smoothed,
        odd_smoothed,
        planes.even_output.range(),
        planes.odd_output.range(),
    ];

    launch_3d(
        client,
        choose_kernel,
        &[],
        &choose_push,
        &choose_bindings,
        width,
        height,
        2,
    )
}
