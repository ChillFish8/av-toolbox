use av_toolbox_gpu::{GpuBuffer, GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use crate::DevicePlane;
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::matrix::MatrixSamples;
use crate::plane::assert_holds;
use crate::shaders::deblock as shaders;

/// The largest index of the threshold tables.
pub const MAX_INDEX: i32 = 60;

/// The step across an edge below which a line is filtered, by alpha index.
///
/// Entries up to 51 are H.264's `alpha'`, and the rest extend it for stronger deblocking.
pub const ALPHA_TABLE: [u8; 61] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 5, 6, 7, 8, 9, 10, 12, 13, 15, 17, 20, 22, 25, 28,
    32, 36, 40, 45, 50, 56, 63, 71, 80, 90, 101, 113, 127, 144, 162, 182, 203, 226, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255,
];

/// How flat each side of an edge must be for a line to be filtered, by beta index.
///
/// Entries up to 51 are H.264's `beta'`, and the rest extend it for stronger deblocking.
pub const BETA_TABLE: [u8; 61] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 6, 6, 7, 7, 8, 8, 9, 9, 10,
    10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 17, 18, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27,
];

/// How far the samples next to an edge may move, by alpha index.
///
/// Entries up to 51 are H.264's `tC0'` for a boundary strength of 2, and the rest extend it for stronger
/// deblocking.
pub const TC0_TABLE: [u8; 61] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2,
    3, 3, 3, 4, 4, 5, 5, 6, 7, 8, 8, 10, 11, 12, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 33, 35,
];

/// Frames are padded on the right and bottom to a multiple of this before deblocking.
const PAD_MULTIPLE: u32 = 8;

/// What every line of a plane is filtered against, in the plane's own code values.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct Thresholds {
    /// A line is filtered only when the step across its edge is below this.
    pub alpha: f32,
    /// A line is filtered only when the step next to its edge on each side is below this.
    pub beta: f32,
    /// The furthest the second sample from the edge may move.
    pub c0: f32,
    /// How much further the samples next to the edge may move for each flat side.
    pub c1: f32,
    /// The largest code value. Float samples are never clamped, and take 1.
    pub peak: f32,
}

/// The thresholds `quant`, `aoffset` and `boffset` give a plane of `samples`.
///
/// The alpha index is `quant + aoffset` and the beta index `quant + boffset`, each kept between 0 and 60.
/// Integer thresholds scale with the depth, and float thresholds are divided by 255.
///
/// # Panics
///
/// Panics when `samples` is a `U16` of fewer than 9 or more than 16 bits.
pub fn thresholds(quant: i32, aoffset: i32, boffset: i32, samples: MatrixSamples) -> Thresholds {
    let alpha_index = table_index(quant, aoffset);
    let beta_index = table_index(quant, boffset);
    let alpha = f32::from(ALPHA_TABLE[alpha_index]);
    let beta = f32::from(BETA_TABLE[beta_index]);
    let c0 = f32::from(TC0_TABLE[alpha_index]);

    if let MatrixSamples::U16 { bits } = samples {
        assert!(
            (9..=16).contains(&bits),
            "U16 samples hold between 9 and 16 bits, found {bits}"
        );
    }

    let Some(bits) = samples.bits() else {
        return Thresholds {
            alpha: alpha / 255.0,
            beta: beta / 255.0,
            c0: c0 / 255.0,
            c1: 1.0 / 255.0,
            peak: 1.0,
        };
    };

    let scale = (1u32 << (bits - 8)) as f32;
    let peak = ((1u32 << bits) - 1) as f32;

    Thresholds {
        alpha: alpha * scale,
        beta: beta * scale,
        c0: c0 * scale,
        c1: scale,
        peak,
    }
}

/// The largest code value `samples` hold, as [Thresholds] records it.
pub(crate) fn peak_of(samples: MatrixSamples) -> f32 {
    match samples.bits() {
        Some(bits) => ((1u64 << bits) - 1) as f32,
        None => 1.0,
    }
}

fn table_index(quant: i32, offset: i32) -> usize {
    let index = quant.saturating_add(offset);
    let clamped = index.clamp(0, MAX_INDEX);

    clamped as usize
}

/// The size a `width` by `height` frame is padded to before deblocking, each side rounded up to a
/// multiple of 8.
pub fn padded_frame(width: u32, height: u32) -> (u32, u32) {
    let padded_width = width.next_multiple_of(PAD_MULTIPLE);
    let padded_height = height.next_multiple_of(PAD_MULTIPLE);

    (padded_width, padded_height)
}

/// How many values describe one plane in the uploaded layout, its offset, width and height, then the bits of
/// its alpha, beta, c0 and c1.
const REGION_VALUES: usize = 7;

/// Where one padded plane sits in the scratch, in samples, and its padded size.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
struct PlaneRegion {
    offset: u32,
    width: u32,
    height: u32,
}

impl PlaneRegion {
    fn samples(self) -> usize {
        self.width as usize * self.height as usize
    }
}

/// Regions of the `padded` sizes, back to back from the start of the scratch.
fn regions_of(padded: &[(u32, u32)]) -> Vec<PlaneRegion> {
    let mut regions = Vec::with_capacity(padded.len());
    let mut offset = 0u32;

    for (width, height) in padded {
        regions.push(PlaneRegion {
            offset,
            width: *width,
            height: *height,
        });
        offset += width * height;
    }

    regions
}

/// One plane of a layout, its padded size and what its lines are filtered against.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct LayoutPlane {
    pub width: u32,
    pub height: u32,
    pub thresholds: Thresholds,
}

/// The layout's values for `region`, filtered against `plane_thresholds`.
fn region_values(region: PlaneRegion, plane_thresholds: Thresholds) -> [u32; REGION_VALUES] {
    [
        region.offset,
        region.width,
        region.height,
        plane_thresholds.alpha.to_bits(),
        plane_thresholds.beta.to_bits(),
        plane_thresholds.c0.to_bits(),
        plane_thresholds.c1.to_bits(),
    ]
}

/// How many bytes the scratch keeps for each sample, whatever the plane's sample type.
const WORD_BYTES: usize = size_of::<u32>();

/// Where every padded plane of a frame sits in one scratch buffer, back to back, and what each one's lines
/// are filtered against, kept on the host and the device.
///
/// The scratch keeps each sample as an atomic 32-bit word, the integer value or the float's bits.
#[derive(Debug)]
pub struct DeblockLayout {
    regions: Vec<PlaneRegion>,
    thresholds: Vec<Thresholds>,
    values: GpuBuffer,
}

impl DeblockLayout {
    /// How many samples the scratch holds, every padded plane together.
    pub fn samples(&self) -> usize {
        self.regions.iter().map(|region| region.samples()).sum()
    }

    /// How many bytes the scratch needs, one 32-bit word to a sample.
    pub fn bytes(&self) -> usize {
        self.samples() * WORD_BYTES
    }
}

/// Lays `planes` out back to back in one scratch, and uploads where each one sits and what it is filtered
/// against.
///
/// Every padded side must be a whole number of 4 sample blocks. Two planes may hold the same input.
pub fn upload_layout(client: &GpuClient, planes: &[LayoutPlane]) -> Result<DeblockLayout, GpuError> {
    assert!(!planes.is_empty(), "a deblocking layout needs at least one plane");

    for plane in planes {
        let width = plane.width;
        let height = plane.height;
        let whole_blocks = width > 0 && height > 0 && width % 4 == 0 && height % 4 == 0;

        assert!(
            whole_blocks,
            "a padded plane must be whole 4 by 4 blocks, not {width}x{height}"
        );
    }

    let padded: Vec<(u32, u32)> = planes.iter().map(|plane| (plane.width, plane.height)).collect();
    let regions = regions_of(&padded);
    let thresholds: Vec<Thresholds> = planes.iter().map(|plane| plane.thresholds).collect();
    let flattened: Vec<u32> = regions
        .iter()
        .zip(&thresholds)
        .flat_map(|(region, plane_thresholds)| region_values(*region, *plane_thresholds))
        .collect();
    let values = client.upload_read_only(&flattened)?;

    Ok(DeblockLayout {
        regions,
        thresholds,
        values,
    })
}

/// The planes one deblock reads and the planes it writes, in the order of the layout's regions.
#[derive(Debug, Clone, Copy)]
pub struct DeblockPlanes<'a> {
    pub inputs: &'a [DevicePlane<'a>],
    pub outputs: &'a [DevicePlane<'a>],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct H264PadPush {
    padded_samples: u32,
    row_stride: u32,
    input_width: u32,
    input_height: u32,
    offset: u32,
    padded_width: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct H264WavefrontPush {
    peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct H264CropPush {
    output_samples: u32,
    row_stride: u32,
    offset: u32,
    padded_width: u32,
    output_width: u32,
}

const fn sample_kind_spec(samples: MatrixSamples) -> u32 {
    match samples {
        MatrixSamples::U8 => 0,
        MatrixSamples::U16 { .. } => 1,
        MatrixSamples::F32 => 2,
    }
}

fn mismatched_planes(count: usize, inputs: usize, outputs: usize) -> String {
    format!("a deblock of {count} planes was given {inputs} inputs and {outputs} outputs")
}

/// Asserts there is one input and one output per region, each pair one size, inside its region and not empty.
fn assert_fits(planes: DeblockPlanes<'_>, layout: &DeblockLayout) {
    let count = layout.regions.len();
    let inputs = planes.inputs.len();
    let outputs = planes.outputs.len();
    assert!(
        inputs == count && outputs == count,
        "{}",
        mismatched_planes(count, inputs, outputs)
    );

    let paired = planes.inputs.iter().zip(planes.outputs).zip(&layout.regions);
    for ((input, output), region) in paired {
        let width = input.width();
        let height = input.height();

        assert!(width > 0 && height > 0, "a deblocked plane must not be empty");
        assert!(
            output.width() == width && output.height() == height,
            "a deblocked plane must be {width}x{height} like its input, not {}x{}",
            output.width(),
            output.height(),
        );
        assert!(
            width <= region.width && height <= region.height,
            "a {width}x{height} plane does not fit its {}x{} region",
            region.width,
            region.height,
        );
    }
}

/// Deblocks every plane of `planes` into its output with H.264's in-loop filter, in one wavefront launch.
///
/// Each input is padded with its mirror into its region of `scratch`, filtered there against its region's
/// thresholds, and cropped into its output.
///
/// # Panics
///
/// Panics when any plane's thresholds were not made for `samples` by the `thresholds` function.
pub fn deblock(
    client: &GpuClient,
    planes: DeblockPlanes<'_>,
    scratch: &GpuBuffer,
    layout: &DeblockLayout,
    samples: MatrixSamples,
) -> Result<(), GpuError> {
    assert_fits(planes, layout);

    let peak = peak_of(samples);
    for plane_thresholds in &layout.thresholds {
        assert!(
            plane_thresholds.peak == peak,
            "thresholds peak at {} but {samples:?} samples peak at {peak}",
            plane_thresholds.peak
        );
    }

    let bytes = layout.bytes();
    assert_holds(scratch.whole(), bytes, "deblocking scratch");

    let sample_kind = sample_kind_spec(samples);
    let is_float = u32::from(samples == MatrixSamples::F32);

    let inputs = planes.inputs.iter().zip(&layout.regions);
    for (input, region) in inputs {
        launch_pad(client, *input, scratch, *region, sample_kind)?;
    }

    launch_wavefront(client, scratch, layout, peak, is_float)?;

    let outputs = planes.outputs.iter().zip(&layout.regions);
    for (output, region) in outputs {
        launch_crop(client, scratch, *region, *output, sample_kind)?;
    }

    Ok(())
}

fn launch_pad(
    client: &GpuClient,
    input: DevicePlane<'_>,
    scratch: &GpuBuffer,
    region: PlaneRegion,
    sample_kind: u32,
) -> Result<(), GpuError> {
    let padded_samples = region.samples();
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(padded_samples, shaders::H264_PAD.workgroup[0], max_workgroups);
    let push = H264PadPush {
        padded_samples: padded_samples as u32,
        row_stride,
        input_width: input.width(),
        input_height: input.height(),
        offset: region.offset,
        padded_width: region.width,
    };
    let spec = [sample_kind];
    let bindings = [input.range(), scratch.whole()];

    launch_groups(client, &shaders::H264_PAD, &spec, &push, &bindings, groups)
}

fn launch_wavefront(
    client: &GpuClient,
    scratch: &GpuBuffer,
    layout: &DeblockLayout,
    peak: f32,
    is_float: u32,
) -> Result<(), GpuError> {
    let planes = layout.regions.len() as u32;
    let groups = [planes, 1, 1];
    let push = H264WavefrontPush { peak };
    let spec = [is_float];
    let bindings = [scratch.whole(), layout.values.whole()];

    launch_groups(client, &shaders::H264_WAVEFRONT, &spec, &push, &bindings, groups)
}

fn launch_crop(
    client: &GpuClient,
    scratch: &GpuBuffer,
    region: PlaneRegion,
    output: DevicePlane<'_>,
    sample_kind: u32,
) -> Result<(), GpuError> {
    let output_samples = output.samples();
    let words = match sample_kind {
        0 => output_samples.div_ceil(4),
        1 => output_samples.div_ceil(2),
        _ => output_samples,
    };
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(words, shaders::H264_CROP.workgroup[0], max_workgroups);
    let push = H264CropPush {
        output_samples: output_samples as u32,
        row_stride,
        offset: region.offset,
        padded_width: region.width,
        output_width: output.width(),
    };
    let spec = [sample_kind];
    let bindings = [scratch.whole(), output.range()];

    launch_groups(client, &shaders::H264_CROP, &spec, &push, &bindings, groups)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eight_bit(quant: i32, aoffset: i32, boffset: i32) -> Thresholds {
        thresholds(quant, aoffset, boffset, MatrixSamples::U8)
    }

    #[test]
    fn a_regions_values_hold_its_place_then_its_thresholds_bits() {
        let region = PlaneRegion {
            offset: 3456,
            width: 36,
            height: 24,
        };
        let plane_thresholds = eight_bit(30, 10, -10);

        let values = region_values(region, plane_thresholds);

        let bits = [80.0f32, 3.0, 5.0, 1.0].map(f32::to_bits);
        assert_eq!(values[..3], [3456, 36, 24]);
        assert_eq!(values[3..], bits);
    }

    #[test]
    fn the_tables_hold_h264s_values_at_known_indices() {
        let alphas = [15, 16, 25, 51, 60].map(|index| ALPHA_TABLE[index]);
        let betas = [15, 16, 25, 51, 52, 60].map(|index| BETA_TABLE[index]);
        let limits = [20, 21, 25, 51, 52, 60].map(|index| TC0_TABLE[index]);

        assert_eq!(alphas, [0, 4, 13, 255, 255]);
        assert_eq!(betas, [0, 2, 4, 18, 19, 27]);
        assert_eq!(limits, [0, 1, 1, 17, 19, 35]);
    }

    #[test]
    fn quant_25_at_eight_bits_gives_alpha_13_beta_4_and_c0_1() {
        let found = eight_bit(25, 0, 0);

        let expected = Thresholds {
            alpha: 13.0,
            beta: 4.0,
            c0: 1.0,
            c1: 1.0,
            peak: 255.0,
        };
        assert_eq!(found, expected);
    }

    #[test]
    fn ten_bit_thresholds_scale_by_four() {
        let found = thresholds(25, 0, 0, MatrixSamples::U16 { bits: 10 });

        let expected = Thresholds {
            alpha: 52.0,
            beta: 16.0,
            c0: 4.0,
            c1: 4.0,
            peak: 1023.0,
        };
        assert_eq!(found, expected);
    }

    #[test]
    #[should_panic(expected = "between 9 and 16 bits")]
    fn thresholds_reject_a_u16_depth_of_eight() {
        thresholds(25, 0, 0, MatrixSamples::U16 { bits: 8 });
    }

    #[test]
    #[should_panic(expected = "between 9 and 16 bits")]
    fn thresholds_reject_a_u16_depth_above_sixteen() {
        thresholds(25, 0, 0, MatrixSamples::U16 { bits: 17 });
    }

    #[test]
    fn peaks_follow_the_sample_kind() {
        let peaks = [
            peak_of(MatrixSamples::U8),
            peak_of(MatrixSamples::U16 { bits: 10 }),
            peak_of(MatrixSamples::F32),
        ];

        assert_eq!(peaks, [255.0, 1023.0, 1.0]);
    }

    #[test]
    fn c0_follows_the_alpha_index() {
        let found = eight_bit(30, 10, -10);

        assert_eq!((found.alpha, found.c0, found.beta), (80.0, 5.0, 3.0));
    }

    #[test]
    fn offsets_clamp_the_indices_into_the_tables() {
        let high = eight_bit(40, 30, -100);
        let extreme = eight_bit(60, i32::MAX, i32::MIN);

        assert_eq!((high.alpha, high.c0, high.beta), (255.0, 35.0, 0.0));
        assert_eq!((extreme.alpha, extreme.c0, extreme.beta), (255.0, 35.0, 0.0));
    }

    #[test]
    fn float_thresholds_are_divided_by_255() {
        let found = thresholds(51, 0, 0, MatrixSamples::F32);

        let expected = Thresholds {
            alpha: 1.0,
            beta: 18.0 / 255.0,
            c0: 17.0 / 255.0,
            c1: 1.0 / 255.0,
            peak: 1.0,
        };
        assert_eq!(found, expected);
    }

    #[test]
    fn padded_frames_round_each_side_up_to_a_multiple_of_eight() {
        assert_eq!(padded_frame(64, 48), (64, 48));
        assert_eq!(padded_frame(70, 46), (72, 48));
        assert_eq!(padded_frame(1920, 1080), (1920, 1080));
        assert_eq!(padded_frame(1, 1), (8, 8));
    }

    #[test]
    fn regions_sit_back_to_back() {
        let regions = regions_of(&[(72, 48), (36, 24), (36, 24)]);

        let offsets: Vec<u32> = regions.iter().map(|region| region.offset).collect();
        assert_eq!(offsets, vec![0, 3456, 4320]);
        assert_eq!(regions[2].samples(), 864);
    }
}
