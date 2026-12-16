use av_toolbox_gpu::{GpuBuffer, GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use crate::DevicePlane;
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::shaders::core_ops;

/// The weights a YUV matrix gives red and blue in luma.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum Coefficients {
    Bt709,
    Bt601,
    Bt2020Ncl,
}

impl Coefficients {
    /// `Kr` and `Kb`. Green's weight is what is left of one.
    pub fn weights(self) -> (f64, f64) {
        match self {
            Self::Bt709 => (0.2126, 0.0722),
            Self::Bt601 => (0.299, 0.114),
            Self::Bt2020Ncl => (0.2627, 0.0593),
        }
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum Direction {
    ToRgb,
    ToYuv,
}

/// Whether integer samples use their depth's full range or the narrower video range.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum SampleRange {
    Limited,
    Full,
}

/// How a plane's samples are stored.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum MatrixSamples {
    U8,
    U16 { bits: u32 },
    F32,
}

impl MatrixSamples {
    pub(crate) fn bits(self) -> Option<u32> {
        match self {
            Self::U8 => Some(8),
            Self::U16 { bits } => Some(bits),
            Self::F32 => None,
        }
    }

    const fn as_spec(self) -> u32 {
        match self {
            Self::U8 => 0,
            Self::U16 { .. } => 1,
            Self::F32 => 2,
        }
    }
}

fn assert_supported_depth(bits: u32) {
    assert!(
        (8..=16).contains(&bits),
        "matrix samples must be 8 to 16 bits deep, not {bits}"
    );
}

/// The code value of zero and the code value span of one for a plane, as `(offset, scale)`.
///
/// Float samples are always full range, with chroma already centred on zero, so they take `(0, 1)`.
pub fn scaling(samples: MatrixSamples, range: SampleRange, chroma: bool) -> (f64, f64) {
    let Some(bits) = samples.bits() else {
        return (0.0, 1.0);
    };

    assert_supported_depth(bits);

    let step = f64::from(1u32 << (bits - 8));
    let peak = f64::from((1u32 << bits) - 1);
    let half = f64::from(1u32 << (bits - 1));

    match (range, chroma) {
        (SampleRange::Limited, false) => (16.0 * step, 219.0 * step),
        (SampleRange::Limited, true) => (128.0 * step, 224.0 * step),
        (SampleRange::Full, false) => (0.0, peak),
        (SampleRange::Full, true) => (half, peak),
    }
}

/// One conversion between 4:4:4 YUV and RGB.
///
/// The three planes read share `input_samples` and the three written share `output_samples`.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct MatrixConversion {
    pub coefficients: Coefficients,
    pub direction: Direction,
    pub input_samples: MatrixSamples,
    pub output_samples: MatrixSamples,
    pub input_range: SampleRange,
    pub output_range: SampleRange,
}

const YUV_CHROMA: [bool; 3] = [false, true, true];

const RGB_CHROMA: [bool; 3] = [false, false, false];

impl MatrixConversion {
    /// Which input planes, in channel order, are chroma.
    pub fn input_chroma(&self) -> [bool; 3] {
        match self.direction {
            Direction::ToRgb => YUV_CHROMA,
            Direction::ToYuv => RGB_CHROMA,
        }
    }

    /// Which output planes, in channel order, are chroma.
    pub fn output_chroma(&self) -> [bool; 3] {
        match self.direction {
            Direction::ToRgb => RGB_CHROMA,
            Direction::ToYuv => YUV_CHROMA,
        }
    }

    /// The conversion as one affine map from input code values to output code values.
    pub fn affine(&self) -> Affine {
        let normalised = normalised_matrix(self.coefficients, self.direction);
        let input_chroma = self.input_chroma();
        let output_chroma = self.output_chroma();

        let mut weights = [[0.0; 3]; 3];
        let mut offsets = [0.0; 3];
        for output in 0..3 {
            let (output_offset, output_scale) =
                scaling(self.output_samples, self.output_range, output_chroma[output]);
            let mut shift = 0.0;

            for input in 0..3 {
                let (input_offset, input_scale) =
                    scaling(self.input_samples, self.input_range, input_chroma[input]);
                let weight = output_scale * normalised[output][input] / input_scale;

                weights[output][input] = weight;
                shift += weight * input_offset;
            }

            offsets[output] = output_offset - shift;
        }

        Affine { weights, offsets }
    }
}

/// The matrix between normalised YUV, chroma centred on zero, and normalised RGB.
fn normalised_matrix(coefficients: Coefficients, direction: Direction) -> [[f64; 3]; 3] {
    let (red, blue) = coefficients.weights();
    let green = 1.0 - red - blue;

    match direction {
        Direction::ToRgb => [
            [1.0, 0.0, 2.0 * (1.0 - red)],
            [
                1.0,
                -2.0 * blue * (1.0 - blue) / green,
                -2.0 * red * (1.0 - red) / green,
            ],
            [1.0, 2.0 * (1.0 - blue), 0.0],
        ],
        Direction::ToYuv => [
            [red, green, blue],
            [-red / (2.0 * (1.0 - blue)), -green / (2.0 * (1.0 - blue)), 0.5],
            [0.5, -green / (2.0 * (1.0 - red)), -blue / (2.0 * (1.0 - red))],
        ],
    }
}

/// `output[k] = sum of weights[k][j] * input[j], plus offsets[k]`, on code values.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct Affine {
    pub weights: [[f64; 3]; 3],
    pub offsets: [f64; 3],
}

/// An affine map on the device, as nine weights by row and then three offsets.
#[derive(Debug)]
pub struct AffineValues {
    values: GpuBuffer,
}

pub fn upload_affine(client: &GpuClient, affine: &Affine) -> Result<AffineValues, GpuError> {
    let weights = affine.weights.iter().flatten();
    let all = weights.chain(affine.offsets.iter());
    let values: Vec<f32> = all.map(|value| *value as f32).collect();
    let buffer = client.upload_read_only(&values)?;

    Ok(AffineValues { values: buffer })
}

/// The three planes one conversion reads and the three it writes, all the same size, in channel order.
#[derive(Debug, Clone, Copy)]
pub struct MatrixPlanes<'a> {
    pub inputs: [DevicePlane<'a>; 3],
    pub outputs: [DevicePlane<'a>; 3],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct MatrixPush {
    samples: u32,
    row_stride: u32,
    largest: f32,
}

/// Converts `planes.inputs`, held as `conversion.input_samples`, into `planes.outputs`, held as
/// `conversion.output_samples`, through `values`.
///
/// Integer outputs are rounded to nearest and clamped to their depth. Float outputs are written as they
/// come, so values outside the gamut survive.
pub fn convert(
    client: &GpuClient,
    planes: MatrixPlanes<'_>,
    conversion: &MatrixConversion,
    values: &AffineValues,
) -> Result<(), GpuError> {
    let width = planes.outputs[0].width();
    let height = planes.outputs[0].height();
    let every_plane = planes.inputs.iter().chain(planes.outputs.iter());
    for plane in every_plane {
        assert!(
            plane.width() == width && plane.height() == height,
            "every plane of a matrix conversion must be {width}x{height}"
        );
    }

    if let MatrixSamples::U16 { bits } = conversion.input_samples {
        assert_supported_depth(bits);
    }

    let samples = planes.outputs[0].samples();
    let (work_items, largest) = match conversion.output_samples {
        MatrixSamples::U8 => (samples.div_ceil(4), 255.0),
        MatrixSamples::U16 { bits } => {
            assert_supported_depth(bits);
            (samples.div_ceil(2), ((1u32 << bits) - 1) as f32)
        },
        MatrixSamples::F32 => (samples, 0.0),
    };

    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) =
        row_stride_1d(work_items, core_ops::MATRIX_CONVERT.workgroup[0], max_workgroups);
    let push = MatrixPush {
        samples: samples as u32,
        row_stride,
        largest,
    };
    let spec = [
        conversion.input_samples.as_spec(),
        conversion.output_samples.as_spec(),
    ];
    let bindings = [
        planes.inputs[0].range(),
        planes.inputs[1].range(),
        planes.inputs[2].range(),
        values.values.whole(),
        planes.outputs[0].range(),
        planes.outputs[1].range(),
        planes.outputs[2].range(),
    ];

    launch_groups(client, &core_ops::MATRIX_CONVERT, &spec, &push, &bindings, groups)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn applied(affine: &Affine, input: [f64; 3]) -> [f64; 3] {
        let mut output = [0.0; 3];

        for (row, value) in output.iter_mut().enumerate() {
            let weighted: f64 = (0..3)
                .map(|column| affine.weights[row][column] * input[column])
                .sum();
            *value = weighted + affine.offsets[row];
        }

        output
    }

    fn conversion(direction: Direction, samples: MatrixSamples, range: SampleRange) -> MatrixConversion {
        let (input_range, output_range) = match direction {
            Direction::ToRgb => (range, SampleRange::Full),
            Direction::ToYuv => (SampleRange::Full, range),
        };

        MatrixConversion {
            coefficients: Coefficients::Bt709,
            direction,
            input_samples: samples,
            output_samples: samples,
            input_range,
            output_range,
        }
    }

    fn assert_close(found: [f64; 3], expected: [f64; 3]) {
        for (value, wanted) in found.iter().zip(expected) {
            assert!((value - wanted).abs() < 1e-9, "{found:?} != {expected:?}");
        }
    }

    #[test]
    fn eight_bit_limited_black_and_white_map_to_full_range() {
        let samples = MatrixSamples::U8;
        let affine = conversion(Direction::ToRgb, samples, SampleRange::Limited).affine();

        let black = applied(&affine, [16.0, 128.0, 128.0]);
        let white = applied(&affine, [235.0, 128.0, 128.0]);

        assert_close(black, [0.0; 3]);
        assert_close(white, [255.0; 3]);
    }

    #[test]
    fn a_ten_bit_affine_maps_ten_bit_black_and_white() {
        let samples = MatrixSamples::U16 { bits: 10 };
        let affine = conversion(Direction::ToRgb, samples, SampleRange::Limited).affine();

        let black = applied(&affine, [64.0, 512.0, 512.0]);
        let white = applied(&affine, [940.0, 512.0, 512.0]);

        assert_close(black, [0.0; 3]);
        assert_close(white, [1023.0; 3]);
    }

    #[test]
    fn an_eight_bit_affine_maps_limited_black_and_white_onto_float() {
        let conversion = MatrixConversion {
            output_samples: MatrixSamples::F32,
            ..conversion(Direction::ToRgb, MatrixSamples::U8, SampleRange::Limited)
        };
        let affine = conversion.affine();

        let black = applied(&affine, [16.0, 128.0, 128.0]);
        let white = applied(&affine, [235.0, 128.0, 128.0]);

        assert_close(black, [0.0; 3]);
        assert_close(white, [1.0; 3]);
    }

    #[test]
    fn to_rgb_then_to_yuv_is_the_identity_in_float() {
        let samples = MatrixSamples::F32;
        let forward = conversion(Direction::ToRgb, samples, SampleRange::Full).affine();
        let backward = conversion(Direction::ToYuv, samples, SampleRange::Full).affine();
        let input = [0.4, -0.2, 0.3];

        let rgb = applied(&forward, input);
        let back = applied(&backward, rgb);

        assert_close(back, input);
    }

    #[test]
    fn full_range_chroma_is_centred_on_half_of_its_depth() {
        let scaled = scaling(MatrixSamples::U16 { bits: 16 }, SampleRange::Full, true);

        assert_eq!(scaled, (32768.0, 65535.0));
    }
}
