use av_toolbox_gpu::{BufferRange, GpuBuffer, GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use crate::depth::Element;
use crate::dispatch::{launch_2d, launch_groups, row_stride_1d};
use crate::shaders::resize as shader;
use crate::values::FloatCodes;
use crate::{DevicePlane, assert_plane, assert_plane_sized};

/// How much an input sample weighs by its distance from where an output sample lands.
#[derive(Debug, Copy, Clone, PartialEq)]
pub enum Kernel {
    /// The nearest input sample only.
    Point,
    Bilinear,
    /// The Mitchell-Netravali cubics, where `b` blurs and `c` sharpens.
    Bicubic {
        b: f32,
        c: f32,
    },
    /// A sinc windowed by a wider sinc, reaching `taps` samples each side.
    Lanczos {
        taps: u32,
    },
    Spline16,
    Spline36,
    Spline64,
    /// Every input sample within half a sample weighs the same, so a downscale averages the samples it
    /// covers.
    Box,
}

impl Kernel {
    /// The weight of an input sample `distance` input samples from the output sample.
    pub fn weight(&self, distance: f32) -> f32 {
        if let Self::Point | Self::Box = self {
            return point(distance);
        }

        let x = distance.abs();
        if x >= self.support() {
            return 0.0;
        }

        match self {
            Self::Point | Self::Box => point(distance),
            Self::Bilinear => 1.0 - x,
            Self::Bicubic { b, c } => bicubic(x, *b, *c),
            Self::Lanczos { taps } => lanczos(x, *taps as f32),
            Self::Spline16 => spline16(x),
            Self::Spline36 => spline36(x),
            Self::Spline64 => spline64(x),
        }
    }

    /// How far this kernel reaches either side, in input samples, before a downscale widens it.
    pub fn support(&self) -> f32 {
        match self {
            Self::Point | Self::Box => 0.5,
            Self::Bilinear => 1.0,
            Self::Bicubic { .. } | Self::Spline16 => 2.0,
            Self::Lanczos { taps } => *taps as f32,
            Self::Spline36 => 3.0,
            Self::Spline64 => 4.0,
        }
    }

    /// Whether a downscale widens this kernel so it averages every input sample it covers.
    ///
    /// Point never widens, so it always picks exactly one sample.
    pub fn widens(&self) -> bool {
        !matches!(self, Self::Point)
    }
}

fn point(distance: f32) -> f32 {
    if (-0.5..0.5).contains(&distance) { 1.0 } else { 0.0 }
}

fn bicubic(x: f32, b: f32, c: f32) -> f32 {
    if x < 1.0 {
        let cubic = (12.0 - 9.0 * b - 6.0 * c) * x * x * x;
        let square = (-18.0 + 12.0 * b + 6.0 * c) * x * x;
        let constant = 6.0 - 2.0 * b;

        return (cubic + square + constant) / 6.0;
    }

    let cubic = (-b - 6.0 * c) * x * x * x;
    let square = (6.0 * b + 30.0 * c) * x * x;
    let linear = (-12.0 * b - 48.0 * c) * x;
    let constant = 8.0 * b + 24.0 * c;

    (cubic + square + linear + constant) / 6.0
}

fn sinc(x: f32) -> f32 {
    if x == 0.0 {
        return 1.0;
    }

    let angle = std::f32::consts::PI * x;

    angle.sin() / angle
}

fn lanczos(x: f32, taps: f32) -> f32 {
    let centre = sinc(x);
    let window = sinc(x / taps);

    centre * window
}

fn spline16(x: f32) -> f32 {
    if x < 1.0 {
        return ((x - 9.0 / 5.0) * x - 1.0 / 5.0) * x + 1.0;
    }

    let t = x - 1.0;

    ((-1.0 / 3.0 * t + 4.0 / 5.0) * t - 7.0 / 15.0) * t
}

fn spline36(x: f32) -> f32 {
    if x < 1.0 {
        return ((13.0 / 11.0 * x - 453.0 / 209.0) * x - 3.0 / 209.0) * x + 1.0;
    }

    if x < 2.0 {
        let t = x - 1.0;

        return ((-6.0 / 11.0 * t + 270.0 / 209.0) * t - 156.0 / 209.0) * t;
    }

    let t = x - 2.0;

    ((1.0 / 11.0 * t - 45.0 / 209.0) * t + 26.0 / 209.0) * t
}

fn spline64(x: f32) -> f32 {
    if x < 1.0 {
        return ((49.0 / 41.0 * x - 6387.0 / 2911.0) * x - 3.0 / 2911.0) * x + 1.0;
    }

    if x < 2.0 {
        let t = x - 1.0;

        return ((-24.0 / 41.0 * t + 4032.0 / 2911.0) * t - 2328.0 / 2911.0) * t;
    }

    if x < 3.0 {
        let t = x - 2.0;

        return ((6.0 / 41.0 * t - 1008.0 / 2911.0) * t + 582.0 / 2911.0) * t;
    }

    let t = x - 3.0;

    ((-1.0 / 41.0 * t + 168.0 / 2911.0) * t - 97.0 / 2911.0) * t
}

/// Which input samples each output sample of one axis reads, and how much each weighs.
///
/// Output sample `i` reads `count` input samples from `starts[i]`, weighted by
/// `weights[i * count..(i + 1) * count]`.
#[derive(Debug, Clone, PartialEq)]
pub struct Taps {
    pub starts: Vec<i32>,
    pub weights: Vec<f32>,
    pub count: u32,
}

/// The taps of one axis, with output sample `i` at input position `scale * i + offset`.
///
/// When `scale` is above 1 a kernel that widens is stretched by it, so a downscale averages every
/// sample it covers. Each output sample's weights sum to 1.
pub fn taps(output_len: u32, scale: f32, offset: f32, kernel: &Kernel) -> Taps {
    let stretch = if kernel.widens() { scale.max(1.0) } else { 1.0 };
    let reach = kernel.support() * stretch;
    let count = (2.0 * reach).ceil() as u32 + 1;

    let mut starts = Vec::with_capacity(output_len as usize);
    let mut weights = Vec::with_capacity((output_len * count) as usize);

    for index in 0..output_len {
        let position = scale * index as f32 + offset;
        let start = (position - reach).floor() as i32;

        let raw: Vec<f32> = (0..count)
            .map(|step| {
                let distance = (start + step as i32) as f32 - position;
                kernel.weight(distance / stretch)
            })
            .collect();
        let total: f32 = raw.iter().sum();

        starts.push(start);
        weights.extend(raw.iter().map(|weight| weight / total));
    }

    Taps {
        starts,
        weights,
        count,
    }
}

/// The taps of a centred resize of one axis from `input_len` samples to `output_len`.
pub fn centred_taps(input_len: u32, output_len: u32, kernel: &Kernel) -> Taps {
    let scale = input_len as f32 / output_len as f32;
    let offset = (scale - 1.0) / 2.0;

    taps(output_len, scale, offset, kernel)
}

/// One axis's taps on the device.
#[derive(Debug)]
pub struct Weights {
    starts: GpuBuffer,
    weights: GpuBuffer,
    count: u32,
    outputs: u32,
}

pub fn upload(client: &GpuClient, taps: &Taps) -> Result<Weights, GpuError> {
    let starts = client.upload_read_only(&taps.starts)?;
    let weights = client.upload_read_only(&taps.weights)?;

    Ok(Weights {
        starts,
        weights,
        count: taps.count,
        outputs: taps.starts.len() as u32,
    })
}

impl Weights {
    /// How many output samples the table has taps for.
    pub(crate) fn outputs(&self) -> u32 {
        self.outputs
    }

    /// How many input samples each output reads.
    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    pub(crate) fn starts(&self) -> BufferRange<'_> {
        self.starts.whole()
    }

    pub(crate) fn weights(&self) -> BufferRange<'_> {
        self.weights.whole()
    }
}

/// The planes one resize reads, passes through and writes.
#[derive(Debug, Clone, Copy)]
pub struct ResizePlanes<'a> {
    pub input: DevicePlane<'a>,
    pub scratch: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
}

/// The planes one paired float resize reads, passes through and writes.
#[derive(Debug, Clone, Copy)]
pub struct ResizePairPlanes<'a> {
    pub input_a: DevicePlane<'a>,
    pub input_b: DevicePlane<'a>,
    pub scratch_a: DevicePlane<'a>,
    pub scratch_b: DevicePlane<'a>,
    pub output_a: DevicePlane<'a>,
    pub output_b: DevicePlane<'a>,
}

/// How a plane's samples are stored.
#[derive(Debug, Copy, Clone, PartialEq)]
pub enum Samples {
    U8,
    /// Samples held in `u16`, which never exceed `largest`.
    U16 {
        largest: u16,
    },
    /// Samples held in `f32`, written back without rounding or clamping.
    F32,
    /// Integer samples of `element` read as code values, written as full range `f32` samples through
    /// `codes` without rounding or clamping.
    IntegerToFloat {
        element: Element,
        codes: FloatCodes,
    },
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ResizeRows2dPush {
    in_width: u32,
    in_height: u32,
    out_width: u32,
    count: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ResizeColsIntPush {
    samples: u32,
    width: u32,
    in_height: u32,
    count: u32,
    row_stride: u32,
    largest: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ResizeColsToFloat2dPush {
    width: u32,
    in_height: u32,
    out_height: u32,
    count: u32,
    offset: f32,
    scale: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ResizeColsFloat2dPush {
    width: u32,
    in_height: u32,
    out_height: u32,
    count: u32,
}

fn element_spec(element: Element) -> u32 {
    match element {
        Element::U8 => 0,
        Element::U16 => 1,
    }
}

fn element_bytes(element: Element) -> usize {
    match element {
        Element::U8 => 1,
        Element::U16 => 2,
    }
}

fn samples_per_word(element: Element) -> usize {
    match element {
        Element::U8 => 4,
        Element::U16 => 2,
    }
}

/// Resizes a plane through one table per axis.
pub fn apply(
    client: &GpuClient,
    planes: ResizePlanes<'_>,
    across: &Weights,
    down: &Weights,
    samples: Samples,
) -> Result<(), GpuError> {
    match samples {
        Samples::U8 => {
            let largest = f32::from(u8::MAX);
            launch_int(client, planes, across, down, Element::U8, largest)
        },
        Samples::U16 { largest } => {
            let largest = f32::from(largest);
            launch_int(client, planes, across, down, Element::U16, largest)
        },
        Samples::F32 => apply_float(client, planes, across, down),
        Samples::IntegerToFloat { element, codes } => {
            launch_to_float(client, planes, across, down, element, codes)
        },
    }
}

fn launch_int(
    client: &GpuClient,
    planes: ResizePlanes<'_>,
    across: &Weights,
    down: &Weights,
    element: Element,
    largest: f32,
) -> Result<(), GpuError> {
    let out_width = planes.output.width();
    let out_height = planes.output.height();
    let bytes = element_bytes(element);
    assert_plane_sized(&planes.output, out_width, out_height, bytes, "output");
    assert_eq!(
        down.outputs(),
        out_height,
        "the down table has {} outputs, expected {out_height}",
        down.outputs()
    );

    launch_rows_int(client, planes, across, element)?;

    let in_height = planes.input.height();
    let output_samples = planes.output.samples();
    let words = output_samples.div_ceil(samples_per_word(element));
    let kernel = &shader::RESIZE_COLUMNS_INT;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(words, kernel.workgroup[0], max_workgroups);
    let push = ResizeColsIntPush {
        samples: output_samples as u32,
        width: out_width,
        in_height,
        count: down.count(),
        row_stride,
        largest,
    };
    let bindings = [
        planes.scratch.range(),
        down.starts(),
        down.weights(),
        planes.output.range(),
    ];
    let spec = [element_spec(element)];

    launch_groups(client, kernel, &spec, &push, &bindings, groups)
}

/// Resizes integer samples of `element` into full range f32 samples through `codes`.
fn launch_to_float(
    client: &GpuClient,
    planes: ResizePlanes<'_>,
    across: &Weights,
    down: &Weights,
    element: Element,
    codes: FloatCodes,
) -> Result<(), GpuError> {
    let out_width = planes.output.width();
    let out_height = planes.output.height();
    assert_plane_sized(&planes.output, out_width, out_height, size_of::<f32>(), "output");
    assert_eq!(
        down.outputs(),
        out_height,
        "the down table has {} outputs, expected {out_height}",
        down.outputs()
    );

    launch_rows_int(client, planes, across, element)?;

    let in_height = planes.input.height();
    let kernel = &shader::RESIZE_COLUMNS_TO_FLOAT;
    let push = ResizeColsToFloat2dPush {
        width: out_width,
        in_height,
        out_height,
        count: down.count(),
        offset: codes.offset,
        scale: codes.scale,
    };
    let bindings = [
        planes.scratch.range(),
        down.starts(),
        down.weights(),
        planes.output.range(),
    ];

    launch_2d(client, kernel, &[], &push, &bindings, out_width, out_height)
}

/// The row pass over integer samples of `element`, writing f32 code values into the scratch.
fn launch_rows_int(
    client: &GpuClient,
    planes: ResizePlanes<'_>,
    across: &Weights,
    element: Element,
) -> Result<(), GpuError> {
    let in_width = planes.input.width();
    let in_height = planes.input.height();
    let out_width = planes.output.width();
    let bytes = element_bytes(element);
    assert_plane_sized(&planes.input, in_width, in_height, bytes, "input");
    assert_plane(&planes.scratch, out_width, in_height, "scratch");
    assert_eq!(
        across.outputs(),
        out_width,
        "the across table has {} outputs, expected {out_width}",
        across.outputs()
    );

    let kernel = &shader::RESIZE_ROWS_INT;
    let groups = [out_width.div_ceil(32), in_height.div_ceil(32), 1];
    let push = ResizeRows2dPush {
        in_width,
        in_height,
        out_width,
        count: across.count(),
    };
    let bindings = [
        planes.input.range(),
        across.starts(),
        across.weights(),
        planes.scratch.range(),
    ];
    let spec = [element_spec(element)];

    launch_groups(client, kernel, &spec, &push, &bindings, groups)
}

/// Runs only the horizontal row resize pass on one f32 plane.
pub(crate) fn apply_rows_float(
    client: &GpuClient,
    input: DevicePlane<'_>,
    output: DevicePlane<'_>,
    across: &Weights,
) -> Result<(), GpuError> {
    let in_width = input.width();
    let in_height = input.height();
    let out_width = output.width();
    assert_plane(&input, in_width, in_height, "input");
    assert_plane(&output, out_width, in_height, "output");
    assert_eq!(
        across.outputs(),
        out_width,
        "the across table has {} outputs, expected {out_width}",
        across.outputs()
    );

    let row_kernel = &shader::RESIZE_ROWS_FLOAT;
    let row_groups = [out_width.div_ceil(32), in_height.div_ceil(32), 1];
    let row_push = ResizeRows2dPush {
        in_width,
        in_height,
        out_width,
        count: across.count(),
    };
    let row_bindings = [input.range(), across.starts(), across.weights(), output.range()];

    launch_groups(client, row_kernel, &[], &row_push, &row_bindings, row_groups)
}

/// Runs only the horizontal row resize pass on two same-sized f32 planes sharing one table.
pub(crate) fn apply_rows_float_pair(
    client: &GpuClient,
    input_a: DevicePlane<'_>,
    input_b: DevicePlane<'_>,
    output_a: DevicePlane<'_>,
    output_b: DevicePlane<'_>,
    across: &Weights,
) -> Result<(), GpuError> {
    let in_width = input_a.width();
    let in_height = input_a.height();
    let out_width = output_a.width();
    assert_plane(&input_a, in_width, in_height, "input_a");
    assert_plane(&input_b, in_width, in_height, "input_b");
    assert_plane(&output_a, out_width, in_height, "output_a");
    assert_plane(&output_b, out_width, in_height, "output_b");
    assert_eq!(
        across.outputs(),
        out_width,
        "the across table has {} outputs, expected {out_width}",
        across.outputs()
    );

    let row_kernel = &shader::RESIZE_ROWS_FLOAT_PAIR;
    let row_groups = [out_width.div_ceil(32), in_height.div_ceil(32), 1];
    let row_push = ResizeRows2dPush {
        in_width,
        in_height,
        out_width,
        count: across.count(),
    };
    let row_bindings = [
        input_a.range(),
        input_b.range(),
        across.starts(),
        across.weights(),
        output_a.range(),
        output_b.range(),
    ];

    launch_groups(client, row_kernel, &[], &row_push, &row_bindings, row_groups)
}

/// Resizes an f32 plane through one table per axis, keeping f32 throughout.
pub fn apply_float(
    client: &GpuClient,
    planes: ResizePlanes<'_>,
    across: &Weights,
    down: &Weights,
) -> Result<(), GpuError> {
    let in_height = planes.input.height();
    let out_width = planes.output.width();
    let out_height = planes.output.height();
    assert_plane(&planes.output, out_width, out_height, "output");
    assert_eq!(
        down.outputs(),
        out_height,
        "the down table has {} outputs, expected {out_height}",
        down.outputs()
    );

    apply_rows_float(client, planes.input, planes.scratch, across)?;

    let col_kernel = &shader::RESIZE_COLUMNS_FLOAT;
    let col_push = ResizeColsFloat2dPush {
        width: out_width,
        in_height,
        out_height,
        count: down.count(),
    };
    let col_bindings = [
        planes.scratch.range(),
        down.starts(),
        down.weights(),
        planes.output.range(),
    ];

    launch_2d(
        client,
        col_kernel,
        &[],
        &col_push,
        &col_bindings,
        out_width,
        out_height,
    )
}

/// Resizes two same-sized f32 planes through one shared table per axis.
pub fn apply_float_pair(
    client: &GpuClient,
    planes: ResizePairPlanes<'_>,
    across: &Weights,
    down: &Weights,
) -> Result<(), GpuError> {
    let in_height = planes.input_a.height();
    let out_width = planes.output_a.width();
    let out_height = planes.output_a.height();
    assert_plane(&planes.output_a, out_width, out_height, "output_a");
    assert_plane(&planes.output_b, out_width, out_height, "output_b");
    assert_eq!(
        down.outputs(),
        out_height,
        "the down table has {} outputs, expected {out_height}",
        down.outputs()
    );

    apply_rows_float_pair(
        client,
        planes.input_a,
        planes.input_b,
        planes.scratch_a,
        planes.scratch_b,
        across,
    )?;

    let col_kernel = &shader::RESIZE_COLUMNS_FLOAT_PAIR;
    let col_push = ResizeColsFloat2dPush {
        width: out_width,
        in_height,
        out_height,
        count: down.count(),
    };
    let col_bindings = [
        planes.scratch_a.range(),
        planes.scratch_b.range(),
        down.starts(),
        down.weights(),
        planes.output_a.range(),
        planes.output_b.range(),
    ];

    launch_2d(
        client,
        col_kernel,
        &[],
        &col_push,
        &col_bindings,
        out_width,
        out_height,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const INTERPOLATING: [Kernel; 7] = [
        Kernel::Bilinear,
        Kernel::Bicubic { b: 0.0, c: 0.5 },
        Kernel::Lanczos { taps: 2 },
        Kernel::Lanczos { taps: 3 },
        Kernel::Spline16,
        Kernel::Spline36,
        Kernel::Spline64,
    ];

    const EVERY: [Kernel; 10] = [
        Kernel::Point,
        Kernel::Bilinear,
        Kernel::Bicubic {
            b: 1.0 / 3.0,
            c: 1.0 / 3.0,
        },
        Kernel::Bicubic { b: 0.0, c: 0.5 },
        Kernel::Lanczos { taps: 3 },
        Kernel::Lanczos { taps: 4 },
        Kernel::Spline16,
        Kernel::Spline36,
        Kernel::Spline64,
        Kernel::Box,
    ];

    /// The non-zero taps of output sample `index`, as input index and weight.
    fn nonzero(table: &Taps, index: usize) -> Vec<(i32, f32)> {
        let count = table.count as usize;
        let row = &table.weights[index * count..(index + 1) * count];

        row.iter()
            .enumerate()
            .filter(|(_, weight)| **weight != 0.0)
            .map(|(step, weight)| (table.starts[index] + step as i32, *weight))
            .collect()
    }

    fn assert_near(found: f32, expected: f32) {
        assert!((found - expected).abs() < 1e-5, "{found} was not near {expected}");
    }

    #[test]
    fn interpolating_kernels_are_one_at_zero_and_zero_at_whole_distances() {
        for kernel in INTERPOLATING {
            let reach = kernel.support() as i32;

            assert_near(kernel.weight(0.0), 1.0);

            for distance in 1..=reach {
                let ahead = kernel.weight(distance as f32);
                let behind = kernel.weight(-distance as f32);

                assert_near(ahead, 0.0);
                assert_near(behind, 0.0);
            }
        }
    }

    #[test]
    fn every_kernel_is_zero_at_and_past_its_support() {
        for kernel in EVERY {
            let support = kernel.support();
            let at = kernel.weight(support);
            let past = kernel.weight(support + 0.25);
            let before = kernel.weight(-support - 0.25);

            assert_eq!(at, 0.0, "{kernel:?}");
            assert_eq!(past, 0.0, "{kernel:?}");
            assert_eq!(before, 0.0, "{kernel:?}");
        }
    }

    #[test]
    fn known_kernel_values() {
        let mitchell = Kernel::Bicubic {
            b: 1.0 / 3.0,
            c: 1.0 / 3.0,
        };
        let lanczos = Kernel::Lanczos { taps: 3 };

        assert_near(Kernel::Spline36.weight(0.5), 0.598_684);
        assert_near(lanczos.weight(0.5), 0.607_927);
        assert_near(mitchell.weight(0.0), 8.0 / 9.0);
        assert_near(mitchell.weight(1.0), 1.0 / 18.0);
    }

    #[test]
    fn point_picks_the_nearest_sample_on_a_4x_downscale() {
        let table = taps(2, 4.0, 1.5, &Kernel::Point);

        assert_eq!(nonzero(&table, 0), vec![(1, 1.0)]);
        assert_eq!(nonzero(&table, 1), vec![(5, 1.0)]);
    }

    #[test]
    fn every_kernels_weights_sum_to_one_up_and_down() {
        for kernel in EVERY {
            let upscale = taps(16, 0.5, -0.25, &kernel);
            let downscale = taps(4, 2.5, 0.75, &kernel);

            for table in [upscale, downscale] {
                for row in table.weights.chunks(table.count as usize) {
                    let total: f32 = row.iter().sum();
                    assert_near(total, 1.0);
                }
            }
        }
    }

    #[test]
    fn a_left_sited_halving_weighs_one_two_one() {
        let table = taps(4, 2.0, 0.0, &Kernel::Bilinear);

        assert_eq!(nonzero(&table, 2), vec![(3, 0.25), (4, 0.5), (5, 0.25)]);
    }

    #[test]
    fn a_centred_halving_weighs_one_three_three_one() {
        let table = taps(4, 2.0, 0.5, &Kernel::Bilinear);

        assert_eq!(
            nonzero(&table, 2),
            vec![(3, 0.125), (4, 0.375), (5, 0.375), (6, 0.125)]
        );
    }

    #[test]
    fn a_centred_box_halving_averages_each_pair() {
        let table = centred_taps(6, 3, &Kernel::Box);

        for index in 0..3 {
            let first = 2 * index as i32;
            let expected = vec![(first, 0.5), (first + 1, 0.5)];

            assert_eq!(nonzero(&table, index), expected);
        }
    }

    #[test]
    fn a_box_halving_weighs_taps_past_the_edge_at_zero() {
        let table = centred_taps(6, 3, &Kernel::Box);

        assert_eq!(table.starts[0], -1);
        assert_eq!(table.weights[0], 0.0);
    }

    #[test]
    fn a_left_aligned_box_doubling_weighs_one() {
        let table = taps(8, 0.5, 0.0, &Kernel::Box);

        for row in table.weights.chunks(table.count as usize) {
            let total: f32 = row.iter().sum();
            assert_near(total, 1.0);
        }
    }

    #[test]
    fn a_scale_of_one_copies() {
        let table = taps(5, 1.0, 0.0, &Kernel::Bilinear);

        assert_eq!(nonzero(&table, 3), vec![(3, 1.0)]);
    }

    #[test]
    fn a_doubling_interpolates_between_neighbours() {
        let table = taps(8, 0.5, 0.0, &Kernel::Bilinear);

        assert_eq!(nonzero(&table, 3), vec![(1, 0.5), (2, 0.5)]);
    }

    #[test]
    fn centred_taps_keep_a_flat_plane_flat() {
        let bicubic = Kernel::Bicubic {
            b: 1.0 / 3.0,
            c: 1.0 / 3.0,
        };
        let down = centred_taps(40, 16, &bicubic);
        let up = centred_taps(16, 40, &bicubic);
        let unchanged = same_height(3);
        let flat = vec![100.0f32; 40 * 3];

        let shrunk = crate::testing::reference_resize_float(&flat, 40, 3, &down, &unchanged);
        let grown = crate::testing::reference_resize_float(&shrunk, 16, 3, &up, &unchanged);

        assert!(grown.iter().all(|value| (value - 100.0).abs() < 1e-3));
    }

    /// Taps that keep an axis of `length` as it is.
    fn same_height(length: u32) -> Taps {
        centred_taps(length, length, &Kernel::Point)
    }
}
