use av_toolbox_gpu::{GpuBuffer, GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use crate::cnn::{
    CnnError,
    PADDED_CHANNELS,
    PaddedLastLayer,
    Precision,
    Region,
    add_in_place as cnn_add_in_place,
    run_gemm,
    run_padded_layer,
    upload_encoded,
};
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::dpir::{LayerKind, WIDTHS, WeightLayer};
use crate::shaders::cnn as shaders;
use crate::{DevicePlane, assert_plane};

/// The features the head writes.
const HEAD_FEATURES: u32 = WIDTHS[0];

/// The most image planes a frame has.
const MAX_IMAGE_CHANNELS: usize = 3;

/// The scale of the strength channel, the 8-bit code range.
const STRENGTH_SCALE: f32 = 255.0;

/// Where a padded frame's region sits, and how it maps back onto the planes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Placement {
    /// The region, in padded frame samples.
    pub region: Region,
    /// The padding before the plane's first column.
    pub left: u32,
    /// The padding before the plane's first row.
    pub top: u32,
}

/// DRUNet's first 3x3 convolution on the device, from the image and strength channels to 64 features.
pub struct HeadLayer {
    weights: GpuBuffer,
    in_channels: u32,
    precision: Precision,
}

impl HeadLayer {
    /// Uploads `layer` in `precision`'s type.
    pub fn upload(client: &GpuClient, layer: &WeightLayer, precision: Precision) -> Result<Self, GpuError> {
        let image_channels = layer.in_channels.saturating_sub(1) as usize;
        let shaped = layer.kind == LayerKind::Conv && layer.out_channels == HEAD_FEATURES;
        assert!(
            shaped && (1..=MAX_IMAGE_CHANNELS).contains(&image_channels),
            "the head is not a 3x3 convolution from the image and strength channels to 64 features"
        );

        let count = layer.kind.value_count(layer.in_channels, layer.out_channels);
        assert_eq!(
            layer.values.len(),
            count,
            "the head's values do not match its channels"
        );

        let weights = upload_encoded(client, &layer.values, precision)?;

        Ok(Self {
            weights,
            in_channels: layer.in_channels,
            precision,
        })
    }
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct HeadPush {
    plane_width: u32,
    plane_height: u32,
    region_x: u32,
    region_y: u32,
    region_width: u32,
    region_height: u32,
    left: u32,
    top: u32,
    image_channels: u32,
    features: u32,
    count: u32,
    row_stride: u32,
    peak: f32,
    strength: f32,
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct GatherScatterPush {
    width: u32,
    channels: u32,
    count: u32,
    row_stride: u32,
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct WriteOutPush {
    plane_width: u32,
    plane_height: u32,
    region_x: u32,
    region_y: u32,
    region_width: u32,
    left: u32,
    top: u32,
    core_x: u32,
    core_y: u32,
    core_width: u32,
    core_samples: u32,
    channels: u32,
    scratch_channels: u32,
    row_stride: u32,
    peak: f32,
}

fn check_planes(planes: &[DevicePlane<'_>]) -> (u32, u32) {
    assert!(
        (1..=MAX_IMAGE_CHANNELS).contains(&planes.len()),
        "a frame has between one and three image planes"
    );

    let width = planes[0].width();
    let height = planes[0].height();
    assert!(width > 0 && height > 0, "the image planes are empty");

    for plane in planes {
        assert_plane(plane, width, height, "image");
    }

    (width, height)
}

fn three_planes<'a>(planes: &[DevicePlane<'a>]) -> [DevicePlane<'a>; 3] {
    let last = planes.len() - 1;
    [planes[0], planes[1.min(last)], planes[2.min(last)]]
}

fn check_values(buffer: &GpuBuffer, values: usize, precision: Precision, name: &str) {
    let bytes = (values * precision.bytes()) as u64;
    assert!(
        buffer.bytes() >= bytes,
        "the {name} is smaller than {values} values"
    );
}

/// Runs the head over the placement's region into NHWC maps of 64 features in `output`.
pub fn head(
    client: &GpuClient,
    layer: &HeadLayer,
    planes: &[DevicePlane<'_>],
    peak: f32,
    strength: f32,
    placement: Placement,
    output: &GpuBuffer,
) -> Result<(), CnnError> {
    let (plane_width, plane_height) = check_planes(planes);
    let image_channels = planes.len() as u32;
    assert_eq!(
        layer.in_channels,
        image_channels + 1,
        "the head does not read one channel a plane and the strength"
    );

    let region = placement.region;
    let units = (region.samples() * HEAD_FEATURES) as usize;
    let weight_count = (HEAD_FEATURES * 9 * layer.in_channels) as usize;
    check_values(&layer.weights, weight_count, layer.precision, "head's weights");
    check_values(output, units, layer.precision, "output");

    let [first, second, third] = three_planes(planes);
    let kernel = match layer.precision {
        Precision::F16 => &shaders::DPIR_HEAD_F16,
        Precision::F32 => &shaders::DPIR_HEAD_F32,
    };
    let (groups, row_stride) = row_stride_1d(units, kernel.workgroup[0], client.properties().max_workgroups);
    let push = HeadPush {
        plane_width,
        plane_height,
        region_x: region.x,
        region_y: region.y,
        region_width: region.width,
        region_height: region.height,
        left: placement.left,
        top: placement.top,
        image_channels,
        features: HEAD_FEATURES,
        count: u32::try_from(units).expect("head count fits in u32"),
        row_stride,
        peak,
        strength: strength / STRENGTH_SCALE,
    };
    let bindings = [
        first.range(),
        second.range(),
        third.range(),
        layer.weights.whole(),
        output.whole(),
    ];

    launch_groups(client, kernel, &[], &push, &bindings, groups).map_err(CnnError::from)
}

/// Gathers each 2x2 block of `width` by `height` NHWC maps in `input` into one sample of `output`.
pub fn gather(
    client: &GpuClient,
    input: &GpuBuffer,
    width: u32,
    height: u32,
    channels: u32,
    precision: Precision,
    output: &GpuBuffer,
) -> Result<(), CnnError> {
    assert!(
        width.is_multiple_of(2) && height.is_multiple_of(2),
        "the maps do not split into 2x2 blocks"
    );

    let count = (width * height * channels) as usize;
    check_values(input, count, precision, "input");
    check_values(output, count, precision, "output");

    let kernel = match precision {
        Precision::F16 => &shaders::DPIR_GATHER_F16,
        Precision::F32 => &shaders::DPIR_GATHER_F32,
    };
    let (groups, row_stride) = row_stride_1d(count, kernel.workgroup[0], client.properties().max_workgroups);
    let push = GatherScatterPush {
        width,
        channels,
        count: u32::try_from(count).expect("gather count fits in u32"),
        row_stride,
    };

    launch_groups(
        client,
        kernel,
        &[],
        &push,
        &[input.whole(), output.whole()],
        groups,
    )
    .map_err(CnnError::from)
}

/// Multiplies `lhs` (`rows x depth`) by `rhs` (`depth x columns`) into `output` (`rows x columns`).
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a distinct input of the matrix product"
)]
pub fn matrix_product(
    client: &GpuClient,
    lhs: &GpuBuffer,
    rows: usize,
    depth: usize,
    rhs: &GpuBuffer,
    columns: usize,
    precision: Precision,
    output: &GpuBuffer,
) -> Result<(), CnnError> {
    run_gemm(client, lhs, rows, depth, rhs, columns, precision, output)
}

/// Scatters each sample of `width` by `height` NHWC maps in `input` into a 2x2 block of `output`.
pub fn scatter(
    client: &GpuClient,
    input: &GpuBuffer,
    width: u32,
    height: u32,
    channels: u32,
    precision: Precision,
    output: &GpuBuffer,
) -> Result<(), CnnError> {
    let count = (width * height * 4 * channels) as usize;
    check_values(input, count, precision, "input");
    check_values(output, count, precision, "output");

    let kernel = match precision {
        Precision::F16 => &shaders::DPIR_SCATTER_F16,
        Precision::F32 => &shaders::DPIR_SCATTER_F32,
    };
    let (groups, row_stride) = row_stride_1d(count, kernel.workgroup[0], client.properties().max_workgroups);
    let push = GatherScatterPush {
        width,
        channels,
        count: u32::try_from(count).expect("scatter count fits in u32"),
        row_stride,
    };

    launch_groups(
        client,
        kernel,
        &[],
        &push,
        &[input.whole(), output.whole()],
        groups,
    )
    .map_err(CnnError::from)
}

/// Adds the first `count` values of `addend` to `values` in place, summing in f32.
pub fn add_in_place(
    client: &GpuClient,
    values: &GpuBuffer,
    addend: &GpuBuffer,
    count: usize,
    precision: Precision,
) -> Result<(), CnnError> {
    cnn_add_in_place(client, values, addend, count, precision)
}

/// Writes `core` of the padded tail's maps in `scratch` into `outputs`.
pub fn write_out(
    client: &GpuClient,
    scratch: &GpuBuffer,
    placement: Placement,
    core: Region,
    channels: u32,
    peak: f32,
    outputs: &[DevicePlane<'_>],
) -> Result<(), CnnError> {
    let region = placement.region;
    assert!(region.contains(&core), "the core lies outside the region");

    let (plane_width, plane_height) = check_planes(outputs);
    assert_eq!(
        outputs.len(),
        channels as usize,
        "the outputs do not hold one plane a channel"
    );

    let scratch_count = region.samples() as usize * PADDED_CHANNELS;
    check_values(scratch, scratch_count, Precision::F32, "scratch");

    let core_samples = core.samples();
    let units = (core_samples * channels) as usize;
    let [first, second, third] = three_planes(outputs);
    let kernel = &shaders::DPIR_WRITE_OUT;
    let (groups, row_stride) = row_stride_1d(units, kernel.workgroup[0], client.properties().max_workgroups);
    let push = WriteOutPush {
        plane_width,
        plane_height,
        region_x: region.x,
        region_y: region.y,
        region_width: region.width,
        left: placement.left,
        top: placement.top,
        core_x: core.x,
        core_y: core.y,
        core_width: core.width,
        core_samples,
        channels,
        scratch_channels: PADDED_CHANNELS as u32,
        row_stride,
        peak,
    };
    let bindings = [scratch.whole(), first.range(), second.range(), third.range()];

    launch_groups(client, kernel, &[], &push, &bindings, groups).map_err(CnnError::from)
}

/// Runs `layer`, a 3x3 convolution from `in_channels` to at most 16 channels, into `scratch` (16 f32 channels).
pub fn tail(
    client: &GpuClient,
    layer: &PaddedLastLayer,
    input: &GpuBuffer,
    region: Region,
    scratch: &GpuBuffer,
) -> Result<(), CnnError> {
    run_padded_layer(client, layer, input, region, scratch)
}
