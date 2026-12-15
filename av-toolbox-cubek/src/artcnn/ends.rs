use av_toolbox_gpu::{GpuBuffer, GpuClient};
use bytemuck::{Pod, Zeroable};

use crate::DevicePlane;
use crate::artcnn::Network;
use crate::cnn::{CnnError, PADDED_CHANNELS, Precision, Region, run_padded_layer};
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::shaders::cnn as shaders;

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct FirstLayerPush {
    plane_width: u32,
    region_x: u32,
    region_y: u32,
    region_width: u32,
    region_height: u32,
    features: u32,
    count: u32,
    row_stride: u32,
    peak: f32,
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct LastLayerPush {
    output_width: u32,
    region_x: u32,
    region_y: u32,
    region_width: u32,
    region_height: u32,
    core_x: u32,
    core_y: u32,
    core_width: u32,
    core_samples: u32,
    features: u32,
    rounded: u32,
    row_stride: u32,
    peak: f32,
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct ShufflePush {
    output_width: u32,
    region_x: u32,
    region_y: u32,
    region_width: u32,
    core_x: u32,
    core_y: u32,
    core_width: u32,
    core_samples: u32,
    channels: u32,
    rounded: u32,
    row_stride: u32,
    peak: f32,
}

/// Runs the network's first layer over `region` of `input`, divided by `peak`, into NHWC maps in `output`.
pub fn first_layer(
    client: &GpuClient,
    network: &Network,
    input: DevicePlane<'_>,
    peak: f32,
    region: Region,
    output: &GpuBuffer,
) -> Result<(), CnnError> {
    assert!(
        region.x + region.width <= input.width(),
        "the region runs past the plane's right edge"
    );
    assert!(
        region.y + region.height <= input.height(),
        "the region runs past the plane's bottom edge"
    );

    let layer = network.first_layer();
    let features = network.features();
    assert!(
        layer.in_channels == 1 && layer.out_channels == features,
        "the first layer does not map one channel to the features"
    );

    let units = (region.samples() * features) as usize;
    let output_bytes = (units * network.precision().bytes()) as u64;
    assert!(
        output.bytes() >= output_bytes,
        "the output is smaller than the region's maps"
    );

    let kernel = match network.precision() {
        Precision::F16 => &shaders::ARTCNN_FIRST_LAYER_F16,
        Precision::F32 => &shaders::ARTCNN_FIRST_LAYER_F32,
    };
    let (groups, row_stride) = row_stride_1d(units, kernel.workgroup[0], client.properties().max_workgroups);
    let push = FirstLayerPush {
        plane_width: input.width(),
        region_x: region.x,
        region_y: region.y,
        region_width: region.width,
        region_height: region.height,
        features,
        count: u32::try_from(units).expect("first layer count fits in u32"),
        row_stride,
        peak,
    };
    let bindings = [
        input.range(),
        layer.weights.whole(),
        layer.bias.whole(),
        output.whole(),
    ];

    launch_groups(client, kernel, &[], &push, &bindings, groups).map_err(CnnError::from)
}

/// Runs the network's last layer over the NHWC maps of `region` and writes `core` into the doubled `output`.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a distinct input of the last layer launch"
)]
pub fn last_layer(
    client: &GpuClient,
    network: &Network,
    input: &GpuBuffer,
    region: Region,
    core: Region,
    peak: f32,
    rounded: bool,
    output: DevicePlane<'_>,
) -> Result<(), CnnError> {
    check_core(region, core, output);
    check_last_layer(network);

    let layer = network.last_layer();
    let features = network.features();
    let core_samples = core.samples();
    let units = (core_samples * 4) as usize;
    let input_bytes = (region.samples() as usize * features as usize * network.precision().bytes()) as u64;
    assert!(
        input.bytes() >= input_bytes,
        "the input is smaller than the region's maps"
    );

    let kernel = match network.precision() {
        Precision::F16 => &shaders::ARTCNN_LAST_LAYER_F16,
        Precision::F32 => &shaders::ARTCNN_LAST_LAYER_F32,
    };
    let (groups, row_stride) = row_stride_1d(units, kernel.workgroup[0], client.properties().max_workgroups);
    let push = LastLayerPush {
        output_width: output.width(),
        region_x: region.x,
        region_y: region.y,
        region_width: region.width,
        region_height: region.height,
        core_x: core.x,
        core_y: core.y,
        core_width: core.width,
        core_samples,
        features,
        rounded: u32::from(rounded),
        row_stride,
        peak,
    };
    let bindings = [
        input.whole(),
        layer.weights.whole(),
        layer.bias.whole(),
        output.range(),
    ];

    launch_groups(client, kernel, &[], &push, &bindings, groups).map_err(CnnError::from)
}

fn check_last_layer(network: &Network) {
    let layer = network.last_layer();
    let features = network.features();
    assert!(
        layer.in_channels == features && layer.out_channels == 4,
        "the last layer does not map the features to four channels"
    );
}

fn check_core(region: Region, core: Region, output: DevicePlane<'_>) {
    assert!(region.contains(&core), "the core lies outside the region");
    assert!(
        (core.x + core.width) * 2 <= output.width(),
        "the doubled core runs past the output's right edge"
    );
    assert!(
        (core.y + core.height) * 2 <= output.height(),
        "the doubled core runs past the output's bottom edge"
    );
}

/// Runs the network's padded last layer over `region` in `input` into `scratch` (16 f32 channels).
pub fn padded_last_layer(
    client: &GpuClient,
    network: &Network,
    input: &GpuBuffer,
    region: Region,
    scratch: &GpuBuffer,
) -> Result<(), CnnError> {
    check_last_layer(network);

    let padded = network.padded_last_layer();
    run_padded_layer(client, padded, input, region, scratch)
}

/// Writes `core` of the padded last layer's maps in `scratch` into the doubled `output`.
pub fn shuffle(
    client: &GpuClient,
    scratch: &GpuBuffer,
    region: Region,
    core: Region,
    peak: f32,
    rounded: bool,
    output: DevicePlane<'_>,
) -> Result<(), CnnError> {
    check_core(region, core, output);

    let scratch_count = region.samples() as usize * PADDED_CHANNELS;
    let scratch_bytes = (scratch_count * size_of::<f32>()) as u64;
    assert!(
        scratch.bytes() >= scratch_bytes,
        "the scratch is smaller than the region's padded maps"
    );

    let core_samples = core.samples();
    let units = (core_samples * 4) as usize;
    let kernel = &shaders::ARTCNN_SHUFFLE;
    let (groups, row_stride) = row_stride_1d(units, kernel.workgroup[0], client.properties().max_workgroups);
    let push = ShufflePush {
        output_width: output.width(),
        region_x: region.x,
        region_y: region.y,
        region_width: region.width,
        core_x: core.x,
        core_y: core.y,
        core_width: core.width,
        core_samples,
        channels: PADDED_CHANNELS as u32,
        rounded: u32::from(rounded),
        row_stride,
        peak,
    };
    let bindings = [scratch.whole(), output.range()];

    launch_groups(client, kernel, &[], &push, &bindings, groups).map_err(CnnError::from)
}
