use av_toolbox_gpu::{GpuBuffer, GpuClient};
use bytemuck::{Pod, Zeroable};

use crate::cnn::{CnnError, Precision};
use crate::dispatch::launch_groups;
use crate::shaders::cnn as shaders;

/// Which way a strided layer resamples.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Stride {
    /// A 2x2 stride 2 convolution, halving the map and doubling its channels.
    Down,
    /// A 2x2 stride 2 transposed convolution, doubling the map and halving its channels.
    Up,
}

/// One strided 2x2 layer launch over NHWC feature maps.
#[derive(Clone, Copy)]
pub struct StridedLayer<'a> {
    pub input: &'a GpuBuffer,
    pub weights: &'a GpuBuffer,
    pub output: &'a GpuBuffer,
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    pub precision: Precision,
    pub stride: Stride,
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct StridedPush {
    width: u32,
    height: u32,
    channels: u32,
}

/// Runs a 2x2 stride-2 downsampling or transposed upsampling convolution.
pub fn run_strided(client: &GpuClient, layer: &StridedLayer<'_>) -> Result<(), CnnError> {
    let samples = u64::from(layer.width) * u64::from(layer.height);
    let channels = u64::from(layer.channels);
    let elem_bytes = layer.precision.bytes() as u64;

    match layer.stride {
        Stride::Down => {
            assert!(
                layer.width.is_multiple_of(2) && layer.height.is_multiple_of(2),
                "the maps do not split into 2x2 blocks"
            );
            let input_bytes = samples * channels * elem_bytes;
            let weight_bytes = 4 * channels * 2 * channels * elem_bytes;
            let output_bytes = (samples / 4) * 2 * channels * elem_bytes;
            assert!(
                layer.input.bytes() >= input_bytes,
                "the input is smaller than the maps"
            );
            assert!(
                layer.weights.bytes() >= weight_bytes,
                "the weights are smaller than the layer's"
            );
            assert!(
                layer.output.bytes() >= output_bytes,
                "the output is smaller than the maps"
            );
        },
        Stride::Up => {
            assert!(
                layer.channels.is_multiple_of(2),
                "an up layer reads an even number of channels"
            );
            let out_channels = channels / 2;
            let input_bytes = samples * channels * elem_bytes;
            let weight_bytes = channels * 4 * out_channels * elem_bytes;
            let output_bytes = samples * 4 * out_channels * elem_bytes;
            assert!(
                layer.input.bytes() >= input_bytes,
                "the input is smaller than the maps"
            );
            assert!(
                layer.weights.bytes() >= weight_bytes,
                "the weights are smaller than the layer's"
            );
            assert!(
                layer.output.bytes() >= output_bytes,
                "the output is smaller than the maps"
            );
        },
    }

    assert!(
        !std::ptr::eq(layer.input, layer.output),
        "the output is the input"
    );

    let kernel = match (layer.stride, layer.precision) {
        (Stride::Down, Precision::F32) => &shaders::CNN_STRIDED_DOWN_F32,
        (Stride::Down, Precision::F16) => &shaders::CNN_STRIDED_DOWN_F16,
        (Stride::Up, Precision::F32) => &shaders::CNN_STRIDED_UP_F32,
        (Stride::Up, Precision::F16) => &shaders::CNN_STRIDED_UP_F16,
    };

    let (m_total, n_total) = match layer.stride {
        Stride::Down => ((layer.width / 2) * (layer.height / 2), 2 * layer.channels),
        Stride::Up => (layer.width * layer.height, 2 * layer.channels),
    };

    let groups = [n_total.div_ceil(32), m_total.div_ceil(32), 1];
    let push = StridedPush {
        width: layer.width,
        height: layer.height,
        channels: layer.channels,
    };
    let bindings = [layer.input.whole(), layer.weights.whole(), layer.output.whole()];

    launch_groups(client, kernel, &[], &push, &bindings, groups).map_err(CnnError::from)
}
