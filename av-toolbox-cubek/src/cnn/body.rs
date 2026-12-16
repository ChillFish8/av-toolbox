use av_toolbox_gpu::{GpuBuffer, GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

#[cfg(any(test, feature = "test-support"))]
use super::kernels::epilogue_flags;
use super::kernels::{BodyConvolution, Candidate, run_candidate_with_scratch};
use super::tune::{CnnPlan, Epilogue};
use crate::cnn::{ConvLayer, PADDED_CHANNELS, PaddedLastLayer, Precision, Region};
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::shaders::cnn as shaders;

/// Why a CNN forward pass could not run.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CnnError {
    #[error("the device failed while running the network: {0}")]
    Device(String),

    #[error("autotuning failed: {0}")]
    Tune(String),

    #[error("unsupported CNN configuration: {0}")]
    Unsupported(String),
}

impl From<GpuError> for CnnError {
    fn from(error: GpuError) -> Self {
        Self::Device(error.to_string())
    }
}

/// What the epilogue applies after adding the bias.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Activation {
    None,
    Silu,
    Relu,
}

#[cfg(any(test, feature = "test-support"))]
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct EpiloguePush {
    count: u32,
    features: u32,
    flags: u32,
    row_stride: u32,
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct PaddedLastPush {
    region_width: u32,
    region_height: u32,
    in_channels: u32,
    out_channels: u32,
    scratch_channels: u32,
    count: u32,
    row_stride: u32,
}

/// Adds `layer`'s bias to the NHWC maps in `values`, then applies `activation`, then adds `residual` if
/// given.
#[cfg(any(test, feature = "test-support"))]
pub fn epilogue(
    client: &GpuClient,
    layer: &ConvLayer,
    values: &GpuBuffer,
    samples: u32,
    activation: Activation,
    residual: Option<&GpuBuffer>,
) -> Result<(), CnnError> {
    run_epilogue(client, layer, values, samples, activation, residual, None, true)
}

#[cfg(any(test, feature = "test-support"))]
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a distinct input of the epilogue dispatch"
)]
pub(crate) fn run_epilogue(
    client: &GpuClient,
    layer: &ConvLayer,
    values: &GpuBuffer,
    samples: u32,
    activation: Activation,
    residual: Option<&GpuBuffer>,
    skip: Option<&GpuBuffer>,
    add_bias: bool,
) -> Result<(), CnnError> {
    let features = layer.features;
    let units = samples as usize * features as usize;
    let bytes = (units * layer.precision.bytes()) as u64;
    let dummy = client.dummy_buffer();
    let adds_bias = add_bias && layer.bias.is_some();

    assert!(
        values.bytes() >= bytes,
        "the values are smaller than the samples' maps"
    );
    if let Some(res) = residual {
        assert!(res.bytes() >= bytes, "the residual is smaller than the values");
    }
    if let Some(sk) = skip {
        assert!(sk.bytes() >= bytes, "the skip is smaller than the values");
    }
    if let Some(bias) = layer.bias.as_ref() {
        let bias_bytes = u64::from(features) * layer.precision.bytes() as u64;
        assert!(
            bias.bytes() >= bias_bytes,
            "the bias is smaller than the features"
        );
    }

    let kernel = match layer.precision {
        Precision::F16 => &shaders::CNN_EPILOGUE_F16,
        Precision::F32 => &shaders::CNN_EPILOGUE_F32,
    };
    let (groups, row_stride) = row_stride_1d(units, kernel.workgroup[0], client.properties().max_workgroups);
    let push = EpiloguePush {
        count: u32::try_from(units).expect("epilogue count fits in u32"),
        features,
        flags: epilogue_flags(adds_bias, activation, residual.is_some(), skip.is_some()),
        row_stride,
    };
    let bindings = [
        values.whole(),
        layer.bias.as_ref().unwrap_or(dummy).whole(),
        residual.unwrap_or(dummy).whole(),
        skip.unwrap_or(dummy).whole(),
    ];

    launch_groups(client, kernel, &[], &push, &bindings, groups).map_err(CnnError::from)
}

/// Runs `layer`, a 3x3 convolution from `in_channels` to at most 16 channels, writing 16 f32 channels
/// into `scratch`.
pub fn run_padded_layer(
    client: &GpuClient,
    layer: &PaddedLastLayer,
    input: &GpuBuffer,
    region: Region,
    scratch: &GpuBuffer,
) -> Result<(), CnnError> {
    let samples = region.samples() as usize;
    let in_channels = layer.in_channels as usize;
    let elem_bytes = layer.precision.bytes() as u64;
    let input_bytes = (samples * in_channels) as u64 * elem_bytes;
    let weight_bytes = (PADDED_CHANNELS * 9 * in_channels) as u64 * elem_bytes;
    let bias_bytes = (PADDED_CHANNELS * size_of::<f32>()) as u64;
    let scratch_units = samples * PADDED_CHANNELS;
    let scratch_bytes = (scratch_units * size_of::<f32>()) as u64;

    assert!(
        input.bytes() >= input_bytes,
        "the input is smaller than the region's maps"
    );
    assert!(
        layer.weights.bytes() >= weight_bytes,
        "the padded layer's weights are smaller than expected"
    );
    assert!(
        layer.bias.bytes() >= bias_bytes,
        "the padded layer's bias is smaller than expected"
    );
    assert!(
        scratch.bytes() >= scratch_bytes,
        "the scratch is smaller than the region's padded maps"
    );

    let kernel = match layer.precision {
        Precision::F16 => &shaders::CNN_PADDED_LAST_F16,
        Precision::F32 => &shaders::CNN_PADDED_LAST_F32,
    };
    let (groups, row_stride) = row_stride_1d(
        scratch_units,
        kernel.workgroup[0],
        client.properties().max_workgroups,
    );
    let push = PaddedLastPush {
        region_width: region.width,
        region_height: region.height,
        in_channels: layer.in_channels,
        out_channels: layer.out_channels,
        scratch_channels: PADDED_CHANNELS as u32,
        count: u32::try_from(scratch_units).expect("padded last count fits in u32"),
        row_stride,
    };
    let bindings = [
        input.whole(),
        layer.weights.whole(),
        layer.bias.whole(),
        scratch.whole(),
    ];

    launch_groups(client, kernel, &[], &push, &bindings, groups).map_err(CnnError::from)
}

/// How a body layer's convolution ran.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerRun {
    /// The candidate that ran the convolution.
    pub candidate: Candidate,
}

/// What a body layer applies after its convolution and bias.
#[derive(Debug, Clone, Copy)]
pub struct Finish<'a> {
    pub activation: Activation,
    /// The maps added after the activation, laid out as the layer's output.
    pub residual: Option<&'a GpuBuffer>,
    /// The maps added after the residual, laid out as the layer's output.
    pub skip: Option<&'a GpuBuffer>,
}

/// The maps one layer reads and writes.
#[derive(Debug, Clone, Copy)]
pub struct LayerMaps<'a> {
    pub input: &'a GpuBuffer,
    pub output: &'a GpuBuffer,
}

/// Runs `layer` over the NHWC maps of `region` using the candidate resolved by `plan`.
pub fn run_layer(
    client: &GpuClient,
    plan: &CnnPlan,
    layer: &ConvLayer,
    maps: LayerMaps<'_>,
    region: Region,
    finish: Finish<'_>,
    epilogue: Epilogue,
) -> Result<LayerRun, CnnError> {
    let convolution = BodyConvolution::of_conv(layer, maps.input, maps.output, region, finish);
    let candidate = plan.choose(client, &convolution, epilogue)?;
    let scratch = if candidate == Candidate::WinogradCoop {
        Some(plan.winograd_scratch(client, &convolution)?)
    } else {
        None
    };
    run_candidate_with_scratch(client, candidate, &convolution, scratch.as_ref())?;

    Ok(LayerRun { candidate })
}
