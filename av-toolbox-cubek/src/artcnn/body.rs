use av_toolbox_gpu::GpuBuffer;
#[cfg(any(test, feature = "test-support"))]
use av_toolbox_gpu::GpuClient;
#[cfg(test)]
use half::f16;

#[cfg(test)]
use crate::artcnn::Layer;
use crate::artcnn::Network;
#[cfg(any(test, feature = "test-support"))]
use crate::cnn::{self, CnnError};
use crate::cnn::{Activation, BodyConvolution, Epilogue, Finish, Region};

impl<'a> BodyConvolution<'a> {
    /// Body layer `layer` of `network` over the maps of `region`, applying `finish`.
    pub fn of_layer(
        network: &'a Network,
        layer: usize,
        input: &'a GpuBuffer,
        output: &'a GpuBuffer,
        region: Region,
        finish: Finish<'a>,
    ) -> Self {
        let conv = network.body_layer(layer);

        Self::of_conv(conv, input, output, region, finish)
    }
}

impl Epilogue {
    /// The epilogue body layer `layer` of `network` applies with `finish`.
    pub(crate) fn of_layer(network: &Network, layer: usize, finish: Finish<'_>) -> Self {
        let last_body_layer = 3 * network.blocks() as usize + 1;

        if finish.activation == Activation::Silu {
            return Self::Silu;
        }

        if layer == last_body_layer {
            return Self::Join;
        }

        Self::Residual
    }
}

/// The transformed weights of `layer`, by position, output channel and input channel, each computed in f64
/// and rounded to f16 once.
#[cfg(test)]
pub(crate) fn transform_weights(layer: &Layer) -> Vec<f16> {
    let widened: Vec<f32> = layer.weights.iter().map(|value| value.to_f32()).collect();

    cnn::transform_values(&widened, layer.out_channels, layer.in_channels)
}

/// Adds body layer `layer`'s bias to the NHWC maps in `values`, then applies `activation`, then adds
/// `residual` if given.
#[cfg(any(test, feature = "test-support"))]
pub fn epilogue(
    client: &GpuClient,
    network: &Network,
    values: &GpuBuffer,
    layer: usize,
    samples: u32,
    activation: Activation,
    residual: Option<&GpuBuffer>,
) -> Result<(), CnnError> {
    let conv = network.body_layer(layer);

    cnn::epilogue(client, conv, values, samples, activation, residual)
}
