#[cfg(any(test, feature = "test-support"))]
use av_toolbox_gpu::GpuBuffer;
use av_toolbox_gpu::GpuClient;
use bytemuck::{Pod, Zeroable};
use half::f16;

use super::BodyConvolution;
use super::direct::epilogue_flags;
use crate::cnn::CnnError;
use crate::dispatch::launch_groups;
#[cfg(any(test, feature = "test-support"))]
use crate::dispatch::row_stride_1d;
use crate::shaders::cnn as shaders;

/// Lavin and Gray's F(2x2, 3x3) kernel transform, `G`.
const KERNEL_TRANSFORM: [[f64; 3]; 4] = [
    [1.0, 0.0, 0.0],
    [0.5, 0.5, 0.5],
    [0.5, -0.5, 0.5],
    [0.0, 0.0, 1.0],
];

/// The samples on each side of the input window a 2x2 output tile is computed from.
const WINDOW: u32 = 4;

/// The positions of a transformed 4x4 window, each its own matrix product.
pub(super) const POSITIONS: u32 = WINDOW * WINDOW;

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct WinogradTransformPush {
    width: u32,
    height: u32,
    features: u32,
    tiles_x: u32,
    tiles_y: u32,
    count: u32,
    row_stride: u32,
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct WinogradConvPush {
    width: u32,
    height: u32,
    features: u32,
    tiles_x: u32,
    tiles_y: u32,
    flags: u32,
}

/// `G g Gᵀ` of one 3x3 kernel, in f64.
pub(crate) fn transform_kernel(kernel: &[[f64; 3]; 3]) -> [[f64; 4]; 4] {
    let mut transformed = [[0.0; 4]; 4];

    for (row, transformed_row) in transformed.iter_mut().enumerate() {
        for (column, value) in transformed_row.iter_mut().enumerate() {
            let mut sum = 0.0;

            for (tap_row, kernel_row) in kernel.iter().enumerate() {
                for (tap_column, weight) in kernel_row.iter().enumerate() {
                    let left = KERNEL_TRANSFORM[row][tap_row];
                    let right = KERNEL_TRANSFORM[column][tap_column];
                    sum += left * weight * right;
                }
            }

            *value = sum;
        }
    }

    transformed
}

/// The transformed weights of a 3x3 layer from `in_channels` to `out_channels`, by position, output channel
/// and input channel, each computed in f64 and rounded to f16 once.
///
/// `weights` is laid out by output channel, row, column and input channel.
pub(crate) fn transform_values(weights: &[f32], out_channels: u32, in_channels: u32) -> Vec<f16> {
    let out_channels = out_channels as usize;
    let in_channels = in_channels as usize;
    let positions = POSITIONS as usize;
    let mut transformed = vec![f16::ZERO; positions * out_channels * in_channels];

    for out_channel in 0..out_channels {
        for in_channel in 0..in_channels {
            let mut kernel = [[0.0; 3]; 3];

            for (tap_row, kernel_row) in kernel.iter_mut().enumerate() {
                for (tap_column, weight) in kernel_row.iter_mut().enumerate() {
                    let tap = (out_channel * 3 + tap_row) * 3 + tap_column;
                    *weight = f64::from(weights[tap * in_channels + in_channel]);
                }
            }

            let positioned = transform_kernel(&kernel);

            for (position, value) in positioned.iter().flatten().enumerate() {
                let index = (position * out_channels + out_channel) * in_channels + in_channel;
                transformed[index] = f16::from_f64(*value);
            }
        }
    }

    transformed
}

/// Transforms `input` (`width x height x features` in f16) into 16 Winograd positions in `output`.
#[cfg(any(test, feature = "test-support"))]
pub fn transform_input(
    client: &GpuClient,
    input: &GpuBuffer,
    width: u32,
    height: u32,
    features: u32,
    output: &GpuBuffer,
) -> Result<(), CnnError> {
    let tiles_x = width.div_ceil(2);
    let tiles_y = height.div_ceil(2);
    let num_tiles = tiles_x * tiles_y;
    let count = (num_tiles * features) as usize;
    let half_bytes = size_of::<f16>() as u64;
    let in_bytes = u64::from(width) * u64::from(height) * u64::from(features) * half_bytes;
    let out_bytes = u64::from(POSITIONS) * u64::from(num_tiles) * u64::from(features) * half_bytes;
    assert!(input.bytes() >= in_bytes, "the input is smaller than the maps");
    assert!(
        output.bytes() >= out_bytes,
        "the output is smaller than the transformed maps"
    );

    let kernel = &shaders::CNN_WINOGRAD_INPUT_TRANSFORM_F16;
    let (groups, row_stride) = row_stride_1d(count, kernel.workgroup[0], client.properties().max_workgroups);
    let push = WinogradTransformPush {
        width,
        height,
        features,
        tiles_x,
        tiles_y,
        count: u32::try_from(count).expect("winograd transform count fits in u32"),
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

/// Runs fused Winograd F(2x2, 3x3) for an f16 body convolution.
pub(super) fn run_winograd(client: &GpuClient, convolution: &BodyConvolution<'_>) -> Result<(), CnnError> {
    let transformed = convolution
        .transformed
        .ok_or_else(|| CnnError::Unsupported("Winograd requires pre-transformed f16 weights".to_string()))?;

    let tiles_x = convolution.width.div_ceil(2);
    let tiles_y = convolution.height.div_ceil(2);
    let flags = epilogue_flags(
        convolution.bias.is_some(),
        convolution.activation,
        convolution.residual.is_some(),
        convolution.skip.is_some(),
    );

    let push = WinogradConvPush {
        width: convolution.width,
        height: convolution.height,
        features: convolution.features,
        tiles_x,
        tiles_y,
        flags,
    };
    let dummy = client.dummy_buffer();
    let bindings = [
        convolution.input.whole(),
        transformed.whole(),
        convolution.bias.unwrap_or(dummy).whole(),
        convolution.residual.unwrap_or(dummy).whole(),
        convolution.skip.unwrap_or(dummy).whole(),
        convolution.output.whole(),
    ];
    let groups = [
        tiles_x.div_ceil(4),
        tiles_y.div_ceil(4),
        convolution.features.div_ceil(16),
    ];

    launch_groups(
        client,
        &shaders::CNN_WINOGRAD_FUSED_F16,
        &[],
        &push,
        &bindings,
        groups,
    )
    .map_err(CnnError::from)
}

/// Runs cooperative-matrix fused Winograd F(2x2, 3x3) for an f16 body convolution.
pub(super) fn run_winograd_coop(
    client: &GpuClient,
    convolution: &BodyConvolution<'_>,
) -> Result<(), CnnError> {
    #[cfg(feature = "vulkan")]
    {
        let kernel = super::direct::winograd_coop_entry(client).ok_or_else(|| {
            CnnError::Unsupported("cooperative-matrix Winograd is not supported on this device".to_string())
        })?;
        let transformed = convolution.transformed.ok_or_else(|| {
            CnnError::Unsupported("Winograd requires pre-transformed f16 weights".to_string())
        })?;

        let tiles_x = convolution.width.div_ceil(2);
        let tiles_y = convolution.height.div_ceil(2);
        let flags = epilogue_flags(
            convolution.bias.is_some(),
            convolution.activation,
            convolution.residual.is_some(),
            convolution.skip.is_some(),
        );

        let push = WinogradConvPush {
            width: convolution.width,
            height: convolution.height,
            features: convolution.features,
            tiles_x,
            tiles_y,
            flags,
        };
        let dummy = client.dummy_buffer();
        let bindings = [
            convolution.input.whole(),
            transformed.whole(),
            convolution.bias.unwrap_or(dummy).whole(),
            convolution.residual.unwrap_or(dummy).whole(),
            convolution.skip.unwrap_or(dummy).whole(),
            convolution.output.whole(),
        ];
        let groups = [
            tiles_x.div_ceil(4),
            tiles_y.div_ceil(4),
            convolution.features.div_ceil(64),
        ];

        launch_groups(client, kernel, &[], &push, &bindings, groups).map_err(CnnError::from)
    }

    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (client, convolution);
        Err(CnnError::Unsupported(
            "cooperative-matrix Winograd requires Vulkan".to_string(),
        ))
    }
}
