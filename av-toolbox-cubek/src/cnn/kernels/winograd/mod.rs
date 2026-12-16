use av_toolbox_gpu::{GpuBuffer, GpuClient};
use bytemuck::{Pod, Zeroable};
use half::f16;

use super::BodyConvolution;
use super::direct::epilogue_flags;
use crate::cnn::{CnnError, Precision};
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

/// Target upper bound per intermediate Winograd strip buffer so V and M stay L3-resident.
const TARGET_BUF_BYTES: u64 = 16 * 1024 * 1024;

/// Reusable intermediate strip buffers (`V` and `M` in f16) for 3-stage decoupled Winograd.
#[derive(Clone)]
pub(crate) struct WinogradScratch {
    #[cfg_attr(
        not(feature = "vulkan"),
        expect(dead_code, reason = "Winograd cooperative-matrix path is Vulkan-only")
    )]
    v_buf: GpuBuffer,
    #[cfg_attr(
        not(feature = "vulkan"),
        expect(dead_code, reason = "Winograd cooperative-matrix path is Vulkan-only")
    )]
    m_buf: GpuBuffer,
    capacity_bytes: u64,
}

impl WinogradScratch {
    /// Computes the strip height in tile rows and per-buffer byte size for a layer geometry.
    pub(crate) fn required_bytes(width: u32, height: u32, features: u32) -> (u32, u64) {
        let tiles_x = width.div_ceil(2);
        let tiles_y = height.div_ceil(2);
        let tile_bytes = 16 * u64::from(features.max(1)) * 2;
        let max_strip_tiles = (TARGET_BUF_BYTES / tile_bytes).max(64);
        let max_tiles_u32 = max_strip_tiles.min(u64::from(u32::MAX)) as u32;
        let strip_ty = (max_tiles_u32 / tiles_x.max(1)).clamp(1, tiles_y.max(1));
        let max_padded = (strip_ty * tiles_x).next_multiple_of(64);
        let buf_bytes = 16 * u64::from(max_padded) * u64::from(features) * 2;
        (strip_ty, buf_bytes.max(16))
    }

    /// Allocates paired `V` and `M` scratch buffers of at least `bytes` each.
    pub(crate) fn alloc(client: &GpuClient, bytes: u64) -> Result<Self, CnnError> {
        let capacity_bytes = bytes.max(16).next_multiple_of(16);
        let v_buf = client.alloc(capacity_bytes)?;
        let m_buf = client.alloc(capacity_bytes)?;

        Ok(Self {
            v_buf,
            m_buf,
            capacity_bytes,
        })
    }

    pub(crate) fn capacity_bytes(&self) -> u64 {
        self.capacity_bytes
    }
}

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

#[cfg(feature = "vulkan")]
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct WinogradInPush {
    width: u32,
    height: u32,
    features_v4: u32,
    tiles_x: u32,
    ty_start: u32,
    strip_ty: u32,
    padded_tiles: u32,
}

#[cfg(feature = "vulkan")]
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct WinogradGemmPush {
    cur_tiles: u32,
    padded_tiles: u32,
    features: u32,
}

#[cfg(feature = "vulkan")]
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct WinogradOutPush {
    width: u32,
    height: u32,
    features_v4: u32,
    tiles_x: u32,
    ty_start: u32,
    strip_ty: u32,
    padded_tiles: u32,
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

/// Runs 3-stage L3-strip-tiled cooperative-matrix Winograd F(2x2, 3x3) for an f16 body convolution.
pub(super) fn run_winograd_coop(
    client: &GpuClient,
    convolution: &BodyConvolution<'_>,
    cached: Option<&WinogradScratch>,
) -> Result<(), CnnError> {
    if convolution.precision != Precision::F16
        || !convolution.winograd
        || convolution.features == 0
        || !convolution.features.is_multiple_of(16)
    {
        return Err(CnnError::Unsupported(
            "cooperative-matrix Winograd requires f16 transformed weights and features divisible by 16"
                .to_string(),
        ));
    }

    if convolution.width == 0 || convolution.height == 0 {
        return Ok(());
    }

    #[cfg(feature = "vulkan")]
    {
        let gemm_kernel = super::direct::winograd_coop_entry(client).ok_or_else(|| {
            CnnError::Unsupported("cooperative-matrix Winograd is not supported on this device".to_string())
        })?;
        let transformed = convolution.transformed.ok_or_else(|| {
            CnnError::Unsupported("Winograd requires pre-transformed f16 weights".to_string())
        })?;

        let (strip_ty, buf_bytes) =
            WinogradScratch::required_bytes(convolution.width, convolution.height, convolution.features);
        let owned_scratch = match cached {
            Some(scratch) if scratch.capacity_bytes() >= buf_bytes => None,
            _ => Some(WinogradScratch::alloc(client, buf_bytes)?),
        };
        let scratch = owned_scratch
            .as_ref()
            .or(cached)
            .expect("Winograd scratch buffer is available");

        let tiles_x = convolution.width.div_ceil(2);
        let tiles_y = convolution.height.div_ceil(2);
        let features = convolution.features;
        let features_v4 = features / 8;
        let f64_gemm_kernel = if features == 64 {
            super::direct::winograd_coop_f64_entry(client)
        } else {
            None
        };
        let flags = epilogue_flags(
            convolution.bias.is_some(),
            convolution.activation,
            convolution.residual.is_some(),
            convolution.skip.is_some(),
        );
        let dummy = client.dummy_buffer();

        let in_bindings = [convolution.input.whole(), scratch.v_buf.whole()];
        let gemm_bindings = [scratch.v_buf.whole(), transformed.whole(), scratch.m_buf.whole()];
        let out_bindings = [
            scratch.m_buf.whole(),
            convolution.bias.unwrap_or(dummy).whole(),
            convolution.residual.unwrap_or(dummy).whole(),
            convolution.skip.unwrap_or(dummy).whole(),
            convolution.output.whole(),
        ];

        let mut ty_start = 0u32;
        while ty_start < tiles_y {
            let cur_ty = strip_ty.min(tiles_y - ty_start);
            let cur_tiles = cur_ty * tiles_x;
            let padded_tiles = cur_tiles.next_multiple_of(64);

            let in_push = WinogradInPush {
                width: convolution.width,
                height: convolution.height,
                features_v4,
                tiles_x,
                ty_start,
                strip_ty: cur_ty,
                padded_tiles,
            };
            let in_groups = [tiles_x.div_ceil(4), cur_ty.div_ceil(4), features_v4.div_ceil(8)];
            launch_groups(
                client,
                &shaders::CNN_WINOGRAD_IN_VEC4_F16,
                &[],
                &in_push,
                &in_bindings,
                in_groups,
            )?;

            let gemm_push = WinogradGemmPush {
                cur_tiles,
                padded_tiles,
                features,
            };
            if let Some(f64_kernel) = f64_gemm_kernel
                && padded_tiles.is_multiple_of(64)
            {
                let gemm_groups = [padded_tiles.div_ceil(256), 1, POSITIONS];
                launch_groups(client, f64_kernel, &[], &gemm_push, &gemm_bindings, gemm_groups)?;
            } else {
                let gemm_groups = [padded_tiles / 64, features.div_ceil(64), POSITIONS];
                launch_groups(client, gemm_kernel, &[], &gemm_push, &gemm_bindings, gemm_groups)?;
            }

            let out_push = WinogradOutPush {
                width: convolution.width,
                height: convolution.height,
                features_v4,
                tiles_x,
                ty_start,
                strip_ty: cur_ty,
                padded_tiles,
                flags,
            };
            let out_groups = [tiles_x.div_ceil(32), cur_ty, features_v4.div_ceil(8)];
            launch_groups(
                client,
                &shaders::CNN_WINOGRAD_OUT_VEC4_F16,
                &[],
                &out_push,
                &out_bindings,
                out_groups,
            )?;

            ty_start += cur_ty;
        }

        Ok(())
    }

    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (client, convolution, cached);
        Err(CnnError::Unsupported(
            "cooperative-matrix Winograd requires Vulkan".to_string(),
        ))
    }
}
