use av_toolbox_gpu::{CooperativeMatrixType, GpuBuffer, GpuClient, KernelEntry};
use bytemuck::{Pod, Zeroable};

use crate::cnn::{Activation, CnnError, Precision};
use crate::dispatch::launch_groups;
use crate::shaders::cnn as shaders;

pub(crate) const FLAG_BIAS: u32 = 1 << 0;
pub(crate) const FLAG_SILU: u32 = 1 << 1;
pub(crate) const FLAG_RELU: u32 = 1 << 2;
pub(crate) const FLAG_RESIDUAL: u32 = 1 << 3;
pub(crate) const FLAG_SKIP: u32 = 1 << 4;

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub(crate) struct ConvPush {
    pub width: u32,
    pub height: u32,
    pub features: u32,
    pub flags: u32,
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct GemmPush {
    rows: u32,
    depth: u32,
    columns: u32,
}

/// Encodes bias, activation, residual and skip presence into shader flag bits.
pub(crate) fn epilogue_flags(
    has_bias: bool,
    activation: Activation,
    has_residual: bool,
    has_skip: bool,
) -> u32 {
    let mut flags = 0u32;
    if has_bias {
        flags |= FLAG_BIAS;
    }

    match activation {
        Activation::None => {},
        Activation::Silu => flags |= FLAG_SILU,
        Activation::Relu => flags |= FLAG_RELU,
    }

    if has_residual {
        flags |= FLAG_RESIDUAL;
    }

    if has_skip {
        flags |= FLAG_SKIP;
    }

    flags
}

/// Whether `client` supports 16x16x16 f16*f16+f32->f32 cooperative matrix multiplication.
pub fn supports_coop_mat_16(client: &GpuClient) -> bool {
    #[cfg(feature = "vulkan")]
    {
        let properties = client.properties();
        let has_matrix = properties.supports_cooperative_matrix(
            16,
            16,
            16,
            CooperativeMatrixType::F16,
            CooperativeMatrixType::F16,
            CooperativeMatrixType::F32,
            CooperativeMatrixType::F32,
        );
        has_matrix && coop_mat_subgroup_width(client).is_some()
    }

    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (client, CooperativeMatrixType::F16);
        false
    }
}

/// Picks the cooperative-matrix subgroup width (`32` or `64`) supported by `client`, if any.
#[cfg(feature = "vulkan")]
pub(crate) fn coop_mat_subgroup_width(client: &GpuClient) -> Option<u32> {
    let properties = client.properties();
    if let Some(sizes) = properties.pinnable_subgroup_sizes {
        if sizes.min <= 32 && sizes.max >= 32 {
            return Some(32);
        }
        if sizes.min <= 64 && sizes.max >= 64 {
            return Some(64);
        }
        return None;
    }

    match properties.subgroup_size {
        32 => Some(32),
        64 => Some(64),
        _ => None,
    }
}

/// Selects the cooperative-matrix implicit-GEMM shader entry for `client`, if supported.
#[cfg(feature = "vulkan")]
pub(crate) fn coop_igemm_entry(client: &GpuClient) -> Option<&'static KernelEntry> {
    if !supports_coop_mat_16(client) {
        return None;
    }

    match coop_mat_subgroup_width(client) {
        Some(32) => Some(&shaders::CNN_COOP_IGEMM_W32_F16),
        Some(64) => Some(&shaders::CNN_COOP_IGEMM_W64_F16),
        _ => None,
    }
}

/// Selects the cooperative-matrix 64x64 implicit-GEMM shader entry for `client`, if supported.
#[cfg(feature = "vulkan")]
pub(crate) fn coop_igemm_64x64_entry(client: &GpuClient) -> Option<&'static KernelEntry> {
    if !supports_coop_mat_16(client) {
        return None;
    }

    match coop_mat_subgroup_width(client) {
        Some(32) => Some(&shaders::CNN_COOP_IGEMM_64X64_W32_F16),
        Some(64) => Some(&shaders::CNN_COOP_IGEMM_64X64_W64_F16),
        _ => None,
    }
}

/// Selects the cooperative-matrix 128x64 implicit-GEMM shader entry for `client`, if supported.
#[cfg(feature = "vulkan")]
pub(crate) fn coop_igemm_128x64_entry(client: &GpuClient) -> Option<&'static KernelEntry> {
    if !supports_coop_mat_16(client) {
        return None;
    }

    match coop_mat_subgroup_width(client) {
        Some(32) => Some(&shaders::CNN_COOP_IGEMM_128X64_W32_F16),
        _ => None,
    }
}

/// Selects the Halo-LDS cooperative-matrix 128x64 convolution shader entry for `client`, if supported.
#[cfg(feature = "vulkan")]
pub(crate) fn coop_halo_128x64_entry(client: &GpuClient) -> Option<&'static KernelEntry> {
    if !supports_coop_mat_16(client) {
        return None;
    }

    match coop_mat_subgroup_width(client) {
        Some(32) => Some(&shaders::CNN_COOP_HALO_128X64_W32_F16),
        _ => None,
    }
}

/// Selects the Halo-LDS cooperative-matrix 256x64 convolution shader entry for `client`, if supported.
#[cfg(feature = "vulkan")]
pub(crate) fn coop_halo_256x64_entry(client: &GpuClient) -> Option<&'static KernelEntry> {
    if !supports_coop_mat_16(client) {
        return None;
    }

    match coop_mat_subgroup_width(client) {
        Some(32) => Some(&shaders::CNN_COOP_HALO_256X64_W32_F16),
        _ => None,
    }
}

/// Selects the cooperative-matrix Winograd batched GEMM shader entry for `client`, if supported.
#[cfg(feature = "vulkan")]
pub(crate) fn winograd_coop_entry(client: &GpuClient) -> Option<&'static KernelEntry> {
    if !supports_coop_mat_16(client) {
        return None;
    }

    match coop_mat_subgroup_width(client) {
        Some(32) => Some(&shaders::CNN_WINOGRAD_GEMM_64X64_W32_F16),
        Some(64) => Some(&shaders::CNN_WINOGRAD_GEMM_64X64_W64_F16),
        _ => None,
    }
}

/// Selects the resident-weight `features == 64` Winograd GEMM shader entry for `client`, if supported.
#[cfg(feature = "vulkan")]
pub(crate) fn winograd_coop_f64_entry(client: &GpuClient) -> Option<&'static KernelEntry> {
    if !supports_coop_mat_16(client) {
        return None;
    }

    match coop_mat_subgroup_width(client) {
        Some(32) => Some(&shaders::CNN_WINOGRAD_GEMM_F64_W32_F16),
        _ => None,
    }
}

/// Selects the cooperative-matrix general GEMM shader entry for `client`, if supported.
#[cfg(feature = "vulkan")]
fn coop_gemm_entry(client: &GpuClient) -> Option<&'static KernelEntry> {
    if !supports_coop_mat_16(client) {
        return None;
    }

    match coop_mat_subgroup_width(client) {
        Some(32) => Some(&shaders::CNN_COOP_GEMM_W32_F16),
        Some(64) => Some(&shaders::CNN_COOP_GEMM_W64_F16),
        _ => None,
    }
}

/// Dispatches a 3x3 body convolution kernel (`direct`, `igemm`, or `coop-mat`).
#[expect(
    clippy::too_many_arguments,
    reason = "body convolution dispatch takes distinct buffer bindings and tile dimensions"
)]
pub(crate) fn dispatch_body_conv(
    client: &GpuClient,
    kernel: &'static KernelEntry,
    groups: [u32; 3],
    width: u32,
    height: u32,
    features: u32,
    activation: Activation,
    input: &GpuBuffer,
    weights: &GpuBuffer,
    bias: Option<&GpuBuffer>,
    residual: Option<&GpuBuffer>,
    skip: Option<&GpuBuffer>,
    output: &GpuBuffer,
) -> Result<(), CnnError> {
    dispatch_body_conv_spec(
        client,
        kernel,
        &[],
        groups,
        width,
        height,
        features,
        activation,
        input,
        weights,
        bias,
        residual,
        skip,
        output,
    )
}

/// Dispatches a 3x3 body convolution kernel with specialization constants.
#[expect(
    clippy::too_many_arguments,
    reason = "body convolution dispatch takes distinct buffer bindings and tile dimensions"
)]
pub(crate) fn dispatch_body_conv_spec(
    client: &GpuClient,
    kernel: &'static KernelEntry,
    spec: &[u32],
    groups: [u32; 3],
    width: u32,
    height: u32,
    features: u32,
    activation: Activation,
    input: &GpuBuffer,
    weights: &GpuBuffer,
    bias: Option<&GpuBuffer>,
    residual: Option<&GpuBuffer>,
    skip: Option<&GpuBuffer>,
    output: &GpuBuffer,
) -> Result<(), CnnError> {
    let flags = epilogue_flags(bias.is_some(), activation, residual.is_some(), skip.is_some());
    let push = ConvPush {
        width,
        height,
        features,
        flags,
    };

    let dummy = client.dummy_buffer();
    let bindings = [
        input.whole(),
        weights.whole(),
        bias.unwrap_or(dummy).whole(),
        residual.unwrap_or(dummy).whole(),
        skip.unwrap_or(dummy).whole(),
        output.whole(),
    ];

    launch_groups(client, kernel, spec, &push, &bindings, groups).map_err(CnnError::from)
}

/// Multiplies `lhs` (`rows x depth`) by `rhs` (`depth x columns`) into `output` (`rows x columns`).
#[expect(
    clippy::too_many_arguments,
    reason = "general matrix multiply takes distinct operand buffers and dimensions"
)]
pub fn run_gemm(
    client: &GpuClient,
    lhs: &GpuBuffer,
    rows: usize,
    depth: usize,
    rhs: &GpuBuffer,
    columns: usize,
    precision: Precision,
    output: &GpuBuffer,
) -> Result<(), CnnError> {
    let elem_bytes = precision.bytes() as u64;
    assert!(
        lhs.bytes() >= (rows * depth) as u64 * elem_bytes,
        "the left matrix is smaller than {rows}x{depth} values"
    );
    assert!(
        rhs.bytes() >= (depth * columns) as u64 * elem_bytes,
        "the right matrix is smaller than {depth}x{columns} values"
    );
    assert!(
        output.bytes() >= (rows * columns) as u64 * elem_bytes,
        "the output is smaller than {rows}x{columns} values"
    );

    if rows == 0 || depth == 0 || columns == 0 {
        return Ok(());
    }

    let push = GemmPush {
        rows: u32::try_from(rows).expect("rows fits in u32"),
        depth: u32::try_from(depth).expect("depth fits in u32"),
        columns: u32::try_from(columns).expect("columns fits in u32"),
    };
    let bindings = [lhs.whole(), rhs.whole(), output.whole()];

    #[cfg(feature = "vulkan")]
    if precision == Precision::F16
        && rows >= 16
        && depth >= 16
        && columns >= 16
        && let Some(kernel) = coop_gemm_entry(client)
    {
        let groups = [push.rows.div_ceil(16), push.columns.div_ceil(16), 1];
        return launch_groups(client, kernel, &[], &push, &bindings, groups).map_err(CnnError::from);
    }

    let kernel = match precision {
        Precision::F16 => &shaders::CNN_GEMM_F16,
        Precision::F32 => &shaders::CNN_GEMM_F32,
    };
    let groups = [push.rows.div_ceil(32), push.columns.div_ceil(32), 1];
    launch_groups(client, kernel, &[], &push, &bindings, groups).map_err(CnnError::from)
}
