#![no_std]
#![feature(f16)]
#![cfg_attr(
    all(target_arch = "spirv", feature = "coop-mat"),
    feature(asm_experimental_arch)
)]

#[cfg(feature = "ops")]
pub mod add;
#[cfg(feature = "ops")]
pub mod artcnn_ends;
#[cfg(feature = "coop-mat")]
pub mod coop_mat;
#[cfg(feature = "coop-mat")]
pub mod coop_mat_128x64;
#[cfg(feature = "coop-mat")]
pub mod coop_mat_halo;
#[cfg(feature = "coop-mat")]
pub mod coop_mat_halo_256;
#[cfg(feature = "direct")]
pub mod direct;
#[cfg(feature = "ops")]
pub mod dpir_layers;
#[cfg(feature = "gemm")]
pub mod gemm;
#[cfg(feature = "direct")]
pub mod strided;
#[cfg(feature = "ops")]
pub mod taps;
#[cfg(feature = "winograd")]
pub mod winograd;
#[cfg(feature = "coop-mat")]
pub mod winograd_coop;

#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;

/// Sample storage type shared across f32 and f16 CNN entry points.
#[cfg(any(feature = "ops", feature = "direct", feature = "gemm"))]
pub(crate) trait Sample: Copy {
    fn to_f32(self) -> f32;
    fn from_f32(value: f32) -> Self;
}

#[cfg(any(feature = "ops", feature = "direct", feature = "gemm"))]
impl Sample for f32 {
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self
    }

    #[inline(always)]
    fn from_f32(value: f32) -> Self {
        value
    }
}

#[cfg(any(feature = "ops", feature = "direct", feature = "gemm"))]
impl Sample for f16 {
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self as f32
    }

    #[inline(always)]
    fn from_f32(value: f32) -> Self {
        value as f16
    }
}

/// Bit flags for fused epilogue operations.
pub(crate) const FLAG_BIAS: u32 = 1 << 0;
pub(crate) const FLAG_SILU: u32 = 1 << 1;
pub(crate) const FLAG_RELU: u32 = 1 << 2;
pub(crate) const FLAG_RESIDUAL: u32 = 1 << 3;
pub(crate) const FLAG_SKIP: u32 = 1 << 4;

/// Applies the activation selected by `flags` to `value`.
#[inline(always)]
pub(crate) fn apply_activation(value: f32, flags: u32) -> f32 {
    let mut result = value;
    if (flags & FLAG_SILU) != 0 {
        result = result / (1.0 + (-result).exp());
    }
    if (flags & FLAG_RELU) != 0 {
        result = result.max(0.0);
    }

    result
}
