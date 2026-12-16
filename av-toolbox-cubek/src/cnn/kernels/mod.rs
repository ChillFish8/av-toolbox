mod add;
mod direct;
mod strided;
mod winograd;

#[cfg(test)]
mod tests;

use av_toolbox_gpu::tune::{ErrorBound, Families, FamilyId, Fidelity, FlatFamily, SiteCandidate};
use av_toolbox_gpu::{GpuBuffer, GpuClient, KernelEntry};

pub use self::add::add_in_place;
#[cfg(feature = "vulkan")]
pub(crate) use self::direct::{
    coop_halo_128x64_entry,
    coop_halo_256x64_entry,
    coop_igemm_64x64_entry,
    coop_igemm_128x64_entry,
    coop_igemm_entry,
    coop_mat_subgroup_width,
    winograd_coop_entry,
};
pub(crate) use self::direct::{dispatch_body_conv, dispatch_body_conv_spec, epilogue_flags};
pub use self::direct::{run_gemm, supports_coop_mat_16};
pub use self::strided::{Stride, StridedLayer, run_strided};
#[cfg(any(test, feature = "test-support"))]
pub use self::winograd::transform_input;
use self::winograd::{POSITIONS, run_winograd, run_winograd_coop};
pub(crate) use self::winograd::{WinogradScratch, transform_values};
use crate::cnn::{Activation, CnnError, ConvLayer, Finish, Precision, Region};
use crate::shaders::cnn as shaders;

/// One 3x3 body convolution over NHWC maps, with its bias and fused epilogue.
#[derive(Clone, Copy)]
pub struct BodyConvolution<'a> {
    pub input: &'a GpuBuffer,
    pub weights: &'a GpuBuffer,
    pub transformed: Option<&'a GpuBuffer>,
    pub packed_weights: Option<&'a GpuBuffer>,
    pub winograd: bool,
    pub bias: Option<&'a GpuBuffer>,
    pub residual: Option<&'a GpuBuffer>,
    pub skip: Option<&'a GpuBuffer>,
    pub activation: Activation,
    pub output: &'a GpuBuffer,
    pub width: u32,
    pub height: u32,
    pub features: u32,
    pub precision: Precision,
}

impl<'a> BodyConvolution<'a> {
    /// Builds a body convolution for `layer` over `region`, applying `finish`.
    pub fn of_conv(
        layer: &'a ConvLayer,
        input: &'a GpuBuffer,
        output: &'a GpuBuffer,
        region: Region,
        finish: Finish<'a>,
    ) -> Self {
        Self {
            input,
            weights: &layer.weights,
            transformed: layer.transformed.as_ref(),
            packed_weights: layer.packed_weights.as_ref(),
            winograd: layer.winograd,
            bias: layer.bias.as_ref(),
            residual: finish.residual,
            skip: finish.skip,
            activation: finish.activation,
            output,
            width: region.width,
            height: region.height,
            features: layer.features,
            precision: layer.precision,
        }
    }

    /// Asserts that every buffer holds what the convolution reads or writes and that output is distinct.
    pub(crate) fn check(&self) {
        let elem = self.precision.bytes() as u64;
        let features = u64::from(self.features);
        let map_bytes = u64::from(self.width) * u64::from(self.height) * features * elem;
        let weight_bytes = features * 9 * features * elem;
        let bias_bytes = features * elem;

        assert!(
            self.input.bytes() >= map_bytes,
            "the input is smaller than the maps"
        );
        assert!(
            self.output.bytes() >= map_bytes,
            "the output is smaller than the maps"
        );
        assert!(
            self.weights.bytes() >= weight_bytes,
            "the weights are smaller than the layer's"
        );

        if let Some(bias) = self.bias {
            assert!(
                bias.bytes() >= bias_bytes,
                "the bias is smaller than the features"
            );
        }

        assert!(!std::ptr::eq(self.input, self.output), "the output is the input");

        if let Some(transformed) = self.transformed {
            let half = size_of::<half::f16>() as u64;
            assert!(
                transformed.bytes() >= u64::from(POSITIONS) * features * features * half,
                "the transformed weights are smaller than the layer's"
            );
        }

        if let Some(packed) = self.packed_weights {
            let half = size_of::<half::f16>() as u64;
            let k_chunks = u64::from(self.features.div_ceil(16));
            let oc_tiles = u64::from(self.features.div_ceil(64) * 4);
            let required_packed_bytes = k_chunks * 9 * oc_tiles * 16 * 16 * half;
            assert!(
                packed.bytes() >= required_packed_bytes,
                "the packed weights are smaller than the layer's"
            );
        }

        if let Some(residual) = self.residual {
            assert!(
                residual.bytes() >= map_bytes,
                "the residual is smaller than the maps"
            );
            assert!(!std::ptr::eq(residual, self.output), "the output is the residual");
        }

        if let Some(skip) = self.skip {
            assert!(skip.bytes() >= map_bytes, "the skip is smaller than the maps");
            assert!(!std::ptr::eq(skip, self.output), "the output is the skip");
        }
    }
}

/// A native `rust-gpu` kernel candidate that can execute a 3x3 body convolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Candidate {
    /// Tiled 32x32 shared-memory implicit-GEMM (baseline, legal on every device).
    TiledGemm32x32,
    /// Tiled 32x64 shared-memory implicit-GEMM.
    TiledGemm32x64,
    /// Tiled 64x64 shared-memory implicit-GEMM.
    TiledGemm64x64,
    /// Direct spatial-tiled 3x3 convolution.
    Direct3x3,
    /// Fused Winograd F(2x2, 3x3) for f16 layers with transformed weights.
    Winograd,
    /// Vulkan `CooperativeMatrixKHR` decoupled Winograd F(2x2, 3x3) for f16 layers.
    WinogradCoop,
    /// Vulkan `CooperativeMatrixKHR` 16x16x16 f16 implicit-GEMM.
    CoopMat16x16,
    /// Vulkan `CooperativeMatrixKHR` multi-wave 64x64 f16 implicit-GEMM.
    CoopMat64x64,
    /// Vulkan `CooperativeMatrixKHR` 8-wave 128x64 f16 implicit-GEMM.
    CoopMat128x64,
    /// Vulkan `CooperativeMatrixKHR` 8-wave 128x64 f16 Halo-LDS direct 3x3 convolution.
    CoopMatHalo128x64,
    /// Vulkan `CooperativeMatrixKHR` 8-wave 256x64 f16 Halo-LDS direct 3x3 convolution.
    CoopMatHalo256x64,
}

impl Candidate {
    /// Stable short name used in tuning stores and diagnostics.
    pub fn name(self) -> &'static str {
        match self {
            Self::TiledGemm32x32 => "tiled-gemm-32x32",
            Self::TiledGemm32x64 => "tiled-gemm-32x64",
            Self::TiledGemm64x64 => "tiled-gemm-64x64",
            Self::Direct3x3 => "direct-3x3",
            Self::Winograd => "winograd-f2x2",
            Self::WinogradCoop => "winograd-coop-f2x2",
            Self::CoopMat16x16 => "coop-mat-16x16",
            Self::CoopMat64x64 => "coop-mat-64x64",
            Self::CoopMat128x64 => "coop-mat-128x64",
            Self::CoopMatHalo128x64 => "coop-mat-halo-128x64",
            Self::CoopMatHalo256x64 => "coop-mat-halo-256x64",
        }
    }

    /// Whether this candidate has a compiled kernel entry supported on `client` at `precision`.
    pub fn is_supported(self, client: &GpuClient, precision: Precision) -> bool {
        self.entry(client, precision).is_some()
    }

    /// Resolves the compiled [KernelEntry] for this candidate at `precision`, if legal on `client`.
    pub(crate) fn entry(self, client: &GpuClient, precision: Precision) -> Option<&'static KernelEntry> {
        match (self, precision) {
            (Self::TiledGemm32x32, Precision::F32) => Some(&shaders::CNN_IGEMM_32X32_F32),
            (Self::TiledGemm32x32, Precision::F16) => Some(&shaders::CNN_IGEMM_32X32_F16),
            (Self::TiledGemm32x64, Precision::F32) => Some(&shaders::CNN_IGEMM_32X64_F32),
            (Self::TiledGemm32x64, Precision::F16) => Some(&shaders::CNN_IGEMM_32X64_F16),
            (Self::TiledGemm64x64, Precision::F32) => Some(&shaders::CNN_IGEMM_64X64_F32),
            (Self::TiledGemm64x64, Precision::F16) => Some(&shaders::CNN_IGEMM_64X64_F16),
            (Self::Direct3x3, Precision::F32) => Some(&shaders::CNN_DIRECT_3X3_F32),
            (Self::Direct3x3, Precision::F16) => Some(&shaders::CNN_DIRECT_3X3_F16),
            (Self::Winograd, Precision::F16) => Some(&shaders::CNN_WINOGRAD_FUSED_F16),
            (Self::Winograd, Precision::F32) => None,
            #[cfg(feature = "vulkan")]
            (Self::WinogradCoop, Precision::F16) => winograd_coop_entry(client),
            #[cfg(not(feature = "vulkan"))]
            (Self::WinogradCoop, Precision::F16) => {
                let _ = client;
                None
            },
            (Self::WinogradCoop, Precision::F32) => None,
            #[cfg(feature = "vulkan")]
            (Self::CoopMat16x16, Precision::F16) => coop_igemm_entry(client),
            #[cfg(not(feature = "vulkan"))]
            (Self::CoopMat16x16, Precision::F16) => {
                let _ = client;
                None
            },
            (Self::CoopMat16x16, Precision::F32) => None,
            #[cfg(feature = "vulkan")]
            (Self::CoopMat64x64, Precision::F16) => coop_igemm_64x64_entry(client),
            #[cfg(not(feature = "vulkan"))]
            (Self::CoopMat64x64, Precision::F16) => {
                let _ = client;
                None
            },
            (Self::CoopMat64x64, Precision::F32) => None,
            #[cfg(feature = "vulkan")]
            (Self::CoopMat128x64, Precision::F16) => coop_igemm_128x64_entry(client),
            #[cfg(not(feature = "vulkan"))]
            (Self::CoopMat128x64, Precision::F16) => {
                let _ = client;
                None
            },
            (Self::CoopMat128x64, Precision::F32) => None,
            #[cfg(feature = "vulkan")]
            (Self::CoopMatHalo128x64, Precision::F16) => coop_halo_128x64_entry(client),
            #[cfg(not(feature = "vulkan"))]
            (Self::CoopMatHalo128x64, Precision::F16) => {
                let _ = client;
                None
            },
            (Self::CoopMatHalo128x64, Precision::F32) => None,
            #[cfg(feature = "vulkan")]
            (Self::CoopMatHalo256x64, Precision::F16) => coop_halo_256x64_entry(client),
            #[cfg(not(feature = "vulkan"))]
            (Self::CoopMatHalo256x64, Precision::F16) => {
                let _ = client;
                None
            },
            (Self::CoopMatHalo256x64, Precision::F32) => None,
        }
    }

    /// Bytes of workgroup shared memory allocated by this candidate.
    pub(crate) fn shared_bytes(self) -> usize {
        match self {
            Self::TiledGemm32x32 => (32 * 16 + 16 * 32) * size_of::<f32>() + 128 * size_of::<i32>(),
            Self::TiledGemm32x64 => (32 * 16 + 16 * 64) * size_of::<f32>() + 128 * size_of::<i32>(),
            Self::TiledGemm64x64 => (64 * 16 + 16 * 64) * size_of::<f32>() + 128 * size_of::<i32>(),
            Self::Direct3x3 => (36 * 16 + 16 * 16) * size_of::<f32>(),
            Self::Winograd => (100 * 16 + 16 * 16 + 16 * 16) * size_of::<f32>(),
            Self::WinogradCoop => (4 * 64 * 10 + 2 * 64 * 10) * size_of::<u32>() + 4 * 256 * size_of::<f32>(),
            Self::CoopMat16x16 => 256 * size_of::<half::f16>() * 2 + 256 * size_of::<f32>(),
            Self::CoopMat64x64 => (2 * 64 * 10 * 2) * size_of::<u32>() + 4 * 256 * size_of::<f32>(),
            Self::CoopMat128x64 => {
                (2 * 128 * 10 + 2 * 64 * 10) * size_of::<u32>() + 8 * 256 * size_of::<f32>()
            },
            Self::CoopMatHalo128x64 => 180 * 12 * size_of::<u32>() + 4 * 256 * size_of::<f32>(),
            Self::CoopMatHalo256x64 => 324 * 8 * size_of::<u32>() + 4 * 256 * size_of::<f32>(),
        }
    }
}

impl SiteCandidate for Candidate {
    const SITE: &'static str = "cnn_conv3x3";
    const ALL: &'static [Self] = &[
        Self::TiledGemm32x32,
        Self::TiledGemm32x64,
        Self::TiledGemm64x64,
        Self::Direct3x3,
        Self::Winograd,
        Self::WinogradCoop,
        Self::CoopMat16x16,
        Self::CoopMat64x64,
        Self::CoopMat128x64,
        Self::CoopMatHalo128x64,
        Self::CoopMatHalo256x64,
    ];

    fn name(self) -> &'static str {
        Candidate::name(self)
    }

    fn fidelity(self) -> Fidelity {
        match self {
            Self::TiledGemm32x32 => Fidelity::Exact,
            Self::TiledGemm32x64 | Self::TiledGemm64x64 | Self::Direct3x3 => Fidelity::Approximate {
                bound: ErrorBound {
                    min_psnr: 55.0,
                    max_abs: 2e-2,
                },
                rationale: "reordered f32 accumulation across different tile shapes",
            },
            Self::Winograd | Self::WinogradCoop => Fidelity::Approximate {
                bound: ErrorBound {
                    min_psnr: 42.0,
                    max_abs: 6e-2,
                },
                rationale: "Winograd F(2x2, 3x3) f16 transform rounding",
            },
            Self::CoopMat16x16
            | Self::CoopMat64x64
            | Self::CoopMat128x64
            | Self::CoopMatHalo128x64
            | Self::CoopMatHalo256x64 => Fidelity::Approximate {
                bound: ErrorBound {
                    min_psnr: 50.0,
                    max_abs: 2e-2,
                },
                rationale: "hardware cooperative-matrix f16 dot-product rounding",
            },
        }
    }

    fn families() -> Families<Self> {
        Families::Flat(&[
            FlatFamily {
                id: FamilyId("baseline"),
                representative: Self::TiledGemm32x32,
                members: &[Self::TiledGemm32x32],
            },
            FlatFamily {
                id: FamilyId("tiled-gemm-large"),
                representative: Self::TiledGemm64x64,
                members: &[Self::TiledGemm64x64, Self::TiledGemm32x64],
            },
            FlatFamily {
                id: FamilyId("direct"),
                representative: Self::Direct3x3,
                members: &[Self::Direct3x3],
            },
            FlatFamily {
                id: FamilyId("winograd"),
                representative: Self::Winograd,
                members: &[Self::Winograd],
            },
            FlatFamily {
                id: FamilyId("winograd-coop"),
                representative: Self::WinogradCoop,
                members: &[Self::WinogradCoop],
            },
            FlatFamily {
                id: FamilyId("coop-mat"),
                representative: Self::CoopMat16x16,
                members: &[Self::CoopMat16x16],
            },
            FlatFamily {
                id: FamilyId("coop-mat-64x64"),
                representative: Self::CoopMat64x64,
                members: &[Self::CoopMat64x64],
            },
            FlatFamily {
                id: FamilyId("coop-mat-128x64"),
                representative: Self::CoopMat128x64,
                members: &[Self::CoopMat128x64],
            },
            FlatFamily {
                id: FamilyId("coop-mat-halo"),
                representative: Self::CoopMatHalo256x64,
                members: &[Self::CoopMatHalo256x64, Self::CoopMatHalo128x64],
            },
        ])
    }
}

/// Runs `convolution` with `candidate`.
pub fn run_candidate(
    client: &GpuClient,
    candidate: Candidate,
    convolution: &BodyConvolution<'_>,
) -> Result<(), CnnError> {
    run_candidate_with_scratch(client, candidate, convolution, None)
}

pub(crate) fn run_candidate_with_scratch(
    client: &GpuClient,
    candidate: Candidate,
    convolution: &BodyConvolution<'_>,
    winograd_scratch: Option<&WinogradScratch>,
) -> Result<(), CnnError> {
    convolution.check();

    if candidate == Candidate::Winograd {
        if convolution.precision != Precision::F16
            || !convolution.winograd
            || convolution.features == 0
            || !convolution.features.is_multiple_of(16)
        {
            return Err(CnnError::Unsupported(
                "Winograd requires an f16 layer with transformed weights and features divisible by 16"
                    .to_string(),
            ));
        }

        return run_winograd(client, convolution);
    }

    if candidate == Candidate::WinogradCoop {
        return run_winograd_coop(client, convolution, winograd_scratch);
    }

    if matches!(
        candidate,
        Candidate::CoopMat64x64
            | Candidate::CoopMat128x64
            | Candidate::CoopMatHalo128x64
            | Candidate::CoopMatHalo256x64
    ) && (convolution.precision != Precision::F16
        || convolution.features == 0
        || !convolution.features.is_multiple_of(16))
    {
        return Err(CnnError::Unsupported(format!(
            "candidate {} requires f16 precision and features divisible by 16",
            candidate.name(),
        )));
    }

    let kernel = candidate.entry(client, convolution.precision).ok_or_else(|| {
        CnnError::Unsupported(format!(
            "candidate {} is not supported at {:?} on this device",
            candidate.name(),
            convolution.precision,
        ))
    })?;

    let m_total = convolution.width * convolution.height;
    let features = convolution.features;
    let groups = match candidate {
        Candidate::TiledGemm32x32 => [m_total.div_ceil(32), features.div_ceil(32), 1],
        Candidate::TiledGemm32x64 => [m_total.div_ceil(32), features.div_ceil(64), 1],
        Candidate::TiledGemm64x64 => [m_total.div_ceil(64), features.div_ceil(64), 1],
        Candidate::Direct3x3 => [
            convolution.width.div_ceil(4),
            convolution.height.div_ceil(4),
            features.div_ceil(16),
        ],
        Candidate::CoopMat16x16 => [m_total.div_ceil(16), features.div_ceil(16), 1],
        Candidate::CoopMat64x64 => [
            convolution.width.div_ceil(16),
            convolution.height.div_ceil(4),
            features.div_ceil(64),
        ],
        Candidate::CoopMat128x64 | Candidate::CoopMatHalo128x64 => [
            convolution.width.div_ceil(16),
            convolution.height.div_ceil(8),
            features.div_ceil(64),
        ],
        Candidate::CoopMatHalo256x64 => [
            convolution.width.div_ceil(16),
            convolution.height.div_ceil(16),
            features.div_ceil(64),
        ],
        Candidate::Winograd | Candidate::WinogradCoop => unreachable!("Winograd handled above"),
    };

    if matches!(
        candidate,
        Candidate::CoopMatHalo128x64 | Candidate::CoopMatHalo256x64
    ) {
        let Some(packed) = convolution.packed_weights else {
            return Err(CnnError::Unsupported(format!(
                "candidate {} requires pre-packed f16 weights",
                candidate.name(),
            )));
        };
        let flags = epilogue_flags(
            convolution.bias.is_some(),
            convolution.activation,
            convolution.residual.is_some(),
            convolution.skip.is_some(),
        );
        return dispatch_body_conv_spec(
            client,
            kernel,
            &[flags],
            groups,
            convolution.width,
            convolution.height,
            features,
            convolution.activation,
            convolution.input,
            packed,
            convolution.bias,
            convolution.residual,
            convolution.skip,
            convolution.output,
        );
    }

    dispatch_body_conv(
        client,
        kernel,
        groups,
        convolution.width,
        convolution.height,
        features,
        convolution.activation,
        convolution.input,
        convolution.weights,
        convolution.bias,
        convolution.residual,
        convolution.skip,
        convolution.output,
    )
}
