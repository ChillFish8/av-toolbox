use av_toolbox_core::StageError;
use av_toolbox_cubek::DevicePlane;
use av_toolbox_cubek::aa::{
    Eedi3Arguments,
    Eedi3DeviceClips,
    Eedi3Settings,
    Nnedi3Arguments,
    Nnedi3Scratch,
    Nnedi3Weights,
    nnedi3_double_height,
    nnedi3_double_height_scratch,
    scatter_even_rows,
    transpose,
};
use av_toolbox_gpu::{BuildContext, Capabilities, FrameContext, GpuClient, GpuError};
use av_toolbox_models::Store;
use schemars::JsonSchema;
use serde::{Deserialize, Deserializer};

use super::based::Eedi3Tuning;
use super::direction::FieldPass;
use super::eedi3::{
    Eedi3FieldPass,
    checked_tuning,
    default_alpha,
    default_beta,
    default_gamma,
    default_mdis,
    default_nrad,
    default_vcheck,
    default_vthresh,
    indexable,
    thresholds_for,
};
use super::nnedi3::{Nnedi3Tuning, checked_nnedi3_tuning, load_nnedi3_weights, locate_nnedi3};
use crate::artcnn::{ModelName, Supersampler, locate};
use crate::cnn::{PrecisionName, checked_precision};
use crate::dispatch::gpu_error;
use crate::scratch::Scratch;

/// The fewest samples the luma plane needs in either dimension for EEDI3 supersampling.
const MIN_EEDI3_SUPERSAMPLE_SIZE: u32 = 4;

/// Which 2x supersampler `aa/based` doubles luma with.
#[derive(Debug, Deserialize, JsonSchema, PartialEq)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
pub(crate) enum SupersamplerArgs {
    /// Doubles luma with ArtCNN.
    Artcnn {
        /// ArtCNN's network: `r8f64`, or the larger and slower `r16f96`.
        #[serde(default)]
        model: ModelName,
        /// ArtCNN's feature map precision: `f16`, or the slower and more exact `f32`.
        #[serde(default)]
        precision: PrecisionName,
    },
    /// Doubles luma with EEDI3.
    Eedi3(Eedi3SupersamplerArgs),
    /// Doubles luma with NNEDI3.
    Nnedi3(Nnedi3Tuning),
}

/// EEDI3's settings when used as `aa/based`'s supersampler.
#[derive(Debug, Deserialize, JsonSchema, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct Eedi3SupersamplerArgs {
    /// The weight of the neighbourhood cost, 0 or between 1e-30 and 1.
    pub(crate) alpha: f64,
    /// The weight of the vertical difference cost, 0 or between 1e-30 and 1, on the 8-bit scale.
    ///
    /// `alpha + beta` may not pass 1.
    pub(crate) beta: f64,
    /// The cost of changing direction, between 0 and 1e30, on the 8-bit scale.
    pub(crate) gamma: f64,
    /// The neighbourhood radius, between 0 and 3.
    pub(crate) nrad: u32,
    /// The furthest direction searched, between 1 and 40.
    pub(crate) mdis: u32,
    /// How strongly an unreliable direction falls back, between 0 and 3.
    pub(crate) vcheck: u32,
    /// The three thresholds of the reliability check, each at least 1e-30.
    ///
    /// The first two are on the 8-bit scale.
    #[serde(deserialize_with = "three_thresholds")]
    pub(crate) vthresh: [f64; 3],
}

impl Default for Eedi3SupersamplerArgs {
    fn default() -> Self {
        Self {
            alpha: default_alpha(),
            beta: default_beta(),
            gamma: default_gamma(),
            nrad: default_nrad(),
            mdis: default_mdis(),
            vcheck: default_vcheck(),
            vthresh: default_vthresh(),
        }
    }
}

impl Eedi3SupersamplerArgs {
    pub(crate) fn tuning(&self) -> Eedi3Tuning {
        Eedi3Tuning {
            alpha: self.alpha,
            beta: self.beta,
            gamma: self.gamma,
            nrad: self.nrad,
            mdis: self.mdis,
            vcheck: self.vcheck,
            vthresh: self.vthresh,
        }
    }
}

fn three_thresholds<'de, D: Deserializer<'de>>(deserializer: D) -> Result<[f64; 3], D::Error> {
    thresholds_for("aa/based", deserializer)
}

/// How the doubled plane's samples sit relative to the source grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HalvingAlignment {
    Centered,
    FieldDoubled,
}

/// The checked supersampler configuration carried from planning to build.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum SupersamplerPlan {
    Artcnn {
        model: ModelName,
        precision: PrecisionName,
    },
    Eedi3(Eedi3Arguments),
    Nnedi3(Nnedi3Arguments),
}

fn conflicting_supersampler(stage: &str, fields: &str) -> StageError {
    let message = format!(
        "{stage} cannot take top-level {fields} together with supersampler. Set them inside supersampler \
         instead"
    );

    StageError::msg(message)
}

fn eedi3_supersample_too_small(stage: &str, width: u32, height: u32) -> StageError {
    let message = format!(
        "{stage} needs a luma plane of at least {MIN_EEDI3_SUPERSAMPLE_SIZE}x{MIN_EEDI3_SUPERSAMPLE_SIZE} \
         for EEDI3 supersampling, got {width}x{height}"
    );

    StageError::msg(message)
}

fn eedi3_supersample_too_large(stage: &str, mdis: u32, width: u32, height: u32) -> StageError {
    let message = format!(
        "{stage} needs a luma plane small enough for EEDI3 supersampling with mdis {mdis}, got \
         {width}x{height}"
    );

    StageError::msg(message)
}

fn nnedi3_supersample_too_large(stage: &str, width: u32, height: u32) -> StageError {
    let message =
        format!("{stage} needs a luma plane small enough for NNEDI3 supersampling, got {width}x{height}");

    StageError::msg(message)
}

/// Resolves `supersampler` together with top-level `model` and `precision`.
pub(crate) fn resolve_supersampler(
    stage: &str,
    supersampler: Option<&SupersamplerArgs>,
    model: Option<ModelName>,
    precision: Option<PrecisionName>,
) -> Result<SupersamplerPlan, StageError> {
    let conflicting = match (model.is_some(), precision.is_some()) {
        (true, true) => Some("model and precision"),
        (true, false) => Some("model"),
        (false, true) => Some("precision"),
        (false, false) => None,
    };

    if supersampler.is_some()
        && let Some(fields) = conflicting
    {
        return Err(conflicting_supersampler(stage, fields));
    }

    match supersampler {
        None => Ok(SupersamplerPlan::Artcnn {
            model: model.unwrap_or_default(),
            precision: precision.unwrap_or_default(),
        }),
        Some(SupersamplerArgs::Artcnn { model, precision }) => Ok(SupersamplerPlan::Artcnn {
            model: *model,
            precision: *precision,
        }),
        Some(SupersamplerArgs::Eedi3(eedi3_args)) => {
            let tuning = eedi3_args.tuning();
            let arguments = checked_tuning(stage, &tuning)?;

            Ok(SupersamplerPlan::Eedi3(arguments))
        },
        Some(SupersamplerArgs::Nnedi3(tuning)) => {
            let arguments = checked_nnedi3_tuning(stage, tuning)?;

            Ok(SupersamplerPlan::Nnedi3(arguments))
        },
    }
}

/// Validates device capabilities, model availability, and plane dimensions for `plan`.
pub(crate) fn checked_supersampler_plan(
    stage: &str,
    capabilities: &Capabilities,
    store: &Store,
    plan: &SupersamplerPlan,
    width: u32,
    height: u32,
) -> Result<(), StageError> {
    match plan {
        SupersamplerPlan::Artcnn { model, precision } => {
            checked_precision(stage, capabilities, *precision)?;
            locate(stage, store, *model)?;

            Ok(())
        },
        SupersamplerPlan::Eedi3(arguments) => {
            if width < MIN_EEDI3_SUPERSAMPLE_SIZE || height < MIN_EEDI3_SUPERSAMPLE_SIZE {
                return Err(eedi3_supersample_too_small(stage, width, height));
            }

            let doubled_width = 2 * u64::from(width);
            let doubled_height = 2 * u64::from(height);
            let fits = doubled_width <= u64::from(u32::MAX) && doubled_height <= u64::from(u32::MAX);
            if !fits {
                return Err(eedi3_supersample_too_large(stage, arguments.mdis, width, height));
            }

            let doubled_width = doubled_width as u32;
            let doubled_height = doubled_height as u32;
            let vertical_fits = indexable(width, doubled_height, arguments.mdis);
            let horizontal_fits = indexable(doubled_height, doubled_width, arguments.mdis);
            if !vertical_fits || !horizontal_fits {
                return Err(eedi3_supersample_too_large(stage, arguments.mdis, width, height));
            }

            Ok(())
        },
        SupersamplerPlan::Nnedi3(_) => {
            locate_nnedi3(stage, store)?;

            let doubled_width = 2 * u64::from(width);
            let doubled_height = 2 * u64::from(height);
            let axes_fit = doubled_width <= u64::from(u32::MAX) && doubled_height <= u64::from(u32::MAX);
            let samples = doubled_width.checked_mul(doubled_height);
            let samples_fit = samples.is_some_and(|count| count <= u64::from(u32::MAX));
            if !axes_fit || !samples_fit {
                return Err(nnedi3_supersample_too_large(stage, width, height));
            }

            Ok(())
        },
    }
}

/// Built 2x supersampler held by `aa/based`.
pub(crate) enum BasedSupersampler {
    Artcnn(Box<Supersampler>),
    Eedi3(Eedi3Settings),
    Nnedi3(Nnedi3Weights),
}

impl BasedSupersampler {
    pub(crate) fn build(
        stage: &'static str,
        context: &BuildContext,
        plan: &SupersamplerPlan,
        bits: u32,
        width: u32,
        height: u32,
    ) -> Result<Self, StageError> {
        match plan {
            SupersamplerPlan::Artcnn { model, precision } => {
                // eedi3 reads whole codes, so the supersampled clip is rounded.
                let supersampler =
                    Supersampler::load(stage, context, *model, *precision, width, height, true)?;

                Ok(Self::Artcnn(Box::new(supersampler)))
            },
            SupersamplerPlan::Eedi3(arguments) => {
                let settings = Eedi3Settings::new(arguments, bits);

                Ok(Self::Eedi3(settings))
            },
            SupersamplerPlan::Nnedi3(arguments) => {
                let store = Store::from_environment();
                let client = context.client();
                let weights = load_nnedi3_weights(stage, client, &store, arguments, bits)?;

                Ok(Self::Nnedi3(weights))
            },
        }
    }

    pub(crate) fn alignment(&self) -> HalvingAlignment {
        match self {
            Self::Artcnn(_) => HalvingAlignment::Centered,
            Self::Eedi3(_) | Self::Nnedi3(_) => HalvingAlignment::FieldDoubled,
        }
    }

    pub(crate) fn run(
        &self,
        stage: &str,
        client: &GpuClient,
        context: &FrameContext,
        luma: DevicePlane<'_>,
        peak: f32,
        output: DevicePlane<'_>,
    ) -> Result<(), StageError> {
        match self {
            Self::Artcnn(supersampler) => supersampler.run(client, context, luma, peak, output),
            Self::Eedi3(settings) => {
                let pass = Eedi3FieldPass {
                    client,
                    settings: *settings,
                    clips: Eedi3DeviceClips::default(),
                };

                supersample_by_field(client, context, &pass, luma, output)
                    .map_err(|error| gpu_error(stage, error))
            },
            Self::Nnedi3(weights) => supersample_nnedi3(client, context, weights, luma, output)
                .map_err(|error| gpu_error(stage, error)),
        }
    }
}

fn double_nnedi3_axis(
    client: &GpuClient,
    context: &FrameContext,
    weights: &Nnedi3Weights,
    input: DevicePlane<'_>,
    output: DevicePlane<'_>,
) -> Result<(), GpuError> {
    let sizes = nnedi3_double_height_scratch(input.width(), input.height());
    let rebuilt = context.scratch(sizes.rebuilt);
    let queue = context.scratch(sizes.queue);
    let counter = context.scratch(sizes.counter);
    let scratch = Nnedi3Scratch {
        rebuilt: rebuilt.gpu_buffer(),
        queue: queue.gpu_buffer(),
        counter: counter.gpu_buffer(),
    };

    nnedi3_double_height(client, input, output, scratch, weights)
}

fn supersample_nnedi3(
    client: &GpuClient,
    context: &FrameContext,
    weights: &Nnedi3Weights,
    input: DevicePlane<'_>,
    output: DevicePlane<'_>,
) -> Result<(), GpuError> {
    let width = input.width();
    let height = input.height();
    let doubled_width = 2 * width;
    let doubled_height = 2 * height;

    let vertical = Scratch::new::<f32>(context, width, doubled_height);
    let vertical_plane = vertical.plane();
    double_nnedi3_axis(client, context, weights, input, vertical_plane)?;

    let vertical_turned = Scratch::new::<f32>(context, doubled_height, width);
    let vertical_turned_plane = vertical_turned.plane();
    transpose(client, vertical_plane, vertical_turned_plane)?;
    drop(vertical);

    let doubled_turned = Scratch::new::<f32>(context, doubled_height, doubled_width);
    let doubled_turned_plane = doubled_turned.plane();
    double_nnedi3_axis(
        client,
        context,
        weights,
        vertical_turned_plane,
        doubled_turned_plane,
    )?;
    drop(vertical_turned);

    transpose(client, doubled_turned_plane, output)
}

/// Doubles `input` along both axes by scattering rows onto even indices and running `pass`.
pub(crate) fn supersample_by_field(
    client: &GpuClient,
    context: &FrameContext,
    pass: &impl FieldPass,
    input: DevicePlane<'_>,
    output: DevicePlane<'_>,
) -> Result<(), GpuError> {
    let width = input.width();
    let height = input.height();
    let doubled_width = 2 * width;
    let doubled_height = 2 * height;

    let vertical = Scratch::new::<f32>(context, width, doubled_height);
    let vertical_plane = vertical.plane();
    double_axis(client, context, pass, input, vertical_plane)?;

    let vertical_turned = Scratch::new::<f32>(context, doubled_height, width);
    let vertical_turned_plane = vertical_turned.plane();
    transpose(client, vertical_plane, vertical_turned_plane)?;
    drop(vertical);

    let doubled_turned = Scratch::new::<f32>(context, doubled_height, doubled_width);
    let doubled_turned_plane = doubled_turned.plane();
    double_axis(client, context, pass, vertical_turned_plane, doubled_turned_plane)?;
    drop(vertical_turned);

    transpose(client, doubled_turned_plane, output)
}

fn double_axis(
    client: &GpuClient,
    context: &FrameContext,
    pass: &impl FieldPass,
    input: DevicePlane<'_>,
    output: DevicePlane<'_>,
) -> Result<(), GpuError> {
    let width = input.width();
    let doubled_height = 2 * input.height();
    let scattered = Scratch::new::<f32>(context, width, doubled_height);
    let scattered_plane = scattered.plane();

    scatter_even_rows(client, input, scattered_plane)?;
    pass.run(context, scattered_plane, output, 0)
}
