use std::fmt::Display;
use std::io;

use av_toolbox_core::StageError;
use av_toolbox_cubek::cnn::{CnnError, CnnPlan, CnnTuneConfig, LayerRun, Precision};
use av_toolbox_gpu::{BuildContext, Capabilities, ElementType, cnn_tune_dir};
use schemars::JsonSchema;
use serde::Deserialize;

/// The precision of a network's feature maps, as a stage's arguments name it.
#[derive(Debug, Default, Deserialize, JsonSchema, Copy, Clone, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub(crate) enum PrecisionName {
    #[default]
    F16,
    F32,
}

impl PrecisionName {
    pub(crate) fn precision(self) -> Precision {
        match self {
            Self::F16 => Precision::F16,
            Self::F32 => Precision::F32,
        }
    }
}

fn no_f16_arithmetic(stage: &str) -> StageError {
    let message = format!(
        "{stage} uses precision f16 by default, which needs f16 arithmetic this device lacks. \
         Use precision = \"f32\"",
    );

    StageError::msg(message)
}

pub(crate) fn unreadable_model(stage: &str, file: &str, error: io::Error) -> StageError {
    let message = format!("{stage} could not read its model {file}: {error}");

    StageError::msg(message)
}

pub(crate) fn broken_model(stage: &str, file: &str, error: impl Display) -> StageError {
    let message = format!("{stage} could not load its model {file}: {error}");

    StageError::msg(message)
}

pub(crate) fn failed_warm_up(stage: &str, error: CnnError) -> StageError {
    let message = format!("{stage} could not warm up: {error}");

    StageError::msg(message)
}

pub(crate) fn failed_run(stage: &str, error: CnnError) -> StageError {
    let message = format!("{stage} could not run: {error}");

    StageError::msg(message)
}

/// The feature maps' precision, refusing f16 on a device without f16 arithmetic.
pub(crate) fn checked_precision(
    stage: &str,
    capabilities: &Capabilities,
    precision: PrecisionName,
) -> Result<Precision, StageError> {
    let computes_f16 = capabilities.can_compute(ElementType::F16);

    if precision == PrecisionName::F16 && !computes_f16 {
        return Err(no_f16_arithmetic(stage));
    }

    let chosen = precision.precision();
    Ok(chosen)
}

/// Builds a [CnnPlan] from the stage's build context and tuning settings.
pub(crate) fn cnn_plan(context: &BuildContext) -> CnnPlan {
    let config = CnnTuneConfig {
        mode: context.tuning(),
        retune: context.retune(),
        store: cnn_tune_dir(),
    };

    CnnPlan::from_config(context.client(), config)
}

/// The device's largest single buffer, treating an unset limit of 0 as no cap.
pub(crate) fn allocation_cap(capabilities: &Capabilities) -> usize {
    let limit = capabilities.device_memory_bytes;

    if limit == 0 {
        return usize::MAX;
    }

    usize::try_from(limit).unwrap_or(usize::MAX)
}

/// The kernels `layers` ran on, each named once with how many layers ran on it.
pub(crate) fn kernel_summary(layers: &[LayerRun]) -> String {
    let mut counts: Vec<(&'static str, usize)> = Vec::new();

    for layer in layers {
        let name = layer.candidate.name();

        match counts.iter_mut().find(|(known, _)| *known == name) {
            Some((_, count)) => *count += 1,
            None => counts.push((name, 1)),
        }
    }

    let parts: Vec<String> = counts
        .iter()
        .map(|(name, count)| format!("{name} x{count}"))
        .collect();

    parts.join(", ")
}
