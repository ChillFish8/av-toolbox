use std::borrow::Cow;
use std::fmt::Display;

use av_denoise_core::{
    DenoisingMode,
    EngineSpec,
    Geometry,
    HqParams,
    Nl4dOptions,
    NlmTuning,
    NlmeansAlgorithm,
    NlmeansHqOptions,
    NlmeansOptions,
    PrefilterMode,
    nlmeans_search_radius_for,
    nlmeans_temporal_radius_for,
    parse_prefilter,
    validate_stabilize_options,
};
use av_toolbox_core::{ArtefactData, ArtefactDecl, ArtefactPiece, StageError, merge_single};
use schemars::{JsonSchema, Schema, SchemaGenerator, json_schema};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value};

use super::grain::{ARTEFACTS, GRAIN_DATA, merge_grain_data};
use super::planes::{PlaneGroup, PlaneGroups};
use crate::planes::ChannelName;

/// How much quality a stage trades for speed, the way av-denoise's `--preset` does.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Default, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Preset {
    Veryfast,
    Fast,
    #[default]
    Base,
    Slow,
    Veryslow,
}

impl Preset {
    pub(crate) fn core(self) -> av_denoise_core::Preset {
        match self {
            Self::Veryfast => av_denoise_core::Preset::Veryfast,
            Self::Fast => av_denoise_core::Preset::Fast,
            Self::Base => av_denoise_core::Preset::Base,
            Self::Slow => av_denoise_core::Preset::Slow,
            Self::Veryslow => av_denoise_core::Preset::Veryslow,
        }
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
enum StabilizeLevelName {
    #[default]
    Off,
    #[serde(alias = "very_low")]
    VeryLow,
    Low,
    Medium,
    High,
    #[serde(alias = "very_high")]
    VeryHigh,
}

impl StabilizeLevelName {
    fn strength(self) -> Option<av_denoise_core::StabilizeStrength> {
        match self {
            Self::Off => None,
            Self::VeryLow => Some(av_denoise_core::StabilizeStrength::VERY_LOW),
            Self::Low => Some(av_denoise_core::StabilizeStrength::LOW),
            Self::Medium => Some(av_denoise_core::StabilizeStrength::MEDIUM),
            Self::High => Some(av_denoise_core::StabilizeStrength::HIGH),
            Self::VeryHigh => Some(av_denoise_core::StabilizeStrength::VERY_HIGH),
        }
    }

    fn smoothing(self) -> av_denoise_core::StabilizeSmoothing {
        match self {
            Self::Off => av_denoise_core::StabilizeSmoothing::OFF,
            Self::VeryLow => av_denoise_core::StabilizeSmoothing::VERY_LOW,
            Self::Low => av_denoise_core::StabilizeSmoothing::LOW,
            Self::Medium => av_denoise_core::StabilizeSmoothing::MEDIUM,
            Self::High => av_denoise_core::StabilizeSmoothing::HIGH,
            Self::VeryHigh => av_denoise_core::StabilizeSmoothing::VERY_HIGH,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum StabilizeArgInput {
    Named(StabilizeLevelName),
    Level(u8),
}

fn stabilize_level_schema(description: &str, min_level: u8) -> Schema {
    json_schema!({
        "description": description,
        "anyOf": [
            {
                "type": "string",
                "enum": ["off", "verylow", "very_low", "low", "medium", "high", "veryhigh", "very_high"]
            },
            {
                "type": "integer",
                "minimum": min_level,
                "maximum": 10
            }
        ]
    })
}

/// How strongly `av-denoise/nl4d` stabilizes low-frequency flicker across frames.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Default, Deserialize)]
#[serde(try_from = "StabilizeArgInput")]
pub(crate) struct StabilizeStrength(Option<av_denoise_core::StabilizeStrength>);

impl StabilizeStrength {
    pub(crate) fn core(self) -> Option<av_denoise_core::StabilizeStrength> {
        self.0
    }
}

impl TryFrom<StabilizeArgInput> for StabilizeStrength {
    type Error = av_denoise_core::Error;

    fn try_from(input: StabilizeArgInput) -> Result<Self, Self::Error> {
        match input {
            StabilizeArgInput::Named(name) => Ok(Self(name.strength())),
            StabilizeArgInput::Level(level) => {
                av_denoise_core::StabilizeStrength::new(level).map(|value| Self(Some(value)))
            },
        }
    }
}

impl JsonSchema for StabilizeStrength {
    fn schema_name() -> Cow<'static, str> {
        "StabilizeStrength".into()
    }

    fn json_schema(_generator: &mut SchemaGenerator) -> Schema {
        stabilize_level_schema(
            "How strongly `av-denoise/nl4d` stabilizes low-frequency flicker across frames.",
            1,
        )
    }
}

/// How strongly `av-denoise/nl4d` smooths temporal stabilization across frames.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Default, Deserialize)]
#[serde(try_from = "StabilizeArgInput")]
pub(crate) struct StabilizeSmoothing(av_denoise_core::StabilizeSmoothing);

impl StabilizeSmoothing {
    pub(crate) fn core(self) -> av_denoise_core::StabilizeSmoothing {
        self.0
    }
}

impl TryFrom<StabilizeArgInput> for StabilizeSmoothing {
    type Error = av_denoise_core::Error;

    fn try_from(input: StabilizeArgInput) -> Result<Self, Self::Error> {
        match input {
            StabilizeArgInput::Named(name) => Ok(Self(name.smoothing())),
            StabilizeArgInput::Level(level) => av_denoise_core::StabilizeSmoothing::new(level).map(Self),
        }
    }
}

impl JsonSchema for StabilizeSmoothing {
    fn schema_name() -> Cow<'static, str> {
        "StabilizeSmoothing".into()
    }

    fn json_schema(_generator: &mut SchemaGenerator) -> Schema {
        stabilize_level_schema(
            "How strongly `av-denoise/nl4d` smooths temporal stabilization across frames.",
            0,
        )
    }
}

fn allow_british_stabilize_aliases(schema: &mut Schema) {
    let root = schema.ensure_object();
    let Some(properties) = root.get("properties").and_then(Value::as_object) else {
        return;
    };

    let mut aliases = Map::new();
    for (canonical, pattern) in [
        ("stabilize_strength", "^stabilise_strength$"),
        ("stabilize_smoothing", "^stabilise_smoothing$"),
    ] {
        if let Some(property) = properties.get(canonical) {
            aliases.insert(pattern.to_owned(), property.clone());
        }
    }

    if aliases.is_empty() {
        return;
    }

    let entry = root
        .entry("patternProperties")
        .or_insert_with(|| Value::Object(Map::new()));
    if let Some(patterns) = entry.as_object_mut() {
        patterns.extend(aliases);
    }
}

/// The settings one plane group is denoised with.
#[derive(Debug, Copy, Clone, PartialEq)]
pub(crate) enum EngineOptions {
    Nlmeans(NlmeansAlgorithm),
    Nl4d(Nl4dOptions),
}

impl EngineOptions {
    fn nlmeans(self) -> Option<NlmeansAlgorithm> {
        match self {
            Self::Nlmeans(algorithm) => Some(algorithm),
            Self::Nl4d(_) => None,
        }
    }

    fn nl4d(self) -> Option<Nl4dOptions> {
        match self {
            Self::Nlmeans(_) => None,
            Self::Nl4d(options) => Some(options),
        }
    }
}

/// What every av-denoise stage's arguments answer.
pub(crate) trait AvdArgs: DeserializeOwned + JsonSchema + Send + Sync + 'static {
    const IDENTIFIER: &'static str;
    const STAGE: &'static str;
    const DESCRIPTION: &'static str;

    fn planes(&self) -> Option<&[ChannelName]>;

    /// The settings `group` is denoised with, with that group's overrides folded in.
    fn options(&self, group: PlaneGroup) -> Result<EngineOptions, StageError>;

    /// The artefacts this stage can hand over at the end of a stream.
    fn artefacts() -> &'static [ArtefactDecl] {
        &[]
    }

    /// Merges the pieces of the artefact `name`, given in chunk order.
    fn merge_artefact(name: &'static str, pieces: Vec<ArtefactPiece>) -> Result<ArtefactData, StageError> {
        merge_single(name, pieces)
    }
}

fn nothing_denoised(stage: &str) -> StageError {
    let message = format!("{stage} was given no planes to denoise");

    StageError::msg(message)
}

/// The options of `group`, or `None` when it is not denoised.
fn group_options<A: AvdArgs>(
    args: &A,
    selected: bool,
    group: PlaneGroup,
) -> Result<Option<EngineOptions>, StageError> {
    if !selected {
        return Ok(None);
    }

    let options = args.options(group)?;

    Ok(Some(options))
}

/// The engine that denoises the `groups` of a `geometry` frame with `args`.
///
/// A group left out passes through the engine unchanged.
pub(crate) fn engine_spec<A: AvdArgs>(
    args: &A,
    groups: PlaneGroups,
    geometry: Geometry,
) -> Result<EngineSpec, StageError> {
    let luma = group_options(args, groups.luma, PlaneGroup::Luma)?;
    let chroma = group_options(args, groups.chroma, PlaneGroup::Chroma)?;

    let Some(first) = luma.or(chroma) else {
        return Err(nothing_denoised(A::STAGE));
    };

    let spec = match first {
        EngineOptions::Nlmeans(_) => EngineSpec::Nlmeans {
            luma: luma.and_then(EngineOptions::nlmeans),
            chroma: chroma.and_then(EngineOptions::nlmeans),
            geometry,
        },
        EngineOptions::Nl4d(_) => EngineSpec::Nl4d {
            luma: luma.and_then(EngineOptions::nl4d),
            chroma: chroma.and_then(EngineOptions::nl4d),
            geometry,
        },
    };

    Ok(spec)
}

fn bad_prefilter(stage: &str, error: impl Display) -> StageError {
    let message = format!("{stage} could not read its prefilter: {error}");

    StageError::msg(message)
}

fn invalid_stabilize(stage: &str, error: impl Display) -> StageError {
    let message = format!("{stage}: {error}");

    StageError::msg(message)
}

/// Picks the override of `group`, falling back to `shared`.
pub(super) fn per_plane<T>(
    group: PlaneGroup,
    luma: Option<T>,
    chroma: Option<T>,
    shared: Option<T>,
) -> Option<T> {
    let plane = match group {
        PlaneGroup::Luma => luma,
        PlaneGroup::Chroma => chroma,
    };

    plane.or(shared)
}

/// The settings `nlmeans` and `nlmeans-hq` share.
#[derive(Debug, Clone, Default, PartialEq)]
struct NlmSettings {
    preset: Preset,
    temporal_radius: Option<u32>,
    search_radius: Option<u32>,
    patch_radius: Option<u32>,
    strength: Option<f32>,
    luma_strength: Option<f32>,
    chroma_strength: Option<f32>,
    prefilter: Option<String>,
}

impl NlmSettings {
    fn temporal_radius(&self) -> u32 {
        let preset = self.preset.core();

        self.temporal_radius
            .unwrap_or_else(|| nlmeans_temporal_radius_for(preset))
    }

    fn options(&self, stage: &str, group: PlaneGroup) -> Result<NlmeansOptions, StageError> {
        let preset = self.preset.core();
        let radius = self.temporal_radius();
        let mode = match radius {
            0 => DenoisingMode::Spacial,
            radius => DenoisingMode::Temporal { radius },
        };

        let search_radius = self
            .search_radius
            .unwrap_or_else(|| nlmeans_search_radius_for(preset));
        let strength = per_plane(group, self.luma_strength, self.chroma_strength, self.strength);
        let tuning = NlmTuning {
            search_radius: Some(search_radius),
            patch_radius: self.patch_radius,
            strength,
            self_weight: None,
        };

        let prefilter = match &self.prefilter {
            None => PrefilterMode::None,
            Some(spec) => parse_prefilter(spec).map_err(|error| bad_prefilter(stage, error))?,
        };

        Ok(NlmeansOptions {
            prefilter,
            tuning,
            mode,
        })
    }
}

/// Arguments for `av-denoise/nlmeans`.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct NlmeansArgs {
    /// The speed and quality preset, `base` when not given.
    #[serde(default)]
    pub(crate) preset: Preset,
    /// The planes denoised, every plane when not given. U and V are denoised together.
    #[serde(default)]
    pub(crate) planes: Option<Vec<ChannelName>>,
    /// Frames on each side of the one denoised, 0 for spatial only. The preset's when not given.
    #[serde(default)]
    pub(crate) temporal_radius: Option<u32>,
    /// How far each patch is searched for within a frame. The preset's when not given.
    #[serde(default)]
    pub(crate) search_radius: Option<u32>,
    /// The half-width of each compared patch, av-denoise's default when not given.
    #[serde(default)]
    pub(crate) patch_radius: Option<u32>,
    /// How strongly every plane is denoised, av-denoise's default when not given.
    #[serde(default)]
    pub(crate) strength: Option<f32>,
    /// Replaces `strength` for luma.
    #[serde(default)]
    pub(crate) luma_strength: Option<f32>,
    /// Replaces `strength` for chroma.
    #[serde(default)]
    pub(crate) chroma_strength: Option<f32>,
    /// What patches are compared on, such as `nlm` or `bilateral:2.0,0.1`. The noisy input when not given.
    #[serde(default)]
    pub(crate) prefilter: Option<String>,
}

impl NlmeansArgs {
    fn settings(&self) -> NlmSettings {
        NlmSettings {
            preset: self.preset,
            temporal_radius: self.temporal_radius,
            search_radius: self.search_radius,
            patch_radius: self.patch_radius,
            strength: self.strength,
            luma_strength: self.luma_strength,
            chroma_strength: self.chroma_strength,
            prefilter: self.prefilter.clone(),
        }
    }
}

impl AvdArgs for NlmeansArgs {
    const IDENTIFIER: &'static str = "nlmeans";
    const STAGE: &'static str = "av-denoise/nlmeans";
    const DESCRIPTION: &'static str =
        "Removes noise by blending each patch of the picture with similar patches nearby.";

    fn planes(&self) -> Option<&[ChannelName]> {
        self.planes.as_deref()
    }

    fn options(&self, group: PlaneGroup) -> Result<EngineOptions, StageError> {
        let options = self.settings().options(Self::STAGE, group)?;
        let algorithm = NlmeansAlgorithm::Fast(options);

        Ok(EngineOptions::Nlmeans(algorithm))
    }
}

/// Arguments for `av-denoise/nlmeans-hq`.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct NlmeansHqArgs {
    /// The speed and quality preset, `base` when not given.
    #[serde(default)]
    pub(crate) preset: Preset,
    /// The planes denoised, every plane when not given. U and V are denoised together.
    #[serde(default)]
    pub(crate) planes: Option<Vec<ChannelName>>,
    /// Frames on each side of the one denoised, 0 for spatial only. The preset's when not given.
    #[serde(default)]
    pub(crate) temporal_radius: Option<u32>,
    /// How far each patch is searched for within a frame. The preset's when not given.
    #[serde(default)]
    pub(crate) search_radius: Option<u32>,
    /// The half-width of each compared patch, av-denoise's default when not given.
    #[serde(default)]
    pub(crate) patch_radius: Option<u32>,
    /// A multiplier on the measured noise for every plane, av-denoise's calibrated default when not given.
    #[serde(default)]
    pub(crate) strength: Option<f32>,
    /// Replaces `strength` for luma.
    #[serde(default)]
    pub(crate) luma_strength: Option<f32>,
    /// Replaces `strength` for chroma.
    #[serde(default)]
    pub(crate) chroma_strength: Option<f32>,
    /// What patches are compared on, such as `nlm` or `bilateral:2.0,0.1`. The noisy input when not given.
    #[serde(default)]
    pub(crate) prefilter: Option<String>,
    /// A fixed noise level between 0 and 1, measured from each frame when not given.
    #[serde(default)]
    pub(crate) sigma: Option<f32>,
    /// A multiplier on the measured noise level, 1 when not given.
    #[serde(default)]
    pub(crate) sigma_scale: Option<f32>,
    /// Replaces `sigma_scale` for luma.
    #[serde(default)]
    pub(crate) luma_sigma_scale: Option<f32>,
    /// Replaces `sigma_scale` for chroma.
    #[serde(default)]
    pub(crate) chroma_sigma_scale: Option<f32>,
    /// Scales denoising strength automatically from the measured noise, av-denoise's default when not given.
    #[serde(default)]
    pub(crate) auto_strength: Option<bool>,
    /// Applies a noise floor to suppress weak residual noise, av-denoise's default when not given.
    #[serde(default)]
    pub(crate) noise_floor: Option<bool>,
    /// Uses temporal confidence weighting across frames, av-denoise's default when not given.
    #[serde(default)]
    pub(crate) temporal_confidence: Option<bool>,
}

impl NlmeansHqArgs {
    fn settings(&self) -> NlmSettings {
        NlmSettings {
            preset: self.preset,
            temporal_radius: self.temporal_radius,
            search_radius: self.search_radius,
            patch_radius: self.patch_radius,
            strength: self.strength,
            luma_strength: self.luma_strength,
            chroma_strength: self.chroma_strength,
            prefilter: self.prefilter.clone(),
        }
    }
}

impl AvdArgs for NlmeansHqArgs {
    const IDENTIFIER: &'static str = "nlmeans-hq";
    const STAGE: &'static str = "av-denoise/nlmeans-hq";
    const DESCRIPTION: &'static str =
        "Removes noise by blending similar patches, scaled to the noise measured in each frame.";

    fn planes(&self) -> Option<&[ChannelName]> {
        self.planes.as_deref()
    }

    fn options(&self, group: PlaneGroup) -> Result<EngineOptions, StageError> {
        let nlm = self.settings().options(Self::STAGE, group)?;
        let defaults = HqParams::default();
        let sigma_scale = per_plane(
            group,
            self.luma_sigma_scale,
            self.chroma_sigma_scale,
            self.sigma_scale,
        )
        .unwrap_or(defaults.sigma_scale);
        let hq = HqParams {
            sigma_override: self.sigma,
            sigma_scale,
            auto_strength: self.auto_strength.unwrap_or(defaults.auto_strength),
            noise_floor: self.noise_floor.unwrap_or(defaults.noise_floor),
            temporal_confidence: self.temporal_confidence.unwrap_or(defaults.temporal_confidence),
        };
        let options = NlmeansHqOptions { nlm, hq };
        let algorithm = NlmeansAlgorithm::Hq(options);

        Ok(EngineOptions::Nlmeans(algorithm))
    }
}

/// Arguments for `av-denoise/nl4d`.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(transform = allow_british_stabilize_aliases)]
pub(crate) struct Nl4dArgs {
    /// The planes denoised, every plane when not given. U and V are denoised together.
    #[serde(default)]
    pub(crate) planes: Option<Vec<ChannelName>>,
    /// Frames on each side of the one denoised, at least 1. av-denoise's default when not given.
    #[serde(default)]
    pub(crate) temporal_radius: Option<u32>,
    /// A fixed noise level between 0 and 1, measured from each frame when not given.
    #[serde(default)]
    pub(crate) sigma: Option<f32>,
    /// A multiplier on the measured noise level, 1 when not given.
    #[serde(default)]
    pub(crate) sigma_scale: Option<f32>,
    /// Replaces `sigma_scale` for luma.
    #[serde(default)]
    pub(crate) luma_sigma_scale: Option<f32>,
    /// Replaces `sigma_scale` for chroma.
    #[serde(default)]
    pub(crate) chroma_sigma_scale: Option<f32>,
    /// How many noise deviations a coefficient must clear to survive, for every plane.
    ///
    /// av-denoise's calibrated value for each plane when not given.
    #[serde(default)]
    pub(crate) lambda_ht: Option<f32>,
    /// Replaces `lambda_ht` for luma.
    #[serde(default)]
    pub(crate) luma_lambda_ht: Option<f32>,
    /// Replaces `lambda_ht` for chroma.
    #[serde(default)]
    pub(crate) chroma_lambda_ht: Option<f32>,
    /// A multiplier on the resolved `lambda_ht`, 1 when not given.
    #[serde(default)]
    pub(crate) lambda_ht_scale: Option<f32>,
    /// Replaces `lambda_ht_scale` for luma.
    #[serde(default)]
    pub(crate) luma_lambda_ht_scale: Option<f32>,
    /// Replaces `lambda_ht_scale` for chroma.
    #[serde(default)]
    pub(crate) chroma_lambda_ht_scale: Option<f32>,
    /// The half-width of the search for similar patches in the centre frame, av-denoise's default when not given.
    #[serde(default)]
    pub(crate) spatial_radius: Option<u32>,
    /// Judges each coefficient together with its frequency neighbours, av-denoise's default when not given.
    #[serde(default)]
    pub(crate) pooled_threshold: Option<bool>,
    /// Confidence floor below which a neighbour block is skipped, between 0 and 1. av-denoise's default when not given.
    #[serde(default)]
    pub(crate) c_min: Option<f32>,
    /// Kaiser window beta for patch aggregation, between 0 and 8. av-denoise's default when not given.
    #[serde(default)]
    pub(crate) kaiser_beta: Option<f32>,
    /// Raises the luma threshold per frequency band on frames with stronger grain than their neighbours.
    ///
    /// av-denoise's default when not given.
    #[serde(default)]
    pub(crate) frame_spectrum: Option<bool>,
    /// Stabilizes low-frequency flicker across frames (1..=10 or named level), `off` when not given.
    #[serde(default, alias = "stabilise_strength")]
    pub(crate) stabilize_strength: Option<StabilizeStrength>,
    /// Smooths temporal stabilization across frames (0..=10 or named level), `off` when not given.
    ///
    /// Requires `stabilize_strength` to be enabled.
    #[serde(default, alias = "stabilise_smoothing")]
    pub(crate) stabilize_smoothing: Option<StabilizeSmoothing>,
}

impl Nl4dArgs {
    fn temporal_radius(&self) -> u32 {
        let defaults = Nl4dOptions::default();

        self.temporal_radius.unwrap_or(defaults.temporal_radius)
    }
}

impl AvdArgs for Nl4dArgs {
    const IDENTIFIER: &'static str = "nl4d";
    const STAGE: &'static str = "av-denoise/nl4d";
    const DESCRIPTION: &'static str = "Removes noise by filtering groups of matching blocks \
                                       across neighbouring frames.\n\n\
                                       It can hand over the grain it removed as a .avds grain data \
                                       file, so a later tool or encoder can synthesize matching grain.";

    fn artefacts() -> &'static [ArtefactDecl] {
        ARTEFACTS
    }

    fn merge_artefact(name: &'static str, pieces: Vec<ArtefactPiece>) -> Result<ArtefactData, StageError> {
        if name == GRAIN_DATA {
            return merge_grain_data(pieces);
        }

        merge_single(name, pieces)
    }

    fn planes(&self) -> Option<&[ChannelName]> {
        self.planes.as_deref()
    }

    fn options(&self, group: PlaneGroup) -> Result<EngineOptions, StageError> {
        let defaults = Nl4dOptions::default();
        let sigma_scale = per_plane(
            group,
            self.luma_sigma_scale,
            self.chroma_sigma_scale,
            self.sigma_scale,
        )
        .unwrap_or(defaults.sigma_scale);
        let lambda_ht = per_plane(group, self.luma_lambda_ht, self.chroma_lambda_ht, self.lambda_ht);
        let lambda_ht_scale = per_plane(
            group,
            self.luma_lambda_ht_scale,
            self.chroma_lambda_ht_scale,
            self.lambda_ht_scale,
        )
        .unwrap_or(defaults.lambda_ht_scale);
        let stabilize = self.stabilize_strength.and_then(StabilizeStrength::core);
        let stabilize_smoothing = self
            .stabilize_smoothing
            .map_or(defaults.stabilize_smoothing, StabilizeSmoothing::core);
        validate_stabilize_options(stabilize, stabilize_smoothing)
            .map_err(|error| invalid_stabilize(Self::STAGE, error))?;

        let options = Nl4dOptions {
            sigma: self.sigma,
            sigma_scale,
            lambda_ht,
            lambda_ht_scale,
            spatial_radius: self.spatial_radius.unwrap_or(defaults.spatial_radius),
            pooled_threshold: self.pooled_threshold.unwrap_or(defaults.pooled_threshold),
            temporal_radius: self.temporal_radius(),
            c_min: self.c_min.unwrap_or(defaults.c_min),
            kaiser_beta: self.kaiser_beta.unwrap_or(defaults.kaiser_beta),
            frame_spectrum: self.frame_spectrum.unwrap_or(defaults.frame_spectrum),
            stabilize,
            stabilize_smoothing,
            ..defaults
        };

        Ok(EngineOptions::Nl4d(options))
    }
}
