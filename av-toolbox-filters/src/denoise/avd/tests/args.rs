use av_denoise_core::{
    DenoisingMode,
    EngineSpec,
    Geometry,
    HqParams,
    Nl4dOptions,
    NlmeansAlgorithm,
    NlmeansHqOptions,
    NlmeansOptions,
    PrefilterMode,
    StabilizeSmoothing,
    StabilizeStrength,
};
use av_toolbox_core::{
    ArgsError,
    BuildStageError,
    FilterDefinition,
    InputArgument,
    Parallelism,
    PipelineRegistry,
    PreparedStage,
    StageDefinition,
    StageHandle,
    StageKind,
    StreamType,
};
use av_toolbox_gpu::{
    Capabilities,
    ColourInfo,
    FrameFormat,
    FrameLayout,
    ResolvedFormats,
    SampleFormat,
    StreamFormat,
    Subsampling,
    default_accelerators,
};
use av_toolbox_providers::{SceneRequest, Scenes};
use serde_json::json;

use crate::denoise::avd::Denoise;
use crate::denoise::avd::args::{AvdArgs, EngineOptions, Nl4dArgs, NlmeansArgs, NlmeansHqArgs, per_plane};
use crate::denoise::avd::planes::PlaneGroup;

fn parsed<A: AvdArgs>(value: serde_json::Value) -> A {
    serde_json::from_value(value).expect("the args should parse")
}

fn yuv420() -> FrameFormat {
    FrameFormat {
        width: 64,
        height: 32,
        layout: FrameLayout::Yuv {
            subsampling: Subsampling::Yuv420,
        },
        sample: SampleFormat::U8,
        colour: ColourInfo::default(),
        frame_rate: None,
        field_order: None,
    }
}

/// The frames `args` reports holding on a 4:2:0 U8 clip.
fn held<A: AvdArgs>(args: &A) -> usize {
    let format = StreamFormat::Frames(yuv420());
    let formats = ResolvedFormats::new(vec![Some(format)], Some(format));

    Denoise::<A>::held_frames(args, &formats)
}

/// What av-denoise says an engine of `spec`'s options holds.
fn engine_held(spec: fn(Geometry) -> EngineSpec) -> usize {
    let geometry = Geometry {
        width: 64,
        height: 32,
        chroma: av_denoise_core::ChromaLayout::Yuv420,
        input: av_denoise_core::SampleFormat::U8,
        output: av_denoise_core::SampleFormat::F32,
        chroma_siting: av_denoise_core::ChromaSiting::Unknown,
        full_range: false,
    };
    let built = spec(geometry);

    built.max_held_frames()
}

fn nlmeans_algorithm<A: AvdArgs>(args: &A, group: PlaneGroup) -> NlmeansAlgorithm {
    let options = args.options(group).expect("the options should resolve");
    let EngineOptions::Nlmeans(algorithm) = options else {
        panic!("expected nlmeans options");
    };

    algorithm
}

fn nl4d_options(args: &Nl4dArgs, group: PlaneGroup) -> av_denoise_core::Nl4dOptions {
    let options = args.options(group).expect("the options should resolve");
    let EngineOptions::Nl4d(options) = options else {
        panic!("expected nl4d options");
    };

    options
}

fn capabilities() -> Capabilities {
    let accelerator = default_accelerators()[0];

    Capabilities::builder(accelerator)
        .subgroup_size(32)
        .max_workgroup_invocations(1024)
        .max_workgroups([65535, 65535, 65535])
        .build()
}

fn prepare_nl4d(args: serde_json::Value) -> Result<PreparedStage, BuildStageError> {
    let mut registry = PipelineRegistry::new();
    crate::register(&mut registry).expect("built-in filters register");
    let inputs = [InputArgument::positional(StageHandle::new(1), StreamType::Frames)];

    registry.prepare(StageKind::Filter, "av-denoise/nl4d", &args, &inputs)
}

#[test]
fn nlmeans_defaults_to_the_base_preset() {
    let args: NlmeansArgs = parsed(json!({}));

    let NlmeansAlgorithm::Fast(options) = nlmeans_algorithm(&args, PlaneGroup::Luma) else {
        panic!("nlmeans should run the fast variant");
    };

    assert_eq!(options.mode, DenoisingMode::Temporal { radius: 2 });
    assert_eq!(options.tuning.search_radius, Some(2));
    assert_eq!(options.tuning.patch_radius, None);
    assert_eq!(options.tuning.strength, None);
    assert_eq!(options.prefilter, PrefilterMode::None);
    assert_eq!(held(&args), 2);
}

#[test]
fn veryfast_nlmeans_is_spatial() {
    let args: NlmeansArgs = parsed(json!({ "preset": "veryfast" }));

    let NlmeansAlgorithm::Fast(options) = nlmeans_algorithm(&args, PlaneGroup::Luma) else {
        panic!("nlmeans should run the fast variant");
    };

    assert_eq!(options.mode, DenoisingMode::Spacial);
    assert_eq!(held(&args), 0);
}

#[test]
fn explicit_radii_win_over_the_preset() {
    let args: NlmeansArgs = parsed(json!({
        "preset": "veryslow",
        "temporal_radius": 1,
        "search_radius": 3,
        "patch_radius": 2,
    }));

    let NlmeansAlgorithm::Fast(options) = nlmeans_algorithm(&args, PlaneGroup::Luma) else {
        panic!("nlmeans should run the fast variant");
    };

    assert_eq!(options.mode, DenoisingMode::Temporal { radius: 1 });
    assert_eq!(options.tuning.search_radius, Some(3));
    assert_eq!(options.tuning.patch_radius, Some(2));
    assert_eq!(held(&args), 1);
}

#[test]
fn per_plane_strength_wins_over_strength() {
    let args: NlmeansArgs = parsed(json!({ "strength": 1.5, "chroma_strength": 0.5 }));

    let NlmeansAlgorithm::Fast(luma) = nlmeans_algorithm(&args, PlaneGroup::Luma) else {
        panic!("nlmeans should run the fast variant");
    };
    let NlmeansAlgorithm::Fast(chroma) = nlmeans_algorithm(&args, PlaneGroup::Chroma) else {
        panic!("nlmeans should run the fast variant");
    };

    assert_eq!(luma.tuning.strength, Some(1.5));
    assert_eq!(chroma.tuning.strength, Some(0.5));
}

#[test]
fn per_plane_overrides_fall_back_to_shared() {
    assert_eq!(per_plane(PlaneGroup::Luma, Some(2), Some(3), Some(1)), Some(2));
    assert_eq!(per_plane(PlaneGroup::Luma, None, Some(3), Some(1)), Some(1));
    assert_eq!(per_plane(PlaneGroup::Chroma, Some(2), Some(3), Some(1)), Some(3));
    assert_eq!(per_plane(PlaneGroup::Chroma, Some(2), None, Some(1)), Some(1));
    assert_eq!(per_plane::<u32>(PlaneGroup::Chroma, Some(2), None, None), None);
}

#[test]
fn a_prefilter_is_parsed_with_av_denoise_syntax() {
    let args: NlmeansArgs = parsed(json!({ "prefilter": "bilateral:2.0,0.1" }));

    let NlmeansAlgorithm::Fast(options) = nlmeans_algorithm(&args, PlaneGroup::Luma) else {
        panic!("nlmeans should run the fast variant");
    };

    let expected = av_denoise_core::parse_prefilter("bilateral:2.0,0.1").expect("a valid prefilter");
    assert_eq!(options.prefilter, expected);
}

#[test]
fn a_bad_prefilter_is_refused_naming_the_stage() {
    let args: NlmeansArgs = parsed(json!({ "prefilter": "sharpen" }));

    let error = args.options(PlaneGroup::Luma).expect_err("should refuse");

    assert!(error.to_string().contains("av-denoise/nlmeans"), "{error}");
}

#[test]
fn nlmeans_hq_carries_sigma() {
    let args: NlmeansHqArgs = parsed(json!({ "sigma": 0.02, "sigma_scale": 1.3 }));

    let NlmeansAlgorithm::Hq(options) = nlmeans_algorithm(&args, PlaneGroup::Luma) else {
        panic!("nlmeans-hq should run the hq variant");
    };

    assert_eq!(options.hq.sigma_override, Some(0.02));
    assert_eq!(options.hq.sigma_scale, 1.3);
    assert_eq!(options.nlm.mode, DenoisingMode::Temporal { radius: 2 });
}

#[test]
fn nlmeans_hq_per_plane_sigma_scale_wins_over_shared() {
    let args: NlmeansHqArgs = parsed(json!({
        "sigma_scale": 1.2,
        "luma_sigma_scale": 1.5,
    }));

    let NlmeansAlgorithm::Hq(luma) = nlmeans_algorithm(&args, PlaneGroup::Luma) else {
        panic!("nlmeans-hq should run the hq variant");
    };
    let NlmeansAlgorithm::Hq(chroma) = nlmeans_algorithm(&args, PlaneGroup::Chroma) else {
        panic!("nlmeans-hq should run the hq variant");
    };

    assert_eq!(luma.hq.sigma_scale, 1.5);
    assert_eq!(chroma.hq.sigma_scale, 1.2);
}

#[test]
fn nlmeans_hq_chroma_sigma_scale_falls_back_to_default_on_luma() {
    let args: NlmeansHqArgs = parsed(json!({ "chroma_sigma_scale": 0.7 }));

    let NlmeansAlgorithm::Hq(luma) = nlmeans_algorithm(&args, PlaneGroup::Luma) else {
        panic!("nlmeans-hq should run the hq variant");
    };
    let NlmeansAlgorithm::Hq(chroma) = nlmeans_algorithm(&args, PlaneGroup::Chroma) else {
        panic!("nlmeans-hq should run the hq variant");
    };

    assert_eq!(luma.hq.sigma_scale, HqParams::default().sigma_scale);
    assert_eq!(chroma.hq.sigma_scale, 0.7);
}

#[test]
fn nlmeans_hq_flags_default_and_override() {
    let defaults = HqParams::default();
    let default_args: NlmeansHqArgs = parsed(json!({}));
    let NlmeansAlgorithm::Hq(default_options) = nlmeans_algorithm(&default_args, PlaneGroup::Luma) else {
        panic!("nlmeans-hq should run the hq variant");
    };

    assert_eq!(default_options.hq.auto_strength, defaults.auto_strength);
    assert_eq!(default_options.hq.noise_floor, defaults.noise_floor);
    assert_eq!(
        default_options.hq.temporal_confidence,
        defaults.temporal_confidence
    );

    let toggled: NlmeansHqArgs = parsed(json!({
        "auto_strength": !defaults.auto_strength,
        "noise_floor": !defaults.noise_floor,
        "temporal_confidence": !defaults.temporal_confidence,
    }));
    let NlmeansAlgorithm::Hq(options) = nlmeans_algorithm(&toggled, PlaneGroup::Luma) else {
        panic!("nlmeans-hq should run the hq variant");
    };

    assert_eq!(options.hq.auto_strength, !defaults.auto_strength);
    assert_eq!(options.hq.noise_floor, !defaults.noise_floor);
    assert_eq!(options.hq.temporal_confidence, !defaults.temporal_confidence);
}

#[test]
fn nlmeans_refuses_sigma() {
    let parsed: Result<NlmeansArgs, _> = serde_json::from_value(json!({ "sigma": 0.02 }));

    assert!(parsed.is_err());
}

#[test]
fn nl4d_radii_default_to_av_denoise() {
    let args: Nl4dArgs = parsed(json!({}));

    let options = nl4d_options(&args, PlaneGroup::Luma);

    let defaults = av_denoise_core::Nl4dOptions::default();
    assert_eq!(options.temporal_radius, defaults.temporal_radius);
    assert_eq!(options.spatial_radius, defaults.spatial_radius);
    assert!(!options.grain_data);
    assert_eq!(held(&args), 15);
}

#[test]
fn nl4d_holds_twice_its_radius_and_its_look_ahead() {
    let args: Nl4dArgs = parsed(json!({ "temporal_radius": 3 }));

    assert_eq!(held(&args), 18);
}

#[test]
fn nlmeans_hq_without_sigma_holds_what_the_engine_holds() {
    let args: NlmeansHqArgs = parsed(json!({}));

    let expected = engine_held(|geometry| {
        let nlm = NlmeansOptions {
            mode: DenoisingMode::Temporal { radius: 2 },
            ..NlmeansOptions::default()
        };
        let hq = NlmeansHqOptions {
            nlm,
            hq: HqParams::default(),
        };
        let algorithm = NlmeansAlgorithm::Hq(hq);

        EngineSpec::Nlmeans {
            luma: Some(algorithm),
            chroma: Some(algorithm),
            geometry,
        }
    });

    assert_eq!(held(&args), expected);
    assert_eq!(held(&args), 13);
}

#[test]
fn nl4d_without_sigma_holds_what_the_engine_holds() {
    let args: Nl4dArgs = parsed(json!({}));

    let expected = engine_held(|geometry| EngineSpec::Nl4d {
        luma: Some(Nl4dOptions::default()),
        chroma: Some(Nl4dOptions::default()),
        geometry,
    });

    assert_eq!(held(&args), expected);
}

#[test]
fn a_given_sigma_drops_the_look_ahead() {
    let nlmeans_hq: NlmeansHqArgs = parsed(json!({ "sigma": 0.02 }));
    let nl4d: Nl4dArgs = parsed(json!({ "sigma": 0.02 }));

    assert_eq!(held(&nlmeans_hq), 2);
    assert_eq!(held(&nl4d), 4);
}

#[test]
fn per_plane_lambda_wins_over_lambda() {
    let args: Nl4dArgs = parsed(json!({ "lambda_ht": 3.0, "luma_lambda_ht": 5.0 }));

    let luma = nl4d_options(&args, PlaneGroup::Luma);
    let chroma = nl4d_options(&args, PlaneGroup::Chroma);

    assert_eq!(luma.lambda_ht, Some(5.0));
    assert_eq!(chroma.lambda_ht, Some(3.0));
}

#[test]
fn nl4d_per_plane_sigma_scale_and_lambda_ht_scale_override_shared() {
    let args: Nl4dArgs = parsed(json!({
        "sigma_scale": 1.1,
        "luma_sigma_scale": 1.4,
        "lambda_ht_scale": 0.9,
        "chroma_lambda_ht_scale": 1.3,
    }));

    let luma = nl4d_options(&args, PlaneGroup::Luma);
    let chroma = nl4d_options(&args, PlaneGroup::Chroma);

    assert_eq!(luma.sigma_scale, 1.4);
    assert_eq!(chroma.sigma_scale, 1.1);
    assert_eq!(luma.lambda_ht_scale, 0.9);
    assert_eq!(chroma.lambda_ht_scale, 1.3);
}

#[test]
fn nl4d_per_plane_scales_fall_back_to_defaults_when_shared_is_unset() {
    let defaults = Nl4dOptions::default();
    let args: Nl4dArgs = parsed(json!({
        "chroma_sigma_scale": 0.8,
        "luma_lambda_ht_scale": 1.2,
    }));

    let luma = nl4d_options(&args, PlaneGroup::Luma);
    let chroma = nl4d_options(&args, PlaneGroup::Chroma);

    assert_eq!(luma.sigma_scale, defaults.sigma_scale);
    assert_eq!(chroma.sigma_scale, 0.8);
    assert_eq!(luma.lambda_ht_scale, 1.2);
    assert_eq!(chroma.lambda_ht_scale, defaults.lambda_ht_scale);
}

#[test]
fn nl4d_tuning_fields_default_and_override() {
    let defaults = Nl4dOptions::default();
    let default_args: Nl4dArgs = parsed(json!({}));
    let default_options = nl4d_options(&default_args, PlaneGroup::Luma);

    assert_eq!(default_options.c_min, defaults.c_min);
    assert_eq!(default_options.kaiser_beta, defaults.kaiser_beta);
    assert_eq!(default_options.frame_spectrum, defaults.frame_spectrum);
    assert_eq!(default_options.stabilize, None);
    assert_eq!(default_options.stabilize_smoothing, StabilizeSmoothing::OFF);

    let args: Nl4dArgs = parsed(json!({
        "c_min": 0.25,
        "kaiser_beta": 4.5,
        "frame_spectrum": !defaults.frame_spectrum,
    }));
    let options = nl4d_options(&args, PlaneGroup::Luma);

    assert_eq!(options.c_min, 0.25);
    assert_eq!(options.kaiser_beta, 4.5);
    assert_eq!(options.frame_spectrum, !defaults.frame_spectrum);
}

#[test]
fn nl4d_stabilize_strength_variants_and_aliases() {
    let cases = [
        ("off", None),
        ("verylow", Some(av_denoise_core::StabilizeStrength::VERY_LOW)),
        ("very_low", Some(av_denoise_core::StabilizeStrength::VERY_LOW)),
        ("low", Some(av_denoise_core::StabilizeStrength::LOW)),
        ("medium", Some(av_denoise_core::StabilizeStrength::MEDIUM)),
        ("high", Some(av_denoise_core::StabilizeStrength::HIGH)),
        ("veryhigh", Some(av_denoise_core::StabilizeStrength::VERY_HIGH)),
        ("very_high", Some(av_denoise_core::StabilizeStrength::VERY_HIGH)),
    ];

    for (raw, expected) in cases {
        let args: Nl4dArgs = parsed(json!({ "stabilize_strength": raw }));
        let options = nl4d_options(&args, PlaneGroup::Luma);
        assert_eq!(options.stabilize, expected, "variant {raw}");
    }

    let british: Nl4dArgs = parsed(json!({ "stabilise_strength": "high" }));
    let options = nl4d_options(&british, PlaneGroup::Luma);
    assert_eq!(options.stabilize, Some(av_denoise_core::StabilizeStrength::HIGH));

    let invalid: Result<Nl4dArgs, _> = serde_json::from_value(json!({ "stabilize_strength": "extreme" }));
    assert!(invalid.is_err());
}

#[test]
fn nl4d_stabilize_strength_numeric_levels_and_bounds() {
    for level in 1..=10u8 {
        let args: Nl4dArgs = parsed(json!({ "stabilize_strength": level }));
        let options = nl4d_options(&args, PlaneGroup::Luma);
        let expected = StabilizeStrength::new(level).expect("level in 1..=10 is valid");

        assert_eq!(options.stabilize, Some(expected), "level {level}");
    }

    for bad in [
        json!(0),
        json!(11),
        json!(-1),
        json!("0"),
        json!("6"),
        json!("extreme"),
    ] {
        let invalid: Result<Nl4dArgs, _> = serde_json::from_value(json!({ "stabilize_strength": bad }));
        assert!(invalid.is_err(), "expected {bad} to fail deserialization");
    }
}

#[test]
fn nl4d_stabilize_smoothing_variants_numeric_levels_and_aliases() {
    let named_cases = [
        ("off", StabilizeSmoothing::OFF),
        ("verylow", StabilizeSmoothing::VERY_LOW),
        ("very_low", StabilizeSmoothing::VERY_LOW),
        ("low", StabilizeSmoothing::LOW),
        ("medium", StabilizeSmoothing::MEDIUM),
        ("high", StabilizeSmoothing::HIGH),
        ("veryhigh", StabilizeSmoothing::VERY_HIGH),
        ("very_high", StabilizeSmoothing::VERY_HIGH),
    ];

    for (raw, expected) in named_cases {
        let args: Nl4dArgs = parsed(json!({
            "stabilize_strength": "medium",
            "stabilize_smoothing": raw,
        }));
        let options = nl4d_options(&args, PlaneGroup::Luma);

        assert_eq!(options.stabilize_smoothing, expected, "variant {raw}");
    }

    for level in 0..=10u8 {
        let args: Nl4dArgs = parsed(json!({
            "stabilize_strength": "medium",
            "stabilize_smoothing": level,
        }));
        let options = nl4d_options(&args, PlaneGroup::Luma);
        let expected = StabilizeSmoothing::new(level).expect("level in 0..=10 is valid");

        assert_eq!(options.stabilize_smoothing, expected, "level {level}");
    }

    let british: Nl4dArgs = parsed(json!({
        "stabilise_strength": "medium",
        "stabilise_smoothing": "high",
    }));
    let options = nl4d_options(&british, PlaneGroup::Luma);
    assert_eq!(options.stabilize_smoothing, StabilizeSmoothing::HIGH);

    for bad in [json!(11), json!(-1), json!("0"), json!("4"), json!("extreme")] {
        let invalid: Result<Nl4dArgs, _> = serde_json::from_value(json!({ "stabilize_smoothing": bad }));
        assert!(invalid.is_err(), "expected {bad} to fail deserialization");
    }
}

#[test]
fn nl4d_rejects_smoothing_when_stabilize_is_off_or_unset() {
    let caps = capabilities();
    let chosen = [Some(StreamFormat::Frames(yuv420()))];

    let invalid_cases = [
        json!({ "stabilize_smoothing": 1 }),
        json!({ "stabilize_smoothing": "low" }),
        json!({ "stabilize_strength": "off", "stabilize_smoothing": 1 }),
        json!({ "stabilize_strength": "off", "stabilize_smoothing": "low" }),
    ];

    for case in invalid_cases {
        let args: Nl4dArgs = parsed(case.clone());
        let option_error = args
            .options(PlaneGroup::Luma)
            .expect_err("enabled smoothing without stabilization should fail");
        assert!(
            option_error.to_string().contains("av-denoise/nl4d"),
            "{case}: {option_error}"
        );

        let produces_error = Denoise::<Nl4dArgs>::produces(&caps, &args, &chosen)
            .expect_err("produces should reject enabled smoothing without stabilization");
        assert!(
            produces_error.to_string().contains("av-denoise/nl4d"),
            "{case}: {produces_error}"
        );
    }

    let valid_cases = [
        json!({ "stabilize_smoothing": 0 }),
        json!({ "stabilize_smoothing": "off" }),
        json!({ "stabilize_strength": "off", "stabilize_smoothing": 0 }),
        json!({ "stabilize_strength": "off", "stabilize_smoothing": "off" }),
    ];

    for case in valid_cases {
        let args: Nl4dArgs = parsed(case.clone());
        let options = nl4d_options(&args, PlaneGroup::Luma);
        assert_eq!(options.stabilize, None, "{case}");
        assert_eq!(options.stabilize_smoothing, StabilizeSmoothing::OFF, "{case}");

        Denoise::<Nl4dArgs>::produces(&caps, &args, &chosen)
            .unwrap_or_else(|error| panic!("expected {case} to pass produces: {error}"));
    }
}

#[test]
fn nl4d_stabilize_adds_temporal_radius_to_held_frames() {
    let expected = engine_held(|geometry| {
        let options = Nl4dOptions {
            stabilize: Some(StabilizeStrength::MEDIUM),
            ..Nl4dOptions::default()
        };

        EngineSpec::Nl4d {
            luma: Some(options),
            chroma: Some(options),
            geometry,
        }
    });

    let without_sigma: Nl4dArgs = parsed(json!({ "stabilize_strength": 6 }));
    assert_eq!(held(&without_sigma), expected);
    assert_eq!(held(&without_sigma), 17);

    let with_sigma: Nl4dArgs = parsed(json!({ "sigma": 0.02, "stabilize_strength": 6 }));
    assert_eq!(held(&with_sigma), 6);
}

#[test]
fn nl4d_schema_accepts_numeric_named_and_british_aliases_via_registry() {
    let valid_cases = [
        json!({ "stabilize_strength": 1 }),
        json!({ "stabilize_strength": 10 }),
        json!({ "stabilize_strength": "off" }),
        json!({ "stabilize_strength": "verylow" }),
        json!({ "stabilize_strength": "very_low" }),
        json!({ "stabilize_strength": "veryhigh" }),
        json!({ "stabilize_strength": "very_high" }),
        json!({ "stabilize_strength": null }),
        json!({ "stabilise_strength": 1 }),
        json!({ "stabilise_strength": 10 }),
        json!({ "stabilise_strength": "off" }),
        json!({ "stabilise_strength": "verylow" }),
        json!({ "stabilise_strength": "very_low" }),
        json!({ "stabilise_strength": "veryhigh" }),
        json!({ "stabilise_strength": "very_high" }),
        json!({ "stabilise_strength": null }),
        json!({ "stabilize_smoothing": 0 }),
        json!({ "stabilize_smoothing": 10 }),
        json!({ "stabilize_smoothing": "off" }),
        json!({ "stabilize_smoothing": "very_low" }),
        json!({ "stabilize_smoothing": "very_high" }),
        json!({ "stabilize_smoothing": null }),
        json!({ "stabilise_smoothing": 0 }),
        json!({ "stabilise_smoothing": 10 }),
        json!({ "stabilise_smoothing": "off" }),
        json!({ "stabilise_smoothing": "very_low" }),
        json!({ "stabilise_smoothing": "very_high" }),
        json!({ "stabilise_smoothing": null }),
    ];

    for case in valid_cases {
        if let Err(error) = prepare_nl4d(case.clone()) {
            panic!("expected {case} to prepare cleanly, got {error:?}");
        }
    }
}

#[test]
fn nl4d_schema_and_serde_reject_invalid_bounds_floats_and_duplicate_aliases() {
    let schema_violations = [
        json!({ "stabilize_strength": 0 }),
        json!({ "stabilize_strength": 11 }),
        json!({ "stabilize_smoothing": 11 }),
        json!({ "stabilise_strength": 0 }),
        json!({ "stabilise_smoothing": 11 }),
        json!({ "stabilize_strength": "extreme" }),
        json!({ "unknown_field": true }),
    ];

    for case in schema_violations {
        let error = prepare_nl4d(case.clone())
            .err()
            .unwrap_or_else(|| panic!("expected {case} to fail schema validation"));
        assert!(
            matches!(
                error,
                BuildStageError::InvalidArgs {
                    source: ArgsError::SchemaViolations(_),
                    ..
                }
            ),
            "expected SchemaViolations for {case}, got {error:?}"
        );
    }

    let deserialize_errors = [
        json!({ "stabilize_strength": 6.0 }),
        json!({ "stabilize_smoothing": 0.0 }),
        json!({ "stabilize_strength": 6, "stabilise_strength": 6 }),
        json!({ "stabilize_smoothing": 2, "stabilise_smoothing": 2 }),
    ];

    for case in deserialize_errors {
        let error = prepare_nl4d(case.clone())
            .err()
            .unwrap_or_else(|| panic!("expected {case} to fail deserialization"));
        assert!(
            matches!(
                error,
                BuildStageError::InvalidArgs {
                    source: ArgsError::Deserialize(_),
                    ..
                }
            ),
            "expected Deserialize for {case}, got {error:?}"
        );
    }
}

#[test]
fn an_unset_lambda_stays_unset_for_av_denoise_to_resolve() {
    let args: Nl4dArgs = parsed(json!({}));

    let chroma = nl4d_options(&args, PlaneGroup::Chroma);

    assert_eq!(chroma.lambda_ht, None);
}

#[test]
fn nl4d_refuses_strength() {
    let parsed: Result<Nl4dArgs, _> = serde_json::from_value(json!({ "strength": 1.0 }));

    assert!(parsed.is_err());
}

#[test]
fn an_unknown_preset_is_refused() {
    let parsed: Result<NlmeansArgs, _> = serde_json::from_value(json!({ "preset": "ultra" }));

    assert!(parsed.is_err());
}

#[test]
fn every_engine_chunks_on_natural_scenes() {
    let chunked = Parallelism::chunk::<Scenes>(SceneRequest::natural());

    let nlmeans: NlmeansArgs = parsed(json!({}));
    let nlmeans_hq: NlmeansHqArgs = parsed(json!({}));
    let nl4d: Nl4dArgs = parsed(json!({}));

    assert_eq!(Denoise::<NlmeansArgs>::parallelism(&nlmeans), chunked);
    assert_eq!(Denoise::<NlmeansHqArgs>::parallelism(&nlmeans_hq), chunked);
    assert_eq!(Denoise::<Nl4dArgs>::parallelism(&nl4d), chunked);
}

#[test]
fn every_engine_asks_for_two_workers() {
    let nlmeans: NlmeansArgs = parsed(json!({}));
    let nlmeans_hq: NlmeansHqArgs = parsed(json!({}));
    let nl4d: Nl4dArgs = parsed(json!({}));

    assert_eq!(Denoise::<NlmeansArgs>::workers(&nlmeans), Some(2));
    assert_eq!(Denoise::<NlmeansHqArgs>::workers(&nlmeans_hq), Some(2));
    assert_eq!(Denoise::<Nl4dArgs>::workers(&nl4d), Some(2));
}
