use std::fs;

use av_toolbox_core::{FilterDefinition, Parallelism, StageDefinition, StageError};
use av_toolbox_cubek::aa::{NNEDI3_PACK, NNEDI3_WEIGHTS_FILE, Nnedi3Arguments};
use av_toolbox_gpu::{
    Capabilities,
    ColourInfo,
    Depth as BitDepth,
    ElementType,
    FormatSet,
    FrameFormat,
    FrameLayout,
    MaskFormat,
    Offered,
    OutputFormats,
    SampleFormat,
    StreamFormat,
    Subsampling,
};
use av_toolbox_models::Store;
use serde_json::json;
use tempfile::TempDir;

use crate::aa::Based;
use crate::aa::based::{BasedArgs, Eedi3Tuning, checked_frame_mask, planned};
use crate::aa::direction::Direction;
use crate::aa::nnedi3::Nnedi3Tuning;
use crate::aa::supersampler::{Eedi3SupersamplerArgs, SupersamplerArgs, SupersamplerPlan};
use crate::artcnn::ModelName;
use crate::cnn::PrecisionName;
use crate::sample_checks::{assert_integers_and_floats_accepted_and_mask_refused, capabilities_computing};

const STAGE: &str = "aa/based";

const DIRECTIONS: [&str; 3] = ["vertical", "horizontal", "both"];

fn args(value: serde_json::Value) -> BasedArgs {
    serde_json::from_value(value).expect("parses")
}

fn parse_error(value: serde_json::Value) -> String {
    let parsed = serde_json::from_value::<BasedArgs>(value);
    let error = parsed.expect_err("should be refused");

    error.to_string()
}

fn format(width: u32, height: u32, layout: FrameLayout, sample: SampleFormat) -> FrameFormat {
    FrameFormat {
        width,
        height,
        layout,
        sample,
        colour: ColourInfo::default(),
        frame_rate: None,
        field_order: None,
    }
}

fn grey(width: u32, height: u32) -> FrameFormat {
    format(width, height, FrameLayout::Grey, SampleFormat::U8)
}

fn yuv420(width: u32, height: u32) -> FrameFormat {
    let layout = FrameLayout::Yuv {
        subsampling: Subsampling::Yuv420,
    };

    format(width, height, layout, SampleFormat::U8)
}

fn capabilities() -> Capabilities {
    capabilities_computing(&[ElementType::F32, ElementType::F16])
}

fn mask_format(width: u32, height: u32) -> StreamFormat {
    StreamFormat::Mask(MaskFormat {
        frame_rate: None,
        width,
        height,
        sample: SampleFormat::U8,
        chroma: None,
    })
}

fn produces_with(
    value: serde_json::Value,
    input: FrameFormat,
    mask: Option<StreamFormat>,
) -> Result<OutputFormats, StageError> {
    let capabilities = capabilities();
    let parsed = args(value);
    let frames = Some(StreamFormat::Frames(input));

    Based::produces(&capabilities, &parsed, &[frames, mask])
}

fn produces(value: serde_json::Value, input: FrameFormat) -> Result<OutputFormats, StageError> {
    produces_with(value, input, None)
}

fn refusal(value: serde_json::Value, input: FrameFormat) -> String {
    let error = produces(value, input).expect_err("should be refused");

    error.to_string()
}

fn accepted(offered: StreamFormat) -> Result<FormatSet, StageError> {
    let capabilities = capabilities();
    let parsed = args(json!({}));
    let inputs = [Offered::Unknown];

    Based::accepts_input(&capabilities, &parsed, 0, offered, &inputs)
}

#[test]
fn the_defaults_match_based_aa() {
    let parsed = args(json!({}));

    assert_eq!(parsed.mask_thr, 60);
    assert!(parsed.edge_mask);
    assert_eq!(parsed.pscale, 0.0);
    assert_eq!(parsed.supersampler, None);
    assert_eq!(parsed.model, None);
    assert_eq!(parsed.precision, None);
    assert!(parsed.postfilter);
    assert_eq!(parsed.direction, Direction::Both);
    assert_eq!(parsed.eedi3.alpha, 0.125);
    assert_eq!(parsed.eedi3.beta, 0.25);
    assert_eq!(parsed.eedi3.gamma, 40.0);
    assert_eq!(parsed.eedi3.nrad, 2);
    assert_eq!(parsed.eedi3.mdis, 20);
    assert_eq!(parsed.eedi3.vcheck, 2);
    assert_eq!(parsed.eedi3.vthresh, [12.0, 24.0, 4.0]);

    let input = yuv420(16, 16);
    let frames = Some(StreamFormat::Frames(input));
    let capabilities = capabilities();
    let store = Store::from_environment();
    let plan = planned(&capabilities, &parsed, &[frames, None], &store).expect("planned");

    assert_eq!(
        plan.supersampler,
        SupersamplerPlan::Artcnn {
            model: ModelName::R8f64,
            precision: PrecisionName::F16,
        }
    );

    let accepted = produces(json!({}), input);
    assert!(accepted.is_ok());
}

#[test]
fn an_eedi3_object_keeps_the_defaults_it_does_not_name() {
    let parsed = args(json!({ "eedi3": { "alpha": 0.3, "mdis": 10 } }));

    let expected = Eedi3Tuning {
        alpha: 0.3,
        mdis: 10,
        ..Eedi3Tuning::default()
    };
    assert_eq!(parsed.eedi3, expected);
}

#[test]
fn out_of_range_arguments_are_refused() {
    let cases = [
        (
            json!({ "mask_thr": 256 }),
            "needs mask_thr between 0 and 255",
            "got 256",
        ),
        (
            json!({ "pscale": -0.1 }),
            "needs pscale between 0 and 1",
            "got -0.1",
        ),
        (
            json!({ "pscale": 1.1 }),
            "needs pscale between 0 and 1",
            "got 1.1",
        ),
        (
            json!({ "eedi3": { "alpha": -0.1 } }),
            "needs alpha of 0 or between 1e-30 and 1",
            "got -0.1",
        ),
        (
            json!({ "eedi3": { "alpha": 1.1, "beta": 0 } }),
            "needs alpha of 0 or between 1e-30 and 1",
            "got 1.1",
        ),
        (
            json!({ "eedi3": { "alpha": 0, "beta": 1.1 } }),
            "needs beta of 0 or between 1e-30 and 1",
            "got 1.1",
        ),
        (
            json!({ "eedi3": { "alpha": 0.6, "beta": 0.5 } }),
            "needs alpha and beta to add up to at most 1",
            "got 1.1",
        ),
        (
            json!({ "eedi3": { "gamma": -1 } }),
            "needs gamma between 0 and 1e30",
            "got -1.0",
        ),
        (
            json!({ "eedi3": { "gamma": 2e30 } }),
            "needs gamma between 0 and 1e30",
            "got 2e30",
        ),
        (
            json!({ "eedi3": { "nrad": 4 } }),
            "needs nrad between 0 and 3",
            "got 4",
        ),
        (
            json!({ "eedi3": { "mdis": 0 } }),
            "needs mdis between 1 and 40",
            "got 0",
        ),
        (
            json!({ "eedi3": { "mdis": 41 } }),
            "needs mdis between 1 and 40",
            "got 41",
        ),
        (
            json!({ "eedi3": { "vcheck": 4 } }),
            "needs vcheck between 0 and 3",
            "got 4",
        ),
        (
            json!({ "eedi3": { "vthresh": [0, 24, 4] } }),
            "needs a finite vthresh[0] of at least 1e-30",
            "got 0.0",
        ),
        (
            json!({ "eedi3": { "vthresh": [12, 0, 4] } }),
            "needs a finite vthresh[1] of at least 1e-30",
            "got 0.0",
        ),
        (
            json!({ "eedi3": { "vthresh": [12, 24, 1e-31] } }),
            "needs a finite vthresh[2] of at least 1e-30",
            "got 1e-31",
        ),
    ];

    for (value, fragment, expected) in cases {
        let input = grey(16, 16);
        let message = refusal(value, input);

        assert!(message.contains(STAGE), "{message}");
        assert!(message.contains(fragment), "{message}");
        assert!(message.ends_with(expected), "{message}");
    }
}

#[test]
fn the_range_bounds_are_accepted() {
    let cases = [
        json!({ "mask_thr": 0, "pscale": 0 }),
        json!({ "mask_thr": 255, "pscale": 1 }),
        json!({ "eedi3": { "alpha": 0.5, "beta": 0.5, "gamma": 0, "nrad": 0, "mdis": 1, "vcheck": 0 } }),
        json!({ "eedi3": { "gamma": 1e30, "nrad": 3, "mdis": 40, "vcheck": 3 } }),
    ];

    for value in cases {
        let input = grey(16, 16);
        let accepted = produces(value.clone(), input);

        assert!(accepted.is_ok(), "{value}");
    }
}

#[test]
fn an_unknown_model_or_precision_is_refused() {
    let model = parse_error(json!({ "model": "r4f32" }));
    let precision = parse_error(json!({ "precision": "f8" }));

    assert!(model.contains("unknown variant `r4f32`"), "{model}");
    assert!(precision.contains("unknown variant `f8`"), "{precision}");
}

#[test]
fn hp_and_planes_inside_eedi3_are_refused() {
    let hp = parse_error(json!({ "eedi3": { "hp": false } }));
    let planes = parse_error(json!({ "eedi3": { "planes": ["y"] } }));

    assert!(hp.contains("unknown field `hp`"), "{hp}");
    assert!(planes.contains("unknown field `planes`"), "{planes}");
}

#[test]
fn an_unknown_argument_and_planes_are_refused() {
    let unknown = parse_error(json!({ "mask_threshold": 60 }));
    let planes = parse_error(json!({ "planes": ["y"] }));

    assert!(unknown.contains("unknown field `mask_threshold`"), "{unknown}");
    assert!(planes.contains("unknown field `planes`"), "{planes}");
}

#[test]
fn an_eedi3_vthresh_of_the_wrong_length_is_refused() {
    let message = parse_error(json!({ "eedi3": { "vthresh": [12, 24] } }));

    assert!(message.contains(STAGE), "{message}");
    assert!(message.contains("needs vthresh of 3 numbers"), "{message}");
    assert!(message.contains("got 2"), "{message}");
}

#[test]
fn edge_mask_false_with_a_bound_mask_is_refused() {
    let input = yuv420(16, 16);
    let mask = Some(mask_format(16, 16));

    let error = produces_with(json!({ "edge_mask": false }), input, mask).expect_err("nothing to merge");
    let without_mask = produces(json!({ "edge_mask": false }), input);
    let with_edge_mask = produces_with(json!({}), input, mask);

    let message = error.to_string();
    assert!(message.contains(STAGE), "{message}");
    assert!(message.contains("needs edge_mask = true"), "{message}");
    assert!(message.ends_with("got false"), "{message}");
    assert!(without_mask.is_ok());
    assert!(with_edge_mask.is_ok());
}

#[test]
fn a_mask_of_another_size_is_refused() {
    let input = yuv420(16, 16);
    let small = Some(mask_format(8, 4));

    let error = produces_with(json!({}), input, small).expect_err("too small");
    let message = error.to_string();

    assert!(message.contains(STAGE), "{message}");
    assert!(message.contains("got 8x4"), "{message}");
}

#[test]
fn the_stage_runs_as_a_single_instance() {
    let parsed = args(json!({}));

    assert_eq!(Based::parallelism(&parsed), Parallelism::Stream);
}

#[test]
fn grey_and_yuv_are_accepted_and_keep_their_layout() {
    let ten_bit = SampleFormat::U16 { depth: BitDepth::TEN };
    let sixteen_bit = SampleFormat::U16 {
        depth: BitDepth::SIXTEEN,
    };
    let layouts = [
        FrameLayout::Grey,
        FrameLayout::Yuv {
            subsampling: Subsampling::Yuv420,
        },
        FrameLayout::Yuv {
            subsampling: Subsampling::Yuv422,
        },
        FrameLayout::Yuv {
            subsampling: Subsampling::Yuv444,
        },
    ];

    for layout in layouts {
        for sample in [SampleFormat::U8, ten_bit, sixteen_bit] {
            let input = format(16, 16, layout, sample);
            let offered = StreamFormat::Frames(input);

            let accepted_set = accepted(offered).expect("accepted");
            let outputs = produces(json!({}), input).expect("valid");
            let chosen = outputs.samples.preferences()[0];
            let output = outputs.template.with_sample(chosen);

            let float = FrameFormat {
                sample: SampleFormat::F32,
                ..input
            };

            assert!(accepted_set.accepts(sample), "{layout} {sample}");
            assert_eq!(output, StreamFormat::Frames(float), "{layout} {sample}");
        }
    }
}

#[test]
fn rgb_and_chroma_layouts_are_refused() {
    let chroma = FrameLayout::Chroma {
        subsampling: Subsampling::Yuv420,
    };
    let layouts = [
        (FrameLayout::Rgb, "not rgb frames"),
        (chroma, "not chroma (4:2:0) frames"),
    ];

    for (layout, name) in layouts {
        let input = format(16, 16, layout, SampleFormat::U8);
        let offered = StreamFormat::Frames(input);

        let accept_error = accepted(offered).expect_err("the layout is refused");
        let produce_message = refusal(json!({}), input);

        for message in [accept_error.to_string(), produce_message] {
            assert!(message.contains(STAGE), "{message}");
            assert!(message.ends_with(name), "{message}");
        }
    }
}

#[test]
fn floats_are_accepted_and_a_mask_on_the_input_refused() {
    let frame_format = |layout, sample| format(16, 16, layout, sample);

    assert_integers_and_floats_accepted_and_mask_refused(STAGE, FrameLayout::Grey, frame_format, accepted);
}

#[test]
fn the_output_is_f32_for_every_input() {
    let sixteen_bit = SampleFormat::U16 {
        depth: BitDepth::SIXTEEN,
    };
    let eight_bit = yuv420(16, 16);
    let mask = Some(mask_format(16, 16));
    let inputs = [
        (eight_bit, None),
        (eight_bit, mask),
        (format(16, 16, FrameLayout::Grey, sixteen_bit), None),
        (format(16, 16, FrameLayout::Grey, SampleFormat::F32), None),
    ];

    for (input, bound) in inputs {
        let outputs = produces_with(json!({}), input, bound).expect("valid");

        assert_eq!(
            outputs.samples,
            FormatSet::of([SampleFormat::F32]),
            "{}",
            input.sample
        );
    }
}

#[test]
fn odd_luma_sizes_are_accepted_in_every_direction() {
    let sizes = [grey(63, 45), grey(2, 2), grey(3, 5)];

    for direction in DIRECTIONS {
        for input in sizes {
            let accepted = produces(json!({ "direction": direction }), input);

            assert!(accepted.is_ok(), "{direction} {}x{}", input.width, input.height);
        }
    }
}

#[test]
fn a_luma_plane_under_2_in_either_dimension_is_refused() {
    let cases = [(grey(1, 16), "1x16"), (grey(16, 1), "16x1"), (grey(1, 1), "1x1")];

    for direction in DIRECTIONS {
        for (input, found) in cases {
            let message = refusal(json!({ "direction": direction }), input);
            let size = format!("got {found}");

            assert!(message.contains(STAGE), "{message}");
            assert!(
                message.contains("needs a luma plane of at least 2x2"),
                "{message}"
            );
            assert!(message.ends_with(&size), "{message}");
        }
    }
}

/// Doubled, a 32768 by 16384 luma plane needs more backpointer words than a `u32` indexes at `mdis` 40.
#[test]
fn a_luma_plane_too_large_to_index_once_doubled_is_refused() {
    let large = grey(32768, 16384);

    for direction in DIRECTIONS {
        let value = json!({ "direction": direction, "eedi3": { "mdis": 40 } });
        let message = refusal(value, large);
        let named_direction = format!("with mdis 40 and direction {direction}");

        assert!(message.contains(STAGE), "{message}");
        assert!(message.contains(&named_direction), "{message}");
        assert!(message.ends_with("got 32768x16384"), "{message}");
    }

    let nearer = produces(json!({ "direction": "vertical", "eedi3": { "mdis": 1 } }), large);
    assert!(nearer.is_ok());
}

#[test]
fn f16_without_f16_arithmetic_is_refused_suggesting_f32() {
    let capabilities = capabilities_computing(&[ElementType::F32]);
    let frames = Some(StreamFormat::Frames(grey(16, 16)));
    let f16 = args(json!({ "precision": "f16" }));
    let f32 = args(json!({ "precision": "f32" }));

    let error = Based::produces(&capabilities, &f16, &[frames, None]).expect_err("no f16 arithmetic");
    let with_f32 = Based::produces(&capabilities, &f32, &[frames, None]);

    let message = error.to_string();
    assert!(message.contains(STAGE), "{message}");
    assert!(message.contains("precision f16"), "{message}");
    assert!(message.ends_with("Use precision = \"f32\""), "{message}");
    assert!(with_f32.is_ok());
}

#[test]
fn a_missing_model_names_the_pull_command() {
    let root = tempfile::tempdir().expect("a temp dir");
    let path = root.path().to_path_buf();
    let store = Store::new(path, "v0.1.0");
    let capabilities = capabilities();
    let parsed = args(json!({ "model": "r16f96" }));
    let frames = Some(StreamFormat::Frames(grey(16, 16)));

    let error =
        planned(&capabilities, &parsed, &[frames, None], &store).expect_err("R16F96 is not installed");
    let message = error.to_string();

    assert!(message.contains(STAGE), "{message}");
    assert!(message.contains("model = \"r16f96\""), "{message}");
    assert!(message.contains("ArtCNN_R16F96.bin"), "{message}");
    assert!(message.contains("av-toolbox pull artcnn"), "{message}");
}

#[test]
fn the_builtin_model_is_planned_without_a_store() {
    let root = tempfile::tempdir().expect("a temp dir");
    let path = root.path().to_path_buf();
    let store = Store::new(path, "v0.1.0");
    let capabilities = capabilities();
    let parsed = args(json!({}));
    let input = grey(16, 16);
    let frames = Some(StreamFormat::Frames(input));

    let plan = planned(&capabilities, &parsed, &[frames, None], &store).expect("planned");

    assert_eq!(plan.input, input);
    assert!(!plan.masked);
}

#[test]
fn a_frame_without_its_bound_mask_is_refused() {
    let error = checked_frame_mask(true, None).expect_err("the mask is bound");
    let unbound = checked_frame_mask(false, None).expect("no mask is bound");

    let message = error.to_string();
    assert!(message.contains(STAGE), "{message}");
    assert!(
        message.ends_with("was handed a frame without its mask"),
        "{message}"
    );
    assert!(unbound.is_none());
}

#[test]
fn a_bound_mask_is_planned() {
    let capabilities = capabilities();
    let parsed = args(json!({}));
    let frames = Some(StreamFormat::Frames(yuv420(16, 16)));
    let mask = Some(mask_format(16, 16));
    let store = Store::from_environment();

    let plan = planned(&capabilities, &parsed, &[frames, mask], &store).expect("planned");

    assert!(plan.masked);
}

#[test]
fn supersampler_artcnn_defaults_and_overrides_parse_and_plan() {
    let capabilities = capabilities();
    let frames = Some(StreamFormat::Frames(grey(16, 16)));
    let store = Store::from_environment();

    let default_artcnn = args(json!({ "supersampler": { "kind": "artcnn" } }));
    assert_eq!(
        default_artcnn.supersampler,
        Some(SupersamplerArgs::Artcnn {
            model: ModelName::R8f64,
            precision: PrecisionName::F16,
        })
    );

    let default_plan = planned(&capabilities, &default_artcnn, &[frames, None], &store).expect("planned");
    assert_eq!(
        default_plan.supersampler,
        SupersamplerPlan::Artcnn {
            model: ModelName::R8f64,
            precision: PrecisionName::F16,
        }
    );

    let f32_artcnn = args(json!({
        "supersampler": { "kind": "artcnn", "model": "r8f64", "precision": "f32" }
    }));
    let f32_plan = planned(&capabilities, &f32_artcnn, &[frames, None], &store).expect("planned");
    assert_eq!(
        f32_plan.supersampler,
        SupersamplerPlan::Artcnn {
            model: ModelName::R8f64,
            precision: PrecisionName::F32,
        }
    );

    let r16f96_artcnn = args(json!({
        "supersampler": { "kind": "artcnn", "model": "r16f96", "precision": "f32" }
    }));
    assert_eq!(
        r16f96_artcnn.supersampler,
        Some(SupersamplerArgs::Artcnn {
            model: ModelName::R16f96,
            precision: PrecisionName::F32,
        })
    );
}

#[test]
fn supersampler_eedi3_defaults_match_aa_eedi3() {
    let parsed = args(json!({ "supersampler": { "kind": "eedi3" } }));
    let expected = Eedi3SupersamplerArgs {
        alpha: 0.2,
        beta: 0.25,
        gamma: 20.0,
        nrad: 2,
        mdis: 20,
        vcheck: 2,
        vthresh: [32.0, 64.0, 4.0],
    };

    assert_eq!(parsed.supersampler, Some(SupersamplerArgs::Eedi3(expected)));

    let custom = args(json!({ "supersampler": { "kind": "eedi3", "alpha": 0.3, "mdis": 12 } }));
    let expected_custom = Eedi3SupersamplerArgs {
        alpha: 0.3,
        mdis: 12,
        ..Eedi3SupersamplerArgs::default()
    };

    assert_eq!(
        custom.supersampler,
        Some(SupersamplerArgs::Eedi3(expected_custom))
    );
}

#[test]
fn supersampler_conflicts_with_top_level_model_or_precision() {
    let cases = [
        (
            json!({ "model": "r8f64", "supersampler": { "kind": "artcnn" } }),
            "model",
        ),
        (
            json!({ "precision": "f32", "supersampler": { "kind": "artcnn" } }),
            "precision",
        ),
        (
            json!({ "model": "r8f64", "precision": "f32", "supersampler": { "kind": "artcnn" } }),
            "model and precision",
        ),
        (
            json!({ "model": "r8f64", "supersampler": { "kind": "eedi3" } }),
            "model",
        ),
        (
            json!({ "precision": "f32", "supersampler": { "kind": "eedi3" } }),
            "precision",
        ),
        (
            json!({ "model": "r8f64", "precision": "f32", "supersampler": { "kind": "eedi3" } }),
            "model and precision",
        ),
    ];

    for (value, field_name) in cases {
        let message = refusal(value, grey(16, 16));

        assert!(message.contains(STAGE), "{message}");
        assert!(message.contains("supersampler"), "{message}");
        assert!(message.contains(field_name), "{message}");
    }
}

#[test]
fn supersampler_eedi3_plans_without_f16_or_artcnn_weights() {
    let root = tempfile::tempdir().expect("a temp dir");
    let path = root.path().to_path_buf();
    let store = Store::new(path, "v0.1.0");
    let capabilities = capabilities_computing(&[ElementType::F32]);
    let parsed = args(json!({ "supersampler": { "kind": "eedi3" } }));
    let input = grey(16, 16);
    let frames = Some(StreamFormat::Frames(input));

    let plan = planned(&capabilities, &parsed, &[frames, None], &store).expect("planned");

    assert_eq!(plan.input, input);
    assert!(matches!(plan.supersampler, SupersamplerPlan::Eedi3(_)));
}

#[test]
fn supersampler_eedi3_out_of_range_arguments_and_unknown_fields_are_refused() {
    let cases = [
        (
            json!({ "supersampler": { "kind": "eedi3", "alpha": -0.1 } }),
            "needs alpha of 0 or between 1e-30 and 1",
            "got -0.1",
        ),
        (
            json!({ "supersampler": { "kind": "eedi3", "alpha": 0.6, "beta": 0.5 } }),
            "needs alpha and beta to add up to at most 1",
            "got 1.1",
        ),
        (
            json!({ "supersampler": { "kind": "eedi3", "mdis": 0 } }),
            "needs mdis between 1 and 40",
            "got 0",
        ),
        (
            json!({ "supersampler": { "kind": "eedi3", "mdis": 41 } }),
            "needs mdis between 1 and 40",
            "got 41",
        ),
        (
            json!({ "supersampler": { "kind": "eedi3", "vcheck": 4 } }),
            "needs vcheck between 0 and 3",
            "got 4",
        ),
        (
            json!({ "supersampler": { "kind": "eedi3", "vthresh": [0, 64, 4] } }),
            "needs a finite vthresh[0] of at least 1e-30",
            "got 0.0",
        ),
    ];

    for (value, fragment, expected) in cases {
        let message = refusal(value, grey(16, 16));

        assert!(message.contains(STAGE), "{message}");
        assert!(message.contains(fragment), "{message}");
        assert!(message.ends_with(expected), "{message}");
    }

    let wrong_vthresh = parse_error(json!({ "supersampler": { "kind": "eedi3", "vthresh": [32, 64] } }));
    assert!(wrong_vthresh.contains(STAGE), "{wrong_vthresh}");
    assert!(
        wrong_vthresh.contains("needs vthresh of 3 numbers"),
        "{wrong_vthresh}"
    );

    let unknown_field = parse_error(json!({ "supersampler": { "kind": "eedi3", "planes": ["y"] } }));
    assert!(
        unknown_field.contains("unknown field `planes`"),
        "{unknown_field}"
    );

    let unknown_kind = parse_error(json!({ "supersampler": { "kind": "lanczos" } }));
    assert!(
        unknown_kind.contains("unknown variant `lanczos`"),
        "{unknown_kind}"
    );
}

#[test]
fn supersampler_eedi3_refuses_planes_under_4x4() {
    let refused = [(grey(3, 16), "3x16"), (grey(16, 3), "16x3"), (grey(2, 2), "2x2")];
    for (input, found) in refused {
        let message = refusal(json!({ "supersampler": { "kind": "eedi3" } }), input);
        let size = format!("got {found}");

        assert!(message.contains(STAGE), "{message}");
        assert!(
            message.contains("needs a luma plane of at least 4x4 for EEDI3 supersampling"),
            "{message}"
        );
        assert!(message.ends_with(&size), "{message}");
    }

    let accepted = produces(json!({ "supersampler": { "kind": "eedi3" } }), grey(4, 4));
    assert!(accepted.is_ok());
}

#[test]
fn supersampler_eedi3_refuses_planes_too_large_to_index_on_either_axis() {
    let large = grey(32768, 16384);
    let value = json!({
        "direction": "vertical",
        "eedi3": { "mdis": 1 },
        "supersampler": { "kind": "eedi3", "mdis": 40 },
    });
    let message = refusal(value, large);

    assert!(message.contains(STAGE), "{message}");
    assert!(
        message.contains("small enough for EEDI3 supersampling with mdis 40"),
        "{message}"
    );
    assert!(message.ends_with("got 32768x16384"), "{message}");

    let swapped = grey(16384, 32768);
    let value_swapped = json!({
        "direction": "horizontal",
        "eedi3": { "mdis": 1 },
        "supersampler": { "kind": "eedi3", "mdis": 40 },
    });
    let swapped_message = refusal(value_swapped, swapped);

    assert!(swapped_message.contains(STAGE), "{swapped_message}");
    assert!(
        swapped_message.contains("small enough for EEDI3 supersampling with mdis 40"),
        "{swapped_message}"
    );
    assert!(swapped_message.ends_with("got 16384x32768"), "{swapped_message}");
}

fn store_with_nnedi3_weights() -> (TempDir, Store) {
    let root = tempfile::tempdir().expect("a temp dir");
    let store = Store::new(root.path().to_path_buf(), "v0.1.0");
    let pack_dir = store.pack_dir("v0.1.0", NNEDI3_PACK);
    fs::create_dir_all(&pack_dir).expect("create pack dir");
    let weights_path = pack_dir.join(NNEDI3_WEIGHTS_FILE);
    fs::write(&weights_path, []).expect("write placeholder weights");

    (root, store)
}

#[test]
fn supersampler_nnedi3_defaults_and_overrides_parse() {
    let parsed = args(json!({ "supersampler": { "kind": "nnedi3" } }));
    let expected = Nnedi3Tuning {
        nsize: 0,
        nns: 4,
        qual: 2,
        etype: 0,
        pscrn: 4,
    };

    assert_eq!(parsed.supersampler, Some(SupersamplerArgs::Nnedi3(expected)));

    let custom = args(json!({
        "supersampler": { "kind": "nnedi3", "nsize": 4, "nns": 2, "qual": 1 }
    }));
    let expected_custom = Nnedi3Tuning {
        nsize: 4,
        nns: 2,
        qual: 1,
        ..Nnedi3Tuning::default()
    };

    assert_eq!(
        custom.supersampler,
        Some(SupersamplerArgs::Nnedi3(expected_custom))
    );

    let (_root, store) = store_with_nnedi3_weights();
    let capabilities = capabilities();
    let frames = Some(StreamFormat::Frames(grey(16, 16)));
    let plan = planned(&capabilities, &custom, &[frames, None], &store).expect("planned");

    assert_eq!(
        plan.supersampler,
        SupersamplerPlan::Nnedi3(Nnedi3Arguments {
            nsize: 4,
            nns: 2,
            qual: 1,
            etype: 0,
            pscrn: 4,
        })
    );
}

#[test]
fn supersampler_nnedi3_conflicts_with_top_level_model_or_precision() {
    let cases = [
        (
            json!({ "model": "r8f64", "supersampler": { "kind": "nnedi3" } }),
            "model",
        ),
        (
            json!({ "precision": "f32", "supersampler": { "kind": "nnedi3" } }),
            "precision",
        ),
        (
            json!({ "model": "r8f64", "precision": "f32", "supersampler": { "kind": "nnedi3" } }),
            "model and precision",
        ),
    ];

    for (value, field_name) in cases {
        let message = refusal(value, grey(16, 16));

        assert!(message.contains(STAGE), "{message}");
        assert!(message.contains("supersampler"), "{message}");
        assert!(message.contains(field_name), "{message}");
    }
}

#[test]
fn supersampler_nnedi3_out_of_range_arguments_and_unknown_fields_are_refused() {
    let (_root, store) = store_with_nnedi3_weights();
    let capabilities = capabilities();
    let frames = Some(StreamFormat::Frames(grey(16, 16)));
    let cases = [
        (
            json!({ "supersampler": { "kind": "nnedi3", "nsize": 7 } }),
            "needs nsize between 0 and 6",
            "got 7",
        ),
        (
            json!({ "supersampler": { "kind": "nnedi3", "nns": 5 } }),
            "needs nns between 0 and 4",
            "got 5",
        ),
        (
            json!({ "supersampler": { "kind": "nnedi3", "qual": 0 } }),
            "needs qual between 1 and 2",
            "got 0",
        ),
        (
            json!({ "supersampler": { "kind": "nnedi3", "qual": 3 } }),
            "needs qual between 1 and 2",
            "got 3",
        ),
        (
            json!({ "supersampler": { "kind": "nnedi3", "etype": 2 } }),
            "needs etype between 0 and 1",
            "got 2",
        ),
        (
            json!({ "supersampler": { "kind": "nnedi3", "pscrn": 5 } }),
            "needs pscrn between 0 and 4",
            "got 5",
        ),
    ];

    for (value, fragment, expected) in cases {
        let parsed = args(value);
        let error = planned(&capabilities, &parsed, &[frames, None], &store).expect_err("should be refused");
        let message = error.to_string();

        assert!(message.contains(STAGE), "{message}");
        assert!(message.contains(fragment), "{message}");
        assert!(message.ends_with(expected), "{message}");
    }

    let unknown_field = parse_error(json!({ "supersampler": { "kind": "nnedi3", "planes": ["y"] } }));
    assert!(
        unknown_field.contains("unknown field `planes`"),
        "{unknown_field}"
    );
}

#[test]
fn supersampler_nnedi3_missing_weights_names_pull_command() {
    let root = tempfile::tempdir().expect("a temp dir");
    let path = root.path().to_path_buf();
    let store = Store::new(path, "v0.1.0");
    let capabilities = capabilities();
    let parsed = args(json!({ "supersampler": { "kind": "nnedi3" } }));
    let frames = Some(StreamFormat::Frames(grey(16, 16)));

    let error = planned(&capabilities, &parsed, &[frames, None], &store).expect_err("missing NNEDI3 weights");
    let message = error.to_string();

    assert!(message.contains(STAGE), "{message}");
    assert!(message.contains(NNEDI3_WEIGHTS_FILE), "{message}");
    assert!(message.contains("av-toolbox pull nnedi3"), "{message}");
}

#[test]
fn supersampler_nnedi3_plans_without_f16_or_artcnn_weights() {
    let (_root, store) = store_with_nnedi3_weights();
    let capabilities = capabilities_computing(&[ElementType::F32]);
    let parsed = args(json!({ "supersampler": { "kind": "nnedi3" } }));

    for input in [grey(2, 2), grey(16, 16)] {
        let frames = Some(StreamFormat::Frames(input));
        let plan = planned(&capabilities, &parsed, &[frames, None], &store).expect("planned");

        assert_eq!(plan.input, input);
        assert!(matches!(plan.supersampler, SupersamplerPlan::Nnedi3(_)));
    }
}
