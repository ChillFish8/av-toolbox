use std::fs;

use av_toolbox_core::{FilterDefinition, Parallelism, StageDefinition, StageError};
use av_toolbox_cubek::aa::{NNEDI3_PACK, NNEDI3_WEIGHTS_FILE};
use av_toolbox_gpu::{
    Capabilities,
    ColourInfo,
    Depth as BitDepth,
    FrameFormat,
    FrameLayout,
    MaskFormat,
    Offered,
    SampleFormat,
    StreamFormat,
    Subsampling,
    default_accelerators,
};
use av_toolbox_models::Store;
use serde_json::json;
use tempfile::TempDir;

use crate::aa::Nnedi3;
use crate::aa::direction::Direction;
use crate::aa::nnedi3::{Nnedi3Args, Nnedi3Plan, Nnedi3Tuning, planned};
use crate::sample_checks::assert_integers_and_floats_accepted_and_mask_refused;

const STAGE: &str = "aa/nnedi3";

const TEST_TAG: &str = "v0.1.0";

fn args(value: serde_json::Value) -> Nnedi3Args {
    serde_json::from_value(value).expect("parses")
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
    let accelerator = default_accelerators()[0];

    Capabilities::builder(accelerator)
        .subgroup_size(32)
        .max_workgroup_invocations(1024)
        .max_workgroups([65535, 65535, 65535])
        .build()
}

fn mask_format(width: u32, height: u32, sample: SampleFormat) -> StreamFormat {
    StreamFormat::Mask(MaskFormat {
        frame_rate: None,
        width,
        height,
        sample,
        chroma: None,
    })
}

fn store_with_weights() -> (TempDir, Store) {
    let root = tempfile::tempdir().expect("a temp dir");
    let store = Store::new(root.path().to_path_buf(), TEST_TAG);
    let pack_dir = store.pack_dir(TEST_TAG, NNEDI3_PACK);
    fs::create_dir_all(&pack_dir).expect("create pack dir");
    let weights_path = pack_dir.join(NNEDI3_WEIGHTS_FILE);
    fs::write(&weights_path, []).expect("write placeholder weights");

    (root, store)
}

fn plan_with_store(
    value: serde_json::Value,
    input: FrameFormat,
    mask: Option<StreamFormat>,
    store: &Store,
) -> Result<Nnedi3Plan, StageError> {
    let parsed = args(value);
    let chosen = [Some(StreamFormat::Frames(input)), mask];

    planned(&parsed, &chosen, store)
}

fn plan_ok(value: serde_json::Value, input: FrameFormat) -> Result<Nnedi3Plan, StageError> {
    let (_root, store) = store_with_weights();

    plan_with_store(value, input, None, &store)
}

fn refusal(value: serde_json::Value, input: FrameFormat) -> String {
    let error = plan_ok(value, input).expect_err("should be refused");

    error.to_string()
}

#[test]
fn the_defaults_match_nnedi3_on_the_first_plane_in_both_directions() {
    let parsed = args(json!({}));

    assert_eq!(parsed.nsize, 0);
    assert_eq!(parsed.nns, 4);
    assert_eq!(parsed.qual, 2);
    assert_eq!(parsed.etype, 0);
    assert_eq!(parsed.pscrn, 4);
    assert_eq!(parsed.planes, None);
    assert_eq!(parsed.direction, Direction::Both);

    let tuning: Nnedi3Tuning = serde_json::from_value(json!({})).expect("tuning parses");
    assert_eq!(tuning, Nnedi3Tuning::default());
    assert_eq!(parsed.tuning(), tuning);

    let input = yuv420(16, 16);
    let accepted = plan_ok(json!({}), input);
    assert!(accepted.is_ok());
}

#[test]
fn out_of_range_arguments_are_refused() {
    let cases = [
        (json!({ "nsize": 7 }), "needs nsize between 0 and 6", "got 7"),
        (json!({ "nns": 5 }), "needs nns between 0 and 4", "got 5"),
        (json!({ "qual": 0 }), "needs qual between 1 and 2", "got 0"),
        (json!({ "qual": 3 }), "needs qual between 1 and 2", "got 3"),
        (json!({ "etype": 2 }), "needs etype between 0 and 1", "got 2"),
        (json!({ "pscrn": 5 }), "needs pscrn between 0 and 4", "got 5"),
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
fn range_bounds_are_accepted() {
    let cases = [
        json!({ "nsize": 0, "nns": 0, "qual": 1, "etype": 0, "pscrn": 0 }),
        json!({ "nsize": 6, "nns": 4, "qual": 2, "etype": 1, "pscrn": 4 }),
        json!({ "pscrn": 1 }),
        json!({ "pscrn": 2 }),
        json!({ "pscrn": 3 }),
    ];

    for value in cases {
        let input = grey(16, 16);
        let accepted = plan_ok(value.clone(), input);
        assert!(accepted.is_ok(), "{value}");
    }
}

#[test]
fn unknown_arguments_are_refused() {
    let parsed = serde_json::from_value::<Nnedi3Args>(json!({ "field": 0 }));
    let error = parsed.expect_err("field is not an argument");
    let message = error.to_string();
    assert!(message.contains("field"), "{message}");

    let parsed_tuning = serde_json::from_value::<Nnedi3Tuning>(json!({ "dh": true }));
    let tuning_error = parsed_tuning.expect_err("dh is not an argument");
    let tuning_message = tuning_error.to_string();
    assert!(tuning_message.contains("dh"), "{tuning_message}");
}

#[test]
fn odd_height_is_refused_vertically_but_not_horizontally() {
    let input = grey(16, 15);

    let vertical = refusal(json!({ "direction": "vertical" }), input);
    let horizontal = plan_ok(json!({ "direction": "horizontal" }), input);
    let both = refusal(json!({ "direction": "both" }), input);

    assert!(vertical.contains(STAGE), "{vertical}");
    assert!(vertical.contains("even height"), "{vertical}");
    assert!(vertical.contains("direction vertical"), "{vertical}");
    assert!(vertical.ends_with("got 15"), "{vertical}");
    assert!(horizontal.is_ok());
    assert!(both.contains("even height"), "{both}");
    assert!(both.contains("direction both"), "{both}");
}

#[test]
fn odd_width_is_refused_horizontally_but_not_vertically() {
    let input = grey(15, 16);

    let horizontal = refusal(json!({ "direction": "horizontal" }), input);
    let vertical = plan_ok(json!({ "direction": "vertical" }), input);
    let both = refusal(json!({ "direction": "both" }), input);

    assert!(horizontal.contains(STAGE), "{horizontal}");
    assert!(horizontal.contains("even width"), "{horizontal}");
    assert!(horizontal.contains("direction horizontal"), "{horizontal}");
    assert!(horizontal.ends_with("got 15"), "{horizontal}");
    assert!(vertical.is_ok());
    assert!(both.contains("even width"), "{both}");
    assert!(both.contains("direction both"), "{both}");
}

#[test]
fn tiny_planes_are_accepted() {
    let vertical = plan_ok(json!({ "direction": "vertical" }), grey(1, 2));
    let horizontal = plan_ok(json!({ "direction": "horizontal" }), grey(2, 1));
    let both = plan_ok(json!({ "direction": "both" }), grey(2, 2));

    assert!(vertical.is_ok());
    assert!(horizontal.is_ok());
    assert!(both.is_ok());
}

#[test]
fn plane_too_large_to_index_is_refused() {
    let huge = grey(65536, 65536);

    let message = refusal(json!({ "direction": "vertical" }), huge);

    assert!(message.contains(STAGE), "{message}");
    assert!(message.contains("plane Y"), "{message}");
    assert!(message.ends_with("got 65536x65536"), "{message}");
}

#[test]
fn missing_weights_names_pull_command() {
    let root = tempfile::tempdir().expect("a temp dir");
    let store = Store::new(root.path().to_path_buf(), TEST_TAG);
    let input = grey(16, 16);

    let error = plan_with_store(json!({}), input, None, &store).expect_err("weights are missing");
    let message = error.to_string();

    assert!(message.contains(STAGE), "{message}");
    assert!(message.contains(NNEDI3_WEIGHTS_FILE), "{message}");
    assert!(message.contains("av-toolbox pull nnedi3"), "{message}");
}

#[test]
fn present_weights_plan_cleanly_across_layouts_depths_and_mask() {
    let (_root, store) = store_with_weights();
    let depths = [
        SampleFormat::U8,
        SampleFormat::U16 { depth: BitDepth::TEN },
        SampleFormat::U16 {
            depth: BitDepth::TWELVE,
        },
        SampleFormat::U16 {
            depth: BitDepth::SIXTEEN,
        },
    ];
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
        FrameLayout::Rgb,
    ];

    for layout in layouts {
        for sample in depths {
            let input = format(16, 16, layout, sample);
            let unmasked = plan_with_store(json!({}), input, None, &store);
            assert!(unmasked.is_ok(), "{layout} {sample}");

            let mask = Some(mask_format(16, 16, SampleFormat::U8));
            let masked = plan_with_store(json!({}), input, mask, &store);
            assert!(masked.is_ok(), "masked {layout} {sample}");
        }
    }
}

#[test]
fn mask_of_another_size_is_refused() {
    let (_root, store) = store_with_weights();
    let input = yuv420(16, 16);
    let small = Some(mask_format(8, 4, SampleFormat::U8));

    let error = plan_with_store(json!({}), input, small, &store).expect_err("too small");
    let message = error.to_string();

    assert!(message.contains(STAGE), "{message}");
    assert!(message.contains("8x4"), "{message}");
}

#[test]
fn floats_are_accepted_and_a_mask_on_the_input_refused() {
    let capabilities = capabilities();
    let parsed = args(json!({}));
    let inputs = [Offered::Unknown];
    let layout = FrameLayout::Yuv {
        subsampling: Subsampling::Yuv420,
    };
    let frame_format = |layout, sample| format(16, 16, layout, sample);
    let accepted = |offered| Nnedi3::accepts_input(&capabilities, &parsed, 0, offered, &inputs);

    assert_integers_and_floats_accepted_and_mask_refused(STAGE, layout, frame_format, accepted);
}

#[test]
fn parallelism_is_frame() {
    let parsed = args(json!({}));

    assert_eq!(Nnedi3::parallelism(&parsed), Parallelism::Frame);
}
