use av_toolbox_core::FilterDefinition;
use av_toolbox_cubek::rgvs::RepairMode;
use av_toolbox_gpu::{
    Capabilities,
    ColourInfo,
    Depth as BitDepth,
    FrameFormat,
    FrameLayout,
    Offered,
    SampleFormat,
    StreamFormat,
    Subsampling,
    default_accelerators,
};
use serde_json::json;

use crate::dehalo::EdgeClean;
use crate::dehalo::edge_clean::{EdgeCleanArgs, edge_clean_params};
use crate::sample_checks::assert_integers_and_floats_accepted_and_mask_refused;

fn args(value: serde_json::Value) -> EdgeCleanArgs {
    serde_json::from_value(value).expect("parses")
}

fn refusal(value: serde_json::Value) -> String {
    let parsed = args(value);
    let error = edge_clean_params(&parsed, SampleFormat::U8).expect_err("should be refused");

    error.to_string()
}

fn format(layout: FrameLayout, sample: SampleFormat) -> FrameFormat {
    FrameFormat {
        width: 16,
        height: 8,
        layout,
        sample,
        colour: ColourInfo::default(),
        frame_rate: None,
        field_order: None,
    }
}

fn yuv420() -> FrameFormat {
    let layout = FrameLayout::Yuv {
        subsampling: Subsampling::Yuv420,
    };

    format(layout, SampleFormat::U8)
}

fn capabilities() -> Capabilities {
    let accelerator = default_accelerators()[0];

    Capabilities::builder(accelerator)
        .subgroup_size(32)
        .max_workgroup_invocations(1024)
        .max_workgroups([65535, 65535, 65535])
        .build()
}

#[test]
fn the_defaults_are_havsfuncs() {
    let parsed = args(json!({}));
    let params = edge_clean_params(&parsed, SampleFormat::U8).expect("valid");

    assert_eq!(params.strength, 10);
    assert!(params.rep);
    assert_eq!(params.rmode, RepairMode::Seventeen);
    assert!(!params.smode);
    assert!(!params.hot);
    assert_eq!(parsed.planes, None);
}

#[test]
fn strength_above_the_limit_is_refused() {
    let message = refusal(json!({ "strength": 251 }));

    assert!(
        message.contains("dehalo/edge_clean") && message.contains("strength") && message.contains("251"),
        "{message}"
    );
}

#[test]
fn unknown_repair_modes_are_refused() {
    let cases = [
        (json!({ "rmode": 0 }), "0"),
        (json!({ "rmode": 3 }), "3"),
        (json!({ "rmode": 25 }), "25"),
    ];

    for (value, expected) in cases {
        let message = refusal(value);

        assert!(
            message.contains("dehalo/edge_clean") && message.contains("rmode") && message.contains(expected),
            "{message}"
        );
    }
}

#[test]
fn every_supported_repair_mode_is_accepted() {
    let cases = [
        (1, RepairMode::One),
        (2, RepairMode::Two),
        (13, RepairMode::Thirteen),
        (17, RepairMode::Seventeen),
        (24, RepairMode::TwentyFour),
    ];

    for (number, mode) in cases {
        let parsed = args(json!({ "rmode": number }));
        let params = edge_clean_params(&parsed, SampleFormat::U8).expect("valid");

        assert_eq!(params.rmode, mode);
    }
}

#[test]
fn the_output_is_f32_for_every_input() {
    let capabilities = capabilities();
    let parsed = args(json!({}));
    let ten_bit = SampleFormat::U16 { depth: BitDepth::TEN };
    let chroma = FrameLayout::Chroma {
        subsampling: Subsampling::Yuv420,
    };
    let inputs = [
        yuv420(),
        format(FrameLayout::Grey, ten_bit),
        format(chroma, ten_bit),
        format(FrameLayout::Grey, SampleFormat::F32),
    ];

    for input in inputs {
        let offered = StreamFormat::Frames(input);
        let chosen = [Some(offered)];
        let outputs = EdgeClean::produces(&capabilities, &parsed, &chosen).expect("valid");
        let sample = outputs.samples.preferences()[0];
        let output = outputs.template.with_sample(sample);

        let float = FrameFormat {
            sample: SampleFormat::F32,
            ..input
        };

        assert_eq!(output, StreamFormat::Frames(float));
    }
}

#[test]
fn floats_are_accepted_and_masks_refused() {
    let capabilities = capabilities();
    let parsed = args(json!({}));
    let inputs = [Offered::Unknown];
    let layout = FrameLayout::Yuv {
        subsampling: Subsampling::Yuv420,
    };
    let accepted = |offered| EdgeClean::accepts_input(&capabilities, &parsed, 0, offered, &inputs);

    assert_integers_and_floats_accepted_and_mask_refused("dehalo/edge_clean", layout, format, accepted);
}

#[test]
fn a_plane_the_layout_lacks_is_refused_through_produces() {
    let capabilities = capabilities();
    let parsed = args(json!({ "planes": ["u"] }));
    let input = format(FrameLayout::Grey, SampleFormat::U8);
    let chosen = [Some(StreamFormat::Frames(input))];

    let error = EdgeClean::produces(&capabilities, &parsed, &chosen).expect_err("should be refused");

    assert!(error.to_string().contains("dehalo/edge_clean"));
}
