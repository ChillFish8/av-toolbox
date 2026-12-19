use av_toolbox_cubek::aa::{NNEDI3_PACK, NNEDI3_WEIGHTS_FILE, Nnedi3Arguments, PreparedNnedi3Weights};
use av_toolbox_cubek::testing::{
    Nnedi3MatchSummary,
    assert_nnedi3_merge_matches,
    reference_nnedi3_fields,
    transposed_plane,
};
use av_toolbox_gpu::{Depth, FrameFormat, SampleFormat};
use av_toolbox_models::Store;
use serde_json::json;

use super::{
    DIRECTIONS,
    decoded,
    grey,
    largest_vertical_step,
    one_sample_diagonal,
    scramble,
    sixteen_bit,
    yuv420,
    yuv422,
};
use crate::support::{
    ROUND_TRIP,
    assert_codes_within,
    code_bits,
    encoded,
    run_masked_into_codes,
    run_once,
    shared_planes,
    split_mask,
    ten_bit,
    uniform_mask,
    widened,
};

const STAGE: &str = "aa/nnedi3";

const WIDTH: u32 = 64;

const HEIGHT: u32 = 48;

fn installed_weights() -> Option<Vec<u8>> {
    let store = Store::from_environment();
    let found = store.find(NNEDI3_PACK, NNEDI3_WEIGHTS_FILE);

    match found {
        Ok(located) => {
            let bytes = located.read().expect("the NNEDI3 weights read");
            Some(bytes.into_owned())
        },
        Err(missing) => {
            println!("{NNEDI3_WEIGHTS_FILE} is not installed, so the stage is not run: {missing}");
            None
        },
    }
}

fn twelve_bit() -> SampleFormat {
    SampleFormat::U16 { depth: Depth::TWELVE }
}

fn aliased_lines(width: u32, height: u32, sample: SampleFormat) -> Vec<u16> {
    let bits = code_bits(sample);
    let scale = 1u32 << (bits - 8);

    (0..width * height)
        .map(|index| {
            let column = index % width;
            let row = index / width;
            let shallow_row = height / 4 + column / 3;
            let steep_column = width / 4 + row / 3;
            let on_shallow = row >= shallow_row && row < shallow_row + 2;
            let on_steep = column >= steep_column && column < steep_column + 2;
            let texture = scramble(column, row) % 12;
            let value = match (on_shallow, on_steep) {
                (true, _) => 220,
                (false, true) => 180,
                (false, false) => 40 + texture,
            };

            (value * scale) as u16
        })
        .collect()
}

fn line_planes(format: &FrameFormat) -> Vec<Vec<u16>> {
    format
        .channels()
        .iter()
        .map(|channel| {
            let (width, height) = format.channel_dimensions(*channel).expect("a listed channel");
            aliased_lines(width, height, format.sample)
        })
        .collect()
}

fn stage_arguments(format: &FrameFormat, direction: &str) -> serde_json::Value {
    let planes: Vec<String> = format
        .channels()
        .iter()
        .map(|channel| channel.to_string().to_lowercase())
        .collect();

    json!({
        "planes": planes,
        "direction": direction,
    })
}

fn run_stage(format: FrameFormat, values: &[Vec<u16>], direction: &str) -> Vec<Vec<u16>> {
    let planes = encoded(&format, values);
    let args = stage_arguments(&format, direction);
    let filtered = run_once(STAGE, format, format, args, &planes);

    decoded(&format, &filtered)
}

fn check_direction(
    summary: &mut Nnedi3MatchSummary,
    format: FrameFormat,
    values: &[Vec<u16>],
    prepared: &PreparedNnedi3Weights,
    direction: &str,
) {
    let found = run_stage(format, values, direction);
    let inputs = if direction == "both" {
        run_stage(format, values, "vertical")
    } else {
        values.to_vec()
    };

    let channels = format.channels();
    for (index, channel) in channels.iter().enumerate() {
        let (width, height) = format.channel_dimensions(*channel).expect("a listed channel");
        let label = format!("{} {} {direction} {channel:?}", format.layout, format.sample);
        let input_f32 = widened(&inputs[index]);
        let found_f32 = widened(&found[index]);

        let case_summary = if direction == "vertical" {
            let reference = reference_nnedi3_fields(&input_f32, width, height, prepared);
            assert_nnedi3_merge_matches(&found_f32, &reference, width, &label)
        } else {
            let turned_input = transposed_plane(&input_f32, width, height);
            let turned_found = transposed_plane(&found_f32, width, height);
            let reference = reference_nnedi3_fields(&turned_input, height, width, prepared);
            assert_nnedi3_merge_matches(&turned_found, &reference, height, &label)
        };

        summary.accumulate(case_summary);
    }
}

#[test]
fn nnedi3_vertical_horizontal_and_both_match_reference() {
    let Some(bytes) = installed_weights() else {
        return;
    };

    let arguments = Nnedi3Arguments::default();
    let mut summary = Nnedi3MatchSummary::default();

    let worked_width = 16u32;
    let worked_height = 8u32;
    let worked_plane: Vec<u16> = (0..worked_width * worked_height)
        .map(|index| {
            let col = index % worked_width;
            let row = index / worked_width;
            if col >= 2 * row + 3 { 200 } else { 40 }
        })
        .collect();
    let worked_format = grey(worked_width, worked_height, SampleFormat::U8);
    let prepared_8 =
        PreparedNnedi3Weights::parse_and_prepare(&bytes, &arguments, 8).expect("8-bit NNEDI3 weights parse");
    check_direction(
        &mut summary,
        worked_format,
        &[worked_plane],
        &prepared_8,
        "vertical",
    );

    let depths = [SampleFormat::U8, ten_bit(), twelve_bit(), sixteen_bit()];
    for sample in depths {
        let bits = code_bits(sample);
        let prepared =
            PreparedNnedi3Weights::parse_and_prepare(&bytes, &arguments, bits).expect("NNEDI3 weights parse");
        let format = grey(WIDTH, HEIGHT, sample);
        let values = [aliased_lines(WIDTH, HEIGHT, sample)];

        for direction in DIRECTIONS {
            check_direction(&mut summary, format, &values, &prepared, direction);
        }
    }

    for format in [
        yuv420(WIDTH, HEIGHT, SampleFormat::U8),
        yuv422(WIDTH, HEIGHT, ten_bit()),
    ] {
        let bits = code_bits(format.sample);
        let prepared =
            PreparedNnedi3Weights::parse_and_prepare(&bytes, &arguments, bits).expect("NNEDI3 weights parse");
        let values = line_planes(&format);

        for direction in DIRECTIONS {
            check_direction(&mut summary, format, &values, &prepared, direction);
        }
    }

    summary.assert_rates("aa/nnedi3 reference sweep");
}

#[test]
fn nnedi3_masked_merge_limits_change_to_mask() {
    let Some(_bytes) = installed_weights() else {
        return;
    };

    for sample in [SampleFormat::U8, ten_bit()] {
        let format = yuv420(WIDTH, HEIGHT, sample);
        let values = line_planes(&format);
        let planes = encoded(&format, &values);
        let args = json!({ "planes": ["y", "u", "v"] });
        let bits = code_bits(sample);

        let zero_mask = uniform_mask(&format, 0);
        let zero_out = run_masked_into_codes(STAGE, format, args.clone(), &planes, zero_mask, bits);
        for (plane, codes) in zero_out.iter().enumerate() {
            let input = widened(&values[plane]);
            let label = format!("zero mask {sample} plane {plane}");
            assert_codes_within(codes, &input, ROUND_TRIP, &label);
        }

        let half_mask = split_mask(&format);
        let half_out = run_masked_into_codes(STAGE, format, args, &planes, half_mask, bits);
        let y_input = widened(&values[0]);
        let mut left_changed = false;

        for row in 0..HEIGHT {
            for col in 0..WIDTH {
                let index = (row * WIDTH + col) as usize;
                let diff = (half_out[0][index] - y_input[index]).abs();
                if col >= WIDTH / 2 {
                    assert!(
                        diff <= ROUND_TRIP,
                        "{sample} unmasked sample ({row}, {col}) changed by {diff}"
                    );
                } else if diff > 1.0 {
                    left_changed = true;
                }
            }
        }

        assert!(left_changed, "{sample} masked half did not change");
    }
}

#[test]
fn nnedi3_unselected_planes_pass_through_unchanged() {
    let Some(_bytes) = installed_weights() else {
        return;
    };

    let format = yuv420(WIDTH, HEIGHT, SampleFormat::U8);
    let shared = shared_planes(STAGE, format, json!({ "planes": ["y"] }));

    assert_eq!(shared, vec![false, true, true]);
}

#[test]
fn nnedi3_smooths_jagged_diagonal_step() {
    let Some(_bytes) = installed_weights() else {
        return;
    };

    let width = 32;
    let height = 24;
    let format = grey(width, height, SampleFormat::U8);
    let values = one_sample_diagonal(width, height);
    let plane_values = [values.clone()];
    let planes = encoded(&format, &plane_values);
    let before = largest_vertical_step(&values, width);

    for direction in ["vertical", "both"] {
        let args = json!({ "direction": direction });
        let filtered = run_once(STAGE, format, format, args, &planes);
        let found = decoded(&format, &filtered);
        let after = largest_vertical_step(&found[0], width);

        assert!(
            after < before,
            "{direction} leaves a step of {after}, the input's was {before}"
        );
    }
}
