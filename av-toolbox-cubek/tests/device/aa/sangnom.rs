use av_toolbox_cubek::aa::{
    SangnomBothPlanes,
    SangnomPlanes,
    sangnom_aaf,
    sangnom_field,
    sangnom_fields,
    sangnom_max,
    sangnom_scratch,
};
use av_toolbox_cubek::testing::{SANGNOM_FIXTURES, assert_same_plane, reference_sangnom_field};

use crate::support::{backend, empty, plane, read_f32, upload_f32};

fn on_device(input: &[f32], width: u32, height: u32, aaf: f32, max: f32) -> [Vec<f32>; 2] {
    let backend = backend();
    let client = backend.client();
    let bytes = size_of_val(input);
    let smoothed_bytes = sangnom_scratch(width, height);

    let input_buffer = upload_f32(client, input);
    let smoothed = empty(client, smoothed_bytes);
    let outputs = [empty(client, bytes), empty(client, bytes)];

    for (offset, output) in outputs.iter().enumerate() {
        let planes = SangnomPlanes {
            input: plane(&input_buffer, width, height),
            output: plane(output, width, height),
            smoothed: &smoothed,
        };
        sangnom_field(client, planes, offset as u32, aaf, max).expect("sangnom_field should succeed");
    }

    outputs.map(|output| read_f32(client, &output))
}

fn scramble(column: u32, row: u32) -> u32 {
    let mut state = column.wrapping_mul(0x9e37_79b1) ^ row.wrapping_mul(0x85eb_ca77);
    state ^= state >> 15;
    state = state.wrapping_mul(0x2c1b_3c6d);
    state ^= state >> 12;

    state
}

fn assert_matches_reference(input: &[f32], width: u32, height: u32, aaf: f32, max: f32, label: &str) {
    let [pass0, pass1] = on_device(input, width, height, aaf, max);
    let expected_pass0 = reference_sangnom_field(input, width, height, 0, aaf, max);
    let expected_pass1 = reference_sangnom_field(input, width, height, 1, aaf, max);

    let label_pass0 = format!("{label} at offset 0");
    let label_pass1 = format!("{label} at offset 1");
    assert_same_plane(&pass0, &expected_pass0, width, &label_pass0);
    assert_same_plane(&pass1, &expected_pass1, width, &label_pass1);
}

#[test]
fn every_fixture_matches_on_the_device() {
    for fixture in &SANGNOM_FIXTURES {
        let width = fixture.setting("width");
        let height = fixture.setting("height");
        let bits = fixture.setting("bits");
        let aa = fixture.setting("aa");
        let aaf = sangnom_aaf(aa, bits);
        let max = sangnom_max(bits);
        let input = fixture.input_plane();
        let expected_pass0 = fixture.pass0_plane();
        let expected_pass1 = fixture.pass1_plane();

        let [pass0, pass1] = on_device(&input, width, height, aaf, max);

        let label_pass0 = format!("{} at offset 0", fixture.name);
        let label_pass1 = format!("{} at offset 1", fixture.name);
        assert_same_plane(&pass0, &expected_pass0, width, &label_pass0);
        assert_same_plane(&pass1, &expected_pass1, width, &label_pass1);
    }
}

#[test]
fn a_wide_plane_matches_the_reference() {
    let width = 3840;
    let height = 6;
    let mut input = Vec::new();
    for row in 0..height {
        for column in 0..width {
            let band = (column + 3 * row) / 5 % 2;
            let base = if band == 0 { 40 } else { 200 };
            let noise = scramble(column, row) % 41;
            let value = (base + noise - 20).min(255);
            input.push(value as f32);
        }
    }

    let aaf = sangnom_aaf(48, 8);

    assert_matches_reference(&input, width, height, aaf, 255.0, "3840x6");
}

#[test]
fn a_ten_bit_pass_may_exceed_the_peak() {
    let width = 256;
    let height = 256;
    let mut input = Vec::new();
    for row in 0..height {
        for column in 0..width {
            let curve = (column * column + 3 * row) / 11;
            let value = if curve % 2 == 0 { 0.0 } else { 1023.0 };
            input.push(value);
        }
    }

    let aaf = sangnom_aaf(128, 10);
    let [pass0, pass1] = on_device(&input, width, height, aaf, 65535.0);
    let expected_pass0 = reference_sangnom_field(&input, width, height, 0, aaf, 65535.0);
    let expected_pass1 = reference_sangnom_field(&input, width, height, 1, aaf, 65535.0);

    let above_peak = pass0
        .iter()
        .chain(&pass1)
        .filter(|value| **value > 1023.0)
        .count();

    assert_same_plane(&pass0, &expected_pass0, width, "10-bit at offset 0");
    assert_same_plane(&pass1, &expected_pass1, width, "10-bit at offset 1");
    assert!(
        above_peak > 0,
        "the plane should push some samples above the peak"
    );
}

#[test]
fn a_two_row_plane_copies_each_kept_row() {
    let width = 7;
    let height = 2;
    let input: Vec<f32> = (0..width * height)
        .map(|index| (scramble(index, 0) % 256) as f32)
        .collect();

    let aaf = sangnom_aaf(48, 8);

    assert_matches_reference(&input, width, height, aaf, 255.0, "7x2");
}

#[test]
fn strip_boundary_widths_match_the_reference() {
    let height = 120;
    let aaf = sangnom_aaf(48, 8);

    for width in [16u32, 112, 113, 300] {
        let mut input = Vec::with_capacity((width * height) as usize);
        for row in 0..height {
            for column in 0..width {
                let band = (column + 2 * row) / 7 % 2;
                let base = if band == 0 { 32 } else { 210 };
                let noise = scramble(column, row) % 35;
                let value = (base + noise).min(255);
                input.push(value as f32);
            }
        }

        let label = format!("{width}x{height} strip boundary");
        assert_matches_reference(&input, width, height, aaf, 255.0, &label);
    }
}

#[test]
#[should_panic(expected = "the smoothed scratch holds 860 bytes, expected 864")]
fn an_undersized_scratch_is_refused() {
    let backend = backend();
    let client = backend.client();
    let width = 8;
    let height = 6;
    let samples = (width * height) as usize;
    let input_values = vec![0.0; samples];
    let needed = sangnom_scratch(width, height);
    let short_bytes = needed - size_of::<f32>();

    let input = upload_f32(client, &input_values);
    let output = empty(client, samples * size_of::<f32>());
    let smoothed = empty(client, short_bytes);

    let planes = SangnomPlanes {
        input: plane(&input, width, height),
        output: plane(&output, width, height),
        smoothed: &smoothed,
    };
    let _ = sangnom_field(client, planes, 0, 63.0, 255.0);
}

#[test]
fn paired_sangnom_fields_matches_single_field_passes() {
    let backend = backend();
    let client = backend.client();
    let aaf = sangnom_aaf(48, 8);
    let max = 255.0;

    for (width, height) in [
        (1u32, 120u32),
        (3, 120),
        (17, 120),
        (64, 120),
        (201, 120),
        (300, 120),
    ] {
        let mut input = Vec::with_capacity((width * height) as usize);
        for row in 0..height {
            for column in 0..width {
                let band = (column + 2 * row) / 5 % 2;
                let base = if band == 0 { 30 } else { 215 };
                let noise = scramble(column, row) % 31;
                let value = (base + noise).min(255);
                input.push(value as f32);
            }
        }

        let [single0, single1] = on_device(&input, width, height, aaf, max);
        let bytes = size_of_val(input.as_slice());
        let smoothed_bytes = sangnom_scratch(width, height);

        let input_buffer = upload_f32(client, &input);
        let even_output = empty(client, bytes);
        let odd_output = empty(client, bytes);
        let even_smoothed = empty(client, smoothed_bytes);
        let odd_smoothed = empty(client, smoothed_bytes);

        let planes = SangnomBothPlanes {
            input: plane(&input_buffer, width, height),
            even_output: plane(&even_output, width, height),
            odd_output: plane(&odd_output, width, height),
            even_smoothed: &even_smoothed,
            odd_smoothed: &odd_smoothed,
        };
        sangnom_fields(client, planes, aaf, max).expect("sangnom_fields should succeed");

        let paired0 = read_f32(client, &even_output);
        let paired1 = read_f32(client, &odd_output);
        let label0 = format!("{width}x{height} paired offset 0");
        let label1 = format!("{width}x{height} paired offset 1");
        assert_same_plane(&paired0, &single0, width, &label0);
        assert_same_plane(&paired1, &single1, width, &label1);

        let expected0 = reference_sangnom_field(&input, width, height, 0, aaf, max);
        let expected1 = reference_sangnom_field(&input, width, height, 1, aaf, max);
        assert_same_plane(&paired0, &expected0, width, &label0);
        assert_same_plane(&paired1, &expected1, width, &label1);
    }
}
