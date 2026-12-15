use av_toolbox_cubek::depth::{Element, Source};
use av_toolbox_cubek::matrix::SampleRange;
use av_toolbox_cubek::testing::reference_narrow;
use av_toolbox_cubek::values::{
    FloatCodes,
    codes_to_float,
    float_to_codes,
    float_to_whole_codes,
    narrow,
    offset,
    widen,
};

use crate::support::{
    assert_close,
    backend,
    empty,
    from_bytes,
    plane,
    read_f32,
    read_u8,
    to_bytes,
    upload_f32,
    upload_u8,
};

fn run_widen(input: &[u16], element: Element) -> Vec<f32> {
    let backend = backend();
    let client = backend.client();
    let bytes = to_bytes(input, element);
    let samples = input.len() as u32;
    let output_bytes = input.len() * size_of::<f32>();

    let input_buffer = upload_u8(client, &bytes);
    let output_buffer = empty(client, output_bytes);
    let input_plane = plane(&input_buffer, samples, 1);
    let output_plane = plane(&output_buffer, samples, 1);
    widen(client, input_plane, output_plane, element).expect("widen should succeed");

    read_f32(client, &output_buffer)
}

fn run_narrow(input: &[f32], element: Element, peak: f32) -> Vec<u16> {
    let backend = backend();
    let client = backend.client();
    let samples = input.len() as u32;
    let sample_bytes = match element {
        Element::U8 => 1,
        Element::U16 => 2,
    };
    let output_bytes = input.len() * sample_bytes;

    let input_buffer = upload_f32(client, input);
    let output_buffer = empty(client, output_bytes);
    let input_plane = plane(&input_buffer, samples, 1);
    let output_plane = plane(&output_buffer, samples, 1);
    narrow(client, input_plane, output_plane, element, peak).expect("narrow should succeed");

    let read = read_u8(client, &output_buffer, output_bytes);
    from_bytes(&read, element)
}

#[test]
fn widening_keeps_every_code_value() {
    let eight_bit: Vec<u16> = (0..256).collect();
    let ten_bit: Vec<u16> = (0..1024).collect();

    for (values, element) in [(eight_bit, Element::U8), (ten_bit, Element::U16)] {
        let widened = run_widen(&values, element);
        let expected: Vec<f32> = values.iter().map(|value| f32::from(*value)).collect();

        assert_eq!(widened, expected);
    }
}

#[test]
fn narrowing_rounds_and_clamps_like_the_reference() {
    let values = vec![-3.0, 0.0, 0.49, 0.5, 1.5, 254.4, 254.5, 255.0, 300.0, 1022.6];

    for (element, peak) in [(Element::U8, 255.0), (Element::U16, 1023.0)] {
        let narrowed = run_narrow(&values, element, peak);
        let expected = reference_narrow(&values, peak);

        assert_eq!(narrowed, expected, "peak {peak}");
    }
}

fn run_offset(input: &[f32], amount: f32) -> Vec<f32> {
    let backend = backend();
    let client = backend.client();
    let samples = input.len() as u32;
    let output_bytes = size_of_val(input);

    let input_buffer = upload_f32(client, input);
    let output_buffer = empty(client, output_bytes);
    let input_plane = plane(&input_buffer, samples, 1);
    let output_plane = plane(&output_buffer, samples, 1);
    offset(client, input_plane, output_plane, amount).expect("offset should succeed");

    read_f32(client, &output_buffer)
}

#[test]
fn offsetting_adds_the_amount_to_every_sample() {
    let values = vec![-0.5, -0.25, 0.0, 0.125, 0.5];

    for amount in [0.5, -0.5] {
        let offsetted = run_offset(&values, amount);
        let expected: Vec<f32> = values.iter().map(|value| value + amount).collect();

        assert_eq!(offsetted, expected, "amount {amount}");
    }
}

#[derive(Clone, Copy)]
enum Mapping {
    Codes,
    WholeCodes,
    Float,
}

fn mapped(input: &[f32], codes: FloatCodes, mapping: Mapping) -> Vec<f32> {
    let backend = backend();
    let client = backend.client();
    let samples = input.len() as u32;
    let output_bytes = size_of_val(input);

    let input_buffer = upload_f32(client, input);
    let output_buffer = empty(client, output_bytes);
    let input_plane = plane(&input_buffer, samples, 1);
    let output_plane = plane(&output_buffer, samples, 1);
    match mapping {
        Mapping::Codes => {
            float_to_codes(client, input_plane, output_plane, codes).expect("float_to_codes should succeed");
        },
        Mapping::WholeCodes => {
            float_to_whole_codes(client, input_plane, output_plane, codes)
                .expect("float_to_whole_codes should succeed");
        },
        Mapping::Float => {
            codes_to_float(client, input_plane, output_plane, Source::F32, codes)
                .expect("codes_to_float should succeed");
        },
    }

    read_f32(client, &output_buffer)
}

fn float_codes(input: &[f32], codes: FloatCodes) -> Vec<f32> {
    mapped(input, codes, Mapping::Codes)
}

fn codes_floats(input: &[f32], codes: FloatCodes) -> Vec<f32> {
    mapped(input, codes, Mapping::Float)
}

#[test]
fn float_samples_land_on_their_code_values() {
    let limited_luma = FloatCodes::new(16, SampleRange::Limited, false);
    let full_chroma = FloatCodes::new(16, SampleRange::Full, true);

    let luma = float_codes(&[0.0, 1.0, 0.5], limited_luma);
    let chroma = float_codes(&[-0.5, 0.0], full_chroma);

    assert_close(&luma, &[4096.0, 60160.0, 32128.0], 0.01);
    // Full range chroma spans 65535 codes around 32768, so -0.5 lands half a code above zero.
    assert_close(&chroma, &[0.5, 32768.0], 0.01);
}

#[test]
fn float_samples_outside_the_range_are_held_to_it() {
    let codes = FloatCodes::new(16, SampleRange::Full, false);

    let held = float_codes(&[-0.25, 1.5, f32::NAN], codes);

    assert_close(&held, &[0.0, 65535.0, 0.0], 0.01);
}

#[test]
fn codes_return_to_their_float_samples_unrounded() {
    let codes = FloatCodes::new(16, SampleRange::Limited, false);

    let samples = codes_floats(&[4096.5, 70000.0], codes);

    assert!((samples[0] - 0.5 / 56064.0).abs() < 1e-7, "was {}", samples[0]);
    assert!(samples[1] > 1.0, "was {}", samples[1]);
}

#[test]
fn a_round_trip_keeps_every_sixteen_bit_code() {
    let every_code: Vec<f32> = (0..=65535u32).map(|code| code as f32).collect();

    for range in [SampleRange::Limited, SampleRange::Full] {
        for chroma in [false, true] {
            let codes = FloatCodes::new(16, range, chroma);

            let samples = codes_floats(&every_code, codes);
            let returned = float_codes(&samples, codes);

            assert_close(&returned, &every_code, 0.01);
        }
    }
}

#[test]
fn whole_codes_round_to_the_nearest_code() {
    let codes = FloatCodes::new(16, SampleRange::Limited, true);
    let spread: Vec<f32> = (0..=65535u32).step_by(7).map(|code| code as f32).collect();
    let samples: Vec<f32> = spread.iter().map(|code| (code - 32768.0) / 57344.0).collect();
    let between = [
        (1000.3 - 32768.0) / 57344.0,
        (1000.7 - 32768.0) / 57344.0,
        f32::NAN,
    ];

    let whole = mapped(&samples, codes, Mapping::WholeCodes);
    let rounded = mapped(&between, codes, Mapping::WholeCodes);

    assert_eq!(whole, spread);
    // A NaN reads as the sample 0, which is chroma's centre.
    assert_eq!(rounded, vec![1000.0, 1001.0, 32768.0]);
}

#[test]
fn unit_floats_land_on_their_float_samples() {
    let luma = FloatCodes::new(8, SampleRange::Limited, false);
    let chroma = FloatCodes::new(8, SampleRange::Limited, true);
    let units = [16.0 / 255.0, 235.0 / 255.0, 0.0, 1.0];

    let luma_samples = codes_floats(&units, luma.per_unit());
    let chroma_samples = codes_floats(&[128.0 / 255.0, 16.0 / 255.0], chroma.per_unit());

    assert_close(&luma_samples, &[0.0, 1.0, -16.0 / 219.0, 239.0 / 219.0], 1e-6);
    assert_close(&chroma_samples, &[0.0, -0.5], 1e-6);
}

fn run_integer_codes(input: &[u16], element: Element, codes: FloatCodes) -> Vec<f32> {
    let backend = backend();
    let client = backend.client();
    let bytes = to_bytes(input, element);
    let samples = input.len() as u32;
    let output_bytes = input.len() * size_of::<f32>();

    let input_buffer = upload_u8(client, &bytes);
    let output_buffer = empty(client, output_bytes);
    let input_plane = plane(&input_buffer, samples, 1);
    let output_plane = plane(&output_buffer, samples, 1);
    let source = Source::from(element);
    codes_to_float(client, input_plane, output_plane, source, codes).expect("codes_to_float should succeed");

    read_f32(client, &output_buffer)
}

#[test]
fn integer_codes_land_where_widened_codes_do() {
    let cases = [
        (Element::U8, 8, vec![0u16, 16, 128, 235, 240, 255]),
        (Element::U16, 10, vec![0u16, 64, 512, 940, 960, 1023]),
    ];

    for (element, bits, input) in cases {
        for chroma in [false, true] {
            let codes = FloatCodes::new(bits, SampleRange::Limited, chroma);
            let widened: Vec<f32> = input.iter().map(|code| f32::from(*code)).collect();
            let expected = codes_floats(&widened, codes);
            let converted = run_integer_codes(&input, element, codes);

            assert_eq!(converted, expected, "{bits}-bit, chroma {chroma}");
        }
    }
}
