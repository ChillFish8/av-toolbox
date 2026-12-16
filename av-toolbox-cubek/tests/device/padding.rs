use av_toolbox_cubek::padding::{crop, pad};
use av_toolbox_cubek::testing::{reference_crop, reference_pad};

use crate::support::{assert_close, backend, empty, plane, read_f32, upload_f32};

fn run_pad(input: &[f32], width: u32, height: u32, amount: u32) -> Vec<f32> {
    let backend = backend();
    let client = backend.client();
    let output_width = width + 2 * amount;
    let output_height = height + 2 * amount;
    let output_bytes = output_width as usize * output_height as usize * size_of::<f32>();

    let input_buffer = upload_f32(client, input);
    let output_buffer = empty(client, output_bytes);
    let input_plane = plane(&input_buffer, width, height);
    let output_plane = plane(&output_buffer, output_width, output_height);
    pad(client, input_plane, output_plane, amount).expect("pad should succeed");

    read_f32(client, &output_buffer)
}

fn run_crop(input: &[f32], width: u32, height: u32, amount: u32) -> Vec<f32> {
    let backend = backend();
    let client = backend.client();
    let output_width = width - 2 * amount;
    let output_height = height - 2 * amount;
    let output_bytes = output_width as usize * output_height as usize * size_of::<f32>();

    let input_buffer = upload_f32(client, input);
    let output_buffer = empty(client, output_bytes);
    let input_plane = plane(&input_buffer, width, height);
    let output_plane = plane(&output_buffer, output_width, output_height);
    crop(client, input_plane, output_plane, amount).expect("crop should succeed");

    read_f32(client, &output_buffer)
}

fn check_pad(input: &[f32], width: u32, height: u32, amount: u32) {
    let expected = reference_pad(input, width, height, amount);
    let padded = run_pad(input, width, height, amount);

    assert_close(&padded, &expected, 0.0);
}

fn check_crop(input: &[f32], width: u32, height: u32, amount: u32) {
    let expected = reference_crop(input, width, height, amount);
    let cropped = run_crop(input, width, height, amount);

    assert_close(&cropped, &expected, 0.0);
}

#[test]
fn padding_by_six_matches_the_reference() {
    let big: Vec<f32> = (0..37 * 23).map(|index| index as f32).collect();
    let single = [7.0];
    let small: Vec<f32> = (0..2 * 5).map(|index| index as f32).collect();

    check_pad(&big, 37, 23, 6);
    check_pad(&single, 1, 1, 6);
    check_pad(&small, 2, 5, 6);
}

#[test]
fn cropping_by_six_matches_the_reference() {
    let big: Vec<f32> = (0..49 * 35).map(|index| index as f32).collect();
    let single = vec![7.0; 13 * 13];
    let small: Vec<f32> = (0..14 * 17).map(|index| index as f32).collect();

    check_crop(&big, 49, 35, 6);
    check_crop(&single, 13, 13, 6);
    check_crop(&small, 14, 17, 6);
}
