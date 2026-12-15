use av_toolbox_cubek::depth::Element;
use av_toolbox_cubek::words::copy_plane;

use crate::support::{backend, from_bytes, plane, read_u8, to_bytes, upload_u8};

fn copied(input: Vec<u16>, output_samples: usize, element: Element) -> Vec<u16> {
    let backend = backend();
    let client = backend.client();
    let sample_bytes = match element {
        Element::U8 => 1,
        Element::U16 => 2,
    };

    let bytes = to_bytes(&input, element);
    let input_buffer = upload_u8(client, &bytes);

    // Filled with a marker first, so a sample the kernel skipped shows up.
    let output_bytes = output_samples * sample_bytes;
    let marker = vec![0xAB; output_bytes];
    let output_buffer = upload_u8(client, &marker);

    let input_plane = plane(&input_buffer, input.len() as u32, 1);
    let output_plane = plane(&output_buffer, output_samples as u32, 1);
    copy_plane(client, input_plane, output_plane, element).expect("copy_plane should succeed");

    let read = read_u8(client, &output_buffer, output_bytes);
    from_bytes(&read, element)
}

#[test]
fn padding_a_u8_plane_zeroes_the_tail() {
    let input: Vec<u16> = (1..=9).collect();

    let output = copied(input.clone(), 12, Element::U8);

    assert_eq!(&output[..9], &input[..]);
    assert_eq!(&output[9..], &[0, 0, 0]);
}

#[test]
fn padding_a_u16_plane_zeroes_the_tail() {
    let input: Vec<u16> = vec![1023, 7, 512];

    let output = copied(input.clone(), 4, Element::U16);

    assert_eq!(output, vec![1023, 7, 512, 0]);
}

#[test]
fn unpadding_keeps_only_the_leading_samples() {
    let input: Vec<u16> = (10..22).collect();

    let output = copied(input.clone(), 9, Element::U8);

    assert_eq!(output, input[..9].to_vec());
}
