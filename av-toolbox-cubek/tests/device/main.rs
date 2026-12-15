#![cfg(all(feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]

mod support;

mod aa;
mod artcnn;
mod bilateral;
mod blur;
mod cnn;
mod deband;
mod deblock;
mod degrain;
mod dehalo;
mod deinterlace;
mod depth;
mod dpir;
mod edges;
mod heatmap;
mod histogram;
mod hysteresis;
mod ivtc;
mod labels;
mod lineart;
mod matrix;
mod motion;
mod neighbourhood;
mod padding;
mod reduce;
mod resize;
mod retinex;
mod rgvs;
mod sobel;
mod values;
mod warp;
mod words;

#[test]
fn scaffold_device_buffers_round_trip_and_align_to_words() {
    use av_toolbox_cubek::{are_distinct, assert_plane, assert_plane_sized};

    let backend = support::backend();
    let client = backend.client();

    let floats = support::seeded_plane(4, 3);
    let float_buffer = support::upload_f32(client, &floats);
    let float_plane = support::plane(&float_buffer, 4, 3);
    assert_plane(&float_plane, 4, 3, "f32");
    let round_tripped_f32 = support::read_f32(client, &float_buffer);
    support::assert_close(&round_tripped_f32, &floats, 0.0);

    let f16_values = [0.5_f32, 1.0, 1.5, 2.0, 2.5];
    let f16_buffer = support::upload_f16(client, &f16_values);
    assert_eq!(f16_buffer.bytes(), 12);
    let round_tripped_f16 = support::read_f16(client, &f16_buffer, f16_values.len());
    support::assert_close(&round_tripped_f16, &f16_values, 1e-3);

    let words = [1_u32, 2, 3, 4];
    let word_buffer = support::upload_u32(client, &words);
    let round_tripped_u32 = support::read_u32(client, &word_buffer);
    assert_eq!(round_tripped_u32, words);

    let odd_bytes: Vec<u8> = (0..35).map(|index| index as u8).collect();
    let byte_buffer = support::upload_u8(client, &odd_bytes);
    assert_eq!(byte_buffer.bytes(), 36);
    let byte_plane = support::plane(&byte_buffer, 7, 5);
    assert_plane_sized(&byte_plane, 7, 5, 1, "odd u8");
    let round_tripped_u8 = support::read_u8(client, &byte_buffer, odd_bytes.len());
    assert_eq!(round_tripped_u8, odd_bytes);

    let empty_buffer = support::empty(client, 0);
    assert_eq!(empty_buffer.bytes(), 4);

    assert!(are_distinct(&[float_plane.range(), byte_plane.range()]));
    assert!(!are_distinct(&[float_plane.range(), float_plane.range()]));
}
