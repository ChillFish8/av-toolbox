#![cfg(all(feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]

mod support;

// Slice 1A: core-ops

#[cfg(any())]
mod depth;
#[cfg(any())]
mod histogram;
#[cfg(any())]
mod matrix;
#[cfg(any())]
mod padding;
#[cfg(any())]
mod reduce;
#[cfg(any())]
mod values;
#[cfg(any())]
mod words;

// Slice 1C: blur + neighbourhood

#[cfg(any())]
mod bilateral;
#[cfg(any())]
mod blur;
#[cfg(any())]
mod neighbourhood;
#[cfg(any())]
mod rgvs;

// Slice 1E: deband + deblock

#[cfg(any())]
mod deband;
#[cfg(any())]
mod deblock;

// Slice 1H: motion + degrain

#[cfg(any())]
mod degrain;
#[cfg(any())]
mod motion;

// Slice 1D: resize + retinex + warp

#[cfg(any())]
mod resize;
#[cfg(any())]
mod retinex;
#[cfg(any())]
mod warp;

// Slice 1B: analysis

#[cfg(any())]
mod edges;
#[cfg(any())]
mod heatmap;
#[cfg(any())]
mod hysteresis;
#[cfg(any())]
mod labels;
#[cfg(any())]
mod lineart;
#[cfg(any())]
mod sobel;

// Slice 1F: dehalo

#[cfg(any())]
mod dehalo;

// Slice 1G: deinterlace + ivtc

#[cfg(any())]
mod deinterlace;
#[cfg(any())]
mod ivtc;

// Slice 1I: aa

#[cfg(any())]
mod aa;

// Wave 2: CNN networks

#[cfg(any())]
mod artcnn;
#[cfg(any())]
mod cnn;
#[cfg(any())]
mod dpir;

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
