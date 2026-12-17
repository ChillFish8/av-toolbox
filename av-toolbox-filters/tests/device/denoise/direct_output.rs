use av_toolbox_gpu::{Depth, FrameFormat, FrameMeta, SampleFormat};
use serde_json::json;

use super::{output_codes, run, yuv420};
use crate::stream::{Input, Output, Stream};
use crate::support::{backend, built_filter};

const STAGE: &str = "av-denoise/nl4d";
const TEN_BIT: SampleFormat = SampleFormat::U16 { depth: Depth::TEN };

fn noisy_u10_clip(format: &FrameFormat, frames: u64) -> Vec<Input> {
    (0..frames)
        .map(|index| {
            let planes = format
                .channels()
                .iter()
                .enumerate()
                .map(|(plane, channel)| {
                    let samples = format.channel_samples(*channel).expect("a listed channel");
                    let mut bytes = Vec::with_capacity(samples * 2);
                    for sample in 0..samples {
                        let seed = (sample as u64 * 2_654_435_761 + index * 97 + plane as u64 * 31) % 251;
                        let base = if plane == 0 {
                            64 + ((sample % 400) as u64 * 2)
                        } else {
                            512
                        };
                        let code = (base + seed / 8).min(940) as u16;
                        bytes.extend_from_slice(&code.to_le_bytes());
                    }

                    bytes
                })
                .collect();

            Input {
                meta: FrameMeta::at(index),
                planes,
            }
        })
        .collect()
}

fn run_direct(format: FrameFormat, args: serde_json::Value, chunks: Vec<Vec<Input>>) -> Vec<Output> {
    let backend = backend();
    let filter = built_filter(&backend, STAGE, format, format, args);
    let stream = Stream {
        filter,
        input: format,
        output: format,
        chunks,
    };

    backend.build(stream)
}

fn u16_samples(bytes: &[u8]) -> Vec<u16> {
    let (chunks, _) = bytes.as_chunks::<2>();
    chunks.iter().map(|&pair| u16::from_le_bytes(pair)).collect()
}

#[test]
fn direct_ten_bit_output_matches_float_within_one_code() {
    let format = yuv420(64, 32, TEN_BIT);
    let clip = noisy_u10_clip(&format, 6);

    let float_out = run(STAGE, json!({}), format, vec![clip.clone()]);
    let direct_out = run_direct(format, json!({}), vec![clip]);

    assert_eq!(float_out.len(), direct_out.len());
    for (float_frame, direct_frame) in float_out.iter().zip(&direct_out) {
        let float_planes = output_codes(&format, float_frame);
        assert_eq!(float_planes.len(), direct_frame.planes.len());

        for (float_plane, direct_bytes) in float_planes.iter().zip(&direct_frame.planes) {
            let direct_plane = u16_samples(direct_bytes);
            assert_eq!(float_plane.len(), direct_plane.len());

            for (&expected, &actual) in float_plane.iter().zip(&direct_plane) {
                let diff = (expected - f32::from(actual)).abs();
                assert!(diff <= 1.5, "expected {expected}, got {actual} (diff {diff})");
            }
        }
    }
}

#[test]
fn direct_ten_bit_odd_dimensions_use_padded_egress_cleanly() {
    let format = yuv420(34, 18, TEN_BIT);
    let clip = noisy_u10_clip(&format, 4);

    let float_out = run(STAGE, json!({}), format, vec![clip.clone()]);
    let direct_out = run_direct(format, json!({}), vec![clip]);

    assert_eq!(float_out.len(), direct_out.len());
    for (float_frame, direct_frame) in float_out.iter().zip(&direct_out) {
        let float_planes = output_codes(&format, float_frame);

        for (float_plane, direct_bytes) in float_planes.iter().zip(&direct_frame.planes) {
            let direct_plane = u16_samples(direct_bytes);
            assert_eq!(float_plane.len(), direct_plane.len());

            for (&expected, &actual) in float_plane.iter().zip(&direct_plane) {
                let diff = (expected - f32::from(actual)).abs();
                assert!(diff <= 1.5, "expected {expected}, got {actual} (diff {diff})");
            }
        }
    }
}

#[test]
fn direct_ten_bit_partial_plane_passes_untouched_chroma_bit_exact() {
    let format = yuv420(64, 32, TEN_BIT);
    let clip = noisy_u10_clip(&format, 4);

    let direct_out = run_direct(format, json!({ "planes": ["y"] }), vec![clip.clone()]);

    assert_eq!(direct_out.len(), clip.len());
    for (input, output) in clip.iter().zip(&direct_out) {
        assert_eq!(output.planes[1], input.planes[1]);
        assert_eq!(output.planes[2], input.planes[2]);
    }
}
