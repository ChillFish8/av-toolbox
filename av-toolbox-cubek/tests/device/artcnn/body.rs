use av_toolbox_cubek::artcnn::{
    Activation,
    BodyConvolution,
    Candidate,
    Maps,
    Model,
    Network,
    Precision,
    Region,
    Weights,
    run_candidate,
    run_region,
    run_region_with_candidate,
    scratch_sizes,
};
use av_toolbox_cubek::cnn::ConvLayer;
use av_toolbox_cubek::testing::{GOLDEN_R8F64, golden_input, reference_artcnn};
use av_toolbox_gpu::{BuildContext, BuildTask};

use crate::support::{backend, empty, plane, read_f32, upload_f32};

pub const PEAK: f32 = 65535.0;
pub const UNTOUCHED: f32 = -1.0;

pub fn r8f64() -> Weights {
    let bytes = av_toolbox_models::builtin("artcnn", "ArtCNN_R8F64.bin").expect("R8F64 is built in");
    Weights::parse(bytes, Model::R8F64.features(), Model::R8F64.blocks()).expect("R8F64 weights parse")
}

pub fn largest_error(actual: &[f32], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected)
        .map(|(got, want)| (f64::from(*got) - *want).abs())
        .fold(0.0f64, f64::max)
}

fn golden_expected() -> Vec<f64> {
    let (chunks, remainder) = GOLDEN_R8F64.as_chunks::<4>();
    assert!(remainder.is_empty());
    chunks
        .iter()
        .map(|chunk| f64::from(f32::from_le_bytes(*chunk)))
        .collect()
}

struct GoldenTask {
    precision: Precision,
    candidate: Option<Candidate>,
}

impl BuildTask for GoldenTask {
    type Output = Option<f64>;

    fn run(self, build: &BuildContext) -> Self::Output {
        let client = build.client();
        if let Some(candidate) = self.candidate
            && !candidate.is_supported(client, self.precision)
        {
            return None;
        }

        let weights = r8f64();
        let network =
            Network::upload_model(client, Model::R8F64, &weights, self.precision).expect("R8F64 uploads");
        let input_unit = golden_input();
        let input_buf = upload_f32(client, &input_unit);
        let output_buf = empty(client, 32 * 32 * size_of::<f32>());
        let sizes = scratch_sizes(&network, 16, 16, 16);

        let conv0 = empty(client, sizes.conv0_bytes);
        let first = empty(client, sizes.map_bytes);
        let second = empty(client, sizes.map_bytes);
        let third = empty(client, sizes.map_bytes);
        let maps = Maps {
            conv0: &conv0,
            first: &first,
            second: &second,
            third: &third,
        };
        let region = Region {
            x: 0,
            y: 0,
            width: 16,
            height: 16,
        };

        let result = match self.candidate {
            Some(candidate) => run_region_with_candidate(
                client,
                &network,
                candidate,
                plane(&input_buf, 16, 16),
                1.0,
                false,
                region,
                region,
                maps,
                plane(&output_buf, 32, 32),
            ),
            None => run_region(
                client,
                &network,
                plane(&input_buf, 16, 16),
                1.0,
                false,
                region,
                region,
                maps,
                plane(&output_buf, 32, 32),
            ),
        };
        result.expect("R8F64 region runs");
        client.sync().expect("R8F64 syncs");

        let actual = read_f32(client, &output_buf);
        let expected = golden_expected();
        Some(largest_error(&actual, &expected))
    }
}

#[test]
fn r8f64_matches_onnx_golden_in_f32() {
    let error = backend()
        .build(GoldenTask {
            precision: Precision::F32,
            candidate: None,
        })
        .expect("f32 supported");
    println!("R8F64 golden f32: largest error {error:e}");
    assert!(error <= 1e-5, "R8F64 f32 golden error {error:e}");
}

#[test]
fn r8f64_matches_onnx_golden_in_f16_across_candidates() {
    for (candidate, bound) in [
        (Candidate::TiledGemm32x32, 2e-3),
        (Candidate::TiledGemm32x64, 2e-3),
        (Candidate::TiledGemm64x64, 2e-3),
        (Candidate::Direct3x3, 2e-3),
        (Candidate::Winograd, 5e-3),
        (Candidate::WinogradCoop, 5e-3),
        (Candidate::CoopMat16x16, 2e-3),
        (Candidate::CoopMat64x64, 2e-3),
        (Candidate::CoopMat128x64, 2e-3),
        (Candidate::CoopMatHalo128x64, 2e-3),
        (Candidate::CoopMatHalo256x64, 2e-3),
    ] {
        let maybe_error = backend().build(GoldenTask {
            precision: Precision::F16,
            candidate: Some(candidate),
        });
        if let Some(error) = maybe_error {
            println!("R8F64 golden f16 ({candidate:?}): largest error {error:e}");
            assert!(
                error <= bound,
                "R8F64 f16 ({candidate:?}) error {error:e} exceeded {bound:e}"
            );
        }
    }
}

#[test]
fn r8f64_golden_matches_cpu_reference() {
    let weights = r8f64();
    let input = golden_input();
    let reference = reference_artcnn(&input, 16, 16, &weights);
    let expected = golden_expected();
    let diff = reference
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(diff <= 1e-5, "CPU reference vs golden diff {diff:e}");
}

struct NonMultipleGridTask;

impl BuildTask for NonMultipleGridTask {
    type Output = ();

    fn run(self, build: &BuildContext) {
        let client = build.client();
        let width = 37u32;
        let height = 29u32;
        let features = 16u32;
        let samples = (width * height * features) as usize;

        let input_f32: Vec<f32> = (0..samples)
            .map(|idx| ((idx * 37 + 13) % 97) as f32 / 97.0 - 0.5)
            .collect();
        let weights_f32: Vec<f32> = (0..(features * 9 * features) as usize)
            .map(|idx| (((idx * 29 + 7) % 89) as f32 / 89.0 - 0.5) * 0.1)
            .collect();
        let bias_f32: Vec<f32> = (0..features as usize)
            .map(|idx| (idx as f32 - 8.0) * 0.01)
            .collect();

        let input_bytes: Vec<u8> = input_f32
            .iter()
            .flat_map(|value| half::f16::from_f32(*value).to_le_bytes())
            .collect();
        let input_buf = client.upload(&input_bytes).expect("input uploads");
        let layer = ConvLayer::upload(
            client,
            &weights_f32,
            Some(&bias_f32),
            features,
            Precision::F16,
            true,
        )
        .expect("conv layer uploads");

        let read_f16 = |buf: &av_toolbox_gpu::GpuBuffer| -> Vec<f32> {
            let raw = client.read::<u8>(buf).expect("output reads");
            let (pairs, _) = raw[..samples * 2].as_chunks::<2>();
            pairs
                .iter()
                .map(|pair| half::f16::from_le_bytes(*pair).to_f32())
                .collect()
        };

        let out_bytes = samples * size_of::<half::f16>();
        let baseline_buf = empty(client, out_bytes);
        let base_conv = BodyConvolution {
            input: &input_buf,
            weights: &layer.weights,
            transformed: layer.transformed.as_ref(),
            packed_weights: layer.packed_weights.as_ref(),
            winograd: layer.winograd,
            bias: layer.bias.as_ref(),
            residual: None,
            skip: None,
            activation: Activation::Silu,
            output: &baseline_buf,
            width,
            height,
            features,
            precision: Precision::F16,
        };
        run_candidate(client, Candidate::TiledGemm32x32, &base_conv).expect("baseline runs");
        client.sync().expect("baseline syncs");
        let baseline = read_f16(&baseline_buf);

        let candidates = [
            (Candidate::TiledGemm32x64, 5e-3),
            (Candidate::TiledGemm64x64, 5e-3),
            (Candidate::Winograd, 2e-2),
            (Candidate::CoopMat16x16, 5e-3),
            (Candidate::CoopMat64x64, 5e-3),
            (Candidate::CoopMat128x64, 5e-3),
            (Candidate::CoopMatHalo128x64, 5e-3),
            (Candidate::CoopMatHalo256x64, 5e-3),
            (Candidate::WinogradCoop, 2e-2),
        ];

        for (candidate, bound) in candidates {
            if !candidate.is_supported(client, Precision::F16) {
                continue;
            }
            let out_buf = empty(client, out_bytes);
            let conv = BodyConvolution {
                output: &out_buf,
                ..base_conv
            };
            run_candidate(client, candidate, &conv).expect("candidate runs");
            client.sync().expect("candidate syncs");
            let actual = read_f16(&out_buf);
            let max_diff = actual
                .iter()
                .zip(&baseline)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff <= bound,
                "non-multiple 37x29x16 {candidate:?} max diff {max_diff:e} exceeded {bound:e}"
            );
        }
    }
}

#[test]
fn non_multiple_grid_dimensions_match_baseline() {
    backend().build(NonMultipleGridTask);
}
