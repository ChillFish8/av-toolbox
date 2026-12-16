use av_toolbox_cubek::cnn::{
    Activation,
    BodyConvolution,
    Candidate,
    CnnPlan,
    ConvLayer,
    Epilogue,
    Finish,
    LayerMaps,
    Precision,
    Region,
    run_candidate,
    run_layer,
};
use av_toolbox_cubek::testing::{fresh_tune_config, reference_layer, synthetic_layer};
use av_toolbox_gpu::{BuildContext, BuildTask, GpuBuffer, GpuClient};

use crate::support::{backend, empty, read_f16, read_f32, upload_f16, upload_f32};

fn upload_maps(client: &GpuClient, values: &[f32], precision: Precision) -> GpuBuffer {
    match precision {
        Precision::F16 => upload_f16(client, values),
        Precision::F32 => upload_f32(client, values),
    }
}

fn read_maps(client: &GpuClient, buffer: &GpuBuffer, count: usize, precision: Precision) -> Vec<f32> {
    match precision {
        Precision::F16 => read_f16(client, buffer, count),
        Precision::F32 => read_f32(client, buffer)[..count].to_vec(),
    }
}

fn seeded_maps(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 40) as f32) / ((1u64 << 24) as f32);
            half::f16::from_f32(unit * 2.0 - 1.0).to_f32()
        })
        .collect()
}

fn max_error(actual: &[f32], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected)
        .map(|(got, want)| (f64::from(*got) - *want).abs())
        .fold(0.0f64, f64::max)
}

struct CandidateTask {
    features: u32,
    width: u32,
    height: u32,
    precision: Precision,
    with_bias: bool,
    activation: Activation,
    with_residual: bool,
    with_skip: bool,
    candidate: Candidate,
    winograd: bool,
}

impl BuildTask for CandidateTask {
    type Output = Option<f64>;

    fn run(self, build: &BuildContext) -> Self::Output {
        let client = build.client();
        if !self.candidate.is_supported(client, self.precision) {
            return None;
        }

        let synthetic = synthetic_layer(self.features, self.with_bias, 11);
        let layer = ConvLayer::upload(
            client,
            &synthetic.weights,
            synthetic.bias.as_deref(),
            self.features,
            self.precision,
            self.winograd,
        )
        .expect("conv layer upload succeeds");

        let count = (self.width * self.height * self.features) as usize;
        let input_vals = seeded_maps(count, 21);
        let residual_vals = self.with_residual.then(|| seeded_maps(count, 31));
        let skip_vals = self.with_skip.then(|| seeded_maps(count, 41));

        let input = upload_maps(client, &input_vals, self.precision);
        let residual = residual_vals
            .as_ref()
            .map(|vals| upload_maps(client, vals, self.precision));
        let skip = skip_vals
            .as_ref()
            .map(|vals| upload_maps(client, vals, self.precision));
        let output = empty(client, count * self.precision.bytes());

        let region = Region {
            x: 0,
            y: 0,
            width: self.width,
            height: self.height,
        };
        let finish = Finish {
            activation: self.activation,
            residual: residual.as_ref(),
            skip: skip.as_ref(),
        };
        let conv = BodyConvolution::of_conv(&layer, &input, &output, region, finish);
        run_candidate(client, self.candidate, &conv).expect("candidate launches");
        client.sync().expect("candidate finishes");

        let actual = read_maps(client, &output, count, self.precision);
        let input_f64: Vec<f64> = input_vals.iter().map(|v| f64::from(*v)).collect();
        let residual_f64: Option<Vec<f64>> = residual_vals
            .as_ref()
            .map(|vals| vals.iter().map(|v| f64::from(*v)).collect());
        let mut expected = reference_layer(
            &synthetic,
            &input_f64,
            self.width,
            self.height,
            self.activation,
            residual_f64.as_deref(),
        );
        if let Some(skip_v) = skip_vals.as_ref() {
            for (slot, add) in expected.iter_mut().zip(skip_v) {
                *slot += f64::from(*add);
            }
        }

        Some(max_error(&actual, &expected))
    }
}

#[test]
fn every_f32_candidate_matches_reference_across_epilogues() {
    let candidates = [
        Candidate::TiledGemm32x32,
        Candidate::TiledGemm32x64,
        Candidate::TiledGemm64x64,
        Candidate::Direct3x3,
    ];

    for candidate in candidates {
        for (activation, with_bias, with_residual, with_skip) in [
            (Activation::None, false, false, false),
            (Activation::Silu, true, false, false),
            (Activation::Relu, false, true, true),
        ] {
            let task = CandidateTask {
                features: 64,
                width: 19,
                height: 13,
                precision: Precision::F32,
                with_bias,
                activation,
                with_residual,
                with_skip,
                candidate,
                winograd: false,
            };
            let error = backend().build(task).expect("f32 candidate is supported");
            assert!(
                error <= 1e-4,
                "{candidate:?} ({activation:?}, bias={with_bias}, res={with_residual}, skip={with_skip}): error {error:e}"
            );
        }
    }
}

#[test]
fn every_f16_candidate_matches_reference_including_winograd_and_coop_mat() {
    let candidates = [
        (Candidate::TiledGemm32x32, false, 3e-3),
        (Candidate::TiledGemm32x64, false, 3e-3),
        (Candidate::TiledGemm64x64, false, 3e-3),
        (Candidate::Direct3x3, false, 3e-3),
        (Candidate::Winograd, true, 1.5e-2),
        (Candidate::WinogradCoop, true, 1.5e-2),
        (Candidate::CoopMat16x16, false, 3e-3),
        (Candidate::CoopMat64x64, false, 3e-3),
        (Candidate::CoopMat128x64, false, 3e-3),
        (Candidate::CoopMatHalo128x64, false, 3e-3),
        (Candidate::CoopMatHalo256x64, false, 3e-3),
    ];

    for (candidate, winograd, bound) in candidates {
        for (activation, with_bias, with_residual, with_skip) in [
            (Activation::Silu, true, false, false),
            (Activation::Relu, false, true, true),
        ] {
            let task = CandidateTask {
                features: 64,
                width: 21,
                height: 15,
                precision: Precision::F16,
                with_bias,
                activation,
                with_residual,
                with_skip,
                candidate,
                winograd,
            };
            if let Some(error) = backend().build(task) {
                println!(
                    "{candidate:?} f16 ({activation:?}, bias={with_bias}, res={with_residual}, skip={with_skip}): error {error:e}"
                );
                assert!(
                    error <= bound,
                    "{candidate:?} f16: error {error:e} exceeded {bound:e}"
                );
            }
        }
    }
}

#[test]
fn wide_512_channel_layer_matches_reference() {
    for precision in [Precision::F32, Precision::F16] {
        let task = CandidateTask {
            features: 512,
            width: 8,
            height: 8,
            precision,
            with_bias: false,
            activation: Activation::Relu,
            with_residual: true,
            with_skip: false,
            candidate: Candidate::TiledGemm32x32,
            winograd: false,
        };
        let error = backend().build(task).expect("baseline is supported");
        let bound = match precision {
            Precision::F32 => 1e-4,
            Precision::F16 => 5e-3,
        };
        assert!(error <= bound, "512ch {precision:?}: error {error:e}");
    }
}

#[test]
fn cnn_plan_tunes_persists_and_reloads() {
    struct TuneTask;

    impl BuildTask for TuneTask {
        type Output = ();

        fn run(self, build: &BuildContext) {
            let client = build.client();
            let config = fresh_tune_config("cnn-plan");
            let store_dir = config.store.clone().expect("temp store path");

            let synthetic = synthetic_layer(64, true, 5);
            let layer = ConvLayer::upload(
                client,
                &synthetic.weights,
                synthetic.bias.as_deref(),
                64,
                Precision::F16,
                true,
            )
            .expect("upload succeeds");
            let region = Region {
                x: 0,
                y: 0,
                width: 32,
                height: 32,
            };
            let count = (region.samples() * 64) as usize;
            let input = upload_f16(client, &seeded_maps(count, 9));
            let output = empty(client, count * 2);
            let maps = LayerMaps {
                input: &input,
                output: &output,
            };
            let finish = Finish {
                activation: Activation::Silu,
                residual: None,
                skip: None,
            };

            let plan = CnnPlan::from_config(client, config.clone());
            let first = run_layer(client, &plan, &layer, maps, region, finish, Epilogue::Silu)
                .expect("autotuned launch succeeds");
            let second = run_layer(client, &plan, &layer, maps, region, finish, Epilogue::Silu)
                .expect("cached in-memory launch succeeds");
            assert_eq!(first.candidate, second.candidate);

            let reloaded = CnnPlan::from_config(client, config);
            let third = run_layer(client, &reloaded, &layer, maps, region, finish, Epilogue::Silu)
                .expect("reloaded launch succeeds");
            assert_eq!(first.candidate, third.candidate);

            let _ = std::fs::remove_dir_all(store_dir);
        }
    }

    backend().build(TuneTask);
}

#[test]
fn coop_mat_halo_matches_reference_across_shapes_features_and_epilogues() {
    let shapes = [
        (1, 1, 16),
        (15, 7, 32),
        (17, 17, 48),
        (37, 29, 64),
        (135, 73, 64),
        (145, 17, 96),
    ];
    let epilogues = [
        (Activation::None, false, false, false),
        (Activation::None, true, false, false),
        (Activation::Silu, false, false, false),
        (Activation::Silu, true, false, false),
        (Activation::Relu, false, false, false),
        (Activation::Relu, true, false, false),
        (Activation::None, false, true, false),
        (Activation::None, true, true, false),
        (Activation::None, false, true, true),
        (Activation::None, true, true, true),
        (Activation::Silu, false, true, true),
        (Activation::Relu, true, true, false),
    ];

    for candidate in [Candidate::CoopMatHalo128x64, Candidate::CoopMatHalo256x64] {
        for (width, height, features) in shapes {
            for (activation, with_bias, with_residual, with_skip) in epilogues {
                let task = CandidateTask {
                    features,
                    width,
                    height,
                    precision: Precision::F16,
                    with_bias,
                    activation,
                    with_residual,
                    with_skip,
                    candidate,
                    winograd: false,
                };
                if let Some(error) = backend().build(task) {
                    assert!(
                        error <= 5e-3,
                        "{candidate:?} {width}x{height} f={features} ({activation:?}, bias={with_bias}, res={with_residual}, skip={with_skip}): error {error:e}"
                    );
                }
            }
        }
    }
}

#[test]
fn coop_mat_halo_rejects_unaligned_features() {
    struct RejectTask(u32);

    impl BuildTask for RejectTask {
        type Output = ();

        fn run(self, build: &BuildContext) {
            let client = build.client();
            let features = self.0;
            let width = 16u32;
            let height = 16u32;
            let synthetic = synthetic_layer(features, true, 17);
            let layer = ConvLayer::upload(
                client,
                &synthetic.weights,
                synthetic.bias.as_deref(),
                features,
                Precision::F16,
                false,
            )
            .expect("conv layer upload succeeds");
            let count = (width * height * features) as usize;
            let input = upload_maps(client, &seeded_maps(count, 23), Precision::F16);
            let output = empty(client, count * Precision::F16.bytes());
            let region = Region {
                x: 0,
                y: 0,
                width,
                height,
            };
            let finish = Finish {
                activation: Activation::None,
                residual: None,
                skip: None,
            };
            let conv = BodyConvolution::of_conv(&layer, &input, &output, region, finish);
            for candidate in [Candidate::CoopMatHalo128x64, Candidate::CoopMatHalo256x64] {
                let result = run_candidate(client, candidate, &conv);
                assert!(result.is_err(), "{candidate:?} should reject features={features}");
            }
        }
    }

    for features in [12u32, 24u32] {
        backend().build(RejectTask(features));
    }
}
