use av_toolbox_cubek::artcnn::{CnnError, Maps, Network, Precision, Weights, artcnn, scratch_sizes, warm_up};
use av_toolbox_cubek::testing::{reference_artcnn, synthetic_weights};
use av_toolbox_gpu::{BuildContext, BuildTask};

use super::body::{PEAK, UNTOUCHED, largest_error, r8f64};
use super::textured;
use crate::support::{backend, empty, plane, read_f32, upload_f32};

struct Tiled {
    weights: Weights,
    plane: Vec<f32>,
    width: u32,
    height: u32,
    precision: Precision,
    tile: u32,
}

impl BuildTask for Tiled {
    type Output = Vec<f32>;

    fn run(self, build: &BuildContext) -> Self::Output {
        let client = build.client();
        let network = Network::upload(client, &self.weights, self.precision).expect("the weights are valid");
        let sizes = scratch_sizes(&network, self.tile, self.width, self.height);
        let output_samples = (self.width * self.height * 4) as usize;
        let untouched = vec![UNTOUCHED; output_samples];
        let scaled: Vec<f32> = self.plane.iter().map(|value| value * PEAK).collect();

        let input = upload_f32(client, &scaled);
        let output = upload_f32(client, &untouched);
        let conv0 = empty(client, sizes.conv0_bytes);
        let first = empty(client, sizes.map_bytes);
        let second = empty(client, sizes.map_bytes);
        let third = empty(client, sizes.map_bytes);

        let input_plane = plane(&input, self.width, self.height);
        let output_plane = plane(&output, self.width * 2, self.height * 2);
        let maps = Maps {
            conv0: &conv0,
            first: &first,
            second: &second,
            third: &third,
        };

        artcnn(
            client,
            &network,
            input_plane,
            PEAK,
            true,
            self.tile,
            maps,
            output_plane,
        )
        .expect("artcnn runs");
        client.sync().expect("artcnn syncs");

        let codes = read_f32(client, &output);
        codes.iter().map(|code| code / PEAK).collect()
    }
}

struct WarmUp {
    weights: Weights,
    precision: Precision,
    width: u32,
    height: u32,
    tile: u32,
}

impl BuildTask for WarmUp {
    type Output = Result<(), CnnError>;

    fn run(self, build: &BuildContext) -> Self::Output {
        let client = build.client();
        let network = Network::upload(client, &self.weights, self.precision).expect("the weights are valid");
        let sizes = scratch_sizes(&network, self.tile, self.width, self.height);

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

        warm_up(client, &network, self.width, self.height, true, self.tile, maps).map(|_| ())
    }
}

fn run_tiled(
    weights: &Weights,
    plane_data: &[f32],
    width: u32,
    height: u32,
    precision: Precision,
    tile: u32,
) -> Vec<f32> {
    backend().build(Tiled {
        weights: weights.clone(),
        plane: plane_data.to_vec(),
        width,
        height,
        precision,
        tile,
    })
}

fn assert_identical(tiled: &[f32], untiled: &[f32], precision: Precision) {
    let differing = tiled
        .iter()
        .zip(untiled)
        .filter(|(left, right)| left != right)
        .count();
    assert_eq!(tiled.len(), untiled.len());
    assert!(
        tiled.iter().all(|value| *value >= 0.0),
        "a sample was never written"
    );
    assert_eq!(differing, 0, "at {precision:?}: {differing} samples differ");
}

#[test]
fn a_tiled_run_matches_an_untiled_run_exactly() {
    let weights = synthetic_weights(8, 2, 6);
    let plane_data = textured(40, 33);

    for precision in [Precision::F32, Precision::F16] {
        let tiled = run_tiled(&weights, &plane_data, 40, 33, precision, 8);
        let untiled = run_tiled(&weights, &plane_data, 40, 33, precision, 64);
        assert_identical(&tiled, &untiled, precision);
    }
}

#[test]
fn r8f64_tiled_matches_the_reference() {
    let weights = r8f64();
    let plane_data = textured(60, 40);
    let expected = reference_artcnn(&plane_data, 60, 40, &weights);

    for (precision, bound) in [(Precision::F32, 2e-5), (Precision::F16, 1e-3)] {
        let actual = run_tiled(&weights, &plane_data, 60, 40, precision, 12);
        let error = largest_error(&actual, &expected);
        println!("R8F64 tiled at {precision:?}: largest error {error:e}");
        assert!(error <= bound, "at {precision:?}: {error:e}");
    }
}

#[test]
fn the_warm_up_succeeds_in_f32_and_f16() {
    let weights = r8f64();

    for precision in [Precision::F32, Precision::F16] {
        let warmed = backend().build(WarmUp {
            weights: weights.clone(),
            precision,
            width: 40,
            height: 30,
            tile: 16,
        });
        assert_eq!(warmed, Ok(()), "warm_up at {precision:?}");
    }
}

#[test]
fn a_production_sized_plane_matches_the_reference() {
    let weights = synthetic_weights(8, 1, 7);
    let plane_data = textured(512, 512);
    let expected = reference_artcnn(&plane_data, 512, 512, &weights);

    for (precision, bound) in [(Precision::F32, 2e-5), (Precision::F16, 2e-3)] {
        let actual = run_tiled(&weights, &plane_data, 512, 512, precision, 512);
        let error = largest_error(&actual, &expected);
        println!("512x512 at {precision:?}: largest error {error:e}");
        assert!(error <= bound, "512x512 at {precision:?}: {error:e}");
    }
}
