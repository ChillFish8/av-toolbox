use av_toolbox_cubek::artcnn::{
    Network,
    Precision,
    Region,
    first_layer,
    last_layer,
    padded_last_layer,
    shuffle,
};
use av_toolbox_cubek::cnn::PADDED_CHANNELS;
use av_toolbox_cubek::testing::{reference_conv3x3, reference_depth_to_space, synthetic_weights};
use av_toolbox_gpu::{BuildContext, BuildTask};

use super::{read_maps, textured, upload_maps};
use crate::support::{backend, empty, plane, read_f32, upload_f32};

#[test]
fn first_layer_matches_reference_in_f32_and_f16() {
    struct Task(Precision);

    impl BuildTask for Task {
        type Output = f64;

        fn run(self, build: &BuildContext) -> Self::Output {
            let client = build.client();
            let weights = synthetic_weights(16, 1, 3);
            let network = Network::upload(client, &weights, self.0).expect("valid weights");
            let width = 12;
            let height = 9;
            let peak = 255.0f32;
            let input_unit = textured(width, height);
            let input_scaled: Vec<f32> = input_unit.iter().map(|v| v * peak).collect();

            let input_buf = upload_f32(client, &input_scaled);
            let output_buf = empty(client, (width * height * 16) as usize * self.0.bytes());
            let region = Region {
                x: 0,
                y: 0,
                width,
                height,
            };

            first_layer(
                client,
                &network,
                plane(&input_buf, width, height),
                peak,
                region,
                &output_buf,
            )
            .expect("first_layer launches");
            client.sync().expect("first_layer finishes");

            let actual = read_maps(client, &output_buf, (width * height * 16) as usize, self.0);
            let input_f64: Vec<f64> = input_unit.iter().map(|v| f64::from(*v)).collect();
            let expected = reference_conv3x3(&input_f64, width, height, &weights.layers[0]);

            actual
                .iter()
                .zip(&expected)
                .map(|(a, e)| (f64::from(*a) - *e).abs())
                .fold(0.0f64, f64::max)
        }
    }

    let err_f32 = backend().build(Task(Precision::F32));
    let err_f16 = backend().build(Task(Precision::F16));
    assert!(err_f32 <= 1e-5, "f32 error {err_f32:e}");
    assert!(err_f16 <= 2e-3, "f16 error {err_f16:e}");
}

#[test]
fn last_layer_and_padded_shuffle_match_reference() {
    struct Task(Precision);

    impl BuildTask for Task {
        type Output = (f64, f64);

        fn run(self, build: &BuildContext) -> Self::Output {
            let client = build.client();
            let weights = synthetic_weights(16, 1, 5);
            let network = Network::upload(client, &weights, self.0).expect("valid weights");
            let width = 10;
            let height = 8;
            let features = 16;
            let peak = 255.0f32;
            let count = (width * height * features) as usize;
            let input_vals: Vec<f32> = (0..count).map(|i| ((i as f32 * 0.13).sin()) * 0.5).collect();
            let input_buf = upload_maps(client, &input_vals, self.0);
            let region = Region {
                x: 0,
                y: 0,
                width,
                height,
            };

            let out_direct = empty(client, (width * height * 4) as usize * size_of::<f32>());
            last_layer(
                client,
                &network,
                &input_buf,
                region,
                region,
                peak,
                false,
                plane(&out_direct, width * 2, height * 2),
            )
            .expect("last_layer launches");

            let scratch = empty(
                client,
                (width * height) as usize * PADDED_CHANNELS * size_of::<f32>(),
            );
            let out_shuffled = empty(client, (width * height * 4) as usize * size_of::<f32>());
            padded_last_layer(client, &network, &input_buf, region, &scratch)
                .expect("padded_last_layer launches");
            shuffle(
                client,
                &scratch,
                region,
                region,
                peak,
                false,
                plane(&out_shuffled, width * 2, height * 2),
            )
            .expect("shuffle launches");
            client.sync().expect("last layer finishes");

            let direct = read_f32(client, &out_direct);
            let shuffled = read_f32(client, &out_shuffled);

            let input_f64: Vec<f64> = input_vals
                .iter()
                .map(|v| match self.0 {
                    Precision::F16 => f64::from(half::f16::from_f32(*v).to_f32()),
                    Precision::F32 => f64::from(*v),
                })
                .collect();
            let last_w = weights.layers.last().expect("has last layer");
            let conv = reference_conv3x3(&input_f64, width, height, last_w);
            let expected: Vec<f64> = reference_depth_to_space(&conv, width, height)
                .into_iter()
                .map(|v| v.clamp(0.0, 1.0) * f64::from(peak))
                .collect();

            let err_direct = direct
                .iter()
                .zip(&expected)
                .map(|(a, e)| (f64::from(*a) - *e).abs())
                .fold(0.0f64, f64::max);
            let err_shuffled = shuffled
                .iter()
                .zip(&expected)
                .map(|(a, e)| (f64::from(*a) - *e).abs())
                .fold(0.0f64, f64::max);

            (err_direct, err_shuffled)
        }
    }

    for (precision, bound) in [(Precision::F32, 1e-3), (Precision::F16, 1e-1)] {
        let (err_direct, err_shuffled) = backend().build(Task(precision));
        assert!(err_direct <= bound, "{precision:?} direct error {err_direct:e}");
        assert!(
            err_shuffled <= bound,
            "{precision:?} shuffled error {err_shuffled:e}"
        );
    }
}
