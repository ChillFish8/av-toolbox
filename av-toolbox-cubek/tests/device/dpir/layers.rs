use av_toolbox_cubek::cnn::{PADDED_CHANNELS, PaddedLastLayer, Precision, Region};
use av_toolbox_cubek::dpir::{
    HeadLayer,
    Placement,
    Variant,
    add_in_place,
    gather,
    head,
    matrix_product,
    scatter,
    tail,
    write_out,
};
use av_toolbox_cubek::testing::dpir::{reference_conv3x3, reference_head, synthetic_weights};
use av_toolbox_gpu::{BuildContext, BuildTask, GpuBuffer, GpuClient};

use crate::support::{backend, empty, plane, read_f16, read_f32, seeded_plane, upload_f16, upload_f32};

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

fn max_error(actual: &[f32], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected)
        .map(|(got, want)| (f64::from(*got) - *want).abs())
        .fold(0.0f64, f64::max)
}

#[test]
fn dpir_head_matches_reference_for_gray_and_colour() {
    struct Task(Variant, Precision);

    impl BuildTask for Task {
        type Output = f64;

        fn run(self, build: &BuildContext) -> Self::Output {
            let client = build.client();
            let weights = synthetic_weights(self.0, 2);
            let head_layer = HeadLayer::upload(client, &weights.layers()[0], self.1).expect("head uploads");
            let (width, height) = (10u32, 8u32);
            let channels = self.0.image_channels() as usize;
            let host_planes: Vec<Vec<f32>> = (0..channels).map(|_| seeded_plane(width, height)).collect();
            let dev_bufs: Vec<GpuBuffer> = host_planes.iter().map(|p| upload_f32(client, p)).collect();
            let dev_planes: Vec<_> = dev_bufs.iter().map(|b| plane(b, width, height)).collect();

            let placement = Placement {
                region: Region {
                    x: 0,
                    y: 0,
                    width: 16,
                    height: 8,
                },
                left: 3,
                top: 0,
            };
            let out_count = (placement.region.samples() * 64) as usize;
            let output = empty(client, out_count * self.1.bytes());

            head(client, &head_layer, &dev_planes, 1.0, 15.0, placement, &output).expect("head launches");
            client.sync().expect("head syncs");

            let actual = read_maps(client, &output, out_count, self.1);
            let host_f64: Vec<Vec<f64>> = host_planes
                .iter()
                .map(|p| p.iter().map(|v| f64::from(*v)).collect())
                .collect();
            let expected = reference_head(
                &host_f64,
                width,
                height,
                1.0,
                15.0,
                &weights.layers()[0],
                (0, 0, 16, 8, 3, 0),
            );

            max_error(&actual, &expected)
        }
    }

    for variant in [Variant::Gray, Variant::Colour] {
        for (precision, bound) in [(Precision::F32, 1e-5), (Precision::F16, 2e-3)] {
            let err = backend().build(Task(variant, precision));
            assert!(err <= bound, "{variant:?} {precision:?}: error {err:e}");
        }
    }
}

#[test]
fn dpir_gather_scatter_add_and_gemm_match_reference() {
    struct Task(Precision);

    impl BuildTask for Task {
        type Output = ();

        fn run(self, build: &BuildContext) {
            let client = build.client();
            let (width, height, channels) = (8u32, 6u32, 16u32);
            let count = (width * height * channels) as usize;
            let input_vals: Vec<f32> = (0..count)
                .map(|i| half::f16::from_f32((i as f32 * 0.01).sin()).to_f32())
                .collect();
            let input_f64: Vec<f64> = input_vals.iter().map(|v| f64::from(*v)).collect();

            let input = upload_maps(client, &input_vals, self.0);
            let gathered = empty(client, count * self.0.bytes());
            let scattered = empty(client, count * self.0.bytes());

            gather(client, &input, width, height, channels, self.0, &gathered).expect("gather");
            scatter(
                client,
                &gathered,
                width / 2,
                height / 2,
                channels,
                self.0,
                &scattered,
            )
            .expect("scatter");
            client.sync().expect("sync");

            let got_gathered = read_maps(client, &gathered, count, self.0);
            assert_eq!(got_gathered.len(), count);

            let got_scattered = read_maps(client, &scattered, count, self.0);
            assert!(max_error(&got_scattered, &input_f64) <= 1e-4);

            // add_in_place
            let addend = upload_maps(client, &input_vals, self.0);
            add_in_place(client, &scattered, &addend, count, self.0).expect("add_in_place");
            client.sync().expect("sync");
            let got_added = read_maps(client, &scattered, count, self.0);
            let exp_added: Vec<f64> = input_f64.iter().map(|v| v * 2.0).collect();
            assert!(max_error(&got_added, &exp_added) <= 2e-3);

            // matrix_product (16x32 * 32x16)
            let (m, k, n) = (20usize, 32usize, 16usize);
            let lhs_vals: Vec<f32> = (0..m * k)
                .map(|i| half::f16::from_f32(((i as f32) * 0.05).sin() * 0.25).to_f32())
                .collect();
            let rhs_vals: Vec<f32> = (0..k * n)
                .map(|i| half::f16::from_f32(((i as f32) * 0.07).cos() * 0.25).to_f32())
                .collect();
            let lhs = upload_maps(client, &lhs_vals, self.0);
            let rhs = upload_maps(client, &rhs_vals, self.0);
            let out = empty(client, m * n * self.0.bytes());

            matrix_product(client, &lhs, m, k, &rhs, n, self.0, &out).expect("gemm");
            client.sync().expect("sync");
            let got_gemm = read_maps(client, &out, m * n, self.0);

            let mut exp_gemm = vec![0.0f64; m * n];
            for row in 0..m {
                for col in 0..n {
                    let mut sum = 0.0f64;
                    for d in 0..k {
                        sum += f64::from(lhs_vals[row * k + d]) * f64::from(rhs_vals[d * n + col]);
                    }
                    exp_gemm[row * n + col] = sum;
                }
            }
            let bound = match self.0 {
                Precision::F32 => 1e-4,
                Precision::F16 => 2e-3,
            };
            assert!(max_error(&got_gemm, &exp_gemm) <= bound);
        }
    }

    for precision in [Precision::F32, Precision::F16] {
        backend().build(Task(precision));
    }
}

#[test]
fn dpir_tail_and_write_out_match_reference() {
    struct Task(Precision);

    impl BuildTask for Task {
        type Output = f64;

        fn run(self, build: &BuildContext) -> Self::Output {
            let client = build.client();
            let weights = synthetic_weights(Variant::Colour, 3);
            let tail_weight = weights.layers().last().expect("has tail");
            let tail_layer = PaddedLastLayer::upload(
                client,
                &tail_weight.values,
                None,
                tail_weight.in_channels,
                tail_weight.out_channels,
                self.0,
            )
            .expect("tail uploads");

            let (width, height) = (8u32, 8u32);
            let count = (width * height * tail_weight.in_channels) as usize;
            let input_vals: Vec<f32> = (0..count)
                .map(|i| half::f16::from_f32(((i as f32) * 0.03).sin() * 0.5).to_f32())
                .collect();
            let input = upload_maps(client, &input_vals, self.0);
            let scratch = empty(client, (width * height) as usize * PADDED_CHANNELS * 4);
            let region = Region {
                x: 0,
                y: 0,
                width,
                height,
            };

            tail(client, &tail_layer, &input, region, &scratch).expect("tail launches");

            let out_bufs: Vec<GpuBuffer> = (0..3)
                .map(|_| empty(client, (width * height) as usize * 4))
                .collect();
            let out_planes: Vec<_> = out_bufs.iter().map(|b| plane(b, width, height)).collect();
            let placement = Placement {
                region,
                left: 0,
                top: 0,
            };
            write_out(client, &scratch, placement, region, 3, 255.0, &out_planes).expect("write_out");
            client.sync().expect("sync");

            let input_f64: Vec<f64> = input_vals.iter().map(|v| f64::from(*v)).collect();
            let exp_tail = reference_conv3x3(&input_f64, width, height, tail_weight);

            let mut worst = 0.0f64;
            for (ch, buf) in out_bufs.iter().enumerate() {
                let actual = read_f32(client, buf);
                for sample in 0..(width * height) as usize {
                    let expected = exp_tail[sample * 3 + ch].clamp(0.0, 1.0) * 255.0;
                    worst = worst.max((f64::from(actual[sample]) - expected).abs());
                }
            }
            worst
        }
    }

    for (precision, bound) in [(Precision::F32, 1e-3), (Precision::F16, 2e-1)] {
        let err = backend().build(Task(precision));
        assert!(err <= bound, "tail+write_out {precision:?}: error {err:e}");
    }
}
