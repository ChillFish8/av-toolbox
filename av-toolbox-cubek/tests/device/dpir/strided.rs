use av_toolbox_cubek::cnn::{Precision, Stride, StridedLayer, run_strided};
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

fn seeded(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 40) as f32) / ((1u64 << 24) as f32);
            half::f16::from_f32((unit * 2.0 - 1.0) * 0.25).to_f32()
        })
        .collect()
}

#[test]
fn strided_down_and_up_match_reference_in_f32_and_f16() {
    struct Task(Precision, Stride);

    impl BuildTask for Task {
        type Output = f64;

        fn run(self, build: &BuildContext) -> Self::Output {
            let client = build.client();
            let (width, height, channels) = (12u32, 10u32, 64u32);
            let in_count = (width * height * channels) as usize;
            let input_vals = seeded(in_count, 7);

            match self.1 {
                Stride::Down => {
                    let k = (4 * channels) as usize;
                    let n = (2 * channels) as usize;
                    let weight_vals = seeded(k * n, 13);
                    let out_count = ((width / 2) * (height / 2) * 2 * channels) as usize;

                    let input = upload_maps(client, &input_vals, self.0);
                    let weights = upload_maps(client, &weight_vals, self.0);
                    let output = empty(client, out_count * self.0.bytes());

                    let layer = StridedLayer {
                        input: &input,
                        weights: &weights,
                        output: &output,
                        width,
                        height,
                        channels,
                        precision: self.0,
                        stride: Stride::Down,
                    };
                    run_strided(client, &layer).expect("strided down launches");
                    client.sync().expect("strided down syncs");

                    let actual = read_maps(client, &output, out_count, self.0);
                    let half_w = width / 2;
                    let half_h = height / 2;
                    let mut max_err = 0.0f64;
                    for oy in 0..half_h {
                        for ox in 0..half_w {
                            for oc in 0..n {
                                let mut sum = 0.0f64;
                                for tap in 0..4u32 {
                                    let sr = oy * 2 + tap / 2;
                                    let sc = ox * 2 + tap % 2;
                                    for ic in 0..channels {
                                        let in_i = ((sr * width + sc) * channels + ic) as usize;
                                        let row = (tap * channels + ic) as usize;
                                        sum += f64::from(input_vals[in_i])
                                            * f64::from(weight_vals[row * n + oc]);
                                    }
                                }
                                let out_i = ((oy * half_w + ox) as usize) * n + oc;
                                max_err = max_err.max((f64::from(actual[out_i]) - sum).abs());
                            }
                        }
                    }
                    max_err
                },
                Stride::Up => {
                    let out_c = (channels / 2) as usize;
                    let n = 4 * out_c;
                    let weight_vals = seeded(channels as usize * n, 17);
                    let out_count = (width * height * 4) as usize * out_c;

                    let input = upload_maps(client, &input_vals, self.0);
                    let weights = upload_maps(client, &weight_vals, self.0);
                    let output = empty(client, out_count * self.0.bytes());

                    let layer = StridedLayer {
                        input: &input,
                        weights: &weights,
                        output: &output,
                        width,
                        height,
                        channels,
                        precision: self.0,
                        stride: Stride::Up,
                    };
                    run_strided(client, &layer).expect("strided up launches");
                    client.sync().expect("strided up syncs");

                    let actual = read_maps(client, &output, out_count, self.0);
                    let out_w = width * 2;
                    let mut max_err = 0.0f64;
                    for iy in 0..height {
                        for ix in 0..width {
                            let sample = (iy * width + ix) as usize;
                            for tap in 0..4u32 {
                                let oy = iy * 2 + tap / 2;
                                let ox = ix * 2 + tap % 2;
                                for oc in 0..out_c {
                                    let col = tap as usize * out_c + oc;
                                    let mut sum = 0.0f64;
                                    for ic in 0..channels as usize {
                                        sum += f64::from(input_vals[sample * channels as usize + ic])
                                            * f64::from(weight_vals[ic * n + col]);
                                    }
                                    let out_i = ((oy * out_w + ox) as usize) * out_c + oc;
                                    max_err = max_err.max((f64::from(actual[out_i]) - sum).abs());
                                }
                            }
                        }
                    }
                    max_err
                },
            }
        }
    }

    for (precision, bound) in [(Precision::F32, 1e-4), (Precision::F16, 2e-3)] {
        for stride in [Stride::Down, Stride::Up] {
            let err = backend().build(Task(precision, stride));
            assert!(err <= bound, "{stride:?} {precision:?}: error {err:e}");
        }
    }
}
