use av_toolbox_cubek::cnn::{Precision, Region};
use av_toolbox_cubek::dpir::{Dpir, DpirMaps, DpirPlanes, Placement, Variant, level_bytes, run_region};
use av_toolbox_cubek::testing::dpir::{reference_dpir, synthetic_weights};
use av_toolbox_gpu::{BuildContext, BuildTask, GpuBuffer};

use crate::support::{backend, empty, plane, read_f32, seeded_plane, upload_f32};

pub fn widened(planes: &[Vec<f32>]) -> Vec<Vec<f64>> {
    planes
        .iter()
        .map(|p| p.iter().map(|v| f64::from(*v)).collect())
        .collect()
}

#[test]
fn dpir_run_region_matches_reference_in_f32_and_f16() {
    struct Task(Variant, Precision);

    impl BuildTask for Task {
        type Output = f64;

        fn run(self, build: &BuildContext) -> Self::Output {
            let client = build.client();
            let weights = synthetic_weights(self.0, 4);
            let dpir = Dpir::upload(client, &weights, self.1);
            let (width, height) = (16u32, 16u32);
            let channels = self.0.image_channels() as usize;

            let host_inputs: Vec<Vec<f32>> = (0..channels).map(|_| seeded_plane(width, height)).collect();
            let in_bufs: Vec<GpuBuffer> = host_inputs.iter().map(|p| upload_f32(client, p)).collect();
            let out_bufs: Vec<GpuBuffer> = (0..channels)
                .map(|_| empty(client, (width * height) as usize * 4))
                .collect();
            let in_planes: Vec<_> = in_bufs.iter().map(|b| plane(b, width, height)).collect();
            let out_planes: Vec<_> = out_bufs.iter().map(|b| plane(b, width, height)).collect();

            let bytes = level_bytes(self.1, width, height);
            let level_bufs: [[GpuBuffer; 4]; 4] =
                std::array::from_fn(|level| std::array::from_fn(|_| empty(client, bytes[level])));
            let maps = DpirMaps {
                levels: std::array::from_fn(|level| std::array::from_fn(|slot| &level_bufs[level][slot])),
            };

            let region = Region {
                x: 0,
                y: 0,
                width,
                height,
            };
            let placement = Placement {
                region,
                left: 0,
                top: 0,
            };
            let planes = DpirPlanes {
                inputs: &in_planes,
                outputs: &out_planes,
            };

            let runs = run_region(client, &dpir, &planes, 15.0, 1.0, placement, region, maps)
                .expect("run_region succeeds");
            client.sync().expect("sync");
            assert_eq!(runs.len(), 56);

            let actual: Vec<Vec<f32>> = out_bufs.iter().map(|b| read_f32(client, b)).collect();
            let inputs_f64 = widened(&host_inputs);
            let expected = reference_dpir(&weights, &inputs_f64, width, height, 1.0, 15.0);

            actual
                .iter()
                .zip(&expected)
                .flat_map(|(a, e)| a.iter().zip(e).map(|(g, w)| (f64::from(*g) - *w).abs()))
                .fold(0.0f64, f64::max)
        }
    }

    for variant in [Variant::Gray, Variant::Colour] {
        for (precision, bound) in [(Precision::F32, 1e-4), (Precision::F16, 2e-3)] {
            let err = backend().build(Task(variant, precision));
            assert!(err <= bound, "{variant:?} {precision:?}: error {err:e}");
        }
    }
}
