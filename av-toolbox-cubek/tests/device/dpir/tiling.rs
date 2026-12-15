use av_toolbox_cubek::cnn::{CnnError, LayerRun, Precision};
use av_toolbox_cubek::dpir::{
    Dpir,
    DpirMaps,
    DpirPlanes,
    Variant,
    Weights,
    deblock,
    scratch_sizes,
    tile_sizes,
    warm_up,
};
use av_toolbox_cubek::testing::dpir::synthetic_weights;
use av_toolbox_gpu::{BuildContext, BuildTask, GpuBuffer};

use crate::support::{backend, empty, plane, read_f32, seeded_plane, upload_f32};

pub struct Deblocked<'a> {
    pub weights: &'a Weights,
    pub planes: &'a [Vec<f32>],
    pub width: u32,
    pub height: u32,
    pub output_width: u32,
    pub strength: f32,
    pub peak: f32,
    pub precision: Precision,
    pub tile: Option<u32>,
}

impl BuildTask for Deblocked<'_> {
    type Output = Result<(Vec<Vec<f32>>, Vec<LayerRun>), CnnError>;

    fn run(self, build: &BuildContext) -> Self::Output {
        let client = build.client();
        let dpir = Dpir::upload(client, self.weights, self.precision);
        let sizes = match self.tile {
            Some(tile) => tile_sizes(self.precision, self.width, self.height, tile),
            None => scratch_sizes(self.precision, self.width, self.height, 0),
        };

        let in_bufs: Vec<GpuBuffer> = self.planes.iter().map(|p| upload_f32(client, p)).collect();
        let out_samples = (self.output_width * self.height) as usize;
        let out_bufs: Vec<GpuBuffer> = (0..self.planes.len())
            .map(|_| empty(client, out_samples * size_of::<f32>()))
            .collect();
        let in_planes: Vec<_> = in_bufs
            .iter()
            .map(|b| plane(b, self.width, self.height))
            .collect();
        let out_planes: Vec<_> = out_bufs
            .iter()
            .map(|b| plane(b, self.output_width, self.height))
            .collect();

        let level_bufs: [[GpuBuffer; 4]; 4] =
            std::array::from_fn(|level| std::array::from_fn(|_| empty(client, sizes.level_bytes[level])));
        let maps = DpirMaps {
            levels: std::array::from_fn(|level| std::array::from_fn(|slot| &level_bufs[level][slot])),
        };
        let planes = DpirPlanes {
            inputs: &in_planes,
            outputs: &out_planes,
        };

        let runs = deblock(client, &dpir, planes, self.strength, self.peak, sizes.tile, maps)?;
        client.sync()?;

        let results = out_bufs.iter().map(|b| read_f32(client, b)).collect();
        Ok((results, runs))
    }
}

pub fn largest_plane_error(actual: &[Vec<f32>], expected: &[Vec<f64>]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected)
        .flat_map(|(a, e)| {
            assert_eq!(a.len(), e.len());
            a.iter().zip(e).map(|(g, w)| (f64::from(*g) - *w).abs())
        })
        .fold(0.0f64, f64::max)
}

#[test]
fn dpir_warm_up_and_tiled_deblock_succeed() {
    struct WarmTask(Precision);

    impl BuildTask for WarmTask {
        type Output = ();

        fn run(self, build: &BuildContext) {
            let client = build.client();
            let weights = synthetic_weights(Variant::Gray, 5);
            let dpir = Dpir::upload(client, &weights, self.0);
            let sizes = tile_sizes(self.0, 24, 24, 16);
            let level_bufs: [[GpuBuffer; 4]; 4] =
                std::array::from_fn(|level| std::array::from_fn(|_| empty(client, sizes.level_bytes[level])));
            let maps = DpirMaps {
                levels: std::array::from_fn(|level| std::array::from_fn(|slot| &level_bufs[level][slot])),
            };

            let runs = warm_up(client, &dpir, 24, 24, sizes.tile, maps).expect("warm_up succeeds");
            assert!(!runs.is_empty());
        }
    }

    for precision in [Precision::F32, Precision::F16] {
        backend().build(WarmTask(precision));
    }

    let weights = synthetic_weights(Variant::Gray, 6);
    let planes = vec![seeded_plane(20, 18)];
    let (tiled, _) = backend()
        .build(Deblocked {
            weights: &weights,
            planes: &planes,
            width: 20,
            height: 18,
            output_width: 20,
            strength: 10.0,
            peak: 1.0,
            precision: Precision::F32,
            tile: Some(8),
        })
        .expect("tiled deblock succeeds");
    assert_eq!(tiled[0].len(), 20 * 18);
}
