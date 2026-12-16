use av_toolbox_cubek::artcnn::transform_input;
use av_toolbox_gpu::{BuildContext, BuildTask};

use crate::support::{backend, empty, read_f16, upload_f16};

const BT: [[f64; 4]; 4] = [
    [1.0, 0.0, -1.0, 0.0],
    [0.0, 1.0, 1.0, 0.0],
    [0.0, -1.0, 1.0, 0.0],
    [0.0, 1.0, 0.0, -1.0],
];

fn reference_transform(input: &[f32], width: u32, height: u32, features: u32) -> Vec<f32> {
    let tiles_x = width.div_ceil(2);
    let tiles_y = height.div_ceil(2);
    let num_tiles = (tiles_x * tiles_y) as usize;
    let channels = features as usize;
    let mut out = vec![0.0f32; 16 * num_tiles * channels];

    for ty in 0..tiles_y {
        for tx in 0..tiles_x {
            let tile_idx = (ty * tiles_x + tx) as usize;
            let base_r = (ty * 2) as i32 - 1;
            let base_c = (tx * 2) as i32 - 1;

            for ch in 0..channels {
                let mut d = [[0.0f64; 4]; 4];
                for (r, d_row) in d.iter_mut().enumerate() {
                    for (c, cell) in d_row.iter_mut().enumerate() {
                        let sr = base_r + r as i32;
                        let sc = base_c + c as i32;
                        if sr >= 0 && sc >= 0 && sr < height as i32 && sc < width as i32 {
                            let idx = ((sr as u32 * width + sc as u32) * features) as usize + ch;
                            *cell = f64::from(input[idx]);
                        }
                    }
                }

                let mut temp = [[0.0f64; 4]; 4];
                for r in 0..4 {
                    for c in 0..4 {
                        for k in 0..4 {
                            temp[r][c] += BT[r][k] * d[k][c];
                        }
                    }
                }

                for (pr, temp_row) in temp.iter().enumerate() {
                    for (pc, bt_row) in BT.iter().enumerate() {
                        let mut val = 0.0f64;
                        for k in 0..4 {
                            val += temp_row[k] * bt_row[k];
                        }
                        let pos = pr * 4 + pc;
                        let out_idx = (pos * num_tiles + tile_idx) * channels + ch;
                        out[out_idx] = half::f16::from_f64(val).to_f32();
                    }
                }
            }
        }
    }

    out
}

#[test]
fn winograd_input_transform_matches_reference() {
    struct Task;

    impl BuildTask for Task {
        type Output = ();

        fn run(self, build: &BuildContext) {
            let client = build.client();
            let (width, height, features) = (11u32, 9u32, 16u32);
            let count = (width * height * features) as usize;
            let input_vals: Vec<f32> = (0..count)
                .map(|i| half::f16::from_f32(((i as f32 * 0.29).sin()) * 2.0).to_f32())
                .collect();
            let tiles_x = width.div_ceil(2);
            let tiles_y = height.div_ceil(2);
            let out_count = (16 * tiles_x * tiles_y * features) as usize;

            let input_buf = upload_f16(client, &input_vals);
            let output_buf = empty(client, out_count * 2);

            transform_input(client, &input_buf, width, height, features, &output_buf)
                .expect("transform_input launches");
            client.sync().expect("transform_input syncs");

            let actual = read_f16(client, &output_buf, out_count);
            let expected = reference_transform(&input_vals, width, height, features);
            let err = actual
                .iter()
                .zip(&expected)
                .map(|(a, e)| (a - e).abs())
                .fold(0.0f32, f32::max);
            assert!(err <= 1e-3, "winograd input transform max error {err:e}");
        }
    }

    backend().build(Task);
}
