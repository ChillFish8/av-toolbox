use half::f16;

use crate::artcnn::{Layer, Model, transform_weights, winograd_allowed};
use crate::cnn::kernels::winograd::transform_kernel;

/// A 3x3 kernel whose transform is exact in f16.
const KERNEL: [[f64; 3]; 3] = [[0.25, -1.5, 2.0], [0.75, 3.0, -0.5], [-2.25, 1.25, 0.125]];

/// `G g Gᵀ` of [KERNEL] with Lavin and Gray's `G`, worked out in f64 with numpy.
const TRANSFORMED: [[f64; 4]; 4] = [
    [0.25, 0.375, 1.875, 2.0],
    [-0.625, 0.78125, -0.59375, 0.8125],
    [-1.375, -0.84375, 0.78125, 1.3125],
    [-2.25, -0.4375, -1.6875, 0.125],
];

#[test]
fn the_kernel_transform_is_g_g_g_transposed_before_rounding() {
    let transformed = transform_kernel(&KERNEL);

    assert_eq!(transformed, TRANSFORMED);
}

#[test]
fn the_transformed_weights_lie_by_position_output_channel_and_input_channel() {
    let (out_channels, in_channels) = (2, 3);
    let mut weights = vec![f16::ZERO; out_channels * 9 * in_channels];

    for (tap_row, kernel_row) in KERNEL.iter().enumerate() {
        for (tap_column, weight) in kernel_row.iter().enumerate() {
            let tap = (3 + tap_row) * 3 + tap_column;
            weights[tap * in_channels + 2] = f16::from_f64(*weight);
        }
    }

    let layer = Layer {
        out_channels: out_channels as u32,
        in_channels: in_channels as u32,
        weights,
        bias: vec![f16::ZERO; out_channels],
    };

    let transformed = transform_weights(&layer);

    assert_eq!(transformed.len(), 16 * out_channels * in_channels);
    for (index, value) in transformed.iter().enumerate() {
        let position = index / (out_channels * in_channels);
        let out_channel = index / in_channels % out_channels;
        let in_channel = index % in_channels;
        let expected = match (out_channel, in_channel) {
            (1, 2) => TRANSFORMED[position / 4][position % 4],
            _ => 0.0,
        };

        assert_eq!(
            value.to_f64(),
            expected,
            "position {position}, {out_channel}, {in_channel}"
        );
    }
}

#[test]
fn the_transformed_weights_round_to_f16_once() {
    let tenth = f16::from_f64(0.1);
    let layer = Layer {
        out_channels: 1,
        in_channels: 1,
        weights: vec![tenth; 9],
        bias: vec![f16::ZERO],
    };

    let transformed = transform_weights(&layer);

    let exact = 2.25 * tenth.to_f64();
    assert_eq!(transformed[5], f16::from_f64(exact));
    assert_ne!(f16::from_f64(exact).to_f64(), exact);
}

#[test]
fn winograd_is_allowed_for_r8f64_and_r16f96() {
    for model in [Model::R8F64, Model::R16F96] {
        assert!(winograd_allowed(model), "{model:?}");
    }
}
