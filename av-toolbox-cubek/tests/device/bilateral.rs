use av_toolbox_cubek::bilateral::{BilateralPlanes, BilateralSettings, bilateral};
use av_toolbox_cubek::blur::{gaussian_weights, radius_for};
use av_toolbox_cubek::testing::{reference_bilateral, reference_blur};

use crate::neighbourhood::busy;
use crate::support::{assert_close, backend, empty, plane, read_f32, upload_f32};

fn on_device(
    input: &[f32],
    reference: &[f32],
    width: u32,
    height: u32,
    settings: BilateralSettings,
) -> Vec<f32> {
    let backend = backend();
    let client = backend.client();
    let bytes = size_of_val(input);

    let input_buf = upload_f32(client, input);
    let reference_buf = upload_f32(client, reference);
    let output = empty(client, bytes);
    let planes = BilateralPlanes {
        input: plane(&input_buf, width, height),
        reference: plane(&reference_buf, width, height),
        output: plane(&output, width, height),
    };

    bilateral(client, planes, settings).expect("bilateral should dispatch");

    read_f32(client, &output)
}

fn blurred_reference(input: &[f32], width: u32, height: u32, sigma_s: f32) -> Vec<f32> {
    let radius = radius_for(sigma_s);
    let weights = gaussian_weights(sigma_s, radius);

    reference_blur(input, width, height, &weights)
}

#[test]
fn the_bilateral_matches_the_reference() {
    let sizes = [(37, 23), (5, 5), (1, 9)];
    let sigma_values = [1.0f32, 5.0, 16.0];
    let sigma_r = 0.02;
    let peak = 255.0;

    let mut greatest_error = 0.0f32;

    for (width, height) in sizes {
        for sigma_s in sigma_values {
            let input = busy(width, height);
            let reference = blurred_reference(&input, width, height, sigma_s);
            let settings = BilateralSettings {
                sigma_s,
                sigma_r,
                peak,
            };

            let actual = on_device(&input, &reference, width, height, settings);
            let expected = reference_bilateral(&input, &reference, width, height, settings);

            for (got, want) in actual.iter().zip(&expected) {
                let error = (got - want).abs();
                greatest_error = greatest_error.max(error);
            }

            assert_close(&actual, &expected, 1e-3);
        }
    }

    assert!(
        greatest_error < 5e-4,
        "the greatest error was {greatest_error}, expected under 5e-4"
    );
}

#[test]
fn a_flat_plane_stays_flat_on_the_device() {
    let width = 9;
    let height = 9;
    let value = 42.0;
    let input = vec![value; (width * height) as usize];
    let reference = input.clone();
    let settings = BilateralSettings {
        sigma_s: 5.0,
        sigma_r: 0.02,
        peak: 255.0,
    };

    let output = on_device(&input, &reference, width, height, settings);

    assert!(output.iter().all(|sample| sample.is_finite()));

    for sample in output {
        assert!((sample - value).abs() < 1e-4, "{sample} was not {value}");
    }
}

#[test]
fn self_guided_bilateral_matches_guided_and_reference() {
    let backend = backend();
    let client = backend.client();

    for (width, height) in [(37, 23), (17, 17), (33, 19)] {
        let input = busy(width, height);
        let bytes = size_of_val(input.as_slice());
        let input_buf = upload_f32(client, &input);
        let reference_buf = upload_f32(client, &input);
        let self_output = empty(client, bytes);
        let guided_output = empty(client, bytes);

        let settings = BilateralSettings {
            sigma_s: 5.0,
            sigma_r: 0.02,
            peak: 255.0,
        };

        let self_planes = BilateralPlanes {
            input: plane(&input_buf, width, height),
            reference: plane(&input_buf, width, height),
            output: plane(&self_output, width, height),
        };
        bilateral(client, self_planes, settings).expect("self-guided bilateral should dispatch");

        let guided_planes = BilateralPlanes {
            input: plane(&input_buf, width, height),
            reference: plane(&reference_buf, width, height),
            output: plane(&guided_output, width, height),
        };
        bilateral(client, guided_planes, settings).expect("guided bilateral should dispatch");

        let self_actual = read_f32(client, &self_output);
        let guided_actual = read_f32(client, &guided_output);
        let expected = reference_bilateral(&input, &input, width, height, settings);

        assert_eq!(self_actual, guided_actual);
        assert_close(&self_actual, &expected, 5e-4);
    }
}
