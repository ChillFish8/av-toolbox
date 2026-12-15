use av_toolbox_cubek::cnn::Precision;
use av_toolbox_cubek::dpir::{PACK, Variant, Weights};
use av_toolbox_cubek::testing::dpir::{GOLDEN_RUNS, GoldenRun, planes_of};
use av_toolbox_models::Store;

use super::network::widened;
use super::tiling::{Deblocked, largest_plane_error};
use crate::support::backend;

/// The largest absolute error allowed against ONNX Runtime in f32.
const F32_BOUND: f64 = 1e-5;

/// The largest absolute error allowed against ONNX Runtime in f16.
const F16_BOUND: f64 = 2e-3;

fn installed() -> Option<(Weights, Weights)> {
    let gray = installed_variant(Variant::Gray)?;
    let colour = installed_variant(Variant::Colour)?;

    Some((gray, colour))
}

fn installed_variant(variant: Variant) -> Option<Weights> {
    let store = Store::from_environment();

    let located = match store.find(PACK, variant.file_name()) {
        Ok(located) => located,
        Err(missing) => {
            println!(
                "the {variant:?} DPIR model is not installed, so the goldens are not checked: {missing}"
            );
            return None;
        },
    };

    let bytes = located.read().expect("the installed weights read");
    let parsed = Weights::parse(&bytes, variant);

    Some(parsed.expect("the installed weights parse"))
}

fn golden_error(run: &GoldenRun, weights: &Weights, precision: Precision) -> f64 {
    let channels = run.variant.image_channels() as usize;
    let planes = planes_of(run.input, run.width, run.height, channels);
    let expected_planes = planes_of(run.expected, run.width, run.height, channels);
    let expected = widened(&expected_planes);

    let task = Deblocked {
        weights,
        planes: &planes,
        width: run.width,
        height: run.height,
        output_width: run.width,
        strength: run.strength,
        peak: 1.0,
        precision,
        tile: None,
    };
    let (actual, _) = backend().build(task).expect("the golden deblocks");

    largest_plane_error(&actual, &expected)
}

fn check_goldens(precision: Precision, allowed: f64) {
    let Some((gray, colour)) = installed() else {
        return;
    };

    let mut largest = 0.0f64;
    for run in &GOLDEN_RUNS {
        let weights = match run.variant {
            Variant::Gray => &gray,
            Variant::Colour => &colour,
        };

        let error = golden_error(run, weights, precision);
        println!("{} {precision:?}: largest error {error:e}", run.name);
        largest = largest.max(error);
    }

    println!("every golden {precision:?}: largest error {largest:e}, bound {allowed:e}");
    assert!(
        largest <= allowed,
        "{precision:?}: error {largest:e} passes {allowed:e}"
    );
}

#[test]
fn every_golden_matches_in_f32() {
    check_goldens(Precision::F32, F32_BOUND);
}

#[test]
fn every_golden_matches_in_f16() {
    check_goldens(Precision::F16, F16_BOUND);
}
