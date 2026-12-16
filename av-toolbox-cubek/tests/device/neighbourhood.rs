use av_toolbox_cubek::neighbourhood::{
    BinomialChain,
    ChainPlanes,
    Extreme,
    MinBlurPlanes,
    NeighbourPlanes,
    Shape,
    Smooth,
    Spread,
    Step,
    chain,
    extreme,
    median,
    min_blur,
    prewitt,
    smooth,
    spread,
};
use av_toolbox_cubek::testing::{
    SplitMix,
    reference_chain,
    reference_extreme,
    reference_median,
    reference_min_blur,
    reference_prewitt,
    reference_smooth,
    reference_spread,
};

use crate::support::{assert_close, backend, empty, plane, read_f32, seeded_plane, upload_f32};

#[derive(Debug, Clone, Copy)]
pub enum Operation {
    Extreme(Extreme, Shape),
    Smooth(Smooth),
    Median(u32),
    Prewitt(f32),
    MinBlur(u32),
    BinomialChain(u32),
    Spread(Spread),
}

pub fn on_device(input: &[f32], width: u32, height: u32, operation: Operation) -> Vec<f32> {
    let backend = backend();
    let client = backend.client();
    let bytes = size_of_val(input);

    let input_buf = upload_f32(client, input);
    let output = empty(client, bytes);
    let input_plane = plane(&input_buf, width, height);
    let output_plane = plane(&output, width, height);

    match operation {
        Operation::Extreme(which, shape) => {
            let planes = NeighbourPlanes {
                input: input_plane,
                output: output_plane,
            };
            extreme(client, planes, which, shape).expect("extreme should dispatch");
        },
        Operation::Smooth(which) => {
            let planes = NeighbourPlanes {
                input: input_plane,
                output: output_plane,
            };
            smooth(client, planes, which).expect("smooth should dispatch");
        },
        Operation::Median(radius) => {
            let planes = NeighbourPlanes {
                input: input_plane,
                output: output_plane,
            };
            median(client, planes, radius).expect("median should dispatch");
        },
        Operation::Prewitt(peak) => {
            let planes = NeighbourPlanes {
                input: input_plane,
                output: output_plane,
            };
            prewitt(client, planes, peak).expect("prewitt should dispatch");
        },
        Operation::MinBlur(radius) => {
            let blurred = empty(client, bytes);
            let median_plane = empty(client, bytes);
            let planes = MinBlurPlanes {
                input: input_plane,
                blurred: plane(&blurred, width, height),
                median: plane(&median_plane, width, height),
                output: output_plane,
            };
            let blur = BinomialChain::new(client, radius).expect("binomial chain should build");
            min_blur(client, planes, &blur).expect("min_blur should dispatch");
        },
        Operation::BinomialChain(radius) => {
            let planes = NeighbourPlanes {
                input: input_plane,
                output: output_plane,
            };
            let blur = BinomialChain::new(client, radius).expect("binomial chain should build");
            blur.apply(client, planes)
                .expect("binomial chain should dispatch");
        },
        Operation::Spread(which) => {
            let planes = NeighbourPlanes {
                input: input_plane,
                output: output_plane,
            };
            spread(client, planes, which).expect("spread should dispatch");
        },
    }

    read_f32(client, &output)
}

pub fn busy(width: u32, height: u32) -> Vec<f32> {
    (0..width * height)
        .map(|index| {
            let column = index % width;
            let row = index / width;
            ((column * 37 + row * 11 + (column * row) % 17) % 256) as f32
        })
        .collect()
}

#[test]
fn every_extreme_and_shape_matches_the_reference() {
    let shapes = [
        Shape::Square,
        Shape::Plus,
        Shape::Horizontal,
        Shape::Vertical,
        Shape::Corners,
    ];

    for which in [Extreme::Maximum, Extreme::Minimum] {
        for shape in shapes {
            for (width, height) in [(37, 23), (1, 5), (4, 1)] {
                let input = busy(width, height);
                let operation = Operation::Extreme(which, shape);

                let actual = on_device(&input, width, height, operation);
                let expected = reference_extreme(&input, width, height, which, shape);

                assert_eq!(actual, expected, "{which:?} {shape:?} {width}x{height}");
            }
        }
    }
}

#[test]
fn both_blurs_match_the_reference() {
    for which in [Smooth::Binomial, Smooth::Box] {
        for (width, height) in [(37, 23), (1, 5), (2, 5), (5, 1), (5, 2)] {
            let input = busy(width, height);
            let operation = Operation::Smooth(which);

            let actual = on_device(&input, width, height, operation);
            let expected = reference_smooth(&input, width, height, which);

            assert_close(&actual, &expected, 1e-3);
        }
    }
}

#[test]
fn every_median_radius_matches_the_reference() {
    for radius in 1..=3 {
        for (width, height) in [(29, 17), (2, 9)] {
            let input = busy(width, height);
            let operation = Operation::Median(radius);

            let actual = on_device(&input, width, height, operation);
            let expected = reference_median(&input, width, height, radius);

            assert_eq!(actual, expected, "radius {radius} {width}x{height}");
        }
    }
}

#[test]
fn prewitt_matches_the_reference() {
    for (width, height) in [(37, 23), (1, 5), (2, 5), (5, 1), (5, 2)] {
        let input = busy(width, height);
        let operation = Operation::Prewitt(255.0);

        let actual = on_device(&input, width, height, operation);
        let expected = reference_prewitt(&input, width, height, 255.0);

        assert_eq!(actual, expected, "{width}x{height}");
    }
}

fn triangle(value: u32, period: u32) -> u32 {
    let position = value % period;
    let half = period / 2;

    if position <= half {
        position
    } else {
        period - position
    }
}

fn branchy(width: u32, height: u32) -> Vec<f32> {
    let noise = busy(width, height);

    (0..width * height)
        .map(|index| {
            let column = index % width;
            let row = index / width;
            let horizontal = triangle(column, 13) as f32 * 15.0;
            let vertical = triangle(row, 6) as f32 * 10.0;
            let local_noise = noise[index as usize] % 11.0;

            horizontal + vertical + local_noise
        })
        .collect()
}

fn radius_2_branch_counts(input: &[f32], width: u32, height: u32) -> (usize, usize, usize) {
    let blurred_once = reference_smooth(input, width, height, Smooth::Binomial);
    let blurred = reference_smooth(&blurred_once, width, height, Smooth::Box);
    let median_plane = reference_median(input, width, height, 2);

    let mut source_count = 0;
    let mut blurred_count = 0;
    let mut median_count = 0;

    for index in 0..input.len() {
        let toward_blur = input[index] - blurred[index];
        let toward_median = input[index] - median_plane[index];

        if toward_blur * toward_median < 0.0 {
            source_count += 1;
        } else if toward_blur.abs() < toward_median.abs() {
            blurred_count += 1;
        } else {
            median_count += 1;
        }
    }

    (source_count, blurred_count, median_count)
}

#[test]
fn every_min_blur_radius_matches_the_reference() {
    for radius in 1..=3 {
        for (width, height) in [(29, 17), (2, 9)] {
            let input = busy(width, height);
            let operation = Operation::MinBlur(radius);

            let actual = on_device(&input, width, height, operation);
            let expected = reference_min_blur(&input, width, height, radius);

            assert_close(&actual, &expected, 1e-3);
        }
    }

    let width = 29;
    let height = 17;
    let input = branchy(width, height);
    let operation = Operation::MinBlur(2);

    let actual = on_device(&input, width, height, operation);
    let expected = reference_min_blur(&input, width, height, 2);
    assert_close(&actual, &expected, 1e-3);

    let samples = (width * height) as f32;
    let (source_count, blurred_count, median_count) = radius_2_branch_counts(&input, width, height);
    let source_share = source_count as f32 / samples;
    let blurred_share = blurred_count as f32 / samples;
    let median_share = median_count as f32 / samples;

    assert!(source_share >= 0.05, "source branch was only {source_share}");
    assert!(blurred_share >= 0.05, "blurred branch was only {blurred_share}");
    assert!(median_share >= 0.05, "median branch was only {median_share}");
}

#[test]
fn min_blur_on_a_narrow_plane_matches_the_reference() {
    let input = seeded_plane(7, 1);

    for radius in 1..=3 {
        let operation = Operation::MinBlur(radius);

        let actual = on_device(&input, 7, 1, operation);
        let expected = reference_min_blur(&input, 7, 1, radius);

        assert_close(&actual, &expected, 1e-6);
    }
}

fn reference_binomial_chain(input: &[f32], width: u32, height: u32, radius: u32) -> Vec<f32> {
    let mut blurred = reference_smooth(input, width, height, Smooth::Binomial);
    for _ in 1..radius {
        blurred = reference_smooth(&blurred, width, height, Smooth::Box);
    }

    blurred
}

#[test]
fn every_binomial_chain_matches_the_smooth_chain() {
    let sizes = [(37, 23), (1, 7), (7, 1), (2, 9), (3, 3)];

    for radius in 1..=3 {
        for (width, height) in sizes {
            let input = seeded_plane(width, height);
            let operation = Operation::BinomialChain(radius);

            let actual = on_device(&input, width, height, operation);
            let expected = reference_binomial_chain(&input, width, height, radius);

            assert_close(&actual, &expected, 1e-6);
        }
    }
}

fn changed_share(input: &[f32], expected: &[f32], tolerance: f32) -> f32 {
    let changed = input
        .iter()
        .zip(expected.iter())
        .filter(|(before, after)| (*before - *after).abs() > tolerance)
        .count();

    changed as f32 / input.len() as f32
}

#[test]
fn both_spreads_match_the_reference() {
    for which in [Spread::Inflate, Spread::Deflate] {
        for (width, height) in [(37, 23), (1, 5), (2, 2)] {
            let input = busy(width, height);
            let operation = Operation::Spread(which);

            let actual = on_device(&input, width, height, operation);
            let expected = reference_spread(&input, width, height, which);

            assert_close(&actual, &expected, 1e-3);
        }
    }

    let width = 37;
    let height = 23;
    let input = busy(width, height);

    for which in [Spread::Inflate, Spread::Deflate] {
        let expected = reference_spread(&input, width, height, which);
        let changed_fraction = changed_share(&input, &expected, 1e-6);
        let unchanged_fraction = 1.0 - changed_fraction;

        assert!(
            changed_fraction >= 0.1,
            "{which:?} changed only {changed_fraction}"
        );
        assert!(
            unchanged_fraction >= 0.1,
            "{which:?} left only {unchanged_fraction} alone"
        );
    }
}

struct ChainRun {
    output: Vec<f32>,
    input_after: Vec<f32>,
}

fn run_chain(input: &[f32], width: u32, height: u32, steps: &[Step]) -> ChainRun {
    let backend = backend();
    let client = backend.client();
    let bytes = size_of_val(input);

    let input_buf = upload_f32(client, input);
    let scratch = empty(client, bytes);
    let output = empty(client, bytes);
    let planes = ChainPlanes {
        input: plane(&input_buf, width, height),
        scratch: plane(&scratch, width, height),
        output: plane(&output, width, height),
    };
    chain(client, planes, steps).expect("chain should dispatch");

    ChainRun {
        output: read_f32(client, &output),
        input_after: read_f32(client, &input_buf),
    }
}

fn largest_error(actual: &[f32], expected: &[f32]) -> f32 {
    actual
        .iter()
        .zip(expected)
        .map(|(got, want)| (got - want).abs())
        .fold(0.0, f32::max)
}

#[test]
fn odd_and_even_chains_land_in_the_output() {
    let odd_steps = vec![
        Step::Extreme(Extreme::Maximum, Shape::Square),
        Step::Spread(Spread::Inflate),
        Step::Extreme(Extreme::Minimum, Shape::Plus),
    ];
    let even_steps = vec![
        Step::Spread(Spread::Deflate),
        Step::Extreme(Extreme::Maximum, Shape::Horizontal),
        Step::Spread(Spread::Inflate),
        Step::Extreme(Extreme::Minimum, Shape::Corners),
    ];

    for steps in [odd_steps, even_steps] {
        for (width, height) in [(37, 23), (1, 5), (2, 2)] {
            let input = busy(width, height);
            let label = format!("{} steps {width}x{height}", steps.len());
            let expected = reference_chain(&input, width, height, &steps);
            let run = run_chain(&input, width, height, &steps);

            let error = largest_error(&run.output, &expected);
            println!("{label}: largest error {error}");
            assert_eq!(run.output, expected, "{label}: the output differs");
            assert_eq!(run.input_after, input, "{label}: the input changed");
        }
    }
}

#[test]
fn a_single_step_chain_lands_in_the_output_and_leaves_the_input() {
    let steps = vec![Step::Extreme(Extreme::Maximum, Shape::Square)];
    let (width, height) = (37, 23);
    let input = busy(width, height);
    let expected = reference_chain(&input, width, height, &steps);
    let run = run_chain(&input, width, height, &steps);

    assert_eq!(run.output, expected, "the output differs");
    assert_eq!(run.input_after, input, "the input changed");
}

fn check_median(input: &[f32], width: u32, height: u32) {
    for radius in 1..=3 {
        let operation = Operation::Median(radius);

        let actual = on_device(input, width, height, operation);
        let expected = reference_median(input, width, height, radius);

        assert_eq!(actual, expected, "radius {radius} {width}x{height}");
    }
}

#[test]
fn a_random_median_matches_the_reference() {
    let width = 1921;
    let height = 1081;
    let mut random = SplitMix(0x003e_d1a4);
    let input: Vec<f32> = (0..width * height).map(|_| random.unit()).collect();

    check_median(&input, width, height);
}

#[test]
fn a_median_of_few_values_matches_the_reference() {
    let width = 67;
    let height = 45;
    let mut random = SplitMix(0x7135);
    let input: Vec<f32> = (0..width * height).map(|_| random.below(4) as f32).collect();

    check_median(&input, width, height);
}

#[test]
fn a_thin_plane_median_matches_the_reference() {
    for (width, height) in [(1, 7), (7, 1), (2, 2)] {
        let input = busy(width, height);

        check_median(&input, width, height);
    }
}

#[test]
fn non_tile_multiple_and_degenerate_sizes_match_the_reference() {
    let sizes = [(17, 17), (33, 19), (1, 1), (1, 19), (19, 1)];
    let shapes = [
        Shape::Square,
        Shape::Plus,
        Shape::Horizontal,
        Shape::Vertical,
        Shape::Corners,
    ];

    for (width, height) in sizes {
        let input = seeded_plane(width, height);

        check_median(&input, width, height);

        for radius in 1..=3 {
            let actual = on_device(&input, width, height, Operation::MinBlur(radius));
            let expected = reference_min_blur(&input, width, height, radius);
            assert_close(&actual, &expected, 1e-6);
        }

        for which in [Extreme::Maximum, Extreme::Minimum] {
            for shape in shapes {
                let actual = on_device(&input, width, height, Operation::Extreme(which, shape));
                let expected = reference_extreme(&input, width, height, which, shape);
                assert_eq!(actual, expected, "{which:?} {shape:?} {width}x{height}");
            }
        }

        for which in [Spread::Inflate, Spread::Deflate] {
            let actual = on_device(&input, width, height, Operation::Spread(which));
            let expected = reference_spread(&input, width, height, which);
            assert_eq!(actual, expected, "{which:?} {width}x{height}");
        }
    }
}
