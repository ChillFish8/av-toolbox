use av_toolbox_cubek::Edge;
use av_toolbox_cubek::blur::{
    BlurPlanes,
    FilterPlanes,
    Gaussian,
    MAX_RADIUS,
    MAX_SIGMA,
    STAGED_MAX_RADIUS,
    Separable,
    Smooth,
    Storage,
    TILED_MAX_RADIUS,
    WIDE_MIN_RADIUS,
    gaussian_weights,
    radius_for,
    smooth,
    vertical_121,
};
use av_toolbox_cubek::testing::{
    reference_blur,
    reference_blur_with_edge,
    reference_smooth_with_edge,
    reference_vertical_121_with_edge,
};

use crate::support::{
    assert_close,
    backend,
    empty,
    plane,
    read_f16,
    read_f32,
    seeded_plane,
    upload_f16,
    upload_f32,
};

fn run_blur(
    input: &[f32],
    width: u32,
    height: u32,
    sigma: f32,
    radius: u32,
    edge: Edge,
    storage: Storage,
) -> Vec<f32> {
    let backend = backend();
    let client = backend.client();
    let bytes = input.len() * storage.bytes();

    let input_buf = match storage {
        Storage::F32 => upload_f32(client, input),
        Storage::F16 => upload_f16(client, input),
    };
    let scratch = empty(client, bytes);
    let output = empty(client, bytes);
    let planes = BlurPlanes {
        input: plane(&input_buf, width, height),
        scratch: plane(&scratch, width, height),
        output: plane(&output, width, height),
    };

    let gaussian = Gaussian::with_radius(client, sigma, radius).expect("gaussian weights should upload");
    gaussian
        .apply_with_edge(client, planes, edge, storage)
        .expect("blur should dispatch");

    match storage {
        Storage::F32 => read_f32(client, &output),
        Storage::F16 => read_f16(client, &output, input.len()),
    }
}

fn step_edge_plane(width: u32, height: u32) -> Vec<f32> {
    (0..width * height)
        .map(|index| if index % width < width / 2 { 0.0 } else { 1.0 })
        .collect()
}

fn check(input: Vec<f32>, width: u32, height: u32, sigma: f32, radius: u32) {
    check_as(input, width, height, sigma, radius, Storage::F32, 1e-5);
}

fn check_as(
    input: Vec<f32>,
    width: u32,
    height: u32,
    sigma: f32,
    radius: u32,
    storage: Storage,
    tolerance: f32,
) {
    let weights = gaussian_weights(sigma, radius);
    let expected = reference_blur(&input, width, height, &weights);
    let blurred = run_blur(&input, width, height, sigma, radius, Edge::Reflect, storage);

    assert_close(&blurred, &expected, tolerance);
}

fn check_clamped(input: Vec<f32>, width: u32, height: u32, sigma: f32, radius: u32, tolerance: f32) {
    let weights = gaussian_weights(sigma, radius);
    let expected = reference_blur_with_edge(&input, width, height, &weights, Edge::Clamp);
    let blurred = run_blur(&input, width, height, sigma, radius, Edge::Clamp, Storage::F32);

    assert_close(&blurred, &expected, tolerance);
}

#[test]
fn an_impulse_blurs_into_the_kernel() {
    let mut input = vec![0.0f32; 9 * 7];
    input[3 * 9 + 4] = 1.0;

    check(input, 9, 7, 1.0, 3);
}

#[test]
fn a_ramp_of_odd_size_blurs_like_the_reference() {
    let input: Vec<f32> = (0..35).map(|index| index as f32 / 35.0).collect();

    check(input, 7, 5, 1.0, 4);
}

#[test]
fn a_radius_wider_than_the_plane_folds_back_inside() {
    let input: Vec<f32> = (0..35).map(|index| (index % 4) as f32).collect();

    check(input, 7, 5, 30.0, 100);
}

#[test]
fn a_wide_radius_wider_than_the_plane_folds_back_inside() {
    let input: Vec<f32> = (0..35).map(|index| (index % 4) as f32).collect();

    check_as(input, 7, 5, 25.0, 100, Storage::F32, 3e-3);
}

#[test]
fn a_single_row_blurs_only_along_the_row() {
    let input: Vec<f32> = (0..9).map(|index| index as f32).collect();

    check(input, 9, 1, 1.0, 2);
}

#[test]
fn an_f16_ramp_blurs_like_the_reference() {
    let input: Vec<f32> = (0..33 * 17)
        .map(|index| index as f32 / (33 * 17 - 1) as f32)
        .collect();

    check_as(input, 33, 17, 1.0, 4, Storage::F16, 2e-3);
}

#[test]
fn an_f16_plane_near_one_stays_within_rounding() {
    let input = vec![0.999f32; 24 * 20];

    check_as(input, 24, 20, 1.6, 7, Storage::F16, 2e-3);
}

#[test]
fn an_f16_zero_plane_stays_zero() {
    let input = vec![0.0f32; 16 * 16];
    let blurred = run_blur(&input, 16, 16, 1.0, 3, Edge::Reflect, Storage::F16);

    assert!(blurred.iter().all(|sample| *sample == 0.0));
}

#[test]
fn every_tiled_radius_matches_the_reference() {
    for radius in 1..=TILED_MAX_RADIUS {
        let input = seeded_plane(1921, 1081);
        let sigma = radius as f32 / 4.0;

        check(input, 1921, 1081, sigma, radius);
    }
}

#[test]
fn a_tiled_blur_of_a_tiny_plane_folds_back_inside() {
    let sigma = TILED_MAX_RADIUS as f32 / 4.0;

    for (width, height) in [(1, 7), (7, 1), (3, 3)] {
        let input = seeded_plane(width, height);

        check(input, width, height, sigma, TILED_MAX_RADIUS);
    }
}

#[test]
fn a_tiled_blur_matches_in_f16() {
    let input = seeded_plane(1921, 1081);

    check_as(input, 1921, 1081, 1.0, 4, Storage::F16, 2e-3);
}

fn truncated_sigma(radius: u32) -> f32 {
    radius as f32 / 3.0
}

#[test]
fn every_staged_radius_matches_the_reference() {
    for radius in [TILED_MAX_RADIUS + 1, 24, 48] {
        let input = seeded_plane(1921, 1081);
        let sigma = radius as f32 / 4.0;

        check(input, 1921, 1081, sigma, radius);
    }
}

#[test]
fn a_truncated_kernel_past_the_wide_minimum_matches_the_reference() {
    for radius in [100, 193] {
        let input = seeded_plane(1921, 1081);
        let sigma = truncated_sigma(radius);

        check(input, 1921, 1081, sigma, radius);
    }
}

#[test]
fn the_widest_staged_radius_matches_the_reference() {
    let input = seeded_plane(64, 48);

    check(input, 64, 48, MAX_SIGMA, STAGED_MAX_RADIUS - 1);
}

#[test]
fn a_staged_blur_of_a_tiny_plane_folds_back_inside() {
    for radius in [100, 193] {
        let sigma = truncated_sigma(radius);

        for (width, height) in [(7, 5), (1, 7), (7, 1)] {
            let input = seeded_plane(width, height);

            check(input, width, height, sigma, radius);
        }
    }
}

#[test]
fn a_staged_blur_matches_in_f16() {
    let input = seeded_plane(1921, 1081);

    check_as(input, 1921, 1081, 12.0, 48, Storage::F16, 2e-3);
}

#[test]
fn a_wide_blur_stays_within_the_limit() {
    let random = seeded_plane(1921, 1081);
    let step = step_edge_plane(1921, 1081);

    for input in [random, step] {
        check_as(input, 1921, 1081, 25.0, 100, Storage::F32, 1e-3);
    }
}

#[test]
fn every_wide_radius_stays_within_the_limit() {
    for radius in [WIDE_MIN_RADIUS, 64, 193] {
        let input = seeded_plane(1921, 1081);
        let sigma = radius as f32 / 4.0;

        check_as(input, 1921, 1081, sigma, radius, Storage::F32, 1e-3);
    }
}

#[test]
fn the_widest_blur_stays_within_the_limit() {
    let input = seeded_plane(64, 48);

    check_as(input, 64, 48, MAX_SIGMA, MAX_RADIUS, Storage::F32, 1e-3);
}

#[test]
fn a_wide_blur_of_a_tiny_plane_folds_back_inside() {
    for (width, height) in [(7, 5), (1, 7), (7, 1)] {
        let input = seeded_plane(width, height);

        check_as(input, width, height, 25.0, 100, Storage::F32, 1e-3);
    }
}

#[test]
fn a_wide_blur_matches_in_f16() {
    let input = seeded_plane(1921, 1081);

    check_as(input, 1921, 1081, 25.0, 100, Storage::F16, 2e-3);
}

const LONG_PLANE: (u32, u32) = (1, 2_100_000);

#[test]
fn a_plane_too_long_for_the_tile_grids_blurs_like_the_reference() {
    let (width, height) = LONG_PLANE;
    let cases = [(1.0, 4), (truncated_sigma(100), 100), (25.0, 100)];

    for (sigma, radius) in cases {
        let input = seeded_plane(width, height);

        check_as(input, width, height, sigma, radius, Storage::F32, 1e-5);
    }
}

#[test]
fn a_plane_too_long_for_the_tile_grids_blurs_like_the_reference_in_f16() {
    let (width, height) = LONG_PLANE;
    let cases = [(1.0, 4), (truncated_sigma(100), 100), (25.0, 100)];

    for (sigma, radius) in cases {
        let input = seeded_plane(width, height);

        check_as(input, width, height, sigma, radius, Storage::F16, 2e-3);
    }
}

const EXACT_LIMIT: f32 = 1e-5;
const WIDE_LIMIT: f32 = 1e-3;

const CLAMPED_TIERS: [(f32, u32, f32); 3] = [
    (1.0, 4, EXACT_LIMIT),
    (8.0, 24, EXACT_LIMIT),
    (25.0, 100, WIDE_LIMIT),
];

#[test]
fn every_tier_clamps_like_the_reference() {
    for (sigma, radius, limit) in CLAMPED_TIERS {
        let input = seeded_plane(1921, 1081);

        check_clamped(input, 1921, 1081, sigma, radius, limit);
    }

    let (width, height) = LONG_PLANE;
    for (sigma, radius, _) in CLAMPED_TIERS {
        let input = seeded_plane(width, height);

        check_clamped(input, width, height, sigma, radius, EXACT_LIMIT);
    }
}

#[test]
fn every_tier_clamps_a_tiny_plane_like_the_reference() {
    let sizes = [(1, 7), (7, 1), (3, 3), (1, 1), (2, 5)];

    for (sigma, radius, limit) in CLAMPED_TIERS {
        for (width, height) in sizes {
            let input = seeded_plane(width, height);

            check_clamped(input, width, height, sigma, radius, limit);
        }
    }
}

#[test]
fn the_wide_blur_clamps_within_the_limit() {
    let cases = [(50.0, 1921, 1081), (200.0, 1501, 41), (350.0, 1501, 41)];

    for (sigma, width, height) in cases {
        let input = seeded_plane(width, height);
        let radius = radius_for(sigma);

        check_clamped(input, width, height, sigma, radius, WIDE_LIMIT);
    }
}

#[test]
fn the_wide_blur_clamps_lines_far_shorter_than_its_warm_up() {
    let sigma = 350.0;
    let radius = radius_for(sigma);
    let sizes = [(1, 1081), (1081, 1), (1, 1), (7, 1), (33, 65)];

    for (width, height) in sizes {
        let input = seeded_plane(width, height);

        check_clamped(input, width, height, sigma, radius, WIDE_LIMIT);
    }
}

#[derive(Debug, Clone, Copy)]
enum Fixed {
    Smooth(Smooth),
    Vertical121,
}

fn run_fixed(
    input: &[f32],
    width: u32,
    height: u32,
    filter: Fixed,
    edge: Edge,
    storage: Storage,
) -> Vec<f32> {
    let backend = backend();
    let client = backend.client();
    let bytes = input.len() * storage.bytes();

    let input_buf = match storage {
        Storage::F32 => upload_f32(client, input),
        Storage::F16 => upload_f16(client, input),
    };
    let output = empty(client, bytes);
    let planes = FilterPlanes {
        input: plane(&input_buf, width, height),
        output: plane(&output, width, height),
    };

    match filter {
        Fixed::Smooth(kind) => smooth(client, planes, kind, edge, storage).expect("smooth should dispatch"),
        Fixed::Vertical121 => {
            vertical_121(client, planes, edge, storage).expect("vertical_121 should dispatch")
        },
    }

    match storage {
        Storage::F32 => read_f32(client, &output),
        Storage::F16 => read_f16(client, &output, input.len()),
    }
}

fn check_fixed(filter: Fixed, width: u32, height: u32, edge: Edge, storage: Storage, tolerance: f32) {
    let input = seeded_plane(width, height);
    let expected = match filter {
        Fixed::Smooth(kind) => reference_smooth_with_edge(&input, width, height, kind, edge),
        Fixed::Vertical121 => reference_vertical_121_with_edge(&input, width, height, edge),
    };
    let filtered = run_fixed(&input, width, height, filter, edge, storage);

    assert_close(&filtered, &expected, tolerance);
}

const FIXED_SIZES: [(u32, u32); 3] = [(1921, 1081), (1, 7), (7, 1)];

#[test]
fn every_smooth_matches_the_reference_at_each_edge() {
    for kind in [Smooth::Binomial, Smooth::Box] {
        for edge in [Edge::Reflect, Edge::Clamp] {
            for (width, height) in FIXED_SIZES {
                check_fixed(Fixed::Smooth(kind), width, height, edge, Storage::F32, 1e-6);
            }
        }
    }
}

#[test]
fn the_vertical_121_matches_the_reference_at_each_edge() {
    for edge in [Edge::Reflect, Edge::Clamp] {
        for (width, height) in FIXED_SIZES {
            check_fixed(Fixed::Vertical121, width, height, edge, Storage::F32, 1e-6);
        }
    }
}

#[test]
fn every_fixed_filter_matches_in_f16_at_each_edge() {
    let filters = [
        Fixed::Smooth(Smooth::Binomial),
        Fixed::Smooth(Smooth::Box),
        Fixed::Vertical121,
    ];

    for filter in filters {
        for edge in [Edge::Reflect, Edge::Clamp] {
            check_fixed(filter, 1921, 1081, edge, Storage::F16, 2e-3);
        }
    }
}

fn run_separable(
    input: &[f32],
    width: u32,
    height: u32,
    weights: &[f32],
    edge: Edge,
    storage: Storage,
) -> Vec<f32> {
    let backend = backend();
    let client = backend.client();
    let bytes = input.len() * storage.bytes();

    let input_buf = match storage {
        Storage::F32 => upload_f32(client, input),
        Storage::F16 => upload_f16(client, input),
    };
    let output = empty(client, bytes);
    let planes = FilterPlanes {
        input: plane(&input_buf, width, height),
        output: plane(&output, width, height),
    };

    let separable = Separable::new(client, weights).expect("separable weights should upload");
    separable
        .apply_as(client, planes, edge, storage)
        .expect("separable blur should dispatch");

    match storage {
        Storage::F32 => read_f32(client, &output),
        Storage::F16 => read_f16(client, &output, input.len()),
    }
}

fn check_separable(weights: &[f32], width: u32, height: u32, edge: Edge, storage: Storage, tolerance: f32) {
    let input = seeded_plane(width, height);
    let total: f32 = weights.iter().sum();
    let normalised: Vec<f32> = weights.iter().map(|weight| weight / total).collect();
    let expected = reference_blur_with_edge(&input, width, height, &normalised, edge);
    let blurred = run_separable(&input, width, height, weights, edge, storage);

    assert_close(&blurred, &expected, tolerance);
}

const SEPARABLE_WEIGHTS: [&[f32]; 4] = [
    &[1.0, 2.0, 1.0],
    &[1.0, 3.0, 4.0, 3.0, 1.0],
    &[1.0, 4.0, 8.0, 10.0, 8.0, 4.0, 1.0],
    &[1.0, 2.0, 3.0, 2.0, 1.0],
];

const SEPARABLE_SIZES: [(u32, u32); 4] = [(1921, 1081), (1, 7), (7, 1), (3, 3)];

#[test]
fn every_separable_matches_the_reference_at_each_edge() {
    for weights in SEPARABLE_WEIGHTS {
        for edge in [Edge::Reflect, Edge::Clamp] {
            for (width, height) in SEPARABLE_SIZES {
                check_separable(weights, width, height, edge, Storage::F32, 1e-6);
            }
        }
    }
}

#[test]
fn a_separable_matches_in_f16() {
    let weights = [1.0, 3.0, 4.0, 3.0, 1.0];

    check_separable(&weights, 1921, 1081, Edge::Reflect, Storage::F16, 2e-3);
}

const SEPARABLE_LONG_PLANES: [(u32, u32); 2] = [(1, 2_100_000), (2_100_000, 1)];

#[test]
fn a_separable_on_a_plane_too_long_for_the_tiles_matches() {
    let weights = [1.0, 3.0, 4.0, 3.0, 1.0];

    for (width, height) in SEPARABLE_LONG_PLANES {
        for edge in [Edge::Reflect, Edge::Clamp] {
            check_separable(&weights, width, height, edge, Storage::F32, 1e-6);
        }
    }
}

#[test]
fn a_separable_on_a_plane_too_long_for_the_tiles_matches_in_f16() {
    let (width, height) = LONG_PLANE;
    let weights = [1.0, 3.0, 4.0, 3.0, 1.0];

    check_separable(&weights, width, height, Edge::Clamp, Storage::F16, 2e-3);
}

#[test]
fn odd_sizes_match_across_small_tiled_large_tiled_and_staged_radii() {
    let sizes = [(33, 17), (1, 19), (19, 1)];
    let radii = [1, 2, 3, 4, 5, 16, 17, 32];

    for (width, height) in sizes {
        let input = seeded_plane(width, height);

        for radius in radii {
            let sigma = radius as f32 / 4.0;
            let weights = gaussian_weights(sigma, radius);

            for edge in [Edge::Reflect, Edge::Clamp] {
                let expected = reference_blur_with_edge(&input, width, height, &weights, edge);

                for (storage, tolerance) in [(Storage::F32, 1e-5), (Storage::F16, 2e-3)] {
                    let blurred = run_blur(&input, width, height, sigma, radius, edge, storage);
                    assert_close(&blurred, &expected, tolerance);
                }
            }
        }
    }
}

#[test]
fn wide_blur_matches_across_sigmas_edges_storages_and_odd_sizes() {
    let sizes = [(17, 17), (65, 63), (1, 19), (19, 1)];
    let sigmas = [16.0f32, 50.0, 200.0, 350.0];

    for (width, height) in sizes {
        let input = seeded_plane(width, height);

        for sigma in sigmas {
            let radius = radius_for(sigma);
            let weights = gaussian_weights(sigma, radius);

            for edge in [Edge::Clamp, Edge::Reflect] {
                let expected = reference_blur_with_edge(&input, width, height, &weights, edge);

                for (storage, tolerance) in [(Storage::F32, 1e-3), (Storage::F16, 2e-3)] {
                    let blurred = run_blur(&input, width, height, sigma, radius, edge, storage);
                    assert_close(&blurred, &expected, tolerance);
                }
            }
        }
    }
}

#[test]
fn wide_blur_reflect_matches_across_block_boundaries_and_period_wrap() {
    let cases = [
        (137, 129, 25.0f32),
        (137, 65, 50.0),
        (63, 41, 200.0),
        (137, 137, 350.0),
        (1920, 1080, 50.0),
    ];

    for (width, height, sigma) in cases {
        let input = seeded_plane(width, height);
        let radius = radius_for(sigma);

        check_as(input, width, height, sigma, radius, Storage::F32, 1e-3);
    }
}
