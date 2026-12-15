mod hysteresis;
#[cfg(test)]
mod tests;

// Slice 1A: core-ops

#[cfg(any())]
mod depth;
#[cfg(any())]
mod matrix;
#[cfg(any())]
mod padding;

// Slice 1C: blur + neighbourhood

#[cfg(any())]
mod bilateral;
#[cfg(any())]
mod neighbourhood;
#[cfg(any())]
mod rgvs;

// Slice 1E: deband + deblock

#[cfg(any())]
mod deband;
#[cfg(any())]
mod h264;
#[cfg(any())]
mod pp7;
#[cfg(any())]
mod qed;

// Slice 1H: motion + degrain

#[cfg(any())]
mod degrain;
#[cfg(any())]
mod motion;
#[cfg(any())]
mod normalise;

// Slice 1D: resize + retinex + warp

#[cfg(any())]
mod resize;
#[cfg(any())]
mod retinex;
#[cfg(any())]
mod warp;

// Slice 1B: analysis

#[cfg(any())]
mod edges;
#[cfg(any())]
mod heatmap;
#[cfg(any())]
mod labels;
#[cfg(any())]
mod lineart;

// Slice 1F: dehalo

#[cfg(any())]
mod dehalo;
#[cfg(any())]
mod dering;

// Slice 1G: deinterlace + ivtc

#[cfg(any())]
mod bwdif;
#[cfg(any())]
mod ivtc;
#[cfg(any())]
mod qtgmc;

// Slice 1I: aa

#[cfg(any())]
mod based;
#[cfg(any())]
mod eedi2;
#[cfg(any())]
mod eedi3;
#[cfg(any())]
mod sangnom;

// Wave 2: CNN networks

#[cfg(any())]
mod artcnn;
#[cfg(any())]
mod cnn;
#[cfg(any())]
pub mod dpir;
#[cfg(any())]
mod tuning;

use std::fmt::{Debug, Display};

// Re-exports for Wave 2: CNN networks
#[cfg(any())]
pub use self::artcnn::{
    GOLDEN_R8F64,
    golden_input,
    reference_artcnn,
    reference_conv3x3,
    reference_depth_to_space,
    reference_silu,
    synthetic_weights,
};
// Re-exports for Slice 1I: aa
#[cfg(any())]
pub use self::based::{
    BOUND_MASK_PEAK,
    BasedFinish,
    BasedParameters,
    BasedStages,
    Direction,
    peak_of,
    reference_based_aa,
    reference_based_finish,
    reference_based_mask,
    reference_binarize_prewitt,
    reference_box_halve,
    reference_double_mclip,
    reference_median_of_three,
    reference_pscale_blend,
    reference_supersample,
};
// Re-exports for Slice 1C: blur + neighbourhood
#[cfg(any())]
pub use self::bilateral::{reference_bilateral, reference_range_weight};
// Re-exports for Slice 1G: deinterlace + ivtc
#[cfg(any())]
pub use self::bwdif::{BWDIF_FIXTURES, BwdifFixture, BwdifReferencePlanes, reference_bwdif};
#[cfg(any())]
pub use self::cnn::{SyntheticLayer, reference_layer, reference_relu, synthetic_layer};
// Re-exports for Slice 1E: deband + deblock
#[cfg(any())]
pub use self::deband::{reference_deband, reference_deband_codes};
// Re-exports for Slice 1H: motion + degrain
#[cfg(any())]
pub use self::degrain::{ReferenceNeighbour, reference_degrain, reference_scene_changed};
// Re-exports for Slice 1F: dehalo
#[cfg(any())]
pub use self::dehalo::{
    reference_dehalo_alpha,
    reference_edge_clean,
    reference_fine_dehalo,
    reference_merge_masked,
    reference_yahr,
};
// Re-exports for Slice 1A: core-ops
#[cfg(any())]
pub use self::depth::{reference_depth, reference_float_depth};
#[cfg(any())]
pub use self::dering::{reference_hq_dering, reference_ring_mask};
// Re-exports for Slice 1B: analysis
#[cfg(any())]
pub use self::edges::{reference_add_capped, reference_binarize, reference_edges};
#[cfg(any())]
pub use self::eedi2::{
    EEDI2_FIXTURES,
    Eedi2Fixture,
    Eedi2Parameters,
    Eedi2Stages,
    reference_eedi2_antialias,
    reference_eedi2_field,
    reference_eedi2_field_stages,
    reference_fill_round,
};
#[cfg(any())]
pub use self::eedi3::{
    CheckOrder,
    CloseDecisionTally,
    Contraction,
    EEDI3_FIXTURES,
    Eedi3Antialias,
    Eedi3Clips,
    Eedi3Fixture,
    Eedi3Parameters,
    Eedi3Pass,
    Eedi3PlaneKind,
    Eedi3Variant,
    Lending,
    TieOrder,
    eedi3_checked_rows,
    merge_eedi3_fields,
    random_eedi3_mask,
    random_eedi3_parameters,
    random_eedi3_plane,
    reference_eedi3_antialias,
    reference_eedi3_field,
    reference_eedi3_field_variant,
    worked_edge_plane,
};
#[cfg(any())]
pub use self::h264::{
    H264_FIXTURES,
    H264_FLOAT_TOLERANCE,
    H264Case,
    H264Fixture,
    H264Plane,
    assert_h264_plane,
    blocky_plane,
    noise_plane,
    reference_h264,
    reference_h264_padded,
    split_planes,
};
#[cfg(any())]
pub use self::heatmap::{reference_colour, reference_heatmap, reference_strength};
pub use self::hysteresis::reference_hysteresis;
#[cfg(any())]
pub use self::ivtc::{
    DecimateDropFixture,
    DecimateMetricFixture,
    DecisionFixture,
    IntPlane,
    MapFixture,
    MaskFixture,
    SyntheticClip,
    VfmMetrics,
    VfmSettings,
    decimate_drop_fixtures,
    decimate_metric_fixtures,
    excluded_map_fixtures,
    map_fixtures,
    mask_fixtures,
    reference_chroma_into_luma,
    reference_comb_mask,
    reference_compare_plane,
    reference_decimate_metric,
    reference_difference,
    reference_field_sums,
    reference_match_weave,
    reference_mic,
    reference_vfm_metrics,
    reference_weave,
    scene_difference,
    synthetic_clips,
    synthetic_film_frame,
    vfm_decisions,
    vfm_matched_frames,
};
#[cfg(any())]
pub use self::labels::reference_labels;
#[cfg(any())]
pub use self::lineart::{
    reference_clamped_merge,
    reference_darken,
    reference_merge,
    reference_thin,
    reference_toon,
    reference_vinverse,
};
#[cfg(any())]
pub use self::matrix::{
    MATRIX_FIXTURES,
    MATRIX_HEIGHT,
    MATRIX_WIDTH,
    MatrixFixture,
    decode_samples,
    encode_samples,
    reference_matrix,
};
#[cfg(any())]
pub use self::motion::{
    Interlace,
    MOTION_FIXTURES,
    MotionClip,
    MotionFixture,
    ReferenceField,
    SettingFixture,
    fixture_f32s,
    fixture_i32s,
    half_pel_sample,
    motion_clips,
    normalised,
    object_mask,
    psnr,
    psnr_within,
    reference_chain_seed,
    reference_clip_pyramids,
    reference_compensate,
    reference_confidence,
    reference_covering_blocks,
    reference_downscale,
    reference_nlm_mc_warp,
    reference_pyramid,
    reference_refine_half_pel,
    reference_refine_seed,
    reference_search,
    vector_accuracy,
    write_luma_y4m,
    write_motion_inputs,
    write_y4m,
};
#[cfg(any())]
pub use self::neighbourhood::{
    reference_chain,
    reference_chain_with_edge,
    reference_extreme,
    reference_median,
    reference_min_blur,
    reference_prewitt,
    reference_smooth,
    reference_smooth_with_edge,
    reference_spread,
    reference_spread_with_edge,
};
#[cfg(any())]
pub use self::normalise::reference_normalise;
#[cfg(any())]
pub use self::padding::{reference_crop, reference_pad};
#[cfg(any())]
pub use self::pp7::{
    PP7_FIXTURES,
    PP7_FLIP_BOUND,
    PP7_FLOAT_TOLERANCE,
    Pp7Case,
    Pp7Fixture,
    Pp7Plane,
    count_pp7_differences,
    plugin_output_at_peak,
    reference_coefficients,
    reference_extended_index,
    reference_float_output,
    reference_integer_output,
    reference_kept_float,
    reference_kept_integer,
    reference_pp7,
    reference_pp7_plane,
    reference_transform,
};
#[cfg(any())]
pub use self::qed::{
    FixtureLayout,
    QED_FIXTURES,
    QED_FLOAT_TOLERANCE,
    QedCase,
    QedChroma,
    QedFixture,
    QedPlane,
    QedReference,
    count_qed_differences,
    half_lowpass_planes,
    is_border_sample,
    reference_change,
    reference_lowpass,
    reference_lowpass_mirror,
    reference_qed,
    reference_qed_plane,
};
#[cfg(any())]
pub use self::qtgmc::{
    FieldClip,
    FixturePlane,
    Interpolate,
    ProgressiveClip,
    QtgmcFieldSteps,
    QtgmcFixture,
    QtgmcReferenceRun,
    QtgmcReferenceSettings,
    ReferenceInput,
    ReferenceMotion,
    ReferenceSearch,
    badly_clips,
    field_clips,
    qtgmc_deltas,
    qtgmc_fixture,
    reference_back_blend,
    reference_blur_and_spread,
    reference_bob,
    reference_clamp,
    reference_clamped_difference,
    reference_qtgmc,
    reference_qtgmc_field,
    reference_qtgmc_run,
    reference_repair_blend,
    reference_resharpen,
    reference_sad_mask,
    reference_search_clip,
    reference_search_inputs,
    reference_shimmer,
    reference_temporal_limits,
    reference_tr0,
    reference_vertical_blur,
    write_qtgmc_inputs,
};
// Re-exports for Slice 1D: resize + retinex + warp
#[cfg(any())]
pub use self::resize::{
    reference_resize,
    reference_resize_float,
    reference_resize_float_with_edge,
    reference_resize_wide,
};
#[cfg(any())]
pub use self::retinex::{
    reference_log_response,
    reference_percentile,
    reference_recursive_gaussian,
    reference_recursive_gaussian_cascade,
    reference_retinex,
};
#[cfg(any())]
pub use self::rgvs::{reference_remove_grain, reference_repair};
#[cfg(any())]
pub use self::sangnom::{
    SANGNOM_FIXTURES,
    SangnomFixture,
    reference_sangnom_antialias,
    reference_sangnom_field,
};
#[cfg(any())]
pub use self::tuning::{failing_kernels, fresh_tune_label};
#[cfg(any())]
pub use self::warp::{
    reference_blur_mask,
    reference_edge_mask,
    reference_padded_warp,
    reference_warp,
    reference_warp_sharp,
};
use crate::Edge;
#[cfg(any())]
pub use crate::ivtc::{FieldSums, MatchSums};

/// A small fixed-seed generator, so every run draws the same planes.
pub struct SplitMix(pub u64);

impl SplitMix {
    pub fn draw(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut mixed = self.0;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);

        mixed ^ (mixed >> 31)
    }

    pub fn below(&mut self, bound: u32) -> u32 {
        let drawn = self.draw() % u64::from(bound);
        drawn as u32
    }

    /// A value between 0 and 1, in steps of 2^-24.
    pub fn unit(&mut self) -> f32 {
        let drawn = self.draw() >> 40;
        drawn as f32 / (1u32 << 24) as f32
    }
}

/// Mirrors [reflect](crate::reflect) on the CPU.
pub fn reflect(index: i32, length: i32) -> i32 {
    crate::reflect(index, length)
}

/// Mirrors [mirror](crate::mirror) on the CPU.
pub fn reference_mirror(index: i32, length: i32) -> i32 {
    crate::mirror(index, length)
}

/// The Prewitt gradients across and down the 3x3 reflected window around `x`, `y`.
pub fn prewitt_gradients(input: &[f32], width: u32, height: u32, x: i32, y: i32) -> (f32, f32) {
    let read = |column: i32, row: i32| -> f32 {
        let folded_x = reflect(column, width as i32) as u32;
        let folded_y = reflect(row, height as i32) as u32;
        input[(folded_y * width + folded_x) as usize]
    };

    let top_left = read(x - 1, y - 1);
    let top = read(x, y - 1);
    let top_right = read(x + 1, y - 1);
    let left = read(x - 1, y);
    let right = read(x + 1, y);
    let bottom_left = read(x - 1, y + 1);
    let bottom = read(x, y + 1);
    let bottom_right = read(x + 1, y + 1);

    let gx = top_left + left + bottom_left - top_right - right - bottom_right;
    let gy = top_left + top + top_right - bottom_left - bottom - bottom_right;

    (gx, gy)
}

/// `values`, `width` samples wide, with its rows and columns swapped.
pub fn transposed_plane<T: Copy + Default>(values: &[T], width: u32, height: u32) -> Vec<T> {
    let columns = width as usize;
    let rows = height as usize;

    let mut swapped = vec![T::default(); values.len()];
    for row in 0..rows {
        for column in 0..columns {
            swapped[column * rows + row] = values[row * columns + column];
        }
    }

    swapped
}

/// A separable blur on the CPU with `weights` along each axis and reflect-101 borders.
pub fn reference_blur(input: &[f32], width: u32, height: u32, weights: &[f32]) -> Vec<f32> {
    reference_blur_with_edge(input, width, height, weights, Edge::Reflect)
}

/// `index` folded into `0..length` as `edge` says.
fn fold_index(index: i32, length: i32, edge: Edge) -> i32 {
    match edge {
        Edge::Reflect => reflect(index, length),
        Edge::Clamp => index.clamp(0, length - 1),
    }
}

/// A separable blur on the CPU with `weights` along each axis, reading past the edge as `edge` says.
pub fn reference_blur_with_edge(
    input: &[f32],
    width: u32,
    height: u32,
    weights: &[f32],
    edge: Edge,
) -> Vec<f32> {
    let radius = (weights.len() / 2) as i32;
    let width = width as i32;
    let height = height as i32;

    let mut rows = vec![0.0f32; input.len()];
    for row in 0..height {
        for column in 0..width {
            let mut total = 0.0f32;
            for (tap, weight) in weights.iter().enumerate() {
                let source = fold_index(column + tap as i32 - radius, width, edge);
                total += input[(row * width + source) as usize] * weight;
            }

            rows[(row * width + column) as usize] = total;
        }
    }

    let mut output = vec![0.0f32; input.len()];
    for row in 0..height {
        for column in 0..width {
            let mut total = 0.0f32;
            for (tap, weight) in weights.iter().enumerate() {
                let source = fold_index(row + tap as i32 - radius, height, edge);
                total += rows[(source * width + column) as usize] * weight;
            }

            output[(row * width + column) as usize] = total;
        }
    }

    output
}

/// The vertical `1 2 1` blur on the CPU.
pub fn reference_vertical_121(input: &[f32], width: u32, height: u32) -> Vec<f32> {
    reference_vertical_121_with_edge(input, width, height, Edge::Reflect)
}

/// The same as [reference_vertical_121], reading past the top and bottom as `edge` says.
pub fn reference_vertical_121_with_edge(input: &[f32], width: u32, height: u32, edge: Edge) -> Vec<f32> {
    let rows = height as i32;
    let mut output = Vec::with_capacity(input.len());

    for row in 0..rows {
        let above = fold_index(row - 1, rows, edge) as u32;
        let below = fold_index(row + 1, rows, edge) as u32;

        for column in 0..width {
            let top = f64::from(input[(above * width + column) as usize]);
            let centre = f64::from(input[(row as u32 * width + column) as usize]);
            let bottom = f64::from(input[(below * width + column) as usize]);
            let blurred = (top + 2.0 * centre + bottom) / 4.0;

            output.push(blurred as f32);
        }
    }

    output
}

/// Rounds f32 code values half-up and clamps to `0..=peak` on the CPU.
pub fn reference_narrow(values: &[f32], peak: f32) -> Vec<u16> {
    values
        .iter()
        .map(|value| {
            let rounded = (value + 0.5).floor();
            rounded.clamp(0.0, peak) as u16
        })
        .collect()
}

/// The position of `value` along the line of every f32, so neighbouring floats are one apart.
fn ordered_bits(value: f32) -> i64 {
    let bits = value.to_bits() as i32;
    let ordered = if bits < 0 { i32::MIN - bits } else { bits };

    i64::from(ordered)
}

/// Whether `found` is at most `ulps` representable f32 values from `expected`.
///
/// Motion confidence ends in an f32 division, and devices lower division differently, so its last bits
/// differ between devices and from the CPU.
pub fn within_ulps(found: f32, expected: f32, ulps: u32) -> bool {
    let found_position = ordered_bits(found);
    let expected_position = ordered_bits(expected);
    let distance = (found_position - expected_position).abs();

    distance <= i64::from(ulps)
}

/// Panics at the first sample of a `width` wide plane where `found` and `expected` differ.
pub fn assert_same_plane<T: PartialEq + Display>(found: &[T], expected: &[T], width: u32, label: &str) {
    assert_first_match(found, expected, width, label, |actual, wanted| actual == wanted);
}

/// Panics at the first sample of a `width` wide plane where `found` is further than `tolerance` from
/// `expected`.
pub fn assert_plane_within(found: &[f32], expected: &[f32], tolerance: f32, width: u32, label: &str) {
    let within = |actual: &f32, wanted: &f32| (actual - wanted).abs() <= tolerance;

    assert_first_match(found, expected, width, label, within);
}

/// How far a motion confidence may sit from another device's or the CPU's, as division rounds differently.
pub const CONFIDENCE_ULPS: u32 = 2;

/// How far a device may sit from the CPU on a compensated or degrained sample.
pub const OUTPUT_TOLERANCE: f32 = 1e-3;

/// Panics at the first value where `found` differs from `expected`, naming its field and place in it.
///
/// Every field holds `per_field` values.
pub fn assert_fields<T: PartialEq + Debug>(found: &[T], expected: &[T], per_field: usize, label: &str) {
    assert_eq!(found.len(), expected.len(), "{label} has the wrong length");

    let differing = found
        .iter()
        .zip(expected)
        .position(|(actual, wanted)| actual != wanted);
    if let Some(index) = differing {
        let field = index / per_field;
        let within = index % per_field;
        panic!(
            "{label} differs first in field {field} at value {within}: found {:?}, expected {:?}",
            found[index], expected[index],
        );
    }
}

/// Panics at the first confidence further than [CONFIDENCE_ULPS] from `expected`.
///
/// Every field holds `per_field` confidences.
pub fn assert_confidences(found: &[f32], expected: &[f32], per_field: usize, label: &str) {
    assert_eq!(found.len(), expected.len(), "{label} has the wrong length");

    let differing = found
        .iter()
        .zip(expected)
        .position(|(actual, wanted)| !within_ulps(*actual, *wanted, CONFIDENCE_ULPS));
    if let Some(index) = differing {
        let field = index / per_field;
        let within = index % per_field;
        panic!(
            "{label} differs first in field {field} at block {within}: found {}, expected {}",
            found[index], expected[index],
        );
    }
}

/// The largest difference between `found` and `expected`, a `width` wide plane, panicking past `tolerance`.
pub fn largest_difference(found: &[f32], expected: &[f32], tolerance: f32, width: u32, label: &str) -> f32 {
    assert_plane_within(found, expected, tolerance, width, label);

    found
        .iter()
        .zip(expected)
        .map(|(actual, wanted)| (actual - wanted).abs())
        .fold(0.0f32, f32::max)
}

/// Panics at the first sample of a `width` wide plane where `matches` rejects `found` against `expected`.
fn assert_first_match<T: Display>(
    found: &[T],
    expected: &[T],
    width: u32,
    label: &str,
    matches: impl Fn(&T, &T) -> bool,
) {
    assert_eq!(found.len(), expected.len(), "{label} has the wrong sample count");

    let differing = found
        .iter()
        .zip(expected)
        .position(|(actual, wanted)| !matches(actual, wanted));
    if let Some(index) = differing {
        let column = index as u32 % width;
        let row = index as u32 / width;
        panic!(
            "{label} differs first at {column},{row}: found {}, expected {}",
            found[index], expected[index],
        );
    }
}

/// Panics where the codes `found` and `expected` of a `width` wide plane differ, unless they differ by one
/// code and `merged`, the value before rounding, lies within `window` of a half code. Gives how many samples
/// differ.
pub fn assert_close_roundings(
    found: &[f32],
    expected: &[f32],
    merged: &[f32],
    window: f32,
    width: u32,
    label: &str,
) -> usize {
    assert_eq!(found.len(), expected.len(), "{label} has the wrong sample count");

    let mut differing = 0;
    for (index, (actual, wanted)) in found.iter().zip(expected).enumerate() {
        if actual == wanted {
            continue;
        }

        let column = index as u32 % width;
        let row = index as u32 / width;
        let fraction = merged[index] - merged[index].floor();
        let distance = (fraction - 0.5).abs();
        assert!(
            (actual - wanted).abs() == 1.0 && distance <= window,
            "{label} differs at {column},{row}: found {actual}, expected {wanted}, merged {}",
            merged[index],
        );
        differing += 1;
    }

    differing
}
