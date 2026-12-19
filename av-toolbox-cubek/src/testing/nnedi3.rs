use super::based::{Direction, reference_scatter_even_rows};
use super::transposed_plane;
use crate::aa::{Nnedi3Clamp, PreparedNnedi3Weights};

const CLOSE_DECISION_FACTOR: f32 = 1.0 / 16384.0;
const TAU_FACTOR: f32 = 5.0 / 8_388_608.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Nnedi3SampleKind {
    Kept,
    Cubic,
    Predicted,
}

#[derive(Debug, Clone, Copy)]
pub struct Nnedi3SampleRecord {
    pub kind: Nnedi3SampleKind,
    pub screen: f32,
    pub screen_scale: f32,
    pub close_decision: bool,
    pub amplitude: f32,
    pub tau: f32,
    pub cubic_value: f32,
    pub predicted_value: f32,
    pub value: f32,
    pub flat: bool,
    pub touched: bool,
}

#[derive(Debug, Clone)]
pub struct Nnedi3FieldReference {
    pub rebuilt: Vec<f32>,
    pub output: Vec<f32>,
    pub records: Vec<Nnedi3SampleRecord>,
    pub width: u32,
    pub height: u32,
    pub offset: u32,
}

#[derive(Debug, Clone)]
pub struct Nnedi3MergeReference {
    pub output: Vec<f32>,
    pub pass0: Nnedi3FieldReference,
    pub pass1: Nnedi3FieldReference,
    pub touched: Vec<bool>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Nnedi3MatchSummary {
    pub rebuilt_count: usize,
    pub output_count: usize,
    pub close_decisions: usize,
    pub differing_samples: usize,
}

impl Nnedi3MatchSummary {
    pub fn accumulate(&mut self, other: Self) {
        self.rebuilt_count += other.rebuilt_count;
        self.output_count += other.output_count;
        self.close_decisions += other.close_decisions;
        self.differing_samples += other.differing_samples;
    }

    pub fn assert_rates(&self, label: &str) {
        if self.rebuilt_count > 0 {
            let close_rate = (self.close_decisions as f64) / (self.rebuilt_count as f64);
            assert!(
                close_rate <= 0.0005,
                "{label}: close decision rate {:.5}% ({}/{}) exceeds 0.05%",
                close_rate * 100.0,
                self.close_decisions,
                self.rebuilt_count,
            );
        }

        if self.output_count > 0 {
            let diff_rate = (self.differing_samples as f64) / (self.output_count as f64);
            assert!(
                diff_rate <= 0.001,
                "{label}: differing sample rate {:.5}% ({}/{}) exceeds 0.1%",
                diff_rate * 100.0,
                self.differing_samples,
                self.output_count,
            );
        }
    }
}

/// Rounds a non-negative `f32` in `0.0..=65535.0` to the nearest integer, ties to even.
pub fn round_half_even_nonneg(value: f32) -> f32 {
    let floored = value.floor();
    let frac = value - floored;
    let is_odd = ((floored as u32) & 1) != 0;
    if frac > 0.5 || (frac == 0.5 && is_odd) {
        floored + 1.0
    } else {
        floored
    }
}

fn elliott(value: f32) -> f32 {
    value / (1.0 + value.abs())
}

fn dot_f32(weights: &[f32], values: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (&weight, &value) in weights.iter().zip(values.iter()) {
        acc += weight * value;
    }

    acc
}

fn clamp_kept_row(row: i32, parity: u32, height: u32) -> usize {
    let low = parity as i32;
    let high = (height - 2 + parity) as i32;
    row.clamp(low, high) as usize
}

fn clamp_col(col: i32, width: u32) -> usize {
    col.clamp(0, width as i32 - 1) as usize
}

fn read_kept(input: &[f32], width: u32, height: u32, parity: u32, row: i32, col: i32) -> f32 {
    let clamped_row = clamp_kept_row(row, parity, height);
    let clamped_col = clamp_col(col, width);
    input[clamped_row * width as usize + clamped_col]
}

fn cubic_sample(input: &[f32], width: u32, height: u32, parity: u32, row: i32, col: i32) -> f32 {
    let sample_a = read_kept(input, width, height, parity, row - 3, col);
    let sample_b = read_kept(input, width, height, parity, row - 1, col);
    let sample_c = read_kept(input, width, height, parity, row + 1, col);
    let sample_d = read_kept(input, width, height, parity, row + 3, col);

    let term_a = (-3.0 / 32.0) * sample_a;
    let term_b = (19.0 / 32.0) * sample_b;
    let term_c = (19.0 / 32.0) * sample_c;
    let term_d = (-3.0 / 32.0) * sample_d;
    ((term_a + term_b) + term_c) + term_d
}

fn prescreen_old(
    input: &[f32],
    width: u32,
    height: u32,
    parity: u32,
    row: i32,
    col: i32,
    prescreener: &[f32],
) -> (bool, f32, f32) {
    let mut window = [0.0f32; 48];
    for row_offset in 0..4 {
        let sample_row = row - 3 + (row_offset as i32) * 2;
        for col_offset in 0..12 {
            let sample_col = col - 5 + col_offset as i32;
            window[row_offset * 12 + col_offset] =
                read_kept(input, width, height, parity, sample_row, sample_col);
        }
    }

    let mut hidden = [0.0f32; 4];
    for (neuron, slot) in hidden.iter_mut().enumerate() {
        let raw = dot_f32(&prescreener[neuron * 48..(neuron + 1) * 48], &window) + prescreener[192 + neuron];
        *slot = if neuron == 0 { raw } else { elliott(raw) };
    }

    let mut layer1 = [0.0f32; 4];
    for (neuron, slot) in layer1.iter_mut().enumerate() {
        let base = 196 + neuron * 4;
        let raw = dot_f32(&prescreener[base..base + 4], &hidden) + prescreener[212 + neuron];
        *slot = elliott(raw);
    }

    let combined = [
        hidden[0], hidden[1], hidden[2], hidden[3], layer1[0], layer1[1], layer1[2], layer1[3],
    ];
    let mut layer2 = [0.0f32; 4];
    for (neuron, slot) in layer2.iter_mut().enumerate() {
        let base = 216 + neuron * 8;
        *slot = dot_f32(&prescreener[base..base + 8], &combined) + prescreener[248 + neuron];
    }

    let keep = if layer2[0] < layer2[1] {
        layer2[1]
    } else {
        layer2[0]
    };
    let other = if layer2[2] < layer2[3] {
        layer2[3]
    } else {
        layer2[2]
    };
    let is_cubic = other <= keep;
    let screen = keep - other;
    let scale = layer2[0]
        .abs()
        .max(layer2[1].abs())
        .max(layer2[2].abs())
        .max(layer2[3].abs());

    (is_cubic, screen, scale)
}

fn prescreen_new_group(
    input: &[f32],
    width: u32,
    height: u32,
    parity: u32,
    row: i32,
    col_base: i32,
    prescreener: &[f32],
) -> [(bool, f32, f32); 4] {
    let mut window = [0.0f32; 64];
    for row_offset in 0..4 {
        let sample_row = row - 3 + (row_offset as i32) * 2;
        for col_offset in 0..16 {
            let sample_col = col_base - 6 + col_offset as i32;
            window[row_offset * 16 + col_offset] =
                read_kept(input, width, height, parity, sample_row, sample_col);
        }
    }

    let mut hidden = [0.0f32; 4];
    for (neuron, slot) in hidden.iter_mut().enumerate() {
        let raw = dot_f32(&prescreener[neuron * 64..(neuron + 1) * 64], &window) + prescreener[256 + neuron];
        *slot = elliott(raw);
    }

    let mut results = [(false, 0.0, 0.0); 4];
    for (lane, result) in results.iter_mut().enumerate() {
        let base = 260 + lane * 4;
        let weights = &prescreener[base..base + 4];
        let bias = prescreener[276 + lane];
        let screen = dot_f32(weights, &hidden) + bias;
        let mut scale = bias.abs();
        for (&weight, &h_val) in weights.iter().zip(hidden.iter()) {
            scale += (weight * h_val).abs();
        }

        *result = (screen > 0.0, screen, scale);
    }

    results
}

struct PredictionDetail {
    value: f32,
    amplitude: f32,
    tau: f32,
    flat: bool,
    variance_close: bool,
    z_close: bool,
}

fn predict_sample(
    input: &[f32],
    width: u32,
    height: u32,
    parity: u32,
    row: i32,
    col: i32,
    weights: &PreparedNnedi3Weights,
) -> PredictionDetail {
    let xdim = weights.xdim() as usize;
    let ydim = weights.ydim() as usize;
    let taps = xdim * ydim;
    let neurons = weights.neurons() as usize;
    let qual = weights.arguments().qual as usize;
    let x0 = col - ((xdim / 2) as i32 - 1);
    let y0 = row - (ydim as i32 - 1);

    let mut window = vec![0.0f32; taps];
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for ry in 0..ydim {
        let sample_row = y0 + (ry as i32) * 2;
        for jx in 0..xdim {
            let sample = read_kept(input, width, height, parity, sample_row, x0 + jx as i32);
            window[ry * xdim + jx] = sample;
            let sample_f64 = sample as f64;
            sum += sample_f64;
            sum_sq += sample_f64 * sample_f64;
        }
    }

    let taps_f64 = taps as f64;
    let mean = (sum / taps_f64) as f32;
    let mean_f64 = mean as f64;
    let variance = (sum_sq / taps_f64) - mean_f64 * mean_f64;
    let exact_variance = (taps_f64 * sum_sq - sum * sum) / (taps_f64 * taps_f64);
    let variance_close = exact_variance > 0.0
        && (variance - f64::from(f32::EPSILON)).abs() <= 2.0_f64.powi(-52) * (sum_sq / taps_f64);

    if variance < f64::from(f32::EPSILON) {
        return PredictionDetail {
            value: mean,
            amplitude: 0.0,
            tau: 0.0,
            flat: true,
            variance_close,
            z_close: false,
        };
    }

    let sigma = variance.sqrt() as f32;
    let rho = 1.0f32 / sigma;
    let filters = weights.filters();
    let biases = weights.biases();

    let mut qual_values = [0.0f32; 2];
    let mut amplitude = 0.0f32;
    let mut z_close = false;

    for (qual_index, qual_slot) in qual_values.iter_mut().enumerate().take(qual) {
        let mut v_sum = 0.0f32;
        let mut z_sum = 0.0f32;
        let mut max_soft_abs = 0.0f32;
        let mut max_ell_abs = 0.0f32;

        for neuron in 0..neurons {
            let soft_base = ((qual_index * neurons + neuron) * 2) * taps;
            let ell_base = soft_base + taps;
            let soft_filter = &filters[soft_base..soft_base + taps];
            let ell_filter = &filters[ell_base..ell_base + taps];
            let bias_base = (qual_index * neurons + neuron) * 2;
            let soft_bias = biases[bias_base];
            let ell_bias = biases[bias_base + 1];

            let soft_dot = dot_f32(soft_filter, &window);
            let ell_dot = dot_f32(ell_filter, &window);
            let soft_in = soft_dot * rho + soft_bias;
            let ell_in = ell_dot * rho + ell_bias;
            let weight = soft_in.clamp(-80.0, 80.0).exp();
            let ell_out = elliott(ell_in);

            v_sum += weight * ell_out;
            z_sum += weight;

            let mut soft_abs = 0.0f32;
            let mut ell_abs = 0.0f32;
            for ((&sw, &ew), &sample) in soft_filter.iter().zip(ell_filter.iter()).zip(window.iter()) {
                soft_abs += sw.abs() * sample;
                ell_abs += ew.abs() * sample;
            }

            let slope_denom = 1.0 + ell_in.abs();
            let scaled_ell_abs = ell_abs / (slope_denom * slope_denom);
            max_soft_abs = max_soft_abs.max(soft_abs);
            max_ell_abs = max_ell_abs.max(scaled_ell_abs);
        }

        if z_sum < 2e-10 {
            z_close = true;
        }

        *qual_slot = if z_sum > 1e-10 {
            ((5.0 * v_sum) / z_sum) * sigma + mean
        } else {
            mean
        };
        amplitude = amplitude.max(max_soft_abs + max_ell_abs);
    }

    let value = if qual == 1 {
        qual_values[0]
    } else {
        (qual_values[0] + qual_values[1]) * 0.5
    };
    let tau = TAU_FACTOR * amplitude;

    PredictionDetail {
        value,
        amplitude,
        tau,
        flat: false,
        variance_close,
        z_close,
    }
}

fn near_half_integer(value: f32, tau: f32, clamp_limit: f32) -> bool {
    if tau <= 0.0 {
        return false;
    }

    let max_index = clamp_limit - 1.0;
    let nearest_index = (value - 0.5).round().clamp(0.0, max_index);
    let nearest_half = nearest_index + 0.5;
    (value - nearest_half).abs() <= tau
}

/// CPU f32 reference for one NNEDI3 field pass, matching `znedi3`'s C path bit for bit.
pub fn reference_nnedi3_field(
    input: &[f32],
    width: u32,
    height: u32,
    offset: u32,
    weights: &PreparedNnedi3Weights,
    clamp: Nnedi3Clamp,
) -> Nnedi3FieldReference {
    assert!(offset <= 1, "offset must be 0 or 1, not {offset}");
    assert!(width >= 1, "width must be >= 1");
    assert!(
        height >= 2 && height.is_multiple_of(2),
        "height must be even and >= 2"
    );
    assert_eq!(input.len(), (width as usize) * (height as usize));

    let clamp_limit = match clamp {
        Nnedi3Clamp::Peak => weights.peak(),
        Nnedi3Clamp::StoreLimit => weights.store_limit(),
    };
    let pscrn = weights.arguments().pscrn;
    let prescreener = weights.prescreener();
    let samples = input.len();
    let mut rebuilt = input.to_vec();
    let mut output = input.to_vec();
    let mut records = Vec::with_capacity(samples);

    for row in 0..height {
        let is_kept = (row & 1) == offset;
        if is_kept {
            for col in 0..width {
                let sample = input[(row * width + col) as usize];
                records.push(Nnedi3SampleRecord {
                    kind: Nnedi3SampleKind::Kept,
                    screen: 0.0,
                    screen_scale: 0.0,
                    close_decision: false,
                    amplitude: 0.0,
                    tau: 0.0,
                    cubic_value: sample,
                    predicted_value: sample,
                    value: sample,
                    flat: false,
                    touched: false,
                });
            }
            continue;
        }

        let parity = 1 - (row & 1);
        let mut group_decisions = [(false, f32::NEG_INFINITY, 0.0); 4];

        for col in 0..width {
            let (is_cubic, screen, screen_scale) = if pscrn == 0 {
                (false, f32::NEG_INFINITY, 0.0)
            } else if pscrn == 1 {
                prescreen_old(input, width, height, parity, row as i32, col as i32, prescreener)
            } else {
                if (col & 3) == 0 {
                    group_decisions = prescreen_new_group(
                        input,
                        width,
                        height,
                        parity,
                        row as i32,
                        col as i32,
                        prescreener,
                    );
                }
                group_decisions[(col & 3) as usize]
            };

            let close_decision = pscrn != 0 && screen.abs() <= CLOSE_DECISION_FACTOR * (1.0 + screen_scale);
            let cubic_value = if is_cubic || close_decision {
                cubic_sample(input, width, height, parity, row as i32, col as i32)
            } else {
                0.0
            };

            let pred = if !is_cubic || close_decision {
                Some(predict_sample(
                    input, width, height, parity, row as i32, col as i32, weights,
                ))
            } else {
                None
            };

            let (kind, value, amplitude, tau, flat, touched, predicted_value) = if is_cubic {
                let (pred_val, pred_amp, pred_tau, pred_flat) = match pred {
                    Some(detail) => (detail.value, detail.amplitude, detail.tau, detail.flat),
                    None => (0.0, 0.0, 0.0, false),
                };
                (
                    Nnedi3SampleKind::Cubic,
                    cubic_value,
                    pred_amp,
                    pred_tau,
                    pred_flat,
                    close_decision,
                    pred_val,
                )
            } else {
                let detail = pred.expect("predicted sample must have prediction detail");
                let half_near = !detail.flat && near_half_integer(detail.value, detail.tau, clamp_limit);
                let touched = close_decision || half_near || detail.variance_close || detail.z_close;
                (
                    Nnedi3SampleKind::Predicted,
                    detail.value,
                    detail.amplitude,
                    detail.tau,
                    detail.flat,
                    touched,
                    detail.value,
                )
            };

            let index = (row * width + col) as usize;
            rebuilt[index] = value;
            output[index] = round_half_even_nonneg(value.clamp(0.0, clamp_limit));
            records.push(Nnedi3SampleRecord {
                kind,
                screen,
                screen_scale,
                close_decision,
                amplitude,
                tau,
                cubic_value,
                predicted_value,
                value,
                flat,
                touched,
            });
        }
    }

    Nnedi3FieldReference {
        rebuilt,
        output,
        records,
        width,
        height,
        offset,
    }
}

/// CPU reference for dual-parity NNEDI3 (`nnedi3_fields`) with per-pass `StoreLimit` and `0..=peak` merge clamp.
pub fn reference_nnedi3_fields(
    input: &[f32],
    width: u32,
    height: u32,
    weights: &PreparedNnedi3Weights,
) -> Nnedi3MergeReference {
    let pass0 = reference_nnedi3_field(input, width, height, 0, weights, Nnedi3Clamp::StoreLimit);
    let pass1 = reference_nnedi3_field(input, width, height, 1, weights, Nnedi3Clamp::StoreLimit);
    let peak = weights.peak();

    let mut output = Vec::with_capacity(input.len());
    let mut touched = Vec::with_capacity(input.len());

    for index in 0..input.len() {
        let merged = ((pass0.output[index] + pass1.output[index] + 1.0) * 0.5).floor();
        output.push(merged.clamp(0.0, peak));
        touched.push(pass0.records[index].touched || pass1.records[index].touched);
    }

    Nnedi3MergeReference {
        output,
        pass0,
        pass1,
        touched,
    }
}

/// CPU reference for `aa/nnedi3` along `direction` (vertical, horizontal, or both).
pub fn reference_nnedi3_antialias(
    input: &[f32],
    width: u32,
    height: u32,
    weights: &PreparedNnedi3Weights,
    direction: Direction,
) -> Vec<f32> {
    let mut current = input.to_vec();

    if matches!(direction, Direction::Both | Direction::Vertical) {
        current = reference_nnedi3_fields(&current, width, height, weights).output;
    }

    if matches!(direction, Direction::Both | Direction::Horizontal) {
        let turned = transposed_plane(&current, width, height);
        let merged = reference_nnedi3_fields(&turned, height, width, weights).output;
        current = transposed_plane(&merged, height, width);
    }

    current
}

/// CPU reference for 2x NNEDI3 field-doubled supersampling (`aa/based` with `kind = "nnedi3"`).
pub fn reference_nnedi3_supersample(
    luma: &[f32],
    width: u32,
    height: u32,
    weights: &PreparedNnedi3Weights,
) -> Vec<f32> {
    let scattered_v = reference_scatter_even_rows(luma, width, height);
    let vertical =
        reference_nnedi3_field(&scattered_v, width, height * 2, 0, weights, Nnedi3Clamp::Peak).output;
    let turned = transposed_plane(&vertical, width, height * 2);
    let scattered_h = reference_scatter_even_rows(&turned, height * 2, width);
    let horizontal =
        reference_nnedi3_field(&scattered_h, height * 2, width * 2, 0, weights, Nnedi3Clamp::Peak).output;
    transposed_plane(&horizontal, height * 2, width * 2)
}

/// Asserts all 5 Section 5.6 invariants on a device `nnedi3_field` run.
pub fn assert_nnedi3_field_matches(
    found_rebuilt: &[f32],
    found_output: &[f32],
    reference: &Nnedi3FieldReference,
    width: u32,
    label: &str,
) -> Nnedi3MatchSummary {
    assert_eq!(
        found_rebuilt.len(),
        reference.rebuilt.len(),
        "{label}: rebuilt length mismatch"
    );
    assert_eq!(
        found_output.len(),
        reference.output.len(),
        "{label}: output length mismatch"
    );

    let mut summary = Nnedi3MatchSummary {
        output_count: reference.output.len(),
        ..Default::default()
    };

    for (index, record) in reference.records.iter().enumerate() {
        let row = index as u32 / width;
        let col = index as u32 % width;

        if record.kind == Nnedi3SampleKind::Kept {
            assert_eq!(
                found_output[index].to_bits(),
                reference.output[index].to_bits(),
                "{label}: kept sample ({row}, {col}) differed: got {}, expected {}",
                found_output[index],
                reference.output[index],
            );
            continue;
        }

        summary.rebuilt_count += 1;
        let device_rebuilt = found_rebuilt[index];
        let device_out = found_output[index];
        let ref_out = reference.output[index];

        if record.close_decision {
            summary.close_decisions += 1;
            let matches_cubic = device_rebuilt == record.cubic_value;
            let matches_pred = (device_rebuilt - record.predicted_value).abs() <= record.tau;
            assert!(
                matches_cubic || matches_pred,
                "{label}: close decision at ({row}, {col}) matched neither cubic ({}) nor predicted ({} +/- {}); got {}",
                record.cubic_value,
                record.predicted_value,
                record.tau,
                device_rebuilt,
            );
        } else {
            match record.kind {
                Nnedi3SampleKind::Cubic => {
                    assert_eq!(
                        device_rebuilt, record.cubic_value,
                        "{label}: non-close cubic sample ({row}, {col}) differed: got {device_rebuilt}, expected {}",
                        record.cubic_value,
                    );
                },
                Nnedi3SampleKind::Predicted => {
                    let delta = (device_rebuilt - record.predicted_value).abs();
                    assert!(
                        delta <= record.tau,
                        "{label}: predicted sample ({row}, {col}) exceeded tau: |{device_rebuilt} - {}| = {delta} > {}",
                        record.predicted_value,
                        record.tau,
                    );
                },
                Nnedi3SampleKind::Kept => unreachable!(),
            }
        }

        if device_out != ref_out {
            summary.differing_samples += 1;
            assert!(
                record.touched,
                "{label}: untouched output sample ({row}, {col}) differed: got {device_out}, expected {ref_out} (rebuilt {device_rebuilt} vs {}, tau {})",
                record.value, record.tau,
            );
        }
    }

    if summary.rebuilt_count >= 10_000 {
        summary.assert_rates(label);
    }

    summary
}

/// Asserts Section 5.6 assertions 4 and 5 on a merged `nnedi3_fields` device output.
pub fn assert_nnedi3_merge_matches(
    found_output: &[f32],
    reference: &Nnedi3MergeReference,
    width: u32,
    label: &str,
) -> Nnedi3MatchSummary {
    assert_eq!(
        found_output.len(),
        reference.output.len(),
        "{label}: merged output length mismatch"
    );

    let close_decisions = reference
        .pass0
        .records
        .iter()
        .chain(reference.pass1.records.iter())
        .filter(|record| record.close_decision)
        .count();
    let mut differing_samples = 0usize;

    for (index, &found_sample) in found_output.iter().enumerate() {
        let row = index as u32 / width;
        let col = index as u32 % width;
        if found_sample != reference.output[index] {
            differing_samples += 1;
            assert!(
                reference.touched[index],
                "{label}: untouched merged sample ({row}, {col}) differed: got {found_sample}, expected {}",
                reference.output[index],
            );
        }
    }

    let summary = Nnedi3MatchSummary {
        rebuilt_count: found_output.len(),
        output_count: found_output.len(),
        close_decisions,
        differing_samples,
    };

    if summary.rebuilt_count >= 10_000 {
        summary.assert_rates(label);
    }

    summary
}

/// Window statistics returned by the CPU mirrors of the integer variance route.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Nnedi3WindowStats {
    pub mean: f32,
    pub sigma: f32,
    pub rho: f32,
    pub flat: bool,
}

#[derive(Copy, Clone)]
struct U64Pair {
    lo: u32,
    hi: u32,
}

impl U64Pair {
    const ZERO: Self = Self { lo: 0, hi: 0 };

    fn from_u64(value: u64) -> Self {
        Self {
            lo: value as u32,
            hi: (value >> 32) as u32,
        }
    }

    fn from_u32(value: u32) -> Self {
        Self { lo: value, hi: 0 }
    }

    fn add(self, rhs: Self) -> Self {
        let lo = self.lo.wrapping_add(rhs.lo);
        let carry = u32::from(lo < self.lo);
        let hi = self.hi.wrapping_add(rhs.hi).wrapping_add(carry);
        Self { lo, hi }
    }

    fn add_u32(self, rhs: u32) -> Self {
        let lo = self.lo.wrapping_add(rhs);
        let carry = u32::from(lo < self.lo);
        let hi = self.hi.wrapping_add(carry);
        Self { lo, hi }
    }

    fn sub(self, rhs: Self) -> Self {
        let borrow = u32::from(self.lo < rhs.lo);
        let lo = self.lo.wrapping_sub(rhs.lo);
        let hi = self.hi.wrapping_sub(rhs.hi).wrapping_sub(borrow);
        Self { lo, hi }
    }

    fn lt(self, rhs: Self) -> bool {
        if self.hi != rhs.hi {
            self.hi < rhs.hi
        } else {
            self.lo < rhs.lo
        }
    }

    fn shl(self, shift: u32) -> Self {
        if shift == 0 {
            self
        } else if shift < 32 {
            let hi = (self.hi << shift) | (self.lo >> (32 - shift));
            let lo = self.lo << shift;
            Self { lo, hi }
        } else if shift < 64 {
            let hi = self.lo << (shift - 32);
            Self { lo: 0, hi }
        } else {
            Self::ZERO
        }
    }

    fn shr(self, shift: u32) -> Self {
        if shift == 0 {
            self
        } else if shift < 32 {
            let lo = (self.lo >> shift) | (self.hi << (32 - shift));
            let hi = self.hi >> shift;
            Self { lo, hi }
        } else if shift < 64 {
            let lo = self.hi >> (shift - 32);
            Self { lo, hi: 0 }
        } else {
            Self::ZERO
        }
    }

    fn has_low_bits(self, shift: u32) -> bool {
        if shift == 0 {
            false
        } else if shift < 32 {
            let mask = (1u32 << shift) - 1;
            (self.lo & mask) != 0
        } else if shift == 32 {
            self.lo != 0
        } else if shift < 64 {
            let mask = (1u32 << (shift - 32)) - 1;
            self.lo != 0 || (self.hi & mask) != 0
        } else {
            self.lo != 0 || self.hi != 0
        }
    }

    fn bit_length(self) -> u32 {
        if self.hi != 0 {
            64 - self.hi.leading_zeros()
        } else {
            32 - self.lo.leading_zeros()
        }
    }

    fn mul_u32_wide(left: u32, right: u32) -> Self {
        let left_lo = left & 0xFFFF;
        let left_hi = left >> 16;
        let right_lo = right & 0xFFFF;
        let right_hi = right >> 16;

        let p0 = left_lo * right_lo;
        let p1 = left_lo * right_hi;
        let p2 = left_hi * right_lo;
        let p3 = left_hi * right_hi;

        let mid = (p0 >> 16) + (p1 & 0xFFFF) + (p2 & 0xFFFF);
        let lo = (p0 & 0xFFFF) | (mid << 16);
        let hi = p3 + (p1 >> 16) + (p2 >> 16) + (mid >> 16);
        Self { lo, hi }
    }

    fn mul_u32(self, rhs: u32) -> Self {
        let lo_prod = Self::mul_u32_wide(self.lo, rhs);
        let hi_prod = self.hi.wrapping_mul(rhs);
        let hi = lo_prod.hi.wrapping_add(hi_prod);
        Self { lo: lo_prod.lo, hi }
    }

    fn div_rem_u32_small(self, divisor: u32) -> (u32, u32) {
        let hi_part = (self.hi << 16) | (self.lo >> 16);
        let quot_hi = hi_part / divisor;
        let rem_hi = hi_part % divisor;

        let lo_part = (rem_hi << 16) | (self.lo & 0xFFFF);
        let quot_lo = lo_part / divisor;
        let rem = lo_part % divisor;

        let quot = (quot_hi << 16) | quot_lo;
        (quot, rem)
    }

    fn to_f32(self) -> f32 {
        let length = self.bit_length();
        if length <= 24 {
            return self.lo as f32;
        }

        let shift = length - 24;
        let top = self.shr(shift).lo;
        let half_bit = self.shr(shift - 1).lo & 1;
        let lower_bits = self.has_low_bits(shift - 1);
        let round_up = half_bit != 0 && (lower_bits || (top & 1) != 0);
        let mantissa = top + u32::from(round_up);
        let scale = f32::from_bits((127 + shift) << 23);
        (mantissa as f32) * scale
    }
}

fn ldexp_neg(value: f32, shift: u32) -> f32 {
    let scale = f32::from_bits((127 - shift) << 23);
    value * scale
}

/// CPU mirror of the shader's `U64`-pair `window_stats_u32` implementation.
pub fn reference_window_stats_u32(sum: u32, sum_sq: u64, taps: u32) -> Nnedi3WindowStats {
    if sum == 0 {
        return Nnedi3WindowStats {
            mean: 0.0,
            sigma: 0.0,
            rho: 0.0,
            flat: true,
        };
    }

    let sum_sq_pair = U64Pair::from_u64(sum_sq);
    let target = U64Pair::from_u32(taps).shl(23);
    let sum_bits = 32 - sum.leading_zeros();
    let target_bits = (32 - taps.leading_zeros()) + 23;
    let mut exponent = target_bits.saturating_sub(sum_bits);
    let mut scaled = U64Pair::from_u32(sum).shl(exponent);
    if scaled.lt(target) {
        scaled = scaled.shl(1);
        exponent += 1;
    }

    let (quot, rem) = scaled.div_rem_u32_small(taps);
    let twice_rem = rem * 2;
    let mut mantissa = quot;
    if twice_rem > taps || (twice_rem == taps && (mantissa & 1) != 0) {
        mantissa += 1;
    }

    let mean = ldexp_neg(mantissa as f32, exponent);

    let taps_sum_sq = sum_sq_pair.mul_u32(taps);
    let sum_squared = U64Pair::mul_u32_wide(sum, sum);
    let exact = taps_sum_sq.sub(sum_squared);

    let taps_mantissa = U64Pair::mul_u32_wide(taps, mantissa);
    let r_neg = taps_mantissa.lt(scaled);
    let r_abs = if r_neg {
        scaled.sub(taps_mantissa).lo
    } else {
        taps_mantissa.sub(scaled).lo
    };

    let scaled_plus_tm = scaled.add(taps_mantissa);
    let c_abs = scaled_plus_tm.mul_u32(r_abs);

    let exact_bits = exact.bit_length();
    let max_shift = 61 - exact_bits;
    let twice_exp = 2 * exponent;
    let frac_bits = twice_exp.min(max_shift);
    let right_shift = twice_exp - frac_bits;

    let exact_shifted = exact.shl(frac_bits);
    let fixed = if r_neg && r_abs != 0 {
        let mut mag = c_abs.shr(right_shift);
        if c_abs.has_low_bits(right_shift) {
            mag = mag.add_u32(1);
        }

        exact_shifted.add(mag)
    } else {
        let c_shifted = c_abs.shr(right_shift);
        if !c_shifted.lt(exact_shifted) {
            return Nnedi3WindowStats {
                mean,
                sigma: 0.0,
                rho: 0.0,
                flat: true,
            };
        }

        exact_shifted.sub(c_shifted)
    };

    let taps_sq = taps * taps;
    let flat = if frac_bits >= 23 {
        let threshold = U64Pair::from_u32(taps_sq).shl(frac_bits - 23);
        fixed.lt(threshold)
    } else {
        let down = 23 - frac_bits;
        let add = (1u32 << down) - 1;
        let threshold = U64Pair::from_u32((taps_sq + add) >> down);
        fixed.lt(threshold)
    };

    if flat {
        return Nnedi3WindowStats {
            mean,
            sigma: 0.0,
            rho: 0.0,
            flat: true,
        };
    }

    let fixed_f32 = fixed.to_f32();
    let variance = ldexp_neg(fixed_f32, frac_bits) / (taps_sq as f32);
    let sigma = variance.sqrt();
    let rho = 1.0 / sigma;

    Nnedi3WindowStats {
        mean,
        sigma,
        rho,
        flat: false,
    }
}

/// Direct `i64`/`u64` integer variance route from Section 5.3 for verifying `reference_window_stats_u32`.
pub fn reference_window_stats_i64(sum: u32, sum_sq: u64, taps: u32) -> Nnedi3WindowStats {
    if sum == 0 {
        return Nnedi3WindowStats {
            mean: 0.0,
            sigma: 0.0,
            rho: 0.0,
            flat: true,
        };
    }

    let taps_u64 = u64::from(taps);
    let target = taps_u64 << 23;
    let mut exponent = 0u32;
    let mut scaled = u64::from(sum);
    while scaled < target {
        scaled <<= 1;
        exponent += 1;
    }

    let quot = scaled / taps_u64;
    let rem = scaled % taps_u64;
    let mut mantissa = quot;
    if rem * 2 > taps_u64 || (rem * 2 == taps_u64 && (mantissa & 1) != 0) {
        mantissa += 1;
    }

    let mean = ldexp_neg(mantissa as f32, exponent);
    let exact = taps_u64 * sum_sq - u64::from(sum) * u64::from(sum);
    let taps_mantissa = taps_u64 * mantissa;
    let diff = (taps_mantissa as i64) - (scaled as i64);
    let c_val = i128::from(diff) * i128::from(scaled + taps_mantissa);

    let exact_bits = if exact == 0 { 0 } else { 64 - exact.leading_zeros() };
    let frac_bits = (2 * exponent).min(61 - exact_bits);
    let right_shift = 2 * exponent - frac_bits;
    let shifted_c = (c_val >> right_shift) as i64;
    let fixed = ((exact << frac_bits) as i64) - shifted_c;

    let taps_sq = u64::from(taps) * u64::from(taps);
    let flat = if fixed <= 0 {
        true
    } else if frac_bits >= 23 {
        (fixed as u64) < (taps_sq << (frac_bits - 23))
    } else {
        let down = 23 - frac_bits;
        let threshold = (taps_sq + (1u64 << down) - 1) >> down;
        (fixed as u64) < threshold
    };

    if flat {
        return Nnedi3WindowStats {
            mean,
            sigma: 0.0,
            rho: 0.0,
            flat: true,
        };
    }

    let variance = ldexp_neg(fixed as f32, frac_bits) / (taps_sq as f32);
    let sigma = variance.sqrt();
    let rho = 1.0 / sigma;

    Nnedi3WindowStats {
        mean,
        sigma,
        rho,
        flat: false,
    }
}
