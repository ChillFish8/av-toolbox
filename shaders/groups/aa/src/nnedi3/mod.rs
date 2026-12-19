pub mod predict;
pub mod prescreen;
pub mod stats;

use av_toolbox_shader_common::border::clamp_index;
use spirv_std::arch::IndexUnchecked;

pub(crate) const OUTPUT_FIELD: u32 = 0;
pub(crate) const OUTPUT_DH: u32 = 2;

#[derive(Copy, Clone)]
pub(crate) struct OutputBounds {
    pub clamp_limit: f32,
    pub peak: f32,
}

#[inline(always)]
pub(crate) fn clamp_kept_row(row: i32, parity: u32, height: u32) -> u32 {
    let min_row = parity as i32;
    let max_row = (height - 2 + parity) as i32;
    row.clamp(min_row, max_row) as u32
}

#[inline(always)]
pub(crate) fn clamp_compact_row(row: i32, height: u32) -> u32 {
    clamp_index(row, height)
}

#[inline(always)]
pub(crate) fn clamp_col(col: i32, width: u32) -> u32 {
    clamp_index(col, width)
}

#[inline(always)]
pub(crate) fn elliott(value: f32) -> f32 {
    let denom = 1.0 + value.abs();
    value / denom
}

#[inline(always)]
pub(crate) fn cubic_from_samples(sample_a: f32, sample_b: f32, sample_c: f32, sample_d: f32) -> f32 {
    let term_a = (-3.0 / 32.0) * sample_a;
    let term_b = (19.0 / 32.0) * sample_b;
    let term_c = (19.0 / 32.0) * sample_c;
    let term_d = (-3.0 / 32.0) * sample_d;
    ((term_a + term_b) + term_c) + term_d
}

#[inline(always)]
pub(crate) fn round_half_even_nonneg(value: f32) -> f32 {
    let floored = value.floor();
    let frac = value - floored;
    let is_odd = ((floored as u32) & 1) != 0;
    if frac > 0.5 || (frac == 0.5 && is_odd) {
        floored + 1.0
    } else {
        floored
    }
}

#[inline(always)]
pub(crate) fn round_clamp_sample(raw: f32, clamp_limit: f32) -> f32 {
    let clamped = raw.clamp(0.0, clamp_limit);
    round_half_even_nonneg(clamped)
}

#[inline(always)]
pub(crate) fn merge_sample(kept: f32, raw: f32, store_limit: f32, peak: f32) -> f32 {
    let rounded = round_clamp_sample(raw, store_limit);
    let merged = ((kept + rounded + 1.0) * 0.5).floor();
    merged.clamp(0.0, peak)
}

#[inline(always)]
pub(crate) fn copy_paired_kept(input: &[f32], output: &mut [f32], row: u32, col: u32, width: u32) {
    let kept_pos = ((row ^ 1) * width + col) as usize;
    let kept = unsafe { *input.index_unchecked(kept_pos) };
    unsafe {
        *output.index_unchecked_mut(kept_pos) = kept;
    }
}

#[inline(always)]
#[expect(clippy::too_many_arguments)]
pub(crate) fn write_rebuilt_sample(
    output_mode: u32,
    row: u32,
    col: u32,
    width: u32,
    value: f32,
    bounds: OutputBounds,
    input: &[f32],
    rebuilt: &mut [f32],
    output: &mut [f32],
) {
    if output_mode == OUTPUT_FIELD {
        let index = (row * width + col) as usize;
        let rounded = round_clamp_sample(value, bounds.clamp_limit);
        unsafe {
            *rebuilt.index_unchecked_mut(index) = value;
            *output.index_unchecked_mut(index) = rounded;
        }
    } else if output_mode == OUTPUT_DH {
        let out_index = ((2 * row + 1) * width + col) as usize;
        let rounded = round_clamp_sample(value, bounds.peak);
        unsafe {
            *output.index_unchecked_mut(out_index) = rounded;
        }
    } else {
        let index = (row * width + col) as usize;
        let kept = unsafe { *input.index_unchecked(index) };
        let merged = merge_sample(kept, value, bounds.clamp_limit, bounds.peak);
        unsafe {
            *output.index_unchecked_mut(index) = merged;
        }
    }
}
