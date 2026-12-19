pub mod predict;
pub mod prescreen;
pub mod stats;

use av_toolbox_shader_common::border::clamp_index;
use spirv_std::arch::IndexUnchecked;

pub(crate) const OUTPUT_FIELD: u32 = 0;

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
pub(crate) fn clamp_col(col: i32, width: u32) -> u32 {
    clamp_index(col, width)
}

#[inline(always)]
pub(crate) fn read_kept(input: &[f32], width: u32, height: u32, parity: u32, row: i32, col: i32) -> f32 {
    let clamped_row = clamp_kept_row(row, parity, height);
    let clamped_col = clamp_col(col, width);
    let index = (clamped_row * width + clamped_col) as usize;
    unsafe { *input.index_unchecked(index) }
}

#[inline(always)]
pub(crate) fn elliott(value: f32) -> f32 {
    let denom = 1.0 + value.abs();
    value / denom
}

#[inline(always)]
pub(crate) fn cubic_sample(input: &[f32], width: u32, height: u32, parity: u32, row: i32, col: i32) -> f32 {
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
pub(crate) fn write_rebuilt_sample(
    output_mode: u32,
    sample_pos: u32,
    value: f32,
    bounds: OutputBounds,
    input: &[f32],
    rebuilt: &mut [f32],
    output: &mut [f32],
) {
    let index = sample_pos as usize;
    if output_mode == OUTPUT_FIELD {
        let rounded = round_clamp_sample(value, bounds.clamp_limit);
        unsafe {
            *rebuilt.index_unchecked_mut(index) = value;
            *output.index_unchecked_mut(index) = rounded;
        }
    } else {
        let kept = unsafe { *input.index_unchecked(index) };
        let merged = merge_sample(kept, value, bounds.clamp_limit, bounds.peak);
        unsafe {
            *output.index_unchecked_mut(index) = merged;
        }
    }
}
