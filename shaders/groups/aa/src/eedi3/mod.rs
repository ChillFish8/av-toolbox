pub mod check;
pub mod exact;
pub mod interpolate;
pub mod mask;
pub mod path;

use spirv_std::arch::IndexUnchecked;

pub(crate) const EEDI3_MAX_MDIS: u32 = 40;
pub(crate) const BACKPOINTERS_PER_WORD: u32 = 16;
pub(crate) const ACTIVE_PER_WORD: u32 = 32;
pub(crate) const TO_ZERO_CODE: u32 = 3;

#[inline(always)]
pub(crate) fn plane_row(field_row: u32, first_rebuilt: u32) -> u32 {
    2 * field_row + first_rebuilt
}

#[inline(always)]
pub(crate) fn reflect(index: i32, length: u32) -> u32 {
    let last = length as i32 - 1;
    let reflected = if index < 0 {
        -index
    } else if index > last {
        2 * last - index
    } else {
        index
    };

    reflected.clamp(0, last) as u32
}

#[inline(always)]
pub(crate) fn sample_at(input: &[f32], row_start: u32, column: i32, width: u32) -> i32 {
    let inside = reflect(column, width);
    unsafe { *input.index_unchecked((row_start + inside) as usize) as i32 }
}

#[inline(always)]
pub(crate) fn row_start(row: i32, width: u32, height: u32) -> u32 {
    reflect(row, height) * width
}
