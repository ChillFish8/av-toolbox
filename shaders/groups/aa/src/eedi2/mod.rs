pub mod directions;
pub mod fill;
pub mod lattice;
pub mod masks;
pub mod votes;

use spirv_std::arch::IndexUnchecked;

#[inline(always)]
pub(crate) fn field_sample(input: &[f32], width: u32, offset: u32, row: u32, column: u32) -> f32 {
    let plane_row = 2 * row + offset;
    let index = (plane_row * width + column) as usize;
    unsafe { *input.index_unchecked(index) }
}

#[inline(always)]
pub(crate) fn is_interior(position: u32, width: u32, rows: u32) -> bool {
    let row = position / width;
    let column = position % width;

    row >= 1 && row + 1 < rows && column >= 1 && column + 1 < width
}
