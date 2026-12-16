pub mod directions;
pub mod directions_both;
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
