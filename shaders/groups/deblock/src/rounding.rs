/// `left * right` rounded to f32, behind an always-zero `opaque_zero` so no compiler fuses it into an add.
#[inline(always)]
pub(crate) fn rounded_product(left: f32, right: f32, opaque_zero: u32) -> f32 {
    let product = left * right;
    let bits = product.to_bits() ^ opaque_zero;

    f32::from_bits(bits)
}
