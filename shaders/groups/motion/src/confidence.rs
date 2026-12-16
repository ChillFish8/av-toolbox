#[inline(always)]
pub(crate) fn confidence_of(best_sad: f32, noise_floor: f32, thsad: f32) -> f32 {
    let excess = (best_sad - noise_floor).max(0.0);
    let thsad_sq = thsad * thsad;
    let excess_sq = excess * excess;
    let confidence = (thsad_sq - excess_sq) / (thsad_sq + excess_sq);
    confidence.max(0.0)
}
