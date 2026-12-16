/// The two scalars a block's confidence is scored with, both on the normalised SAD scale.
///
/// `noise_floor` is the SAD two noisy copies of the same content reach by chance, and is taken off the
/// best SAD first. `thsad` is how far past the floor a block goes before its confidence reaches 0. It
/// must be above 0.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConfidenceScores {
    pub noise_floor: f32,
    pub thsad: f32,
}
