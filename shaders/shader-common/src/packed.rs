/// Loads the `u8` lane at `index` from a slice of packed `u32` words.
#[inline(always)]
pub fn load_u8(words: &[u32], index: u32) -> u32 {
    let word = words[(index >> 2) as usize];
    let lane = index & 3;
    unpack_u8(word, lane)
}

/// Loads the `u16` lane at `index` from a slice of packed `u32` words.
#[inline(always)]
pub fn load_u16(words: &[u32], index: u32) -> u32 {
    let word = words[(index >> 1) as usize];
    let lane = index & 1;
    unpack_u16(word, lane)
}

/// Packs four 8-bit values into a single little-endian `u32` word.
#[inline(always)]
pub fn pack_u8x4(first: u32, second: u32, third: u32, fourth: u32) -> u32 {
    (first & 0xff) | ((second & 0xff) << 8) | ((third & 0xff) << 16) | ((fourth & 0xff) << 24)
}

/// Packs two 16-bit values into a single little-endian `u32` word.
#[inline(always)]
pub fn pack_u16x2(low: u32, high: u32) -> u32 {
    (low & 0xffff) | ((high & 0xffff) << 16)
}

/// Extracts an 8-bit lane from a little-endian `u32` word.
#[inline(always)]
pub fn unpack_u8(word: u32, lane: u32) -> u32 {
    (word >> ((lane & 3) * 8)) & 0xff
}

/// Extracts a 16-bit lane from a little-endian `u32` word.
#[inline(always)]
pub fn unpack_u16(word: u32, lane: u32) -> u32 {
    (word >> ((lane & 1) * 16)) & 0xffff
}

/// Converts an 8-bit sample in `0..=255` to a normalized float in `0.0..=1.0`.
#[inline(always)]
pub fn u8_to_norm_f32(value: u32) -> f32 {
    (value & 0xff) as f32 * (1.0 / 255.0)
}

/// Converts a normalized float in `0.0..=1.0` to a rounded 8-bit sample.
#[inline(always)]
pub fn norm_f32_to_u8(value: f32) -> u32 {
    let clamped = value.clamp(0.0, 1.0);
    (clamped * 255.0 + 0.5) as u32
}

/// Converts a 16-bit sample in `0..=65535` to a normalized float in `0.0..=1.0`.
#[inline(always)]
pub fn u16_to_norm_f32(value: u32) -> f32 {
    (value & 0xffff) as f32 * (1.0 / 65535.0)
}

/// Converts a normalized float in `0.0..=1.0` to a rounded 16-bit sample.
#[inline(always)]
pub fn norm_f32_to_u16(value: f32) -> u32 {
    let clamped = value.clamp(0.0, 1.0);
    (clamped * 65535.0 + 0.5) as u32
}
