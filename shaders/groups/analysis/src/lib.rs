#![no_std]

#[cfg(feature = "edges-sobel")]
pub mod edges;
#[cfg(feature = "heatmap-lineart")]
pub mod heatmap;
#[cfg(feature = "labels-hysteresis")]
pub mod hysteresis;
#[cfg(feature = "labels-hysteresis")]
pub mod labels;
#[cfg(feature = "heatmap-lineart")]
pub mod lineart;
#[cfg(feature = "edges-sobel")]
pub mod sobel;

#[cfg(any(feature = "labels-hysteresis", feature = "heatmap-lineart"))]
use av_toolbox_shader_common::packed::unpack_u8;
#[cfg(feature = "heatmap-lineart")]
use av_toolbox_shader_common::packed::unpack_u16;
#[cfg(any(feature = "labels-hysteresis", feature = "heatmap-lineart"))]
use spirv_std::arch::IndexUnchecked;

#[cfg(any(feature = "labels-hysteresis", feature = "heatmap-lineart"))]
#[inline(always)]
pub(crate) fn load_u8(words: &[u32], index: u32) -> u32 {
    let word = unsafe { *words.index_unchecked((index >> 2) as usize) };
    unpack_u8(word, index & 3)
}

#[cfg(feature = "heatmap-lineart")]
#[inline(always)]
pub(crate) fn load_u16(words: &[u32], index: u32) -> u32 {
    let word = unsafe { *words.index_unchecked((index >> 1) as usize) };
    unpack_u16(word, index & 1)
}
