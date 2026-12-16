#![no_std]

pub mod depth;
pub mod histogram;
pub mod matrix;
pub mod padding;
pub mod reduce;
pub mod values;
pub mod words;

use av_toolbox_shader_common::packed::{unpack_u8, unpack_u16};
use spirv_std::arch::IndexUnchecked;

#[inline(always)]
pub(crate) fn load_u8(words: &[u32], index: u32) -> u32 {
    let word = unsafe { *words.index_unchecked((index >> 2) as usize) };
    unpack_u8(word, index & 3)
}

#[inline(always)]
pub(crate) fn load_u16(words: &[u32], index: u32) -> u32 {
    let word = unsafe { *words.index_unchecked((index >> 1) as usize) };
    unpack_u16(word, index & 1)
}
