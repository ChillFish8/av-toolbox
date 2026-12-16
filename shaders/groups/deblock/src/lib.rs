#![no_std]

pub mod h264;
pub mod pp7;
pub mod qed;
mod rounding;

use av_toolbox_shader_common::packed::{unpack_u8, unpack_u16};
use spirv_std::arch::{IndexUnchecked, atomic_and, atomic_or};
use spirv_std::memory::{Scope, Semantics};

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

#[inline(always)]
pub(crate) fn store_u8_atomic(words: &mut [u32], index: u32, value: u32) {
    let word_index = (index >> 2) as usize;
    let shift = (index & 3) * 8;
    let clear_mask = !(0xffu32 << shift);
    let value_bits = (value & 0xff) << shift;
    unsafe {
        let slot = words.index_unchecked_mut(word_index);
        atomic_and::<u32, { Scope::Device as u32 }, { Semantics::NONE.bits() }>(slot, clear_mask);
        atomic_or::<u32, { Scope::Device as u32 }, { Semantics::NONE.bits() }>(slot, value_bits);
    }
}

#[inline(always)]
pub(crate) fn store_u16_atomic(words: &mut [u32], index: u32, value: u32) {
    let word_index = (index >> 1) as usize;
    let shift = (index & 1) * 16;
    let clear_mask = !(0xffffu32 << shift);
    let value_bits = (value & 0xffff) << shift;
    unsafe {
        let slot = words.index_unchecked_mut(word_index);
        atomic_and::<u32, { Scope::Device as u32 }, { Semantics::NONE.bits() }>(slot, clear_mask);
        atomic_or::<u32, { Scope::Device as u32 }, { Semantics::NONE.bits() }>(slot, value_bits);
    }
}
