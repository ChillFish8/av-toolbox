#![no_std]

pub mod extreme;
pub mod median;
pub mod min_blur;
pub mod prewitt;
pub mod rgvs;

use av_toolbox_shader_common::border::{clamp_index, mirror_index};
use spirv_std::arch::IndexUnchecked;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct PlanePush {
    pub width: u32,
    pub height: u32,
}

#[inline(always)]
pub(crate) fn read_reflected(input: &[f32], width: u32, height: u32, column: i32, row: i32) -> f32 {
    let x = mirror_index(column, width);
    let y = mirror_index(row, height);
    unsafe { *input.index_unchecked((y * width + x) as usize) }
}

#[inline(always)]
pub(crate) fn read_edge(input: &[f32], width: u32, height: u32, column: i32, row: i32, clamp: u32) -> f32 {
    let x = if clamp != 0 {
        clamp_index(column, width)
    } else {
        mirror_index(column, width)
    };
    let y = if clamp != 0 {
        clamp_index(row, height)
    } else {
        mirror_index(row, height)
    };
    unsafe { *input.index_unchecked((y * width + x) as usize) }
}
