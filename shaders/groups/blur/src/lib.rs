#![no_std]
#![feature(f16)]

pub mod bilateral;
pub mod fixed;
pub mod lines;
pub mod plain;
pub mod staged;
pub mod tiled;
pub mod wide;

use av_toolbox_shader_common::border::{clamp_index, mirror_index};

/// Sample storage type shared across f32 and f16 blur entry points.
pub(crate) trait Sample: Copy {
    fn to_f32(self) -> f32;
    fn from_f32(value: f32) -> Self;
}

impl Sample for f32 {
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self
    }

    #[inline(always)]
    fn from_f32(value: f32) -> Self {
        value
    }
}

impl Sample for f16 {
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self as f32
    }

    #[inline(always)]
    fn from_f32(value: f32) -> Self {
        value as f16
    }
}

/// Folds `index` into `0..limit`, clamping when `clamp != 0` and reflecting-101 otherwise.
#[inline(always)]
pub(crate) fn fold(index: i32, limit: u32, clamp: u32) -> u32 {
    if clamp != 0 {
        clamp_index(index, limit)
    } else {
        mirror_index(index, limit)
    }
}
