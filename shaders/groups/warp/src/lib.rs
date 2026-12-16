#![no_std]

pub mod blur;
pub mod warp;

/// The rounded mean of two values, the way aWarpSharp2 averages.
#[inline(always)]
pub(crate) fn average(first: i32, second: i32) -> i32 {
    (first + second + 1) >> 1
}
