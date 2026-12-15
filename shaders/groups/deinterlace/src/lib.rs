#![no_std]

#[cfg(feature = "bwdif")]
mod bwdif;
#[cfg(any(feature = "qtgmc-core", feature = "qtgmc-steps"))]
mod qtgmc;

#[cfg(feature = "bwdif")]
pub use self::bwdif::bwdif;
#[cfg(feature = "qtgmc-steps")]
pub use self::qtgmc::{
    blur_and_spread,
    clamp_between,
    merge,
    repair_blend,
    resharpen,
    search_clip,
    shimmer_restore,
    subtract,
    vertical_midpoint,
};
#[cfg(feature = "qtgmc-core")]
pub use self::qtgmc::{bob, clamped_difference, temporal_limits, weighted_sum};
