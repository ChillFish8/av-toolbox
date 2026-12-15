#![cfg_attr(docsrs, feature(doc_cfg))]
#![cfg_attr(docsrs, doc(auto_cfg))]

//! Shared GPU kernels for av-toolbox stages.
//!
//! Every module launches its kernels over planes the caller already holds on the device.

mod border;
#[doc(hidden)]
pub mod dispatch;
mod plane;
pub(crate) mod shaders;
#[cfg(any(test, feature = "test-support"))]
pub mod testing;

// Slice 1A: core-ops

#[cfg(any())]
pub mod depth;
#[cfg(any())]
pub mod histogram;
#[cfg(any())]
pub mod matrix;
#[cfg(any())]
pub mod padding;
#[cfg(any())]
pub mod reduce;
#[cfg(any())]
pub mod values;
#[cfg(any())]
pub mod words;

// Slice 1C: blur + neighbourhood

#[cfg(any())]
pub mod bilateral;
#[cfg(any())]
pub mod blur;
#[cfg(any())]
pub mod neighbourhood;
#[cfg(any())]
pub mod rgvs;

// Slice 1E: deband + deblock

#[cfg(any())]
pub mod deband;
#[cfg(any())]
pub mod deblock;

// Slice 1H: motion + degrain

#[cfg(any())]
pub mod degrain;
#[cfg(any())]
pub mod motion;

// Slice 1D: resize + retinex + warp

#[cfg(any())]
pub mod resize;
#[cfg(any())]
pub mod retinex;
#[cfg(any())]
pub mod warp;

// Slice 1B: analysis

#[cfg(any())]
pub mod edges;
#[cfg(any())]
pub mod heatmap;
#[cfg(any())]
pub mod hysteresis;
#[cfg(any())]
pub mod labels;
#[cfg(any())]
pub mod lineart;
#[cfg(any())]
pub mod sobel;

// Slice 1F: dehalo

#[cfg(any())]
pub mod dehalo;

// Slice 1G: deinterlace + ivtc

#[cfg(any())]
pub mod deinterlace;
#[cfg(any())]
pub mod ivtc;

// Slice 1I: aa

#[cfg(any())]
pub mod aa;

// Wave 2: CNN networks

#[cfg(any())]
pub mod artcnn;
#[cfg(any())]
pub mod cnn;
#[cfg(any())]
pub mod dpir;

pub use self::border::{Edge, mirror, reflect};
#[doc(hidden)]
pub use self::plane::are_distinct;
pub use self::plane::{DevicePlane, assert_plane, assert_plane_sized};
