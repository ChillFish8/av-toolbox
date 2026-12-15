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

pub mod aa;
pub mod artcnn;
pub mod bilateral;
pub mod blur;
pub mod cnn;
pub mod deband;
pub mod deblock;
pub mod degrain;
pub mod dehalo;
pub mod deinterlace;
pub mod depth;
pub mod dpir;
pub mod edges;
pub mod heatmap;
pub mod histogram;
pub mod hysteresis;
pub mod ivtc;
pub mod labels;
pub mod lineart;
pub mod matrix;
pub mod motion;
pub mod neighbourhood;
pub mod padding;
pub mod reduce;
pub mod resize;
pub mod retinex;
pub mod rgvs;
pub mod sobel;
pub mod values;
pub mod warp;
pub mod words;

pub use self::border::{Edge, mirror, reflect};
#[doc(hidden)]
pub use self::plane::are_distinct;
pub use self::plane::{DevicePlane, assert_plane, assert_plane_sized};
