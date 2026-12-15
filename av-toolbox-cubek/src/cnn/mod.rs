//! Shared 3x3 convolutions, matrix multiplies and autotuning for CNN networks.

pub(crate) mod body;
pub(crate) mod kernels;
mod layer;
mod region;
pub mod tune;

#[cfg(test)]
mod tests;

#[cfg(any(test, feature = "test-support"))]
pub use self::body::epilogue;
pub use self::body::{Activation, CnnError, Finish, LayerMaps, LayerRun, run_layer, run_padded_layer};
#[cfg(any(test, feature = "test-support"))]
pub use self::kernels::transform_input;
#[cfg(test)]
pub(crate) use self::kernels::transform_values;
pub use self::kernels::{
    BodyConvolution,
    Candidate,
    Stride,
    StridedLayer,
    add_in_place,
    run_candidate,
    run_gemm,
    run_strided,
    supports_coop_mat_16,
};
pub(crate) use self::layer::upload_encoded;
pub use self::layer::{ConvLayer, PADDED_CHANNELS, PaddedLastLayer, Precision};
pub use self::region::{Region, tiles};
pub use self::tune::{CnnPlan, CnnTuneConfig, Epilogue};
