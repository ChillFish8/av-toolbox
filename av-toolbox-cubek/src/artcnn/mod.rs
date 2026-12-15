mod body;
mod ends;
mod network;
mod tiling;
mod weights;

#[cfg(test)]
mod tests;

#[cfg(any(test, feature = "test-support"))]
pub use self::body::epilogue;
#[cfg(test)]
pub(crate) use self::body::transform_weights;
pub use self::ends::{first_layer, last_layer, padded_last_layer, shuffle};
#[cfg(any(test, feature = "test-support"))]
pub use self::network::run_region_with_candidate;
pub use self::network::{Maps, Network, run_region};
pub use self::tiling::{ScratchSizes, TILE_BUDGET, artcnn, fits_whole, scratch_sizes, tile_side, warm_up};
pub use self::weights::{Layer, Model, Weights, WeightsError, layer_shapes, winograd_allowed};
pub use crate::cnn::{
    Activation,
    Candidate,
    CnnError,
    CnnPlan,
    CnnTuneConfig,
    Epilogue,
    Finish,
    LayerRun,
    Precision,
    Region,
    tiles,
};
#[cfg(any(test, feature = "test-support"))]
pub use crate::cnn::{BodyConvolution, run_candidate, supports_coop_mat_16, transform_input};
