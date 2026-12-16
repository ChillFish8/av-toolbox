use av_toolbox_core::StageError;
use av_toolbox_cubek::DevicePlane;
use av_toolbox_cubek::artcnn::{
    CnnError,
    CnnPlan,
    LayerRun,
    Maps,
    Model,
    Network,
    Precision,
    TILE_BUDGET,
    Weights,
    artcnn,
    fits_whole,
    scratch_sizes,
    tile_side,
    warm_up,
};
use av_toolbox_gpu::{BuildContext, FrameContext, GpuClient, PlaneBuffer};
use av_toolbox_models::{Located, MissingModel, Store};
use schemars::JsonSchema;
use serde::Deserialize;

use crate::cnn::{
    PrecisionName,
    allocation_cap,
    broken_model,
    checked_precision,
    cnn_plan,
    failed_run,
    failed_warm_up,
    kernel_summary,
    unreadable_model,
};

/// An ArtCNN network, as a stage's arguments name it.
#[derive(Debug, Default, Deserialize, JsonSchema, Copy, Clone, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub(crate) enum ModelName {
    #[default]
    R8f64,
    R16f96,
}

impl ModelName {
    pub(crate) fn model(self) -> Model {
        match self {
            Self::R8f64 => Model::R8F64,
            Self::R16f96 => Model::R16F96,
        }
    }

    fn argument(self) -> &'static str {
        match self {
            Self::R8f64 => "r8f64",
            Self::R16f96 => "r16f96",
        }
    }
}

fn model_missing(stage: &str, name: ModelName, missing: MissingModel) -> StageError {
    let argument = name.argument();
    let message = format!("{stage} cannot find the weights for model = \"{argument}\". {missing}");

    StageError::msg(message)
}

/// Finds `name`'s weight file in `store`, or the copy built into the binary.
pub(crate) fn locate(stage: &str, store: &Store, name: ModelName) -> Result<Located, StageError> {
    let model = name.model();
    let found = store.find("artcnn", model.file_name());

    match found {
        Ok(located) => Ok(located),
        Err(missing) => Err(model_missing(stage, name, missing)),
    }
}

/// Reads, parses and uploads `name`'s weights in `precision`'s type.
fn load_network(
    stage: &str,
    client: &GpuClient,
    store: &Store,
    name: ModelName,
    precision: Precision,
) -> Result<Network, StageError> {
    let model = name.model();
    let file = model.file_name();
    let located = locate(stage, store, name)?;
    let read = located.read();
    let bytes = match read {
        Ok(bytes) => bytes,
        Err(error) => return Err(unreadable_model(stage, file, error)),
    };

    let parsed = Weights::parse(&bytes, model.features(), model.blocks());
    let weights = match parsed {
        Ok(weights) => weights,
        Err(error) => return Err(broken_model(stage, file, error)),
    };

    let uploaded = Network::upload_model(client, model, &weights, precision);
    match uploaded {
        Ok(network) => Ok(network),
        Err(error) => Err(broken_model(stage, file, error)),
    }
}

/// The tile side a `width` by `height` frame runs at.
///
/// That is the frame's longer side, one tile, when the whole frame fits the scratch budget and `cap`, the
/// device's largest buffer. Otherwise it is the largest square tile they allow.
pub(crate) fn frame_tile(
    features: u32,
    halo: u32,
    precision: Precision,
    cap: usize,
    width: u32,
    height: u32,
) -> u32 {
    let whole = fits_whole(features, precision, width, height, TILE_BUDGET, cap);

    if whole {
        return width.max(height);
    }

    tile_side(features, halo, precision, TILE_BUDGET, cap)
}

fn tile_for(network: &Network, cap: usize, width: u32, height: u32) -> u32 {
    let features = network.features();
    let halo = network.halo();
    let precision = network.precision();

    frame_tile(features, halo, precision, cap, width, height)
}

/// The four feature maps that a frame's tiles work in.
struct MapBuffers {
    conv0: PlaneBuffer,
    first: PlaneBuffer,
    second: PlaneBuffer,
    third: PlaneBuffer,
}

impl MapBuffers {
    /// Takes scratch for a `width` by `height` frame split into tiles of `tile`.
    fn new(context: &FrameContext, network: &Network, tile: u32, width: u32, height: u32) -> Self {
        let sizes = scratch_sizes(network, tile, width, height);
        let conv0 = context.scratch(sizes.conv0_bytes);
        let first = context.scratch(sizes.map_bytes);
        let second = context.scratch(sizes.map_bytes);
        let third = context.scratch(sizes.map_bytes);

        Self {
            conv0,
            first,
            second,
            third,
        }
    }

    fn maps(&self) -> Maps<'_> {
        Maps {
            conv0: self.conv0.gpu_buffer(),
            first: self.first.gpu_buffer(),
            second: self.second.gpu_buffer(),
            third: self.third.gpu_buffer(),
        }
    }
}

/// What a warm-up chose: the tile side, and how each body layer of each tile ran.
struct Warmed {
    tile: u32,
    layers: Vec<LayerRun>,
}

fn warm_up_network(
    client: &GpuClient,
    context: &FrameContext,
    network: &Network,
    cap: usize,
    width: u32,
    height: u32,
    rounded: bool,
) -> Result<Warmed, CnnError> {
    let tile = tile_for(network, cap, width, height);
    let buffers = MapBuffers::new(context, network, tile, width, height);
    let maps = buffers.maps();

    let layers = warm_up(client, network, width, height, rounded, tile, maps)?;

    Ok(Warmed { tile, layers })
}

/// ArtCNN, read, uploaded and warmed up for planes of one size.
pub(crate) struct Supersampler {
    stage: &'static str,
    network: Network,
    tile: u32,
    rounded: bool,
    #[cfg(all(test, feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]
    layers: Vec<LayerRun>,
}

impl Supersampler {
    /// Finds and reads `model` at `precision`, then warms it up on a `width` by `height` plane.
    ///
    /// Its output is rounded to whole codes when `rounded` is set.
    pub(crate) fn load(
        stage: &'static str,
        context: &BuildContext,
        model: ModelName,
        precision: PrecisionName,
        width: u32,
        height: u32,
        rounded: bool,
    ) -> Result<Self, StageError> {
        let plan = cnn_plan(context);

        Self::load_with_plan(stage, context, model, precision, width, height, rounded, plan)
    }

    /// The same as [Supersampler::load](crate::artcnn::Supersampler::load), using `plan` for body
    /// convolution candidate selection.
    #[expect(
        clippy::too_many_arguments,
        reason = "each argument is a distinct input of the load"
    )]
    pub(crate) fn load_with_plan(
        stage: &'static str,
        context: &BuildContext,
        model: ModelName,
        precision: PrecisionName,
        width: u32,
        height: u32,
        rounded: bool,
        plan: CnnPlan,
    ) -> Result<Self, StageError> {
        let capabilities = context.capabilities();
        let precision = checked_precision(stage, capabilities, precision)?;

        let client = context.client();
        let store = Store::from_environment();
        let uploaded = load_network(stage, client, &store, model, precision)?;
        let network = uploaded.with_plan(plan);

        let frame_context = context.frame_context();
        let cap = allocation_cap(capabilities);
        let outcome = warm_up_network(client, &frame_context, &network, cap, width, height, rounded)
            .map_err(|error| failed_warm_up(stage, error))?;

        let summary = kernel_summary(&outcome.layers);
        tracing::info!(
            stage = stage,
            "warmed up ArtCNN, with the body convolutions on {summary}",
        );

        Ok(Self {
            stage,
            network,
            tile: outcome.tile,
            rounded,
            #[cfg(all(test, feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]
            layers: outcome.layers,
        })
    }

    #[cfg(all(test, feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]
    pub(crate) fn tile(&self) -> u32 {
        self.tile
    }

    /// The model the network was uploaded as.
    #[cfg(all(test, feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]
    pub(crate) fn model(&self) -> Option<Model> {
        self.network.model()
    }

    /// How each body layer of each tile ran in the warm-up.
    #[cfg(all(test, feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]
    pub(crate) fn layers(&self) -> &[LayerRun] {
        &self.layers
    }

    /// Doubles `input` into `output`, both f32 code values up to `peak`.
    ///
    /// The output is rounded to whole codes when the supersampler was loaded to round. `input` must be
    /// the size given to [Supersampler::load](crate::artcnn::Supersampler::load), since the tile is
    /// chosen there.
    pub(crate) fn run(
        &self,
        client: &GpuClient,
        context: &FrameContext,
        input: DevicePlane<'_>,
        peak: f32,
        output: DevicePlane<'_>,
    ) -> Result<(), StageError> {
        let width = input.width();
        let height = input.height();
        let buffers = MapBuffers::new(context, &self.network, self.tile, width, height);
        let maps = buffers.maps();

        artcnn(
            client,
            &self.network,
            input,
            peak,
            self.rounded,
            self.tile,
            maps,
            output,
        )
        .map_err(|error| failed_run(self.stage, error))
    }
}
