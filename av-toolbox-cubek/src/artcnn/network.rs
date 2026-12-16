use av_toolbox_gpu::{GpuBuffer, GpuClient};
use half::f16;

use crate::DevicePlane;
use crate::artcnn::{Layer, Model, Weights, WeightsError, first_layer, last_layer, winograd_allowed};
use crate::cnn::kernels::run_candidate_with_scratch;
use crate::cnn::{
    Activation,
    BodyConvolution,
    Candidate,
    CnnError,
    CnnPlan,
    ConvLayer,
    Epilogue,
    Finish,
    LayerMaps,
    LayerRun,
    PADDED_CHANNELS,
    PaddedLastLayer,
    Precision,
    Region,
    run_layer,
    upload_encoded,
};
use crate::plane::are_distinct;

/// The bytes one sample of the padded last layer's f32 output takes.
const PADDED_SAMPLE_BYTES: usize = PADDED_CHANNELS * size_of::<f32>();

/// One layer's weights and bias on the device, in the feature maps' type.
pub(crate) struct LayerBuffers {
    pub(crate) weights: GpuBuffer,
    pub(crate) bias: GpuBuffer,
    pub(crate) out_channels: u32,
    pub(crate) in_channels: u32,
}

/// An ArtCNN network's weights on the device and its body-convolution autotune plan.
pub struct Network {
    model: Option<Model>,
    features: u32,
    blocks: u32,
    precision: Precision,
    first: LayerBuffers,
    body: Vec<ConvLayer>,
    last: LayerBuffers,
    padded_last: PaddedLastLayer,
    plan: CnnPlan,
}

impl Network {
    /// Uploads `weights` in `precision`'s type, refusing weights whose layers do not match their model.
    pub fn upload(client: &GpuClient, weights: &Weights, precision: Precision) -> Result<Self, WeightsError> {
        upload_network(client, None, weights, precision)
    }

    /// Uploads `model`'s `weights` in `precision`'s type, refusing weights of another shape.
    pub fn upload_model(
        client: &GpuClient,
        model: Model,
        weights: &Weights,
        precision: Precision,
    ) -> Result<Self, WeightsError> {
        let found = [weights.features, weights.blocks];
        let expected = [model.features(), model.blocks()];

        if found != expected {
            return Err(WeightsError::ModelShape { found, expected });
        }

        upload_network(client, Some(model), weights, precision)
    }

    /// Returns this network using `plan` to select body-convolution candidates.
    pub fn with_plan(self, plan: CnnPlan) -> Self {
        Self { plan, ..self }
    }

    pub fn plan(&self) -> &CnnPlan {
        &self.plan
    }

    pub fn model(&self) -> Option<Model> {
        self.model
    }

    pub fn features(&self) -> u32 {
        self.features
    }

    pub fn blocks(&self) -> u32 {
        self.blocks
    }

    pub fn precision(&self) -> Precision {
        self.precision
    }

    /// How many samples past a tile's edge the network reads, one per layer.
    pub fn halo(&self) -> u32 {
        self.body.len() as u32 + 2
    }

    pub(crate) fn first_layer(&self) -> &LayerBuffers {
        &self.first
    }

    /// Body layer `index` of the forward pass, counting the first layer as 0.
    pub(crate) fn body_layer(&self, index: usize) -> &ConvLayer {
        let position = index
            .checked_sub(1)
            .filter(|position| *position < self.body.len());

        match position {
            Some(position) => &self.body[position],
            None => panic!("layer {index} does not map the features to themselves"),
        }
    }

    pub(crate) fn last_layer(&self) -> &LayerBuffers {
        &self.last
    }

    pub(crate) fn padded_last_layer(&self) -> &PaddedLastLayer {
        &self.padded_last
    }
}

fn upload_network(
    client: &GpuClient,
    model: Option<Model>,
    weights: &Weights,
    precision: Precision,
) -> Result<Network, WeightsError> {
    weights.validate()?;

    let winograd = model.is_some_and(winograd_allowed);
    let last_index = weights.layers.len() - 1;
    let mut body = Vec::new();

    for layer in &weights.layers[1..last_index] {
        let widened_weights = widen(&layer.weights);
        let widened_bias = widen(&layer.bias);
        let uploaded = ConvLayer::upload(
            client,
            &widened_weights,
            Some(&widened_bias),
            weights.features,
            precision,
            winograd,
        )
        .expect("GPU weight upload succeeds");

        body.push(uploaded);
    }

    let first = upload_buffers(client, &weights.layers[0], precision);
    let last_layer = &weights.layers[last_index];
    let last = upload_buffers(client, last_layer, precision);
    let last_weights = widen(&last_layer.weights);
    let last_bias = widen(&last_layer.bias);
    let padded_last = PaddedLastLayer::upload(
        client,
        &last_weights,
        Some(&last_bias),
        weights.features,
        last_layer.out_channels,
        precision,
    )
    .expect("GPU padded last layer upload succeeds");

    Ok(Network {
        model,
        features: weights.features,
        blocks: weights.blocks,
        precision,
        first,
        body,
        last,
        padded_last,
        plan: CnnPlan::baseline(),
    })
}

fn upload_buffers(client: &GpuClient, layer: &Layer, precision: Precision) -> LayerBuffers {
    let widened_weights = widen(&layer.weights);
    let widened_bias = widen(&layer.bias);
    let weights = upload_encoded(client, &widened_weights, precision).expect("GPU weight upload succeeds");
    let bias = upload_encoded(client, &widened_bias, precision).expect("GPU bias upload succeeds");

    LayerBuffers {
        weights,
        bias,
        out_channels: layer.out_channels,
        in_channels: layer.in_channels,
    }
}

fn widen(values: &[f16]) -> Vec<f32> {
    values.iter().map(|value| value.to_f32()).collect()
}

/// The device buffers one region's forward pass works in.
pub struct Maps<'a> {
    pub conv0: &'a GpuBuffer,
    pub first: &'a GpuBuffer,
    pub second: &'a GpuBuffer,
    pub third: &'a GpuBuffer,
}

/// Runs the network over `region` of `input`, divided by `peak`, and writes the doubled `core` into `output`.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a distinct input of the forward pass"
)]
pub fn run_region(
    client: &GpuClient,
    network: &Network,
    input: DevicePlane<'_>,
    peak: f32,
    rounded: bool,
    region: Region,
    core: Region,
    maps: Maps<'_>,
    output: DevicePlane<'_>,
) -> Result<Vec<LayerRun>, CnnError> {
    run_region_on(
        client, network, None, input, peak, rounded, region, core, maps, output,
    )
}

/// Runs the network over `region` forcing every body convolution to use `candidate`.
#[cfg(any(test, feature = "test-support"))]
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a distinct input of the forward pass"
)]
pub fn run_region_with_candidate(
    client: &GpuClient,
    network: &Network,
    candidate: Candidate,
    input: DevicePlane<'_>,
    peak: f32,
    rounded: bool,
    region: Region,
    core: Region,
    maps: Maps<'_>,
    output: DevicePlane<'_>,
) -> Result<Vec<LayerRun>, CnnError> {
    run_region_on(
        client,
        network,
        Some(candidate),
        input,
        peak,
        rounded,
        region,
        core,
        maps,
        output,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a distinct input of the forward pass"
)]
fn run_region_on(
    client: &GpuClient,
    network: &Network,
    forced_candidate: Option<Candidate>,
    input: DevicePlane<'_>,
    peak: f32,
    rounded: bool,
    region: Region,
    core: Region,
    maps: Maps<'_>,
    output: DevicePlane<'_>,
) -> Result<Vec<LayerRun>, CnnError> {
    let every_range = [
        maps.conv0.whole(),
        maps.first.whole(),
        maps.second.whole(),
        maps.third.whole(),
    ];
    debug_assert!(are_distinct(&every_range), "two of the maps are the same buffer");

    let bytes = map_bytes(network, region);
    for map in [maps.conv0, maps.first, maps.second, maps.third] {
        assert!(map.bytes() >= bytes, "a map is smaller than the region's maps");
    }

    let conv0_needed = conv0_bytes(network, region);
    assert!(
        maps.conv0.bytes() >= conv0_needed,
        "conv0 is smaller than the region's last layer needs"
    );

    first_layer(client, network, input, peak, region, maps.conv0)?;

    let spare = [maps.first, maps.second, maps.third];
    let mut runs = Vec::new();
    let mut state = maps.conv0;
    let mut layer = 1;
    let activated = Finish {
        activation: Activation::Silu,
        residual: None,
        skip: None,
    };

    for _ in 0..network.blocks() {
        let [first, second] = two_others(&spare, state);
        let joined = Finish {
            activation: Activation::None,
            residual: Some(state),
            skip: None,
        };

        let first_run = run_body_layer(
            client,
            network,
            forced_candidate,
            layer,
            state,
            first,
            region,
            activated,
        )?;
        let second_run = run_body_layer(
            client,
            network,
            forced_candidate,
            layer + 1,
            first,
            second,
            region,
            activated,
        )?;
        let third_run = run_body_layer(
            client,
            network,
            forced_candidate,
            layer + 2,
            second,
            first,
            region,
            joined,
        )?;
        runs.extend([first_run, second_run, third_run]);

        state = first;
        layer += 3;
    }

    let [joined, _] = two_others(&spare, state);
    let skipped = Finish {
        activation: Activation::None,
        residual: Some(maps.conv0),
        skip: None,
    };
    let join_run = run_body_layer(
        client,
        network,
        forced_candidate,
        layer,
        state,
        joined,
        region,
        skipped,
    )?;
    runs.push(join_run);

    last_layer(client, network, joined, region, core, peak, rounded, output)?;

    Ok(runs)
}

#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a distinct input of the body layer"
)]
fn run_body_layer(
    client: &GpuClient,
    network: &Network,
    forced_candidate: Option<Candidate>,
    layer: usize,
    input: &GpuBuffer,
    output: &GpuBuffer,
    region: Region,
    finish: Finish<'_>,
) -> Result<LayerRun, CnnError> {
    if let Some(candidate) = forced_candidate {
        let convolution = BodyConvolution::of_layer(network, layer, input, output, region, finish);
        let scratch = if candidate == Candidate::WinogradCoop {
            Some(network.plan().winograd_scratch(client, &convolution)?)
        } else {
            None
        };
        run_candidate_with_scratch(client, candidate, &convolution, scratch.as_ref())?;
        return Ok(LayerRun { candidate });
    }

    let conv = network.body_layer(layer);
    let epilogue = Epilogue::of_layer(network, layer, finish);
    let maps = LayerMaps { input, output };

    run_layer(client, network.plan(), conv, maps, region, finish, epilogue)
}

fn map_bytes(network: &Network, region: Region) -> u64 {
    let map_count = u64::from(region.samples()) * u64::from(network.features());
    map_count * network.precision().bytes() as u64
}

fn conv0_bytes(network: &Network, region: Region) -> u64 {
    let sample_bytes = conv0_sample_bytes(network.features(), network.precision());
    u64::from(region.samples()) * sample_bytes as u64
}

pub(crate) fn conv0_sample_bytes(features: u32, precision: Precision) -> usize {
    let map_sample_bytes = features as usize * precision.bytes();
    map_sample_bytes.max(PADDED_SAMPLE_BYTES)
}

fn two_others<'a>(spare: &[&'a GpuBuffer; 3], state: &GpuBuffer) -> [&'a GpuBuffer; 2] {
    let others: Vec<&'a GpuBuffer> = spare
        .iter()
        .copied()
        .filter(|candidate| !std::ptr::eq(*candidate, state))
        .collect();

    [others[0], others[1]]
}
