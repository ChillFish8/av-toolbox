use av_toolbox_core::{
    BoundInputs,
    Filter,
    FilterDefinition,
    InputSignature,
    Inputs,
    Parallelism,
    StageDefinition,
    StageError,
    StageInstance,
};
use av_toolbox_cubek::DevicePlane;
use av_toolbox_cubek::aa::{
    NNEDI3_PACK,
    NNEDI3_WEIGHTS_FILE,
    Nnedi3Arguments,
    Nnedi3Clamp,
    Nnedi3Scratch,
    Nnedi3Weights,
    PreparedNnedi3Weights,
    nnedi3_field,
    nnedi3_fields,
    nnedi3_scratch,
    transpose,
};
use av_toolbox_gpu::{
    BuildContext,
    Capabilities,
    Channel,
    DeviceSide,
    FormatSet,
    Frame,
    FrameContext,
    FrameFormat,
    GpuClient,
    GpuError,
    Offered,
    OutputFormats,
    PlaneBuffer,
    ResolvedFormats,
    StreamFormat,
    StreamTemplate,
};
use av_toolbox_models::{Located, Store};
use schemars::JsonSchema;
use serde::Deserialize;

use crate::aa::direction::{Direction, FieldPass, checked_dimensions, missing_plane};
use crate::bits::bits_of;
use crate::checks::between_u32;
use crate::codes::CodeValues;
use crate::dispatch::gpu_error;
use crate::masked::{
    INPUT,
    MASK,
    MASKED_INPUTS,
    MaskedFilter,
    accepts_masked_input,
    checked_input,
    checked_mask,
    masked_output,
    missing_input,
};
use crate::planes::ChannelName;
use crate::planewise::{PlaneFilter, Planewise};
use crate::scratch::Scratch;
use crate::selection::{PlaneDefault, selected_planes};

const STAGE: &str = "aa/nnedi3";

const DEFAULT_NSIZE: u32 = 0;

const DEFAULT_NNS: u32 = 4;

const DEFAULT_QUAL: u32 = 2;

const DEFAULT_ETYPE: u32 = 0;

const DEFAULT_PSCRN: u32 = 4;

const MAX_NSIZE: u32 = 6;

const MAX_NNS: u32 = 4;

const MIN_QUAL: u32 = 1;

const MAX_QUAL: u32 = 2;

const MAX_ETYPE: u32 = 1;

const MAX_PSCRN: u32 = 4;

fn default_nsize() -> u32 {
    DEFAULT_NSIZE
}

fn default_nns() -> u32 {
    DEFAULT_NNS
}

fn default_qual() -> u32 {
    DEFAULT_QUAL
}

fn default_etype() -> u32 {
    DEFAULT_ETYPE
}

fn default_pscrn() -> u32 {
    DEFAULT_PSCRN
}

/// NNEDI3 network and prescreener settings.
#[derive(Debug, Deserialize, JsonSchema, PartialEq, Eq, Clone, Copy)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct Nnedi3Tuning {
    /// The predictor window size index, between 0 and 6.
    pub(crate) nsize: u32,
    /// The predictor neuron count index, between 0 and 4.
    pub(crate) nns: u32,
    /// The number of predictor networks averaged, between 1 and 2.
    pub(crate) qual: u32,
    /// The weight set index, between 0 and 1.
    pub(crate) etype: u32,
    /// The prescreener mode, between 0 and 4.
    pub(crate) pscrn: u32,
}

impl Default for Nnedi3Tuning {
    fn default() -> Self {
        Self {
            nsize: DEFAULT_NSIZE,
            nns: DEFAULT_NNS,
            qual: DEFAULT_QUAL,
            etype: DEFAULT_ETYPE,
            pscrn: DEFAULT_PSCRN,
        }
    }
}

/// Arguments for `aa/nnedi3`.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct Nnedi3Args {
    /// The predictor window size index, between 0 and 6.
    #[serde(default = "default_nsize")]
    pub(crate) nsize: u32,
    /// The predictor neuron count index, between 0 and 4.
    #[serde(default = "default_nns")]
    pub(crate) nns: u32,
    /// The number of predictor networks averaged, between 1 and 2.
    #[serde(default = "default_qual")]
    pub(crate) qual: u32,
    /// The weight set index, between 0 and 1.
    #[serde(default = "default_etype")]
    pub(crate) etype: u32,
    /// The prescreener mode, between 0 and 4.
    #[serde(default = "default_pscrn")]
    pub(crate) pscrn: u32,
    /// The planes to anti-alias, the first plane when not given.
    #[serde(default)]
    pub(crate) planes: Option<Vec<ChannelName>>,
    /// The axes to anti-alias along, both when not given.
    #[serde(default)]
    pub(crate) direction: Direction,
}

impl Nnedi3Args {
    /// The settings of these arguments, without `planes` or `direction`.
    pub(crate) fn tuning(&self) -> Nnedi3Tuning {
        Nnedi3Tuning {
            nsize: self.nsize,
            nns: self.nns,
            qual: self.qual,
            etype: self.etype,
            pscrn: self.pscrn,
        }
    }
}

fn too_large(stage: &str, channel: Channel, width: u32, height: u32) -> StageError {
    let message =
        format!("{stage} needs plane {channel} small enough to index in 32 bits, got {width}x{height}");

    StageError::msg(message)
}

/// Checks `tuning` for `stage` and converts it into device arguments.
pub(crate) fn checked_nnedi3_tuning(
    stage: &str,
    tuning: &Nnedi3Tuning,
) -> Result<Nnedi3Arguments, StageError> {
    between_u32(stage, "nsize", tuning.nsize, 0, MAX_NSIZE)?;
    between_u32(stage, "nns", tuning.nns, 0, MAX_NNS)?;
    between_u32(stage, "qual", tuning.qual, MIN_QUAL, MAX_QUAL)?;
    between_u32(stage, "etype", tuning.etype, 0, MAX_ETYPE)?;
    between_u32(stage, "pscrn", tuning.pscrn, 0, MAX_PSCRN)?;

    Ok(Nnedi3Arguments {
        nsize: tuning.nsize,
        nns: tuning.nns,
        qual: tuning.qual,
        etype: tuning.etype,
        pscrn: tuning.pscrn,
    })
}

/// Finds the NNEDI3 weight file in `store`, naming `stage` if it is missing.
pub(crate) fn locate_nnedi3(stage: &str, store: &Store) -> Result<Located, StageError> {
    let found = store.find(NNEDI3_PACK, NNEDI3_WEIGHTS_FILE);

    match found {
        Ok(located) => Ok(located),
        Err(missing) => {
            let message = format!("{stage} cannot find NNEDI3 weights. {missing}");
            Err(StageError::msg(message))
        },
    }
}

/// Reads, prepares, and uploads NNEDI3 weights for `arguments` at `bits` per sample.
pub(crate) fn load_nnedi3_weights(
    stage: &str,
    client: &GpuClient,
    store: &Store,
    arguments: &Nnedi3Arguments,
    bits: u32,
) -> Result<Nnedi3Weights, StageError> {
    let located = locate_nnedi3(stage, store)?;
    let bytes = match located.read() {
        Ok(bytes) => bytes,
        Err(error) => {
            let message = format!("{stage} could not read {NNEDI3_WEIGHTS_FILE}. {error}");
            return Err(StageError::msg(message));
        },
    };

    let prepared = match PreparedNnedi3Weights::parse_and_prepare(&bytes, arguments, bits) {
        Ok(prepared) => prepared,
        Err(error) => {
            let message = format!("{stage} could not parse {NNEDI3_WEIGHTS_FILE}. {error}");
            return Err(StageError::msg(message));
        },
    };

    Nnedi3Weights::upload(client, &prepared).map_err(|error| gpu_error(stage, error))
}

/// Refuses a `width` by `height` plane whose sample count exceeds `u32::MAX`.
pub(crate) fn checked_nnedi3_size(
    stage: &str,
    channel: Channel,
    width: u32,
    height: u32,
) -> Result<(), StageError> {
    let samples = u64::from(width) * u64::from(height);
    if samples > u64::from(u32::MAX) {
        return Err(too_large(stage, channel, width, height));
    }

    Ok(())
}

/// Whether each plane of `input` is anti-aliased, once `args` are checked against it.
fn checked_planes(args: &Nnedi3Args, input: &FrameFormat) -> Result<Vec<bool>, StageError> {
    let requested = args.planes.as_deref();
    let selected = selected_planes(STAGE, requested, input.layout, PlaneDefault::First)?;
    checked_dimensions(STAGE, input, &selected, args.direction)?;

    let channels = input.channels();
    let chosen = channels
        .iter()
        .zip(&selected)
        .filter(|(_, is_selected)| **is_selected);
    for (channel, _) in chosen {
        let Some((width, height)) = input.channel_dimensions(*channel) else {
            return Err(missing_plane(STAGE, *channel));
        };

        checked_nnedi3_size(STAGE, *channel, width, height)?;
    }

    Ok(selected)
}

/// Checked planning output for `aa/nnedi3`.
#[derive(Debug)]
pub(crate) struct Nnedi3Plan {
    pub(crate) input: FrameFormat,
    pub(crate) mask: Option<StreamFormat>,
    pub(crate) arguments: Nnedi3Arguments,
    pub(crate) selected: Vec<bool>,
}

/// Validates inputs, arguments, dimensions, mask, and weight availability against `store`.
pub(crate) fn planned(
    args: &Nnedi3Args,
    chosen: &[Option<StreamFormat>],
    store: &Store,
) -> Result<Nnedi3Plan, StageError> {
    let input = checked_input(STAGE, chosen)?;
    let mask = chosen.get(MASK).copied().flatten();
    let tuning = args.tuning();
    let arguments = checked_nnedi3_tuning(STAGE, &tuning)?;
    let selected = checked_planes(args, &input)?;
    checked_mask(STAGE, &input, mask)?;
    locate_nnedi3(STAGE, store)?;

    Ok(Nnedi3Plan {
        input,
        mask,
        arguments,
        selected,
    })
}

/// Anti-aliases by rebuilding each field with an edge-directed neural network, the way NNEDI3 does.
pub(crate) struct Nnedi3;

impl StageDefinition for Nnedi3 {
    type Args = Nnedi3Args;

    fn package() -> &'static str {
        "aa"
    }

    fn identifier() -> &'static str {
        "nnedi3"
    }

    fn description() -> &'static str {
        "Smooths jagged edges by rebuilding rows with an edge-directed neural network, as NNEDI3 does."
    }

    fn parallelism(_args: &Self::Args) -> Parallelism {
        Parallelism::Frame
    }

    fn inputs() -> &'static InputSignature {
        MASKED_INPUTS
    }
}

impl FilterDefinition for Nnedi3 {
    type Side = DeviceSide;

    fn accepts_input(
        _capabilities: &Capabilities,
        _args: &Self::Args,
        index: usize,
        offered: StreamFormat,
        _inputs: &[Offered],
    ) -> Result<FormatSet, StageError> {
        accepts_masked_input(STAGE, index, offered)
    }

    fn produces(
        _capabilities: &Capabilities,
        args: &Self::Args,
        chosen: &[Option<StreamFormat>],
    ) -> Result<OutputFormats, StageError> {
        let store = Store::from_environment();
        let plan = planned(args, chosen, &store)?;

        let format = StreamFormat::Frames(plan.input);
        let output = masked_output(plan.input.sample, plan.mask);

        Ok(OutputFormats {
            template: StreamTemplate::from_format(&format),
            samples: FormatSet::of([output]),
        })
    }

    fn build(
        context: &BuildContext,
        args: Self::Args,
        _inputs: BoundInputs,
        formats: &ResolvedFormats,
    ) -> Result<Box<dyn Filter>, StageError> {
        let store = Store::from_environment();
        let plan = planned(&args, formats.inputs(), &store)?;

        let bits = bits_of(plan.input.sample);
        let client = context.client();
        let weights = load_nnedi3_weights(STAGE, client, &store, &plan.arguments, bits)?;

        let output = masked_output(plan.input.sample, plan.mask);
        let codes = CodeValues::new(&plan.input, output).whole_codes();
        let planewise = Planewise {
            stage: STAGE,
            format: plan.input,
            selected: plan.selected,
            codes,
        };
        let antialiaser = Antialiaser {
            client: client.clone(),
            planewise,
            direction: args.direction,
            weights,
        };

        Ok(Box::new(antialiaser))
    }
}

/// One single-parity NNEDI3 field pass clamped to the format's peak code value.
#[expect(dead_code, reason = "used by field-doubled supersampling callers")]
pub(crate) struct Nnedi3FieldPass<'a> {
    pub(crate) client: &'a GpuClient,
    pub(crate) weights: &'a Nnedi3Weights,
}

impl FieldPass for Nnedi3FieldPass<'_> {
    fn run(
        &self,
        context: &FrameContext,
        input: DevicePlane<'_>,
        output: DevicePlane<'_>,
        offset: u32,
    ) -> Result<(), GpuError> {
        let buffers = Nnedi3ScratchBuffers::new(context, input.width(), input.height(), false);
        let scratch = buffers.scratch();

        nnedi3_field(
            self.client,
            input,
            output,
            scratch,
            offset,
            self.weights,
            Nnedi3Clamp::Peak,
        )
    }
}

/// Scratch buffers for one NNEDI3 pass, returned to the pool when dropped.
struct Nnedi3ScratchBuffers {
    rebuilt: PlaneBuffer,
    queue: PlaneBuffer,
    counter: PlaneBuffer,
}

impl Nnedi3ScratchBuffers {
    fn new(context: &FrameContext, width: u32, height: u32, both_parities: bool) -> Self {
        let sizes = nnedi3_scratch(width, height, both_parities);

        Self {
            rebuilt: context.scratch(sizes.rebuilt),
            queue: context.scratch(sizes.queue),
            counter: context.scratch(sizes.counter),
        }
    }

    fn scratch(&self) -> Nnedi3Scratch<'_> {
        Nnedi3Scratch {
            rebuilt: self.rebuilt.gpu_buffer(),
            queue: self.queue.gpu_buffer(),
            counter: self.counter.gpu_buffer(),
        }
    }
}

fn run_nnedi3_vertical(
    client: &GpuClient,
    context: &FrameContext,
    weights: &Nnedi3Weights,
    input: DevicePlane<'_>,
    output: DevicePlane<'_>,
) -> Result<(), GpuError> {
    let buffers = Nnedi3ScratchBuffers::new(context, input.width(), input.height(), true);
    let scratch = buffers.scratch();

    nnedi3_fields(client, input, output, scratch, weights)
}

fn run_nnedi3_horizontal(
    client: &GpuClient,
    context: &FrameContext,
    weights: &Nnedi3Weights,
    input: DevicePlane<'_>,
    output: DevicePlane<'_>,
) -> Result<(), GpuError> {
    let width = input.width();
    let height = input.height();
    let transposed = Scratch::new::<f32>(context, height, width);
    let filtered = Scratch::new::<f32>(context, height, width);
    let transposed_plane = transposed.plane();
    let filtered_plane = filtered.plane();

    transpose(client, input, transposed_plane)?;
    run_nnedi3_vertical(client, context, weights, transposed_plane, filtered_plane)?;
    transpose(client, filtered_plane, output)
}

fn run_nnedi3_direction(
    client: &GpuClient,
    context: &FrameContext,
    weights: &Nnedi3Weights,
    input: DevicePlane<'_>,
    output: DevicePlane<'_>,
    direction: Direction,
) -> Result<(), GpuError> {
    match direction {
        Direction::Vertical => run_nnedi3_vertical(client, context, weights, input, output),
        Direction::Horizontal => run_nnedi3_horizontal(client, context, weights, input, output),
        Direction::Both => {
            let vertical_result = Scratch::new::<f32>(context, input.width(), input.height());
            let vertical_plane = vertical_result.plane();

            run_nnedi3_vertical(client, context, weights, input, vertical_plane)?;
            run_nnedi3_horizontal(client, context, weights, vertical_plane, output)
        },
    }
}

/// Runs `aa/nnedi3` on every selected plane of a frame.
struct Antialiaser {
    client: GpuClient,
    planewise: Planewise,
    direction: Direction,
    weights: Nnedi3Weights,
}

impl PlaneFilter for Antialiaser {
    fn filter(
        &self,
        context: &FrameContext,
        _plane_index: usize,
        input: DevicePlane<'_>,
        output: DevicePlane<'_>,
    ) -> Result<(), StageError> {
        run_nnedi3_direction(
            &self.client,
            context,
            &self.weights,
            input,
            output,
            self.direction,
        )
        .map_err(|error| gpu_error(STAGE, error))
    }
}

impl StageInstance for Antialiaser {}

impl Filter for Antialiaser {
    fn process(&mut self, context: &mut FrameContext, mut inputs: Inputs) -> Result<Vec<Frame>, StageError> {
        let Some(input) = inputs.take_frame(INPUT) else {
            return Err(missing_input(STAGE));
        };

        let mask = inputs.take_mask(MASK);
        let masked = MaskedFilter {
            client: &self.client,
            stage: STAGE,
            format: &self.planewise.format,
            mask: mask.as_ref(),
            codes: self.planewise.codes,
            inner: &*self,
        };

        let output = self.planewise.run(&self.client, context, input, &masked)?;

        Ok(vec![output])
    }
}
