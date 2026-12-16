use av_toolbox_core::{
    BoundInputs,
    Filter,
    FilterDefinition,
    InputParam,
    InputSignature,
    Inputs,
    Parallelism,
    StageDefinition,
    StageError,
    StageInstance,
    StreamType,
};
use av_toolbox_cubek::DevicePlane;
use av_toolbox_cubek::resize::{Kernel, Samples};
use av_toolbox_gpu::{
    BuildContext,
    Capabilities,
    Channel,
    DeviceSide,
    FormatSet,
    Frame,
    FrameContext,
    FrameFormat,
    FrameLayout,
    GpuClient,
    Offered,
    OutputFormats,
    Plane,
    ResolvedFormats,
    SampleFormat,
    StreamFormat,
    StreamTemplate,
};
use av_toolbox_models::{Located, Store};
use schemars::JsonSchema;
use serde::Deserialize;

pub(crate) use crate::artcnn::ModelName;
use crate::artcnn::Supersampler;
#[cfg(test)]
pub(crate) use crate::artcnn::frame_tile;
pub(crate) use crate::cnn::PrecisionName;
#[cfg(test)]
pub(crate) use crate::cnn::allocation_cap;
use crate::cnn::checked_precision;
use crate::codes::CodeValues;
use crate::dispatch::gpu_error;
use crate::resize::{Tables, Window, geometry, resize_plane, samples_between};
use crate::scratch::Scratch;

const STAGE: &str = "upscale/artcnn";

/// Catrom, the bicubic the chroma planes are resized with.
const CATROM: Kernel = Kernel::Bicubic { b: 0.0, c: 0.5 };

/// Arguments for `upscale/artcnn`.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct ArtcnnArgs {
    /// The network: `r8f64`, or the larger and slower `r16f96`.
    #[serde(default)]
    pub(crate) model: ModelName,

    /// The feature maps' precision: `f16`, or the slower and more exact `f32`.
    #[serde(default)]
    pub(crate) precision: PrecisionName,
}

fn upscalable_layout(layout: FrameLayout) -> bool {
    matches!(layout, FrameLayout::Grey | FrameLayout::Yuv { .. })
}

fn missing_input() -> StageError {
    let message = format!("{STAGE} needs its input bound");

    StageError::msg(message)
}

fn not_frames() -> StageError {
    let message = format!("{STAGE} upscales frames, not masks");

    StageError::msg(message)
}

fn unusable_layout(layout: FrameLayout) -> StageError {
    let message = format!("{STAGE} upscales grey or yuv frames, not {layout} frames");

    StageError::msg(message)
}

fn missing_frame() -> StageError {
    let message = format!("{STAGE} expected a frame in slot 0");

    StageError::msg(message)
}

fn missing_channel(channel: Channel) -> StageError {
    let message = format!("{STAGE} was handed a frame missing {channel}");

    StageError::msg(message)
}

/// Finds `name`'s weight file in `store`, or the copy built into the binary.
pub(crate) fn locate(store: &Store, name: ModelName) -> Result<Located, StageError> {
    crate::artcnn::locate(STAGE, store, name)
}

/// The input format, once it is known to be frames in a grey or YUV layout.
pub(crate) fn checked_input(chosen: &[Option<StreamFormat>]) -> Result<FrameFormat, StageError> {
    let Some(input) = chosen.first().copied().flatten() else {
        return Err(missing_input());
    };

    let Some(format) = input.as_frames() else {
        return Err(not_frames());
    };

    if !upscalable_layout(format.layout) {
        return Err(unusable_layout(format.layout));
    }

    Ok(*format)
}

/// The samples accepted from `offered`, refusing masks and layouts the stage cannot upscale.
fn accepted_samples(offered: StreamFormat) -> Result<FormatSet, StageError> {
    let Some(format) = offered.as_frames() else {
        return Err(not_frames());
    };

    if !upscalable_layout(format.layout) {
        return Err(unusable_layout(format.layout));
    }

    Ok(FormatSet::of([format.sample]))
}

pub(crate) fn doubled(input: &FrameFormat) -> FrameFormat {
    FrameFormat {
        width: input.width * 2,
        height: input.height * 2,
        ..*input
    }
}

/// The tables that double a YUV input's chroma, keeping its siting. Grey has none.
///
/// 4:4:4 chroma is sited like luma, so it takes the luma plane's shape.
fn chroma_tables(client: &GpuClient, input: &FrameFormat) -> Result<Option<Tables>, StageError> {
    let FrameLayout::Yuv { .. } = input.layout else {
        return Ok(None);
    };

    let window = Window {
        width: input.width * 2,
        height: input.height * 2,
        src_left: 0.0,
        src_top: 0.0,
        src_width: None,
        src_height: None,
    };
    let shapes = geometry(input, &window);
    let shape = shapes.chroma.unwrap_or(shapes.luma);
    let tables = Tables::new(client, &shape, &CATROM).map_err(|error| gpu_error(STAGE, error))?;

    Ok(Some(tables))
}

/// Doubles a clip's size, running its luma through the ArtCNN network and its chroma through Catrom.
///
/// It runs as a single instance, since one frame's kernels already fill the device, and holds up to about
/// 1 GiB of device scratch.
pub(crate) struct Artcnn;

impl StageDefinition for Artcnn {
    type Args = ArtcnnArgs;

    fn package() -> &'static str {
        "upscale"
    }

    fn identifier() -> &'static str {
        "artcnn"
    }

    fn description() -> &'static str {
        "Doubles a clip's size, upscaling brightness with the ArtCNN neural network.\n\n\
         It is trained for anime. Colour is resized with a plain bicubic filter, and the stage uses up to \
         about 1 GiB of GPU memory."
    }

    fn parallelism(_args: &Self::Args) -> Parallelism {
        Parallelism::Stream
    }

    fn inputs() -> &'static InputSignature {
        const SIGNATURE: &InputSignature =
            &InputSignature::new(&[InputParam::required("input").accepting(StreamType::Frames)]);
        SIGNATURE
    }
}

impl FilterDefinition for Artcnn {
    type Side = DeviceSide;

    fn accepts_input(
        _capabilities: &Capabilities,
        _args: &Self::Args,
        _index: usize,
        offered: StreamFormat,
        _inputs: &[Offered],
    ) -> Result<FormatSet, StageError> {
        accepted_samples(offered)
    }

    fn produces(
        capabilities: &Capabilities,
        args: &Self::Args,
        chosen: &[Option<StreamFormat>],
    ) -> Result<OutputFormats, StageError> {
        let input = checked_input(chosen)?;
        checked_precision(STAGE, capabilities, args.precision)?;

        let store = Store::from_environment();
        locate(&store, args.model)?;

        let output = doubled(&input);
        let format = StreamFormat::Frames(output);

        Ok(OutputFormats {
            template: StreamTemplate::from_format(&format),
            samples: FormatSet::of([SampleFormat::F32]),
        })
    }

    fn build(
        context: &BuildContext,
        args: Self::Args,
        _inputs: BoundInputs,
        formats: &ResolvedFormats,
    ) -> Result<Box<dyn Filter>, StageError> {
        let inputs = formats.inputs();
        let input = checked_input(inputs)?;
        let supersampler = Supersampler::load(
            STAGE,
            context,
            args.model,
            args.precision,
            input.width,
            input.height,
            false,
        )?;

        let client = context.client().clone();
        let chroma = chroma_tables(&client, &input)?;
        let codes = CodeValues::new(&input, SampleFormat::F32);
        let chroma_samples = samples_between(&input, SampleFormat::F32, true);
        let output = FrameFormat {
            sample: SampleFormat::F32,
            ..doubled(&input)
        };

        let upscaler = Upscaler {
            client,
            supersampler,
            output,
            chroma,
            codes,
            chroma_samples,
        };

        Ok(Box::new(upscaler))
    }
}

/// Runs `upscale/artcnn` on every frame, with the network and tables chosen at build.
struct Upscaler {
    client: GpuClient,
    supersampler: Supersampler,
    output: FrameFormat,
    chroma: Option<Tables>,
    codes: CodeValues,
    chroma_samples: Samples,
}

impl Upscaler {
    /// Widens `input` to code values, runs the network over them, and stores the doubled result into `output`
    /// unrounded.
    fn upscale_luma(&self, context: &FrameContext, input: &Plane, output: &Plane) -> Result<(), StageError> {
        let (width, height) = input.dimensions();
        let (doubled_width, doubled_height) = output.dimensions();

        let input_values = Scratch::new::<f32>(context, width, height);
        let output_values = Scratch::new::<f32>(context, doubled_width, doubled_height);
        let input_plane = input_values.plane();
        let output_plane = output_values.plane();

        let source_plane = DevicePlane::from_plane(input);
        let target_plane = DevicePlane::from_plane(output);

        let peak = self.codes.peak();

        self.codes
            .widen(&self.client, source_plane, input_plane, Channel::Y)
            .map_err(|error| gpu_error(STAGE, error))?;

        self.supersampler
            .run(&self.client, context, input_plane, peak, output_plane)?;

        self.codes
            .store(&self.client, output_plane, target_plane, Channel::Y)
            .map_err(|error| gpu_error(STAGE, error))?;

        Ok(())
    }
}

impl StageInstance for Upscaler {}

impl Filter for Upscaler {
    fn process(&mut self, context: &mut FrameContext, mut inputs: Inputs) -> Result<Vec<Frame>, StageError> {
        let Some(input) = inputs.take_frame(0) else {
            return Err(missing_frame());
        };

        let meta = input.meta().clone();
        let output = context.alloc_frame(&self.output, meta);

        let Some(input_luma) = input.plane(Channel::Y) else {
            return Err(missing_channel(Channel::Y));
        };

        let Some(output_luma) = output.plane(Channel::Y) else {
            return Err(missing_channel(Channel::Y));
        };

        self.upscale_luma(context, input_luma, output_luma)?;

        let Some(tables) = &self.chroma else {
            return Ok(vec![output]);
        };

        for channel in [Channel::U, Channel::V] {
            let Some(input_plane) = input.plane(channel) else {
                return Err(missing_channel(channel));
            };

            let Some(output_plane) = output.plane(channel) else {
                return Err(missing_channel(channel));
            };

            resize_plane(
                &self.client,
                context,
                input_plane,
                output_plane,
                tables,
                self.chroma_samples,
            )
            .map_err(|error| gpu_error(STAGE, error))?;
        }

        Ok(vec![output])
    }
}
