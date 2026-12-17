use std::collections::VecDeque;

use av_denoise_core::avds::PlanesMeasured;
use av_denoise_core::tune::{TuneReport, TuningFrame, is_tuned};
use av_denoise_core::{DevicePlane, Engine, EngineSpec, Nl4dOptions, TuningConfig, build_engine};
use av_toolbox_core::{Artefact, Filter, Inputs, StageError, StageInstance, WantedArtefacts};
use av_toolbox_cubek::depth::{Element, Source};
use av_toolbox_cubek::values::{FloatCodes, codes_to_float};
use av_toolbox_cubek::words::copy_plane;
use av_toolbox_gpu::{
    BuildContext,
    Channel,
    Frame,
    FrameContext,
    FrameError,
    FrameFormat,
    FrameLayout,
    FrameMeta,
    GpuBuffer,
    GpuClient,
    Plane,
    PlaneBuffer,
    Retune,
    SampleFormat,
    Tuning,
};

use super::args::{AvdArgs, engine_spec};
use super::grain::{GRAIN_DATA, GrainLog, GrainMeta};
use super::planes::{PlaneGroups, needs_padding, normalises, plane_groups, stage_geometry};
use super::tuning::{guarded_tuning, needs_tuning_pass, resolve_tuning, tune_once, tuning_prefix};
use crate::bits::bits_of;
use crate::codes::sample_range;
use crate::dispatch::gpu_error;
use crate::masked::INPUT;

fn refused(stage: &str, error: av_denoise_core::Error) -> StageError {
    let message = format!("{stage} failed in av-denoise: {error}");

    StageError::msg(message)
}

fn unbuildable(stage: &str, error: av_denoise_core::Error) -> StageError {
    let message = format!("{stage} could not build its engine: {error}");

    StageError::msg(message)
}

fn no_engine(stage: &str) -> StageError {
    let message = format!("{stage} has no engine after failing to rebuild it");

    StageError::msg(message)
}

fn missing_frame(stage: &str) -> StageError {
    let message = format!("{stage} expected a frame on its input");

    StageError::msg(message)
}

fn missing_channel(stage: &str, channel: Channel) -> StageError {
    let message = format!("{stage} was handed a frame missing {channel}");

    StageError::msg(message)
}

fn nothing_held(stage: &str) -> StageError {
    let message = format!("{stage} had a frame ready with no input frame held for it");

    StageError::msg(message)
}

fn left_over(stage: &str, frames: usize) -> StageError {
    let message = format!("{stage} ended its stream still holding {frames} frames");

    StageError::msg(message)
}

fn no_luma(stage: &str) -> StageError {
    let message = format!("{stage} measures grain on luma, and its planes leave luma out");

    StageError::msg(message)
}

fn no_frame_rate(stage: &str) -> StageError {
    let message = format!("{stage} needs the stream's frame rate to time grain data");

    StageError::msg(message)
}

fn no_grain_export(stage: &str) -> StageError {
    let message = format!("{stage} has no engine that measures grain");

    StageError::msg(message)
}

/// Why a frame could not be copied for a tuning pass, which skips the pass.
fn skip_reason(error: impl std::fmt::Display) -> String {
    format!("a frame could not be copied for tuning: {error}")
}

fn bad_frame(stage: &str, error: FrameError) -> StageError {
    let message = format!("{stage} built a bad frame: {error}");

    StageError::msg(message)
}

/// The element a padded copy moves, which only integer planes ever need.
fn element_of(sample: SampleFormat) -> Element {
    match sample {
        SampleFormat::U8 => Element::U8,
        _ => Element::U16,
    }
}

/// How integer samples of `sample` are read by a conversion kernel.
fn source_of(sample: SampleFormat) -> Source {
    match sample {
        SampleFormat::U8 => Source::U8,
        SampleFormat::U16 { .. } => Source::U16,
        SampleFormat::F32 => Source::F32,
    }
}

/// Whether `spec` denoises luma.
fn denoises_luma(spec: &EngineSpec) -> bool {
    match spec {
        EngineSpec::Nlmeans { luma, .. } => luma.is_some(),
        EngineSpec::Nl4d { luma, .. } => luma.is_some(),
    }
}

fn bit_depth_of(sample: SampleFormat) -> Option<u32> {
    match sample {
        SampleFormat::U8 => Some(8),
        SampleFormat::U16 { depth } => Some(u32::from(depth.bits())),
        SampleFormat::F32 => None,
    }
}

/// `spec` with its denoised plane groups measuring grain, which only nl4d can.
fn grain_exporting(stage: &str, spec: EngineSpec) -> Result<EngineSpec, StageError> {
    let EngineSpec::Nl4d {
        luma: Some(options),
        chroma,
        geometry,
    } = spec
    else {
        return Err(no_grain_export(stage));
    };

    let luma = Nl4dOptions {
        grain_data: true,
        ..options
    };
    let chroma = chroma.map(|chroma_options| Nl4dOptions {
        grain_data: true,
        ..chroma_options
    });

    Ok(EngineSpec::Nl4d {
        luma: Some(luma),
        chroma,
        geometry,
    })
}

/// The offset between unsigned `0..=1` chroma and av-denoise's centred `-0.5..=0.5` F32 chroma.
const CHROMA_CENTRE: f32 = 0.5;

/// Emitted frames between incremental GPU grain chunk drains.
const GRAIN_DRAIN_INTERVAL: usize = 240;

/// How one plane reaches the engine.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum Ingress {
    /// The frame's own plane is bound.
    Direct,
    /// The plane falls short of whole words, so it goes through scratch rounded up to them.
    Padded,
    /// Integer codes go through F32 scratch as `code / max` for luma and `code / max - 0.5` for chroma.
    ///
    /// nl4d then measures colour on an 8-bit scale, so U16 neutral chroma reads about 127.6 rather than 128.
    Normalised,
}

/// How one plane comes back from the engine.
#[derive(Debug, Copy, Clone, PartialEq)]
enum Egress {
    /// The engine writes the output plane itself.
    Direct,
    /// The output plane falls short of whole words, so the engine writes into word-rounded scratch first.
    Padded,
    /// The engine writes integer input as `code / max` (shifted by `-0.5` for chroma), which these codes map
    /// onto full range samples.
    Rescaled { codes: FloatCodes, chroma: bool },
    /// A float plane the engine passes through goes to throwaway scratch, and the input plane is kept.
    Held,
}

/// One plane of the frame on its way through the engine.
#[derive(Debug, Copy, Clone, PartialEq)]
struct PlanePath {
    width: u32,
    height: u32,
    chroma: bool,
    ingress: Ingress,
    egress: Egress,
}

impl PlanePath {
    /// The path of the plane at `plane_index` of `input`.
    fn new(
        stage: &str,
        input: &FrameFormat,
        output: &FrameFormat,
        groups: PlaneGroups,
        plane_index: usize,
    ) -> Result<Self, StageError> {
        let channel = input.channels()[plane_index];
        let Some((width, height)) = input.channel_dimensions(channel) else {
            return Err(missing_channel(stage, channel));
        };

        let chroma = matches!(channel, Channel::U | Channel::V);
        let denoised = if chroma { groups.chroma } else { groups.luma };
        let input_float = input.sample == SampleFormat::F32;

        let ingress = if normalises(input, output.sample, groups) {
            Ingress::Normalised
        } else if needs_padding(input.sample, width, height) {
            Ingress::Padded
        } else {
            Ingress::Direct
        };

        let egress = if output.sample == SampleFormat::F32 {
            if !input_float {
                let bits = bits_of(input.sample);
                let range = sample_range(input.colour.range);
                let codes = FloatCodes::new(bits, range, chroma);
                Egress::Rescaled { codes, chroma }
            } else if !denoised {
                Egress::Held
            } else {
                Egress::Direct
            }
        } else if needs_padding(output.sample, width, height) {
            Egress::Padded
        } else {
            Egress::Direct
        };

        Ok(Self {
            width,
            height,
            chroma,
            ingress,
            egress,
        })
    }

    fn samples(&self) -> usize {
        self.width as usize * self.height as usize
    }

    /// Bytes of one padded plane, rounded up to whole words.
    fn padded_bytes(&self, sample: SampleFormat) -> usize {
        let bytes = self.samples() * sample.bytes();

        bytes.next_multiple_of(4)
    }
}

/// The scratch buffer when a plane was staged, otherwise the plane's own.
fn bound_buffer<'a>(plane: &'a Plane, staged: &'a Option<PlaneBuffer>) -> &'a GpuBuffer {
    match staged {
        Some(scratch) => scratch.gpu_buffer(),
        None => plane.gpu_buffer(),
    }
}

/// Every plane of a frame as av-denoise takes them, luma first.
fn device_planes<'a>(buffers: &[&'a GpuBuffer], paths: &[PlanePath]) -> Vec<DevicePlane<'a>> {
    buffers
        .iter()
        .zip(paths)
        .map(|(buffer, path)| DevicePlane::new(buffer, path.width, path.height))
        .collect()
}

/// Runs one av-denoise engine over a stream, taking and writing every plane of each frame.
pub(crate) struct AvdFilter {
    stage: &'static str,
    client: GpuClient,
    mode: Tuning,
    retune: Retune,
    tuning: TuningConfig,
    format: FrameFormat,
    /// The input's format with F32 samples, which every output frame has.
    output: FrameFormat,
    /// The engine, missing only after a rebuild failed.
    engine: Option<Box<dyn Engine>>,
    /// What the engine was built from, kept to rebuild it.
    spec: EngineSpec,
    /// How each plane of the frame travels through the engine, luma first.
    paths: Vec<PlanePath>,
    /// Input frames waiting for their output, oldest first.
    held: VecDeque<Frame>,
    /// What the engine measured, when grain data is wanted.
    grain: Option<GrainLog>,
    /// Emitted frames since the last grain chunk drain.
    grain_frames_since_drain: usize,
    /// How many frames to hold for a tuning pass before the engine sees any, while one is due.
    tuning_prefix: Option<usize>,
}

impl AvdFilter {
    pub(crate) fn new<A: AvdArgs>(
        context: &BuildContext,
        args: &A,
        input: FrameFormat,
        output: FrameFormat,
    ) -> Result<Self, StageError> {
        let groups = plane_groups(A::STAGE, args.planes(), &input)?;
        let geometry = stage_geometry(&input, output.sample, groups);
        let spec = engine_spec(args, groups, geometry)?;

        let plane_count = input.channels().len();
        let mut paths = Vec::with_capacity(plane_count);
        for plane_index in 0..plane_count {
            let path = PlanePath::new(A::STAGE, &input, &output, groups, plane_index)?;
            paths.push(path);
        }

        let client = context.client();
        let mode = context.tuning();
        let retune = context.retune();
        let tuning = resolve_tuning(A::STAGE, client, spec, mode, retune);
        let built = build_engine(client, spec, &tuning);
        let engine = built.map_err(|error| unbuildable(A::STAGE, error))?;

        let mut filter = Self {
            stage: A::STAGE,
            client: client.clone(),
            mode,
            retune,
            tuning,
            format: input,
            output,
            engine: Some(engine),
            spec,
            paths,
            held: VecDeque::new(),
            grain: None,
            grain_frames_since_drain: 0,
            tuning_prefix: None,
        };
        filter.tuning_prefix = filter.planned_prefix();

        Ok(filter)
    }

    /// How many frames a tuning pass on the spec wants, when the spec is untuned or retuned.
    fn planned_prefix(&self) -> Option<usize> {
        let specs = [self.spec];
        let tuned = || is_tuned(&self.client, &specs, &self.tuning);
        let needed = needs_tuning_pass(self.mode, self.retune, tuned);

        needed.then(|| tuning_prefix(self.spec))
    }

    fn engine(&mut self) -> Result<&mut Box<dyn Engine>, StageError> {
        let stage = self.stage;

        self.engine.as_mut().ok_or_else(|| no_engine(stage))
    }

    /// Rebuilds the engine to measure grain, and starts keeping what it measures.
    fn export_grain(&mut self) -> Result<(), StageError> {
        if !denoises_luma(&self.spec) {
            return Err(no_luma(self.stage));
        }

        let Some(rate) = self.format.frame_rate else {
            return Err(no_frame_rate(self.stage));
        };

        let spec = grain_exporting(self.stage, self.spec)?;
        let EngineSpec::Nl4d { chroma, geometry, .. } = spec else {
            return Err(no_grain_export(self.stage));
        };

        // The original engine is dropped before the exporting one is built, so only one holds the GPU.
        drop(self.engine.take());

        self.tuning = resolve_tuning(self.stage, &self.client, spec, self.mode, self.retune);
        let built = build_engine(&self.client, spec, &self.tuning);
        let engine = built.map_err(|error| unbuildable(self.stage, error))?;
        self.engine = Some(engine);
        self.spec = spec;
        self.tuning_prefix = self.planned_prefix();

        let numerator = u64::from(rate.numerator());
        let denominator = u64::from(rate.denominator());
        let planes_measured = if chroma.is_some() {
            PlanesMeasured::LumaChroma
        } else {
            PlanesMeasured::Luma
        };
        let meta = GrainMeta {
            frame_rate: (numerator, denominator),
            width: geometry.width,
            height: geometry.height,
            bit_depth: bit_depth_of(self.format.sample),
            subsampling: geometry.chroma,
            chroma_siting: geometry.chroma_siting,
            planes_measured,
        };
        self.grain = Some(GrainLog::new(meta));

        Ok(())
    }

    /// Keeps the grain the engine measured since the last drain.
    fn keep_grain(&mut self) -> Result<(), StageError> {
        if self.grain.is_none() {
            return Ok(());
        }

        let stage = self.stage;
        let drained = self.engine()?.drain_grain_chunks();
        let chunks = drained.map_err(|error| refused(stage, error))?;

        if let Some(grain) = self.grain.as_mut() {
            grain.keep(chunks)?;
        }

        Ok(())
    }

    fn plane_of<'a>(&self, frame: &'a Frame, index: usize) -> Result<&'a Plane, StageError> {
        let channel = self.format.channels()[index];

        frame
            .plane(channel)
            .ok_or_else(|| missing_channel(self.stage, channel))
    }

    /// Copies `plane` into word-rounded scratch, zeroing the tail.
    fn padded_copy(
        &self,
        context: &FrameContext,
        path: &PlanePath,
        plane: &Plane,
    ) -> Result<PlaneBuffer, StageError> {
        let bytes = path.padded_bytes(self.format.sample);
        let scratch = context.scratch(bytes);
        let padded_samples = (bytes / self.format.sample.bytes()) as u32;
        let element = element_of(self.format.sample);
        let (width, height) = plane.dimensions();

        let source = av_toolbox_cubek::DevicePlane::new(plane.as_range(), width * height, 1);
        let target = av_toolbox_cubek::DevicePlane::new(scratch.as_range(), padded_samples, 1);

        copy_plane(&self.client, source, target, element).map_err(|error| gpu_error(self.stage, error))?;

        Ok(scratch)
    }

    /// Copies integer `plane` into F32 scratch as `code / max` for luma and `code / max - 0.5` for chroma.
    fn normalised_copy(
        &self,
        context: &FrameContext,
        path: &PlanePath,
        plane: &Plane,
    ) -> Result<PlaneBuffer, StageError> {
        let samples = path.samples();
        let scratch = context.scratch(samples * SampleFormat::F32.bytes());
        let bits = bits_of(self.format.sample);
        let peak = ((1u32 << bits) - 1) as f32;
        let offset = if path.chroma { CHROMA_CENTRE * peak } else { 0.0 };
        let codes = FloatCodes {
            offset,
            scale: peak,
            peak,
        };
        let source = source_of(self.format.sample);

        let source_plane = av_toolbox_cubek::DevicePlane::new(plane.as_range(), samples as u32, 1);
        let target_plane = av_toolbox_cubek::DevicePlane::new(scratch.as_range(), samples as u32, 1);

        codes_to_float(&self.client, source_plane, target_plane, source, codes)
            .map_err(|error| gpu_error(self.stage, error))?;

        Ok(scratch)
    }

    /// The scratch `plane` is staged through on its way into the engine, if it needs any.
    fn staged_input(
        &self,
        context: &FrameContext,
        path: &PlanePath,
        plane: &Plane,
    ) -> Result<Option<PlaneBuffer>, StageError> {
        match path.ingress {
            Ingress::Direct => {
                if plane.offset() == 0 {
                    return Ok(None);
                }

                let range = plane.as_range();
                let scratch = context.scratch(range.bytes as usize);
                let target = scratch.as_range();
                self.client
                    .copy_range(range, target)
                    .map_err(|error| gpu_error(self.stage, error))?;
                Ok(Some(scratch))
            },
            Ingress::Padded => Ok(Some(self.padded_copy(context, path, plane)?)),
            Ingress::Normalised => Ok(Some(self.normalised_copy(context, path, plane)?)),
        }
    }

    /// Empty scratch for the engine to write a plane into before it is restored, if it needs any.
    fn staged_output(
        context: &FrameContext,
        path: &PlanePath,
        output_sample: SampleFormat,
    ) -> Option<PlaneBuffer> {
        let bytes = match path.egress {
            Egress::Direct => return None,
            Egress::Padded => path.padded_bytes(output_sample),
            Egress::Rescaled { .. } | Egress::Held => path.samples() * SampleFormat::F32.bytes(),
        };

        Some(context.scratch(bytes))
    }

    /// Every plane of `frame`, luma first, with the scratch it is staged through on its way into the engine.
    fn staged_planes<'a>(
        &self,
        context: &FrameContext,
        frame: &'a Frame,
    ) -> Result<Vec<(&'a Plane, Option<PlaneBuffer>)>, StageError> {
        let mut staged = Vec::with_capacity(self.paths.len());
        for (plane_index, path) in self.paths.iter().enumerate() {
            let plane = self.plane_of(frame, plane_index)?;
            let scratch = self.staged_input(context, path, plane)?;
            staged.push((plane, scratch));
        }

        Ok(staged)
    }

    /// Pushes every plane of `frame` into the engine and returns how many frames are ready.
    fn push(&mut self, context: &FrameContext, frame: &Frame) -> Result<usize, StageError> {
        let staged = self.staged_planes(context, frame)?;
        let buffers: Vec<&GpuBuffer> = staged
            .iter()
            .map(|(plane, scratch)| bound_buffer(plane, scratch))
            .collect();
        let planes = device_planes(&buffers, &self.paths);

        let stage = self.stage;
        let pushed = self.engine()?.push(&planes);

        pushed.map_err(|error| refused(stage, error))
    }

    /// A device copy of `frame` as the engine reads it, for a tuning pass.
    fn tuning_frame(&self, context: &FrameContext, frame: &Frame) -> Result<TuningFrame, String> {
        let staged = self.staged_planes(context, frame).map_err(skip_reason)?;
        let buffers: Vec<&GpuBuffer> = staged
            .iter()
            .map(|(plane, scratch)| bound_buffer(plane, scratch))
            .collect();
        let planes = device_planes(&buffers, &self.paths);

        let specs = [self.spec];
        let copied = TuningFrame::copy_from(&self.client, &specs, &[&planes]);

        copied.map_err(skip_reason)
    }

    /// Copies every held frame and tunes on them, skipping the pass when a frame cannot be copied.
    fn copy_and_tune(&self, context: &FrameContext) -> TuneReport {
        let mut tuning_frames = Vec::with_capacity(self.held.len());
        for frame in &self.held {
            let copied = self.tuning_frame(context, frame);

            match copied {
                Ok(tuning_frame) => tuning_frames.push(tuning_frame),
                Err(reason) => return TuneReport::skipped(reason),
            }
        }

        tune_once(&self.client, self.spec, &tuning_frames, &self.tuning, self.retune)
    }

    /// Tunes on the held frames, then builds the engine and runs every held frame through it in order.
    fn tune_and_replay(&mut self, context: &FrameContext) -> Result<Vec<Frame>, StageError> {
        self.tuning_prefix = None;

        // The tuning pass builds engines of its own, so this one is dropped to leave the GPU to them.
        drop(self.engine.take());

        guarded_tuning(self.stage, || self.copy_and_tune(context));

        let built = build_engine(&self.client, self.spec, &self.tuning);
        let engine = built.map_err(|error| unbuildable(self.stage, error))?;
        self.engine = Some(engine);

        let prefix: Vec<Frame> = self.held.drain(..).collect();
        let mut outputs = Vec::with_capacity(prefix.len());
        for frame in prefix {
            let emitted = self.advance(context, frame)?;
            outputs.extend(emitted);
        }

        Ok(outputs)
    }

    /// Holds `frame` for a tuning pass, running the pass once `wanted` frames are held.
    fn hold_for_tuning(
        &mut self,
        context: &FrameContext,
        frame: Frame,
        wanted: usize,
    ) -> Result<Vec<Frame>, StageError> {
        self.held.push_back(frame);

        if self.held.len() < wanted {
            return Ok(Vec::new());
        }

        self.tune_and_replay(context)
    }

    /// Pushes `frame` into the engine and emits every frame that is then ready.
    fn advance(&mut self, context: &FrameContext, frame: Frame) -> Result<Vec<Frame>, StageError> {
        let ready = self.push(context, &frame)?;
        self.held.push_back(frame);

        let frames = self.emit(context, ready)?;
        if self.grain.is_some() {
            self.grain_frames_since_drain += frames.len();
            if self.grain_frames_since_drain >= GRAIN_DRAIN_INTERVAL {
                self.grain_frames_since_drain = 0;
                self.keep_grain()?;
            }
        }

        Ok(frames)
    }

    /// A fresh F32 plane of `width` by `height`.
    fn fresh_plane(
        &self,
        context: &FrameContext,
        (width, height): (u32, u32),
        meta: &FrameMeta,
    ) -> Result<Plane, StageError> {
        let plane_format = FrameFormat {
            width,
            height,
            layout: FrameLayout::Grey,
            ..self.output
        };
        let target = context.alloc_frame(&plane_format, meta.clone());
        let plane = target
            .plane(Channel::Y)
            .ok_or_else(|| missing_channel(self.stage, Channel::Y))?;

        Ok(plane.clone())
    }

    /// The plane the engine's output of `plane_index` ends up in, which a held plane takes from `held` as it is.
    fn output_plane(
        &self,
        context: &FrameContext,
        held: &Frame,
        plane_index: usize,
        path: &PlanePath,
    ) -> Result<Plane, StageError> {
        if path.egress == Egress::Held {
            let plane = self.plane_of(held, plane_index)?;
            return Ok(plane.clone());
        }

        let meta = held.meta();

        self.fresh_plane(context, (path.width, path.height), meta)
    }

    /// Writes the engine's oldest ready frame into F32 planes, luma first.
    fn emit_planes(&mut self, context: &FrameContext, held: &Frame) -> Result<Vec<Plane>, StageError> {
        let mut outputs = Vec::with_capacity(self.paths.len());
        for (plane_index, path) in self.paths.iter().enumerate() {
            let plane = self.output_plane(context, held, plane_index, path)?;
            outputs.push(plane);
        }

        let mut staged = Vec::with_capacity(outputs.len());
        for path in &self.paths {
            let scratch = Self::staged_output(context, path, self.output.sample);
            staged.push(scratch);
        }

        let buffers: Vec<&GpuBuffer> = outputs
            .iter()
            .zip(&staged)
            .map(|(plane, scratch)| bound_buffer(plane, scratch))
            .collect();
        let planes = device_planes(&buffers, &self.paths);

        let stage = self.stage;
        let emitted = self.engine()?.emit_into(&planes);
        emitted.map_err(|error| refused(stage, error))?;

        for ((output, scratch), path) in outputs.iter().zip(&staged).zip(&self.paths) {
            let Some(scratch) = scratch else {
                continue;
            };

            self.restore(path.egress, scratch, output)?;
        }

        Ok(outputs)
    }

    /// Writes a staged scratch plane into its output plane.
    fn restore(&self, egress: Egress, scratch: &PlaneBuffer, output: &Plane) -> Result<(), StageError> {
        match egress {
            Egress::Direct | Egress::Held => Ok(()),
            Egress::Padded => self.unpadded_copy(scratch, output),
            Egress::Rescaled { codes, chroma } => self.rescaled(scratch, output, codes, chroma),
        }
    }

    /// Copies the valid samples of word-rounded integer `scratch` into `output`.
    fn unpadded_copy(&self, scratch: &PlaneBuffer, output: &Plane) -> Result<(), StageError> {
        let samples = output.samples() as u32;
        let element = element_of(self.output.sample);
        let source = av_toolbox_cubek::DevicePlane::new(scratch.as_range(), samples, 1);
        let target = av_toolbox_cubek::DevicePlane::new(output.as_range(), samples, 1);

        copy_plane(&self.client, source, target, element).map_err(|error| gpu_error(self.stage, error))
    }

    /// Maps the engine's F32 output in `scratch` onto full range samples in `output`.
    fn rescaled(
        &self,
        scratch: &PlaneBuffer,
        output: &Plane,
        codes: FloatCodes,
        chroma: bool,
    ) -> Result<(), StageError> {
        let samples = output.samples() as u32;
        let source = av_toolbox_cubek::DevicePlane::new(scratch.as_range(), samples, 1);
        let target = av_toolbox_cubek::DevicePlane::new(output.as_range(), samples, 1);

        let mut unit_codes = codes.per_unit();
        if chroma {
            unit_codes.offset -= CHROMA_CENTRE;
        }

        codes_to_float(&self.client, source, target, Source::F32, unit_codes)
            .map_err(|error| gpu_error(self.stage, error))
    }

    /// Builds the F32 output of the oldest held frame from the engine's planes.
    fn emit_one(&mut self, context: &FrameContext, held: Frame) -> Result<Frame, StageError> {
        let planes = self.emit_planes(context, &held)?;
        let meta = held.meta().clone();

        Frame::from_planes(self.output, planes, meta).map_err(|error| bad_frame(self.stage, error))
    }

    fn emit(&mut self, context: &FrameContext, ready: usize) -> Result<Vec<Frame>, StageError> {
        let mut frames = Vec::with_capacity(ready);

        for _ in 0..ready {
            let Some(held) = self.held.pop_front() else {
                return Err(nothing_held(self.stage));
            };

            let frame = self.emit_one(context, held)?;
            frames.push(frame);
        }

        Ok(frames)
    }
}

impl StageInstance for AvdFilter {
    fn start_of_stream(&mut self, _context: &mut FrameContext) -> Result<(), StageError> {
        self.engine()?.reset();
        self.held.clear();
        self.grain_frames_since_drain = 0;

        if let Some(grain) = self.grain.as_mut() {
            grain.restart()?;
        }

        Ok(())
    }

    fn wants_artefacts(&mut self, wanted: &WantedArtefacts) -> Result<(), StageError> {
        if !wanted.contains(GRAIN_DATA) {
            return Ok(());
        }

        self.export_grain()
    }

    fn take_artefacts(&mut self, _context: &mut FrameContext) -> Result<Vec<Artefact>, StageError> {
        let Some(grain) = self.grain.as_mut() else {
            return Ok(Vec::new());
        };

        let piece = grain.take_piece()?;

        Ok(vec![piece])
    }
}

impl Filter for AvdFilter {
    fn process(&mut self, context: &mut FrameContext, mut inputs: Inputs) -> Result<Vec<Frame>, StageError> {
        let Some(frame) = inputs.take_frame(INPUT) else {
            return Err(missing_frame(self.stage));
        };

        if let Some(grain) = self.grain.as_mut() {
            grain.saw(frame.meta().index);
        }

        if let Some(wanted) = self.tuning_prefix {
            return self.hold_for_tuning(context, frame, wanted);
        }

        self.advance(context, frame)
    }

    fn end_of_stream(&mut self, context: &mut FrameContext) -> Result<Vec<Frame>, StageError> {
        // A stream shorter than the tuning pass wants is tuned on every frame it had.
        let mut frames = Vec::new();
        if self.tuning_prefix.is_some() && !self.held.is_empty() {
            frames = self.tune_and_replay(context)?;
        }

        let stage = self.stage;
        let finished = self.engine()?.finish();
        let ready = finished.map_err(|error| refused(stage, error))?;

        let emitted = self.emit(context, ready)?;
        frames.extend(emitted);

        if !self.held.is_empty() {
            return Err(left_over(self.stage, self.held.len()));
        }

        self.keep_grain()?;
        if let Some(grain) = self.grain.as_mut() {
            grain.finish_scene()?;
        }

        Ok(frames)
    }
}
