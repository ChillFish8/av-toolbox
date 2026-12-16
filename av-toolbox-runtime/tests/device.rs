// The engine driven through its real entry point against a real device. It is here because
// nothing else in the workspace calls `Engine::build`, and a surface nobody calls is a surface
// nobody has checked.
#![cfg(all(feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]

use std::sync::Mutex;

use av_toolbox_core::{
    BoundInputs,
    DeviceSide,
    Filter,
    FilterDefinition,
    InputParam,
    InputSignature,
    Inputs,
    Parallelism,
    PipelineRegistry,
    Sink,
    SinkDefinition,
    Source,
    SourceDefinition,
    StageDefinition,
    StageError,
    StageInstance,
    StageKind,
    StreamType,
};
use av_toolbox_gpu::{
    Backend,
    BuildContext,
    Capabilities,
    Channel,
    ColourInfo,
    FormatSet,
    Frame,
    FrameContext,
    FrameFormat,
    FrameLayout,
    FrameMeta,
    GpuClient,
    HostFrame,
    HostSide,
    Offered,
    OutputFormats,
    ResolvedFormats,
    SampleFormat,
    StreamFormat,
    StreamTemplate,
    Subsampling,
    test_device,
};
use av_toolbox_graph::{ArgSpans, InputRef, Span, Spanned, StageSpec, build, place_transfers, plan, solve};
use av_toolbox_runtime::{Engine, Settings};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;

/// How many frames the fixture source yields before ending the stream.
const FRAME_COUNT: u64 = 8;

/// How many workers the widened test asks its filter to run.
const WORKERS: usize = 4;

fn frame_format() -> FrameFormat {
    FrameFormat {
        width: 64,
        height: 64,
        layout: FrameLayout::Yuv {
            subsampling: Subsampling::Yuv420,
        },
        sample: SampleFormat::U8,
        colour: ColourInfo::default(),
        frame_rate: None,
        field_order: None,
    }
}

/// The arguments every fixture here takes, which is none. The registry still needs a type to
/// validate against.
#[derive(Debug, Deserialize, JsonSchema)]
struct NoArgs {}

struct FramesInstance {
    emitted: u64,
}

impl StageInstance for FramesInstance {}

impl Source for FramesInstance {
    fn next(&mut self, context: &mut FrameContext) -> Result<Option<Frame>, StageError> {
        if self.emitted >= FRAME_COUNT {
            return Ok(None);
        }

        let meta = FrameMeta::at(self.emitted);
        let frame = context.alloc_frame(&frame_format(), meta);
        self.emitted += 1;

        Ok(Some(frame))
    }
}

/// A source yielding a fixed number of frames, allocated from its own context.
struct Frames;

impl StageDefinition for Frames {
    type Args = NoArgs;

    fn package() -> &'static str {
        "device-test"
    }

    fn identifier() -> &'static str {
        "source"
    }

    fn description() -> &'static str {
        "A stage used by tests."
    }

    fn inputs() -> &'static InputSignature {
        const SIGNATURE: &InputSignature = &InputSignature::EMPTY;
        SIGNATURE
    }
}

impl SourceDefinition for Frames {
    type Side = DeviceSide;
    type Opened = ();

    fn open(_args: &Self::Args) -> Result<Self::Opened, StageError> {
        Ok(())
    }

    fn produces(_capabilities: &Capabilities, _opened: &Self::Opened) -> Result<OutputFormats, StageError> {
        let format = StreamFormat::Frames(frame_format());

        Ok(OutputFormats {
            template: StreamTemplate::from_format(&format),
            samples: FormatSet::of([format.sample()]),
        })
    }

    fn build(
        _context: &BuildContext,
        _opened: Self::Opened,
        _inputs: BoundInputs,
        _formats: &ResolvedFormats,
    ) -> Result<Box<dyn Source>, StageError> {
        Ok(Box::new(FramesInstance { emitted: 0 }))
    }
}

struct PassInstance;

impl StageInstance for PassInstance {}

impl Filter for PassInstance {
    fn process(&mut self, _context: &mut FrameContext, mut inputs: Inputs) -> Result<Vec<Frame>, StageError> {
        let frame = inputs
            .take_frame(0)
            .ok_or_else(|| StageError::msg("expected a frame in slot 0"))?;

        Ok(vec![frame])
    }
}

/// A filter returning its input unchanged, granular enough to be widened.
struct Pass;

impl StageDefinition for Pass {
    type Args = NoArgs;

    fn package() -> &'static str {
        "device-test"
    }

    fn identifier() -> &'static str {
        "filter"
    }

    fn description() -> &'static str {
        "A stage used by tests."
    }

    // Per frame, so a pipeline that asks for more than one worker can actually get it. A
    // stage left at the default, whole-stream granularity can never widen at all.
    fn parallelism(_args: &Self::Args) -> Parallelism {
        Parallelism::Frame
    }

    fn inputs() -> &'static InputSignature {
        const SIGNATURE: &InputSignature =
            &InputSignature::new(&[InputParam::required("source").accepting(StreamType::Frames)]);
        SIGNATURE
    }
}

impl FilterDefinition for Pass {
    type Side = DeviceSide;

    fn accepts_input(
        _capabilities: &Capabilities,
        _args: &Self::Args,
        _index: usize,
        offered: StreamFormat,
        _inputs: &[Offered],
    ) -> Result<FormatSet, StageError> {
        Ok(FormatSet::of([offered.sample()]))
    }

    fn produces(
        _capabilities: &Capabilities,
        _args: &Self::Args,
        chosen: &[Option<StreamFormat>],
    ) -> Result<OutputFormats, StageError> {
        let format = chosen.iter().flatten().next().copied();
        let format = format.ok_or_else(|| StageError::msg("no input was bound"))?;

        Ok(OutputFormats {
            template: StreamTemplate::from_format(&format),
            samples: FormatSet::of([format.sample()]),
        })
    }

    fn build(
        _context: &BuildContext,
        _args: Self::Args,
        _inputs: BoundInputs,
        _formats: &ResolvedFormats,
    ) -> Result<Box<dyn Filter>, StageError> {
        Ok(Box::new(PassInstance))
    }
}

/// Every frame index the sink has seen, across every worker.
///
/// A run builds exactly one sink instance, since only a source's own region can widen without
/// this engine refusing it, so nothing here races two instances onto the same run.
static SEEN_INDICES: Mutex<Vec<u64>> = Mutex::new(Vec::new());

struct RecordingInstance;

impl StageInstance for RecordingInstance {}

impl Sink for RecordingInstance {
    fn consume(&mut self, _context: &mut FrameContext, mut inputs: Inputs) -> Result<(), StageError> {
        let frame = inputs
            .take_frame(0)
            .ok_or_else(|| StageError::msg("expected a frame in slot 0"))?;

        SEEN_INDICES
            .lock()
            .expect("not poisoned")
            .push(frame.meta().index);

        Ok(())
    }
}

/// A sink recording the index of every frame it was given.
struct Recording;

impl StageDefinition for Recording {
    type Args = NoArgs;

    fn package() -> &'static str {
        "device-test"
    }

    fn identifier() -> &'static str {
        "sink"
    }

    fn description() -> &'static str {
        "A stage used by tests."
    }

    fn inputs() -> &'static InputSignature {
        const SIGNATURE: &InputSignature =
            &InputSignature::new(&[InputParam::required("input").accepting(StreamType::Frames)]);
        SIGNATURE
    }
}

impl SinkDefinition for Recording {
    type Side = DeviceSide;

    fn accepts_input(
        _capabilities: &Capabilities,
        _args: &Self::Args,
        _index: usize,
        offered: StreamFormat,
        _inputs: &[Offered],
    ) -> Result<FormatSet, StageError> {
        Ok(FormatSet::of([offered.sample()]))
    }

    fn build(
        _context: &BuildContext,
        _args: Self::Args,
        _inputs: BoundInputs,
        _formats: &ResolvedFormats,
    ) -> Result<Box<dyn Sink>, StageError> {
        Ok(Box::new(RecordingInstance))
    }
}

fn registry() -> PipelineRegistry {
    let mut registry = PipelineRegistry::new();

    registry.register_source::<Frames>().expect("should register");
    registry.register_source::<HostFrames>().expect("should register");
    registry.register_filter::<Pass>().expect("should register");
    registry.register_filter::<CopyFilter>().expect("should register");
    registry.register_filter::<HostPass>().expect("should register");
    registry.register_sink::<Recording>().expect("should register");
    registry.register_sink::<HostCollect>().expect("should register");

    registry
}

fn stage(kind: StageKind, name: &str, stage_type: &str) -> StageSpec {
    StageSpec {
        name: Spanned::unknown(name.to_string()),
        kind,
        stage_type: Spanned::unknown(stage_type.to_string()),
        inputs: Vec::new(),
        args: Spanned::unknown(json!({})),
        arg_spans: ArgSpans::default(),
        workers: None,
        deferred: Vec::new(),
        span: Span::unknown(),
    }
}

fn positional(target: &str) -> Spanned<InputRef> {
    Spanned::unknown(InputRef {
        name: None,
        target: target.to_string(),
    })
}

/// A source, a filter and a sink, in a straight line, with the filter running one wide.
fn pipeline() -> Vec<StageSpec> {
    let source = stage(StageKind::Source, "source", "device-test/source");

    let mut filter = stage(StageKind::Filter, "filter", "device-test/filter");
    filter.inputs = vec![positional("source")];

    let mut sink = stage(StageKind::Sink, "sink", "device-test/sink");
    sink.inputs = vec![positional("filter")];

    vec![source, filter, sink]
}

/// The same shape, with the filter declared to run [WORKERS] wide.
fn widened_pipeline() -> Vec<StageSpec> {
    let mut specs = pipeline();
    specs[1].workers = Some(WORKERS);

    specs
}

#[test]
fn a_real_graph_runs_on_a_real_device() {
    let registry = registry();
    let specs = pipeline();

    let built = build(&registry, &specs).expect("should build");
    let mut graph = built.into_graph();

    let backend = Backend::open_default(test_device()).expect("should open a device");
    let formats = solve(&graph, &registry, backend.capabilities()).expect("should solve");
    let made = plan(&graph, &registry).expect("should plan");
    graph.set_execution_plan(made);

    let engine = Engine::build(&graph, &registry, &backend, &formats, Settings::default())
        .expect("should build the engine");
    let report = engine.run().expect("should run");

    assert_eq!(report.frames, FRAME_COUNT);
    assert!(!report.cancelled);
    assert_eq!(report.dropped, 0);
}

#[test]
fn a_widened_region_runs_on_a_real_device() {
    let registry = registry();
    let specs = widened_pipeline();

    let built = build(&registry, &specs).expect("should build");
    let mut graph = built.into_graph();

    let backend = Backend::open_default(test_device()).expect("should open a device");
    let formats = solve(&graph, &registry, backend.capabilities()).expect("should solve");
    let made = plan(&graph, &registry).expect("should plan");

    // A filter can only be widened if its granularity permits it. If that ever regresses, the
    // planner clamps this back to one worker and the run below would still pass, having proven
    // nothing about more than one worker running. Reading the plan's own width catches that
    // before the assertions on its output get a chance to pass by accident.
    let filter_id = graph
        .nodes()
        .iter()
        .find(|node| node.name() == "filter")
        .map(|node| node.id())
        .expect("the graph carries a node named filter");
    let width = made.node(filter_id).width();
    assert_eq!(
        width, WORKERS,
        "the filter did not widen, so this run proves nothing"
    );

    graph.set_execution_plan(made);

    let engine = Engine::build(&graph, &registry, &backend, &formats, Settings::default())
        .expect("should build the engine");
    let report = engine.run().expect("should run");

    assert_eq!(report.frames, FRAME_COUNT);
    assert!(!report.cancelled);
    assert_eq!(report.dropped, 0);

    let mut seen = SEEN_INDICES.lock().expect("not poisoned").clone();
    seen.sort_unstable();
    let expected: Vec<u64> = (0..FRAME_COUNT).collect();
    assert_eq!(seen, expected, "every frame should reach the sink exactly once");
}

const MULTIQUEUE_FRAMES: u64 = 16;

static COLLECTED_HOST: Mutex<Vec<(u64, u8)>> = Mutex::new(Vec::new());

struct HostFramesInstance {
    emitted: u64,
}

impl StageInstance for HostFramesInstance {}

impl Source<HostSide> for HostFramesInstance {
    fn next(&mut self, context: &mut FrameContext) -> Result<Option<HostFrame>, StageError> {
        if self.emitted >= MULTIQUEUE_FRAMES {
            return Ok(None);
        }

        let index = self.emitted;
        self.emitted += 1;

        let mut frame = context.alloc_host_frame(&frame_format(), FrameMeta::at(index));
        let fill = ((index + 1) & 0xff) as u8;
        for channel in frame_format().channels() {
            frame.plane_mut(*channel).expect("channel exists").fill(fill);
        }

        Ok(Some(frame.freeze()))
    }
}

struct HostFrames;

impl StageDefinition for HostFrames {
    type Args = NoArgs;

    fn package() -> &'static str {
        "device-test"
    }

    fn identifier() -> &'static str {
        "host-source"
    }

    fn description() -> &'static str {
        "A host source used by multi-queue tests."
    }

    fn inputs() -> &'static InputSignature {
        const SIGNATURE: &InputSignature = &InputSignature::EMPTY;
        SIGNATURE
    }
}

impl SourceDefinition for HostFrames {
    type Side = HostSide;
    type Opened = ();

    fn open(_args: &Self::Args) -> Result<Self::Opened, StageError> {
        Ok(())
    }

    fn produces(_capabilities: &Capabilities, _opened: &Self::Opened) -> Result<OutputFormats, StageError> {
        let format = StreamFormat::Frames(frame_format());

        Ok(OutputFormats {
            template: StreamTemplate::from_format(&format),
            samples: FormatSet::of([format.sample()]),
        })
    }

    fn build(
        _context: &BuildContext,
        _opened: Self::Opened,
        _inputs: BoundInputs,
        _formats: &ResolvedFormats,
    ) -> Result<Box<dyn Source<HostSide>>, StageError> {
        Ok(Box::new(HostFramesInstance { emitted: 0 }))
    }
}

struct CopyFilterInstance {
    client: GpuClient,
}

impl StageInstance for CopyFilterInstance {}

impl Filter for CopyFilterInstance {
    fn process(&mut self, context: &mut FrameContext, mut inputs: Inputs) -> Result<Vec<Frame>, StageError> {
        let input = inputs
            .take_frame(0)
            .ok_or_else(|| StageError::msg("expected a frame in slot 0"))?;
        let output = context.alloc_like(&input, input.meta().clone());

        for channel in input.format().channels() {
            let src = input.plane(*channel).expect("input channel exists");
            let dst = output.plane(*channel).expect("output channel exists");
            self.client
                .copy_range(src.as_range(), dst.as_range())
                .map_err(|error| StageError::msg(format!("copy_range failed: {error}")))?;
        }

        Ok(vec![output])
    }
}

struct CopyFilter;

impl StageDefinition for CopyFilter {
    type Args = NoArgs;

    fn package() -> &'static str {
        "device-test"
    }

    fn identifier() -> &'static str {
        "copy"
    }

    fn description() -> &'static str {
        "A device filter that copies planes via GpuClient::copy_range."
    }

    fn parallelism(_args: &Self::Args) -> Parallelism {
        Parallelism::Frame
    }

    fn inputs() -> &'static InputSignature {
        const SIGNATURE: &InputSignature =
            &InputSignature::new(&[InputParam::required("input").accepting(StreamType::Frames)]);
        SIGNATURE
    }
}

impl FilterDefinition for CopyFilter {
    type Side = DeviceSide;

    fn accepts_input(
        _capabilities: &Capabilities,
        _args: &Self::Args,
        _index: usize,
        offered: StreamFormat,
        _inputs: &[Offered],
    ) -> Result<FormatSet, StageError> {
        Ok(FormatSet::of([offered.sample()]))
    }

    fn produces(
        _capabilities: &Capabilities,
        _args: &Self::Args,
        chosen: &[Option<StreamFormat>],
    ) -> Result<OutputFormats, StageError> {
        let format = chosen[0].expect("slot 0 is chosen");

        Ok(OutputFormats {
            template: StreamTemplate::from_format(&format),
            samples: FormatSet::of([format.sample()]),
        })
    }

    fn build(
        context: &BuildContext,
        _args: Self::Args,
        _inputs: BoundInputs,
        _formats: &ResolvedFormats,
    ) -> Result<Box<dyn Filter>, StageError> {
        Ok(Box::new(CopyFilterInstance {
            client: context.client().clone(),
        }))
    }
}

struct HostPassInstance;

impl StageInstance for HostPassInstance {}

impl Filter<HostSide> for HostPassInstance {
    fn process(
        &mut self,
        _context: &mut FrameContext,
        mut inputs: Inputs<HostSide>,
    ) -> Result<Vec<HostFrame>, StageError> {
        let input = inputs
            .take_frame(0)
            .ok_or_else(|| StageError::msg("expected a host frame in slot 0"))?;

        Ok(vec![input])
    }
}

struct HostPass;

impl StageDefinition for HostPass {
    type Args = NoArgs;

    fn package() -> &'static str {
        "device-test"
    }

    fn identifier() -> &'static str {
        "host-pass"
    }

    fn description() -> &'static str {
        "A host passthrough filter."
    }

    fn parallelism(_args: &Self::Args) -> Parallelism {
        Parallelism::Frame
    }

    fn inputs() -> &'static InputSignature {
        const SIGNATURE: &InputSignature =
            &InputSignature::new(&[InputParam::required("input").accepting(StreamType::Frames)]);
        SIGNATURE
    }
}

impl FilterDefinition for HostPass {
    type Side = HostSide;

    fn accepts_input(
        _capabilities: &Capabilities,
        _args: &Self::Args,
        _index: usize,
        offered: StreamFormat,
        _inputs: &[Offered],
    ) -> Result<FormatSet, StageError> {
        Ok(FormatSet::of([offered.sample()]))
    }

    fn produces(
        _capabilities: &Capabilities,
        _args: &Self::Args,
        chosen: &[Option<StreamFormat>],
    ) -> Result<OutputFormats, StageError> {
        let format = chosen[0].expect("slot 0 is chosen");

        Ok(OutputFormats {
            template: StreamTemplate::from_format(&format),
            samples: FormatSet::of([format.sample()]),
        })
    }

    fn build(
        _context: &BuildContext,
        _args: Self::Args,
        _inputs: BoundInputs,
        _formats: &ResolvedFormats,
    ) -> Result<Box<dyn Filter<HostSide>>, StageError> {
        Ok(Box::new(HostPassInstance))
    }
}

struct HostCollectInstance;

impl StageInstance for HostCollectInstance {}

impl Sink<HostSide> for HostCollectInstance {
    fn consume(
        &mut self,
        _context: &mut FrameContext,
        mut inputs: Inputs<HostSide>,
    ) -> Result<(), StageError> {
        let frame = inputs
            .take_frame(0)
            .ok_or_else(|| StageError::msg("expected a host frame in slot 0"))?;
        let byte = frame.plane(Channel::Y).expect("luma plane").bytes()[0];

        COLLECTED_HOST
            .lock()
            .expect("not poisoned")
            .push((frame.meta().index, byte));

        Ok(())
    }
}

struct HostCollect;

impl StageDefinition for HostCollect {
    type Args = NoArgs;

    fn package() -> &'static str {
        "device-test"
    }

    fn identifier() -> &'static str {
        "host-sink"
    }

    fn description() -> &'static str {
        "A host sink recording frame indices and luma bytes."
    }

    fn inputs() -> &'static InputSignature {
        const SIGNATURE: &InputSignature =
            &InputSignature::new(&[InputParam::required("input").accepting(StreamType::Frames)]);
        SIGNATURE
    }
}

impl SinkDefinition for HostCollect {
    type Side = HostSide;

    fn accepts_input(
        _capabilities: &Capabilities,
        _args: &Self::Args,
        _index: usize,
        offered: StreamFormat,
        _inputs: &[Offered],
    ) -> Result<FormatSet, StageError> {
        Ok(FormatSet::of([offered.sample()]))
    }

    fn build(
        _context: &BuildContext,
        _args: Self::Args,
        _inputs: BoundInputs,
        _formats: &ResolvedFormats,
    ) -> Result<Box<dyn Sink<HostSide>>, StageError> {
        Ok(Box::new(HostCollectInstance))
    }
}

#[test]
fn host_bounded_widened_gpu_region_runs_on_multiple_queues() {
    COLLECTED_HOST.lock().expect("not poisoned").clear();

    let registry = registry();
    let source = stage(StageKind::Source, "source", "device-test/host-source");
    let mut copy = stage(StageKind::Filter, "copy", "device-test/copy");
    copy.inputs = vec![positional("source")];
    copy.workers = Some(4);
    let mut sink = stage(StageKind::Sink, "sink", "device-test/host-sink");
    sink.inputs = vec![positional("copy")];

    let built = build(&registry, &[source, copy, sink]).expect("should build");
    let mut graph = built.into_graph();

    let backend = Backend::open_default_with_queues(test_device(), 4).expect("should open");
    let mut formats = solve(&graph, &registry, backend.capabilities()).expect("should solve");
    place_transfers(&mut graph, &registry, &mut formats).expect("should place");
    let made = plan(&graph, &registry).expect("should plan");
    graph.set_execution_plan(made);

    let engine =
        Engine::build(&graph, &registry, &backend, &formats, Settings::default()).expect("should build");
    let report = engine.run().expect("should run");

    assert_eq!(report.frames, MULTIQUEUE_FRAMES);
    let collected = COLLECTED_HOST.lock().expect("not poisoned").clone();
    let expected: Vec<(u64, u8)> = (0..MULTIQUEUE_FRAMES)
        .map(|index| (index, ((index + 1) & 0xff) as u8))
        .collect();
    assert_eq!(collected, expected);
}

#[test]
fn two_independent_gpu_zones_run_across_wrapped_lanes() {
    COLLECTED_HOST.lock().expect("not poisoned").clear();

    let registry = registry();
    let source = stage(StageKind::Source, "source", "device-test/host-source");
    let mut zone_a = stage(StageKind::Filter, "zone_a", "device-test/copy");
    zone_a.inputs = vec![positional("source")];
    zone_a.workers = Some(3);
    let mut bridge = stage(StageKind::Filter, "bridge", "device-test/host-pass");
    bridge.inputs = vec![positional("zone_a")];
    let mut zone_b = stage(StageKind::Filter, "zone_b", "device-test/copy");
    zone_b.inputs = vec![positional("bridge")];
    zone_b.workers = Some(2);
    let mut sink = stage(StageKind::Sink, "sink", "device-test/host-sink");
    sink.inputs = vec![positional("zone_b")];

    let built = build(&registry, &[source, zone_a, bridge, zone_b, sink]).expect("should build");
    let mut graph = built.into_graph();

    let backend = Backend::open_default_with_queues(test_device(), 4).expect("should open");
    let mut formats = solve(&graph, &registry, backend.capabilities()).expect("should solve");
    place_transfers(&mut graph, &registry, &mut formats).expect("should place");
    let made = plan(&graph, &registry).expect("should plan");
    graph.set_execution_plan(made);

    let engine =
        Engine::build(&graph, &registry, &backend, &formats, Settings::default()).expect("should build");
    let report = engine.run().expect("should run");

    assert_eq!(report.frames, MULTIQUEUE_FRAMES);
    let collected = COLLECTED_HOST.lock().expect("not poisoned").clone();
    let expected: Vec<(u64, u8)> = (0..MULTIQUEUE_FRAMES)
        .map(|index| (index, ((index + 1) & 0xff) as u8))
        .collect();
    assert_eq!(collected, expected);
}

#[test]
fn device_coupled_widened_region_stays_lane_safe_on_multiqueue_backend() {
    let registry = registry();
    let source = stage(StageKind::Source, "source", "device-test/source");
    let mut copy = stage(StageKind::Filter, "copy", "device-test/copy");
    copy.inputs = vec![positional("source")];
    copy.workers = Some(4);
    let mut sink = stage(StageKind::Sink, "sink", "device-test/sink");
    sink.inputs = vec![positional("copy")];

    let built = build(&registry, &[source, copy, sink]).expect("should build");
    let mut graph = built.into_graph();

    let backend = Backend::open_default_with_queues(test_device(), 4).expect("should open");
    let mut formats = solve(&graph, &registry, backend.capabilities()).expect("should solve");
    place_transfers(&mut graph, &registry, &mut formats).expect("should place");
    let made = plan(&graph, &registry).expect("should plan");
    graph.set_execution_plan(made);

    let engine =
        Engine::build(&graph, &registry, &backend, &formats, Settings::default()).expect("should build");
    let report = engine.run().expect("should run");

    assert_eq!(report.frames, FRAME_COUNT);
    assert!(!report.cancelled);
    assert_eq!(report.dropped, 0);
}
