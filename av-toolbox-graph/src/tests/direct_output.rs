use av_toolbox_core::{
    BoundInputs,
    Filter,
    FilterDefinition,
    InputParam,
    InputSignature,
    Inputs,
    PipelineRegistry,
    Sink,
    SinkDefinition,
    StageDefinition,
    StageError,
    StageInstance,
    StageKind,
    StreamType,
};
use av_toolbox_gpu::{
    BuildContext,
    Capabilities,
    Depth,
    DeviceSide,
    FormatSet,
    Frame,
    FrameContext,
    Offered,
    OutputFormats,
    ResolvedFormats,
    SampleFormat,
    StreamFormat,
    StreamTemplate,
};
use serde_json::json;

use crate::graph::{CompiledGraph, Node, NodeId};
use crate::{
    SolvedFormats,
    Spanned,
    StageSpec,
    build,
    elide_terminal_float_round_trips,
    residency,
    solve,
    testing,
};

const TWELVE_BIT: SampleFormat = SampleFormat::U16 { depth: Depth::TWELVE };

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
struct EmptyArgs {}

struct DummyFilter;

impl StageInstance for DummyFilter {}

impl Filter for DummyFilter {
    fn process(&mut self, _context: &mut FrameContext, mut inputs: Inputs) -> Result<Vec<Frame>, StageError> {
        let frame = inputs
            .take_frame(0)
            .ok_or_else(|| StageError::msg("missing frame"))?;
        Ok(vec![frame])
    }
}

struct DummySink;

impl StageInstance for DummySink {}

impl Sink for DummySink {
    fn consume(&mut self, _context: &mut FrameContext, _inputs: Inputs) -> Result<(), StageError> {
        Ok(())
    }
}

struct DirectDenoise;

impl StageDefinition for DirectDenoise {
    type Args = EmptyArgs;

    fn package() -> &'static str {
        "test"
    }

    fn identifier() -> &'static str {
        "direct_denoise"
    }

    fn description() -> &'static str {
        "Test filter producing F32 by default and offering direct >=10-bit integer output."
    }

    fn inputs() -> &'static InputSignature {
        const SIGNATURE: &InputSignature =
            &InputSignature::new(&[InputParam::required("input").accepting(StreamType::Frames)]);
        SIGNATURE
    }
}

impl FilterDefinition for DirectDenoise {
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
        let input = chosen.first().copied().flatten().expect("an input");
        Ok(OutputFormats {
            template: StreamTemplate::from_format(&input),
            samples: FormatSet::of([SampleFormat::F32]),
        })
    }

    fn direct_integer_output(_args: &Self::Args, formats: &ResolvedFormats) -> Option<SampleFormat> {
        let offered = formats.input(0)?;
        let input = offered.as_frames()?;
        match input.sample {
            SampleFormat::U16 { depth } if depth.bits() >= 10 => Some(input.sample),
            _ => None,
        }
    }

    fn build(
        _context: &BuildContext,
        _args: Self::Args,
        _inputs: BoundInputs,
        _formats: &ResolvedFormats,
    ) -> Result<Box<dyn Filter>, StageError> {
        Ok(Box::new(DummyFilter))
    }
}

struct PreservingCrop;

impl StageDefinition for PreservingCrop {
    type Args = EmptyArgs;

    fn package() -> &'static str {
        "test"
    }

    fn identifier() -> &'static str {
        "preserving_crop"
    }

    fn description() -> &'static str {
        "Test filter that preserves numeric sample values."
    }

    fn preserves_samples() -> bool {
        true
    }

    fn inputs() -> &'static InputSignature {
        const SIGNATURE: &InputSignature =
            &InputSignature::new(&[InputParam::required("input").accepting(StreamType::Frames)]);
        SIGNATURE
    }
}

impl FilterDefinition for PreservingCrop {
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
        let input = chosen.first().copied().flatten().expect("an input");
        Ok(OutputFormats {
            template: StreamTemplate::from_format(&input),
            samples: FormatSet::of([input.sample()]),
        })
    }

    fn build(
        _context: &BuildContext,
        _args: Self::Args,
        _inputs: BoundInputs,
        _formats: &ResolvedFormats,
    ) -> Result<Box<dyn Filter>, StageError> {
        Ok(Box::new(DummyFilter))
    }
}

struct FloatOnlySink;

impl StageDefinition for FloatOnlySink {
    type Args = EmptyArgs;

    fn package() -> &'static str {
        "test"
    }

    fn identifier() -> &'static str {
        "float_sink"
    }

    fn description() -> &'static str {
        "Test sink that only accepts F32."
    }

    fn inputs() -> &'static InputSignature {
        const SIGNATURE: &InputSignature =
            &InputSignature::new(&[InputParam::required("input").accepting(StreamType::Frames)]);
        SIGNATURE
    }
}

impl SinkDefinition for FloatOnlySink {
    type Side = DeviceSide;

    fn accepts_input(
        _capabilities: &Capabilities,
        _args: &Self::Args,
        _index: usize,
        _offered: StreamFormat,
        _inputs: &[Offered],
    ) -> Result<FormatSet, StageError> {
        Ok(FormatSet::of([SampleFormat::F32]))
    }

    fn build(
        _context: &BuildContext,
        _args: Self::Args,
        _inputs: BoundInputs,
        _formats: &ResolvedFormats,
    ) -> Result<Box<dyn Sink>, StageError> {
        Ok(Box::new(DummySink))
    }
}

fn registry() -> PipelineRegistry {
    let mut registry = testing::registry();
    registry
        .register_filter::<DirectDenoise>()
        .expect("registers direct_denoise");
    registry
        .register_filter::<PreservingCrop>()
        .expect("registers preserving_crop");
    registry
        .register_sink::<FloatOnlySink>()
        .expect("registers float_sink");

    registry
}

fn filter(name: &str, stage_type: &str, input: &str) -> StageSpec {
    let mut spec = testing::spec(StageKind::Filter, name, stage_type);
    spec.inputs = vec![testing::positional(input)];
    spec
}

fn depth(name: &str, input: &str, bits: u8) -> StageSpec {
    let mut spec = filter(name, "resample/depth", input);
    spec.args = Spanned::unknown(json!({ "depth": bits }));
    spec
}

fn blur(name: &str, input: &str) -> StageSpec {
    let mut spec = filter(name, "test/blur", input);
    spec.args = Spanned::unknown(json!({ "sigma": 1.0 }));
    spec
}

fn sink(name: &str, stage_type: &str, input: &str) -> StageSpec {
    let mut spec = testing::spec(StageKind::Sink, name, stage_type);
    spec.inputs = vec![testing::positional(input)];
    spec
}

fn solve_and_elide(specs: &[StageSpec]) -> (CompiledGraph, SolvedFormats) {
    let registry = registry();
    let capabilities = residency::tests::capabilities();
    let graph = build(&registry, specs).expect("builds").into_graph();
    let mut formats = solve(&graph, &registry, &capabilities).expect("solves");
    elide_terminal_float_round_trips(&graph, &registry, &capabilities, &mut formats);

    (graph, formats)
}

fn node_named(graph: &CompiledGraph, name: &str) -> NodeId {
    graph
        .nodes()
        .iter()
        .find(|node| node.name() == name)
        .map(Node::id)
        .expect("node exists")
}

#[test]
fn elides_float_round_trip_before_matching_resample_depth() {
    let specs = vec![
        testing::spec(StageKind::Source, "src", "test/twelve"),
        filter("denoise", "test/direct_denoise", "src"),
        depth("to_12", "denoise", 12),
        sink("out", "test/y4m", "to_12"),
    ];

    let (graph, formats) = solve_and_elide(&specs);
    let denoise_id = node_named(&graph, "denoise");
    let depth_id = node_named(&graph, "to_12");

    assert_eq!(
        formats.output(denoise_id).map(|format| format.sample()),
        Some(TWELVE_BIT)
    );
    assert_eq!(
        formats.get(depth_id).input(0).map(|format| format.sample()),
        Some(TWELVE_BIT)
    );
}

#[test]
fn elides_float_round_trip_through_sample_preserving_filter() {
    let specs = vec![
        testing::spec(StageKind::Source, "src", "test/twelve"),
        filter("denoise", "test/direct_denoise", "src"),
        filter("crop", "test/preserving_crop", "denoise"),
        depth("to_12", "crop", 12),
        sink("out", "test/y4m", "to_12"),
    ];

    let (graph, formats) = solve_and_elide(&specs);
    let denoise_id = node_named(&graph, "denoise");
    let crop_id = node_named(&graph, "crop");
    let depth_id = node_named(&graph, "to_12");

    assert_eq!(
        formats.output(denoise_id).map(|format| format.sample()),
        Some(TWELVE_BIT)
    );
    assert_eq!(
        formats.get(crop_id).input(0).map(|format| format.sample()),
        Some(TWELVE_BIT)
    );
    assert_eq!(
        formats.output(crop_id).map(|format| format.sample()),
        Some(TWELVE_BIT)
    );
    assert_eq!(
        formats.get(depth_id).input(0).map(|format| format.sample()),
        Some(TWELVE_BIT)
    );
}

#[test]
fn keeps_f32_when_non_preserving_filter_follows() {
    let specs = vec![
        testing::spec(StageKind::Source, "src", "test/twelve"),
        filter("denoise", "test/direct_denoise", "src"),
        blur("other", "denoise"),
        depth("to_12", "other", 12),
        sink("out", "test/y4m", "to_12"),
    ];

    let (graph, formats) = solve_and_elide(&specs);
    let denoise_id = node_named(&graph, "denoise");

    assert_eq!(
        formats.output(denoise_id).map(|format| format.sample()),
        Some(SampleFormat::F32)
    );
}

#[test]
fn keeps_f32_when_resample_depth_target_differs() {
    let specs = vec![
        testing::spec(StageKind::Source, "src", "test/twelve"),
        filter("denoise", "test/direct_denoise", "src"),
        depth("to_10", "denoise", 10),
        sink("out", "test/y4m", "to_10"),
    ];

    let (graph, formats) = solve_and_elide(&specs);
    let denoise_id = node_named(&graph, "denoise");

    assert_eq!(
        formats.output(denoise_id).map(|format| format.sample()),
        Some(SampleFormat::F32)
    );
}

#[test]
fn elides_f32_into_compatible_sink_and_keeps_f32_for_float_only_sink() {
    let compatible = vec![
        testing::spec(StageKind::Source, "src", "test/twelve"),
        filter("denoise", "test/direct_denoise", "src"),
        sink("out", "test/stdout", "denoise"),
    ];
    let (compat_graph, compat_formats) = solve_and_elide(&compatible);
    assert_eq!(
        compat_formats
            .output(node_named(&compat_graph, "denoise"))
            .map(|format| format.sample()),
        Some(TWELVE_BIT)
    );

    let float_only = vec![
        testing::spec(StageKind::Source, "src", "test/twelve"),
        filter("denoise", "test/direct_denoise", "src"),
        sink("out", "test/float_sink", "denoise"),
    ];
    let (float_graph, float_formats) = solve_and_elide(&float_only);
    assert_eq!(
        float_formats
            .output(node_named(&float_graph, "denoise"))
            .map(|format| format.sample()),
        Some(SampleFormat::F32)
    );
}

#[test]
fn keeps_f32_when_any_fan_out_branch_is_non_preserving() {
    let specs = vec![
        testing::spec(StageKind::Source, "src", "test/twelve"),
        filter("denoise", "test/direct_denoise", "src"),
        depth("to_12", "denoise", 12),
        sink("out_a", "test/y4m", "to_12"),
        blur("other", "denoise"),
        sink("out_b", "test/stdout", "other"),
    ];

    let (graph, formats) = solve_and_elide(&specs);
    let denoise_id = node_named(&graph, "denoise");

    assert_eq!(
        formats.output(denoise_id).map(|format| format.sample()),
        Some(SampleFormat::F32)
    );
}

#[test]
fn keeps_f32_for_eight_bit_input() {
    let specs = vec![
        testing::spec(StageKind::Source, "src", "test/eight"),
        filter("denoise", "test/direct_denoise", "src"),
        depth("to_10", "denoise", 10),
        sink("out", "test/y4m", "to_10"),
    ];

    let (graph, formats) = solve_and_elide(&specs);
    let denoise_id = node_named(&graph, "denoise");

    assert_eq!(
        formats.output(denoise_id).map(|format| format.sample()),
        Some(SampleFormat::F32)
    );
}
