use av_toolbox_core::{FilterDefinition, Parallelism, StageDefinition, StageError};
use av_toolbox_cubek::artcnn::Precision;
use av_toolbox_gpu::{
    Capabilities,
    ColourInfo,
    Depth as BitDepth,
    ElementType,
    FormatSet,
    FrameFormat,
    FrameLayout,
    MaskFormat,
    Offered,
    SampleFormat,
    StreamFormat,
    Subsampling,
    default_accelerators,
};
use av_toolbox_models::{Located, Store};
use serde_json::json;

use crate::sample_checks::capabilities_computing;
use crate::upscale::Artcnn;
use crate::upscale::artcnn::{ArtcnnArgs, ModelName, PrecisionName, allocation_cap, frame_tile, locate};

const STAGE: &str = "upscale/artcnn";

fn args(value: serde_json::Value) -> ArtcnnArgs {
    serde_json::from_value(value).expect("parses")
}

fn format(width: u32, height: u32, layout: FrameLayout, sample: SampleFormat) -> FrameFormat {
    FrameFormat {
        width,
        height,
        layout,
        sample,
        colour: ColourInfo::default(),
        frame_rate: None,
        field_order: None,
    }
}

fn capabilities() -> Capabilities {
    capabilities_computing(&[ElementType::F32, ElementType::F16])
}

fn produced(
    capabilities: &Capabilities,
    input: FrameFormat,
    value: serde_json::Value,
) -> Result<FrameFormat, StageError> {
    let arguments = args(value);
    let chosen = [Some(StreamFormat::Frames(input))];
    let outputs = Artcnn::produces(capabilities, &arguments, &chosen)?;
    let output = outputs.template.with_sample(input.sample);
    let frames = output.as_frames().expect("frames");

    Ok(*frames)
}

fn accepted(offered: StreamFormat) -> Result<FormatSet, StageError> {
    let capabilities = capabilities();
    let arguments = args(json!({}));
    let inputs = [Offered::Unknown];

    Artcnn::accepts_input(&capabilities, &arguments, 0, offered, &inputs)
}

#[test]
fn the_defaults_are_r8f64_at_f16() {
    let parsed = args(json!({}));

    assert_eq!(parsed.model, ModelName::R8f64);
    assert_eq!(parsed.precision, PrecisionName::F16);
}

#[test]
fn the_model_and_precision_parse_from_their_names() {
    let parsed = args(json!({ "model": "r16f96", "precision": "f32" }));

    assert_eq!(parsed.model, ModelName::R16f96);
    assert_eq!(parsed.precision, PrecisionName::F32);
}

#[test]
fn an_unknown_model_is_refused() {
    let value = json!({ "model": "r4f32" });

    let error = serde_json::from_value::<ArtcnnArgs>(value).expect_err("r4f32 is no model");
    let message = error.to_string();

    assert!(message.contains("r4f32"), "{message}");
}

#[test]
fn an_unknown_argument_is_refused() {
    let value = json!({ "modle": "r8f64" });

    let error = serde_json::from_value::<ArtcnnArgs>(value).expect_err("modle is no argument");
    let message = error.to_string();

    assert!(message.contains("modle"), "{message}");
}

#[test]
fn grey_and_every_yuv_subsampling_double() {
    let capabilities = capabilities();
    let ten_bit = SampleFormat::U16 { depth: BitDepth::TEN };
    let layouts = [
        FrameLayout::Grey,
        FrameLayout::Yuv {
            subsampling: Subsampling::Yuv420,
        },
        FrameLayout::Yuv {
            subsampling: Subsampling::Yuv422,
        },
        FrameLayout::Yuv {
            subsampling: Subsampling::Yuv444,
        },
    ];
    let samples = [SampleFormat::U8, ten_bit];
    let sizes = [(16, 8), (15, 9)];

    for layout in layouts {
        for sample in samples {
            for (width, height) in sizes {
                let input = format(width, height, layout, sample);

                let output = produced(&capabilities, input, json!({})).expect("upscalable");

                let expected = FrameFormat {
                    width: width * 2,
                    height: height * 2,
                    ..input
                };
                assert_eq!(output, expected, "{layout} {sample} {width}x{height}");
            }
        }
    }
}

#[test]
fn rgb_and_chroma_layouts_are_refused() {
    let capabilities = capabilities();
    let chroma = FrameLayout::Chroma {
        subsampling: Subsampling::Yuv420,
    };
    let layouts = [(FrameLayout::Rgb, "rgb"), (chroma, "chroma")];

    for (layout, name) in layouts {
        let input = format(16, 8, layout, SampleFormat::U8);
        let offered = StreamFormat::Frames(input);

        let accept_error = accepted(offered).expect_err("the layout is refused");
        let produce_error = produced(&capabilities, input, json!({})).expect_err("the layout is refused");

        for message in [accept_error.to_string(), produce_error.to_string()] {
            assert!(message.contains(STAGE), "{message}");
            assert!(message.contains(name), "{message}");
        }
    }
}

#[test]
fn floats_are_accepted_and_a_mask_is_refused() {
    let capabilities = capabilities();
    let float_input = format(16, 8, FrameLayout::Grey, SampleFormat::F32);
    let floats = StreamFormat::Frames(float_input);
    let mask = StreamFormat::Mask(MaskFormat {
        frame_rate: None,
        width: 16,
        height: 8,
        sample: SampleFormat::U8,
        chroma: None,
    });

    let float_set = accepted(floats).expect("frames are readable");
    let mask_error = accepted(mask).expect_err("a mask is refused");
    let float_output = produced(&capabilities, float_input, json!({})).expect("floats are upscalable");

    let mask_message = mask_error.to_string();
    assert_eq!(float_set, FormatSet::of([SampleFormat::F32]));
    assert_eq!(float_output.sample, SampleFormat::F32);
    assert!(mask_message.contains(STAGE), "{mask_message}");
    assert!(mask_message.contains("mask"), "{mask_message}");
}

#[test]
fn the_output_is_f32_for_every_input() {
    let capabilities = capabilities();
    let arguments = args(json!({}));
    let ten_bit = SampleFormat::U16 { depth: BitDepth::TEN };
    let samples = [SampleFormat::U8, ten_bit, SampleFormat::F32];

    for sample in samples {
        let input = format(16, 8, FrameLayout::Grey, sample);
        let chosen = [Some(StreamFormat::Frames(input))];

        let outputs = Artcnn::produces(&capabilities, &arguments, &chosen).expect("upscalable");

        assert_eq!(outputs.samples, FormatSet::of([SampleFormat::F32]), "{sample}");
    }
}

#[test]
fn f16_without_f16_arithmetic_is_refused_suggesting_f32() {
    let capabilities = capabilities_computing(&[ElementType::F32]);
    let input = format(16, 8, FrameLayout::Grey, SampleFormat::U8);

    let error = produced(&capabilities, input, json!({ "precision": "f16" })).expect_err("no f16 arithmetic");
    let with_f32 = produced(&capabilities, input, json!({ "precision": "f32" }));

    let message = error.to_string();
    assert!(message.contains(STAGE), "{message}");
    assert!(message.contains("precision"), "{message}");
    assert!(message.contains("f16"), "{message}");
    assert!(message.contains("\"f32\""), "{message}");
    assert!(with_f32.is_ok());
}

#[test]
fn a_missing_model_names_the_pull_command() {
    let root = tempfile::tempdir().expect("a temp dir");
    let path = root.path().to_path_buf();
    let store = Store::new(path, "v0.1.0");

    let error = locate(&store, ModelName::R16f96).expect_err("R16F96 is not installed");
    let message = error.to_string();

    assert!(message.contains(STAGE), "{message}");
    assert!(message.contains("model"), "{message}");
    assert!(message.contains("r16f96"), "{message}");
    assert!(message.contains("ArtCNN_R16F96.bin"), "{message}");
    assert!(message.contains("av-toolbox pull artcnn"), "{message}");
}

#[test]
fn the_builtin_model_is_found_without_a_store() {
    let root = tempfile::tempdir().expect("a temp dir");
    let path = root.path().to_path_buf();
    let store = Store::new(path, "v0.1.0");

    let located = locate(&store, ModelName::R8f64).expect("R8F64 is built in");

    assert!(matches!(located, Located::Builtin(_)));
}

#[test]
fn the_stage_runs_as_a_single_instance() {
    let arguments = args(json!({}));

    assert_eq!(Artcnn::parallelism(&arguments), Parallelism::Stream);
}

#[test]
fn an_unset_allocation_limit_is_no_cap() {
    let unset = capabilities();
    let accelerator = default_accelerators()[0];
    let limited = Capabilities::builder(accelerator)
        .subgroup_size(32)
        .max_workgroup_invocations(1024)
        .max_workgroups([65535, 65535, 65535])
        .device_memory_bytes(1 << 20)
        .build();

    assert_eq!(allocation_cap(&unset), usize::MAX);
    assert_eq!(allocation_cap(&limited), 1 << 20);
}

#[test]
fn an_f16_frame_that_fits_runs_as_one_tile_of_its_longer_side() {
    let wide = frame_tile(64, 27, Precision::F16, usize::MAX, 1920, 1092);
    let tall = frame_tile(64, 27, Precision::F16, usize::MAX, 1092, 1920);

    assert_eq!(wide, 1920);
    assert_eq!(tall, 1920);
}

#[test]
fn an_f16_frame_one_row_too_tall_splits_into_square_tiles() {
    let tile = frame_tile(64, 27, Precision::F16, usize::MAX, 1920, 1093);

    assert_eq!(tile, 1394);
}

#[test]
fn a_frame_too_large_for_the_allocation_limit_splits_into_square_tiles() {
    // conv0's 128 bytes a sample over 1920x1080 samples is one byte more than this limit.
    let limit = 265_420_799;
    let tile = frame_tile(64, 27, Precision::F16, limit, 1920, 1080);

    // 265,420,799 / 128 = 2,073,599 samples, and sqrt(2,073,599) = 1439 a side haloed, so 1439 - 54.
    assert_eq!(tile, 1385);
}

#[cfg(all(feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]
mod device_tests {
    use av_toolbox_core::{
        Filter,
        InputArgument,
        Inputs,
        PipelineRegistry,
        PreparedStage,
        StageHandle,
        StageKind,
        StreamType,
    };
    use av_toolbox_cubek::DevicePlane;
    use av_toolbox_cubek::artcnn::{Candidate, CnnPlan, LayerRun, Model, Weights, tiles};
    use av_toolbox_cubek::matrix::SampleRange;
    use av_toolbox_cubek::testing::reference_artcnn;
    use av_toolbox_cubek::values::FloatCodes;
    use av_toolbox_gpu::{
        Backend,
        BuildContext,
        BuildTask,
        Channel,
        ColourRange,
        FrameMeta,
        HostPool,
        HostStreamItem,
        ResolvedFormats,
        test_device,
    };

    use super::*;
    use crate::artcnn::Supersampler;
    use crate::upscale::artcnn::doubled;

    /// Loads R8F64 at f16 for a `width` by `height` plane, giving the tile it chose.
    struct Loaded {
        width: u32,
        height: u32,
    }

    impl BuildTask for Loaded {
        type Output = u32;

        fn run(self, build: &BuildContext) -> Self::Output {
            let supersampler = load_r8f64(build, self.width, self.height);

            supersampler.tile()
        }
    }

    fn load_r8f64(build: &BuildContext, width: u32, height: u32) -> Supersampler {
        let loaded = Supersampler::load(
            STAGE,
            build,
            ModelName::R8f64,
            PrecisionName::F16,
            width,
            height,
            true,
        );

        loaded.expect("R8F64 loads")
    }

    fn loaded_tile(width: u32, height: u32) -> u32 {
        let backend = Backend::open_default(test_device()).expect("a backend should open");
        let task = Loaded { width, height };

        let tile = backend.build(task);
        println!("{width}x{height}: tile {tile}");

        tile
    }

    #[test]
    fn the_loaded_supersampler_runs_a_1080p_frame_as_one_tile() {
        let tile = loaded_tile(1920, 1080);

        assert_eq!(tile, 1920);
    }

    #[test]
    fn the_loaded_supersampler_splits_a_frame_one_row_too_tall() {
        let tile = loaded_tile(1920, 1093);

        assert_eq!(tile, 1394);
    }

    /// The number of body layers R8F64 runs on one tile: three in each of its eight blocks, then the join.
    const R8F64_BODY_LAYERS: usize = 25;

    struct LoadedPlan {
        width: u32,
        height: u32,
        plan: Option<CnnPlan>,
    }

    struct PlanLoaded {
        layers: Vec<LayerRun>,
        tile: u32,
        model: Option<Model>,
    }

    impl BuildTask for LoadedPlan {
        type Output = PlanLoaded;

        fn run(self, build: &BuildContext) -> Self::Output {
            let model = ModelName::R8f64;
            let precision = PrecisionName::F16;
            let loaded = match self.plan {
                Some(plan) => Supersampler::load_with_plan(
                    STAGE,
                    build,
                    model,
                    precision,
                    self.width,
                    self.height,
                    true,
                    plan,
                ),
                None => Supersampler::load(STAGE, build, model, precision, self.width, self.height, true),
            };
            let supersampler = loaded.expect("R8F64 loads");

            PlanLoaded {
                layers: supersampler.layers().to_vec(),
                tile: supersampler.tile(),
                model: supersampler.model(),
            }
        }
    }

    #[test]
    fn the_loaded_supersampler_warms_up_every_body_layer() {
        let backend = Backend::open_default(test_device()).expect("a backend should open");
        let task = LoadedPlan {
            width: 64,
            height: 48,
            plan: None,
        };
        let loaded = backend.build(task);

        assert_eq!(loaded.model, Some(Model::R8F64));
        let frame_tiles = tiles(64, 48, loaded.tile, 0);
        assert_eq!(loaded.layers.len(), R8F64_BODY_LAYERS * frame_tiles.len());
    }

    #[test]
    fn a_fixed_plan_runs_every_body_convolution_on_that_candidate() {
        let backend = Backend::open_default(test_device()).expect("a backend should open");
        let task = LoadedPlan {
            width: 64,
            height: 48,
            plan: Some(CnnPlan::fixed(Candidate::TiledGemm32x32)),
        };
        let loaded = backend.build(task);

        assert_eq!(loaded.layers.len(), R8F64_BODY_LAYERS);
        for layer in &loaded.layers {
            assert_eq!(layer.candidate, Candidate::TiledGemm32x32, "{layer:?}");
        }
    }

    /// The code values the supersampler's frame runs on, up to this peak.
    const PEAK: f32 = 65535.0;

    /// The largest error R8F64 at f16 makes against the reference, as a share of full scale.
    const F16_REFERENCE_ERROR: f64 = 5e-4;

    /// How far an f16 run of an F32 frame may stray from its 16-bit twin's luma, in 16-bit codes.
    ///
    /// The F32 frame's codes land a fraction of a code off the twin's, and the f16 feature maps round that
    /// differently, so the two may differ by up to the network's own error.
    const F16_TWIN_CODES: f32 = F16_REFERENCE_ERROR as f32 * PEAK;

    /// A plane of `width` by `height` in `0..=1`, with ripples, a ramp and a step.
    fn rippled(width: u32, height: u32) -> Vec<f32> {
        let mut plane = Vec::new();

        for row in 0..height {
            for column in 0..width {
                let ripple = (column as f32 * 0.9).cos() * (row as f32 * 0.6).sin() * 0.3;
                let ramp = column as f32 / width as f32 * 0.4;
                let step = if row > height / 2 { 0.2 } else { 0.0 };
                plane.push((0.3 + ripple + ramp + step).clamp(0.0, 1.0));
            }
        }

        plane
    }

    /// Loads R8F64 at f16 for `plane`, `width` by `height`, and doubles it, giving the output in `0..=1`.
    struct LoadedFrame {
        plane: Vec<f32>,
        width: u32,
        height: u32,
    }

    impl BuildTask for LoadedFrame {
        type Output = Vec<f32>;

        fn run(self, build: &BuildContext) -> Self::Output {
            let client = build.client();
            let loaded = Supersampler::load(
                STAGE,
                build,
                ModelName::R8f64,
                PrecisionName::F16,
                self.width,
                self.height,
                false,
            );
            let supersampler = loaded.expect("R8F64 loads");
            let context = build.frame_context();
            let codes: Vec<f32> = self.plane.iter().map(|value| value * PEAK).collect();
            let output_bytes = (self.width * self.height * 4) as u64 * size_of::<f32>() as u64;

            let input = client.upload(&codes).expect("the input uploads");
            let output = client.alloc(output_bytes).expect("the output allocates");

            let input_plane = DevicePlane::whole(&input, self.width, self.height);
            let output_plane = DevicePlane::whole(&output, self.width * 2, self.height * 2);

            let ran = supersampler.run(client, &context, input_plane, PEAK, output_plane);
            ran.expect("the frame runs");

            client.read::<f32>(&output).expect("the output reads back")
        }
    }

    #[test]
    fn a_frame_through_the_loaded_supersampler_matches_the_reference() {
        let plane = rippled(24, 20);
        let model = Model::R8F64;
        let builtin = av_toolbox_models::builtin("artcnn", model.file_name());
        let bytes = builtin.expect("R8F64 is built in");
        let parsed = Weights::parse(bytes, model.features(), model.blocks());
        let weights = parsed.expect("the builtin weights parse");
        let expected = reference_artcnn(&plane, 24, 20, &weights);
        let backend = Backend::open_default(test_device()).expect("a backend should open");
        let task = LoadedFrame {
            plane,
            width: 24,
            height: 20,
        };

        let codes = backend.build(task);

        let error = codes
            .iter()
            .zip(&expected)
            .map(|(got, want)| (f64::from(*got) / f64::from(PEAK) - want).abs())
            .fold(0.0, f64::max);
        let fractional = codes.iter().filter(|code| code.fract() != 0.0).count();
        println!("loaded 24x20: largest error {error:e}, {fractional} fractional codes");

        assert!(fractional > 0, "every code was rounded");
        assert!(error <= F16_REFERENCE_ERROR, "{error:e}");
    }

    /// A limited range 4:2:0 frame of `width` by `height` in `sample`.
    fn limited_yuv420(width: u32, height: u32, sample: SampleFormat) -> FrameFormat {
        let layout = FrameLayout::Yuv {
            subsampling: Subsampling::Yuv420,
        };
        let colour = ColourInfo {
            range: ColourRange::Limited,
            ..ColourInfo::default()
        };

        FrameFormat {
            colour,
            ..format(width, height, layout, sample)
        }
    }

    /// Runs one frame through `upscale/artcnn`, built the way a pipeline would, and reads every output plane
    /// back as bytes.
    struct UpscaledFrame {
        filter: Box<dyn Filter>,
        input: FrameFormat,
        planes: Vec<Vec<u8>>,
    }

    impl BuildTask for UpscaledFrame {
        type Output = Vec<Vec<u8>>;

        fn run(mut self, build: &BuildContext) -> Self::Output {
            let mut context = build.frame_context();
            let host = HostPool::new();
            let meta = FrameMeta::at(0);
            let mut frame = host.alloc_frame(&self.input, meta);

            for (channel, bytes) in self.input.channels().iter().zip(&self.planes) {
                let plane = frame
                    .plane_mut(*channel)
                    .expect("the format carries this channel");
                plane.copy_from_slice(bytes);
            }

            let item = HostStreamItem::Frame(frame.freeze());
            let loaded = context.load_host(&item).expect("the frame loads");
            let inputs = Inputs::new(vec![Some(loaded)]);

            self.filter
                .start_of_stream(&mut context)
                .expect("the stream starts");
            let mut emitted = self.filter.process(&mut context, inputs).expect("the frame runs");
            let output = emitted.pop().expect("a frame is emitted");

            self.input
                .channels()
                .iter()
                .map(|channel| {
                    let plane = output.plane(*channel).expect("the output carries this channel");
                    crate::dispatch::read_range::<u8>(build.client(), plane.as_read_range())
                        .expect("the plane reads back")
                })
                .collect()
        }
    }

    /// Upscales `planes` of `input` into F32, and reads every output plane back as 16-bit codes.
    fn upscaled_codes(input: FrameFormat, args: &serde_json::Value, planes: Vec<Vec<u8>>) -> Vec<Vec<f32>> {
        let backend = Backend::open_default(test_device()).expect("a backend should open");
        let mut registry = PipelineRegistry::new();
        crate::register(&mut registry).expect("the filters register");

        let handle = StageHandle::new(1);
        let arguments = [InputArgument::positional(handle, StreamType::Frames)];
        let prepared = registry
            .prepare(StageKind::Filter, STAGE, args, &arguments)
            .expect("the stage prepares");
        let PreparedStage::Filter(prepared) = prepared else {
            panic!("expected a filter");
        };

        let output = FrameFormat {
            sample: SampleFormat::F32,
            ..doubled(&input)
        };
        let input_format = StreamFormat::Frames(input);
        let output_format = StreamFormat::Frames(output);
        let formats = ResolvedFormats::new(vec![Some(input_format)], Some(output_format));
        let built = prepared.build(&backend, &formats).expect("the stage builds");
        let filter = built.into_device().expect("a device filter");

        let task = UpscaledFrame {
            filter,
            input,
            planes,
        };
        let found = backend.build(task);

        output
            .channels()
            .iter()
            .zip(found)
            .map(|(channel, bytes)| {
                let chroma = matches!(channel, Channel::U | Channel::V);
                let codes = FloatCodes::new(16, SampleRange::Limited, chroma);
                let (words, _) = bytes.as_chunks::<4>();
                words
                    .iter()
                    .map(|word| f32::from_le_bytes(*word) * codes.scale + codes.offset)
                    .collect()
            })
            .collect()
    }

    /// Upscales a 16-bit frame and its F32 twin with `args`, giving the largest difference of each plane in
    /// 16-bit codes.
    fn twin_differences(args: serde_json::Value) -> Vec<f32> {
        let sixteen_bit = SampleFormat::U16 {
            depth: BitDepth::SIXTEEN,
        };
        let integer_input = limited_yuv420(24, 20, sixteen_bit);
        let float_input = limited_yuv420(24, 20, SampleFormat::F32);
        let mut integer_planes = Vec::new();
        let mut float_planes = Vec::new();

        for &channel in integer_input.channels() {
            let (width, height) = integer_input
                .channel_dimensions(channel)
                .expect("a listed channel");
            let chroma = matches!(channel, Channel::U | Channel::V);
            let codes = FloatCodes::new(16, SampleRange::Limited, chroma);
            let values: Vec<u16> = rippled(width, height)
                .iter()
                .map(|value| (4096.0 + value * 56064.0).round() as u16)
                .collect();
            let integer_bytes = values.iter().flat_map(|code| code.to_le_bytes()).collect();
            let float_bytes = values
                .iter()
                .map(|code| (f32::from(*code) - codes.offset) / codes.scale)
                .flat_map(|sample| sample.to_le_bytes())
                .collect();
            integer_planes.push(integer_bytes);
            float_planes.push(float_bytes);
        }

        let integer_codes = upscaled_codes(integer_input, &args, integer_planes);
        let float_codes = upscaled_codes(float_input, &args, float_planes);

        let mut largest_per_plane = Vec::new();
        for (integer, float) in integer_codes.iter().zip(&float_codes) {
            let largest = integer
                .iter()
                .zip(float)
                .map(|(integer_code, float_code)| (integer_code - float_code).abs())
                .fold(0.0f32, f32::max);
            largest_per_plane.push(largest);
        }

        println!("{args}: largest difference per plane {largest_per_plane:?} codes");

        largest_per_plane
    }

    #[test]
    fn an_f32_frame_matches_its_sixteen_bit_twin() {
        let largest_per_plane = twin_differences(json!({ "precision": "f32" }));

        for (plane, largest) in largest_per_plane.iter().enumerate() {
            assert!(*largest <= 0.05, "plane {plane} differs by {largest} codes");
        }
    }

    #[test]
    fn an_f32_frame_at_f16_stays_within_the_network_error_of_its_twin() {
        let largest_per_plane = twin_differences(json!({}));

        let [luma, chroma @ ..] = largest_per_plane.as_slice() else {
            panic!("the frame has a luma plane");
        };
        assert!(*luma <= F16_TWIN_CODES, "luma differs by {luma} codes");
        for largest in chroma {
            assert!(*largest <= 0.05, "chroma differs by {largest} codes");
        }
    }
}
