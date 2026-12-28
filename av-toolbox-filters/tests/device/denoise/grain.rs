use std::fs::File;
use std::path::Path;

use av_denoise_core::avds::{AvdsFrame, AvdsMeta, PlanesMeasured, read_avds};
use av_denoise_core::{ChromaLayout, ChromaSiting};
use av_toolbox_core::{Artefact, ArtefactData, ArtefactPiece, Filter, PipelineRegistry, WantedArtefacts};
use av_toolbox_gpu::{
    BuildContext,
    BuildTask,
    ChromaLocation,
    FrameFormat,
    FrameLayout,
    FrameMeta,
    FrameRate,
    SampleFormat,
};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde_json::{Value, json};

use super::{float_of, noisy_clip, yuv420};
use crate::stream::{Input, run_chunk};
use crate::support::{backend, built_filter, frame};

const STAGE: &str = "av-denoise/nl4d";

/// Frames in each scene of [grainy_clip].
const SCENE_LENGTH: u64 = 30;

/// Runs every chunk through one filter, taking its artefacts at the end of each.
struct GrainStream {
    filter: Box<dyn Filter>,
    format: FrameFormat,
    chunks: Vec<Vec<Input>>,
}

impl BuildTask for GrainStream {
    type Output = Vec<Vec<Artefact>>;

    fn run(mut self, build: &BuildContext) -> Self::Output {
        let mut context = build.frame_context();
        let mut taken = Vec::new();

        for chunk in self.chunks {
            let output = float_of(&self.format);
            let formats = (&self.format, &output);
            run_chunk(build, &mut context, self.filter.as_mut(), formats, chunk);

            let artefacts = self
                .filter
                .take_artefacts(&mut context)
                .expect("should hand over");
            taken.push(artefacts);
        }

        taken
    }
}

fn at_25_fps(mut format: FrameFormat) -> FrameFormat {
    format.frame_rate = FrameRate::new(25, 1);
    format
}

fn grain_wanted() -> WantedArtefacts {
    WantedArtefacts::new(vec!["grain_data"])
}

/// Repeatable noise from `seed`, one byte per sample.
fn pattern(seed: u32, samples: usize) -> Vec<u8> {
    let mut state = seed.max(1);
    let mut bytes = Vec::with_capacity(samples);

    for _ in 0..samples {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        bytes.push((state & 0xff) as u8);
    }

    bytes
}

/// Three flat luma bands under fresh grain every frame, swapping sides at every scene, as one chunk per scene.
fn grainy_clip(format: &FrameFormat, scenes: u64) -> Vec<Vec<Input>> {
    let width = format.width as usize;
    let height = format.height as usize;
    let mut chunks = Vec::new();

    for scene in 0..scenes {
        let levels: [i16; 3] = if scene % 2 == 0 {
            [60, 120, 180]
        } else {
            [180, 120, 60]
        };
        let mut chunk = Vec::new();

        for offset in 0..SCENE_LENGTH {
            let index = scene * SCENE_LENGTH + offset;
            let seed = index as u32 * 7919 + 12345;
            let grain = pattern(seed, width * height);
            let luma: Vec<u8> = grain
                .iter()
                .enumerate()
                .map(|(pixel, sample)| {
                    let band = (pixel % width) * 3 / width;
                    let wobble = i16::from(*sample % 9) - 4;
                    (levels[band] + wobble) as u8
                })
                .collect();

            let mut planes = vec![luma];
            for channel in format.channels().iter().skip(1) {
                let samples = format.channel_samples(*channel).unwrap_or(0);
                planes.push(vec![128u8; samples]);
            }

            chunk.push(Input {
                meta: FrameMeta::at(index),
                planes,
            });
        }

        chunks.push(chunk);
    }

    chunks
}

fn run_wanting(
    format: FrameFormat,
    args: Value,
    wanted: &WantedArtefacts,
    chunks: Vec<Vec<Input>>,
) -> Vec<Vec<Artefact>> {
    let backend = backend();
    let output = float_of(&format);
    let mut filter = built_filter(&backend, STAGE, format, output, args);
    filter.wants_artefacts(wanted).expect("accepts");

    let stream = GrainStream {
        filter,
        format,
        chunks,
    };

    backend.build(stream)
}

fn read_avds_version(path: &Path) -> String {
    let file = File::open(path).expect("opens merged avds for metadata");
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).expect("reads parquet metadata");
    let kv_metadata = builder
        .metadata()
        .file_metadata()
        .key_value_metadata()
        .expect("parquet has key-value metadata");

    kv_metadata
        .iter()
        .find(|entry| entry.key == "avds.version")
        .and_then(|entry| entry.value.clone())
        .expect("parquet metadata has avds.version")
}

fn merged_avds(pieces: Vec<ArtefactPiece>) -> (AvdsMeta, Vec<AvdsFrame>, String) {
    let mut registry = PipelineRegistry::new();
    av_toolbox_filters::register(&mut registry).expect("the filters register");
    let info = registry
        .stages()
        .find(|info| info.full_identifier() == STAGE)
        .expect("nl4d is registered");

    let merged = info.artefacts().merge("grain_data", pieces).expect("merges");
    let ArtefactData::File(temp) = merged else {
        panic!("the grain data is backed by a temporary file");
    };

    let version = read_avds_version(temp.path());
    let file = File::open(temp.path()).expect("opens merged avds");
    let (meta, rows) = read_avds(file).expect("the avds file decodes");

    (meta, rows, version)
}

#[test]
fn wanting_grain_data_with_only_chroma_is_refused() {
    let format = at_25_fps(yuv420(64, 32, SampleFormat::U8));
    let backend = backend();
    let mut filter = built_filter(&backend, STAGE, format, format, json!({ "planes": ["u", "v"] }));

    let error = filter.wants_artefacts(&grain_wanted()).expect_err("refused");

    assert!(error.to_string().contains("leave luma out"), "{error}");
}

#[test]
fn wanting_grain_data_without_a_frame_rate_is_refused() {
    let format = yuv420(64, 32, SampleFormat::U8);
    let backend = backend();
    let mut filter = built_filter(&backend, STAGE, format, format, json!({}));

    let error = filter.wants_artefacts(&grain_wanted()).expect_err("refused");

    assert!(error.to_string().contains("frame rate"), "{error}");
}

#[test]
fn grain_data_not_wanted_hands_nothing_over() {
    let format = at_25_fps(yuv420(64, 32, SampleFormat::U8));
    let clip = noisy_clip(&format, 6);
    let nothing = WantedArtefacts::default();

    let taken = run_wanting(format, json!({}), &nothing, vec![clip]);

    assert_eq!(taken, vec![Vec::<Artefact>::new()]);
}

#[test]
fn each_scene_hands_over_a_piece_starting_at_its_first_frame() {
    let format = at_25_fps(yuv420(192, 128, SampleFormat::U8));
    let chunks = grainy_clip(&format, 2);

    let taken = run_wanting(format, json!({}), &grain_wanted(), chunks);

    assert_eq!(taken.len(), 2);

    let mut pieces = Vec::new();
    for (scene, artefacts) in taken.into_iter().enumerate() {
        assert_eq!(artefacts.len(), 1);

        let artefact = artefacts.into_iter().next().expect("one artefact");
        assert_eq!(artefact.name, "grain_data");

        let ArtefactData::File(temp) = &artefact.data else {
            panic!("a piece is backed by a temporary file");
        };
        let first_frame = scene as u64 * SCENE_LENGTH;
        let file = File::open(temp.path()).expect("opens piece avds");
        let (piece_meta, piece_rows) = read_avds(file).expect("decodes piece avds");
        assert_eq!(piece_meta.frame_rate, (25, 1));
        assert_eq!(piece_meta.writer, format!("av-toolbox-piece:{first_frame}"));
        assert_eq!(piece_rows.len(), SCENE_LENGTH as usize);
        assert!(piece_rows[0].table.is_some());
        assert!(piece_rows[0].chroma_table.is_some());

        pieces.push(ArtefactPiece {
            chunk: Some(scene as u64),
            data: artefact.data,
        });
    }

    let (meta, rows, avds_version) = merged_avds(pieces);

    assert_eq!(avds_version, "2.1");
    assert!(meta.writer.starts_with("av-toolbox "), "{}", meta.writer);
    assert_eq!(meta.frame_rate, (25, 1));
    assert_eq!(meta.width, 192);
    assert_eq!(meta.height, 128);
    assert_eq!(meta.bit_depth, Some(8));
    assert_eq!(meta.subsampling, ChromaLayout::Yuv420);
    assert_eq!(meta.chroma_siting, ChromaSiting::Left);
    assert_eq!(meta.planes_measured, PlanesMeasured::LumaChroma);
    assert_eq!(meta.frames, 60);
    assert_eq!(rows.len(), 60);
    assert!(rows[0].table.is_some());
    assert!(rows[0].chroma_table.is_some());
    assert_eq!(rows[0].frame_sigma.as_ref().map(Vec::len), Some(6));
    assert_eq!(rows[0].chroma_sigma.as_ref().map(Vec::len), Some(12));
    assert!(rows[0].frame_calm.is_some());
    assert!(rows[0].removed_grain.is_some());
    assert!(rows[0].chroma_removed_grain.is_some());
    assert!(rows[0].spatial_table.is_some());
    assert!(rows[0].chroma_spatial_table.is_some());
}

#[test]
fn a_grey_clip_exports_luma_only_grain_data() {
    let grey = frame(
        192,
        128,
        FrameLayout::Grey,
        SampleFormat::U8,
        ChromaLocation::Left,
    );
    let format = at_25_fps(grey);
    let chunks = grainy_clip(&format, 1);

    let taken = run_wanting(format, json!({}), &grain_wanted(), chunks);

    assert_eq!(taken.len(), 1);
    assert_eq!(taken[0].len(), 1);

    let artefact = taken
        .into_iter()
        .next()
        .expect("one chunk")
        .into_iter()
        .next()
        .expect("one artefact");
    let piece = ArtefactPiece {
        chunk: Some(0),
        data: artefact.data,
    };
    let (meta, rows, avds_version) = merged_avds(vec![piece]);

    assert_eq!(avds_version, "2.1");
    assert_eq!(meta.width, 192);
    assert_eq!(meta.height, 128);
    assert_eq!(meta.frame_rate, (25, 1));
    assert_eq!(meta.bit_depth, Some(8));
    assert_eq!(meta.subsampling, ChromaLayout::Gray);
    assert_eq!(meta.planes_measured, PlanesMeasured::Luma);
    assert_eq!(meta.frames, 30);
    assert_eq!(rows.len(), 30);
    assert!(rows[0].table.is_some());
    assert!(rows[0].chroma_table.is_none());
    assert_eq!(rows[0].frame_sigma.as_ref().map(Vec::len), Some(6));
    assert!(rows[0].chroma_sigma.is_none());
    assert!(rows[0].frame_calm.is_some());
    assert!(rows[0].removed_grain.is_some());
    assert!(rows[0].spatial_table.is_some());
    assert!(rows[0].chroma_removed_grain.is_none());
    assert!(rows[0].chroma_spatial_table.is_none());
}

#[test]
fn a_long_single_scene_drains_incrementally_past_the_drain_interval() {
    let format = at_25_fps(yuv420(64, 32, SampleFormat::U8));
    let long_scene = noisy_clip(&format, 260);

    let taken = run_wanting(format, json!({}), &grain_wanted(), vec![long_scene]);

    assert_eq!(taken.len(), 1);
    assert_eq!(taken[0].len(), 1);

    let artefact = taken
        .into_iter()
        .next()
        .expect("one chunk")
        .into_iter()
        .next()
        .expect("one artefact");
    let piece = ArtefactPiece {
        chunk: Some(0),
        data: artefact.data,
    };
    let (meta, rows, avds_version) = merged_avds(vec![piece]);

    assert_eq!(avds_version, "2.1");
    assert_eq!(meta.frames, 260);
    assert_eq!(rows.len(), 260);
    assert!(rows[0].first_of_scene);
    assert!(rows.iter().skip(1).all(|row| !row.first_of_scene));
    assert!(rows.iter().all(|row| row.scene == 0));
}
