use std::fs::File;
use std::io::BufWriter;
use std::sync::Arc;

use arrow_array::{ArrayRef, BooleanArray, Float32Array, RecordBatch, UInt64Array};
use arrow_schema::{DataType, Field, Schema};
use av_denoise_core::avds::{AvdsFrame, AvdsMeta, PlanesMeasured, read_avds};
use av_denoise_core::{ChromaLayout, ChromaSiting, GrainChunk, GrainChunks, SceneGrain};
use av_toolbox_core::{ArtefactData, ArtefactPiece, TempArtefact};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::{ARROW_SCHEMA_META_KEY, ArrowWriter};
use parquet::file::metadata::KeyValue;
use parquet::file::properties::WriterProperties;
use serde_json::json;

use crate::denoise::avd::grain::{GRAIN_DATA, GrainLog, GrainMeta, PIECE_WRITER_PREFIX, merge_grain_data};

fn default_meta() -> GrainMeta {
    GrainMeta {
        frame_rate: (25, 1),
        width: 192,
        height: 128,
        bit_depth: Some(8),
        subsampling: ChromaLayout::Yuv420,
        chroma_siting: ChromaSiting::Left,
        planes_measured: PlanesMeasured::LumaChroma,
    }
}

const LUMA_SIGMA_LEN: usize = 6;
const CHROMA_SIGMA_LEN: usize = 12;

fn valid_sigma_chunk(frames: u32, sigma: f32) -> GrainChunk {
    let mut chunk = GrainChunk::empty();
    chunk.frames = frames;
    chunk.frame_sigma = vec![sigma; frames as usize * LUMA_SIGMA_LEN];

    chunk
}

fn valid_chroma_sigma_chunk(frames: u32, sigma: f32) -> GrainChunk {
    let mut chunk = GrainChunk::empty();
    chunk.frames = frames;
    chunk.frame_sigma = vec![sigma; frames as usize * CHROMA_SIGMA_LEN];

    chunk
}

fn luma_chunks(chunks: Vec<GrainChunk>) -> GrainChunks {
    GrainChunks {
        luma: chunks,
        chroma: Vec::new(),
    }
}

fn piece_of(meta: GrainMeta, scenes: &[SceneGrain]) -> ArtefactPiece {
    let mut log = GrainLog::new(meta);
    for scene in scenes {
        log.restart().expect("restarts");
        log.saw(scene.first_frame);
        let chunks = GrainChunks {
            luma: scene.chunks.clone(),
            chroma: scene.chroma_chunks.clone(),
        };
        log.keep(chunks).expect("keeps");
    }

    let artefact = log.take_piece().expect("encodes");

    ArtefactPiece {
        chunk: Some(0),
        data: artefact.data,
    }
}

fn decode_avds(data: ArtefactData) -> (AvdsMeta, Vec<AvdsFrame>) {
    let ArtefactData::File(temp) = data else {
        panic!("grain data is backed by a temporary file");
    };
    let file = File::open(temp.path()).expect("opens temp avds");

    read_avds(file).expect("decodes avds")
}

#[test]
fn a_piece_round_trips_through_parquet_to_the_same_rows() {
    let meta = GrainMeta {
        frame_rate: (24000, 1001),
        bit_depth: Some(10),
        ..default_meta()
    };
    let scenes = vec![SceneGrain {
        first_frame: 48,
        chunks: vec![valid_sigma_chunk(24, 0.02), valid_sigma_chunk(6, 0.03)],
        chroma_chunks: Vec::new(),
    }];
    let piece = piece_of(meta, &scenes);

    let (avds_meta, rows) = decode_avds(piece.data);

    assert_eq!(avds_meta.writer, format!("{PIECE_WRITER_PREFIX}48"));
    assert_eq!(avds_meta.frame_rate, (24000, 1001));
    assert_eq!(avds_meta.bit_depth, Some(10));
    assert_eq!(avds_meta.frames, 30);
    assert_eq!(rows.len(), 30);
    assert_eq!(rows[0].frame, 0);
    assert_eq!(rows[0].scene, 0);
    assert!(rows[0].first_of_scene);
    assert_eq!(rows[0].frame_sigma, Some(vec![0.02; LUMA_SIGMA_LEN]));
    assert_eq!(rows[24].frame, 24);
    assert!(!rows[24].first_of_scene);
    assert_eq!(rows[24].frame_sigma, Some(vec![0.03; LUMA_SIGMA_LEN]));
}

#[test]
fn an_empty_piece_is_handed_over_as_a_temp_parquet_file() {
    let meta = default_meta();
    let mut log = GrainLog::new(meta);

    let artefact = log.take_piece().expect("encodes");

    assert_eq!(artefact.name, GRAIN_DATA);
    let (avds_meta, rows) = decode_avds(artefact.data);
    assert_eq!(avds_meta.writer, PIECE_WRITER_PREFIX);
    assert_eq!(avds_meta.frame_rate, (25, 1));
    assert_eq!(avds_meta.width, 192);
    assert_eq!(avds_meta.height, 128);
    assert_eq!(avds_meta.bit_depth, Some(8));
    assert_eq!(avds_meta.subsampling, ChromaLayout::Yuv420);
    assert_eq!(avds_meta.chroma_siting, ChromaSiting::Left);
    assert_eq!(avds_meta.planes_measured, PlanesMeasured::LumaChroma);
    assert_eq!(avds_meta.frames, 0);
    assert!(rows.is_empty());
}

#[test]
fn pieces_at_different_frame_rates_are_refused() {
    let first = default_meta();
    let second = GrainMeta {
        frame_rate: (24, 1),
        ..first
    };
    let pieces = vec![piece_of(first, &[]), piece_of(second, &[])];

    let error = merge_grain_data(pieces).expect_err("refused");

    assert!(error.to_string().contains("frames per second"), "{error}");
}

#[test]
fn pieces_with_different_dimensions_are_refused() {
    let first = default_meta();
    let second = GrainMeta { width: 320, ..first };
    let pieces = vec![piece_of(first, &[]), piece_of(second, &[])];

    let error = merge_grain_data(pieces).expect_err("refused");

    assert!(error.to_string().contains("320x128"), "{error}");
}

#[test]
fn pieces_with_different_measured_planes_are_refused() {
    let first = default_meta();
    let second = GrainMeta {
        planes_measured: PlanesMeasured::Luma,
        ..first
    };
    let pieces = vec![piece_of(first, &[]), piece_of(second, &[])];

    let error = merge_grain_data(pieces).expect_err("refused");

    assert!(error.to_string().contains("measured planes"), "{error}");
}

#[test]
fn pieces_with_no_scenes_merge_to_an_empty_avds_file() {
    let meta = GrainMeta {
        bit_depth: None,
        planes_measured: PlanesMeasured::Luma,
        ..default_meta()
    };
    let pieces = vec![piece_of(meta, &[]), piece_of(meta, &[])];

    let merged = merge_grain_data(pieces).expect("merges");
    let (avds_meta, rows) = decode_avds(merged);

    assert!(
        avds_meta.writer.starts_with("av-toolbox "),
        "{}",
        avds_meta.writer
    );
    assert_eq!(avds_meta.frame_rate, (25, 1));
    assert_eq!(avds_meta.width, 192);
    assert_eq!(avds_meta.height, 128);
    assert_eq!(avds_meta.bit_depth, None);
    assert_eq!(avds_meta.subsampling, ChromaLayout::Yuv420);
    assert_eq!(avds_meta.chroma_siting, ChromaSiting::Left);
    assert_eq!(avds_meta.planes_measured, PlanesMeasured::Luma);
    assert_eq!(avds_meta.frames, 0);
    assert!(rows.is_empty());
}

#[test]
fn pieces_with_scenes_merge_to_an_ordered_avds_file() {
    let meta = default_meta();
    let second_scene = vec![SceneGrain {
        first_frame: 2,
        chunks: vec![valid_sigma_chunk(2, 0.04)],
        chroma_chunks: Vec::new(),
    }];
    let first_scene = vec![SceneGrain {
        first_frame: 0,
        chunks: vec![valid_sigma_chunk(2, 0.02)],
        chroma_chunks: Vec::new(),
    }];
    let pieces = vec![piece_of(meta, &second_scene), piece_of(meta, &first_scene)];

    let merged = merge_grain_data(pieces).expect("merges");
    let (avds_meta, rows) = decode_avds(merged);

    assert_eq!(avds_meta.frames, 4);
    assert_eq!(rows.len(), 4);
    assert_eq!(rows[0].frame, 0);
    assert_eq!(rows[0].scene, 0);
    assert!(rows[0].first_of_scene);
    assert_eq!(rows[0].frame_sigma, Some(vec![0.02; LUMA_SIGMA_LEN]));
    assert_eq!(rows[2].frame, 2);
    assert_eq!(rows[2].scene, 1);
    assert!(rows[2].first_of_scene);
    assert_eq!(rows[2].frame_sigma, Some(vec![0.04; LUMA_SIGMA_LEN]));
}

#[test]
fn empty_pieces_sort_after_measured_pieces_and_contribute_no_rows() {
    let meta = default_meta();
    let measured = vec![SceneGrain {
        first_frame: 10,
        chunks: vec![valid_sigma_chunk(3, 0.05)],
        chroma_chunks: Vec::new(),
    }];
    let pieces = vec![
        piece_of(meta, &[]),
        piece_of(meta, &measured),
        piece_of(meta, &[]),
    ];

    let merged = merge_grain_data(pieces).expect("merges");
    let (avds_meta, rows) = decode_avds(merged);

    assert_eq!(avds_meta.frames, 3);
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0].scene, 0);
    assert!(rows[0].first_of_scene);
}

#[test]
fn a_corrupt_file_piece_is_refused_naming_the_artefact() {
    let temp = tempfile::NamedTempFile::new().expect("a temp file");
    std::fs::write(temp.path(), b"not parquet").expect("writes bytes");
    let piece = ArtefactPiece {
        chunk: None,
        data: ArtefactData::File(TempArtefact::new(temp.into_temp_path())),
    };

    let error = merge_grain_data(vec![piece]).expect_err("refused");

    assert!(error.to_string().contains(GRAIN_DATA), "{error}");
}

#[test]
fn a_non_file_piece_is_refused_naming_the_artefact() {
    let structured = ArtefactPiece {
        chunk: None,
        data: ArtefactData::Structured(json!({ "frame_rate": "fast" })),
    };
    let opaque = ArtefactPiece {
        chunk: None,
        data: ArtefactData::Opaque(b"not parquet".to_vec()),
    };

    let first_error = merge_grain_data(vec![structured]).expect_err("structured refused");
    let second_error = merge_grain_data(vec![opaque]).expect_err("opaque refused");

    assert!(first_error.to_string().contains(GRAIN_DATA), "{first_error}");
    assert!(second_error.to_string().contains(GRAIN_DATA), "{second_error}");
}

#[test]
fn a_scene_starts_at_the_first_frame_seen() {
    let mut log = GrainLog::new(default_meta());

    log.restart().expect("restarts");
    log.saw(12);
    log.saw(13);
    log.keep(luma_chunks(vec![valid_sigma_chunk(2, 0.02)]))
        .expect("keeps");
    let artefact = log.take_piece().expect("encodes");
    let (meta, rows) = decode_avds(artefact.data);

    assert_eq!(meta.writer, format!("{PIECE_WRITER_PREFIX}12"));
    assert_eq!(rows.len(), 2);
}

#[test]
fn a_stream_with_no_chunks_keeps_no_scene() {
    let mut log = GrainLog::new(default_meta());

    log.restart().expect("restarts");
    log.saw(0);
    log.keep(GrainChunks::default()).expect("keeps");
    let artefact = log.take_piece().expect("encodes");
    let (meta, rows) = decode_avds(artefact.data);

    assert_eq!(meta.writer, PIECE_WRITER_PREFIX);
    assert!(rows.is_empty());
}

#[test]
fn taking_a_piece_empties_the_log() {
    let mut log = GrainLog::new(default_meta());

    log.restart().expect("restarts");
    log.saw(0);
    log.keep(luma_chunks(vec![valid_sigma_chunk(2, 0.02)]))
        .expect("keeps");
    log.take_piece().expect("encodes");
    let second = log.take_piece().expect("encodes");
    let (meta, rows) = decode_avds(second.data);

    assert_eq!(meta.writer, PIECE_WRITER_PREFIX);
    assert!(rows.is_empty());
}

#[test]
fn a_restart_starts_a_new_scene_at_its_own_first_frame() {
    let mut log = GrainLog::new(default_meta());

    log.restart().expect("restarts");
    log.saw(0);
    log.keep(luma_chunks(vec![valid_sigma_chunk(2, 0.02)]))
        .expect("keeps");
    log.restart().expect("restarts");
    log.saw(30);
    log.keep(luma_chunks(vec![valid_sigma_chunk(2, 0.04)]))
        .expect("keeps");
    let artefact = log.take_piece().expect("encodes");
    let (meta, rows) = decode_avds(artefact.data);

    assert_eq!(meta.writer, format!("{PIECE_WRITER_PREFIX}0"));
    assert_eq!(rows.len(), 4);
    assert_eq!(rows[0].scene, 0);
    assert!(rows[0].first_of_scene);
    assert_eq!(rows[1].scene, 0);
    assert!(!rows[1].first_of_scene);
    assert_eq!(rows[2].scene, 1);
    assert!(rows[2].first_of_scene);
    assert_eq!(rows[3].scene, 1);
    assert!(!rows[3].first_of_scene);
}

#[test]
fn a_piece_with_a_non_finite_statistic_is_refused() {
    let mut chunk = valid_sigma_chunk(24, 0.02);
    chunk.frame_sigma[0] = f32::NAN;
    let mut log = GrainLog::new(default_meta());
    log.restart().expect("restarts");
    log.saw(0);

    let error = log.keep(luma_chunks(vec![chunk])).expect_err("refused");

    assert!(error.to_string().contains("not finite"), "{error}");
}

#[test]
fn incremental_keeps_within_one_scene_mark_only_the_first_row_as_first_of_scene() {
    let meta = GrainMeta {
        planes_measured: PlanesMeasured::Luma,
        ..default_meta()
    };
    let mut log = GrainLog::new(meta);
    log.restart().expect("restarts");
    log.saw(100);
    log.keep(luma_chunks(vec![valid_sigma_chunk(24, 0.01)]))
        .expect("keeps first");
    log.keep(luma_chunks(vec![valid_sigma_chunk(24, 0.02)]))
        .expect("keeps second");

    let artefact = log.take_piece().expect("encodes");
    let (avds_meta, rows) = decode_avds(artefact.data);

    assert_eq!(avds_meta.writer, format!("{PIECE_WRITER_PREFIX}100"));
    assert_eq!(rows.len(), 48);
    assert!(rows[0].first_of_scene);
    assert!(rows.iter().skip(1).all(|row| !row.first_of_scene));
    assert!(rows.iter().all(|row| row.scene == 0));
}

#[test]
fn luma_and_chroma_sigma_chunks_round_trip_and_merge() {
    let meta = default_meta();
    let scenes = vec![SceneGrain {
        first_frame: 0,
        chunks: vec![valid_sigma_chunk(4, 0.02)],
        chroma_chunks: vec![valid_chroma_sigma_chunk(4, 0.01)],
    }];
    let piece = piece_of(meta, &scenes);

    let merged = merge_grain_data(vec![piece]).expect("merges");
    let (avds_meta, rows) = decode_avds(merged);

    assert_eq!(avds_meta.frames, 4);
    assert_eq!(rows.len(), 4);
    assert_eq!(rows[0].frame_sigma, Some(vec![0.02; LUMA_SIGMA_LEN]));
    assert_eq!(rows[0].chroma_sigma, Some(vec![0.01; CHROMA_SIGMA_LEN]));
}

const LUMA_CALM_LEN: usize = 1;
const LUMA_REMOVED_LEN: usize = 48;
const CHROMA_REMOVED_LEN: usize = 96;
const LUMA_SPATIAL_LEN: usize = 752;
const CHROMA_SPATIAL_LEN: usize = 1504;

const V2_0_COLUMN_COUNT: usize = 23;
const V2_1_COLUMN_COUNT: usize = 39;

const V2_1_ONLY_COLUMNS: &[&str] = &[
    "frame_calm",
    "removed_grain_count",
    "removed_grain_sum",
    "removed_grain_sum_sq",
    "chroma_removed_grain_cb_count",
    "chroma_removed_grain_cb_sum",
    "chroma_removed_grain_cb_sum_sq",
    "chroma_removed_grain_cr_count",
    "chroma_removed_grain_cr_sum",
    "chroma_removed_grain_cr_sum_sq",
    "spatial_table_lag_sums",
    "spatial_table_pixels",
    "chroma_spatial_table_cb_lag_sums",
    "chroma_spatial_table_cb_pixels",
    "chroma_spatial_table_cr_lag_sums",
    "chroma_spatial_table_cr_pixels",
];

fn valid_v2_1_luma_chunk(frames: u32, base: f32) -> GrainChunk {
    let mut chunk = valid_sigma_chunk(frames, base);
    chunk.frame_calm = vec![base + 0.1; frames as usize * LUMA_CALM_LEN];
    chunk.frame_removed = vec![base + 0.2; frames as usize * LUMA_REMOVED_LEN];
    chunk.frame_spatial_tables = vec![base + 0.3; frames as usize * LUMA_SPATIAL_LEN];

    chunk
}

fn valid_v2_1_chroma_chunk(frames: u32, base: f32) -> GrainChunk {
    let mut chunk = valid_chroma_sigma_chunk(frames, base);
    chunk.frame_removed = vec![base + 0.4; frames as usize * CHROMA_REMOVED_LEN];
    chunk.frame_spatial_tables = vec![base + 0.5; frames as usize * CHROMA_SPATIAL_LEN];

    chunk
}

fn inspect_parquet(data: &ArtefactData) -> (Arc<Schema>, Vec<RecordBatch>, Vec<KeyValue>) {
    let ArtefactData::File(temp) = data else {
        panic!("grain data is backed by a temporary file");
    };
    let file = File::open(temp.path()).expect("opens temp avds");
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).expect("opens parquet reader");
    let schema = builder.schema().clone();
    let metadata = builder
        .metadata()
        .file_metadata()
        .key_value_metadata()
        .cloned()
        .unwrap_or_default();
    let reader = builder.build().expect("builds parquet reader");
    let batches = reader
        .collect::<Result<Vec<_>, _>>()
        .expect("reads parquet batches");

    (schema, batches, metadata)
}

fn kv_value<'a>(metadata: &'a [KeyValue], key: &str) -> Option<&'a str> {
    metadata
        .iter()
        .find(|pair| pair.key == key)
        .and_then(|pair| pair.value.as_deref())
}

fn write_custom_piece(
    schema: Arc<Schema>,
    batches: &[RecordBatch],
    metadata: Vec<KeyValue>,
) -> ArtefactPiece {
    let filtered = metadata
        .into_iter()
        .filter(|pair| pair.key != ARROW_SCHEMA_META_KEY)
        .collect();
    let props = WriterProperties::builder()
        .set_key_value_metadata(Some(filtered))
        .build();
    let temp = tempfile::Builder::new()
        .prefix("avtb-grain-test-")
        .suffix(".avds")
        .tempfile()
        .expect("creates temp avds");
    let buffered = BufWriter::new(temp);
    let mut writer = ArrowWriter::try_new(buffered, schema, Some(props)).expect("creates arrow writer");
    for batch in batches {
        writer.write(batch).expect("writes batch");
    }

    let buffered = writer.into_inner().expect("finishes arrow writer");
    let temp_file = buffered.into_inner().expect("flushes buf writer");

    ArtefactPiece {
        chunk: Some(0),
        data: ArtefactData::File(TempArtefact::new(temp_file.into_temp_path())),
    }
}

fn replace_version_kv(metadata: Vec<KeyValue>, version: Option<&str>) -> Vec<KeyValue> {
    let mut updated: Vec<KeyValue> = metadata
        .into_iter()
        .filter(|pair| pair.key != "avds.version")
        .collect();
    if let Some(value) = version {
        updated.push(KeyValue::new("avds.version".to_owned(), value.to_owned()));
    }

    updated
}

fn synthesize_v2_0_piece(source: &ArtefactPiece, version: &str) -> ArtefactPiece {
    let (schema, batches, metadata) = inspect_parquet(&source.data);
    let kept_indices: Vec<usize> = schema
        .fields()
        .iter()
        .enumerate()
        .filter(|(_, field)| !V2_1_ONLY_COLUMNS.contains(&field.name().as_str()))
        .map(|(index, _)| index)
        .collect();
    assert_eq!(kept_indices.len(), V2_0_COLUMN_COUNT);

    let v2_0_fields: Vec<Arc<Field>> = kept_indices
        .iter()
        .map(|&index| Arc::clone(&schema.fields()[index]))
        .collect();
    let v2_0_schema = Arc::new(Schema::new(v2_0_fields));

    let v2_0_batches: Vec<RecordBatch> = batches
        .iter()
        .map(|batch| {
            let columns: Vec<ArrayRef> = kept_indices
                .iter()
                .map(|&index| Arc::clone(batch.column(index)))
                .collect();
            RecordBatch::try_new(Arc::clone(&v2_0_schema), columns).expect("builds v2.0 batch")
        })
        .collect();

    let v2_0_metadata = replace_version_kv(metadata, Some(version));

    write_custom_piece(v2_0_schema, &v2_0_batches, v2_0_metadata)
}

#[test]
fn v2_1_grain_chunks_round_trip_and_merge_preserving_all_fields_and_version() {
    let meta = default_meta();
    let scenes = vec![SceneGrain {
        first_frame: 0,
        chunks: vec![valid_v2_1_luma_chunk(3, 0.25)],
        chroma_chunks: vec![valid_v2_1_chroma_chunk(3, 0.5)],
    }];
    let piece = piece_of(meta, &scenes);

    let merged = merge_grain_data(vec![piece]).expect("merges v2.1 piece");
    let (schema, _, metadata) = inspect_parquet(&merged);
    assert_eq!(schema.fields().len(), V2_1_COLUMN_COUNT);
    assert_eq!(kv_value(&metadata, "avds.version"), Some("2.1"));

    let (avds_meta, rows) = decode_avds(merged);
    assert_eq!(avds_meta.frames, 3);
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0].frame_calm, Some(vec![0.35; LUMA_CALM_LEN]));
    assert_eq!(rows[0].removed_grain, Some(vec![0.45; LUMA_REMOVED_LEN]));
    assert_eq!(rows[0].chroma_removed_grain, Some(vec![0.9; CHROMA_REMOVED_LEN]));
    assert_eq!(rows[0].spatial_table, Some(vec![0.55; LUMA_SPATIAL_LEN]));
    assert_eq!(rows[0].chroma_spatial_table, Some(vec![1.0; CHROMA_SPATIAL_LEN]));
}

#[test]
fn non_finite_values_in_v2_1_chunk_fields_are_refused() {
    let bad_chunks = [
        ("frame_calm NaN", {
            let mut chunk = valid_v2_1_luma_chunk(2, 0.1);
            chunk.frame_calm[0] = f32::NAN;
            chunk
        }),
        ("frame_calm INFINITY", {
            let mut chunk = valid_v2_1_luma_chunk(2, 0.1);
            chunk.frame_calm[1] = f32::INFINITY;
            chunk
        }),
        ("frame_removed NaN", {
            let mut chunk = valid_v2_1_luma_chunk(2, 0.1);
            chunk.frame_removed[0] = f32::NAN;
            chunk
        }),
        ("frame_removed INFINITY", {
            let mut chunk = valid_v2_1_luma_chunk(2, 0.1);
            chunk.frame_removed[LUMA_REMOVED_LEN] = f32::INFINITY;
            chunk
        }),
        ("frame_spatial_tables NaN", {
            let mut chunk = valid_v2_1_luma_chunk(2, 0.1);
            chunk.frame_spatial_tables[0] = f32::NAN;
            chunk
        }),
        ("frame_spatial_tables INFINITY", {
            let mut chunk = valid_v2_1_luma_chunk(2, 0.1);
            chunk.frame_spatial_tables[LUMA_SPATIAL_LEN] = f32::INFINITY;
            chunk
        }),
        ("frame_records NaN", {
            let mut chunk = valid_v2_1_luma_chunk(2, 0.1);
            chunk.frame_records = vec![f64::NAN];
            chunk
        }),
    ];

    for (label, chunk) in bad_chunks {
        let mut log = GrainLog::new(default_meta());
        log.restart().expect("restarts");
        log.saw(0);

        let error = log
            .keep(luma_chunks(vec![chunk]))
            .expect_err("non-finite chunk refused");
        assert!(
            error.to_string().contains("not finite"),
            "{label}: unexpected error {error}"
        );
    }
}

#[test]
fn v2_0_pieces_merge_preserving_v2_0_version_and_tie_break_2_0_over_2() {
    let meta = default_meta();
    let first_raw = piece_of(
        meta,
        &[SceneGrain {
            first_frame: 0,
            chunks: vec![valid_sigma_chunk(2, 0.02)],
            chroma_chunks: Vec::new(),
        }],
    );
    let second_raw = piece_of(
        meta,
        &[SceneGrain {
            first_frame: 2,
            chunks: vec![valid_sigma_chunk(2, 0.04)],
            chroma_chunks: Vec::new(),
        }],
    );

    let first_v2 = synthesize_v2_0_piece(&first_raw, "2");
    let second_v2 = synthesize_v2_0_piece(&second_raw, "2");
    let merged = merge_grain_data(vec![first_v2, second_v2]).expect("merges v2.0 pieces");

    let (schema, _, metadata) = inspect_parquet(&merged);
    assert_eq!(schema.fields().len(), V2_0_COLUMN_COUNT);
    assert_eq!(kv_value(&metadata, "avds.version"), Some("2"));

    let (avds_meta, rows) = decode_avds(merged);
    assert_eq!(avds_meta.frames, 4);
    assert_eq!(rows.len(), 4);
    assert_eq!(rows[0].frame_sigma, Some(vec![0.02; LUMA_SIGMA_LEN]));
    assert_eq!(rows[2].frame_sigma, Some(vec![0.04; LUMA_SIGMA_LEN]));
    assert!(rows.iter().all(|row| row.frame_calm.is_none()));
    assert!(rows.iter().all(|row| row.removed_grain.is_none()));
    assert!(rows.iter().all(|row| row.chroma_removed_grain.is_none()));
    assert!(rows.iter().all(|row| row.spatial_table.is_none()));
    assert!(rows.iter().all(|row| row.chroma_spatial_table.is_none()));

    let tie_first = synthesize_v2_0_piece(&first_raw, "2");
    let tie_second = synthesize_v2_0_piece(&second_raw, "2.0");
    let merged_tie = merge_grain_data(vec![tie_first, tie_second]).expect("merges 2 and 2.0");
    let (_, _, tie_metadata) = inspect_parquet(&merged_tie);
    assert_eq!(kv_value(&tie_metadata, "avds.version"), Some("2.0"));
}

#[test]
fn mixed_v2_0_and_v2_1_pieces_merge_to_v2_1_in_either_order() {
    let meta = default_meta();
    let v2_0_source = piece_of(
        meta,
        &[SceneGrain {
            first_frame: 0,
            chunks: vec![valid_sigma_chunk(2, 0.02)],
            chroma_chunks: Vec::new(),
        }],
    );
    let v2_1_source_a = piece_of(
        meta,
        &[SceneGrain {
            first_frame: 2,
            chunks: vec![valid_v2_1_luma_chunk(2, 0.25)],
            chroma_chunks: vec![valid_v2_1_chroma_chunk(2, 0.5)],
        }],
    );
    let v2_1_source_b = piece_of(
        meta,
        &[SceneGrain {
            first_frame: 2,
            chunks: vec![valid_v2_1_luma_chunk(2, 0.25)],
            chroma_chunks: vec![valid_v2_1_chroma_chunk(2, 0.5)],
        }],
    );

    let cases = [
        (
            "v2.0 then v2.1",
            vec![synthesize_v2_0_piece(&v2_0_source, "2"), v2_1_source_a],
        ),
        (
            "v2.1 then v2.0",
            vec![v2_1_source_b, synthesize_v2_0_piece(&v2_0_source, "2")],
        ),
    ];

    for (label, pieces) in cases {
        let merged = merge_grain_data(pieces).expect("merges mixed v2.0 and v2.1");
        let (schema, _, metadata) = inspect_parquet(&merged);
        assert_eq!(schema.fields().len(), V2_1_COLUMN_COUNT, "{label}");
        assert_eq!(kv_value(&metadata, "avds.version"), Some("2.1"), "{label}");

        let (avds_meta, rows) = decode_avds(merged);
        assert_eq!(avds_meta.frames, 4, "{label}");
        assert_eq!(rows.len(), 4, "{label}");

        assert_eq!(rows[0].frame_sigma, Some(vec![0.02; LUMA_SIGMA_LEN]), "{label}");
        assert!(rows[0].frame_calm.is_none(), "{label}");
        assert!(rows[0].removed_grain.is_none(), "{label}");
        assert!(rows[0].chroma_removed_grain.is_none(), "{label}");
        assert!(rows[0].spatial_table.is_none(), "{label}");
        assert!(rows[0].chroma_spatial_table.is_none(), "{label}");

        assert_eq!(rows[2].frame_calm, Some(vec![0.35; LUMA_CALM_LEN]), "{label}");
        assert_eq!(
            rows[2].removed_grain,
            Some(vec![0.45; LUMA_REMOVED_LEN]),
            "{label}"
        );
        assert_eq!(
            rows[2].chroma_removed_grain,
            Some(vec![0.9; CHROMA_REMOVED_LEN]),
            "{label}"
        );
        assert_eq!(
            rows[2].spatial_table,
            Some(vec![0.55; LUMA_SPATIAL_LEN]),
            "{label}"
        );
        assert_eq!(
            rows[2].chroma_spatial_table,
            Some(vec![1.0; CHROMA_SPATIAL_LEN]),
            "{label}"
        );
    }
}

#[test]
fn mixed_schema_merge_unifies_shared_measurement_nullability() {
    let meta = default_meta();
    let first_raw = piece_of(
        meta,
        &[SceneGrain {
            first_frame: 0,
            chunks: vec![valid_sigma_chunk(2, 0.02)],
            chroma_chunks: Vec::new(),
        }],
    );
    let mut no_sigma_chunk = GrainChunk::empty();
    no_sigma_chunk.frames = 2;
    let piece1 = piece_of(
        meta,
        &[SceneGrain {
            first_frame: 2,
            chunks: vec![no_sigma_chunk],
            chroma_chunks: Vec::new(),
        }],
    );

    let (schema0, batches0, meta0) = inspect_parquet(&first_raw.data);
    let sigma_idx = schema0
        .index_of("frame_sigma")
        .expect("frame_sigma column exists");

    let non_null_fields: Vec<Arc<Field>> = schema0
        .fields()
        .iter()
        .enumerate()
        .map(|(index, field)| {
            if index == sigma_idx {
                Arc::new(field.as_ref().clone().with_nullable(false))
            } else {
                Arc::clone(field)
            }
        })
        .collect();
    let non_null_schema = Arc::new(Schema::new(non_null_fields));
    let non_null_batches: Vec<RecordBatch> = batches0
        .iter()
        .map(|batch| {
            RecordBatch::try_new(Arc::clone(&non_null_schema), batch.columns().to_vec())
                .expect("builds non-null frame_sigma batch")
        })
        .collect();
    let piece0 = write_custom_piece(non_null_schema, &non_null_batches, meta0);

    let merged = merge_grain_data(vec![piece0, piece1]).expect("unifies nullability");
    let (merged_schema, _, _) = inspect_parquet(&merged);
    assert!(
        merged_schema
            .field_with_name("frame_sigma")
            .expect("frame_sigma field")
            .is_nullable()
    );

    let (_, rows) = decode_avds(merged);
    assert_eq!(rows.len(), 4);
    assert_eq!(rows[0].frame_sigma, Some(vec![0.02; LUMA_SIGMA_LEN]));
    assert_eq!(rows[2].frame_sigma, None);
}

#[test]
fn invalid_avds_version_or_corrupt_schema_pieces_are_refused() {
    let meta = default_meta();
    let base = piece_of(
        meta,
        &[SceneGrain {
            first_frame: 0,
            chunks: vec![valid_sigma_chunk(2, 0.02)],
            chroma_chunks: Vec::new(),
        }],
    );
    let (base_schema, base_batches, base_metadata) = inspect_parquet(&base.data);

    let bad_versions = [
        None,
        Some("1"),
        Some("3"),
        Some("2."),
        Some("2.abc"),
        Some("2.1.0"),
    ];
    for version in bad_versions {
        let piece = write_custom_piece(
            Arc::clone(&base_schema),
            &base_batches,
            replace_version_kv(base_metadata.clone(), version),
        );
        let error = merge_grain_data(vec![piece]).expect_err("bad version refused");
        assert!(
            error.to_string().contains(GRAIN_DATA),
            "version {version:?}: {error}"
        );
    }

    // Nullable first_of_scene column containing a null row.
    let nullable_first_schema = Arc::new(Schema::new(vec![
        Field::new("frame", DataType::UInt64, false),
        Field::new("scene", DataType::UInt64, false),
        Field::new("first_of_scene", DataType::Boolean, true),
    ]));
    let nullable_first_batch = RecordBatch::try_new(
        Arc::clone(&nullable_first_schema),
        vec![
            Arc::new(UInt64Array::from(vec![0u64, 1])),
            Arc::new(UInt64Array::from(vec![0u64, 0])),
            Arc::new(BooleanArray::from(vec![Some(true), None])),
        ],
    )
    .expect("builds nullable first_of_scene batch");
    let nullable_first_piece = write_custom_piece(
        nullable_first_schema,
        &[nullable_first_batch],
        base_metadata.clone(),
    );
    let error = merge_grain_data(vec![nullable_first_piece]).expect_err("nullable first_of_scene refused");
    assert!(error.to_string().contains(GRAIN_DATA), "{error}");

    // Conflicting DataType on a shared measurement column.
    let conflict_schema = Arc::new(Schema::new(vec![
        Field::new("frame", DataType::UInt64, false),
        Field::new("scene", DataType::UInt64, false),
        Field::new("first_of_scene", DataType::Boolean, false),
        Field::new("frame_calm", DataType::UInt64, true),
    ]));
    let conflict_batch = RecordBatch::try_new(
        Arc::clone(&conflict_schema),
        vec![
            Arc::new(UInt64Array::from(vec![0u64])),
            Arc::new(UInt64Array::from(vec![0u64])),
            Arc::new(BooleanArray::from(vec![true])),
            Arc::new(UInt64Array::from(vec![1u64])),
        ],
    )
    .expect("builds conflicting column batch");
    let conflict_piece = write_custom_piece(conflict_schema, &[conflict_batch], base_metadata.clone());
    let valid_piece = piece_of(
        meta,
        &[SceneGrain {
            first_frame: 2,
            chunks: vec![valid_sigma_chunk(1, 0.02)],
            chroma_chunks: Vec::new(),
        }],
    );
    let error = merge_grain_data(vec![valid_piece, conflict_piece]).expect_err("type conflict refused");
    assert!(error.to_string().contains(GRAIN_DATA), "{error}");

    // Missing non-nullable measurement column in one piece.
    let non_null_extra_schema = Arc::new(Schema::new(vec![
        Field::new("frame", DataType::UInt64, false),
        Field::new("scene", DataType::UInt64, false),
        Field::new("first_of_scene", DataType::Boolean, false),
        Field::new("required_metric", DataType::Float32, false),
    ]));
    let non_null_extra_batch = RecordBatch::try_new(
        Arc::clone(&non_null_extra_schema),
        vec![
            Arc::new(UInt64Array::from(vec![0u64])),
            Arc::new(UInt64Array::from(vec![0u64])),
            Arc::new(BooleanArray::from(vec![true])),
            Arc::new(Float32Array::from(vec![1.0f32])),
        ],
    )
    .expect("builds required_metric batch");
    let piece_with_required = write_custom_piece(
        non_null_extra_schema,
        &[non_null_extra_batch],
        base_metadata.clone(),
    );
    let piece_without_required = piece_of(
        meta,
        &[SceneGrain {
            first_frame: 2,
            chunks: vec![valid_sigma_chunk(1, 0.02)],
            chroma_chunks: Vec::new(),
        }],
    );
    let error = merge_grain_data(vec![piece_with_required, piece_without_required])
        .expect_err("missing non-nullable column refused");
    assert!(error.to_string().contains(GRAIN_DATA), "{error}");
}
