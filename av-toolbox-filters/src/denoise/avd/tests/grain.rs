use std::fs::File;

use av_denoise_core::avds::{AvdsFrame, AvdsMeta, PlanesMeasured, read_avds};
use av_denoise_core::{ChromaLayout, ChromaSiting, GrainChunk, GrainChunks, SceneGrain};
use av_toolbox_core::{ArtefactData, ArtefactPiece, TempArtefact};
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
