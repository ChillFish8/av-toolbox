use std::io::Write;

use av_denoise_core::avds::{AvdsFrame, AvdsMeta, PlanesMeasured, read_avds};
use av_denoise_core::{ChromaLayout, ChromaSiting, GrainChunk, GrainChunks, SceneGrain};
use av_toolbox_core::{ArtefactData, ArtefactPiece};
use serde_json::json;

use crate::denoise::avd::grain::{
    GRAIN_DATA,
    GrainLog,
    GrainMeta,
    GrainPiece,
    joined_scenes,
    merge_grain_data,
};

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

fn measured_chunk(frames: u32) -> GrainChunk {
    let mut chunk = GrainChunk::empty();
    chunk.frames = frames;
    chunk.frame_tables = vec![5.0, 2.0, 0.3];
    chunk.frame_records = vec![1.0 / 3.0];

    chunk
}

fn valid_sigma_chunk(frames: u32, sigma: f32) -> GrainChunk {
    let mut chunk = GrainChunk::empty();
    chunk.frames = frames;
    chunk.frame_sigma = vec![sigma; frames as usize];

    chunk
}

fn luma_chunks(chunks: Vec<GrainChunk>) -> GrainChunks {
    GrainChunks {
        luma: chunks,
        chroma: Vec::new(),
    }
}

fn piece_of(meta: GrainMeta, scenes: &[SceneGrain]) -> ArtefactPiece {
    let grain = GrainPiece::new(meta, scenes);
    let artefact = grain.to_artefact().expect("encodes");

    ArtefactPiece {
        chunk: Some(0),
        data: artefact.data,
    }
}

fn decode_avds(data: ArtefactData) -> (AvdsMeta, Vec<AvdsFrame>) {
    let ArtefactData::Opaque(bytes) = data else {
        panic!("grain data is opaque");
    };
    let mut file = tempfile::tempfile().expect("a temp file");
    file.write_all(&bytes).expect("writes bytes");

    read_avds(file).expect("decodes avds")
}

#[test]
fn a_piece_round_trips_through_json_to_the_same_chunks() {
    let meta = GrainMeta {
        frame_rate: (24000, 1001),
        bit_depth: Some(10),
        ..default_meta()
    };
    let scenes = vec![SceneGrain {
        first_frame: 48,
        chunks: vec![measured_chunk(24), measured_chunk(6)],
        chroma_chunks: Vec::new(),
    }];
    let piece = piece_of(meta, &scenes);

    let decoded = GrainPiece::from_piece(piece).expect("decodes");

    assert_eq!(decoded.meta(), meta);
    assert_eq!(decoded.into_scenes(), scenes);
}

#[test]
fn a_piece_is_handed_over_as_structured_grain_data() {
    let meta = default_meta();
    let grain = GrainPiece::new(meta, &[]);

    let artefact = grain.to_artefact().expect("encodes");

    assert_eq!(artefact.name, GRAIN_DATA);
    assert_eq!(
        artefact.data,
        ArtefactData::Structured(json!({
            "frame_rate": [25, 1],
            "width": 192,
            "height": 128,
            "bit_depth": 8,
            "subsampling": "420",
            "chroma_siting": "left",
            "planes_measured": "luma,chroma",
            "scenes": []
        }))
    );
}

#[test]
fn the_merge_joins_the_scenes_of_every_piece() {
    let meta = default_meta();
    let later = vec![SceneGrain {
        first_frame: 30,
        chunks: vec![measured_chunk(24)],
        chroma_chunks: Vec::new(),
    }];
    let earlier = vec![SceneGrain {
        first_frame: 0,
        chunks: vec![measured_chunk(24)],
        chroma_chunks: Vec::new(),
    }];
    let pieces = vec![piece_of(meta, &later), piece_of(meta, &earlier)];

    let (joined_meta, scenes) = joined_scenes(pieces).expect("joins");
    let first_frames: Vec<u64> = scenes.iter().map(|scene| scene.first_frame).collect();

    assert_eq!(joined_meta, meta);
    assert_eq!(first_frames, vec![30, 0]);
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
    assert_eq!(rows[0].frame_sigma, Some(0.02));
    assert_eq!(rows[2].frame, 2);
    assert_eq!(rows[2].scene, 1);
    assert!(rows[2].first_of_scene);
    assert_eq!(rows[2].frame_sigma, Some(0.04));
}

#[test]
fn a_piece_that_does_not_decode_is_refused_naming_the_artefact() {
    let piece = ArtefactPiece {
        chunk: None,
        data: ArtefactData::Structured(json!({ "frame_rate": "fast" })),
    };

    let error = merge_grain_data(vec![piece]).expect_err("refused");

    assert!(error.to_string().contains(GRAIN_DATA), "{error}");
}

#[test]
fn an_opaque_piece_is_refused_naming_the_artefact() {
    let piece = ArtefactPiece {
        chunk: None,
        data: ArtefactData::Opaque(b"not json".to_vec()),
    };

    let error = merge_grain_data(vec![piece]).expect_err("refused");

    assert!(error.to_string().contains(GRAIN_DATA), "{error}");
}

#[test]
fn a_scene_starts_at_the_first_frame_seen() {
    let mut log = GrainLog::new(default_meta());

    log.restart();
    log.saw(12);
    log.saw(13);
    log.keep(luma_chunks(vec![measured_chunk(2)]));
    let artefact = log.take_piece().expect("encodes");
    let piece = ArtefactPiece {
        chunk: Some(1),
        data: artefact.data,
    };
    let scenes = GrainPiece::from_piece(piece).expect("decodes").into_scenes();

    assert_eq!(scenes.len(), 1);
    assert_eq!(scenes[0].first_frame, 12);
}

#[test]
fn a_stream_with_no_chunks_keeps_no_scene() {
    let mut log = GrainLog::new(default_meta());

    log.restart();
    log.saw(0);
    log.keep(GrainChunks::default());
    let artefact = log.take_piece().expect("encodes");
    let piece = ArtefactPiece {
        chunk: None,
        data: artefact.data,
    };
    let scenes = GrainPiece::from_piece(piece).expect("decodes").into_scenes();

    assert!(scenes.is_empty());
}

#[test]
fn taking_a_piece_empties_the_log() {
    let mut log = GrainLog::new(default_meta());

    log.restart();
    log.saw(0);
    log.keep(luma_chunks(vec![measured_chunk(2)]));
    log.take_piece().expect("encodes");
    let second = log.take_piece().expect("encodes");
    let piece = ArtefactPiece {
        chunk: None,
        data: second.data,
    };
    let scenes = GrainPiece::from_piece(piece).expect("decodes").into_scenes();

    assert!(scenes.is_empty());
}

#[test]
fn a_restart_starts_a_new_scene_at_its_own_first_frame() {
    let mut log = GrainLog::new(default_meta());

    log.restart();
    log.saw(0);
    log.keep(luma_chunks(vec![measured_chunk(2)]));
    log.restart();
    log.saw(30);
    log.keep(luma_chunks(vec![measured_chunk(2)]));
    let artefact = log.take_piece().expect("encodes");
    let piece = ArtefactPiece {
        chunk: None,
        data: artefact.data,
    };
    let scenes = GrainPiece::from_piece(piece).expect("decodes").into_scenes();
    let first_frames: Vec<u64> = scenes.iter().map(|scene| scene.first_frame).collect();

    assert_eq!(first_frames, vec![0, 30]);
}

#[test]
fn a_piece_with_a_non_finite_statistic_is_refused() {
    let mut chunk = measured_chunk(24);
    chunk.frame_records[0] = f64::NAN;
    let scenes = vec![SceneGrain {
        first_frame: 0,
        chunks: vec![chunk],
        chroma_chunks: Vec::new(),
    }];
    let grain = GrainPiece::new(default_meta(), &scenes);

    let error = grain.to_artefact().expect_err("refused");

    assert!(error.to_string().contains("not finite"), "{error}");
}
