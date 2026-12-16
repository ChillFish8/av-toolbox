use std::fmt::Display;

use av_denoise_core::avds::{AvdsMeta, PlanesMeasured, rows_from_scenes, write_avds};
use av_denoise_core::{ChromaLayout, ChromaSiting, GrainChunk, GrainChunks, SceneGrain};
use av_toolbox_core::{Artefact, ArtefactData, ArtefactDecl, ArtefactPiece, StageError};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::args::{AvdArgs, Nl4dArgs};

/// The name `av-denoise/nl4d` hands its grain data over under.
pub(crate) const GRAIN_DATA: &str = "grain_data";

/// Grain measurements collected by NL4D, stored in the `.avds` Parquet format.
const GRAIN_DATA_DECL: ArtefactDecl = ArtefactDecl::opaque(
    GRAIN_DATA,
    "avds",
    "Grain measurements NL4D collected while denoising, stored in the .avds Parquet format. Its entries follow \
     the frame numbers and frame rate this stage sees, so a later stage that drops frames or changes the rate \
     shifts the data off the encoded video.",
);

/// The artefacts `av-denoise/nl4d` declares.
pub(crate) const ARTEFACTS: &[ArtefactDecl] = &[GRAIN_DATA_DECL];

const STAGE: &str = Nl4dArgs::STAGE;

fn unreadable_piece(error: impl Display) -> StageError {
    let message = format!("{STAGE} could not read a piece of {GRAIN_DATA}: {error}");

    StageError::msg(message)
}

fn unwritable_piece(error: serde_json::Error) -> StageError {
    let message = format!("{STAGE} could not write a piece of {GRAIN_DATA}: {error}");

    StageError::msg(message)
}

fn mixed_meta(first: GrainMeta, second: GrainMeta) -> StageError {
    let message = if first.frame_rate != second.frame_rate {
        format!(
            "{STAGE} was handed {GRAIN_DATA} pieces at {}/{} and {}/{} frames per second",
            first.frame_rate.0, first.frame_rate.1, second.frame_rate.0, second.frame_rate.1
        )
    } else if (first.width, first.height) != (second.width, second.height) {
        format!(
            "{STAGE} was handed {GRAIN_DATA} pieces at {}x{} and {}x{}",
            first.width, first.height, second.width, second.height
        )
    } else if first.bit_depth != second.bit_depth {
        format!(
            "{STAGE} was handed {GRAIN_DATA} pieces with differing bit depths ({:?} and {:?})",
            first.bit_depth, second.bit_depth
        )
    } else if first.subsampling != second.subsampling {
        format!(
            "{STAGE} was handed {GRAIN_DATA} pieces with differing subsampling ({} and {})",
            subsampling_name(first.subsampling),
            subsampling_name(second.subsampling)
        )
    } else if first.chroma_siting != second.chroma_siting {
        format!(
            "{STAGE} was handed {GRAIN_DATA} pieces with differing chroma siting ({} and {})",
            siting_name(first.chroma_siting),
            siting_name(second.chroma_siting)
        )
    } else {
        format!(
            "{STAGE} was handed {GRAIN_DATA} pieces with differing measured planes ({} and {})",
            first.planes_measured.name(),
            second.planes_measured.name()
        )
    };

    StageError::msg(message)
}

fn non_finite_statistics() -> StageError {
    let message = format!("{STAGE} measured grain statistics that are not finite numbers");

    StageError::msg(message)
}

fn no_pieces() -> StageError {
    let message = format!("{STAGE} was handed no pieces of {GRAIN_DATA} to merge");

    StageError::msg(message)
}

fn avds_error(error: impl Display) -> StageError {
    let message = format!("{STAGE} could not build {GRAIN_DATA}: {error}");

    StageError::msg(message)
}

fn subsampling_name(layout: ChromaLayout) -> &'static str {
    match layout {
        ChromaLayout::Gray => "400",
        ChromaLayout::Yuv420 => "420",
        ChromaLayout::Yuv422 => "422",
        ChromaLayout::Yuv444 => "444",
    }
}

fn subsampling_from_name(name: &str) -> Option<ChromaLayout> {
    match name {
        "400" => Some(ChromaLayout::Gray),
        "420" => Some(ChromaLayout::Yuv420),
        "422" => Some(ChromaLayout::Yuv422),
        "444" => Some(ChromaLayout::Yuv444),
        _ => None,
    }
}

fn siting_name(siting: ChromaSiting) -> &'static str {
    match siting {
        ChromaSiting::Left => "left",
        ChromaSiting::Center => "center",
        ChromaSiting::TopLeft => "top_left",
        ChromaSiting::Unknown => "unknown",
    }
}

fn siting_from_name(name: &str) -> Option<ChromaSiting> {
    match name {
        "left" => Some(ChromaSiting::Left),
        "center" => Some(ChromaSiting::Center),
        "top_left" => Some(ChromaSiting::TopLeft),
        "unknown" => Some(ChromaSiting::Unknown),
        _ => None,
    }
}

mod serde_subsampling {
    use super::*;

    pub(super) fn serialize<S: Serializer>(layout: &ChromaLayout, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(subsampling_name(*layout))
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<ChromaLayout, D::Error> {
        let name = String::deserialize(deserializer)?;

        subsampling_from_name(&name)
            .ok_or_else(|| serde::de::Error::custom(format!("unknown subsampling {name}")))
    }
}

mod serde_siting {
    use super::*;

    pub(super) fn serialize<S: Serializer>(siting: &ChromaSiting, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(siting_name(*siting))
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<ChromaSiting, D::Error> {
        let name = String::deserialize(deserializer)?;

        siting_from_name(&name)
            .ok_or_else(|| serde::de::Error::custom(format!("unknown chroma siting {name}")))
    }
}

mod serde_planes {
    use super::*;

    pub(super) fn serialize<S: Serializer>(
        planes: &PlanesMeasured,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(planes.name())
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<PlanesMeasured, D::Error> {
        let name = String::deserialize(deserializer)?;

        PlanesMeasured::from_name(&name)
            .ok_or_else(|| serde::de::Error::custom(format!("unknown planes measured {name}")))
    }
}

/// The stream metadata carried alongside each grain piece for `.avds` output.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Serialize, Deserialize)]
pub(crate) struct GrainMeta {
    /// Frames per second as `(numerator, denominator)`.
    pub(crate) frame_rate: (u64, u64),
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) bit_depth: Option<u32>,
    #[serde(with = "serde_subsampling")]
    pub(crate) subsampling: ChromaLayout,
    #[serde(with = "serde_siting")]
    pub(crate) chroma_siting: ChromaSiting,
    #[serde(with = "serde_planes")]
    pub(crate) planes_measured: PlanesMeasured,
}

impl GrainMeta {
    fn to_avds_meta(self) -> AvdsMeta {
        let writer = format!("av-toolbox {}", env!("CARGO_PKG_VERSION"));

        AvdsMeta {
            writer,
            frame_rate: self.frame_rate,
            width: self.width,
            height: self.height,
            bit_depth: self.bit_depth,
            subsampling: self.subsampling,
            chroma_siting: self.chroma_siting,
            frames: 0,
            planes_measured: self.planes_measured,
        }
    }
}

/// The grain statistics of one chunk, as a piece holds them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct ChunkPiece {
    frames: u32,
    frame_tables: Vec<f32>,
    frame_records: Vec<f64>,
    frame_sigma: Vec<f32>,
    frame_noise_map: Vec<f32>,
    frame_noise: Vec<f32>,
}

impl From<&GrainChunk> for ChunkPiece {
    fn from(chunk: &GrainChunk) -> Self {
        Self {
            frames: chunk.frames,
            frame_tables: chunk.frame_tables.clone(),
            frame_records: chunk.frame_records.clone(),
            frame_sigma: chunk.frame_sigma.clone(),
            frame_noise_map: chunk.frame_noise_map.clone(),
            frame_noise: chunk.frame_noise.clone(),
        }
    }
}

impl From<ChunkPiece> for GrainChunk {
    fn from(piece: ChunkPiece) -> Self {
        Self {
            frames: piece.frames,
            frame_tables: piece.frame_tables,
            frame_records: piece.frame_records,
            frame_sigma: piece.frame_sigma,
            frame_noise_map: piece.frame_noise_map,
            frame_noise: piece.frame_noise,
        }
    }
}

/// One scene's chunks, as a piece holds them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct ScenePiece {
    first_frame: u64,
    chunks: Vec<ChunkPiece>,
    #[serde(default)]
    chroma_chunks: Vec<ChunkPiece>,
}

impl From<&SceneGrain> for ScenePiece {
    fn from(scene: &SceneGrain) -> Self {
        let chunks = scene.chunks.iter().map(ChunkPiece::from).collect();
        let chroma_chunks = scene.chroma_chunks.iter().map(ChunkPiece::from).collect();

        Self {
            first_frame: scene.first_frame,
            chunks,
            chroma_chunks,
        }
    }
}

impl From<ScenePiece> for SceneGrain {
    fn from(piece: ScenePiece) -> Self {
        let chunks = piece.chunks.into_iter().map(GrainChunk::from).collect();
        let chroma_chunks = piece.chroma_chunks.into_iter().map(GrainChunk::from).collect();

        Self {
            first_frame: piece.first_frame,
            chunks,
            chroma_chunks,
        }
    }
}

impl ChunkPiece {
    fn is_finite(&self) -> bool {
        let tables_finite = self.frame_tables.iter().all(|value| value.is_finite());
        let records_finite = self.frame_records.iter().all(|value| value.is_finite());
        let sigma_finite = self.frame_sigma.iter().all(|value| value.is_finite());
        let noise_map_finite = self.frame_noise_map.iter().all(|value| value.is_finite());
        let noise_finite = self.frame_noise.iter().all(|value| value.is_finite());

        tables_finite && records_finite && sigma_finite && noise_map_finite && noise_finite
    }
}

/// What one NL4D stream hands over towards the grain data file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct GrainPiece {
    #[serde(flatten)]
    meta: GrainMeta,
    scenes: Vec<ScenePiece>,
}

impl GrainPiece {
    pub(crate) fn new(meta: GrainMeta, scenes: &[SceneGrain]) -> Self {
        let scenes = scenes.iter().map(ScenePiece::from).collect();

        Self { meta, scenes }
    }

    /// Reads a piece handed over as structured data.
    pub(crate) fn from_piece(piece: ArtefactPiece) -> Result<Self, StageError> {
        let ArtefactData::Structured(value) = piece.data else {
            return Err(unreadable_piece("it holds opaque data"));
        };

        serde_json::from_value(value).map_err(unreadable_piece)
    }

    fn is_finite(&self) -> bool {
        self.scenes
            .iter()
            .flat_map(|scene| scene.chunks.iter().chain(&scene.chroma_chunks))
            .all(ChunkPiece::is_finite)
    }

    pub(crate) fn meta(&self) -> GrainMeta {
        self.meta
    }

    pub(crate) fn into_scenes(self) -> Vec<SceneGrain> {
        self.scenes.into_iter().map(SceneGrain::from).collect()
    }

    pub(crate) fn to_artefact(&self) -> Result<Artefact, StageError> {
        if !self.is_finite() {
            return Err(non_finite_statistics());
        }

        let value = serde_json::to_value(self).map_err(unwritable_piece)?;

        Ok(Artefact {
            name: GRAIN_DATA,
            data: ArtefactData::Structured(value),
        })
    }
}

/// Every piece's scenes and the metadata they share.
pub(crate) fn joined_scenes(pieces: Vec<ArtefactPiece>) -> Result<(GrainMeta, Vec<SceneGrain>), StageError> {
    let mut meta = None;
    let mut scenes = Vec::new();

    for piece in pieces {
        let decoded = GrainPiece::from_piece(piece)?;
        let piece_meta = decoded.meta();

        match meta {
            Some(first) if first != piece_meta => return Err(mixed_meta(first, piece_meta)),
            _ => meta = Some(piece_meta),
        }

        scenes.extend(decoded.into_scenes());
    }

    let Some(meta) = meta else {
        return Err(no_pieces());
    };

    Ok((meta, scenes))
}

/// Writes every scene in `pieces` into one `.avds` grain data file.
pub(crate) fn merge_grain_data(pieces: Vec<ArtefactPiece>) -> Result<ArtefactData, StageError> {
    let (meta, scenes) = joined_scenes(pieces)?;
    let rows = rows_from_scenes(&scenes);

    if rows.is_empty() {
        tracing::warn!(
            stage = STAGE,
            "no grain could be measured, so {GRAIN_DATA} has no rows"
        );
    }

    let avds_meta = meta.to_avds_meta();
    let mut bytes = Vec::new();
    write_avds(&mut bytes, &avds_meta, &rows).map_err(avds_error)?;

    Ok(ArtefactData::Opaque(bytes))
}

/// The grain one NL4D instance measured since it last handed a piece over.
pub(crate) struct GrainLog {
    meta: GrainMeta,
    /// The index of the stream's first frame, once it has one.
    first_frame: Option<u64>,
    scenes: Vec<SceneGrain>,
}

impl GrainLog {
    pub(crate) fn new(meta: GrainMeta) -> Self {
        Self {
            meta,
            first_frame: None,
            scenes: Vec::new(),
        }
    }

    /// Forgets the last stream's first frame, ready for the next stream.
    pub(crate) fn restart(&mut self) {
        self.first_frame = None;
    }

    /// Notes the frame at `index` arriving in the stream under way.
    pub(crate) fn saw(&mut self, index: u64) {
        self.first_frame.get_or_insert(index);
    }

    /// Keeps the chunks measured over the stream that just ended as one scene, unless there are none.
    pub(crate) fn keep(&mut self, chunks: GrainChunks) {
        let Some(first_frame) = self.first_frame else {
            return;
        };

        if chunks.luma.is_empty() && chunks.chroma.is_empty() {
            return;
        }

        self.scenes.push(SceneGrain {
            first_frame,
            chunks: chunks.luma,
            chroma_chunks: chunks.chroma,
        });
    }

    /// Hands over every scene kept since the last call as one piece.
    pub(crate) fn take_piece(&mut self) -> Result<Artefact, StageError> {
        let scenes = std::mem::take(&mut self.scenes);
        let piece = GrainPiece::new(self.meta, &scenes);

        piece.to_artefact()
    }
}
