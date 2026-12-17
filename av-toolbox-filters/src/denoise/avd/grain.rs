use std::collections::VecDeque;
use std::fmt::Display;
use std::io::BufWriter;

use av_denoise_core::avds::{AvdsMeta, AvdsWriter, PlanesMeasured, rows_from_scenes};
use av_denoise_core::{ChromaLayout, ChromaSiting, GrainChunk, GrainChunks, SceneGrain};
use av_toolbox_core::{Artefact, ArtefactData, ArtefactDecl, StageError, TempArtefact};
use tempfile::NamedTempFile;

use super::args::{AvdArgs, Nl4dArgs};
pub(crate) use super::grain_merge::merge_grain_data;

/// The name `av-denoise/nl4d` hands its grain data over under.
pub(crate) const GRAIN_DATA: &str = "grain_data";

/// Prefix on a piece file's `avds.writer` value carrying its starting frame.
pub(crate) const PIECE_WRITER_PREFIX: &str = "av-toolbox-piece:";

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

pub(crate) const STAGE: &str = Nl4dArgs::STAGE;

/// Maximum frames converted into one Parquet write batch inside a piece.
const BATCH_FLUSH_FRAMES: u32 = 240;

pub(crate) fn unreadable_piece(error: impl Display) -> StageError {
    let message = format!("{STAGE} could not read a piece of {GRAIN_DATA}: {error}");

    StageError::msg(message)
}

pub(crate) fn mixed_meta(first: GrainMeta, second: GrainMeta) -> StageError {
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

pub(crate) fn non_finite_statistics() -> StageError {
    let message = format!("{STAGE} measured grain statistics that are not finite numbers");

    StageError::msg(message)
}

pub(crate) fn no_pieces() -> StageError {
    let message = format!("{STAGE} was handed no pieces of {GRAIN_DATA} to merge");

    StageError::msg(message)
}

pub(crate) fn avds_error(error: impl Display) -> StageError {
    let message = format!("{STAGE} could not build {GRAIN_DATA}: {error}");

    StageError::msg(message)
}

pub(crate) fn subsampling_name(layout: ChromaLayout) -> &'static str {
    match layout {
        ChromaLayout::Gray => "400",
        ChromaLayout::Yuv420 => "420",
        ChromaLayout::Yuv422 => "422",
        ChromaLayout::Yuv444 => "444",
    }
}

pub(crate) fn subsampling_from_name(name: &str) -> Option<ChromaLayout> {
    match name {
        "400" => Some(ChromaLayout::Gray),
        "420" => Some(ChromaLayout::Yuv420),
        "422" => Some(ChromaLayout::Yuv422),
        "444" => Some(ChromaLayout::Yuv444),
        _ => None,
    }
}

pub(crate) fn siting_name(siting: ChromaSiting) -> &'static str {
    match siting {
        ChromaSiting::Left => "left",
        ChromaSiting::Center => "center",
        ChromaSiting::TopLeft => "top_left",
        ChromaSiting::Unknown => "unknown",
    }
}

pub(crate) fn siting_from_name(name: &str) -> Option<ChromaSiting> {
    match name {
        "left" => Some(ChromaSiting::Left),
        "center" => Some(ChromaSiting::Center),
        "top_left" => Some(ChromaSiting::TopLeft),
        "unknown" => Some(ChromaSiting::Unknown),
        _ => None,
    }
}

/// The stream metadata carried alongside each grain piece for `.avds` output.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub(crate) struct GrainMeta {
    /// Frames per second as `(numerator, denominator)`.
    pub(crate) frame_rate: (u64, u64),
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) bit_depth: Option<u32>,
    pub(crate) subsampling: ChromaLayout,
    pub(crate) chroma_siting: ChromaSiting,
    pub(crate) planes_measured: PlanesMeasured,
}

impl GrainMeta {
    fn to_piece_avds_meta(self, first_frame: Option<u64>) -> AvdsMeta {
        let writer = match first_frame {
            Some(frame) => format!("{PIECE_WRITER_PREFIX}{frame}"),
            None => PIECE_WRITER_PREFIX.to_owned(),
        };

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

fn chunk_is_finite(chunk: &GrainChunk) -> bool {
    let tables_finite = chunk.frame_tables.iter().all(|value| value.is_finite());
    let records_finite = chunk.frame_records.iter().all(|value| value.is_finite());
    let sigma_finite = chunk.frame_sigma.iter().all(|value| value.is_finite());
    let noise_map_finite = chunk.frame_noise_map.iter().all(|value| value.is_finite());
    let noise_finite = chunk.frame_noise.iter().all(|value| value.is_finite());

    tables_finite && records_finite && sigma_finite && noise_map_finite && noise_finite
}

fn open_piece_writer(
    meta: GrainMeta,
    first_frame: Option<u64>,
) -> Result<AvdsWriter<BufWriter<NamedTempFile>>, StageError> {
    let temp = tempfile::Builder::new()
        .prefix("avtb-grain-")
        .suffix(".avds")
        .tempfile()
        .map_err(avds_error)?;
    let buffered = BufWriter::new(temp);
    let piece_meta = meta.to_piece_avds_meta(first_frame);

    AvdsWriter::new(buffered, &piece_meta).map_err(avds_error)
}

/// Finds a prefix of `luma` and `chroma` covering the same positive frame count up to `BATCH_FLUSH_FRAMES`.
fn matched_prefix(luma: &VecDeque<GrainChunk>, chroma: &VecDeque<GrainChunk>) -> Option<(usize, usize)> {
    let mut luma_count = 0;
    let mut chroma_count = 0;
    let mut luma_frames = 0u32;
    let mut chroma_frames = 0u32;
    let mut best = None;

    while luma_count < luma.len() || chroma_count < chroma.len() {
        if luma_frames <= chroma_frames {
            if luma_count >= luma.len() {
                break;
            }

            let next = luma[luma_count].frames;
            if best.is_some() && luma_frames.saturating_add(next) > BATCH_FLUSH_FRAMES {
                break;
            }

            luma_frames = luma_frames.saturating_add(next);
            luma_count += 1;
        } else {
            if chroma_count >= chroma.len() {
                break;
            }

            let next = chroma[chroma_count].frames;
            if best.is_some() && chroma_frames.saturating_add(next) > BATCH_FLUSH_FRAMES {
                break;
            }

            chroma_frames = chroma_frames.saturating_add(next);
            chroma_count += 1;
        }

        if luma_frames > 0 && luma_frames == chroma_frames {
            best = Some((luma_count, chroma_count));
            if luma_frames >= BATCH_FLUSH_FRAMES {
                break;
            }
        }
    }

    best
}

fn pop_batch(queue: &mut VecDeque<GrainChunk>, count: usize) -> Vec<GrainChunk> {
    let mut batch = Vec::with_capacity(count);
    for _ in 0..count {
        if let Some(chunk) = queue.pop_front() {
            batch.push(chunk);
        }
    }

    batch
}

fn pop_luma_batch(queue: &mut VecDeque<GrainChunk>) -> Vec<GrainChunk> {
    let mut batch = Vec::new();
    let mut frames = 0u32;

    while let Some(front) = queue.front() {
        if !batch.is_empty() && frames.saturating_add(front.frames) > BATCH_FLUSH_FRAMES {
            break;
        }

        let Some(chunk) = queue.pop_front() else {
            break;
        };
        frames = frames.saturating_add(chunk.frames);
        batch.push(chunk);
    }

    batch
}

/// The grain one NL4D instance measured since it last handed a piece over.
pub(crate) struct GrainLog {
    meta: GrainMeta,
    pending_luma: VecDeque<GrainChunk>,
    pending_chroma: VecDeque<GrainChunk>,
    piece_first_frame: Option<u64>,
    scene_count: u64,
    active_scene_first_frame: Option<u64>,
    active_scene_written_rows: u64,
    active_scene_has_chroma: bool,
    total_piece_rows: u64,
    writer: Option<AvdsWriter<BufWriter<NamedTempFile>>>,
}

impl GrainLog {
    pub(crate) fn new(meta: GrainMeta) -> Self {
        Self {
            meta,
            pending_luma: VecDeque::new(),
            pending_chroma: VecDeque::new(),
            piece_first_frame: None,
            scene_count: 0,
            active_scene_first_frame: None,
            active_scene_written_rows: 0,
            active_scene_has_chroma: false,
            total_piece_rows: 0,
            writer: None,
        }
    }

    /// Closes any active scene and prepares for the next stream.
    pub(crate) fn restart(&mut self) -> Result<(), StageError> {
        self.finish_scene()?;
        self.active_scene_first_frame = None;
        self.active_scene_written_rows = 0;
        self.active_scene_has_chroma = false;

        Ok(())
    }

    /// Notes the frame at `index` arriving in the stream under way.
    pub(crate) fn saw(&mut self, index: u64) {
        self.active_scene_first_frame.get_or_insert(index);
    }

    /// Validates and buffers `chunks`, flushing aligned batches directly to the piece Parquet file.
    pub(crate) fn keep(&mut self, chunks: GrainChunks) -> Result<(), StageError> {
        let luma_finite = chunks.luma.iter().all(chunk_is_finite);
        let chroma_finite = chunks.chroma.iter().all(chunk_is_finite);
        if !luma_finite || !chroma_finite {
            return Err(non_finite_statistics());
        }

        if self.active_scene_first_frame.is_none() {
            return Ok(());
        }

        if chunks.luma.is_empty() && chunks.chroma.is_empty() {
            return Ok(());
        }

        for chunk in chunks.luma {
            if chunk.frames > 0 {
                self.pending_luma.push_back(chunk);
            }
        }

        for chunk in chunks.chroma {
            if chunk.frames > 0 {
                self.active_scene_has_chroma = true;
                self.pending_chroma.push_back(chunk);
            }
        }

        self.flush_aligned()
    }

    /// Flushes any remaining aligned chunks for the current scene and verifies luma/chroma counts match.
    pub(crate) fn finish_scene(&mut self) -> Result<(), StageError> {
        self.flush_aligned()?;

        if !self.pending_luma.is_empty() && self.pending_chroma.is_empty() && !self.active_scene_has_chroma {
            while !self.pending_luma.is_empty() {
                let luma_batch = pop_luma_batch(&mut self.pending_luma);
                self.write_batch(luma_batch, Vec::new())?;
            }
        }

        if !self.pending_luma.is_empty() || !self.pending_chroma.is_empty() {
            let luma_frames: u32 = self.pending_luma.iter().map(|chunk| chunk.frames).sum();
            let chroma_frames: u32 = self.pending_chroma.iter().map(|chunk| chunk.frames).sum();
            self.pending_luma.clear();
            self.pending_chroma.clear();
            let detail = format!(
                "luma and chroma grain chunks ended with differing frame counts ({luma_frames} vs {chroma_frames})"
            );
            return Err(avds_error(detail));
        }

        self.active_scene_written_rows = 0;
        self.active_scene_has_chroma = false;

        Ok(())
    }

    /// Finalises the current piece Parquet file and resets the log for the next piece.
    pub(crate) fn take_piece(&mut self) -> Result<Artefact, StageError> {
        self.finish_scene()?;

        let writer = match self.writer.take() {
            Some(writer) => writer,
            None => open_piece_writer(self.meta, None)?,
        };

        let buffered = writer.finish().map_err(avds_error)?;
        let temp_file = buffered
            .into_inner()
            .map_err(|error| avds_error(error.into_error()))?;
        let temp_path = temp_file.into_temp_path();
        let artefact = TempArtefact::new(temp_path);

        self.piece_first_frame = None;
        self.scene_count = 0;
        self.active_scene_first_frame = None;
        self.active_scene_written_rows = 0;
        self.active_scene_has_chroma = false;
        self.total_piece_rows = 0;
        self.pending_luma.clear();
        self.pending_chroma.clear();

        Ok(Artefact {
            name: GRAIN_DATA,
            data: ArtefactData::File(artefact),
        })
    }

    fn flush_aligned(&mut self) -> Result<(), StageError> {
        if self.meta.planes_measured == PlanesMeasured::Luma && !self.active_scene_has_chroma {
            while !self.pending_luma.is_empty() {
                let luma_batch = pop_luma_batch(&mut self.pending_luma);
                self.write_batch(luma_batch, Vec::new())?;
            }

            return Ok(());
        }

        while let Some((luma_count, chroma_count)) = matched_prefix(&self.pending_luma, &self.pending_chroma)
        {
            let luma_batch = pop_batch(&mut self.pending_luma, luma_count);
            let chroma_batch = pop_batch(&mut self.pending_chroma, chroma_count);
            self.write_batch(luma_batch, chroma_batch)?;
        }

        Ok(())
    }

    fn write_batch(&mut self, luma: Vec<GrainChunk>, chroma: Vec<GrainChunk>) -> Result<(), StageError> {
        let Some(scene_first_frame) = self.active_scene_first_frame else {
            return Ok(());
        };

        if luma.is_empty() {
            return Ok(());
        }

        let is_first_of_scene = self.active_scene_written_rows == 0;
        if is_first_of_scene {
            self.piece_first_frame.get_or_insert(scene_first_frame);
            self.scene_count += 1;
        }

        let scene_id = self.scene_count - 1;
        if self.writer.is_none() {
            let opened = open_piece_writer(self.meta, self.piece_first_frame)?;
            self.writer = Some(opened);
        }

        let scene = SceneGrain {
            first_frame: self.total_piece_rows,
            chunks: luma,
            chroma_chunks: chroma,
        };
        let mut rows = rows_from_scenes(&[scene]);
        for (offset, row) in rows.iter_mut().enumerate() {
            row.scene = scene_id;
            row.first_of_scene = is_first_of_scene && offset == 0;
        }

        let row_count = rows.len() as u64;
        let writer = self.writer.as_mut().expect("writer opened above");
        writer.write_rows(&rows).map_err(avds_error)?;

        self.active_scene_written_rows += row_count;
        self.total_piece_rows += row_count;

        Ok(())
    }
}
