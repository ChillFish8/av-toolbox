use std::collections::VecDeque;
use std::fs::File;
use std::io::BufWriter;
use std::sync::Arc;

use arrow_array::{Array, ArrayRef, BooleanArray, RecordBatch, UInt64Array, new_null_array};
use arrow_schema::{DataType, Field, Schema};
use av_denoise_core::avds::PlanesMeasured;
use av_toolbox_core::{ArtefactData, ArtefactPiece, StageError, TempArtefact};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::{ARROW_SCHEMA_META_KEY, ArrowWriter};
use parquet::basic::{Compression, Encoding, ZstdLevel};
use parquet::file::metadata::KeyValue;
use parquet::file::properties::{WriterProperties, WriterPropertiesBuilder};
use parquet::schema::types::ColumnPath;

use super::grain::{
    GRAIN_DATA,
    GrainMeta,
    PIECE_WRITER_PREFIX,
    STAGE,
    avds_error,
    mixed_meta,
    no_pieces,
    siting_from_name,
    subsampling_from_name,
    unreadable_piece,
};

const ROW_GROUP_FRAMES: usize = 1024;
const MERGE_BATCH_FRAMES: usize = 256;
const ZSTD_LEVEL: i32 = 3;

const AVDS_VERSION_KEY: &str = "avds.version";
const WRITER_KEY: &str = "avds.writer";
const FRAME_RATE_KEY: &str = "frame_rate";
const WIDTH_KEY: &str = "width";
const HEIGHT_KEY: &str = "height";
const BIT_DEPTH_KEY: &str = "bit_depth";
const SUBSAMPLING_KEY: &str = "subsampling";
const CHROMA_SITING_KEY: &str = "chroma_siting";
const FRAMES_KEY: &str = "frames";
const PLANES_MEASURED_KEY: &str = "planes_measured";

const FRAME_COLUMN: &str = "frame";
const SCENE_COLUMN: &str = "scene";
const FIRST_OF_SCENE_COLUMN: &str = "first_of_scene";

struct AvdsVersion {
    minor: u32,
    has_dot: bool,
    raw: String,
}

impl AvdsVersion {
    fn rank(&self) -> (u32, bool) {
        (self.minor, self.has_dot)
    }
}

struct InspectedPiece {
    first_frame: Option<u64>,
    original_index: usize,
    chunk: Option<u64>,
    temp: TempArtefact,
}

struct FirstPieceTemplate {
    meta: GrainMeta,
    metadata: Vec<KeyValue>,
}

/// Streams every piece Parquet file in frame order into one merged `.avds` temporary file.
pub(crate) fn merge_grain_data(pieces: Vec<ArtefactPiece>) -> Result<ArtefactData, StageError> {
    if pieces.is_empty() {
        return Err(no_pieces());
    }

    let mut template: Option<FirstPieceTemplate> = None;
    let mut resolved_version: Option<AvdsVersion> = None;
    let mut schemas = Vec::with_capacity(pieces.len());
    let mut inspected = Vec::with_capacity(pieces.len());

    for (original_index, piece) in pieces.into_iter().enumerate() {
        let ArtefactData::File(temp) = piece.data else {
            return Err(unreadable_piece("it is not a temporary grain file"));
        };

        let file = File::open(temp.path()).map_err(unreadable_piece)?;
        let builder = ParquetRecordBatchReaderBuilder::try_new(file).map_err(unreadable_piece)?;
        let schema = builder.schema().clone();
        validate_identity_columns(&schema)?;

        let file_metadata = builder.metadata().file_metadata();
        let pairs = file_metadata.key_value_metadata().map_or(&[][..], Vec::as_slice);
        let (piece_meta, first_frame, piece_version) = parse_piece_metadata(pairs)?;

        match &template {
            Some(first) if first.meta != piece_meta => {
                return Err(mixed_meta(first.meta, piece_meta));
            },
            Some(_) => {},
            None => {
                let metadata = pairs.to_vec();
                template = Some(FirstPieceTemplate {
                    meta: piece_meta,
                    metadata,
                });
            },
        }

        if resolved_version
            .as_ref()
            .is_none_or(|current| piece_version.rank() > current.rank())
        {
            resolved_version = Some(piece_version);
        }

        drop(builder);

        schemas.push(schema);
        inspected.push(InspectedPiece {
            first_frame,
            original_index,
            chunk: piece.chunk,
            temp,
        });
    }

    let template = template.expect("pieces was checked non-empty");
    let resolved_version = resolved_version.expect("pieces was checked non-empty");
    let target_schema = merge_schemas(&schemas)?;

    inspected.sort_by_key(|piece| {
        (
            piece.first_frame.unwrap_or(u64::MAX),
            piece.original_index,
            piece.chunk,
        )
    });

    let properties = merged_writer_properties(&target_schema, &template.metadata, &resolved_version.raw);
    let out_temp = tempfile::Builder::new()
        .prefix("avtb-grain-merged-")
        .suffix(".avds")
        .tempfile()
        .map_err(avds_error)?;
    let buffered = BufWriter::new(out_temp);
    let mut writer =
        ArrowWriter::try_new(buffered, target_schema.clone(), Some(properties)).map_err(avds_error)?;

    let mut queue = VecDeque::from(inspected);
    let mut next_frame = 0u64;
    let mut scene_cursor: Option<u64> = None;

    while let Some(piece) = queue.pop_front() {
        stream_piece(
            &piece.temp,
            &target_schema,
            &mut writer,
            &mut next_frame,
            &mut scene_cursor,
        )?;
        drop(piece);
    }

    if next_frame == 0 {
        tracing::warn!(
            stage = STAGE,
            "no grain could be measured, so {GRAIN_DATA} has no rows"
        );
    }

    let frames_kv = KeyValue::new(FRAMES_KEY.to_owned(), next_frame.to_string());
    writer.append_key_value_metadata(frames_kv);

    let buffered = writer.into_inner().map_err(avds_error)?;
    let out_temp = buffered
        .into_inner()
        .map_err(|error| avds_error(error.into_error()))?;
    let temp_path = out_temp.into_temp_path();
    let artefact = TempArtefact::new(temp_path);

    Ok(ArtefactData::File(artefact))
}

fn stream_piece(
    temp: &TempArtefact,
    schema: &Arc<Schema>,
    writer: &mut ArrowWriter<BufWriter<tempfile::NamedTempFile>>,
    next_frame: &mut u64,
    scene_cursor: &mut Option<u64>,
) -> Result<(), StageError> {
    let file = File::open(temp.path()).map_err(unreadable_piece)?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).map_err(unreadable_piece)?;
    let reader = builder
        .with_batch_size(MERGE_BATCH_FRAMES)
        .build()
        .map_err(unreadable_piece)?;

    for batch_result in reader {
        let batch = batch_result.map_err(unreadable_piece)?;
        let row_count = batch.num_rows();
        if row_count == 0 {
            continue;
        }

        let firsts = batch
            .column(2)
            .as_any()
            .downcast_ref::<BooleanArray>()
            .ok_or_else(|| unreadable_piece("first_of_scene column is not boolean"))?;
        if firsts.null_count() > 0 {
            return Err(unreadable_piece("first_of_scene column contains nulls"));
        }

        let frame_start = *next_frame;
        let frame_end = frame_start + row_count as u64;
        *next_frame = frame_end;

        let frame_array = UInt64Array::from_iter_values(frame_start..frame_end);
        let mut scenes = Vec::with_capacity(row_count);
        for row_index in 0..row_count {
            if firsts.value(row_index) {
                let next_scene = scene_cursor.map_or(0, |current| current + 1);
                *scene_cursor = Some(next_scene);
            }

            let scene_id = scene_cursor.unwrap_or(0);
            scenes.push(scene_id);
        }

        let scene_array = UInt64Array::from(scenes);
        let mut arrays: Vec<ArrayRef> = Vec::with_capacity(schema.fields().len());
        arrays.push(Arc::new(frame_array));
        arrays.push(Arc::new(scene_array));
        append_measurement_columns(&batch, schema, &mut arrays);

        let rewritten = RecordBatch::try_new(schema.clone(), arrays).map_err(avds_error)?;
        writer.write(&rewritten).map_err(avds_error)?;
    }

    Ok(())
}

fn append_measurement_columns(batch: &RecordBatch, target_schema: &Schema, arrays: &mut Vec<ArrayRef>) {
    if batch.schema().fields() == target_schema.fields() {
        for column in &batch.columns()[2..] {
            arrays.push(Arc::clone(column));
        }

        return;
    }

    arrays.push(Arc::clone(batch.column(2)));

    let batch_schema = batch.schema();
    let row_count = batch.num_rows();
    for field in target_schema.fields().iter().skip(3) {
        let column = match batch_schema.index_of(field.name()) {
            Ok(index) => Arc::clone(batch.column(index)),
            Err(_) => new_null_array(field.data_type(), row_count),
        };
        arrays.push(column);
    }
}

fn validate_identity_columns(schema: &Schema) -> Result<(), StageError> {
    let expected = [
        (FRAME_COLUMN, DataType::UInt64),
        (SCENE_COLUMN, DataType::UInt64),
        (FIRST_OF_SCENE_COLUMN, DataType::Boolean),
    ];
    if schema.fields().len() < expected.len() {
        return Err(unreadable_piece("missing identity columns"));
    }

    for (index, (name, data_type)) in expected.iter().enumerate() {
        let field = schema.field(index);
        if field.name() != name || field.data_type() != data_type || field.is_nullable() {
            return Err(unreadable_piece(format!(
                "invalid identity column at index {index}: {}",
                field.name()
            )));
        }
    }

    Ok(())
}

fn merge_schemas(schemas: &[Arc<Schema>]) -> Result<Arc<Schema>, StageError> {
    if schemas
        .iter()
        .all(|schema| schema.fields() == schemas[0].fields())
    {
        return Ok(Arc::clone(&schemas[0]));
    }

    let widest = schemas
        .iter()
        .max_by_key(|schema| schema.fields().len())
        .expect("schemas is non-empty");
    let mut merged_fields: Vec<Field> = widest
        .fields()
        .iter()
        .map(|field| field.as_ref().clone())
        .collect();

    for schema in schemas {
        for incoming in schema.fields().iter().skip(3) {
            if let Some(position) = merged_fields
                .iter()
                .position(|existing| existing.name() == incoming.name())
            {
                if position < 3 {
                    return Err(unreadable_piece(format!(
                        "measurement column {} collides with identity column",
                        incoming.name()
                    )));
                }

                let existing = &mut merged_fields[position];
                if existing.data_type() != incoming.data_type() {
                    return Err(unreadable_piece(format!(
                        "conflicting data type for column {}",
                        incoming.name()
                    )));
                }

                if !existing.is_nullable() && incoming.is_nullable() {
                    *existing = existing.clone().with_nullable(true);
                }
            } else {
                merged_fields.push(incoming.as_ref().clone());
            }
        }
    }

    for field in merged_fields.iter().skip(3) {
        let absent_somewhere = schemas
            .iter()
            .any(|schema| schema.index_of(field.name()).is_err());
        if absent_somewhere && !field.is_nullable() {
            return Err(unreadable_piece(format!(
                "missing non-nullable column {}",
                field.name()
            )));
        }
    }

    Ok(Arc::new(Schema::new(merged_fields)))
}

fn merged_writer_properties(
    schema: &Schema,
    source_metadata: &[KeyValue],
    version: &str,
) -> WriterProperties {
    let mut metadata = Vec::with_capacity(source_metadata.len() + 1);
    for pair in source_metadata {
        if pair.key == ARROW_SCHEMA_META_KEY
            || pair.key == FRAMES_KEY
            || pair.key == WRITER_KEY
            || pair.key == AVDS_VERSION_KEY
        {
            continue;
        }

        metadata.push(pair.clone());
    }

    metadata.push(KeyValue::new(AVDS_VERSION_KEY.to_owned(), version.to_owned()));

    let writer_value = format!("av-toolbox {}", env!("CARGO_PKG_VERSION"));
    metadata.push(KeyValue::new(WRITER_KEY.to_owned(), writer_value));

    let level = ZstdLevel::try_new(ZSTD_LEVEL).expect("zstd level is in range");
    let mut builder = WriterProperties::builder()
        .set_compression(Compression::ZSTD(level))
        .set_max_row_group_row_count(Some(ROW_GROUP_FRAMES))
        .set_key_value_metadata(Some(metadata));

    builder = encoded(
        builder,
        ColumnPath::from(FRAME_COLUMN),
        Encoding::DELTA_BINARY_PACKED,
    );
    builder = encoded(
        builder,
        ColumnPath::from(SCENE_COLUMN),
        Encoding::DELTA_BINARY_PACKED,
    );
    builder = encoded(builder, ColumnPath::from(FIRST_OF_SCENE_COLUMN), Encoding::RLE);

    for field in schema.fields().iter().skip(3) {
        let path = match field.data_type() {
            DataType::FixedSizeList(item, _) => {
                let parts = vec![field.name().clone(), "list".to_owned(), item.name().clone()];
                ColumnPath::new(parts)
            },
            _ => ColumnPath::from(field.name().as_str()),
        };

        builder = encoded(builder, path, Encoding::BYTE_STREAM_SPLIT);
    }

    builder.build()
}

fn encoded(
    builder: WriterPropertiesBuilder,
    path: ColumnPath,
    encoding: Encoding,
) -> WriterPropertiesBuilder {
    builder
        .set_column_dictionary_enabled(path.clone(), false)
        .set_column_encoding(path, encoding)
}

fn parse_avds_version(pairs: &[KeyValue]) -> Result<AvdsVersion, StageError> {
    let raw = value_of(pairs, AVDS_VERSION_KEY)?;
    if raw == "2" {
        return Ok(AvdsVersion {
            minor: 0,
            has_dot: false,
            raw: raw.to_owned(),
        });
    }

    let Some(minor_text) = raw.strip_prefix("2.") else {
        return Err(unreadable_piece(format!("unsupported {AVDS_VERSION_KEY} {raw}")));
    };

    if minor_text.is_empty() || !minor_text.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(unreadable_piece(format!("unsupported {AVDS_VERSION_KEY} {raw}")));
    }

    let minor = minor_text
        .parse::<u32>()
        .map_err(|_| unreadable_piece(format!("unsupported {AVDS_VERSION_KEY} {raw}")))?;

    Ok(AvdsVersion {
        minor,
        has_dot: true,
        raw: raw.to_owned(),
    })
}

fn parse_piece_metadata(pairs: &[KeyValue]) -> Result<(GrainMeta, Option<u64>, AvdsVersion), StageError> {
    let version = parse_avds_version(pairs)?;

    let writer = value_of(pairs, WRITER_KEY)?;
    let Some(suffix) = writer.strip_prefix(PIECE_WRITER_PREFIX) else {
        return Err(unreadable_piece(format!("unexpected piece writer {writer}")));
    };

    let first_frame = if suffix.is_empty() {
        None
    } else {
        let parsed = suffix
            .parse::<u64>()
            .map_err(|_| unreadable_piece(format!("invalid piece start frame {suffix}")))?;
        Some(parsed)
    };

    let frame_rate = frame_rate_of(pairs)?;
    let width = number_of(pairs, WIDTH_KEY)?;
    let height = number_of(pairs, HEIGHT_KEY)?;
    let bit_depth = optional_number_of(pairs, BIT_DEPTH_KEY)?;

    let subsampling_text = value_of(pairs, SUBSAMPLING_KEY)?;
    let subsampling = subsampling_from_name(subsampling_text)
        .ok_or_else(|| unreadable_piece(format!("unknown {SUBSAMPLING_KEY} {subsampling_text}")))?;

    let siting_text = value_of(pairs, CHROMA_SITING_KEY)?;
    let chroma_siting = siting_from_name(siting_text)
        .ok_or_else(|| unreadable_piece(format!("unknown {CHROMA_SITING_KEY} {siting_text}")))?;

    let planes_text = value_of(pairs, PLANES_MEASURED_KEY)?;
    let planes_measured = PlanesMeasured::from_name(planes_text)
        .ok_or_else(|| unreadable_piece(format!("unknown {PLANES_MEASURED_KEY} {planes_text}")))?;

    let meta = GrainMeta {
        frame_rate,
        width,
        height,
        bit_depth,
        subsampling,
        chroma_siting,
        planes_measured,
    };

    Ok((meta, first_frame, version))
}

fn value_of<'a>(pairs: &'a [KeyValue], key: &str) -> Result<&'a str, StageError> {
    let pair = pairs.iter().find(|pair| pair.key == key);
    let value = pair.and_then(|pair| pair.value.as_deref());

    value.ok_or_else(|| unreadable_piece(format!("missing {key} metadata")))
}

fn number_of<T: std::str::FromStr>(pairs: &[KeyValue], key: &str) -> Result<T, StageError> {
    let text = value_of(pairs, key)?;

    text.parse()
        .map_err(|_| unreadable_piece(format!("{key} metadata is not a number: {text}")))
}

fn optional_number_of<T: std::str::FromStr>(pairs: &[KeyValue], key: &str) -> Result<Option<T>, StageError> {
    let has_key = pairs.iter().any(|pair| pair.key == key);
    if !has_key {
        return Ok(None);
    }

    let number = number_of(pairs, key)?;
    Ok(Some(number))
}

fn frame_rate_of(pairs: &[KeyValue]) -> Result<(u64, u64), StageError> {
    let text = value_of(pairs, FRAME_RATE_KEY)?;
    let parts = text.split_once('/');
    let parsed = parts.and_then(|(numerator, denominator)| {
        let numerator = numerator.parse().ok()?;
        let denominator = denominator.parse().ok()?;
        Some((numerator, denominator))
    });

    parsed.ok_or_else(|| unreadable_piece(format!("{FRAME_RATE_KEY} is not a ratio: {text}")))
}
