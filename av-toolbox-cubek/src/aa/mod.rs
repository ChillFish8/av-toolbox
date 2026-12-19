mod based;
mod eedi2;
mod eedi3;
mod merge;
mod nnedi3;
mod sangnom;
mod transpose;

pub use self::based::{
    binarize_prewitt,
    double_mclip,
    double_mclip_turned,
    prewitt_threshold,
    pscale_blend,
    scatter_even_rows,
};
pub use self::eedi2::{
    EEDI2_MAX_WIDTH,
    Eedi2Arguments,
    Eedi2Scratch,
    Eedi2ScratchSizes,
    Eedi2Settings,
    eedi2_field,
    eedi2_fields,
    eedi2_scratch,
};
#[cfg(any(test, feature = "test-support"))]
pub use self::eedi2::{Eedi2Stage, eedi2_fill_round, eedi2_passes_through};
pub use self::eedi3::{
    Eedi3Arguments,
    Eedi3Check,
    Eedi3DeviceClips,
    Eedi3Scratch,
    Eedi3ScratchSizes,
    Eedi3Settings,
    Eedi3Weights,
    eedi3_check_capacity,
    eedi3_field,
    eedi3_fields,
    eedi3_planned_check,
    eedi3_scratch,
};
#[cfg(any(test, feature = "test-support"))]
pub use self::eedi3::{eedi3_field_with_check_capacity, eedi3_fields_with_check_capacity, eedi3_mul_exact};
pub use self::merge::merge_fields;
pub use self::nnedi3::{
    NNEDI3_NNS,
    NNEDI3_PACK,
    NNEDI3_WEIGHTS_BYTES,
    NNEDI3_WEIGHTS_FILE,
    NNEDI3_XDIM,
    NNEDI3_YDIM,
    Nnedi3Arguments,
    Nnedi3Clamp,
    Nnedi3Scratch,
    Nnedi3ScratchSizes,
    Nnedi3Weights,
    Nnedi3WeightsError,
    PreparedNnedi3Weights,
    nnedi3_double_height,
    nnedi3_double_height_scratch,
    nnedi3_field,
    nnedi3_fields,
    nnedi3_scratch,
    predictor_offset,
};
pub use self::sangnom::{
    SangnomBothPlanes,
    SangnomPlanes,
    sangnom_aaf,
    sangnom_field,
    sangnom_fields,
    sangnom_max,
    sangnom_scratch,
};
pub use self::transpose::transpose;

/// Returns `[groups_x, groups_y, 1]` and `row_stride` (`groups_x`) for one workgroup per row.
fn row_groups(rows: u32, max_workgroups: [u32; 3]) -> ([u32; 3], u32) {
    if rows == 0 {
        return ([0, 0, 0], 0);
    }

    let limit = max_workgroups[0].clamp(1, 65535);
    let across = rows.min(limit);
    let lines = rows.div_ceil(across);

    ([across, lines, 1], across)
}
