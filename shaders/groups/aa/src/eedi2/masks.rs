use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::{field_sample, is_interior};

#[repr(C)]
#[derive(Copy, Clone)]
pub struct EdgeMaskPush {
    pub samples: u32,
    pub row_stride: u32,
    pub width: u32,
    pub rows: u32,
    pub offset: u32,
    pub reduce: f32,
    pub ten: f32,
    pub mthresh_squared: f32,
    pub lthresh: f32,
    pub vthresh_81: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct MorphPush {
    pub samples: u32,
    pub row_stride: u32,
    pub width: u32,
    pub rows: u32,
    pub strength: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct RemoveSmallGapsPush {
    pub samples: u32,
    pub row_stride: u32,
    pub width: u32,
    pub rows: u32,
}

#[derive(Copy, Clone)]
struct MaskThresholds {
    reduce: f32,
    ten: f32,
    mthresh_squared: f32,
    lthresh: f32,
    vthresh_81: f32,
}

#[inline(always)]
fn is_flat(input: &[f32], width: u32, offset: u32, row: u32, column: u32, ten: f32) -> bool {
    let above = field_sample(input, width, offset, row - 1, column);
    let centre = field_sample(input, width, offset, row, column);
    let below = field_sample(input, width, offset, row + 1, column);

    let above_centre = (above - centre).abs() < ten;
    let centre_below = (centre - below).abs() < ten;
    let above_below = (above - below).abs() < ten;

    above_centre && centre_below && above_below
}

#[inline(always)]
fn has_low_variance(
    input: &[f32],
    width: u32,
    offset: u32,
    row: u32,
    column: u32,
    reduce: f32,
    vthresh_81: f32,
) -> bool {
    let mut sum = 0.0f32;
    let mut sum_of_squares = 0.0f32;

    let mut row_step = 0u32;
    while row_step < 3 {
        let mut column_step = 0u32;
        while column_step < 3 {
            let sample_row = row + row_step - 1;
            let sample_column = column + column_step - 1;
            let sample = field_sample(input, width, offset, sample_row, sample_column);
            let reduced = (sample * reduce).floor();
            sum += sample;
            sum_of_squares += reduced * reduced;
            column_step += 1;
        }
        row_step += 1;
    }

    let reduced_sum = (sum * reduce).floor();
    let variance = 9.0 * sum_of_squares - reduced_sum * reduced_sum;

    variance >= 0.0 && variance < vthresh_81
}

#[inline(always)]
fn is_steep_or_curved(
    input: &[f32],
    width: u32,
    offset: u32,
    row: u32,
    column: u32,
    settings: &MaskThresholds,
) -> bool {
    let above = field_sample(input, width, offset, row - 1, column);
    let centre = field_sample(input, width, offset, row, column);
    let below = field_sample(input, width, offset, row + 1, column);
    let before = field_sample(input, width, offset, row, column - 1);
    let after = field_sample(input, width, offset, row, column + 1);

    let horizontal_step = (after - before).abs();
    let horizontal = (horizontal_step * settings.reduce).floor();
    let above_below = (above - below).abs();
    let above_centre = (above - centre).abs();
    let centre_below = (centre - below).abs();
    let vertical_step = above_below.max(above_centre).max(centre_below);
    let vertical = (vertical_step * settings.reduce).floor();
    let gradient = horizontal * horizontal + vertical * vertical;

    let horizontal_bend = (before - 2.0 * centre + after).abs();
    let vertical_bend = (above - 2.0 * centre + below).abs();
    let horizontal_curve = (horizontal_bend * settings.reduce).floor();
    let vertical_curve = (vertical_bend * settings.reduce).floor();
    let curve = horizontal_curve + vertical_curve;

    gradient >= settings.mthresh_squared || curve >= settings.lthresh
}

#[inline(always)]
fn is_edge(input: &[f32], width: u32, offset: u32, row: u32, column: u32, settings: &MaskThresholds) -> bool {
    let flat_here = is_flat(input, width, offset, row, column, settings.ten);
    let flat_before = is_flat(input, width, offset, row, column - 1, settings.ten);
    let flat_after = is_flat(input, width, offset, row, column + 1, settings.ten);
    let mut edge = false;

    if !(flat_here || (flat_before && flat_after)) {
        let low_variance = has_low_variance(
            input,
            width,
            offset,
            row,
            column,
            settings.reduce,
            settings.vthresh_81,
        );

        if !low_variance {
            edge = is_steep_or_curved(input, width, offset, row, column, settings);
        }
    }

    edge
}

#[spirv(compute(threads(256)))]
pub fn eedi2_edge_mask_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &EdgeMaskPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] mask: &mut [f32],
) {
    let position = linear_id_2d(gid.x, gid.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let settings = MaskThresholds {
        reduce: push.reduce,
        ten: push.ten,
        mthresh_squared: push.mthresh_squared,
        lthresh: push.lthresh,
        vthresh_81: push.vthresh_81,
    };

    let row = position / push.width;
    let column = position % push.width;
    let mut value = 0.0f32;

    if is_interior(position, push.width, push.rows)
        && is_edge(input, push.width, push.offset, row, column, &settings)
    {
        value = 1.0;
    }

    unsafe {
        *mask.index_unchecked_mut(position as usize) = value;
    }
}

#[inline(always)]
fn neighbours_set(mask: &[f32], width: u32, position: u32) -> f32 {
    let above = position - width;
    let below = position + width;

    let mut count = unsafe {
        *mask.index_unchecked((above - 1) as usize)
            + *mask.index_unchecked(above as usize)
            + *mask.index_unchecked((above + 1) as usize)
    };
    count += unsafe {
        *mask.index_unchecked((position - 1) as usize) + *mask.index_unchecked((position + 1) as usize)
    };
    count += unsafe {
        *mask.index_unchecked((below - 1) as usize)
            + *mask.index_unchecked(below as usize)
            + *mask.index_unchecked((below + 1) as usize)
    };

    count
}

#[spirv(compute(threads(256)))]
pub fn eedi2_erode_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &MorphPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] source: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] destination: &mut [f32],
) {
    let position = linear_id_2d(gid.x, gid.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let mut value = unsafe { *source.index_unchecked(position as usize) };
    if value == 1.0 && is_interior(position, push.width, push.rows) {
        let count = neighbours_set(source, push.width, position);
        if count < push.strength {
            value = 0.0;
        }
    }

    unsafe {
        *destination.index_unchecked_mut(position as usize) = value;
    }
}

#[spirv(compute(threads(256)))]
pub fn eedi2_dilate_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &MorphPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] source: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] destination: &mut [f32],
) {
    let position = linear_id_2d(gid.x, gid.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let mut value = unsafe { *source.index_unchecked(position as usize) };
    if value == 0.0 && is_interior(position, push.width, push.rows) {
        let count = neighbours_set(source, push.width, position);
        if count >= push.strength {
            value = 1.0;
        }
    }

    unsafe {
        *destination.index_unchecked_mut(position as usize) = value;
    }
}

#[spirv(compute(threads(256)))]
pub fn eedi2_remove_small_gaps_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &RemoveSmallGapsPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] source: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] destination: &mut [f32],
) {
    let position = linear_id_2d(gid.x, gid.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let row = position / push.width;
    let column = position % push.width;
    let inside = row >= 1 && row + 1 < push.rows && column >= 3 && column + 3 < push.width;
    let mut value = unsafe { *source.index_unchecked(position as usize) };

    if inside {
        let row_start = row * push.width;
        let back_3 = unsafe { *source.index_unchecked((row_start + column - 3) as usize) } == 1.0;
        let back_2 = unsafe { *source.index_unchecked((row_start + column - 2) as usize) } == 1.0;
        let back_1 = unsafe { *source.index_unchecked((row_start + column - 1) as usize) } == 1.0;
        let forward_1 = unsafe { *source.index_unchecked((row_start + column + 1) as usize) } == 1.0;
        let forward_2 = unsafe { *source.index_unchecked((row_start + column + 2) as usize) } == 1.0;
        let forward_3 = unsafe { *source.index_unchecked((row_start + column + 3) as usize) } == 1.0;

        if value == 1.0 {
            let alone = !(back_3 || back_2 || back_1 || forward_1 || forward_2 || forward_3);
            if alone {
                value = 0.0;
            }
        } else {
            let bridged_1 = forward_1 && (back_1 || back_2 || back_3);
            let bridged_2 = forward_2 && (back_1 || back_2);
            let bridged_3 = forward_3 && back_1;

            if bridged_1 || bridged_2 || bridged_3 {
                value = 1.0;
            }
        }
    }

    unsafe {
        *destination.index_unchecked_mut(position as usize) = value;
    }
}
