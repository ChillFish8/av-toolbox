use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::{TO_ZERO_CODE, plane_row, row_start, sample_at};

#[repr(C)]
#[derive(Copy, Clone)]
pub struct BacktrackPush {
    pub rows: u32,
    pub row_stride: u32,
    pub width: u32,
    pub groups: u32,
    pub active_words: u32,
    pub mdis: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct InterpolatePush {
    pub samples: u32,
    pub row_stride: u32,
    pub width: u32,
    pub height: u32,
    pub first_rebuilt: u32,
    pub peak: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct InterpolateBothPush {
    pub samples: u32,
    pub row_stride: u32,
    pub width: u32,
    pub height: u32,
    pub first_rebuilt: u32,
    pub peak: u32,
    pub other_first_rebuilt: u32,
}

#[inline(always)]
fn backtrack_row(
    field_row: u32,
    push: &BacktrackPush,
    masked: bool,
    backpointers: &[u32],
    lenders: &[i32],
    directions: &mut [i32],
) {
    let span = 2 * push.mdis + 1;
    let row_words = field_row * push.groups * span;
    let first_sample = field_row * push.width;
    let widest = push.mdis as i32;
    let active_start = 3 * push.rows + field_row * push.active_words;

    let mut pointer_index = u32::MAX;
    let mut pointer_word = 0u32;
    let mut active_index = u32::MAX;
    let mut active_word = 0i32;

    let mut direction = 0i32;
    unsafe {
        *directions.index_unchecked_mut((first_sample + push.width - 1) as usize) = 0;
    }

    let mut step = 1u32;
    while step < push.width {
        let column = push.width - 1 - step;
        let lane = (direction + widest) as u32;
        let group = column >> 4;
        let index = row_words + group * span + lane;
        if index != pointer_index {
            pointer_word = unsafe { *backpointers.index_unchecked(index as usize) };
            pointer_index = index;
        }

        let shift = (column & 15) * 2;
        let code = (pointer_word >> shift) & 3;

        let followed = if code != TO_ZERO_CODE {
            direction + code as i32 - 1
        } else {
            0
        };
        direction = followed.clamp(-widest, widest);

        let mut active = true;
        if masked {
            let word_index = active_start + (column >> 5);
            if word_index != active_index {
                active_word = unsafe { *lenders.index_unchecked(word_index as usize) };
                active_index = word_index;
            }

            let bit = column & 31;
            active = ((active_word >> bit) & 1) != 0;
        }

        let taken = if active { direction } else { 0 };
        unsafe {
            *directions.index_unchecked_mut((first_sample + column) as usize) = taken;
        }
        step += 1;
    }
}

#[spirv(compute(threads(8)))]
pub fn eedi3_backtrack_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &BacktrackPush,
    #[spirv(spec_constant(id = 0, default = 0))] masked_flag: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] backpointers: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] lenders: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] directions: &mut [i32],
) {
    let field_row = linear_id_2d(gid.x, gid.y, push.row_stride);
    if field_row >= push.rows {
        return;
    }

    backtrack_row(
        field_row,
        push,
        masked_flag != 0,
        backpointers,
        lenders,
        directions,
    );
}

#[spirv(compute(threads(32)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds both fields' buffers and constants"
)]
pub fn eedi3_backtrack_both_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &BacktrackPush,
    #[spirv(spec_constant(id = 0, default = 0))] masked_flag: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] backpointers: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] lenders: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] directions: &mut [i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] other_backpointers: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] other_lenders: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] other_directions: &mut [i32],
) {
    let row_index = linear_id_2d(gid.x, gid.y, push.row_stride);
    if row_index >= 2 * push.rows {
        return;
    }

    let masked = masked_flag != 0;
    if row_index < push.rows {
        backtrack_row(row_index, push, masked, backpointers, lenders, directions);
    } else {
        backtrack_row(
            row_index - push.rows,
            push,
            masked,
            other_backpointers,
            other_lenders,
            other_directions,
        );
    }
}

#[inline(always)]
pub(crate) fn clamped_sixteenth(numerator: i32, peak: u32) -> i32 {
    let at_least_zero = numerator.max(0);
    (at_least_zero / 16).min(peak as i32)
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "EEDI3 sample interpolation helper")]
fn interpolate_sample(
    field_pos: u32,
    width: u32,
    height: u32,
    first_rebuilt: u32,
    peak: u32,
    input: &[f32],
    directions: &[i32],
    rebuilt: &mut [f32],
) {
    let field_row = field_pos / width;
    let column = field_pos % width;
    let row = plane_row(field_row, first_rebuilt) as i32;
    let direction = unsafe { *directions.index_unchecked(field_pos as usize) };
    let signed_column = column as i32;

    let above_start = row_start(row - 1, width, height);
    let below_start = row_start(row + 1, width, height);
    let above = sample_at(input, above_start, signed_column + direction, width);
    let below = sample_at(input, below_start, signed_column - direction, width);
    let outer_reach = 3 * direction.abs();
    let cubic_fits = outer_reach <= signed_column && signed_column <= width as i32 - 1 - outer_reach;

    let mut value = (above + below + 1) >> 1;
    if cubic_fits {
        let far_above_start = row_start(row - 3, width, height);
        let far_below_start = row_start(row + 3, width, height);
        let far_above = sample_at(input, far_above_start, signed_column + 3 * direction, width);
        let far_below = sample_at(input, far_below_start, signed_column - 3 * direction, width);
        let numerator = 9 * (above + below) - (far_above + far_below) + 8;
        value = clamped_sixteenth(numerator, peak);
    }

    unsafe {
        *rebuilt.index_unchecked_mut(field_pos as usize) = value as f32;
    }
}

#[spirv(compute(threads(256)))]
pub fn eedi3_interpolate_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &InterpolatePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] directions: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] rebuilt: &mut [f32],
) {
    let position = linear_id_2d(gid.x, gid.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    interpolate_sample(
        position,
        push.width,
        push.height,
        push.first_rebuilt,
        push.peak,
        input,
        directions,
        rebuilt,
    );
}

#[spirv(compute(threads(256)))]
pub fn eedi3_interpolate_both_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &InterpolateBothPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] directions: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] rebuilt: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] other_directions: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] other_rebuilt: &mut [f32],
) {
    let position = linear_id_2d(gid.x, gid.y, push.row_stride);
    if position >= 2 * push.samples {
        return;
    }

    if position < push.samples {
        interpolate_sample(
            position,
            push.width,
            push.height,
            push.first_rebuilt,
            push.peak,
            input,
            directions,
            rebuilt,
        );
    } else {
        interpolate_sample(
            position - push.samples,
            push.width,
            push.height,
            push.other_first_rebuilt,
            push.peak,
            input,
            other_directions,
            other_rebuilt,
        );
    }
}
