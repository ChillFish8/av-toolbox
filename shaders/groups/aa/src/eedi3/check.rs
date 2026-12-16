use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::exact::mul_exact;
use super::interpolate::clamped_sixteenth;
use super::{plane_row, row_start, sample_at};

pub const PERSISTENT_CAPACITY: u32 = 4096;
const PERSISTENT_WRITTEN_LEN: usize = (2 * PERSISTENT_CAPACITY) as usize;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct Eedi3AssemblePush {
    pub samples: u32,
    pub row_stride: u32,
    pub width: u32,
    pub offset: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct CopyKeptPush {
    pub samples: u32,
    pub row_stride: u32,
    pub width: u32,
    pub offset: u32,
    pub other_offset: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct CheckRowPush {
    pub width: u32,
    pub row_stride: u32,
    pub height: u32,
    pub field_row: u32,
    pub first_rebuilt: u32,
    pub peak: u32,
    pub vcheck: u32,
    pub reciprocal0: f32,
    pub reciprocal1: f32,
    pub reciprocal2: f32,
    pub vthresh2: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct PersistentCheckPush {
    pub width: u32,
    pub height: u32,
    pub rows: u32,
    pub first_rebuilt: u32,
    pub other_first_rebuilt: u32,
    pub peak: u32,
    pub vcheck: u32,
    pub reciprocal0: f32,
    pub reciprocal1: f32,
    pub reciprocal2: f32,
    pub vthresh2: f32,
}

#[spirv(compute(threads(256)))]
pub fn eedi3_assemble_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &Eedi3AssemblePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] rebuilt: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
) {
    let position = linear_id_2d(gid.x, gid.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let row = position / push.width;
    let column = position % push.width;

    let value = if row % 2 != push.offset {
        let field_row = row / 2;
        unsafe { *rebuilt.index_unchecked((field_row * push.width + column) as usize) }
    } else {
        unsafe { *input.index_unchecked(position as usize) }
    };

    unsafe {
        *output.index_unchecked_mut(position as usize) = value;
    }
}

#[spirv(compute(threads(256)))]
pub fn eedi3_copy_kept_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &CopyKeptPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    let position = linear_id_2d(gid.x, gid.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let field_row = position / push.width;
    let column = position % push.width;
    let kept_index = ((2 * field_row + push.offset) * push.width + column) as usize;
    let value = unsafe { *input.index_unchecked(kept_index) };

    unsafe {
        *output.index_unchecked_mut(kept_index) = value;
    }
}

#[spirv(compute(threads(256)))]
pub fn eedi3_copy_kept_both_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &CopyKeptPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] other_output: &mut [f32],
) {
    let position = linear_id_2d(gid.x, gid.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let field_row = position / push.width;
    let column = position % push.width;
    let kept_index = ((2 * field_row + push.offset) * push.width + column) as usize;
    let other_kept_index = ((2 * field_row + push.other_offset) * push.width + column) as usize;
    let value = unsafe { *input.index_unchecked(kept_index) };
    let other_value = unsafe { *input.index_unchecked(other_kept_index) };

    unsafe {
        *output.index_unchecked_mut(kept_index) = value;
        *other_output.index_unchecked_mut(other_kept_index) = other_value;
    }
}

#[inline(always)]
fn combine(first: i32, second: i32, vcheck: u32) -> i32 {
    if vcheck == 1 {
        first.min(second)
    } else if vcheck == 2 {
        (first + second + 1) >> 1
    } else {
        first.max(second)
    }
}

#[derive(Copy, Clone)]
struct CheckWeights {
    reciprocal0: f32,
    reciprocal1: f32,
    reciprocal2: f32,
    vthresh2: f32,
}

#[derive(Copy, Clone)]
struct CheckReads {
    here: i32,
    here_ahead: i32,
    here_behind: i32,
    checked_above: i32,
    unchecked_below: i32,
    kept_above: i32,
    kept_below: i32,
    kept_above_ahead: i32,
    kept_below_behind: i32,
}

#[inline(always)]
fn blend_strength(reads: &CheckReads, direction: i32, vcheck: u32, weights: &CheckWeights) -> f32 {
    let top = (reads.checked_above + reads.here_behind + 1) >> 1;
    let bottom = (reads.here_ahead + reads.unchecked_below + 1) >> 1;
    let top_variation = (reads.checked_above - reads.kept_above_ahead).abs()
        + (reads.here_ahead - reads.kept_above_ahead).abs();
    let bottom_variation = (reads.unchecked_below - reads.kept_below_behind).abs()
        + (reads.here_behind - reads.kept_below_behind).abs();
    let centre_variation = (reads.here - reads.kept_above).abs() + (reads.here - reads.kept_below).abs();
    let top_offset = (top - reads.kept_above).abs();
    let bottom_offset = (bottom - reads.kept_below).abs();
    let top_change = (top_variation - centre_variation).abs();
    let bottom_change = (bottom_variation - centre_variation).abs();
    let offset = combine(top_offset, bottom_offset, vcheck);
    let change = combine(top_change, bottom_change, vcheck);

    let offset_weight = offset as f32 * weights.reciprocal0;
    let change_weight = change as f32 * weights.reciprocal1;
    let lean_left = weights.vthresh2 - direction.abs() as f32;
    let lean_weight = (lean_left * weights.reciprocal2).max(0.0);

    offset_weight.max(change_weight).max(lean_weight)
}

#[inline(always)]
fn shifted(column: u32, shift: i32, width: u32) -> u32 {
    let moved = column as i32 + shift;
    moved.clamp(0, width as i32 - 1) as u32
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "EEDI3 fallback helper")]
fn fallback_with_near(
    input: &[f32],
    sclip: &[f32],
    row: u32,
    column: u32,
    width: u32,
    height: u32,
    peak: u32,
    has_sclip: bool,
    near_above: i32,
    near_below: i32,
) -> i32 {
    if has_sclip {
        unsafe { *sclip.index_unchecked((row * width + column) as usize) as i32 }
    } else {
        let signed_row = row as i32;
        let signed_column = column as i32;
        let far_above_start = row_start(signed_row - 3, width, height);
        let far_below_start = row_start(signed_row + 3, width, height);
        let far_above = sample_at(input, far_above_start, signed_column, width);
        let far_below = sample_at(input, far_below_start, signed_column, width);
        let numerator = 9 * (near_above + near_below) - (far_above + far_below) + 8;
        clamped_sixteenth(numerator, peak)
    }
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "EEDI3 fallback helper")]
fn fallback_value(
    input: &[f32],
    sclip: &[f32],
    row: u32,
    column: u32,
    width: u32,
    height: u32,
    peak: u32,
    has_sclip: bool,
) -> i32 {
    if has_sclip {
        unsafe { *sclip.index_unchecked((row * width + column) as usize) as i32 }
    } else {
        let near_above = unsafe { *input.index_unchecked(((row - 1) * width + column) as usize) as i32 };
        let near_below = unsafe { *input.index_unchecked(((row + 1) * width + column) as usize) as i32 };
        fallback_with_near(
            input, sclip, row, column, width, height, peak, false, near_above, near_below,
        )
    }
}

#[inline(always)]
fn check_direction(directions: &[i32], here_start: u32, width: u32, column: u32) -> i32 {
    let above_start = here_start - width;
    let below_start = here_start + width;
    let direction = unsafe { *directions.index_unchecked((here_start + column) as usize) };
    let direction_above = unsafe { *directions.index_unchecked((above_start + column) as usize) };
    let direction_below = unsafe { *directions.index_unchecked((below_start + column) as usize) };
    let opposed = (direction * direction_above).max(direction * direction_below) < 0;
    let neither = direction_above == 0 && direction_below == 0;

    if direction != 0 && !opposed && !neither {
        direction
    } else {
        0
    }
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "EEDI3 reliability check blend helper")]
fn resolve_nonzero_direction(
    input: &[f32],
    rebuilt: &[f32],
    sclip: &[f32],
    checked_above: i32,
    direction: i32,
    column: u32,
    ahead: u32,
    field_row: u32,
    width: u32,
    height: u32,
    row: u32,
    peak: u32,
    vcheck: u32,
    weights: &CheckWeights,
    has_sclip: bool,
) -> i32 {
    let here_start = field_row * width;
    let below_start = here_start + width;
    let kept_above_start = (row - 1) * width;
    let kept_below_start = (row + 1) * width;
    let behind = shifted(column, -direction, width);
    let reads = CheckReads {
        here: unsafe { *rebuilt.index_unchecked((here_start + column) as usize) as i32 },
        here_ahead: unsafe { *rebuilt.index_unchecked((here_start + ahead) as usize) as i32 },
        here_behind: unsafe { *rebuilt.index_unchecked((here_start + behind) as usize) as i32 },
        checked_above,
        unchecked_below: unsafe { *rebuilt.index_unchecked((below_start + behind) as usize) as i32 },
        kept_above: unsafe { *input.index_unchecked((kept_above_start + column) as usize) as i32 },
        kept_below: unsafe { *input.index_unchecked((kept_below_start + column) as usize) as i32 },
        kept_above_ahead: unsafe { *input.index_unchecked((kept_above_start + ahead) as usize) as i32 },
        kept_below_behind: unsafe { *input.index_unchecked((kept_below_start + behind) as usize) as i32 },
    };

    let strongest = blend_strength(&reads, direction, vcheck, weights);
    if strongest <= 0.0 {
        return reads.here;
    }

    let fallback = fallback_with_near(
        input,
        sclip,
        row,
        column,
        width,
        height,
        peak,
        has_sclip,
        reads.kept_above,
        reads.kept_below,
    );
    if strongest >= 1.0 {
        return fallback;
    }

    let keep = 1.0 - strongest;
    let kept_part = mul_exact(keep, reads.here as f32);
    let fallback_part = mul_exact(strongest, fallback as f32);
    let blended = kept_part + fallback_part;

    blended as i32
}

#[spirv(compute(threads(256)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds buffers and constants"
)]
pub fn eedi3_check_row_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &CheckRowPush,
    #[spirv(spec_constant(id = 0, default = 0))] has_sclip_flag: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] rebuilt: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] directions: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] sclip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] output: &mut [f32],
) {
    let column = linear_id_2d(gid.x, gid.y, push.row_stride);
    if column >= push.width {
        return;
    }

    let row = plane_row(push.field_row, push.first_rebuilt);
    let checked_start = (row - 2) * push.width;
    let has_sclip = has_sclip_flag != 0;
    let weights = CheckWeights {
        reciprocal0: push.reciprocal0,
        reciprocal1: push.reciprocal1,
        reciprocal2: push.reciprocal2,
        vthresh2: push.vthresh2,
    };

    let direction = check_direction(directions, push.field_row * push.width, push.width, column);
    let value = if direction != 0 {
        let ahead = shifted(column, direction, push.width);
        let checked_above = unsafe { *output.index_unchecked((checked_start + ahead) as usize) as i32 };
        resolve_nonzero_direction(
            input,
            rebuilt,
            sclip,
            checked_above,
            direction,
            column,
            ahead,
            push.field_row,
            push.width,
            push.height,
            row,
            push.peak,
            push.vcheck,
            &weights,
            has_sclip,
        )
    } else {
        fallback_value(
            input,
            sclip,
            row,
            column,
            push.width,
            push.height,
            push.peak,
            has_sclip,
        )
    };

    unsafe {
        *output.index_unchecked_mut((row * push.width + column) as usize) = value as f32;
    }
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "EEDI3 persistent parity helper")]
fn check_parity<const THREADS: u32>(
    input: &[f32],
    rebuilt: &[f32],
    directions: &[i32],
    sclip: &[f32],
    output: &mut [f32],
    written: &mut [i32; PERSISTENT_WRITTEN_LEN],
    lid_x: u32,
    width: u32,
    height: u32,
    rows: u32,
    first_rebuilt: u32,
    peak: u32,
    vcheck: u32,
    weights: &CheckWeights,
    has_sclip: bool,
) {
    let mut field_row = 0u32;
    while field_row < rows {
        let row = plane_row(field_row, first_rebuilt);
        let rebuilt_start = row * width;
        let here_start = field_row * width;
        let here_half = (field_row & 1) * PERSISTENT_CAPACITY;
        let above_half = PERSISTENT_CAPACITY - here_half;
        let is_checked = row >= 2 && row + 3 <= height;

        let mut column = lid_x;
        while column < width {
            let value = if is_checked {
                let direction = check_direction(directions, here_start, width, column);
                if direction != 0 {
                    let ahead = shifted(column, direction, width);
                    let checked_above = unsafe { *written.index_unchecked((above_half + ahead) as usize) };
                    resolve_nonzero_direction(
                        input,
                        rebuilt,
                        sclip,
                        checked_above,
                        direction,
                        column,
                        ahead,
                        field_row,
                        width,
                        height,
                        row,
                        peak,
                        vcheck,
                        weights,
                        has_sclip,
                    )
                } else {
                    fallback_value(input, sclip, row, column, width, height, peak, has_sclip)
                }
            } else {
                unsafe { *rebuilt.index_unchecked((here_start + column) as usize) as i32 }
            };

            unsafe {
                *written.index_unchecked_mut((here_half + column) as usize) = value;
                *output.index_unchecked_mut((rebuilt_start + column) as usize) = value as f32;
            }
            column += THREADS;
        }

        workgroup_memory_barrier_with_group_sync();
        field_row += 1;
    }
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "Shared persistent single-parity entry helper"
)]
fn persistent_check_one_entry<const THREADS: u32>(
    lid: UVec3,
    push: &PersistentCheckPush,
    has_sclip_flag: u32,
    input: &[f32],
    rebuilt: &[f32],
    directions: &[i32],
    sclip: &[f32],
    output: &mut [f32],
    written: &mut [i32; PERSISTENT_WRITTEN_LEN],
) {
    let weights = CheckWeights {
        reciprocal0: push.reciprocal0,
        reciprocal1: push.reciprocal1,
        reciprocal2: push.reciprocal2,
        vthresh2: push.vthresh2,
    };

    check_parity::<THREADS>(
        input,
        rebuilt,
        directions,
        sclip,
        output,
        written,
        lid.x,
        push.width,
        push.height,
        push.rows,
        push.first_rebuilt,
        push.peak,
        push.vcheck,
        &weights,
        has_sclip_flag != 0,
    );
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "Shared persistent dual-parity entry helper"
)]
fn persistent_check_two_entry<const THREADS: u32>(
    wg_id: UVec3,
    lid: UVec3,
    push: &PersistentCheckPush,
    has_sclip_flag: u32,
    input: &[f32],
    sclip: &[f32],
    rebuilt: &[f32],
    directions: &[i32],
    output: &mut [f32],
    other_rebuilt: &[f32],
    other_directions: &[i32],
    other_output: &mut [f32],
    written: &mut [i32; PERSISTENT_WRITTEN_LEN],
) {
    let weights = CheckWeights {
        reciprocal0: push.reciprocal0,
        reciprocal1: push.reciprocal1,
        reciprocal2: push.reciprocal2,
        vthresh2: push.vthresh2,
    };
    let has_sclip = has_sclip_flag != 0;

    if wg_id.x == 0 {
        check_parity::<THREADS>(
            input,
            rebuilt,
            directions,
            sclip,
            output,
            written,
            lid.x,
            push.width,
            push.height,
            push.rows,
            push.first_rebuilt,
            push.peak,
            push.vcheck,
            &weights,
            has_sclip,
        );
    } else {
        check_parity::<THREADS>(
            input,
            other_rebuilt,
            other_directions,
            sclip,
            other_output,
            written,
            lid.x,
            push.width,
            push.height,
            push.rows,
            push.other_first_rebuilt,
            push.peak,
            push.vcheck,
            &weights,
            has_sclip,
        );
    }
}

#[spirv(compute(threads(256)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup state and buffers"
)]
pub fn eedi3_persistent_check_kernel(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &PersistentCheckPush,
    #[spirv(spec_constant(id = 0, default = 0))] has_sclip_flag: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] rebuilt: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] directions: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] sclip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] output: &mut [f32],
    #[spirv(workgroup)] written: &mut [i32; PERSISTENT_WRITTEN_LEN],
) {
    persistent_check_one_entry::<256>(
        lid,
        push,
        has_sclip_flag,
        input,
        rebuilt,
        directions,
        sclip,
        output,
        written,
    );
}

#[spirv(compute(threads(256)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup state and buffers"
)]
pub fn eedi3_persistent_checks_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &PersistentCheckPush,
    #[spirv(spec_constant(id = 0, default = 0))] has_sclip_flag: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] sclip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] rebuilt: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] directions: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] output: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] other_rebuilt: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] other_directions: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] other_output: &mut [f32],
    #[spirv(workgroup)] written: &mut [i32; PERSISTENT_WRITTEN_LEN],
) {
    persistent_check_two_entry::<256>(
        wg_id,
        lid,
        push,
        has_sclip_flag,
        input,
        sclip,
        rebuilt,
        directions,
        output,
        other_rebuilt,
        other_directions,
        other_output,
        written,
    );
}

#[spirv(compute(threads(512)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup state and buffers"
)]
pub fn eedi3_persistent_check_w512_kernel(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &PersistentCheckPush,
    #[spirv(spec_constant(id = 0, default = 0))] has_sclip_flag: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] rebuilt: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] directions: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] sclip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] output: &mut [f32],
    #[spirv(workgroup)] written: &mut [i32; PERSISTENT_WRITTEN_LEN],
) {
    persistent_check_one_entry::<512>(
        lid,
        push,
        has_sclip_flag,
        input,
        rebuilt,
        directions,
        sclip,
        output,
        written,
    );
}

#[spirv(compute(threads(512)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup state and buffers"
)]
pub fn eedi3_persistent_checks_w512_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &PersistentCheckPush,
    #[spirv(spec_constant(id = 0, default = 0))] has_sclip_flag: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] sclip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] rebuilt: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] directions: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] output: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] other_rebuilt: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] other_directions: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] other_output: &mut [f32],
    #[spirv(workgroup)] written: &mut [i32; PERSISTENT_WRITTEN_LEN],
) {
    persistent_check_two_entry::<512>(
        wg_id,
        lid,
        push,
        has_sclip_flag,
        input,
        sclip,
        rebuilt,
        directions,
        output,
        other_rebuilt,
        other_directions,
        other_output,
        written,
    );
}

#[spirv(compute(threads(1024)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup state and buffers"
)]
pub fn eedi3_persistent_check_w1024_kernel(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &PersistentCheckPush,
    #[spirv(spec_constant(id = 0, default = 0))] has_sclip_flag: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] rebuilt: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] directions: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] sclip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] output: &mut [f32],
    #[spirv(workgroup)] written: &mut [i32; PERSISTENT_WRITTEN_LEN],
) {
    persistent_check_one_entry::<1024>(
        lid,
        push,
        has_sclip_flag,
        input,
        rebuilt,
        directions,
        sclip,
        output,
        written,
    );
}

#[spirv(compute(threads(1024)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup state and buffers"
)]
pub fn eedi3_persistent_checks_w1024_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &PersistentCheckPush,
    #[spirv(spec_constant(id = 0, default = 0))] has_sclip_flag: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] sclip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] rebuilt: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] directions: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] output: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] other_rebuilt: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] other_directions: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] other_output: &mut [f32],
    #[spirv(workgroup)] written: &mut [i32; PERSISTENT_WRITTEN_LEN],
) {
    persistent_check_two_entry::<1024>(
        wg_id,
        lid,
        push,
        has_sclip_flag,
        input,
        sclip,
        rebuilt,
        directions,
        output,
        other_rebuilt,
        other_directions,
        other_output,
        written,
    );
}
