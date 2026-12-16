use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::{UVec3, UVec4};
use spirv_std::spirv;

use super::check::{
    PERSISTENT_CAPACITY,
    PersistentCheckPush,
    check_direction,
    combine,
    fallback_value,
    fallback_with_near,
    shifted,
};
use super::exact::mul_exact;
use super::plane_row;

const STATUS_NEEDS_CHECK: u32 = 0x8000;
const PERSISTENT_WRITTEN_LEN: usize = (2 * PERSISTENT_CAPACITY) as usize;

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "EEDI3 check-prep pixel helper")]
fn prepare_check_sample<const SPARSE: bool>(
    input: &[f32],
    rebuilt: &[f32],
    directions: &[i32],
    sclip: &[f32],
    output: &mut [f32],
    prep: &mut [UVec4],
    column: u32,
    field_row: u32,
    first_rebuilt: u32,
    push: &PersistentCheckPush,
    has_sclip: bool,
) -> u32 {
    let width = push.width;
    let height = push.height;
    let peak = push.peak;
    let vcheck = push.vcheck;
    let kept_row = 2 * field_row + (1 - first_rebuilt);
    let kept_index = (kept_row * width + column) as usize;
    let kept_sample = unsafe { *input.index_unchecked(kept_index) };
    unsafe {
        *output.index_unchecked_mut(kept_index) = kept_sample;
    }

    let row = plane_row(field_row, first_rebuilt);
    let here_start = field_row * width;
    let prep_index = (here_start + column) as usize;
    let out_index = (row * width + column) as usize;
    let is_checked = row >= 2 && row + 3 <= height;

    if !is_checked {
        let value = unsafe { *rebuilt.index_unchecked(prep_index) as i32 };
        unsafe {
            if !SPARSE {
                *prep.index_unchecked_mut(prep_index) = UVec4::new(value as u32, 0, 0, 0);
            }
            *output.index_unchecked_mut(out_index) = value as f32;
        }
        return (value as u32) & 0x3ff;
    }

    let direction = check_direction(directions, here_start, width, column);
    if direction == 0 {
        let fallback = fallback_value(input, sclip, row, column, width, height, peak, has_sclip);
        unsafe {
            if !SPARSE {
                *prep.index_unchecked_mut(prep_index) = UVec4::new(fallback as u32, 0, 0, 0);
            }
            *output.index_unchecked_mut(out_index) = fallback as f32;
        }
        return (fallback as u32) & 0x3ff;
    }

    let ahead = shifted(column, direction, width);
    let behind = shifted(column, -direction, width);
    let below_start = here_start + width;
    let kept_above_start = (row - 1) * width;
    let kept_below_start = (row + 1) * width;

    let here = unsafe { *rebuilt.index_unchecked(prep_index) as i32 };
    let here_ahead = unsafe { *rebuilt.index_unchecked((here_start + ahead) as usize) as i32 };
    let here_behind = unsafe { *rebuilt.index_unchecked((here_start + behind) as usize) as i32 };
    let unchecked_below = unsafe { *rebuilt.index_unchecked((below_start + behind) as usize) as i32 };
    let kept_above = unsafe { *input.index_unchecked((kept_above_start + column) as usize) as i32 };
    let kept_below = unsafe { *input.index_unchecked((kept_below_start + column) as usize) as i32 };
    let kept_above_ahead = unsafe { *input.index_unchecked((kept_above_start + ahead) as usize) as i32 };
    let kept_below_behind = unsafe { *input.index_unchecked((kept_below_start + behind) as usize) as i32 };

    let bottom = (here_ahead + unchecked_below + 1) >> 1;
    let bottom_variation =
        (unchecked_below - kept_below_behind).abs() + (here_behind - kept_below_behind).abs();
    let centre_variation = (here - kept_above).abs() + (here - kept_below).abs();
    let bottom_offset = (bottom - kept_below).abs();
    let bottom_change = (bottom_variation - centre_variation).abs();
    let ha_diff = (here_ahead - kept_above_ahead).abs();

    let fallback = fallback_with_near(
        input, sclip, row, column, width, height, peak, has_sclip, kept_above, kept_below,
    );

    let lean_left = push.vthresh2 - direction.abs() as f32;
    let lean_weight = (lean_left * push.reciprocal2).max(0.0);
    let bottom_forces_fallback = if vcheck == 3 {
        bottom_offset as f32 * push.reciprocal0 >= 1.0 || bottom_change as f32 * push.reciprocal1 >= 1.0
    } else if vcheck == 2 {
        ((bottom_offset + 1) >> 1) as f32 * push.reciprocal0 >= 1.0
            || ((bottom_change + 1) >> 1) as f32 * push.reciprocal1 >= 1.0
    } else {
        false
    };

    if lean_weight >= 1.0 || bottom_forces_fallback {
        unsafe {
            if !SPARSE {
                *prep.index_unchecked_mut(prep_index) = UVec4::new(fallback as u32, 0, 0, 0);
            }
            *output.index_unchecked_mut(out_index) = fallback as f32;
        }
        return (fallback as u32) & 0x3ff;
    }

    let word0 = (fallback as u32) | ((here as u32) << 10) | ((here_behind as u32) << 20);
    let word1 = (kept_above as u32) | ((kept_above_ahead as u32) << 10) | ((ha_diff as u32) << 20);
    let word2 = (centre_variation as u32) | ((bottom_offset as u32) << 11) | ((bottom_change as u32) << 21);
    let word3 = direction as u32;

    unsafe {
        *prep.index_unchecked_mut(prep_index) = UVec4::new(word0, word1, word2, word3);
    }
    STATUS_NEEDS_CHECK
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds buffers and constants"
)]
pub fn eedi3_check_prep_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &PersistentCheckPush,
    #[spirv(spec_constant(id = 0, default = 0))] has_sclip_flag: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] rebuilt: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] directions: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] sclip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] output: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] prep: &mut [UVec4],
) {
    if gid.x >= push.width || gid.y >= push.rows {
        return;
    }

    let _ = prepare_check_sample::<false>(
        input,
        rebuilt,
        directions,
        sclip,
        output,
        prep,
        gid.x,
        gid.y,
        push.first_rebuilt,
        push,
        has_sclip_flag != 0,
    );
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds both fields' buffers and constants"
)]
pub fn eedi3_check_prep_both_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &PersistentCheckPush,
    #[spirv(spec_constant(id = 0, default = 0))] has_sclip_flag: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] sclip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] rebuilt: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] directions: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] output: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] prep: &mut [UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] other_rebuilt: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] other_directions: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] other_output: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] other_prep: &mut [UVec4],
) {
    if gid.x >= push.width || gid.y >= push.rows {
        return;
    }

    let has_sclip = has_sclip_flag != 0;
    if wg_id.z == 0 {
        let _ = prepare_check_sample::<false>(
            input,
            rebuilt,
            directions,
            sclip,
            output,
            prep,
            gid.x,
            gid.y,
            push.first_rebuilt,
            push,
            has_sclip,
        );
    } else {
        let _ = prepare_check_sample::<false>(
            input,
            other_rebuilt,
            other_directions,
            sclip,
            other_output,
            other_prep,
            gid.x,
            gid.y,
            push.other_first_rebuilt,
            push,
            has_sclip,
        );
    }
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds buffers and constants"
)]
pub fn eedi3_check_prep_sparse_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &PersistentCheckPush,
    #[spirv(spec_constant(id = 0, default = 0))] has_sclip_flag: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] rebuilt: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] directions: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] sclip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] output: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] status: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] prep: &mut [UVec4],
) {
    if gid.x >= push.width || gid.y >= push.rows {
        return;
    }

    let entry = prepare_check_sample::<true>(
        input,
        rebuilt,
        directions,
        sclip,
        output,
        prep,
        gid.x,
        gid.y,
        push.first_rebuilt,
        push,
        has_sclip_flag != 0,
    );
    unsafe {
        *status.index_unchecked_mut((gid.y * push.width + gid.x) as usize) = entry;
    }
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds both fields' buffers and constants"
)]
pub fn eedi3_check_prep_sparse_both_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &PersistentCheckPush,
    #[spirv(spec_constant(id = 0, default = 0))] has_sclip_flag: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] sclip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] rebuilt: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] directions: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] output: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] status: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] prep: &mut [UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] other_rebuilt: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] other_directions: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] other_output: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 10)] other_status: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 11)] other_prep: &mut [UVec4],
) {
    if gid.x >= push.width || gid.y >= push.rows {
        return;
    }

    let has_sclip = has_sclip_flag != 0;
    let status_index = (gid.y * push.width + gid.x) as usize;
    if wg_id.z == 0 {
        let entry = prepare_check_sample::<true>(
            input,
            rebuilt,
            directions,
            sclip,
            output,
            prep,
            gid.x,
            gid.y,
            push.first_rebuilt,
            push,
            has_sclip,
        );
        unsafe {
            *status.index_unchecked_mut(status_index) = entry;
        }
    } else {
        let entry = prepare_check_sample::<true>(
            input,
            other_rebuilt,
            other_directions,
            sclip,
            other_output,
            other_prep,
            gid.x,
            gid.y,
            push.other_first_rebuilt,
            push,
            has_sclip,
        );
        unsafe {
            *other_status.index_unchecked_mut(status_index) = entry;
        }
    }
}

#[inline(always)]
fn resolve_prep_state(
    state: UVec4,
    written: &[i32; PERSISTENT_WRITTEN_LEN],
    above_half: u32,
    column: u32,
    width: u32,
    push: &PersistentCheckPush,
) -> i32 {
    let direction = state.w as i32;
    let fallback = (state.x & 0x3ff) as i32;
    let here = ((state.x >> 10) & 0x3ff) as i32;
    let here_behind = ((state.x >> 20) & 0x3ff) as i32;
    let kept_above = (state.y & 0x3ff) as i32;
    let kept_above_ahead = ((state.y >> 10) & 0x3ff) as i32;
    let ha_diff = ((state.y >> 20) & 0x3ff) as i32;
    let centre_variation = (state.z & 0x7ff) as i32;
    let bottom_offset = ((state.z >> 11) & 0x3ff) as i32;
    let bottom_change = (state.z >> 21) as i32;

    let ahead = shifted(column, direction, width);
    let checked_above = unsafe { *written.index_unchecked((above_half + ahead) as usize) };

    let top = (checked_above + here_behind + 1) >> 1;
    let top_variation = (checked_above - kept_above_ahead).abs() + ha_diff;
    let top_offset = (top - kept_above).abs();
    let top_change = (top_variation - centre_variation).abs();
    let offset = combine(top_offset, bottom_offset, push.vcheck);
    let change = combine(top_change, bottom_change, push.vcheck);

    let offset_weight = offset as f32 * push.reciprocal0;
    let change_weight = change as f32 * push.reciprocal1;
    let lean_left = push.vthresh2 - direction.abs() as f32;
    let lean_weight = (lean_left * push.reciprocal2).max(0.0);
    let strongest = offset_weight.max(change_weight).max(lean_weight);

    if strongest <= 0.0 {
        here
    } else if strongest >= 1.0 {
        fallback
    } else {
        let keep = 1.0 - strongest;
        let kept_part = mul_exact(keep, here as f32);
        let fallback_part = mul_exact(strongest, fallback as f32);
        let blended = kept_part + fallback_part;
        blended as i32
    }
}

#[inline(always)]
fn check_parity_prep<const THREADS: u32>(
    prep: &[UVec4],
    output: &mut [f32],
    written: &mut [i32; PERSISTENT_WRITTEN_LEN],
    lid_x: u32,
    first_rebuilt: u32,
    push: &PersistentCheckPush,
) {
    let width = push.width;
    let rows = push.rows;
    let mut field_row = 0u32;
    while field_row < rows {
        let row = plane_row(field_row, first_rebuilt);
        let rebuilt_start = row * width;
        let here_start = field_row * width;
        let here_half = (field_row & 1) * PERSISTENT_CAPACITY;
        let above_half = PERSISTENT_CAPACITY - here_half;

        let mut column = lid_x;
        while column < width {
            let state = unsafe { *prep.index_unchecked((here_start + column) as usize) };
            let direction = state.w as i32;

            if direction == 0 {
                let value = state.x as i32;
                unsafe {
                    *written.index_unchecked_mut((here_half + column) as usize) = value;
                }
            } else {
                let value = resolve_prep_state(state, written, above_half, column, width, push);
                unsafe {
                    *written.index_unchecked_mut((here_half + column) as usize) = value;
                    *output.index_unchecked_mut((rebuilt_start + column) as usize) = value as f32;
                }
            }

            column += THREADS;
        }

        workgroup_memory_barrier_with_group_sync();
        field_row += 1;
    }
}

#[inline(always)]
fn check_parity_prep_sparse<const THREADS: u32>(
    status: &[u32],
    prep: &[UVec4],
    output: &mut [f32],
    written: &mut [i32; PERSISTENT_WRITTEN_LEN],
    lid_x: u32,
    first_rebuilt: u32,
    push: &PersistentCheckPush,
) {
    let width = push.width;
    let rows = push.rows;
    let mut field_row = 0u32;
    while field_row < rows {
        let row = plane_row(field_row, first_rebuilt);
        let rebuilt_start = row * width;
        let here_start = field_row * width;
        let here_half = (field_row & 1) * PERSISTENT_CAPACITY;
        let above_half = PERSISTENT_CAPACITY - here_half;

        let mut column = lid_x;
        while column < width {
            let entry = unsafe { *status.index_unchecked((here_start + column) as usize) };
            let value = if (entry & STATUS_NEEDS_CHECK) == 0 {
                entry as i32
            } else {
                let state = unsafe { *prep.index_unchecked((here_start + column) as usize) };
                let resolved = resolve_prep_state(state, written, above_half, column, width, push);
                unsafe {
                    *output.index_unchecked_mut((rebuilt_start + column) as usize) = resolved as f32;
                }
                resolved
            };

            unsafe {
                *written.index_unchecked_mut((here_half + column) as usize) = value;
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
    reason = "Shared compact persistent dual-parity entry helper"
)]
fn persistent_prep_two_entry<const THREADS: u32>(
    wg_id: UVec3,
    lid: UVec3,
    push: &PersistentCheckPush,
    prep: &[UVec4],
    output: &mut [f32],
    other_prep: &[UVec4],
    other_output: &mut [f32],
    written: &mut [i32; PERSISTENT_WRITTEN_LEN],
) {
    if wg_id.x == 0 {
        check_parity_prep::<THREADS>(prep, output, written, lid.x, push.first_rebuilt, push);
    } else {
        check_parity_prep::<THREADS>(
            other_prep,
            other_output,
            written,
            lid.x,
            push.other_first_rebuilt,
            push,
        );
    }
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "Shared sparse compact persistent dual-parity entry helper"
)]
fn persistent_prep_sparse_two_entry<const THREADS: u32>(
    wg_id: UVec3,
    lid: UVec3,
    push: &PersistentCheckPush,
    status: &[u32],
    prep: &[UVec4],
    output: &mut [f32],
    other_status: &[u32],
    other_prep: &[UVec4],
    other_output: &mut [f32],
    written: &mut [i32; PERSISTENT_WRITTEN_LEN],
) {
    if wg_id.x == 0 {
        check_parity_prep_sparse::<THREADS>(status, prep, output, written, lid.x, push.first_rebuilt, push);
    } else {
        check_parity_prep_sparse::<THREADS>(
            other_status,
            other_prep,
            other_output,
            written,
            lid.x,
            push.other_first_rebuilt,
            push,
        );
    }
}

#[spirv(compute(threads(256)))]
pub fn eedi3_persistent_check_prep_w256_kernel(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &PersistentCheckPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] prep: &[UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(workgroup)] written: &mut [i32; PERSISTENT_WRITTEN_LEN],
) {
    check_parity_prep::<256>(prep, output, written, lid.x, push.first_rebuilt, push);
}

#[spirv(compute(threads(256)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup state and buffers"
)]
pub fn eedi3_persistent_checks_prep_w256_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &PersistentCheckPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] prep: &[UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] other_prep: &[UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] other_output: &mut [f32],
    #[spirv(workgroup)] written: &mut [i32; PERSISTENT_WRITTEN_LEN],
) {
    persistent_prep_two_entry::<256>(wg_id, lid, push, prep, output, other_prep, other_output, written);
}

#[spirv(compute(threads(512)))]
pub fn eedi3_persistent_check_prep_w512_kernel(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &PersistentCheckPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] prep: &[UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(workgroup)] written: &mut [i32; PERSISTENT_WRITTEN_LEN],
) {
    check_parity_prep::<512>(prep, output, written, lid.x, push.first_rebuilt, push);
}

#[spirv(compute(threads(512)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup state and buffers"
)]
pub fn eedi3_persistent_checks_prep_w512_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &PersistentCheckPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] prep: &[UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] other_prep: &[UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] other_output: &mut [f32],
    #[spirv(workgroup)] written: &mut [i32; PERSISTENT_WRITTEN_LEN],
) {
    persistent_prep_two_entry::<512>(wg_id, lid, push, prep, output, other_prep, other_output, written);
}

#[spirv(compute(threads(1024)))]
pub fn eedi3_persistent_check_prep_w1024_kernel(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &PersistentCheckPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] prep: &[UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(workgroup)] written: &mut [i32; PERSISTENT_WRITTEN_LEN],
) {
    check_parity_prep::<1024>(prep, output, written, lid.x, push.first_rebuilt, push);
}

#[spirv(compute(threads(1024)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup state and buffers"
)]
pub fn eedi3_persistent_checks_prep_w1024_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &PersistentCheckPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] prep: &[UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] other_prep: &[UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] other_output: &mut [f32],
    #[spirv(workgroup)] written: &mut [i32; PERSISTENT_WRITTEN_LEN],
) {
    persistent_prep_two_entry::<1024>(wg_id, lid, push, prep, output, other_prep, other_output, written);
}

#[spirv(compute(threads(256)))]
pub fn eedi3_persistent_check_prep_sparse_w256_kernel(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &PersistentCheckPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] status: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] prep: &[UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
    #[spirv(workgroup)] written: &mut [i32; PERSISTENT_WRITTEN_LEN],
) {
    check_parity_prep_sparse::<256>(status, prep, output, written, lid.x, push.first_rebuilt, push);
}

#[spirv(compute(threads(256)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup state and buffers"
)]
pub fn eedi3_persistent_checks_prep_sparse_w256_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &PersistentCheckPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] status: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] prep: &[UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] other_status: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] other_prep: &[UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] other_output: &mut [f32],
    #[spirv(workgroup)] written: &mut [i32; PERSISTENT_WRITTEN_LEN],
) {
    persistent_prep_sparse_two_entry::<256>(
        wg_id,
        lid,
        push,
        status,
        prep,
        output,
        other_status,
        other_prep,
        other_output,
        written,
    );
}

#[spirv(compute(threads(512)))]
pub fn eedi3_persistent_check_prep_sparse_w512_kernel(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &PersistentCheckPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] status: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] prep: &[UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
    #[spirv(workgroup)] written: &mut [i32; PERSISTENT_WRITTEN_LEN],
) {
    check_parity_prep_sparse::<512>(status, prep, output, written, lid.x, push.first_rebuilt, push);
}

#[spirv(compute(threads(512)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup state and buffers"
)]
pub fn eedi3_persistent_checks_prep_sparse_w512_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &PersistentCheckPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] status: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] prep: &[UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] other_status: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] other_prep: &[UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] other_output: &mut [f32],
    #[spirv(workgroup)] written: &mut [i32; PERSISTENT_WRITTEN_LEN],
) {
    persistent_prep_sparse_two_entry::<512>(
        wg_id,
        lid,
        push,
        status,
        prep,
        output,
        other_status,
        other_prep,
        other_output,
        written,
    );
}

#[spirv(compute(threads(1024)))]
pub fn eedi3_persistent_check_prep_sparse_w1024_kernel(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &PersistentCheckPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] status: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] prep: &[UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
    #[spirv(workgroup)] written: &mut [i32; PERSISTENT_WRITTEN_LEN],
) {
    check_parity_prep_sparse::<1024>(status, prep, output, written, lid.x, push.first_rebuilt, push);
}

#[spirv(compute(threads(1024)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup state and buffers"
)]
pub fn eedi3_persistent_checks_prep_sparse_w1024_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &PersistentCheckPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] status: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] prep: &[UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] other_status: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] other_prep: &[UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] other_output: &mut [f32],
    #[spirv(workgroup)] written: &mut [i32; PERSISTENT_WRITTEN_LEN],
) {
    persistent_prep_sparse_two_entry::<1024>(
        wg_id,
        lid,
        push,
        status,
        prep,
        output,
        other_status,
        other_prep,
        other_output,
        written,
    );
}
