use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::lines::{line_shape, sample_index};
use crate::{Sample, fold};

const LANES: u32 = 16;
const GROUPS: u32 = 16;
const RUN: u32 = 8;
const SEGMENT: u32 = GROUPS * RUN;
const SPAN: u32 = 112;
const CHUNK: u32 = SEGMENT + SPAN - 1;
const STRIDE: u32 = LANES + 1;
const STAGED_LEN: usize = (CHUNK * STRIDE) as usize;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct StagedPush {
    pub width: u32,
    pub height: u32,
    pub radius: u32,
}

#[inline(always)]
fn padded_tap_count(radius: u32) -> u32 {
    let tap_count = 2 * radius + 1;
    tap_count.div_ceil(RUN) * RUN
}

#[inline(always)]
fn fast_fold(index: i32, limit: u32, clamp: u32) -> u32 {
    if index >= 0 && (index as u32) < limit {
        index as u32
    } else {
        fold(index, limit, clamp)
    }
}

#[inline(always)]
fn moved_slot(lid: UVec3, step: u32, along_rows: u32) -> (u32, u32) {
    if along_rows != 0 {
        (lid.y, lid.x + step * LANES)
    } else {
        (lid.x, lid.y + step * GROUPS)
    }
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "internal shader helper")]
fn load_lines<T: Sample>(
    wg_id: UVec3,
    lid: UVec3,
    input: &[T],
    staged: &mut [f32; STAGED_LEN],
    first_position: i32,
    count: u32,
    width: u32,
    height: u32,
    along_rows: u32,
    clamp: u32,
) {
    let (line_length, line_count) = line_shape(width, height, along_rows);
    let first_line = wg_id.y * LANES;
    let last_line = line_count - 1;
    let steps = count.div_ceil(GROUPS);

    for step in 0..steps {
        let (local_line, local_position) = moved_slot(lid, step, along_rows);
        if local_position < count {
            let candidate = first_line + local_line;
            let line = if candidate < last_line {
                candidate
            } else {
                last_line
            };
            let position = fast_fold(first_position + local_position as i32, line_length, clamp);
            let index = sample_index(line, position, width, along_rows);
            let sample = unsafe { *input.index_unchecked(index as usize) }.to_f32();
            unsafe {
                *staged.index_unchecked_mut((local_position * STRIDE + local_line) as usize) = sample;
            }
        }
    }
}

#[inline(always)]
fn store_lines<T: Sample>(
    wg_id: UVec3,
    lid: UVec3,
    staged: &[f32; STAGED_LEN],
    output: &mut [T],
    width: u32,
    height: u32,
    along_rows: u32,
) {
    let (line_length, line_count) = line_shape(width, height, along_rows);
    let first_line = wg_id.y * LANES;
    let first_position = wg_id.x * SEGMENT;
    let steps = SEGMENT / GROUPS;

    for step in 0..steps {
        let (local_line, local_position) = moved_slot(lid, step, along_rows);
        let line = first_line + local_line;
        let position = first_position + local_position;
        if line < line_count && position < line_length {
            let index = sample_index(line, position, width, along_rows);
            let total = unsafe { *staged.index_unchecked((local_position * STRIDE + local_line) as usize) };
            unsafe {
                *output.index_unchecked_mut(index as usize) = T::from_f32(total);
            }
        }
    }
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "internal shader helper")]
fn run_staged<T: Sample>(
    wg_id: UVec3,
    lid: UVec3,
    input: &[T],
    weights: &[f32],
    output: &mut [T],
    staged: &mut [f32; STAGED_LEN],
    push: &StagedPush,
    along_rows: u32,
    clamp: u32,
) {
    let mut t0 = 0.0f32;
    let mut t1 = 0.0f32;
    let mut t2 = 0.0f32;
    let mut t3 = 0.0f32;
    let mut t4 = 0.0f32;
    let mut t5 = 0.0f32;
    let mut t6 = 0.0f32;
    let mut t7 = 0.0f32;

    let tap_count = padded_tap_count(push.radius);
    let chunk_count = tap_count.div_ceil(SPAN);
    let window_start = (wg_id.x * SEGMENT) as i32 - push.radius as i32;
    let lane = lid.x;
    let first_output = lid.y * RUN;

    for chunk in 0..chunk_count {
        let first_tap = chunk * SPAN;
        let remaining = tap_count - first_tap;
        let chunk_taps = if remaining < SPAN { remaining } else { SPAN };
        let first_position = window_start + first_tap as i32;
        let count = SEGMENT + chunk_taps - 1;

        if chunk > 0 {
            workgroup_memory_barrier_with_group_sync();
        }

        load_lines(
            wg_id,
            lid,
            input,
            staged,
            first_position,
            count,
            push.width,
            push.height,
            along_rows,
            clamp,
        );

        workgroup_memory_barrier_with_group_sync();

        for tap in 0..chunk_taps {
            let weight = unsafe { *weights.index_unchecked((first_tap + tap) as usize) };
            let base = (first_output + tap) * STRIDE + lane;
            let s0 = unsafe { *staged.index_unchecked(base as usize) };
            let s1 = unsafe { *staged.index_unchecked((base + STRIDE) as usize) };
            let s2 = unsafe { *staged.index_unchecked((base + 2 * STRIDE) as usize) };
            let s3 = unsafe { *staged.index_unchecked((base + 3 * STRIDE) as usize) };
            let s4 = unsafe { *staged.index_unchecked((base + 4 * STRIDE) as usize) };
            let s5 = unsafe { *staged.index_unchecked((base + 5 * STRIDE) as usize) };
            let s6 = unsafe { *staged.index_unchecked((base + 6 * STRIDE) as usize) };
            let s7 = unsafe { *staged.index_unchecked((base + 7 * STRIDE) as usize) };

            t0 += s0 * weight;
            t1 += s1 * weight;
            t2 += s2 * weight;
            t3 += s3 * weight;
            t4 += s4 * weight;
            t5 += s5 * weight;
            t6 += s6 * weight;
            t7 += s7 * weight;
        }
    }

    workgroup_memory_barrier_with_group_sync();

    let out_base = first_output * STRIDE + lane;
    unsafe {
        *staged.index_unchecked_mut(out_base as usize) = t0;
        *staged.index_unchecked_mut((out_base + STRIDE) as usize) = t1;
        *staged.index_unchecked_mut((out_base + 2 * STRIDE) as usize) = t2;
        *staged.index_unchecked_mut((out_base + 3 * STRIDE) as usize) = t3;
        *staged.index_unchecked_mut((out_base + 4 * STRIDE) as usize) = t4;
        *staged.index_unchecked_mut((out_base + 5 * STRIDE) as usize) = t5;
        *staged.index_unchecked_mut((out_base + 6 * STRIDE) as usize) = t6;
        *staged.index_unchecked_mut((out_base + 7 * STRIDE) as usize) = t7;
    }

    workgroup_memory_barrier_with_group_sync();

    store_lines(wg_id, lid, staged, output, push.width, push.height, along_rows);
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(clippy::too_many_arguments, reason = "spirv entry point signature")]
pub fn blur_staged_f32(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
    #[spirv(workgroup)] staged: &mut [f32; STAGED_LEN],
    #[spirv(push_constant)] push: &StagedPush,
    #[spirv(spec_constant(id = 0, default = 0))] along_rows: u32,
    #[spirv(spec_constant(id = 1, default = 0))] clamp: u32,
) {
    run_staged(
        wg_id, lid, input, weights, output, staged, push, along_rows, clamp,
    );
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(clippy::too_many_arguments, reason = "spirv entry point signature")]
pub fn blur_staged_f16(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f16],
    #[spirv(workgroup)] staged: &mut [f32; STAGED_LEN],
    #[spirv(push_constant)] push: &StagedPush,
    #[spirv(spec_constant(id = 0, default = 0))] along_rows: u32,
    #[spirv(spec_constant(id = 1, default = 0))] clamp: u32,
) {
    run_staged(
        wg_id, lid, input, weights, output, staged, push, along_rows, clamp,
    );
}
