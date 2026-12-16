use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::{Sample, fold};

#[repr(C)]
#[derive(Copy, Clone)]
pub struct PlainPush {
    pub width: u32,
    pub height: u32,
    pub radius: u32,
    pub samples: u32,
    pub row_stride: u32,
}

#[inline(always)]
fn run_rows<T: Sample>(
    gid: UVec3,
    input: &[T],
    weights: &[f32],
    output: &mut [T],
    push: &PlainPush,
    clamp: u32,
) {
    let position = linear_id_2d(gid.x, gid.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let column = position % push.width;
    let row_start = position - column;
    let taps = 2 * push.radius + 1;

    let mut total = 0.0f32;
    for tap in 0..taps {
        let offset = tap as i32 - push.radius as i32;
        let source = fold(column as i32 + offset, push.width, clamp);
        let sample = unsafe { *input.index_unchecked((row_start + source) as usize) }.to_f32();
        let weight = unsafe { *weights.index_unchecked(tap as usize) };
        total += sample * weight;
    }

    unsafe {
        *output.index_unchecked_mut(position as usize) = T::from_f32(total);
    }
}

#[inline(always)]
fn run_columns<T: Sample>(
    gid: UVec3,
    input: &[T],
    weights: &[f32],
    output: &mut [T],
    push: &PlainPush,
    clamp: u32,
) {
    let position = linear_id_2d(gid.x, gid.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let column = position % push.width;
    let row = position / push.width;
    let taps = 2 * push.radius + 1;

    let mut total = 0.0f32;
    for tap in 0..taps {
        let offset = tap as i32 - push.radius as i32;
        let source = fold(row as i32 + offset, push.height, clamp);
        let sample = unsafe { *input.index_unchecked((source * push.width + column) as usize) }.to_f32();
        let weight = unsafe { *weights.index_unchecked(tap as usize) };
        total += sample * weight;
    }

    unsafe {
        *output.index_unchecked_mut(position as usize) = T::from_f32(total);
    }
}

#[inline(always)]
fn run_both_axes<T: Sample>(
    gid: UVec3,
    input: &[T],
    weights: &[f32],
    output: &mut [T],
    push: &PlainPush,
    clamp: u32,
) {
    let position = linear_id_2d(gid.x, gid.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let column = position % push.width;
    let row = position / push.width;
    let taps = 2 * push.radius + 1;

    let mut total = 0.0f32;
    for row_tap in 0..taps {
        let row_offset = row_tap as i32 - push.radius as i32;
        let source_row = fold(row as i32 + row_offset, push.height, clamp);
        let row_start = source_row * push.width;

        let mut across = 0.0f32;
        for column_tap in 0..taps {
            let column_offset = column_tap as i32 - push.radius as i32;
            let source_column = fold(column as i32 + column_offset, push.width, clamp);
            let sample = unsafe { *input.index_unchecked((row_start + source_column) as usize) }.to_f32();
            let weight = unsafe { *weights.index_unchecked(column_tap as usize) };
            across += sample * weight;
        }

        let row_weight = unsafe { *weights.index_unchecked(row_tap as usize) };
        total += across * row_weight;
    }

    unsafe {
        *output.index_unchecked_mut(position as usize) = T::from_f32(total);
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn blur_rows_f32(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
    #[spirv(push_constant)] push: &PlainPush,
    #[spirv(spec_constant(id = 0, default = 0))] clamp: u32,
) {
    run_rows(gid, input, weights, output, push, clamp);
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn blur_rows_f16(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f16],
    #[spirv(push_constant)] push: &PlainPush,
    #[spirv(spec_constant(id = 0, default = 0))] clamp: u32,
) {
    run_rows(gid, input, weights, output, push, clamp);
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn blur_columns_f32(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
    #[spirv(push_constant)] push: &PlainPush,
    #[spirv(spec_constant(id = 0, default = 0))] clamp: u32,
) {
    run_columns(gid, input, weights, output, push, clamp);
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn blur_columns_f16(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f16],
    #[spirv(push_constant)] push: &PlainPush,
    #[spirv(spec_constant(id = 0, default = 0))] clamp: u32,
) {
    run_columns(gid, input, weights, output, push, clamp);
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn blur_both_axes_f32(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
    #[spirv(push_constant)] push: &PlainPush,
    #[spirv(spec_constant(id = 0, default = 0))] clamp: u32,
) {
    run_both_axes(gid, input, weights, output, push, clamp);
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn blur_both_axes_f16(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f16],
    #[spirv(push_constant)] push: &PlainPush,
    #[spirv(spec_constant(id = 0, default = 0))] clamp: u32,
) {
    run_both_axes(gid, input, weights, output, push, clamp);
}
