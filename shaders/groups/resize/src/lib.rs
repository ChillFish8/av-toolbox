#![no_std]

use av_toolbox_shader_common::border::mirror_index;
use av_toolbox_shader_common::coords::linear_id_2d;
use av_toolbox_shader_common::packed::{pack_u8x4, pack_u16x2, unpack_u8, unpack_u16};
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ResizeRowsPush {
    pub samples: u32,
    pub in_width: u32,
    pub out_width: u32,
    pub count: u32,
    pub row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ResizeColsIntPush {
    pub samples: u32,
    pub width: u32,
    pub in_height: u32,
    pub count: u32,
    pub row_stride: u32,
    pub largest: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ResizeColsToFloatPush {
    pub samples: u32,
    pub width: u32,
    pub in_height: u32,
    pub count: u32,
    pub row_stride: u32,
    pub offset: f32,
    pub scale: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ResizeColsFloatPush {
    pub samples: u32,
    pub width: u32,
    pub in_height: u32,
    pub count: u32,
    pub row_stride: u32,
}

#[inline(always)]
fn load_u8(words: &[u32], index: u32) -> u32 {
    let word = unsafe { *words.index_unchecked((index >> 2) as usize) };
    unpack_u8(word, index & 3)
}

#[inline(always)]
fn load_u16(words: &[u32], index: u32) -> u32 {
    let word = unsafe { *words.index_unchecked((index >> 1) as usize) };
    unpack_u16(word, index & 1)
}

#[inline(always)]
fn column_total(
    input: &[f32],
    starts: &[i32],
    weights: &[f32],
    position: u32,
    width: u32,
    in_height: u32,
    count: u32,
) -> f32 {
    let column = position % width;
    let row = position / width;
    let start = unsafe { *starts.index_unchecked(row as usize) };

    let mut total = 0.0f32;
    for step in 0..count {
        let source = mirror_index(start + step as i32, in_height);
        let sample = unsafe { *input.index_unchecked((source * width + column) as usize) };
        let weight = unsafe { *weights.index_unchecked((row * count + step) as usize) };
        total += sample * weight;
    }

    total
}

#[inline(always)]
fn resize_column_sample(
    input: &[f32],
    starts: &[i32],
    weights: &[f32],
    position: u32,
    push: &ResizeColsIntPush,
) -> u32 {
    if position >= push.samples {
        return 0;
    }

    let total = column_total(
        input,
        starts,
        weights,
        position,
        push.width,
        push.in_height,
        push.count,
    );
    let rounded = total.round();
    rounded.clamp(0.0, push.largest) as u32
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn resize_rows_int(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ResizeRowsPush,
    #[spirv(spec_constant(id = 0, default = 0))] element: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] starts: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
) {
    let position = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let column = position % push.out_width;
    let row = position / push.out_width;
    let start = unsafe { *starts.index_unchecked(column as usize) };
    let row_base = row * push.in_width;

    let mut total = 0.0f32;
    for step in 0..push.count {
        let source = mirror_index(start + step as i32, push.in_width);
        let sample_index = row_base + source;
        let sample = if element == 0 {
            load_u8(input, sample_index) as f32
        } else {
            load_u16(input, sample_index) as f32
        };
        let weight = unsafe { *weights.index_unchecked((column * push.count + step) as usize) };
        total += sample * weight;
    }

    unsafe {
        *output.index_unchecked_mut(position as usize) = total;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn resize_columns_int(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ResizeColsIntPush,
    #[spirv(spec_constant(id = 0, default = 0))] element: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] starts: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [u32],
) {
    let word_index = linear_id_2d(global_id.x, global_id.y, push.row_stride);

    if element == 0 {
        let base = word_index * 4;
        if base >= push.samples {
            return;
        }

        let first = resize_column_sample(input, starts, weights, base, push);
        let second = resize_column_sample(input, starts, weights, base + 1, push);
        let third = resize_column_sample(input, starts, weights, base + 2, push);
        let fourth = resize_column_sample(input, starts, weights, base + 3, push);
        let packed = pack_u8x4(first, second, third, fourth);
        unsafe {
            *output.index_unchecked_mut(word_index as usize) = packed;
        }
    } else {
        let base = word_index * 2;
        if base >= push.samples {
            return;
        }

        let low = resize_column_sample(input, starts, weights, base, push);
        let high = resize_column_sample(input, starts, weights, base + 1, push);
        let packed = pack_u16x2(low, high);
        unsafe {
            *output.index_unchecked_mut(word_index as usize) = packed;
        }
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn resize_columns_to_float(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ResizeColsToFloatPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] starts: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
) {
    let position = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let total = column_total(
        input,
        starts,
        weights,
        position,
        push.width,
        push.in_height,
        push.count,
    );
    unsafe {
        *output.index_unchecked_mut(position as usize) = (total - push.offset) / push.scale;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn resize_rows_float(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ResizeRowsPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] starts: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
) {
    let position = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let column = position % push.out_width;
    let row = position / push.out_width;
    let start = unsafe { *starts.index_unchecked(column as usize) };
    let row_base = row * push.in_width;

    let mut total = 0.0f32;
    for step in 0..push.count {
        let source = mirror_index(start + step as i32, push.in_width);
        let sample = unsafe { *input.index_unchecked((row_base + source) as usize) };
        let weight = unsafe { *weights.index_unchecked((column * push.count + step) as usize) };
        total += sample * weight;
    }

    unsafe {
        *output.index_unchecked_mut(position as usize) = total;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn resize_columns_float(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ResizeColsFloatPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] starts: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
) {
    let position = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let total = column_total(
        input,
        starts,
        weights,
        position,
        push.width,
        push.in_height,
        push.count,
    );
    unsafe {
        *output.index_unchecked_mut(position as usize) = total;
    }
}
