#![no_std]

use av_toolbox_shader_common::border::mirror_index;
use av_toolbox_shader_common::coords::linear_id_2d;
use av_toolbox_shader_common::packed::{pack_u8x4, pack_u16x2, unpack_u8, unpack_u16};
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ResizeRows2dPush {
    pub in_width: u32,
    pub in_height: u32,
    pub out_width: u32,
    pub count: u32,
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
pub struct ResizeColsToFloat2dPush {
    pub width: u32,
    pub in_height: u32,
    pub out_height: u32,
    pub count: u32,
    pub offset: f32,
    pub scale: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ResizeColsFloat2dPush {
    pub width: u32,
    pub in_height: u32,
    pub out_height: u32,
    pub count: u32,
}

#[inline(always)]
fn fast_mirror(index: i32, limit: u32) -> u32 {
    if index >= 0 && (index as u32) < limit {
        index as u32
    } else {
        mirror_index(index, limit)
    }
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
fn load_int_sample(words: &[u32], index: u32, element: u32) -> f32 {
    if element == 0 {
        load_u8(words, index) as f32
    } else {
        load_u16(words, index) as f32
    }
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
    let weight_base = row * count;

    let mut total = 0.0f32;
    for step in 0..count {
        let source = fast_mirror(start + step as i32, in_height);
        let sample = unsafe { *input.index_unchecked((source * width + column) as usize) };
        let weight = unsafe { *weights.index_unchecked((weight_base + step) as usize) };
        total += sample * weight;
    }

    total
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "2D column accumulation needs explicit coordinates and dimensions"
)]
fn column_total_2d(
    input: &[f32],
    starts: &[i32],
    weights: &[f32],
    column: u32,
    row: u32,
    width: u32,
    in_height: u32,
    count: u32,
) -> f32 {
    let start = unsafe { *starts.index_unchecked(row as usize) };
    let weight_base = row * count;

    let mut total = 0.0f32;
    for step in 0..count {
        let source = fast_mirror(start + step as i32, in_height);
        let sample = unsafe { *input.index_unchecked((source * width + column) as usize) };
        let weight = unsafe { *weights.index_unchecked((weight_base + step) as usize) };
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

#[spirv(compute(threads(32, 8, 1)))]
pub fn resize_rows_int(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ResizeRows2dPush,
    #[spirv(spec_constant(id = 0, default = 0))] element: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] starts: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
) {
    let column = global_id.x;
    let first_row = global_id.y * 4;
    if column >= push.out_width || first_row >= push.in_height {
        return;
    }

    let last_row = push.in_height - 1;
    let base0 = first_row * push.in_width;
    let base1 = (first_row + 1).min(last_row) * push.in_width;
    let base2 = (first_row + 2).min(last_row) * push.in_width;
    let base3 = (first_row + 3).min(last_row) * push.in_width;

    let start = unsafe { *starts.index_unchecked(column as usize) };
    let weight_base = column * push.count;

    let mut total0 = 0.0f32;
    let mut total1 = 0.0f32;
    let mut total2 = 0.0f32;
    let mut total3 = 0.0f32;

    for step in 0..push.count {
        let source = fast_mirror(start + step as i32, push.in_width);
        let weight = unsafe { *weights.index_unchecked((weight_base + step) as usize) };
        let sample0 = load_int_sample(input, base0 + source, element);
        let sample1 = load_int_sample(input, base1 + source, element);
        let sample2 = load_int_sample(input, base2 + source, element);
        let sample3 = load_int_sample(input, base3 + source, element);
        total0 += sample0 * weight;
        total1 += sample1 * weight;
        total2 += sample2 * weight;
        total3 += sample3 * weight;
    }

    let out_base = first_row * push.out_width + column;
    unsafe {
        *output.index_unchecked_mut(out_base as usize) = total0;
    }

    if first_row + 1 < push.in_height {
        unsafe {
            *output.index_unchecked_mut((out_base + push.out_width) as usize) = total1;
        }
    }

    if first_row + 2 < push.in_height {
        unsafe {
            *output.index_unchecked_mut((out_base + push.out_width * 2) as usize) = total2;
        }
    }

    if first_row + 3 < push.in_height {
        unsafe {
            *output.index_unchecked_mut((out_base + push.out_width * 3) as usize) = total3;
        }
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

#[spirv(compute(threads(32, 8, 1)))]
pub fn resize_columns_to_float(
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(push_constant)] push: &ResizeColsToFloat2dPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] starts: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
) {
    let column = workgroup_id.x * 32 + local_id.x;
    let row = workgroup_id.y * 8 + local_id.y;
    if column >= push.width || row >= push.out_height {
        return;
    }

    let total = column_total_2d(
        input,
        starts,
        weights,
        column,
        row,
        push.width,
        push.in_height,
        push.count,
    );
    let position = row * push.width + column;
    unsafe {
        *output.index_unchecked_mut(position as usize) = (total - push.offset) / push.scale;
    }
}

#[spirv(compute(threads(32, 8, 1)))]
pub fn resize_rows_float(
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(push_constant)] push: &ResizeRows2dPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] starts: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
) {
    let column = workgroup_id.x * 32 + local_id.x;
    let first_row = (workgroup_id.y * 8 + local_id.y) * 4;
    if column >= push.out_width || first_row >= push.in_height {
        return;
    }

    let last_row = push.in_height - 1;
    let base0 = first_row * push.in_width;
    let base1 = (first_row + 1).min(last_row) * push.in_width;
    let base2 = (first_row + 2).min(last_row) * push.in_width;
    let base3 = (first_row + 3).min(last_row) * push.in_width;

    let start = unsafe { *starts.index_unchecked(column as usize) };
    let weight_base = column * push.count;

    let mut total0 = 0.0f32;
    let mut total1 = 0.0f32;
    let mut total2 = 0.0f32;
    let mut total3 = 0.0f32;

    for step in 0..push.count {
        let source = fast_mirror(start + step as i32, push.in_width);
        let weight = unsafe { *weights.index_unchecked((weight_base + step) as usize) };
        let sample0 = unsafe { *input.index_unchecked((base0 + source) as usize) };
        let sample1 = unsafe { *input.index_unchecked((base1 + source) as usize) };
        let sample2 = unsafe { *input.index_unchecked((base2 + source) as usize) };
        let sample3 = unsafe { *input.index_unchecked((base3 + source) as usize) };
        total0 += sample0 * weight;
        total1 += sample1 * weight;
        total2 += sample2 * weight;
        total3 += sample3 * weight;
    }

    let out_base = first_row * push.out_width + column;
    unsafe {
        *output.index_unchecked_mut(out_base as usize) = total0;
    }

    if first_row + 1 < push.in_height {
        unsafe {
            *output.index_unchecked_mut((out_base + push.out_width) as usize) = total1;
        }
    }

    if first_row + 2 < push.in_height {
        unsafe {
            *output.index_unchecked_mut((out_base + push.out_width * 2) as usize) = total2;
        }
    }

    if first_row + 3 < push.in_height {
        unsafe {
            *output.index_unchecked_mut((out_base + push.out_width * 3) as usize) = total3;
        }
    }
}

#[spirv(compute(threads(32, 8, 1)))]
pub fn resize_columns_float(
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(push_constant)] push: &ResizeColsFloat2dPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] starts: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
) {
    let column = workgroup_id.x * 32 + local_id.x;
    let row = workgroup_id.y * 8 + local_id.y;
    if column >= push.width || row >= push.out_height {
        return;
    }

    let total = column_total_2d(
        input,
        starts,
        weights,
        column,
        row,
        push.width,
        push.in_height,
        push.count,
    );
    let position = row * push.width + column;
    unsafe {
        *output.index_unchecked_mut(position as usize) = total;
    }
}

#[spirv(compute(threads(32, 8, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "paired float row resize binds two input and two output planes"
)]
pub fn resize_rows_float_pair(
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(push_constant)] push: &ResizeRows2dPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input_a: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] input_b: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] starts: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] output_a: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] output_b: &mut [f32],
) {
    let column = workgroup_id.x * 32 + local_id.x;
    let first_row = (workgroup_id.y * 8 + local_id.y) * 4;
    if column >= push.out_width || first_row >= push.in_height {
        return;
    }

    let last_row = push.in_height - 1;
    let base0 = first_row * push.in_width;
    let base1 = (first_row + 1).min(last_row) * push.in_width;
    let base2 = (first_row + 2).min(last_row) * push.in_width;
    let base3 = (first_row + 3).min(last_row) * push.in_width;

    let start = unsafe { *starts.index_unchecked(column as usize) };
    let weight_base = column * push.count;

    let mut total_a0 = 0.0f32;
    let mut total_a1 = 0.0f32;
    let mut total_a2 = 0.0f32;
    let mut total_a3 = 0.0f32;
    let mut total_b0 = 0.0f32;
    let mut total_b1 = 0.0f32;
    let mut total_b2 = 0.0f32;
    let mut total_b3 = 0.0f32;

    for step in 0..push.count {
        let source = fast_mirror(start + step as i32, push.in_width);
        let weight = unsafe { *weights.index_unchecked((weight_base + step) as usize) };
        let index0 = (base0 + source) as usize;
        let index1 = (base1 + source) as usize;
        let index2 = (base2 + source) as usize;
        let index3 = (base3 + source) as usize;

        let sample_a0 = unsafe { *input_a.index_unchecked(index0) };
        let sample_a1 = unsafe { *input_a.index_unchecked(index1) };
        let sample_a2 = unsafe { *input_a.index_unchecked(index2) };
        let sample_a3 = unsafe { *input_a.index_unchecked(index3) };
        total_a0 += sample_a0 * weight;
        total_a1 += sample_a1 * weight;
        total_a2 += sample_a2 * weight;
        total_a3 += sample_a3 * weight;

        let sample_b0 = unsafe { *input_b.index_unchecked(index0) };
        let sample_b1 = unsafe { *input_b.index_unchecked(index1) };
        let sample_b2 = unsafe { *input_b.index_unchecked(index2) };
        let sample_b3 = unsafe { *input_b.index_unchecked(index3) };
        total_b0 += sample_b0 * weight;
        total_b1 += sample_b1 * weight;
        total_b2 += sample_b2 * weight;
        total_b3 += sample_b3 * weight;
    }

    let out_base = first_row * push.out_width + column;
    unsafe {
        *output_a.index_unchecked_mut(out_base as usize) = total_a0;
        *output_b.index_unchecked_mut(out_base as usize) = total_b0;
    }

    if first_row + 1 < push.in_height {
        let out_index = (out_base + push.out_width) as usize;
        unsafe {
            *output_a.index_unchecked_mut(out_index) = total_a1;
            *output_b.index_unchecked_mut(out_index) = total_b1;
        }
    }

    if first_row + 2 < push.in_height {
        let out_index = (out_base + push.out_width * 2) as usize;
        unsafe {
            *output_a.index_unchecked_mut(out_index) = total_a2;
            *output_b.index_unchecked_mut(out_index) = total_b2;
        }
    }

    if first_row + 3 < push.in_height {
        let out_index = (out_base + push.out_width * 3) as usize;
        unsafe {
            *output_a.index_unchecked_mut(out_index) = total_a3;
            *output_b.index_unchecked_mut(out_index) = total_b3;
        }
    }
}

#[spirv(compute(threads(32, 8, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "paired float column resize binds two input and two output planes"
)]
pub fn resize_columns_float_pair(
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(push_constant)] push: &ResizeColsFloat2dPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input_a: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] input_b: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] starts: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] output_a: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] output_b: &mut [f32],
) {
    let column = workgroup_id.x * 32 + local_id.x;
    let row = workgroup_id.y * 8 + local_id.y;
    if column >= push.width || row >= push.out_height {
        return;
    }

    let start = unsafe { *starts.index_unchecked(row as usize) };
    let weight_base = row * push.count;

    let mut total_a = 0.0f32;
    let mut total_b = 0.0f32;
    for step in 0..push.count {
        let source = fast_mirror(start + step as i32, push.in_height);
        let sample_index = (source * push.width + column) as usize;
        let weight = unsafe { *weights.index_unchecked((weight_base + step) as usize) };
        let sample_a = unsafe { *input_a.index_unchecked(sample_index) };
        let sample_b = unsafe { *input_b.index_unchecked(sample_index) };
        total_a += sample_a * weight;
        total_b += sample_b * weight;
    }

    let position = (row * push.width + column) as usize;
    unsafe {
        *output_a.index_unchecked_mut(position) = total_a;
        *output_b.index_unchecked_mut(position) = total_b;
    }
}
