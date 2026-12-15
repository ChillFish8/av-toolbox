use av_toolbox_shader_common::coords::linear_id_2d;
use av_toolbox_shader_common::packed::{pack_u8x4, pack_u16x2};
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::{load_u8, load_u16};

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ConvertDepthPush {
    pub samples: u32,
    pub row_stride: u32,
    pub width: u32,
    pub size: u32,
    pub across: u32,
    pub down: u32,
    pub multiplier: f32,
    pub offset: f32,
    pub largest: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ConvertToFloatPush {
    pub samples: u32,
    pub row_stride: u32,
    pub multiplier: f32,
    pub offset: f32,
    pub divisor: f32,
}

#[inline(always)]
fn load_source(input: &[u32], index: u32, input_kind: u32) -> f32 {
    if input_kind == 0 {
        load_u8(input, index) as f32
    } else if input_kind == 1 {
        load_u16(input, index) as f32
    } else {
        let bits = unsafe { *input.index_unchecked(index as usize) };
        f32::from_bits(bits)
    }
}

#[inline(always)]
fn convert_one(
    input: &[u32],
    pattern: &[f32],
    push: &ConvertDepthPush,
    position: u32,
    input_kind: u32,
) -> u32 {
    if position >= push.samples {
        return 0;
    }

    let column = position % push.width;
    let row = position / push.width;
    let pattern_column = (column + push.across) % push.size;
    let pattern_row = (row + push.down) % push.size;
    let threshold_index = (pattern_row * push.size + pattern_column) as usize;
    let threshold = unsafe { *pattern.index_unchecked(threshold_index) };

    let value = load_source(input, position, input_kind);
    let defined = if value.is_nan() { 0.0 } else { value };
    let scaled = defined * push.multiplier + push.offset;
    let rounded = (scaled + threshold).floor();
    rounded.clamp(0.0, push.largest) as u32
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn convert_depth(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ConvertDepthPush,
    #[spirv(spec_constant(id = 0, default = 0))] input_kind: u32,
    #[spirv(spec_constant(id = 1, default = 0))] output_kind: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] pattern: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [u32],
) {
    let word_index = linear_id_2d(global_id.x, global_id.y, push.row_stride);

    if output_kind == 0 {
        let base = word_index * 4;
        if base >= push.samples {
            return;
        }

        let first = convert_one(input, pattern, push, base, input_kind);
        let second = convert_one(input, pattern, push, base + 1, input_kind);
        let third = convert_one(input, pattern, push, base + 2, input_kind);
        let fourth = convert_one(input, pattern, push, base + 3, input_kind);
        let packed = pack_u8x4(first, second, third, fourth);
        unsafe {
            *output.index_unchecked_mut(word_index as usize) = packed;
        }
    } else {
        let base = word_index * 2;
        if base >= push.samples {
            return;
        }

        let low = convert_one(input, pattern, push, base, input_kind);
        let high = convert_one(input, pattern, push, base + 1, input_kind);
        let packed = pack_u16x2(low, high);
        unsafe {
            *output.index_unchecked_mut(word_index as usize) = packed;
        }
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn convert_to_float(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ConvertToFloatPush,
    #[spirv(spec_constant(id = 0, default = 0))] input_kind: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let value = load_source(input, index, input_kind);
    unsafe {
        *output.index_unchecked_mut(index as usize) = (value * push.multiplier + push.offset) / push.divisor;
    }
}
