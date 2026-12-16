use av_toolbox_shader_common::coords::linear_id_2d;
use av_toolbox_shader_common::packed::{pack_u8x4, pack_u16x2};
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::{load_u8, load_u16};

#[repr(C)]
#[derive(Copy, Clone)]
pub struct LinearPush {
    pub samples: u32,
    pub row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct NarrowPush {
    pub samples: u32,
    pub row_stride: u32,
    pub peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct OffsetPush {
    pub samples: u32,
    pub row_stride: u32,
    pub amount: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct FloatCodesPush {
    pub samples: u32,
    pub row_stride: u32,
    pub offset: f32,
    pub scale: f32,
    pub peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct CodesToFloatPush {
    pub samples: u32,
    pub row_stride: u32,
    pub offset: f32,
    pub scale: f32,
}

#[inline(always)]
fn narrow_sample(input: &[f32], index: u32, samples: u32, peak: f32) -> u32 {
    if index >= samples {
        return 0;
    }

    let sample = unsafe { *input.index_unchecked(index as usize) };
    let rounded = (sample + 0.5).floor();
    rounded.clamp(0.0, peak) as u32
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn widen(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &LinearPush,
    #[spirv(spec_constant(id = 0, default = 0))] element: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let value = if element == 0 {
        load_u8(input, index)
    } else {
        load_u16(input, index)
    };
    unsafe {
        *output.index_unchecked_mut(index as usize) = value as f32;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn narrow(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &NarrowPush,
    #[spirv(spec_constant(id = 0, default = 0))] element: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [u32],
) {
    let word_index = linear_id_2d(global_id.x, global_id.y, push.row_stride);

    if element == 0 {
        let base = word_index * 4;
        if base >= push.samples {
            return;
        }

        let first = narrow_sample(input, base, push.samples, push.peak);
        let second = narrow_sample(input, base + 1, push.samples, push.peak);
        let third = narrow_sample(input, base + 2, push.samples, push.peak);
        let fourth = narrow_sample(input, base + 3, push.samples, push.peak);
        let packed = pack_u8x4(first, second, third, fourth);
        unsafe {
            *output.index_unchecked_mut(word_index as usize) = packed;
        }
    } else {
        let base = word_index * 2;
        if base >= push.samples {
            return;
        }

        let low = narrow_sample(input, base, push.samples, push.peak);
        let high = narrow_sample(input, base + 1, push.samples, push.peak);
        let packed = pack_u16x2(low, high);
        unsafe {
            *output.index_unchecked_mut(word_index as usize) = packed;
        }
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn offset(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &OffsetPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let sample = unsafe { *input.index_unchecked(index as usize) };
    unsafe {
        *output.index_unchecked_mut(index as usize) = sample + push.amount;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn float_to_codes(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &FloatCodesPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let sample = unsafe { *input.index_unchecked(index as usize) };
    let defined = if sample.is_nan() { 0.0 } else { sample };
    let code = defined * push.scale + push.offset;
    let clamped = code.clamp(0.0, push.peak);
    unsafe {
        *output.index_unchecked_mut(index as usize) = clamped;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn float_to_whole_codes(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &FloatCodesPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let sample = unsafe { *input.index_unchecked(index as usize) };
    let defined = if sample.is_nan() { 0.0 } else { sample };
    let code = defined * push.scale + push.offset;
    let rounded = (code + 0.5).floor();
    let clamped = rounded.clamp(0.0, push.peak);
    unsafe {
        *output.index_unchecked_mut(index as usize) = clamped;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn codes_to_float(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &CodesToFloatPush,
    #[spirv(spec_constant(id = 0, default = 0))] source: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let code = if source == 0 {
        load_u8(input, index) as f32
    } else if source == 1 {
        load_u16(input, index) as f32
    } else {
        let bits = unsafe { *input.index_unchecked(index as usize) };
        f32::from_bits(bits)
    };
    unsafe {
        *output.index_unchecked_mut(index as usize) = (code - push.offset) / push.scale;
    }
}
