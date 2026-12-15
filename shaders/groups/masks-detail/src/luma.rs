use av_toolbox_shader_common::coords::linear_id_2d;
use av_toolbox_shader_common::packed::{pack_u8x4, unpack_u8, unpack_u16};
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct NormalisePush {
    pub samples: u32,
    pub row_stride: u32,
    pub scale: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ScalePush {
    pub samples: u32,
    pub row_stride: u32,
    pub scale: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct StoreMaskPush {
    pub samples: u32,
    pub row_stride: u32,
    pub peak: f32,
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn normalise_u8(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &NormalisePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let word = unsafe { *input.index_unchecked((index >> 2) as usize) };
    let sample = unpack_u8(word, index & 3) as f32;

    unsafe {
        *output.index_unchecked_mut(index as usize) = sample * push.scale;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn normalise_u16(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &NormalisePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let word = unsafe { *input.index_unchecked((index >> 1) as usize) };
    let sample = unpack_u16(word, index & 1) as f32;

    unsafe {
        *output.index_unchecked_mut(index as usize) = sample * push.scale;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn scale_in_place(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ScalePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] values: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let value = unsafe { *values.index_unchecked(index as usize) };
    unsafe {
        *values.index_unchecked_mut(index as usize) = value * push.scale;
    }
}

#[inline(always)]
fn mask_lane(input: &[f32], index: u32, samples: u32, peak: f32) -> u32 {
    if index >= samples {
        return 0;
    }

    let sample = unsafe { *input.index_unchecked(index as usize) };
    let clamped = sample.clamp(0.0, peak);
    let scaled = (clamped * 255.0 / peak).round();
    scaled.clamp(0.0, 255.0) as u32
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn store_mask(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &StoreMaskPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [u32],
) {
    let word_index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    let base = word_index * 4;
    if base >= push.samples {
        return;
    }

    let lane0 = mask_lane(input, base, push.samples, push.peak);
    let lane1 = mask_lane(input, base + 1, push.samples, push.peak);
    let lane2 = mask_lane(input, base + 2, push.samples, push.peak);
    let lane3 = mask_lane(input, base + 3, push.samples, push.peak);
    let packed = pack_u8x4(lane0, lane1, lane2, lane3);

    unsafe {
        *output.index_unchecked_mut(word_index as usize) = packed;
    }
}
