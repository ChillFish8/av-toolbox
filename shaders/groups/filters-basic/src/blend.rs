use av_toolbox_shader_common::coords::linear_id_2d;
use av_toolbox_shader_common::packed::{pack_u8x4, pack_u16x2, unpack_u8, unpack_u16};
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct BlendPush {
    pub samples: u32,
    pub row_stride: u32,
}

#[inline(always)]
fn load_u8_unchecked(words: &[u32], index: u32) -> u32 {
    let word = unsafe { *words.index_unchecked((index >> 2) as usize) };
    unpack_u8(word, index & 3)
}

#[inline(always)]
fn blend_u8_lane(
    base_word: u32,
    overlay_word: u32,
    mask_word: u32,
    lane: u32,
    index: u32,
    samples: u32,
) -> u32 {
    if index >= samples {
        return 0;
    }

    let weight = unpack_u8(mask_word, lane) as f32 / 255.0;
    let low = unpack_u8(base_word, lane) as f32;
    let high = unpack_u8(overlay_word, lane) as f32;
    let blended = low + (high - low) * weight;

    (blended + 0.5).clamp(0.0, 255.0) as u32
}

#[inline(always)]
fn blend_u16_lane(
    base_word: u32,
    overlay_word: u32,
    mask: &[u32],
    lane: u32,
    index: u32,
    samples: u32,
) -> u32 {
    if index >= samples {
        return 0;
    }

    let weight = load_u8_unchecked(mask, index) as f32 / 255.0;
    let low = unpack_u16(base_word, lane) as f32;
    let high = unpack_u16(overlay_word, lane) as f32;
    let blended = low + (high - low) * weight;

    (blended + 0.5).clamp(0.0, 65535.0) as u32
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn blend_u8(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &BlendPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] base: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] overlay: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] mask: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [u32],
) {
    let word_index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    let base_index = word_index * 4;
    if base_index >= push.samples {
        return;
    }

    let base_word = unsafe { *base.index_unchecked(word_index as usize) };
    let overlay_word = unsafe { *overlay.index_unchecked(word_index as usize) };
    let mask_word = unsafe { *mask.index_unchecked(word_index as usize) };

    let lane0 = blend_u8_lane(base_word, overlay_word, mask_word, 0, base_index, push.samples);
    let lane1 = blend_u8_lane(
        base_word,
        overlay_word,
        mask_word,
        1,
        base_index + 1,
        push.samples,
    );
    let lane2 = blend_u8_lane(
        base_word,
        overlay_word,
        mask_word,
        2,
        base_index + 2,
        push.samples,
    );
    let lane3 = blend_u8_lane(
        base_word,
        overlay_word,
        mask_word,
        3,
        base_index + 3,
        push.samples,
    );
    let packed = pack_u8x4(lane0, lane1, lane2, lane3);

    unsafe {
        *output.index_unchecked_mut(word_index as usize) = packed;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn blend_u16(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &BlendPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] base: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] overlay: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] mask: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [u32],
) {
    let word_index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    let base_index = word_index * 2;
    if base_index >= push.samples {
        return;
    }

    let base_word = unsafe { *base.index_unchecked(word_index as usize) };
    let overlay_word = unsafe { *overlay.index_unchecked(word_index as usize) };

    let low = blend_u16_lane(base_word, overlay_word, mask, 0, base_index, push.samples);
    let high = blend_u16_lane(base_word, overlay_word, mask, 1, base_index + 1, push.samples);
    let packed = pack_u16x2(low, high);

    unsafe {
        *output.index_unchecked_mut(word_index as usize) = packed;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn blend_f32(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &BlendPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] base: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] overlay: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] mask: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let weight = load_u8_unchecked(mask, index) as f32 / 255.0;
    let low = unsafe { *base.index_unchecked(index as usize) };
    let high = unsafe { *overlay.index_unchecked(index as usize) };

    unsafe {
        *output.index_unchecked_mut(index as usize) = low + (high - low) * weight;
    }
}
