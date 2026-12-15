use av_toolbox_shader_common::coords::linear_id_2d;
use av_toolbox_shader_common::packed::{pack_u8x4, pack_u16x2, unpack_u8, unpack_u16};
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct CropPush {
    pub samples: u32,
    pub row_stride: u32,
    pub input_width: u32,
    pub output_width: u32,
    pub left: u32,
    pub top: u32,
}

#[inline(always)]
fn source_index(position: u32, push: &CropPush) -> u32 {
    let column = position % push.output_width;
    let row = position / push.output_width;
    (row + push.top) * push.input_width + column + push.left
}

#[inline(always)]
fn crop_u8_lane(input: &[u32], position: u32, push: &CropPush) -> u32 {
    if position >= push.samples {
        return 0;
    }

    let source = source_index(position, push);
    let word = unsafe { *input.index_unchecked((source >> 2) as usize) };
    unpack_u8(word, source & 3)
}

#[inline(always)]
fn crop_u16_lane(input: &[u32], position: u32, push: &CropPush) -> u32 {
    if position >= push.samples {
        return 0;
    }

    let source = source_index(position, push);
    let word = unsafe { *input.index_unchecked((source >> 1) as usize) };
    unpack_u16(word, source & 1)
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn crop_u8(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &CropPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [u32],
) {
    let word_index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    let base = word_index * 4;
    if base >= push.samples {
        return;
    }

    let lane0 = crop_u8_lane(input, base, push);
    let lane1 = crop_u8_lane(input, base + 1, push);
    let lane2 = crop_u8_lane(input, base + 2, push);
    let lane3 = crop_u8_lane(input, base + 3, push);
    let packed = pack_u8x4(lane0, lane1, lane2, lane3);

    unsafe {
        *output.index_unchecked_mut(word_index as usize) = packed;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn crop_u16(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &CropPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [u32],
) {
    let word_index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    let base = word_index * 2;
    if base >= push.samples {
        return;
    }

    let low = crop_u16_lane(input, base, push);
    let high = crop_u16_lane(input, base + 1, push);
    let packed = pack_u16x2(low, high);

    unsafe {
        *output.index_unchecked_mut(word_index as usize) = packed;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn crop_u32(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &CropPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [u32],
) {
    let position = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let source = source_index(position, push);
    let value = unsafe { *input.index_unchecked(source as usize) };

    unsafe {
        *output.index_unchecked_mut(position as usize) = value;
    }
}
