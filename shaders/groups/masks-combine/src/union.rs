use av_toolbox_shader_common::coords::linear_id_2d;
use av_toolbox_shader_common::packed::{pack_u8x4, unpack_u8};
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct MaskWordsPush {
    pub words: u32,
    pub row_stride: u32,
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn copy_mask(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &MaskWordsPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [u32],
) {
    let word_index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if word_index >= push.words {
        return;
    }

    let word = unsafe { *input.index_unchecked(word_index as usize) };
    unsafe {
        *output.index_unchecked_mut(word_index as usize) = word;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn keep_largest(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &MaskWordsPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [u32],
) {
    let word_index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if word_index >= push.words {
        return;
    }

    let in_word = unsafe { *input.index_unchecked(word_index as usize) };
    let out_word = unsafe { *output.index_unchecked(word_index as usize) };

    let lane0 = unpack_u8(in_word, 0).max(unpack_u8(out_word, 0));
    let lane1 = unpack_u8(in_word, 1).max(unpack_u8(out_word, 1));
    let lane2 = unpack_u8(in_word, 2).max(unpack_u8(out_word, 2));
    let lane3 = unpack_u8(in_word, 3).max(unpack_u8(out_word, 3));
    let packed = pack_u8x4(lane0, lane1, lane2, lane3);

    unsafe {
        *output.index_unchecked_mut(word_index as usize) = packed;
    }
}
