use av_toolbox_shader_common::coords::linear_id_2d;
use av_toolbox_shader_common::packed::{pack_u8x4, unpack_u8};
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct HardenPush {
    pub samples: u32,
    pub row_stride: u32,
    pub cutoff: u32,
}

#[inline(always)]
fn harden_lane(word: u32, lane: u32, index: u32, samples: u32, cutoff: u32) -> u32 {
    if index >= samples {
        return 0;
    }

    let sample = unpack_u8(word, lane);
    if sample >= cutoff { 255 } else { 0 }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn harden(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &HardenPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [u32],
) {
    let word_index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    let base = word_index * 4;
    if base >= push.samples {
        return;
    }

    let word = unsafe { *input.index_unchecked(word_index as usize) };
    let lane0 = harden_lane(word, 0, base, push.samples, push.cutoff);
    let lane1 = harden_lane(word, 1, base + 1, push.samples, push.cutoff);
    let lane2 = harden_lane(word, 2, base + 2, push.samples, push.cutoff);
    let lane3 = harden_lane(word, 3, base + 3, push.samples, push.cutoff);
    let packed = pack_u8x4(lane0, lane1, lane2, lane3);

    unsafe {
        *output.index_unchecked_mut(word_index as usize) = packed;
    }
}
