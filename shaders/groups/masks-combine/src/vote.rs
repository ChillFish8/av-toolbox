use av_toolbox_shader_common::coords::linear_id_2d;
use av_toolbox_shader_common::packed::{pack_u8x4, unpack_u8};
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ClearVotesPush {
    pub samples: u32,
    pub row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct CastVotePush {
    pub samples: u32,
    pub row_stride: u32,
    pub threshold: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct TallyVotesPush {
    pub samples: u32,
    pub row_stride: u32,
    pub votes: u32,
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn clear_votes(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ClearVotesPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] counts: &mut [u32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    unsafe {
        *counts.index_unchecked_mut(index as usize) = 0;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn cast_vote(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &CastVotePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] counts: &mut [u32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let word = unsafe { *input.index_unchecked((index >> 2) as usize) };
    let sample = unpack_u8(word, index & 3);
    if sample >= push.threshold {
        let current = unsafe { *counts.index_unchecked(index as usize) };
        unsafe {
            *counts.index_unchecked_mut(index as usize) = current + 1;
        }
    }
}

#[inline(always)]
fn tally_lane(counts: &[u32], index: u32, samples: u32, votes: u32) -> u32 {
    if index >= samples {
        return 0;
    }

    let count = unsafe { *counts.index_unchecked(index as usize) };
    if count >= votes { 255 } else { 0 }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn tally_votes(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &TallyVotesPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] counts: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [u32],
) {
    let word_index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    let base = word_index * 4;
    if base >= push.samples {
        return;
    }

    let lane0 = tally_lane(counts, base, push.samples, push.votes);
    let lane1 = tally_lane(counts, base + 1, push.samples, push.votes);
    let lane2 = tally_lane(counts, base + 2, push.samples, push.votes);
    let lane3 = tally_lane(counts, base + 3, push.samples, push.votes);
    let packed = pack_u8x4(lane0, lane1, lane2, lane3);

    unsafe {
        *output.index_unchecked_mut(word_index as usize) = packed;
    }
}
