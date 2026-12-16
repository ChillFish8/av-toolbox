use av_toolbox_shader_common::coords::linear_id_2d;
use av_toolbox_shader_common::packed::pack_u8x4;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct BelowLocalMeanPush {
    pub samples: u32,
    pub row_stride: u32,
    pub offset: f32,
}

#[inline(always)]
fn sample_mask(smoothed: &[f32], mean: &[f32], index: u32, samples: u32, offset: f32) -> u32 {
    if index >= samples {
        return 0;
    }

    let smoothed_value = unsafe { *smoothed.index_unchecked(index as usize) };
    let mean_value = unsafe { *mean.index_unchecked(index as usize) };
    if smoothed_value <= mean_value - offset {
        255
    } else {
        0
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn below_local_mean(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &BelowLocalMeanPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] smoothed: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] mean: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [u32],
) {
    let word_index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    let base = word_index * 4;
    if base >= push.samples {
        return;
    }

    let lane0 = sample_mask(smoothed, mean, base, push.samples, push.offset);
    let lane1 = sample_mask(smoothed, mean, base + 1, push.samples, push.offset);
    let lane2 = sample_mask(smoothed, mean, base + 2, push.samples, push.offset);
    let lane3 = sample_mask(smoothed, mean, base + 3, push.samples, push.offset);
    let packed = pack_u8x4(lane0, lane1, lane2, lane3);

    unsafe {
        *output.index_unchecked_mut(word_index as usize) = packed;
    }
}
