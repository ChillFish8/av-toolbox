use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

const WEIGHT_SHIFT: u32 = 14;
const WEIGHT_MAX: u32 = 1 << WEIGHT_SHIFT;
const WEIGHT_HALF: u32 = WEIGHT_MAX / 2;
const LEVELS: u32 = 255;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct SadMaskPush {
    pub flag_index: u32,
    pub width: u32,
    pub samples: u32,
    pub row_stride: u32,
    pub across: u32,
    pub down: u32,
    pub inverse_peak: f32,
}

#[inline(always)]
fn blend(first: u32, second: u32, weight: u32) -> u32 {
    let first_weight = WEIGHT_MAX - weight;
    (first * first_weight + second * weight + WEIGHT_HALF) >> WEIGHT_SHIFT
}

#[inline(always)]
fn block_byte(sads: &[f32], thresholds: &[f32], block: u32) -> u32 {
    let sad = unsafe { *sads.index_unchecked(block as usize) };

    let mut count = 0u32;
    let mut halving = 0u32;
    while halving < 8 {
        let probe = count + (128u32 >> halving);
        if probe <= LEVELS {
            let threshold = unsafe { *thresholds.index_unchecked((probe - 1) as usize) };
            if threshold <= sad {
                count = probe;
            }
        }
        halving += 1;
    }

    count
}

#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds each storage buffer explicitly"
)]
#[spirv(compute(threads(256, 1, 1)))]
pub fn sad_mask(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &SadMaskPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] sads: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] thresholds: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] across_table: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] down_table: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] flags: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let flagged = unsafe { *flags.index_unchecked(push.flag_index as usize) };
    if flagged != 0 {
        unsafe {
            *output.index_unchecked_mut(index as usize) = 0.0;
        }
        return;
    }

    let x = index % push.width;
    let y = index / push.width;

    let left = unsafe { *across_table.index_unchecked((2 * x) as usize) };
    let right_weight = unsafe { *across_table.index_unchecked((2 * x + 1) as usize) };
    let right = (left + 1).min(push.across - 1);
    let top = unsafe { *down_table.index_unchecked((2 * y) as usize) };
    let bottom_weight = unsafe { *down_table.index_unchecked((2 * y + 1) as usize) };
    let bottom = (top + 1).min(push.down - 1);

    let top_left = block_byte(sads, thresholds, top * push.across + left);
    let bottom_left = block_byte(sads, thresholds, bottom * push.across + left);
    let top_right = block_byte(sads, thresholds, top * push.across + right);
    let bottom_right = block_byte(sads, thresholds, bottom * push.across + right);

    let left_column = blend(top_left, bottom_left, bottom_weight);
    let right_column = blend(top_right, bottom_right, bottom_weight);
    let byte = blend(left_column, right_column, right_weight);

    unsafe {
        *output.index_unchecked_mut(index as usize) = byte as f32 * push.inverse_peak;
    }
}
