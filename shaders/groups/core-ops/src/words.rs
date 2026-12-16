use av_toolbox_shader_common::coords::linear_id_2d;
use av_toolbox_shader_common::packed::{pack_u8x4, pack_u16x2};
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::{load_u8, load_u16};

#[repr(C)]
#[derive(Copy, Clone)]
pub struct CopyPush {
    pub output_samples: u32,
    pub available: u32,
    pub row_stride: u32,
}

#[inline(always)]
fn sample_u8(input: &[u32], index: u32, output_samples: u32, available: u32) -> u32 {
    if index < output_samples && index < available {
        load_u8(input, index)
    } else {
        0
    }
}

#[inline(always)]
fn sample_u16(input: &[u32], index: u32, output_samples: u32, available: u32) -> u32 {
    if index < output_samples && index < available {
        load_u16(input, index)
    } else {
        0
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn copy_plane(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &CopyPush,
    #[spirv(spec_constant(id = 0, default = 0))] element: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [u32],
) {
    let word_index = linear_id_2d(global_id.x, global_id.y, push.row_stride);

    if element == 0 {
        let base = word_index * 4;
        if base >= push.output_samples {
            return;
        }

        let first = sample_u8(input, base, push.output_samples, push.available);
        let second = sample_u8(input, base + 1, push.output_samples, push.available);
        let third = sample_u8(input, base + 2, push.output_samples, push.available);
        let fourth = sample_u8(input, base + 3, push.output_samples, push.available);
        let packed = pack_u8x4(first, second, third, fourth);
        unsafe {
            *output.index_unchecked_mut(word_index as usize) = packed;
        }
    } else {
        let base = word_index * 2;
        if base >= push.output_samples {
            return;
        }

        let low = sample_u16(input, base, push.output_samples, push.available);
        let high = sample_u16(input, base + 1, push.output_samples, push.available);
        let packed = pack_u16x2(low, high);
        unsafe {
            *output.index_unchecked_mut(word_index as usize) = packed;
        }
    }
}
