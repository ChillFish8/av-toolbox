use av_toolbox_shader_common::coords::linear_id_2d;
use av_toolbox_shader_common::packed::pack_u8x4;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::load_u8;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct HysteresisMarkPush {
    pub samples: u32,
    pub words: u32,
    pub row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct HysteresisSpreadPush {
    pub samples: u32,
    pub row_stride: u32,
    pub peak: f32,
}

#[inline(always)]
fn region_lane(region: &[f32], index: u32, samples: u32) -> u32 {
    if index >= samples {
        return 0;
    }

    let value = unsafe { *region.index_unchecked(index as usize) };
    if value > 0.0 { 255 } else { 0 }
}

#[inline(always)]
fn seed_lane(seeds_from: &[f32], region: &[f32], index: u32, samples: u32) -> u32 {
    if index >= samples {
        return 0;
    }

    let seed_value = unsafe { *seeds_from.index_unchecked(index as usize) };
    let region_value = unsafe { *region.index_unchecked(index as usize) };
    if seed_value > 0.0 && region_value > 0.0 {
        255
    } else {
        0
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn hysteresis_mark_region(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &HysteresisMarkPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] region: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] marks: &mut [u32],
) {
    let word_index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if word_index >= push.words {
        return;
    }

    let base = word_index * 4;
    let first = region_lane(region, base, push.samples);
    let second = region_lane(region, base + 1, push.samples);
    let third = region_lane(region, base + 2, push.samples);
    let fourth = region_lane(region, base + 3, push.samples);
    let packed = pack_u8x4(first, second, third, fourth);

    unsafe {
        *marks.index_unchecked_mut(word_index as usize) = packed;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn hysteresis_mark_seeds(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &HysteresisMarkPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] seeds_from: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] region: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] seeds: &mut [u32],
) {
    let word_index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if word_index >= push.words {
        return;
    }

    let base = word_index * 4;
    let first = seed_lane(seeds_from, region, base, push.samples);
    let second = seed_lane(seeds_from, region, base + 1, push.samples);
    let third = seed_lane(seeds_from, region, base + 2, push.samples);
    let fourth = seed_lane(seeds_from, region, base + 3, push.samples);
    let packed = pack_u8x4(first, second, third, fourth);

    unsafe {
        *seeds.index_unchecked_mut(word_index as usize) = packed;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn hysteresis_spread_kept(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &HysteresisSpreadPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] kept: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let value = if load_u8(kept, index) != 0 { push.peak } else { 0.0 };
    unsafe {
        *output.index_unchecked_mut(index as usize) = value;
    }
}
