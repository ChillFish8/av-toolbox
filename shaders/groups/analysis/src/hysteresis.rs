use av_toolbox_shader_common::coords::linear_id_2d;
use av_toolbox_shader_common::packed::pack_u8x4;
use spirv_std::arch::{IndexUnchecked, atomic_load, atomic_store};
use spirv_std::glam::UVec3;
use spirv_std::memory::{Scope, Semantics};
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct HysteresisMarkPush {
    pub samples: u32,
    pub words: u32,
    pub row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct HysteresisSeedPush {
    pub samples: u32,
    pub row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct HysteresisApplyPush {
    pub samples: u32,
    pub row_stride: u32,
    pub peak: f32,
}

#[inline(always)]
fn region_lane_and_clear(region: &[f32], counts: &mut [u32], index: u32, samples: u32) -> u32 {
    if index >= samples {
        return 0;
    }

    unsafe {
        *counts.index_unchecked_mut(index as usize) = 0;
    }

    let value = unsafe { *region.index_unchecked(index as usize) };
    if value > 0.0 { 255 } else { 0 }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn hysteresis_mark_region_and_clear(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &HysteresisMarkPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] region: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] marks: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] counts: &mut [u32],
) {
    let word_index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if word_index >= push.words {
        return;
    }

    let base = word_index * 4;
    let first = region_lane_and_clear(region, counts, base, push.samples);
    let second = region_lane_and_clear(region, counts, base + 1, push.samples);
    let third = region_lane_and_clear(region, counts, base + 2, push.samples);
    let fourth = region_lane_and_clear(region, counts, base + 3, push.samples);
    let packed = pack_u8x4(first, second, third, fourth);

    unsafe {
        *marks.index_unchecked_mut(word_index as usize) = packed;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn hysteresis_mark_seeded_roots(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &HysteresisSeedPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] labels: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] seeds_from: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] region: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] counts: &mut [u32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let label = unsafe { *labels.index_unchecked(index as usize) };
    let seed_value = unsafe { *seeds_from.index_unchecked(index as usize) };
    let region_value = unsafe { *region.index_unchecked(index as usize) };

    if label != u32::MAX && seed_value > 0.0 && region_value > 0.0 {
        let existing = unsafe {
            let slot = counts.index_unchecked_mut(label as usize);
            atomic_load::<u32, { Scope::Device as u32 }, { Semantics::NONE.bits() }>(slot)
        };
        if existing == 0 {
            unsafe {
                let slot = counts.index_unchecked_mut(label as usize);
                atomic_store::<u32, { Scope::Device as u32 }, { Semantics::NONE.bits() }>(slot, 1);
            }
        }
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn hysteresis_apply_kept(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &HysteresisApplyPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] labels: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] counts: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let label = unsafe { *labels.index_unchecked(index as usize) };
    let kept = if label != u32::MAX {
        let flag = unsafe { *counts.index_unchecked(label as usize) };
        flag != 0
    } else {
        false
    };
    let value = if kept { push.peak } else { 0.0 };

    unsafe {
        *output.index_unchecked_mut(index as usize) = value;
    }
}
