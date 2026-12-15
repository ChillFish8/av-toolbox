use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::{IndexUnchecked, atomic_i_add};
use spirv_std::glam::UVec3;
use spirv_std::memory::{Scope, Semantics};
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ClearBinsPush {
    pub bin_count: u32,
    pub row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct CountBinsPush {
    pub samples: u32,
    pub bin_count: u32,
    pub row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct FindPercentilePush {
    pub target: f32,
    pub bin_count: u32,
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn clear_bins(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ClearBinsPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] bins: &mut [u32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.bin_count {
        return;
    }

    unsafe {
        *bins.index_unchecked_mut(index as usize) = 0;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn count_bins(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &CountBinsPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] range: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] bins: &mut [u32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let low = unsafe { *range.index_unchecked(0) };
    let high = unsafe { *range.index_unchecked(1) };
    let span = high - low;

    let mut bin = 0u32;
    if span > 0.0 {
        let sample = unsafe { *input.index_unchecked(index as usize) };
        let scaled = (sample - low) / span * (push.bin_count as f32);
        let clamped = scaled.max(0.0);
        let floored = clamped as u32;
        bin = floored.min(push.bin_count - 1);
    }

    unsafe {
        let slot = bins.index_unchecked_mut(bin as usize);
        atomic_i_add::<u32, { Scope::Device as u32 }, { Semantics::NONE.bits() }>(slot, 1);
    }
}

#[spirv(compute(threads(1, 1, 1)))]
pub fn find_percentile(
    #[spirv(push_constant)] push: &FindPercentilePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] bins: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] range: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] result: &mut [f32],
) {
    let low = unsafe { *range.index_unchecked(0) };
    let high = unsafe { *range.index_unchecked(1) };
    let span = high - low;
    let bin_width = span / (push.bin_count as f32);

    let mut running = 0u32;
    let mut found = false;
    let mut bin = 0u32;
    while bin < push.bin_count {
        running += unsafe { *bins.index_unchecked(bin as usize) };
        if !found && (running as f32) >= push.target {
            unsafe {
                *result.index_unchecked_mut(0) = low + (bin as f32 + 0.5) * bin_width;
            }
            found = true;
        }
        bin += 1;
    }

    if !found {
        unsafe {
            *result.index_unchecked_mut(0) = high;
        }
    }
}
