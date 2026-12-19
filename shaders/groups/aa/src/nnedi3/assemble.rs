use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::round_half_even_nonneg;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct Nnedi3AssemblePush {
    pub samples: u32,
    pub row_stride: u32,
    pub width: u32,
    pub offset: u32,
    pub clamp_limit: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct Nnedi3MergePush {
    pub samples: u32,
    pub row_stride: u32,
    pub store_limit: f32,
    pub peak: f32,
}

#[spirv(compute(threads(256)))]
pub fn nnedi3_assemble_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &Nnedi3AssemblePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] rebuilt: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
) {
    let position = linear_id_2d(gid.x, gid.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let row = position / push.width;
    let index = position as usize;
    let result = if (row & 1) == push.offset {
        unsafe { *input.index_unchecked(index) }
    } else {
        let raw = unsafe { *rebuilt.index_unchecked(index) };
        let clamped = raw.clamp(0.0, push.clamp_limit);
        round_half_even_nonneg(clamped)
    };

    unsafe {
        *output.index_unchecked_mut(index) = result;
    }
}

#[spirv(compute(threads(256)))]
pub fn nnedi3_merge_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &Nnedi3MergePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] rebuilt: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
) {
    let position = linear_id_2d(gid.x, gid.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let index = position as usize;
    let kept = unsafe { *input.index_unchecked(index) };
    let raw_rebuilt = unsafe { *rebuilt.index_unchecked(index) };
    let clamped_rebuilt = raw_rebuilt.clamp(0.0, push.store_limit);
    let rebuilt_rounded = round_half_even_nonneg(clamped_rebuilt);

    let total = kept + rebuilt_rounded + 1.0;
    let merged = (total * 0.5).floor();
    let clamped_merged = merged.clamp(0.0, push.peak);

    unsafe {
        *output.index_unchecked_mut(index) = clamped_merged;
    }
}
