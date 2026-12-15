use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ReducePush {
    pub count: u32,
    pub chunk: u32,
    pub row_stride: u32,
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn extremes_of_plane(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ReducePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    let group = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    let start = group * push.chunk;
    if start >= push.count {
        return;
    }

    let end = (start + push.chunk).min(push.count);
    let mut low = unsafe { *input.index_unchecked(start as usize) };
    let mut high = low;
    let mut index = start + 1;
    while index < end {
        let value = unsafe { *input.index_unchecked(index as usize) };
        low = low.min(value);
        high = high.max(value);
        index += 1;
    }

    unsafe {
        *output.index_unchecked_mut((2 * group) as usize) = low;
        *output.index_unchecked_mut((2 * group + 1) as usize) = high;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn extremes_of_pairs(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ReducePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    let group = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    let start = group * push.chunk;
    if start >= push.count {
        return;
    }

    let end = (start + push.chunk).min(push.count);
    let mut low = unsafe { *input.index_unchecked((2 * start) as usize) };
    let mut high = unsafe { *input.index_unchecked((2 * start + 1) as usize) };
    let mut index = start + 1;
    while index < end {
        let next_low = unsafe { *input.index_unchecked((2 * index) as usize) };
        let next_high = unsafe { *input.index_unchecked((2 * index + 1) as usize) };
        low = low.min(next_low);
        high = high.max(next_high);
        index += 1;
    }

    unsafe {
        *output.index_unchecked_mut((2 * group) as usize) = low;
        *output.index_unchecked_mut((2 * group + 1) as usize) = high;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn sums_of_plane(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ReducePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    let group = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    let start = group * push.chunk;
    if start >= push.count {
        return;
    }

    let end = (start + push.chunk).min(push.count);
    let mut total = 0.0f32;
    let mut squares = 0.0f32;
    let mut index = start;
    while index < end {
        let value = unsafe { *input.index_unchecked(index as usize) };
        total += value;
        squares += value * value;
        index += 1;
    }

    unsafe {
        *output.index_unchecked_mut((2 * group) as usize) = total;
        *output.index_unchecked_mut((2 * group + 1) as usize) = squares;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn sums_of_pairs(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ReducePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    let group = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    let start = group * push.chunk;
    if start >= push.count {
        return;
    }

    let end = (start + push.chunk).min(push.count);
    let mut total = 0.0f32;
    let mut squares = 0.0f32;
    let mut index = start;
    while index < end {
        total += unsafe { *input.index_unchecked((2 * index) as usize) };
        squares += unsafe { *input.index_unchecked((2 * index + 1) as usize) };
        index += 1;
    }

    unsafe {
        *output.index_unchecked_mut((2 * group) as usize) = total;
        *output.index_unchecked_mut((2 * group + 1) as usize) = squares;
    }
}
