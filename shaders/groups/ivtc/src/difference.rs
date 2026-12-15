use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

const SEGMENT: u32 = 1024;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct DifferenceSumsPush {
    pub units: u32,
    pub width: u32,
    pub segments: u32,
    pub row_stride: u32,
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn difference_sums(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &DifferenceSumsPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] first: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] second: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] sums: &mut [u32],
) {
    let unit = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if unit >= push.units {
        return;
    }

    let row = unit / push.segments;
    let segment = unit % push.segments;
    let start = segment * SEGMENT;
    let end = (start + SEGMENT).min(push.width);
    let row_start = row * push.width;

    let mut total = 0u32;
    let mut column = start;
    while column < end {
        let index = (row_start + column) as usize;
        let first_value = unsafe { *first.index_unchecked(index) } as i32;
        let second_value = unsafe { *second.index_unchecked(index) } as i32;
        total += first_value.abs_diff(second_value);
        column += 1;
    }

    unsafe {
        *sums.index_unchecked_mut(unit as usize) = total;
    }
}
