use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct HalfBlockDifferencesPush {
    pub units: u32,
    pub width: u32,
    pub height: u32,
    pub half_x: u32,
    pub half_y: u32,
    pub across: u32,
    pub row_stride: u32,
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn half_block_differences(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &HalfBlockDifferencesPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] previous: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] current: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] cells: &mut [u32],
) {
    let unit = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if unit >= push.units {
        return;
    }

    let row = unit / push.across;
    let column = unit % push.across;
    let start_x = (column * push.half_x).min(push.width);
    let end_x = (start_x + push.half_x).min(push.width);
    let start_y = (row * push.half_y).min(push.height);
    let end_y = (start_y + push.half_y).min(push.height);

    let mut total = 0u32;
    let mut y = start_y;
    while y < end_y {
        let row_start = y * push.width;
        let mut x = start_x;
        while x < end_x {
            let index = (row_start + x) as usize;
            let previous_value = unsafe { *previous.index_unchecked(index) } as i32;
            let current_value = unsafe { *current.index_unchecked(index) } as i32;
            total += previous_value.abs_diff(current_value);
            x += 1;
        }
        y += 1;
    }

    unsafe {
        *cells.index_unchecked_mut(unit as usize) = total;
    }
}
