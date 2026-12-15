use av_toolbox_shader_common::border::clamp_index;
use av_toolbox_shader_common::coords::{in_bounds, plane_index};
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct PadPush {
    pub input_width: u32,
    pub input_height: u32,
    pub output_width: u32,
    pub output_height: u32,
    pub amount: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct CropPush {
    pub input_width: u32,
    pub output_width: u32,
    pub output_height: u32,
    pub amount: u32,
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn pad(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &PadPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    let x = global_id.x;
    let y = global_id.y;
    if !in_bounds(x, y, push.output_width, push.output_height) {
        return;
    }

    let signed_amount = push.amount as i32;
    let source_x = clamp_index(x as i32 - signed_amount, push.input_width);
    let source_y = clamp_index(y as i32 - signed_amount, push.input_height);
    let src_index = plane_index(source_x, source_y, push.input_width);
    let dst_index = plane_index(x, y, push.output_width);

    let value = unsafe { *input.index_unchecked(src_index) };
    unsafe {
        *output.index_unchecked_mut(dst_index) = value;
    }
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn crop(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &CropPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    let x = global_id.x;
    let y = global_id.y;
    if !in_bounds(x, y, push.output_width, push.output_height) {
        return;
    }

    let source_x = x + push.amount;
    let source_y = y + push.amount;
    let src_index = plane_index(source_x, source_y, push.input_width);
    let dst_index = plane_index(x, y, push.output_width);

    let value = unsafe { *input.index_unchecked(src_index) };
    unsafe {
        *output.index_unchecked_mut(dst_index) = value;
    }
}
