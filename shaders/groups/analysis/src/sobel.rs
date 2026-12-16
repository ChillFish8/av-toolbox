use av_toolbox_shader_common::border::mirror_index;
use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct SobelPush {
    pub samples: u32,
    pub row_stride: u32,
    pub width: u32,
    pub height: u32,
}

#[inline(always)]
fn tap(input: &[f32], width: u32, height: u32, column: i32, row: i32) -> f32 {
    let x = mirror_index(column, width);
    let y = mirror_index(row, height);
    let index = (y * width + x) as usize;
    unsafe { *input.index_unchecked(index) }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn sobel_gradients(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &SobelPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] horizontal: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] vertical: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let x = (index % push.width) as i32;
    let y = (index / push.width) as i32;

    let up_left = tap(input, push.width, push.height, x - 1, y - 1);
    let up = tap(input, push.width, push.height, x, y - 1);
    let up_right = tap(input, push.width, push.height, x + 1, y - 1);
    let left = tap(input, push.width, push.height, x - 1, y);
    let right = tap(input, push.width, push.height, x + 1, y);
    let down_left = tap(input, push.width, push.height, x - 1, y + 1);
    let down = tap(input, push.width, push.height, x, y + 1);
    let down_right = tap(input, push.width, push.height, x + 1, y + 1);

    let across = (up_right + 2.0 * right + down_right) - (up_left + 2.0 * left + down_left);
    let down_grad = (down_left + 2.0 * down + down_right) - (up_left + 2.0 * up + up_right);

    unsafe {
        *horizontal.index_unchecked_mut(index as usize) = across;
        *vertical.index_unchecked_mut(index as usize) = down_grad;
    }
}
