use av_toolbox_shader_common::border::mirror_index;
use av_toolbox_shader_common::coords::{in_bounds, linear_id_2d, plane_index};
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ShadowBilateralPush {
    pub width: u32,
    pub height: u32,
    pub colour_sigma: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct DivideOutLightPush {
    pub samples: u32,
    pub row_stride: u32,
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn bilateral(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ShadowBilateralPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    if !in_bounds(global_id.x, global_id.y, push.width, push.height) {
        return;
    }

    let column = global_id.x as i32;
    let row = global_id.y as i32;
    let centre_index = plane_index(global_id.x, global_id.y, push.width);
    let centre = unsafe { *input.index_unchecked(centre_index) };
    let colour_spread = 2.0 * push.colour_sigma * push.colour_sigma;

    let mut total = 0.0f32;
    let mut weights = 0.0f32;
    let mut step_y = 0u32;
    while step_y < 7 {
        let mut step_x = 0u32;
        while step_x < 7 {
            let offset_x = step_x as i32 - 3;
            let offset_y = step_y as i32 - 3;
            let distance = (offset_x * offset_x + offset_y * offset_y) as f32;

            if distance <= 9.0 {
                let source_column = mirror_index(column + offset_x, push.width);
                let source_row = mirror_index(row + offset_y, push.height);
                let source_index = plane_index(source_column, source_row, push.width);
                let value = unsafe { *input.index_unchecked(source_index) };
                let change = value - centre;
                let spatial = (-distance / 98.0).exp();
                let colour = (-(change * change) / colour_spread).exp();
                let weight = spatial * colour;

                total += value * weight;
                weights += weight;
            }

            step_x += 1;
        }
        step_y += 1;
    }

    unsafe {
        *output.index_unchecked_mut(centre_index) = total / weights;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn divide_out_light(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &DivideOutLightPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] denoised: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] blurred: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let epsilon = 1.0_f32 / 255.0_f32;
    let target = 128.0_f32 / 255.0_f32;
    let denoised_value = unsafe { *denoised.index_unchecked(index as usize) };
    let blurred_value = unsafe { *blurred.index_unchecked(index as usize) };
    let evened = denoised_value / (blurred_value + epsilon) * target;

    unsafe {
        *output.index_unchecked_mut(index as usize) = evened.clamp(0.0, 1.0);
    }
}
