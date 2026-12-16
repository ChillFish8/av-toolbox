use av_toolbox_shader_common::border::mirror_index;
use av_toolbox_shader_common::coords::{in_bounds, plane_index};
use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::UVec3;
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;
use spirv_std::spirv;

const TILE_SIDE: u32 = 22;
const TILE_ELEMENTS: u32 = TILE_SIDE * TILE_SIDE;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ShadowBilateralPush {
    pub width: u32,
    pub height: u32,
    pub colour_sigma: f32,
}

#[inline(always)]
fn spatial_weight(distance_sq: u32) -> f32 {
    if distance_sq == 0 {
        1.0
    } else if distance_sq == 1 {
        0.989_847_84
    } else if distance_sq == 2 {
        0.979_798_73
    } else if distance_sq == 4 {
        0.960_005_64
    } else if distance_sq == 5 {
        0.950_259_5
    } else if distance_sq == 8 {
        0.921_610_8
    } else {
        0.912_254_45
    }
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn bilateral(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(push_constant)] push: &ShadowBilateralPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(workgroup)] tile: &mut [f32; (TILE_SIDE * TILE_SIDE) as usize],
) {
    let origin_x = (workgroup_id.x * 16) as i32 - 3;
    let origin_y = (workgroup_id.y * 16) as i32 - 3;
    let mut tile_index = local_id.y * 16 + local_id.x;

    while tile_index < TILE_ELEMENTS {
        let tile_y = tile_index / TILE_SIDE;
        let tile_x = tile_index % TILE_SIDE;
        let source_column = mirror_index(origin_x + tile_x as i32, push.width);
        let source_row = mirror_index(origin_y + tile_y as i32, push.height);
        let source_index = plane_index(source_column, source_row, push.width);
        let sample = unsafe { *input.index_unchecked(source_index) };

        unsafe {
            *tile.index_unchecked_mut(tile_index as usize) = sample;
        }

        tile_index += 256;
    }

    workgroup_memory_barrier_with_group_sync();

    if !in_bounds(global_id.x, global_id.y, push.width, push.height) {
        return;
    }

    let local_x = local_id.x + 3;
    let local_y = local_id.y + 3;
    let centre_tile_index = (local_y * TILE_SIDE + local_x) as usize;
    let centre = unsafe { *tile.index_unchecked(centre_tile_index) };
    let colour_spread = 2.0 * push.colour_sigma * push.colour_sigma;

    let mut total = 0.0f32;
    let mut weights = 0.0f32;
    let mut step_y = 0u32;
    while step_y < 7 {
        let mut step_x = 0u32;
        while step_x < 7 {
            let offset_x = step_x as i32 - 3;
            let offset_y = step_y as i32 - 3;
            let distance_sq = (offset_x * offset_x + offset_y * offset_y) as u32;

            if distance_sq <= 9 {
                let sample_x = local_id.x + step_x;
                let sample_y = local_id.y + step_y;
                let sample_index = (sample_y * TILE_SIDE + sample_x) as usize;
                let value = unsafe { *tile.index_unchecked(sample_index) };
                let change = value - centre;
                let spatial = spatial_weight(distance_sq);
                let colour = (-(change * change) / colour_spread).exp();
                let weight = spatial * colour;

                total += value * weight;
                weights += weight;
            }

            step_x += 1;
        }
        step_y += 1;
    }

    let centre_index = plane_index(global_id.x, global_id.y, push.width);
    unsafe {
        *output.index_unchecked_mut(centre_index) = total / weights;
    }
}
