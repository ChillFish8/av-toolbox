use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::{PlanePush, load_tile};

const TILE_DIM: u32 = 18;
const TILE_STRIDE: u32 = 19;
const TILE_LEN: usize = (TILE_DIM * TILE_STRIDE) as usize;

#[inline(always)]
fn pick_extreme(best: f32, candidate: f32, maximum: u32) -> f32 {
    if maximum != 0 {
        best.max(candidate)
    } else {
        best.min(candidate)
    }
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(clippy::too_many_arguments, reason = "spirv entry point signature")]
pub fn extreme(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(workgroup)] tile: &mut [f32; TILE_LEN],
    #[spirv(push_constant)] push: &PlanePush,
    #[spirv(spec_constant(id = 0, default = 0))] shape: u32,
    #[spirv(spec_constant(id = 1, default = 0))] maximum: u32,
) {
    load_tile::<1, TILE_DIM, TILE_STRIDE, TILE_LEN>(input, tile, wg_id, lid, push.width, push.height, 0);
    workgroup_memory_barrier_with_group_sync();

    let gx = wg_id.x * 16 + lid.x;
    let gy = wg_id.y * 16 + lid.y;
    if gx >= push.width || gy >= push.height {
        return;
    }

    let row0 = (lid.y * TILE_STRIDE + lid.x) as usize;
    let row1 = ((lid.y + 1) * TILE_STRIDE + lid.x) as usize;
    let row2 = ((lid.y + 2) * TILE_STRIDE + lid.x) as usize;

    let centre = unsafe { *tile.index_unchecked(row1 + 1) };
    let mut best = centre;

    if shape == 0 {
        let top_left = unsafe { *tile.index_unchecked(row0) };
        let top = unsafe { *tile.index_unchecked(row0 + 1) };
        let top_right = unsafe { *tile.index_unchecked(row0 + 2) };
        let left = unsafe { *tile.index_unchecked(row1) };
        let right = unsafe { *tile.index_unchecked(row1 + 2) };
        let bottom_left = unsafe { *tile.index_unchecked(row2) };
        let bottom = unsafe { *tile.index_unchecked(row2 + 1) };
        let bottom_right = unsafe { *tile.index_unchecked(row2 + 2) };

        best = pick_extreme(best, top_left, maximum);
        best = pick_extreme(best, top, maximum);
        best = pick_extreme(best, top_right, maximum);
        best = pick_extreme(best, left, maximum);
        best = pick_extreme(best, right, maximum);
        best = pick_extreme(best, bottom_left, maximum);
        best = pick_extreme(best, bottom, maximum);
        best = pick_extreme(best, bottom_right, maximum);
    } else if shape == 1 {
        let top = unsafe { *tile.index_unchecked(row0 + 1) };
        let left = unsafe { *tile.index_unchecked(row1) };
        let right = unsafe { *tile.index_unchecked(row1 + 2) };
        let bottom = unsafe { *tile.index_unchecked(row2 + 1) };

        best = pick_extreme(best, top, maximum);
        best = pick_extreme(best, left, maximum);
        best = pick_extreme(best, right, maximum);
        best = pick_extreme(best, bottom, maximum);
    } else if shape == 2 {
        let left = unsafe { *tile.index_unchecked(row1) };
        let right = unsafe { *tile.index_unchecked(row1 + 2) };

        best = pick_extreme(best, left, maximum);
        best = pick_extreme(best, right, maximum);
    } else if shape == 3 {
        let top = unsafe { *tile.index_unchecked(row0 + 1) };
        let bottom = unsafe { *tile.index_unchecked(row2 + 1) };

        best = pick_extreme(best, top, maximum);
        best = pick_extreme(best, bottom, maximum);
    } else {
        let top_left = unsafe { *tile.index_unchecked(row0) };
        let top_right = unsafe { *tile.index_unchecked(row0 + 2) };
        let bottom_left = unsafe { *tile.index_unchecked(row2) };
        let bottom_right = unsafe { *tile.index_unchecked(row2 + 2) };

        best = pick_extreme(best, top_left, maximum);
        best = pick_extreme(best, top_right, maximum);
        best = pick_extreme(best, bottom_left, maximum);
        best = pick_extreme(best, bottom_right, maximum);
    }

    let out_index = (gy * push.width + gx) as usize;
    unsafe {
        *output.index_unchecked_mut(out_index) = best;
    }
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(clippy::too_many_arguments, reason = "spirv entry point signature")]
pub fn spread(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(workgroup)] tile: &mut [f32; TILE_LEN],
    #[spirv(push_constant)] push: &PlanePush,
    #[spirv(spec_constant(id = 0, default = 0))] inflate: u32,
    #[spirv(spec_constant(id = 1, default = 0))] clamp: u32,
) {
    load_tile::<1, TILE_DIM, TILE_STRIDE, TILE_LEN>(input, tile, wg_id, lid, push.width, push.height, clamp);
    workgroup_memory_barrier_with_group_sync();

    let gx = wg_id.x * 16 + lid.x;
    let gy = wg_id.y * 16 + lid.y;
    if gx >= push.width || gy >= push.height {
        return;
    }

    let row0 = (lid.y * TILE_STRIDE + lid.x) as usize;
    let row1 = ((lid.y + 1) * TILE_STRIDE + lid.x) as usize;
    let row2 = ((lid.y + 2) * TILE_STRIDE + lid.x) as usize;

    let t0 = unsafe { *tile.index_unchecked(row0) };
    let t1 = unsafe { *tile.index_unchecked(row0 + 1) };
    let t2 = unsafe { *tile.index_unchecked(row0 + 2) };
    let t3 = unsafe { *tile.index_unchecked(row1) };
    let centre = unsafe { *tile.index_unchecked(row1 + 1) };
    let t5 = unsafe { *tile.index_unchecked(row1 + 2) };
    let t6 = unsafe { *tile.index_unchecked(row2) };
    let t7 = unsafe { *tile.index_unchecked(row2 + 1) };
    let t8 = unsafe { *tile.index_unchecked(row2 + 2) };

    let total = ((((((t0 + t1) + t2) + t3) + t5) + t6) + t7) + t8;
    let mean = total * 0.125;
    let picked = if inflate != 0 {
        mean.max(centre)
    } else {
        mean.min(centre)
    };

    let out_index = (gy * push.width + gx) as usize;
    unsafe {
        *output.index_unchecked_mut(out_index) = picked;
    }
}
