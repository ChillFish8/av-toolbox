use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::clamp_i32;
use crate::confidence::confidence_of;

const WORKGROUP_SIZE: u32 = 256;
const MAX_BLOCK_PIXELS: usize = 32 * 32;
const MAX_CANDIDATES: usize = 17 * 17;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct CoarsePush {
    pub level_width: u32,
    pub level_height: u32,
    pub blksize: u32,
    pub step: u32,
    pub search_radius: u32,
    pub level_scale: u32,
    pub fine_across: u32,
    pub fine_down: u32,
    pub fine_step: u32,
    pub coarse_across: u32,
    pub coarse_down: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct FinePush {
    pub width: u32,
    pub height: u32,
    pub blksize: u32,
    pub step: u32,
    pub search_radius: u32,
    pub across: u32,
    pub use_seed: u32,
    pub write_confidence: u32,
    pub noise_floor: f32,
    pub thsad: f32,
}

#[expect(
    clippy::too_many_arguments,
    reason = "tile loader takes explicit plane dimensions and block origin"
)]
#[inline(always)]
fn load_centre(
    centre: &[f32],
    tile: &mut [f32; MAX_BLOCK_PIXELS],
    unit_pos: u32,
    origin_x: i32,
    origin_y: i32,
    width: u32,
    height: u32,
    blksize: u32,
) {
    let block_pixels = blksize * blksize;
    let mut pixel = unit_pos;
    while pixel < block_pixels {
        let px = pixel % blksize;
        let py = pixel / blksize;
        let clamped_x = clamp_i32(origin_x + px as i32, width as i32);
        let clamped_y = clamp_i32(origin_y + py as i32, height as i32);
        let value = unsafe { *centre.index_unchecked((clamped_y * width as i32 + clamped_x) as usize) };
        unsafe {
            *tile.index_unchecked_mut(pixel as usize) = value;
        }
        pixel += WORKGROUP_SIZE;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "candidate scorer takes explicit window and plane dimensions"
)]
#[inline(always)]
fn score_candidates(
    tile: &[f32; MAX_BLOCK_PIXELS],
    neighbour: &[f32],
    scratch: &mut [f32; MAX_CANDIDATES],
    unit_pos: u32,
    origin_x: i32,
    origin_y: i32,
    seed_x: i32,
    seed_y: i32,
    width: u32,
    height: u32,
    blksize: u32,
    search_radius: u32,
) {
    let window_side = 2 * search_radius + 1;
    let candidates = window_side * window_side;

    let mut candidate = unit_pos;
    while candidate < candidates {
        let dy = candidate / window_side;
        let dx = candidate % window_side;
        let mvx = seed_x + (dx as i32 - search_radius as i32);
        let mvy = seed_y + (dy as i32 - search_radius as i32);

        let mut sad = 0.0f32;
        let mut iy = 0u32;
        while iy < blksize {
            let mut ix = 0u32;
            while ix < blksize {
                let cx = origin_x + ix as i32;
                let cy = origin_y + iy as i32;
                let centre_value = unsafe { *tile.index_unchecked((iy * blksize + ix) as usize) };
                let nx = clamp_i32(cx + mvx, width as i32);
                let ny = clamp_i32(cy + mvy, height as i32);
                let neighbour_value =
                    unsafe { *neighbour.index_unchecked((ny * width as i32 + nx) as usize) };
                let diff = centre_value - neighbour_value;
                let abs_diff = if diff < 0.0 { -diff } else { diff };
                sad += abs_diff;
                ix += 1;
            }
            iy += 1;
        }

        unsafe {
            *scratch.index_unchecked_mut(candidate as usize) = sad;
        }
        candidate += WORKGROUP_SIZE;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds each storage buffer and workgroup array explicitly"
)]
#[spirv(compute(threads(256, 1, 1)))]
pub fn block_match_coarse(
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup)] tile: &mut [f32; MAX_BLOCK_PIXELS],
    #[spirv(workgroup)] scratch: &mut [f32; MAX_CANDIDATES],
    #[spirv(push_constant)] push: &CoarsePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] centre: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] neighbour: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] vectors: &mut [i32],
) {
    let bx = workgroup_id.x;
    let by = workgroup_id.y;
    let unit_pos = local_id.x;
    let origin_x = bx as i32 * push.step as i32;
    let origin_y = by as i32 * push.step as i32;

    load_centre(
        centre,
        tile,
        unit_pos,
        origin_x,
        origin_y,
        push.level_width,
        push.level_height,
        push.blksize,
    );
    workgroup_memory_barrier_with_group_sync();

    score_candidates(
        tile,
        neighbour,
        scratch,
        unit_pos,
        origin_x,
        origin_y,
        0,
        0,
        push.level_width,
        push.level_height,
        push.blksize,
        push.search_radius,
    );
    workgroup_memory_barrier_with_group_sync();

    if unit_pos != 0 {
        return;
    }

    let window_side = 2 * push.search_radius + 1;
    let mut best_sad = 1.0e30f32;
    let mut best_dx = 0i32;
    let mut best_dy = 0i32;
    let mut dy = 0u32;
    while dy < window_side {
        let mut dx = 0u32;
        while dx < window_side {
            let sad = unsafe { *scratch.index_unchecked((dy * window_side + dx) as usize) };
            if sad < best_sad {
                best_sad = sad;
                best_dx = dx as i32 - push.search_radius as i32;
                best_dy = dy as i32 - push.search_radius as i32;
            }
            dx += 1;
        }
        dy += 1;
    }

    let zero_index = (push.search_radius * window_side + push.search_radius) as usize;
    let zero_sad = unsafe { *scratch.index_unchecked(zero_index) };
    if zero_sad <= best_sad {
        best_dx = 0;
        best_dy = 0;
    }

    let mvx_fine = best_dx * push.level_scale as i32;
    let mvy_fine = best_dy * push.level_scale as i32;

    let fbx_start = (bx * push.step * push.level_scale / push.fine_step).min(push.fine_across);
    let mut fbx_end = ((bx + 1) * push.step * push.level_scale / push.fine_step).min(push.fine_across);
    if bx == push.coarse_across - 1 {
        fbx_end = push.fine_across;
    }

    let fby_start = (by * push.step * push.level_scale / push.fine_step).min(push.fine_down);
    let mut fby_end = ((by + 1) * push.step * push.level_scale / push.fine_step).min(push.fine_down);
    if by == push.coarse_down - 1 {
        fby_end = push.fine_down;
    }

    let mut fby = fby_start;
    while fby < fby_end {
        let mut fbx = fbx_start;
        while fbx < fbx_end {
            let index = ((fby * push.fine_across + fbx) * 2) as usize;
            unsafe {
                *vectors.index_unchecked_mut(index) = mvx_fine;
                *vectors.index_unchecked_mut(index + 1) = mvy_fine;
            }
            fbx += 1;
        }
        fby += 1;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds each storage buffer and workgroup array explicitly"
)]
#[spirv(compute(threads(256, 1, 1)))]
pub fn block_match_fine(
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup)] tile: &mut [f32; MAX_BLOCK_PIXELS],
    #[spirv(workgroup)] scratch: &mut [f32; MAX_CANDIDATES],
    #[spirv(push_constant)] push: &FinePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] centre: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] neighbour: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] vectors: &mut [i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] sads: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] confidence: &mut [f32],
) {
    let bx = workgroup_id.x;
    let by = workgroup_id.y;
    let unit_pos = local_id.x;
    let block = by * push.across + bx;
    let slot = (block * 2) as usize;

    let (seed_dx, seed_dy) = if push.use_seed == 1 {
        let dx = unsafe { *vectors.index_unchecked(slot) };
        let dy = unsafe { *vectors.index_unchecked(slot + 1) };
        (dx, dy)
    } else {
        (0, 0)
    };

    let origin_x = bx as i32 * push.step as i32;
    let origin_y = by as i32 * push.step as i32;

    load_centre(
        centre,
        tile,
        unit_pos,
        origin_x,
        origin_y,
        push.width,
        push.height,
        push.blksize,
    );
    workgroup_memory_barrier_with_group_sync();

    score_candidates(
        tile,
        neighbour,
        scratch,
        unit_pos,
        origin_x,
        origin_y,
        seed_dx,
        seed_dy,
        push.width,
        push.height,
        push.blksize,
        push.search_radius,
    );
    workgroup_memory_barrier_with_group_sync();

    if unit_pos != 0 {
        return;
    }

    let window_side = 2 * push.search_radius + 1;
    let mut best_sad = 1.0e30f32;
    let mut best_dx = seed_dx;
    let mut best_dy = seed_dy;
    let mut dy = 0u32;
    while dy < window_side {
        let mut dx = 0u32;
        while dx < window_side {
            let sad = unsafe { *scratch.index_unchecked((dy * window_side + dx) as usize) };
            if sad < best_sad {
                best_sad = sad;
                best_dx = seed_dx + (dx as i32 - push.search_radius as i32);
                best_dy = seed_dy + (dy as i32 - push.search_radius as i32);
            }
            dx += 1;
        }
        dy += 1;
    }

    let seed_index = (push.search_radius * window_side + push.search_radius) as usize;
    let seed_sad = unsafe { *scratch.index_unchecked(seed_index) };
    if seed_sad <= best_sad {
        best_sad = seed_sad;
        best_dx = seed_dx;
        best_dy = seed_dy;
    }

    unsafe {
        *vectors.index_unchecked_mut(slot) = best_dx;
        *vectors.index_unchecked_mut(slot + 1) = best_dy;
        *sads.index_unchecked_mut(block as usize) = best_sad;
    }

    if push.write_confidence != 0 {
        let score = confidence_of(best_sad, push.noise_floor, push.thsad);
        unsafe {
            *confidence.index_unchecked_mut(block as usize) = score;
        }
    }
}
