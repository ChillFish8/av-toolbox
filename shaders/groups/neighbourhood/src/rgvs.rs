use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::median::cswap;
use crate::{PlanePush, load_tile};

const TILE_DIM: u32 = 18;
const TILE_STRIDE: u32 = 19;
const TILE_LEN: usize = (TILE_DIM * TILE_STRIDE) as usize;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct CopyBorderPush {
    pub width: u32,
    pub height: u32,
    pub ring: u32,
    pub row_stride: u32,
}

#[inline(always)]
fn pair_reach(mi: f32, ma: f32, value: f32) -> f32 {
    let above = (ma - value).max(0.0);
    let below = (value - mi).max(0.0);
    above.max(below)
}

#[inline(always)]
fn update_two_min(min1: &mut f32, min2: &mut f32, sample: f32) {
    let next_min2 = (*min2).min((*min1).max(sample));
    let next_min1 = (*min1).min(sample);
    *min1 = next_min1;
    *min2 = next_min2;
}

#[inline(always)]
fn update_two_max(max1: &mut f32, max2: &mut f32, sample: f32) {
    let next_max2 = (*max2).max((*max1).min(sample));
    let next_max1 = (*max1).max(sample);
    *max1 = next_max1;
    *max2 = next_max2;
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "scalar rank selection operates on nine registers directly"
)]
fn second_min_max_of_9(
    v0: f32,
    v1: f32,
    v2: f32,
    v3: f32,
    v4: f32,
    v5: f32,
    v6: f32,
    v7: f32,
    v8: f32,
) -> (f32, f32) {
    let mut min1 = v0.min(v1);
    let mut min2 = v0.max(v1);
    update_two_min(&mut min1, &mut min2, v2);
    update_two_min(&mut min1, &mut min2, v3);
    update_two_min(&mut min1, &mut min2, v4);
    update_two_min(&mut min1, &mut min2, v5);
    update_two_min(&mut min1, &mut min2, v6);
    update_two_min(&mut min1, &mut min2, v7);
    update_two_min(&mut min1, &mut min2, v8);

    let mut max1 = v0.max(v1);
    let mut max2 = v0.min(v1);
    update_two_max(&mut max1, &mut max2, v2);
    update_two_max(&mut max1, &mut max2, v3);
    update_two_max(&mut max1, &mut max2, v4);
    update_two_max(&mut max1, &mut max2, v5);
    update_two_max(&mut max1, &mut max2, v6);
    update_two_max(&mut max1, &mut max2, v7);
    update_two_max(&mut max1, &mut max2, v8);

    (min2, max2)
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "scalar sorting network operates on eight registers directly"
)]
#[expect(
    unused_assignments,
    reason = "sorting network discards unused lanes after final swaps"
)]
fn third_and_sixth_of_8(
    mut n0: f32,
    mut n1: f32,
    mut n2: f32,
    mut n3: f32,
    mut n4: f32,
    mut n5: f32,
    mut n6: f32,
    mut n7: f32,
) -> (f32, f32) {
    cswap!(n0, n1);
    cswap!(n2, n3);
    cswap!(n4, n5);
    cswap!(n6, n7);

    cswap!(n0, n2);
    cswap!(n1, n3);
    cswap!(n4, n6);
    cswap!(n5, n7);

    cswap!(n1, n2);
    cswap!(n5, n6);

    cswap!(n0, n4);
    cswap!(n1, n5);
    cswap!(n2, n6);
    cswap!(n3, n7);

    cswap!(n2, n4);
    cswap!(n3, n5);

    cswap!(n1, n2);
    cswap!(n3, n4);
    cswap!(n5, n6);

    (n2, n5)
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(clippy::too_many_arguments, reason = "spirv entry point signature")]
pub fn repair(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] clip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] reference: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
    #[spirv(workgroup)] tile: &mut [f32; TILE_LEN],
    #[spirv(push_constant)] push: &PlanePush,
    #[spirv(spec_constant(id = 0, default = 1))] mode: u32,
) {
    load_tile::<1, TILE_DIM, TILE_STRIDE, TILE_LEN>(reference, tile, wg_id, lid, push.width, push.height, 1);
    workgroup_memory_barrier_with_group_sync();

    let gx = wg_id.x * 16 + lid.x;
    let gy = wg_id.y * 16 + lid.y;
    if gx >= push.width || gy >= push.height {
        return;
    }

    let index = (gy * push.width + gx) as usize;
    let value = unsafe { *clip.index_unchecked(index) };
    let at_border = gx == 0 || gy == 0 || gx + 1 == push.width || gy + 1 == push.height;

    let result = if at_border {
        value
    } else {
        let row0 = (lid.y * TILE_STRIDE + lid.x) as usize;
        let row1 = ((lid.y + 1) * TILE_STRIDE + lid.x) as usize;
        let row2 = ((lid.y + 2) * TILE_STRIDE + lid.x) as usize;

        let top_left = unsafe { *tile.index_unchecked(row0) };
        let top = unsafe { *tile.index_unchecked(row0 + 1) };
        let top_right = unsafe { *tile.index_unchecked(row0 + 2) };
        let left = unsafe { *tile.index_unchecked(row1) };
        let centre = unsafe { *tile.index_unchecked(row1 + 1) };
        let right = unsafe { *tile.index_unchecked(row1 + 2) };
        let bottom_left = unsafe { *tile.index_unchecked(row2) };
        let bottom = unsafe { *tile.index_unchecked(row2 + 1) };
        let bottom_right = unsafe { *tile.index_unchecked(row2 + 2) };

        if mode == 1 {
            let lowest = top_left
                .min(top)
                .min(top_right)
                .min(left)
                .min(centre)
                .min(right)
                .min(bottom_left)
                .min(bottom)
                .min(bottom_right);
            let highest = top_left
                .max(top)
                .max(top_right)
                .max(left)
                .max(centre)
                .max(right)
                .max(bottom_left)
                .max(bottom)
                .max(bottom_right);
            value.clamp(lowest, highest)
        } else if mode == 2 {
            let (low, high) = second_min_max_of_9(
                top_left,
                top,
                top_right,
                left,
                centre,
                right,
                bottom_left,
                bottom,
                bottom_right,
            );
            value.clamp(low, high)
        } else if mode == 13 {
            let (third_rank, sixth_rank) = third_and_sixth_of_8(
                top_left,
                top,
                top_right,
                left,
                right,
                bottom_left,
                bottom,
                bottom_right,
            );
            let low = third_rank.min(centre);
            let high = sixth_rank.max(centre);
            value.clamp(low, high)
        } else {
            let mi_one = top_left.min(bottom_right);
            let ma_one = top_left.max(bottom_right);
            let mi_two = top.min(bottom);
            let ma_two = top.max(bottom);
            let mi_three = top_right.min(bottom_left);
            let ma_three = top_right.max(bottom_left);
            let mi_four = left.min(right);
            let ma_four = left.max(right);

            if mode == 17 {
                let lower_bound = mi_one.max(mi_two).max(mi_three.max(mi_four));
                let upper_bound = ma_one.min(ma_two).min(ma_three.min(ma_four));
                let low = lower_bound.min(upper_bound).min(centre);
                let high = lower_bound.max(upper_bound).max(centre);
                value.clamp(low, high)
            } else {
                let reach_one = pair_reach(mi_one, ma_one, value);
                let reach_two = pair_reach(mi_two, ma_two, value);
                let reach_three = pair_reach(mi_three, ma_three, value);
                let reach_four = pair_reach(mi_four, ma_four, value);
                let reach = reach_one.min(reach_two).min(reach_three.min(reach_four));
                centre.clamp(value - reach, value + reach)
            }
        }
    };

    unsafe {
        *output.index_unchecked_mut(index) = result;
    }
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(clippy::too_many_arguments, reason = "spirv entry point signature")]
pub fn remove_grain(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(workgroup)] tile: &mut [f32; TILE_LEN],
    #[spirv(push_constant)] push: &PlanePush,
    #[spirv(spec_constant(id = 0, default = 7))] mode: u32,
    #[spirv(spec_constant(id = 1, default = 0))] border: u32,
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
    let at_border = gx == 0 || gy == 0 || gx + 1 == push.width || gy + 1 == push.height;

    let result = if at_border && border == 0 {
        centre
    } else {
        let top_left = unsafe { *tile.index_unchecked(row0) };
        let top = unsafe { *tile.index_unchecked(row0 + 1) };
        let top_right = unsafe { *tile.index_unchecked(row0 + 2) };
        let left = unsafe { *tile.index_unchecked(row1) };
        let right = unsafe { *tile.index_unchecked(row1 + 2) };
        let bottom_left = unsafe { *tile.index_unchecked(row2) };
        let bottom = unsafe { *tile.index_unchecked(row2 + 1) };
        let bottom_right = unsafe { *tile.index_unchecked(row2 + 2) };

        let mi_one = top_left.min(bottom_right);
        let ma_one = top_left.max(bottom_right);
        let mi_two = top.min(bottom);
        let ma_two = top.max(bottom);
        let mi_three = top_right.min(bottom_left);
        let ma_three = top_right.max(bottom_left);
        let mi_four = left.min(right);
        let ma_four = left.max(right);

        if mode == 22 {
            let average_one = (top_left + bottom_right) * 0.5;
            let average_two = (top + bottom) * 0.5;
            let average_three = (top_right + bottom_left) * 0.5;
            let average_four = (left + right) * 0.5;

            let low = average_one.min(average_two).min(average_three.min(average_four));
            let high = average_one.max(average_two).max(average_three.max(average_four));
            centre.clamp(low, high)
        } else if mode == 17 {
            let lower_bound = mi_one.max(mi_two).max(mi_three.max(mi_four));
            let upper_bound = ma_one.min(ma_two).min(ma_three.min(ma_four));
            let low = lower_bound.min(upper_bound);
            let high = lower_bound.max(upper_bound);
            centre.clamp(low, high)
        } else {
            let distance_four = ma_four - mi_four;
            let clipped_four = centre.clamp(mi_four, ma_four);
            let cost_four = (centre - clipped_four).abs() + distance_four;

            let mut chosen = clipped_four;
            let mut lowest_cost = cost_four;

            let distance_two = ma_two - mi_two;
            let clipped_two = centre.clamp(mi_two, ma_two);
            let cost_two = (centre - clipped_two).abs() + distance_two;
            if cost_two < lowest_cost {
                chosen = clipped_two;
                lowest_cost = cost_two;
            }

            let distance_three = ma_three - mi_three;
            let clipped_three = centre.clamp(mi_three, ma_three);
            let cost_three = (centre - clipped_three).abs() + distance_three;
            if cost_three < lowest_cost {
                chosen = clipped_three;
                lowest_cost = cost_three;
            }

            let distance_one = ma_one - mi_one;
            let clipped_one = centre.clamp(mi_one, ma_one);
            let cost_one = (centre - clipped_one).abs() + distance_one;
            if cost_one < lowest_cost {
                chosen = clipped_one;
            }

            chosen
        }
    };

    let out_index = (gy * push.width + gx) as usize;
    unsafe {
        *output.index_unchecked_mut(out_index) = result;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn copy_border(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(push_constant)] push: &CopyBorderPush,
) {
    let position = linear_id_2d(gid.x, gid.y, push.row_stride);
    if position >= push.ring {
        return;
    }

    let (column, row) = if position >= 2 * push.width {
        let side = position - 2 * push.width;
        ((side % 2) * (push.width - 1), 1 + side / 2)
    } else if position >= push.width {
        (position - push.width, push.height - 1)
    } else {
        (position, 0)
    };

    let index = (row * push.width + column) as usize;
    unsafe {
        *output.index_unchecked_mut(index) = *input.index_unchecked(index);
    }
}
