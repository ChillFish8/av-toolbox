use av_toolbox_shader_common::border::mirror_index;
use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::PlanePush;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct CopyBorderPush {
    pub width: u32,
    pub height: u32,
    pub ring: u32,
    pub row_stride: u32,
}

#[inline(always)]
fn window_value(values: &[f32], width: u32, x: u32, y: u32, slot: u32) -> f32 {
    let row = y + slot / 3 - 1;
    let column = x + slot % 3 - 1;
    unsafe { *values.index_unchecked((row * width + column) as usize) }
}

#[inline(always)]
fn reflected_window_value(values: &[f32], width: u32, height: u32, x: u32, y: u32, slot: u32) -> f32 {
    let row = mirror_index((y + slot / 3) as i32 - 1, height);
    let column = mirror_index((x + slot % 3) as i32 - 1, width);
    unsafe { *values.index_unchecked((row * width + column) as usize) }
}

#[inline(always)]
fn pair_reach(mi: f32, ma: f32, value: f32) -> f32 {
    let above = (ma - value).max(0.0);
    let below = (value - mi).max(0.0);
    above.max(below)
}

#[inline(always)]
fn window_rank(values: &[f32], width: u32, x: u32, y: u32, rank: u32, with_centre: bool) -> f32 {
    let mut chosen = 0.0f32;
    let mut found = 0u32;

    for candidate_slot in 0..9u32 {
        let candidate_counts = with_centre || candidate_slot != 4;

        if candidate_counts {
            let candidate = window_value(values, width, x, y, candidate_slot);
            let mut below = 0u32;
            let mut equal = 0u32;

            for other_slot in 0..9u32 {
                let other_counts = with_centre || other_slot != 4;

                if other_counts {
                    let other = window_value(values, width, x, y, other_slot);
                    if other < candidate {
                        below += 1;
                    } else if other == candidate {
                        equal += 1;
                    }
                }
            }

            if found == 0 && below <= rank && rank < below + equal {
                chosen = candidate;
                found = 1;
            }
        }
    }

    chosen
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn repair(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] clip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] reference: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
    #[spirv(push_constant)] push: &PlanePush,
    #[spirv(spec_constant(id = 0, default = 1))] mode: u32,
) {
    if gid.x >= push.width || gid.y >= push.height {
        return;
    }

    let x = gid.x;
    let y = gid.y;
    let index = (y * push.width + x) as usize;
    let value = unsafe { *clip.index_unchecked(index) };

    let result = if x == 0 || y == 0 || x + 1 == push.width || y + 1 == push.height {
        value
    } else if mode == 1 {
        let mut lowest = unsafe { *reference.index_unchecked(index) };
        let mut highest = lowest;

        for row in 0..3u32 {
            for column in 0..3u32 {
                let sample_index = ((y + row - 1) * push.width + x + column - 1) as usize;
                let neighbour = unsafe { *reference.index_unchecked(sample_index) };
                lowest = lowest.min(neighbour);
                highest = highest.max(neighbour);
            }
        }

        value.clamp(lowest, highest)
    } else if mode == 2 {
        let low = window_rank(reference, push.width, x, y, 1, true);
        let high = window_rank(reference, push.width, x, y, 7, true);
        value.clamp(low, high)
    } else if mode == 13 {
        let centre = unsafe { *reference.index_unchecked(index) };
        let third_rank = window_rank(reference, push.width, x, y, 2, false);
        let sixth_rank = window_rank(reference, push.width, x, y, 5, false);
        let low = third_rank.min(centre);
        let high = sixth_rank.max(centre);
        value.clamp(low, high)
    } else {
        let centre = unsafe { *reference.index_unchecked(index) };
        let top_left = window_value(reference, push.width, x, y, 0);
        let top = window_value(reference, push.width, x, y, 1);
        let top_right = window_value(reference, push.width, x, y, 2);
        let left = window_value(reference, push.width, x, y, 3);
        let right = window_value(reference, push.width, x, y, 5);
        let bottom_left = window_value(reference, push.width, x, y, 6);
        let bottom = window_value(reference, push.width, x, y, 7);
        let bottom_right = window_value(reference, push.width, x, y, 8);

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
    };

    unsafe {
        *output.index_unchecked_mut(index) = result;
    }
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn remove_grain(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(push_constant)] push: &PlanePush,
    #[spirv(spec_constant(id = 0, default = 7))] mode: u32,
    #[spirv(spec_constant(id = 1, default = 0))] border: u32,
) {
    if gid.x >= push.width || gid.y >= push.height {
        return;
    }

    let x = gid.x;
    let y = gid.y;
    let index = (y * push.width + x) as usize;
    let centre = unsafe { *input.index_unchecked(index) };
    let at_border = x == 0 || y == 0 || x + 1 == push.width || y + 1 == push.height;

    let result = if at_border && border == 0 {
        centre
    } else {
        let top_left = reflected_window_value(input, push.width, push.height, x, y, 0);
        let top = reflected_window_value(input, push.width, push.height, x, y, 1);
        let top_right = reflected_window_value(input, push.width, push.height, x, y, 2);
        let left = reflected_window_value(input, push.width, push.height, x, y, 3);
        let right = reflected_window_value(input, push.width, push.height, x, y, 5);
        let bottom_left = reflected_window_value(input, push.width, push.height, x, y, 6);
        let bottom = reflected_window_value(input, push.width, push.height, x, y, 7);
        let bottom_right = reflected_window_value(input, push.width, push.height, x, y, 8);

        let mi_one = top_left.min(bottom_right);
        let ma_one = top_left.max(bottom_right);
        let mi_two = top.min(bottom);
        let ma_two = top.max(bottom);
        let mi_three = top_right.min(bottom_left);
        let ma_three = top_right.max(bottom_left);
        let mi_four = left.min(right);
        let ma_four = left.max(right);

        if mode == 22 {
            let average_one = (top_left + bottom_right) / 2.0;
            let average_two = (top + bottom) / 2.0;
            let average_three = (top_right + bottom_left) / 2.0;
            let average_four = (left + right) / 2.0;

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

    unsafe {
        *output.index_unchecked_mut(index) = result;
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
