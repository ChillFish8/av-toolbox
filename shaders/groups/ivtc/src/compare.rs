use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::combed::tap;

const SEGMENT: u32 = 1024;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct FieldDifferencesPush {
    pub count: u32,
    pub width: u32,
    pub start_row: u32,
    pub row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct DiffMapPush {
    pub units: u32,
    pub width: u32,
    pub height: u32,
    pub map_start: u32,
    pub shift: u32,
    pub row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct FieldSumsPush {
    pub units: u32,
    pub width: u32,
    pub field: u32,
    pub exclude_from: u32,
    pub exclude_to: u32,
    pub start_x: u32,
    pub shift: u32,
    pub segments: u32,
    pub row_stride: u32,
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn field_differences(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &FieldDifferencesPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] first: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] second: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] differences: &mut [u32],
) {
    let position = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if position >= push.count {
        return;
    }

    let x = position % push.width;
    let row = position / push.width;
    let source_row = push.start_row + 2 * row;
    let first_value = tap(first, push.width, x, source_row);
    let second_value = tap(second, push.width, x, source_row);
    let difference = first_value.abs_diff(second_value);

    unsafe {
        *differences.index_unchecked_mut(position as usize) = difference;
    }
}

#[inline(always)]
fn difference_at(differences: &[u32], width: u32, column: u32, row: u32) -> u32 {
    unsafe { *differences.index_unchecked((row * width + column) as usize) }
}

#[inline(always)]
fn wide_value(differences: &[u32], width: u32, height: u32, row: u32, x: u32, high: u32) -> u32 {
    let mut upper = false;
    let mut lower = false;
    let mut count = 0u32;
    let mut column = x - 1;
    while column < x + 2 && count < 6 {
        if difference_at(differences, width, column, row - 1) > high {
            count += 1;
            upper = true;
        }

        if difference_at(differences, width, column, row) > high {
            count += 1;
        }

        if difference_at(differences, width, column, row + 1) > high {
            count += 1;
            lower = true;
        }

        column += 1;
    }

    let mut added = 0u32;
    if count > 3 {
        if upper && lower {
            added = 2;
        } else {
            let y = 2 * row;
            let mut upper_two = false;
            let mut lower_two = false;
            #[expect(
                clippy::implicit_saturating_sub,
                reason = "rust-gpu does not implement u32::saturating_sub"
            )]
            let first_column = if x > 4 { x - 4 } else { 0 };
            let end_column = (x + 5).min(width);

            let mut scan = first_column;
            while scan < end_column {
                if y != 2 && difference_at(differences, width, scan, row - 2) > high {
                    upper_two = true;
                }

                if difference_at(differences, width, scan, row - 1) > high {
                    upper = true;
                }

                if difference_at(differences, width, scan, row + 1) > high {
                    lower = true;
                }

                if y != height - 4 && difference_at(differences, width, scan, row + 2) > high {
                    lower_two = true;
                }

                scan += 1;
            }

            if (upper && (lower || upper_two)) || (lower && (upper || lower_two)) {
                added = 2;
            } else if count > 5 {
                added = 4;
            }
        }
    }

    added
}

#[inline(always)]
fn map_value(differences: &[u32], width: u32, height: u32, row: u32, x: u32, shift: u32) -> u32 {
    let low = 3u32 << shift;
    let high = 19u32 << shift;
    let difference = difference_at(differences, width, x, row);
    let mut value = 0u32;

    if difference > low {
        let mut count = 0u32;
        let mut column = x - 1;
        while column < x + 2 && count < 2 {
            if difference_at(differences, width, column, row - 1) > low {
                count += 1;
            }

            if difference_at(differences, width, column, row) > low {
                count += 1;
            }

            if difference_at(differences, width, column, row + 1) > low {
                count += 1;
            }

            column += 1;
        }

        if count > 1 {
            value += 1;
            if difference > high {
                value += wide_value(differences, width, height, row, x, high);
            }
        }
    }

    value
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn diff_map(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &DiffMapPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] differences: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] map: &mut [u32],
) {
    let position = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if position >= push.units {
        return;
    }

    let x = position % push.width;
    let row = position / push.width + 1;
    if x == 0 || x == push.width - 1 {
        return;
    }

    let map_row = push.map_start + 2 * (row - 1);
    let value = map_value(differences, push.width, push.height, row, x, push.shift);

    unsafe {
        *map.index_unchecked_mut((map_row * push.width + x) as usize) = value;
    }
}

#[inline(always)]
fn match_difference(frame: &[f32], width: u32, x: u32, matched_row: u32, centre: i32) -> u32 {
    let upper = tap(frame, width, x, matched_row);
    let lower = tap(frame, width, x, matched_row + 2);
    let woven = 3 * (upper + lower);

    woven.abs_diff(centre)
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn field_sums(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &FieldSumsPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] first: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] second: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] current: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] map: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] sums: &mut [u32],
) {
    let unit = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if unit >= push.units {
        return;
    }

    let pair = unit / push.segments;
    let segment = unit % push.segments;
    let y = 2 + 2 * pair;
    let other_row = if push.field == 1 { 1u32 } else { 2u32 };

    let matched_row = other_row + 2 * pair;
    let kept_row = 3 - push.field + 2 * pair;
    let combing_threshold = 23u32 << push.shift;
    let motion_threshold = 42u32 << push.shift;

    let mut first_combing = 0u32;
    let mut first_motion = 0u32;
    let mut first_isolated = 0u32;
    let mut second_combing = 0u32;
    let mut second_motion = 0u32;
    let mut second_isolated = 0u32;

    let used = push.exclude_from == push.exclude_to || y < push.exclude_from || y > push.exclude_to;
    if used {
        let start = (segment * SEGMENT).max(push.start_x);
        let end = (segment * SEGMENT + SEGMENT).min(push.width - push.start_x);
        let mut x = start;
        while x < end {
            let upper_map = unsafe { *map.index_unchecked((matched_row * push.width + x) as usize) };
            let lower_map = unsafe { *map.index_unchecked(((matched_row + 2) * push.width + x) as usize) };
            if upper_map > 0 || lower_map > 0 {
                let above = tap(current, push.width, x, kept_row - 2);
                let kept = tap(current, push.width, x, kept_row) << 2;
                let below = tap(current, push.width, x, kept_row + 2);
                let centre = above + kept + below;
                let flags = upper_map | lower_map;
                let combed = (flags & 1) != 0;
                let moving = (flags & 2) != 0;
                let isolated = (flags & 4) != 0;

                let first_diff = match_difference(first, push.width, x, matched_row, centre);
                if first_diff > combing_threshold && combed {
                    first_combing += first_diff;
                }

                if first_diff > motion_threshold {
                    if moving {
                        first_motion += first_diff;
                    }

                    if isolated {
                        first_isolated += first_diff;
                    }
                }

                let second_diff = match_difference(second, push.width, x, matched_row, centre);
                if second_diff > combing_threshold && combed {
                    second_combing += second_diff;
                }

                if second_diff > motion_threshold {
                    if moving {
                        second_motion += second_diff;
                    }

                    if isolated {
                        second_isolated += second_diff;
                    }
                }
            }
            x += 1;
        }
    }

    let base = (unit * 6) as usize;
    unsafe {
        *sums.index_unchecked_mut(base) = first_combing;
        *sums.index_unchecked_mut(base + 1) = first_motion;
        *sums.index_unchecked_mut(base + 2) = first_isolated;
        *sums.index_unchecked_mut(base + 3) = second_combing;
        *sums.index_unchecked_mut(base + 4) = second_motion;
        *sums.index_unchecked_mut(base + 5) = second_isolated;
    }
}
