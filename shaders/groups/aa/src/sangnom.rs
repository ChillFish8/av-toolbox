use av_toolbox_shader_common::border::clamp_index;
use av_toolbox_shader_common::subgroup::subgroup_shuffle_xor_f32;
use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::UVec3;
use spirv_std::spirv;

const STRIP_THREADS: u32 = 256;
const STRIP_ROWS: u32 = 24;
const HALO: u32 = 3 * STRIP_ROWS;
const TILE_W: u32 = STRIP_THREADS - 2 * HALO;
const ROW_EXTRA: u32 = 6;
const ROW_SHARED_LEN: usize = (STRIP_THREADS + ROW_EXTRA) as usize;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct SangnomSmoothStripPush {
    pub width: u32,
    pub field_height: u32,
    pub offset: u32,
    pub gap_start: u32,
    pub strip_rows: u32,
    pub max: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct SangnomSmoothStripBothPush {
    pub width: u32,
    pub field_height: u32,
    pub gap_start: u32,
    pub strip_rows: u32,
    pub max: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct SangnomChoosePush {
    pub width: u32,
    pub height: u32,
    pub offset: u32,
    pub aaf: f32,
    pub max: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct SangnomChooseBothPush {
    pub width: u32,
    pub height: u32,
    pub aaf: f32,
    pub max: f32,
}

#[derive(Copy, Clone)]
struct DirectionPair {
    first: f32,
    second: f32,
}

#[inline(always)]
fn kept_sample(input: &[f32], width: u32, offset: u32, line: u32, column: u32, shift: i32) -> f32 {
    let clamped = clamp_index(column as i32 + shift, width);
    let row = offset + 2 * line;
    let index = (row * width + clamped) as usize;
    unsafe { *input.index_unchecked(index) }
}

#[inline(always)]
fn predict(first: f32, second: f32, third: f32, max: f32) -> f32 {
    let sum = 4.0 * first + 5.0 * second - third;
    if sum >= 0.0 {
        let shifted = (sum * 0.125).floor();
        shifted.min(max)
    } else {
        max
    }
}

#[inline(always)]
fn average(first: f32, second: f32) -> f32 {
    let total = first + second + 1.0;
    (total * 0.5).floor()
}

#[inline(always)]
fn direction_pair(
    input: &[f32],
    width: u32,
    offset: u32,
    gap: u32,
    column: u32,
    direction: u32,
    max: f32,
) -> DirectionPair {
    let upper = gap - 1;

    let reach = if direction < 3 {
        direction as i32 - 3
    } else if direction > 5 {
        direction as i32 - 5
    } else {
        0
    };

    let mut first = kept_sample(input, width, offset, upper, column, reach);
    let mut second = kept_sample(input, width, offset, gap, column, -reach);

    if direction == 3 || direction == 5 {
        let upper_left = kept_sample(input, width, offset, upper, column, -1);
        let upper_right = kept_sample(input, width, offset, upper, column, 1);
        let lower_left = kept_sample(input, width, offset, gap, column, -1);
        let lower_right = kept_sample(input, width, offset, gap, column, 1);
        let upper_centre = first;
        let lower_centre = second;

        if direction == 3 {
            first = predict(upper_left, upper_centre, upper_right, max);
            second = predict(lower_right, lower_centre, lower_left, max);
        } else {
            first = predict(upper_right, upper_centre, upper_left, max);
            second = predict(lower_left, lower_centre, lower_right, max);
        }
    }

    DirectionPair { first, second }
}

#[inline(always)]
fn load_kept_row(
    input: &[f32],
    width: u32,
    offset: u32,
    line: u32,
    base_col: i32,
    lane: u32,
    shared: &mut [f32; ROW_SHARED_LEN],
) {
    let row_start = (offset + 2 * line) * width;
    let col0 = clamp_index(base_col + lane as i32, width);
    let sample0 = unsafe { *input.index_unchecked((row_start + col0) as usize) };
    unsafe {
        *shared.index_unchecked_mut(lane as usize) = sample0;
    }

    if lane < ROW_EXTRA {
        let extra_index = STRIP_THREADS + lane;
        let col1 = clamp_index(base_col + extra_index as i32, width);
        let sample1 = unsafe { *input.index_unchecked((row_start + col1) as usize) };
        unsafe {
            *shared.index_unchecked_mut(extra_index as usize) = sample1;
        }
    }
}

#[inline(always)]
fn raw_cost_from_lds(
    upper: &[f32; ROW_SHARED_LEN],
    lower: &[f32; ROW_SHARED_LEN],
    lane: u32,
    direction: u32,
    max: f32,
) -> f32 {
    let center = lane as i32 + 3;
    let reach = if direction < 3 {
        direction as i32 - 3
    } else if direction > 5 {
        direction as i32 - 5
    } else {
        0
    };

    let mut first = unsafe { *upper.index_unchecked((center + reach) as usize) };
    let mut second = unsafe { *lower.index_unchecked((center - reach) as usize) };

    if direction == 3 || direction == 5 {
        let upper_left = unsafe { *upper.index_unchecked((center - 1) as usize) };
        let upper_right = unsafe { *upper.index_unchecked((center + 1) as usize) };
        let lower_left = unsafe { *lower.index_unchecked((center - 1) as usize) };
        let lower_right = unsafe { *lower.index_unchecked((center + 1) as usize) };
        let upper_centre = first;
        let lower_centre = second;

        if direction == 3 {
            first = predict(upper_left, upper_centre, upper_right, max);
            second = predict(lower_right, lower_centre, lower_left, max);
        } else {
            first = predict(upper_right, upper_centre, upper_left, max);
            second = predict(lower_left, lower_centre, lower_right, max);
        }
    }

    (first - second).abs()
}

#[inline(always)]
fn box_smooth_7(
    shared_line: &[f32; STRIP_THREADS as usize],
    lane: u32,
    min_lid: i32,
    max_lid: i32,
    max: f32,
) -> f32 {
    let base = lane as i32;
    let t0 = unsafe { *shared_line.index_unchecked((base - 3).clamp(min_lid, max_lid) as usize) };
    let t1 = unsafe { *shared_line.index_unchecked((base - 2).clamp(min_lid, max_lid) as usize) };
    let t2 = unsafe { *shared_line.index_unchecked((base - 1).clamp(min_lid, max_lid) as usize) };
    let t3 = unsafe { *shared_line.index_unchecked(base.clamp(min_lid, max_lid) as usize) };
    let t4 = unsafe { *shared_line.index_unchecked((base + 1).clamp(min_lid, max_lid) as usize) };
    let t5 = unsafe { *shared_line.index_unchecked((base + 2).clamp(min_lid, max_lid) as usize) };
    let t6 = unsafe { *shared_line.index_unchecked((base + 3).clamp(min_lid, max_lid) as usize) };
    let total = (((((t0 + t1) + t2) + t3) + t4) + t5) + t6;

    (total * 0.0625).floor().min(max)
}

#[spirv(compute(threads(256, 1, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup scratch and buffers"
)]
pub fn sangnom_smooth_strip_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &SangnomSmoothStripPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] smoothed: &mut [f32],
    #[spirv(workgroup)] shared_line: &mut [f32; STRIP_THREADS as usize],
    #[spirv(workgroup)] shared_a: &mut [f32; ROW_SHARED_LEN],
    #[spirv(workgroup)] shared_b: &mut [f32; ROW_SHARED_LEN],
) {
    let lane = lid.x;
    let direction = wg_id.y;
    let tile_start = (wg_id.x * TILE_W) as i32;
    let origin = tile_start - HALO as i32;
    let vcol = origin + lane as i32;
    let min_lid = (-origin).max(0);
    let max_lid = ((push.width as i32 - 1) - origin).min(STRIP_THREADS as i32 - 1);
    let clamped_col = clamp_index(vcol, push.width);
    let base_col = origin - 3;

    let dir_base = direction * push.field_height;

    load_kept_row(
        input,
        push.width,
        push.offset,
        push.gap_start - 1,
        base_col,
        lane,
        shared_a,
    );
    load_kept_row(
        input,
        push.width,
        push.offset,
        push.gap_start,
        base_col,
        lane,
        shared_b,
    );
    workgroup_memory_barrier_with_group_sync();

    let mut raw_cur = raw_cost_from_lds(shared_a, shared_b, lane, direction, push.max);
    let mut prev_smoothed = if push.gap_start > 1 {
        let prev_index = ((dir_base + push.gap_start - 1) * push.width + clamped_col) as usize;
        unsafe { *smoothed.index_unchecked(prev_index) }
    } else {
        0.0
    };

    workgroup_memory_barrier_with_group_sync();

    let can_write = (HALO..HALO + TILE_W).contains(&lane) && vcol >= 0 && vcol < push.width as i32;

    let mut step = 0u32;
    while step < push.strip_rows {
        let gap = push.gap_start + step;
        let has_next = gap + 1 < push.field_height;
        let even_step = (step & 1) == 0;

        if has_next {
            if even_step {
                load_kept_row(input, push.width, push.offset, gap + 1, base_col, lane, shared_a);
            } else {
                load_kept_row(input, push.width, push.offset, gap + 1, base_col, lane, shared_b);
            }
        }
        workgroup_memory_barrier_with_group_sync();

        let raw_next = if has_next {
            if even_step {
                raw_cost_from_lds(shared_b, shared_a, lane, direction, push.max)
            } else {
                raw_cost_from_lds(shared_a, shared_b, lane, direction, push.max)
            }
        } else {
            0.0
        };

        unsafe {
            *shared_line.index_unchecked_mut(lane as usize) = prev_smoothed + raw_cur + raw_next;
        }
        workgroup_memory_barrier_with_group_sync();

        let cur_smoothed = box_smooth_7(shared_line, lane, min_lid, max_lid, push.max);
        if can_write {
            let out_index = ((dir_base + gap) * push.width + vcol as u32) as usize;
            unsafe {
                *smoothed.index_unchecked_mut(out_index) = cur_smoothed;
            }
        }

        prev_smoothed = cur_smoothed;
        raw_cur = raw_next;
        step += 1;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup scratch and paired field buffers"
)]
pub fn sangnom_smooth_strip_both_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &SangnomSmoothStripBothPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] smoothed_even: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] smoothed_odd: &mut [f32],
    #[spirv(workgroup)] shared_line: &mut [f32; STRIP_THREADS as usize],
    #[spirv(workgroup)] shared_a: &mut [f32; ROW_SHARED_LEN],
    #[spirv(workgroup)] shared_b: &mut [f32; ROW_SHARED_LEN],
) {
    let lane = lid.x;
    let direction = wg_id.y;
    let offset = wg_id.z;
    let tile_start = (wg_id.x * TILE_W) as i32;
    let origin = tile_start - HALO as i32;
    let vcol = origin + lane as i32;
    let min_lid = (-origin).max(0);
    let max_lid = ((push.width as i32 - 1) - origin).min(STRIP_THREADS as i32 - 1);
    let clamped_col = clamp_index(vcol, push.width);
    let base_col = origin - 3;

    let dir_base = direction * push.field_height;

    load_kept_row(
        input,
        push.width,
        offset,
        push.gap_start - 1,
        base_col,
        lane,
        shared_a,
    );
    load_kept_row(
        input,
        push.width,
        offset,
        push.gap_start,
        base_col,
        lane,
        shared_b,
    );
    workgroup_memory_barrier_with_group_sync();

    let mut raw_cur = raw_cost_from_lds(shared_a, shared_b, lane, direction, push.max);
    let mut prev_smoothed = if push.gap_start > 1 {
        let prev_index = ((dir_base + push.gap_start - 1) * push.width + clamped_col) as usize;
        if offset == 0 {
            unsafe { *smoothed_even.index_unchecked(prev_index) }
        } else {
            unsafe { *smoothed_odd.index_unchecked(prev_index) }
        }
    } else {
        0.0
    };

    workgroup_memory_barrier_with_group_sync();

    let can_write = (HALO..HALO + TILE_W).contains(&lane) && vcol >= 0 && vcol < push.width as i32;

    let mut step = 0u32;
    while step < push.strip_rows {
        let gap = push.gap_start + step;
        let has_next = gap + 1 < push.field_height;
        let even_step = (step & 1) == 0;

        if has_next {
            if even_step {
                load_kept_row(input, push.width, offset, gap + 1, base_col, lane, shared_a);
            } else {
                load_kept_row(input, push.width, offset, gap + 1, base_col, lane, shared_b);
            }
        }
        workgroup_memory_barrier_with_group_sync();

        let raw_next = if has_next {
            if even_step {
                raw_cost_from_lds(shared_b, shared_a, lane, direction, push.max)
            } else {
                raw_cost_from_lds(shared_a, shared_b, lane, direction, push.max)
            }
        } else {
            0.0
        };

        unsafe {
            *shared_line.index_unchecked_mut(lane as usize) = prev_smoothed + raw_cur + raw_next;
        }
        workgroup_memory_barrier_with_group_sync();

        let cur_smoothed = box_smooth_7(shared_line, lane, min_lid, max_lid, push.max);
        if can_write {
            let out_index = ((dir_base + gap) * push.width + vcol as u32) as usize;
            if offset == 0 {
                unsafe {
                    *smoothed_even.index_unchecked_mut(out_index) = cur_smoothed;
                }
            } else {
                unsafe {
                    *smoothed_odd.index_unchecked_mut(out_index) = cur_smoothed;
                }
            }
        }

        prev_smoothed = cur_smoothed;
        raw_cur = raw_next;
        step += 1;
    }
}

#[inline(always)]
fn choose_direction(smoothed: &[f32], index: u32, samples: u32, aaf: f32) -> u32 {
    let cost_0 = unsafe { *smoothed.index_unchecked(index as usize) };
    let cost_1 = unsafe { *smoothed.index_unchecked((samples + index) as usize) };
    let cost_2 = unsafe { *smoothed.index_unchecked((2 * samples + index) as usize) };
    let cost_3 = unsafe { *smoothed.index_unchecked((3 * samples + index) as usize) };
    let cost_4 = unsafe { *smoothed.index_unchecked((4 * samples + index) as usize) };
    let cost_5 = unsafe { *smoothed.index_unchecked((5 * samples + index) as usize) };
    let cost_6 = unsafe { *smoothed.index_unchecked((6 * samples + index) as usize) };
    let cost_7 = unsafe { *smoothed.index_unchecked((7 * samples + index) as usize) };
    let cost_8 = unsafe { *smoothed.index_unchecked((8 * samples + index) as usize) };

    let mut lowest = cost_0.min(cost_1);
    lowest = lowest.min(cost_2);
    lowest = lowest.min(cost_3);
    lowest = lowest.min(cost_4);
    lowest = lowest.min(cost_5);
    lowest = lowest.min(cost_6);
    lowest = lowest.min(cost_7);
    lowest = lowest.min(cost_8);

    if cost_4 == lowest || lowest > aaf {
        4
    } else if cost_5 == lowest {
        5
    } else if cost_3 == lowest {
        3
    } else if cost_6 == lowest {
        6
    } else if cost_2 == lowest {
        2
    } else if cost_7 == lowest {
        7
    } else if cost_1 == lowest {
        1
    } else if cost_8 == lowest {
        8
    } else {
        0
    }
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn sangnom_choose_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &SangnomChoosePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] smoothed: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
) {
    let column = gid.x;
    let row = gid.y;
    if column >= push.width || row >= push.height {
        return;
    }

    let position = (row * push.width + column) as usize;
    let top_edge = push.offset == 1 && row == 0;
    let bottom_edge = push.offset == 0 && row == push.height - 1;

    let value = if row % 2 == push.offset {
        unsafe { *input.index_unchecked(position) }
    } else if top_edge {
        unsafe { *input.index_unchecked((push.width + column) as usize) }
    } else if bottom_edge {
        unsafe { *input.index_unchecked(((push.height - 2) * push.width + column) as usize) }
    } else {
        let gap = (row + 1 - push.offset) / 2;
        let samples = push.width * (push.height / 2);
        let index = gap * push.width + column;
        let direction = choose_direction(smoothed, index, samples, push.aaf);
        let pair = direction_pair(input, push.width, push.offset, gap, column, direction, push.max);

        average(pair.first, pair.second)
    };

    unsafe {
        *output.index_unchecked_mut(position) = value;
    }
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn sangnom_choose_both_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &SangnomChooseBothPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] smoothed_even: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] smoothed_odd: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] even_output: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] odd_output: &mut [f32],
) {
    let column = gid.x;
    let row = gid.y;
    let offset = gid.z;
    if column >= push.width || row >= push.height {
        return;
    }

    let position = (row * push.width + column) as usize;
    let top_edge = offset == 1 && row == 0;
    let bottom_edge = offset == 0 && row == push.height - 1;

    let value = if row % 2 == offset {
        unsafe { *input.index_unchecked(position) }
    } else if top_edge {
        unsafe { *input.index_unchecked((push.width + column) as usize) }
    } else if bottom_edge {
        unsafe { *input.index_unchecked(((push.height - 2) * push.width + column) as usize) }
    } else {
        let gap = (row + 1 - offset) / 2;
        let samples = push.width * (push.height / 2);
        let index = gap * push.width + column;
        let direction = if offset == 0 {
            choose_direction(smoothed_even, index, samples, push.aaf)
        } else {
            choose_direction(smoothed_odd, index, samples, push.aaf)
        };
        let pair = direction_pair(input, push.width, offset, gap, column, direction, push.max);

        average(pair.first, pair.second)
    };

    if offset == 0 {
        unsafe {
            *even_output.index_unchecked_mut(position) = value;
        }
    } else {
        unsafe {
            *odd_output.index_unchecked_mut(position) = value;
        }
    }
}

#[inline(always)]
fn read_packed_u8(smoothed: &[u32], row_start: u32, col: u32) -> f32 {
    let word = unsafe { *smoothed.index_unchecked((row_start + (col >> 2)) as usize) };
    ((word >> ((col & 3) * 8)) & 0xff) as f32
}

#[inline(always)]
fn choose_direction_u8(smoothed: &[u32], word_index: u32, shift: u32, samples: u32, aaf: f32) -> u32 {
    let cost_0 = ((unsafe { *smoothed.index_unchecked(word_index as usize) } >> shift) & 0xff) as f32;
    let cost_1 =
        ((unsafe { *smoothed.index_unchecked((samples + word_index) as usize) } >> shift) & 0xff) as f32;
    let cost_2 =
        ((unsafe { *smoothed.index_unchecked((2 * samples + word_index) as usize) } >> shift) & 0xff) as f32;
    let cost_3 =
        ((unsafe { *smoothed.index_unchecked((3 * samples + word_index) as usize) } >> shift) & 0xff) as f32;
    let cost_4 =
        ((unsafe { *smoothed.index_unchecked((4 * samples + word_index) as usize) } >> shift) & 0xff) as f32;
    let cost_5 =
        ((unsafe { *smoothed.index_unchecked((5 * samples + word_index) as usize) } >> shift) & 0xff) as f32;
    let cost_6 =
        ((unsafe { *smoothed.index_unchecked((6 * samples + word_index) as usize) } >> shift) & 0xff) as f32;
    let cost_7 =
        ((unsafe { *smoothed.index_unchecked((7 * samples + word_index) as usize) } >> shift) & 0xff) as f32;
    let cost_8 =
        ((unsafe { *smoothed.index_unchecked((8 * samples + word_index) as usize) } >> shift) & 0xff) as f32;

    let mut lowest = cost_0.min(cost_1);
    lowest = lowest.min(cost_2);
    lowest = lowest.min(cost_3);
    lowest = lowest.min(cost_4);
    lowest = lowest.min(cost_5);
    lowest = lowest.min(cost_6);
    lowest = lowest.min(cost_7);
    lowest = lowest.min(cost_8);

    if cost_4 == lowest || lowest > aaf {
        4
    } else if cost_5 == lowest {
        5
    } else if cost_3 == lowest {
        3
    } else if cost_6 == lowest {
        6
    } else if cost_2 == lowest {
        2
    } else if cost_7 == lowest {
        7
    } else if cost_1 == lowest {
        1
    } else if cost_8 == lowest {
        8
    } else {
        0
    }
}

#[spirv(compute(threads(256, 1, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup scratch and buffers"
)]
pub fn sangnom_smooth_strip_u8_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &SangnomSmoothStripPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] smoothed: &mut [u32],
    #[spirv(workgroup)] shared_line: &mut [f32; STRIP_THREADS as usize],
    #[spirv(workgroup)] shared_a: &mut [f32; ROW_SHARED_LEN],
    #[spirv(workgroup)] shared_b: &mut [f32; ROW_SHARED_LEN],
) {
    let lane = lid.x;
    let direction = wg_id.y;
    let tile_start = (wg_id.x * TILE_W) as i32;
    let origin = tile_start - HALO as i32;
    let vcol = origin + lane as i32;
    let min_lid = (-origin).max(0);
    let max_lid = ((push.width as i32 - 1) - origin).min(STRIP_THREADS as i32 - 1);
    let clamped_col = clamp_index(vcol, push.width);
    let base_col = origin - 3;
    let quarter_width = (push.width + 3) >> 2;
    let dir_base = direction * push.field_height;

    load_kept_row(
        input,
        push.width,
        push.offset,
        push.gap_start - 1,
        base_col,
        lane,
        shared_a,
    );
    load_kept_row(
        input,
        push.width,
        push.offset,
        push.gap_start,
        base_col,
        lane,
        shared_b,
    );
    workgroup_memory_barrier_with_group_sync();

    let mut raw_cur = raw_cost_from_lds(shared_a, shared_b, lane, direction, push.max);
    let mut prev_smoothed = if push.gap_start > 1 {
        let prev_row_start = (dir_base + push.gap_start - 1) * quarter_width;
        read_packed_u8(smoothed, prev_row_start, clamped_col)
    } else {
        0.0
    };

    workgroup_memory_barrier_with_group_sync();

    let can_write_word =
        (HALO..HALO + TILE_W).contains(&lane) && (lane & 3) == 0 && vcol >= 0 && (vcol as u32) < push.width;

    let mut step = 0u32;
    while step < push.strip_rows {
        let gap = push.gap_start + step;
        let has_next = gap + 1 < push.field_height;
        let even_step = (step & 1) == 0;

        if has_next {
            if even_step {
                load_kept_row(input, push.width, push.offset, gap + 1, base_col, lane, shared_a);
            } else {
                load_kept_row(input, push.width, push.offset, gap + 1, base_col, lane, shared_b);
            }
        }
        workgroup_memory_barrier_with_group_sync();

        let raw_next = if has_next {
            if even_step {
                raw_cost_from_lds(shared_b, shared_a, lane, direction, push.max)
            } else {
                raw_cost_from_lds(shared_a, shared_b, lane, direction, push.max)
            }
        } else {
            0.0
        };

        unsafe {
            *shared_line.index_unchecked_mut(lane as usize) = prev_smoothed + raw_cur + raw_next;
        }
        workgroup_memory_barrier_with_group_sync();

        let cur_smoothed = box_smooth_7(shared_line, lane, min_lid, max_lid, push.max);
        let s1 = subgroup_shuffle_xor_f32(cur_smoothed, 1);
        let s2 = subgroup_shuffle_xor_f32(cur_smoothed, 2);
        let s3 = subgroup_shuffle_xor_f32(cur_smoothed, 3);
        if can_write_word {
            let packed = (cur_smoothed as u32 & 0xff)
                | ((s1 as u32 & 0xff) << 8)
                | ((s2 as u32 & 0xff) << 16)
                | ((s3 as u32 & 0xff) << 24);
            let out_index = ((dir_base + gap) * quarter_width + (vcol as u32 >> 2)) as usize;
            unsafe {
                *smoothed.index_unchecked_mut(out_index) = packed;
            }
        }

        prev_smoothed = cur_smoothed;
        raw_cur = raw_next;
        step += 1;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup scratch and paired field buffers"
)]
pub fn sangnom_smooth_strip_both_u8_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &SangnomSmoothStripBothPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] smoothed_even: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] smoothed_odd: &mut [u32],
    #[spirv(workgroup)] shared_line: &mut [f32; STRIP_THREADS as usize],
    #[spirv(workgroup)] shared_a: &mut [f32; ROW_SHARED_LEN],
    #[spirv(workgroup)] shared_b: &mut [f32; ROW_SHARED_LEN],
) {
    let lane = lid.x;
    let direction = wg_id.y;
    let offset = wg_id.z;
    let tile_start = (wg_id.x * TILE_W) as i32;
    let origin = tile_start - HALO as i32;
    let vcol = origin + lane as i32;
    let min_lid = (-origin).max(0);
    let max_lid = ((push.width as i32 - 1) - origin).min(STRIP_THREADS as i32 - 1);
    let clamped_col = clamp_index(vcol, push.width);
    let base_col = origin - 3;
    let quarter_width = (push.width + 3) >> 2;
    let dir_base = direction * push.field_height;

    load_kept_row(
        input,
        push.width,
        offset,
        push.gap_start - 1,
        base_col,
        lane,
        shared_a,
    );
    load_kept_row(
        input,
        push.width,
        offset,
        push.gap_start,
        base_col,
        lane,
        shared_b,
    );
    workgroup_memory_barrier_with_group_sync();

    let mut raw_cur = raw_cost_from_lds(shared_a, shared_b, lane, direction, push.max);
    let mut prev_smoothed = if push.gap_start > 1 {
        let prev_row_start = (dir_base + push.gap_start - 1) * quarter_width;
        if offset == 0 {
            read_packed_u8(smoothed_even, prev_row_start, clamped_col)
        } else {
            read_packed_u8(smoothed_odd, prev_row_start, clamped_col)
        }
    } else {
        0.0
    };

    workgroup_memory_barrier_with_group_sync();

    let can_write_word =
        (HALO..HALO + TILE_W).contains(&lane) && (lane & 3) == 0 && vcol >= 0 && (vcol as u32) < push.width;

    let mut step = 0u32;
    while step < push.strip_rows {
        let gap = push.gap_start + step;
        let has_next = gap + 1 < push.field_height;
        let even_step = (step & 1) == 0;

        if has_next {
            if even_step {
                load_kept_row(input, push.width, offset, gap + 1, base_col, lane, shared_a);
            } else {
                load_kept_row(input, push.width, offset, gap + 1, base_col, lane, shared_b);
            }
        }
        workgroup_memory_barrier_with_group_sync();

        let raw_next = if has_next {
            if even_step {
                raw_cost_from_lds(shared_b, shared_a, lane, direction, push.max)
            } else {
                raw_cost_from_lds(shared_a, shared_b, lane, direction, push.max)
            }
        } else {
            0.0
        };

        unsafe {
            *shared_line.index_unchecked_mut(lane as usize) = prev_smoothed + raw_cur + raw_next;
        }
        workgroup_memory_barrier_with_group_sync();

        let cur_smoothed = box_smooth_7(shared_line, lane, min_lid, max_lid, push.max);
        let s1 = subgroup_shuffle_xor_f32(cur_smoothed, 1);
        let s2 = subgroup_shuffle_xor_f32(cur_smoothed, 2);
        let s3 = subgroup_shuffle_xor_f32(cur_smoothed, 3);
        if can_write_word {
            let packed = (cur_smoothed as u32 & 0xff)
                | ((s1 as u32 & 0xff) << 8)
                | ((s2 as u32 & 0xff) << 16)
                | ((s3 as u32 & 0xff) << 24);
            let out_index = ((dir_base + gap) * quarter_width + (vcol as u32 >> 2)) as usize;
            if offset == 0 {
                unsafe { *smoothed_even.index_unchecked_mut(out_index) = packed };
            } else {
                unsafe { *smoothed_odd.index_unchecked_mut(out_index) = packed };
            }
        }

        prev_smoothed = cur_smoothed;
        raw_cur = raw_next;
        step += 1;
    }
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn sangnom_choose_u8_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &SangnomChoosePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] smoothed: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
) {
    let column = gid.x;
    let row = gid.y;
    if column >= push.width || row >= push.height {
        return;
    }

    let position = (row * push.width + column) as usize;
    let top_edge = push.offset == 1 && row == 0;
    let bottom_edge = push.offset == 0 && row == push.height - 1;

    let value = if row % 2 == push.offset {
        unsafe { *input.index_unchecked(position) }
    } else if top_edge {
        unsafe { *input.index_unchecked((push.width + column) as usize) }
    } else if bottom_edge {
        unsafe { *input.index_unchecked(((push.height - 2) * push.width + column) as usize) }
    } else {
        let gap = (row + 1 - push.offset) / 2;
        let quarter_width = (push.width + 3) >> 2;
        let samples = quarter_width * (push.height / 2);
        let word_index = gap * quarter_width + (column >> 2);
        let shift = (column & 3) * 8;
        let direction = choose_direction_u8(smoothed, word_index, shift, samples, push.aaf);
        let pair = direction_pair(input, push.width, push.offset, gap, column, direction, push.max);

        average(pair.first, pair.second)
    };

    unsafe {
        *output.index_unchecked_mut(position) = value;
    }
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn sangnom_choose_both_u8_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &SangnomChooseBothPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] smoothed_even: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] smoothed_odd: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] even_output: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] odd_output: &mut [f32],
) {
    let column = gid.x;
    let row = gid.y;
    let offset = gid.z;
    if column >= push.width || row >= push.height {
        return;
    }

    let position = (row * push.width + column) as usize;
    let top_edge = offset == 1 && row == 0;
    let bottom_edge = offset == 0 && row == push.height - 1;

    let value = if row % 2 == offset {
        unsafe { *input.index_unchecked(position) }
    } else if top_edge {
        unsafe { *input.index_unchecked((push.width + column) as usize) }
    } else if bottom_edge {
        unsafe { *input.index_unchecked(((push.height - 2) * push.width + column) as usize) }
    } else {
        let gap = (row + 1 - offset) / 2;
        let quarter_width = (push.width + 3) >> 2;
        let samples = quarter_width * (push.height / 2);
        let word_index = gap * quarter_width + (column >> 2);
        let shift = (column & 3) * 8;
        let direction = if offset == 0 {
            choose_direction_u8(smoothed_even, word_index, shift, samples, push.aaf)
        } else {
            choose_direction_u8(smoothed_odd, word_index, shift, samples, push.aaf)
        };
        let pair = direction_pair(input, push.width, offset, gap, column, direction, push.max);

        average(pair.first, pair.second)
    };

    if offset == 0 {
        unsafe {
            *even_output.index_unchecked_mut(position) = value;
        }
    } else {
        unsafe {
            *odd_output.index_unchecked_mut(position) = value;
        }
    }
}
