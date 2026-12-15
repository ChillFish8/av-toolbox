use av_toolbox_shader_common::border::clamp_index;
use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

const DIRECTIONS: u32 = 9;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct SangnomSmoothRowPush {
    pub row_units: u32,
    pub row_stride: u32,
    pub width: u32,
    pub field_height: u32,
    pub offset: u32,
    pub gap: u32,
    pub max: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct SangnomChoosePush {
    pub samples: u32,
    pub row_stride: u32,
    pub width: u32,
    pub height: u32,
    pub offset: u32,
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
#[expect(clippy::too_many_arguments, reason = "SangNom raw cost helper")]
fn raw_cost(
    input: &[f32],
    width: u32,
    offset: u32,
    field_height: u32,
    gap: u32,
    column: u32,
    direction: u32,
    max: f32,
) -> f32 {
    if gap >= 1 && gap < field_height {
        let pair = direction_pair(input, width, offset, gap, column, direction, max);
        (pair.first - pair.second).abs()
    } else {
        0.0
    }
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "SangNom line sum helper")]
fn line_sum(
    input: &[f32],
    smoothed: &[f32],
    width: u32,
    field_height: u32,
    offset: u32,
    gap: u32,
    column: u32,
    direction: u32,
    max: f32,
) -> f32 {
    let own = raw_cost(input, width, offset, field_height, gap, column, direction, max);
    let next_gap = gap + 1;
    let below = raw_cost(
        input,
        width,
        offset,
        field_height,
        next_gap,
        column,
        direction,
        max,
    );

    let above = if gap > 1 {
        let above_index = ((direction * field_height + gap - 1) * width + column) as usize;
        unsafe { *smoothed.index_unchecked(above_index) }
    } else {
        0.0
    };

    above + own + below
}

#[spirv(compute(threads(256)))]
pub fn sangnom_smooth_row_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &SangnomSmoothRowPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] smoothed: &mut [f32],
) {
    let position = linear_id_2d(gid.x, gid.y, push.row_stride);
    if position >= push.row_units || position >= DIRECTIONS * push.width {
        return;
    }

    let direction = position / push.width;
    let column = position % push.width;

    let mut total = 0.0f32;
    let mut tap = 0u32;
    while tap < 7 {
        let tap_column = clamp_index(column as i32 + tap as i32 - 3, push.width);
        total += line_sum(
            input,
            smoothed,
            push.width,
            push.field_height,
            push.offset,
            push.gap,
            tap_column,
            direction,
            push.max,
        );
        tap += 1;
    }

    let scaled = (total * 0.0625).floor();
    let smoothed_index = ((direction * push.field_height + push.gap) * push.width + column) as usize;
    unsafe {
        *smoothed.index_unchecked_mut(smoothed_index) = scaled.min(push.max);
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

#[spirv(compute(threads(256)))]
pub fn sangnom_choose_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &SangnomChoosePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] smoothed: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
) {
    let position = linear_id_2d(gid.x, gid.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let column = position % push.width;
    let row = position / push.width;
    let top_edge = push.offset == 1 && row == 0;
    let bottom_edge = push.offset == 0 && row == push.height - 1;

    let value = if row % 2 == push.offset {
        unsafe { *input.index_unchecked(position as usize) }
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
        *output.index_unchecked_mut(position as usize) = value;
    }
}
