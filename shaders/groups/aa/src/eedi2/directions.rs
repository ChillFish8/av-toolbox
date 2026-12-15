use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::votes::{
    MapScale,
    consensus,
    expand_vote,
    filter_vote,
    gather_block,
    push_present,
    ranked,
    round_average,
};
use super::{field_sample, is_interior};

const TWO_ABOVE: u32 = 0;
const ABOVE: u32 = 1;
const OWN: u32 = 2;
const BELOW: u32 = 3;
const TWO_BELOW: u32 = 4;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct RawDirectionsPush {
    pub samples: u32,
    pub row_stride: u32,
    pub width: u32,
    pub rows: u32,
    pub offset: u32,
    pub maxd: u32,
    pub nt13: f32,
    pub nt19: f32,
    pub peak: f32,
    pub neutral: f32,
    pub four_unit: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct DirectionMapPush {
    pub samples: u32,
    pub row_stride: u32,
    pub width: u32,
    pub rows: u32,
    pub peak: f32,
    pub neutral: f32,
    pub unit: f32,
    pub reduce_quarter: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct CleanDirectionsPush {
    pub samples: u32,
    pub row_stride: u32,
    pub width: u32,
    pub rows: u32,
    pub peak: f32,
    pub neutral: f32,
    pub twelve: f32,
    pub reduce: f32,
}

#[inline(always)]
fn truncated_division(numerator: i32, denominator: u32) -> i32 {
    let magnitude = if numerator < 0 { -numerator } else { numerator };
    let quotient = (magnitude as u32 / denominator) as i32;
    if numerator < 0 { -quotient } else { quotient }
}

#[inline(always)]
fn load_windows(
    input: &[f32],
    width: u32,
    offset: u32,
    rows: u32,
    row: u32,
    column: u32,
    windows: &mut [f32; 15],
) {
    let mut slot = 0u32;
    while slot < 5 {
        let exists = row + slot >= 2 && row + slot < rows + 2;

        let mut tap = 0u32;
        while tap < 3 {
            let sample = if exists {
                field_sample(input, width, offset, row + slot - 2, column + tap - 1)
            } else {
                0.0
            };
            unsafe {
                *windows.index_unchecked_mut((slot * 3 + tap) as usize) = sample;
            }
            tap += 1;
        }
        slot += 1;
    }
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "EEDI2 window difference helper")]
fn window_difference(
    input: &[f32],
    width: u32,
    offset: u32,
    column: u32,
    windows: &[f32; 15],
    slot: u32,
    second: u32,
    shift: i32,
) -> f32 {
    let mut total = 0.0f32;

    let mut tap = 0u32;
    while tap < 3 {
        let own_column = column + tap - 1;
        let other_column = (own_column as i32 + shift) as u32;
        let own = unsafe { *windows.index_unchecked((slot * 3 + tap) as usize) };
        let other = field_sample(input, width, offset, second, other_column);
        total += (own - other).abs();
        tap += 1;
    }

    total
}

#[inline(always)]
fn any_edge(edges: &[f32], width: u32, row: u32, column: i32) -> bool {
    let centre = row * width + column as u32;
    let before = unsafe { *edges.index_unchecked((centre - 1) as usize) } == 1.0;
    let here = unsafe { *edges.index_unchecked(centre as usize) } == 1.0;
    let after = unsafe { *edges.index_unchecked((centre + 1) as usize) } == 1.0;

    before || here || after
}

#[derive(Copy, Clone)]
struct Best {
    cost: f32,
    direction: f32,
    found: bool,
}

impl Best {
    #[inline(always)]
    fn starting_at(cost: f32) -> Self {
        Self {
            cost,
            direction: 0.0,
            found: false,
        }
    }

    #[inline(always)]
    fn offer(&mut self, cost: f32, direction: i32) {
        if cost < self.cost {
            self.cost = cost;
            self.direction = direction as f32;
            self.found = true;
        }
    }
}

#[inline(always)]
fn push_found(found: &mut [f32; 5], length: u32, best: &Best) -> u32 {
    if best.found {
        unsafe {
            *found.index_unchecked_mut(length as usize) = best.direction;
        }
        length + 1
    } else {
        length
    }
}

#[inline(always)]
fn agreed_direction(found: &[f32; 5], length: u32) -> i32 {
    let mut result = 0i32;

    if length > 1 {
        let upper = ranked(found, length, length / 2);
        let mid = if length.is_multiple_of(2) {
            let lower = ranked(found, length, length / 2 - 1);
            ((lower + upper + 1.0) * 0.5).trunc()
        } else {
            upper
        };

        let threshold = if mid.abs() >= 13.0 { 3.0 } else { 2.0 };

        let mut count = 0u32;
        let mut sum = 0i32;
        let mut slot = 0u32;
        while slot < length {
            let direction = unsafe { *found.index_unchecked(slot as usize) };
            if (direction - mid).abs() <= threshold {
                count += 1;
                sum += direction as i32;
            }
            slot += 1;
        }

        if count > 1 {
            result = truncated_division(sum, count);
        }
    }

    result
}

#[derive(Copy, Clone)]
struct SearchLimits {
    maxd: u32,
    nt13: f32,
    nt19: f32,
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "EEDI2 raw direction search helper")]
fn raw_direction(
    input: &[f32],
    edges: &[f32],
    width: u32,
    rows: u32,
    offset: u32,
    row: u32,
    column: u32,
    limits: &SearchLimits,
) -> i32 {
    let reach_left = limits.maxd.min(column - 1);
    let reach = reach_left.min(width - 2 - column) as i32;
    let centre = field_sample(input, width, offset, row, column);
    let below = field_sample(input, width, offset, row + 1, column);
    let above = field_sample(input, width, offset, row - 1, column);
    let vertical = (centre - below).abs() + (centre - above).abs();

    let start_a = limits.nt19.min(9.0 * vertical);
    let start_b = limits.nt13.min(6.0 * vertical);
    let mut best_a = Best::starting_at(start_a);
    let mut best_b = Best::starting_at(start_b);
    let mut best_c = Best::starting_at(start_a);
    let mut best_d = Best::starting_at(start_b);
    let mut best_e = Best::starting_at(start_b);

    let mut windows = [0.0f32; 15];
    load_windows(input, width, offset, rows, row, column, &mut windows);

    let span = (2 * reach + 1) as u32;
    let mut step = 0u32;
    while step < span {
        let shift = step as i32 - reach;
        let signed_column = column as i32;
        let edge_above = row == 1 || any_edge(edges, width, row - 1, signed_column + shift);
        let edge_below = row + 2 == rows || any_edge(edges, width, row + 1, signed_column - shift);

        if edge_above && edge_below {
            let own_to_below =
                window_difference(input, width, offset, column, &windows, OWN, row + 1, -shift);
            let own_to_above = window_difference(input, width, offset, column, &windows, OWN, row - 1, shift);
            let above_to_own = window_difference(input, width, offset, column, &windows, ABOVE, row, -shift);
            let below_to_own = window_difference(input, width, offset, column, &windows, BELOW, row, shift);
            let cost = own_to_below + own_to_above + above_to_own + below_to_own;
            let mut cost_d = own_to_above + below_to_own;
            let mut cost_e = own_to_below + above_to_own;
            best_b.offer(cost, shift);

            if row > 1 {
                let two_above = row - 2;
                let two_above_to_above =
                    window_difference(input, width, offset, column, &windows, TWO_ABOVE, row - 1, -shift);
                let above_to_two_above =
                    window_difference(input, width, offset, column, &windows, ABOVE, two_above, shift);
                let cost_a = cost + two_above_to_above + above_to_two_above;
                cost_d += above_to_two_above;
                cost_e += two_above_to_above;
                best_a.offer(cost_a, shift);
            }

            if row + 2 < rows {
                let two_below = row + 2;
                let two_below_to_below =
                    window_difference(input, width, offset, column, &windows, TWO_BELOW, row + 1, shift);
                let below_to_two_below =
                    window_difference(input, width, offset, column, &windows, BELOW, two_below, -shift);
                let cost_c = cost + two_below_to_below + below_to_two_below;
                cost_d += two_below_to_below;
                cost_e += below_to_two_below;
                best_c.offer(cost_c, shift);
            }

            best_d.offer(cost_d, shift);
            best_e.offer(cost_e, shift);
        }
        step += 1;
    }

    let mut found = [0.0f32; 5];
    let mut length = push_found(&mut found, 0, &best_a);
    length = push_found(&mut found, length, &best_b);
    length = push_found(&mut found, length, &best_c);
    length = push_found(&mut found, length, &best_d);
    length = push_found(&mut found, length, &best_e);

    agreed_direction(&found, length)
}

#[spirv(compute(threads(256)))]
pub fn eedi2_raw_directions_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &RawDirectionsPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] edges: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] directions: &mut [f32],
) {
    let position = linear_id_2d(gid.x, gid.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let row = position / push.width;
    let column = position % push.width;
    let interior = is_interior(position, push.width, push.rows);
    let mut value = push.peak;

    if interior {
        let on_edge = unsafe { *edges.index_unchecked(position as usize) } == 1.0;
        let before = unsafe { *edges.index_unchecked((position - 1) as usize) } == 1.0;
        let after = unsafe { *edges.index_unchecked((position + 1) as usize) } == 1.0;

        if on_edge && (before || after) {
            let limits = SearchLimits {
                maxd: push.maxd,
                nt13: push.nt13,
                nt19: push.nt19,
            };
            let pixels = raw_direction(
                input,
                edges,
                push.width,
                push.rows,
                push.offset,
                row,
                column,
                &limits,
            );
            value = push.neutral + pixels as f32 * push.four_unit;
        }
    }

    unsafe {
        *directions.index_unchecked_mut(position as usize) = value;
    }
}

#[spirv(compute(threads(256)))]
pub fn eedi2_filter_directions_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &DirectionMapPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] source: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] edges: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] destination: &mut [f32],
) {
    let position = linear_id_2d(gid.x, gid.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let row = position / push.width;
    let column = position % push.width;
    let interior = is_interior(position, push.width, push.rows);
    let centre = unsafe { *source.index_unchecked(position as usize) };
    let mut value = centre;

    if interior && unsafe { *edges.index_unchecked(position as usize) } == 1.0 {
        let scale = MapScale::new(push.peak, push.neutral, push.unit, push.reduce_quarter);
        let mut values = [0.0f32; 9];
        let length = gather_block(
            source,
            push.width,
            row - 1,
            row + 1,
            row,
            column,
            push.peak,
            true,
            &mut values,
        );
        value = filter_vote(&values, length, centre, &scale);
    }

    unsafe {
        *destination.index_unchecked_mut(position as usize) = value;
    }
}

#[spirv(compute(threads(256)))]
pub fn eedi2_expand_directions_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &DirectionMapPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] source: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] edges: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] destination: &mut [f32],
) {
    let position = linear_id_2d(gid.x, gid.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let row = position / push.width;
    let column = position % push.width;
    let interior = is_interior(position, push.width, push.rows);
    let centre = unsafe { *source.index_unchecked(position as usize) };
    let mut value = centre;

    if interior && centre == push.peak && unsafe { *edges.index_unchecked(position as usize) } == 1.0 {
        let scale = MapScale::new(push.peak, push.neutral, push.unit, push.reduce_quarter);
        let mut values = [0.0f32; 9];
        let length = gather_block(
            source,
            push.width,
            row - 1,
            row + 1,
            row,
            column,
            push.peak,
            false,
            &mut values,
        );
        value = expand_vote(&values, length, &scale);
    }

    unsafe {
        *destination.index_unchecked_mut(position as usize) = value;
    }
}

#[derive(Copy, Clone)]
struct Line {
    value: f32,
    lim: f32,
    peak: f32,
}

#[inline(always)]
fn is_broken(directions: &[f32], width: u32, other: u32, row: u32, column: u32, line: &Line) -> bool {
    let other_value = unsafe { *directions.index_unchecked((other * width + column) as usize) };
    let own_value = unsafe { *directions.index_unchecked((row * width + column) as usize) };
    let other_far = (other_value - line.value).abs() > line.lim && other_value != line.peak;
    let both_missing = own_value == line.peak && other_value == line.peak;
    let own_far = (own_value - line.value).abs() > line.lim && own_value != line.peak;

    other_far || both_missing || own_far
}

#[inline(always)]
fn any_broken(
    directions: &[f32],
    width: u32,
    other: u32,
    row: u32,
    first: i32,
    last: i32,
    line: &Line,
) -> bool {
    let mut broken = false;
    let span = (last - first + 1) as u32;

    let mut step = 0u32;
    while step < span {
        let column = first as u32 + step;
        if is_broken(directions, width, other, row, column, line) {
            broken = true;
        }
        step += 1;
    }

    broken
}

#[spirv(compute(threads(256)))]
pub fn eedi2_clean_directions_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &CleanDirectionsPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] source: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] edges: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] destination: &mut [f32],
) {
    let position = linear_id_2d(gid.x, gid.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let row = position / push.width;
    let column = position % push.width;
    let interior = is_interior(position, push.width, push.rows);
    let centre = unsafe { *source.index_unchecked(position as usize) };
    let mut value = centre;

    if interior && centre != push.peak && unsafe { *edges.index_unchecked(position as usize) } == 1.0 {
        let quarter = ((centre - push.neutral) * 0.25).trunc();
        let quarter_size = quarter.abs();
        let line = Line {
            value: centre,
            lim: (quarter_size * 2.0).max(push.twelve),
            peak: push.peak,
        };
        let pixels = (quarter * push.reduce).floor() as i32;
        let signed_column = column as i32;
        let room_right = push.width as i32 - signed_column - 1;

        let mut top_first = 0i32;
        let mut top_last = 0i32;
        let mut bottom_first = 0i32;
        let mut bottom_last = 0i32;
        if pixels < 0 {
            top_first = pixels.max(-signed_column);
            bottom_last = room_right.min(-pixels);
        } else {
            top_last = room_right.min(pixels);
            bottom_first = (-pixels).max(-signed_column);
        }

        let top = any_broken(
            source,
            push.width,
            row - 1,
            row,
            signed_column + top_first,
            signed_column + top_last,
            &line,
        );
        let bottom = any_broken(
            source,
            push.width,
            row + 1,
            row,
            signed_column + bottom_first,
            signed_column + bottom_last,
            &line,
        );

        if top && bottom {
            value = push.peak;
        }
    }

    unsafe {
        *destination.index_unchecked_mut(position as usize) = value;
    }
}

#[inline(always)]
pub(crate) fn touches_edge(edges: &[f32], width: u32, gap: u32, column: u32) -> bool {
    let above = gap * width + column;
    let below = above + width;

    unsafe { *edges.index_unchecked(above as usize) == 1.0 || *edges.index_unchecked(below as usize) == 1.0 }
}

#[inline(always)]
fn agrees(first: f32, second: f32, second_missing: bool, lim: f32, peak: f32) -> u32 {
    let difference = (first - second).abs();
    if difference <= lim || first == peak || second_missing {
        1
    } else {
        0
    }
}

#[inline(always)]
fn gap_direction(directions: &[f32], width: u32, gap: u32, column: u32, scale: &MapScale) -> f32 {
    let peak = scale.peak;
    let above = gap * width + column;
    let below = above + width;
    let above_left = unsafe { *directions.index_unchecked((above - 1) as usize) };
    let above_centre = unsafe { *directions.index_unchecked(above as usize) };
    let above_right = unsafe { *directions.index_unchecked((above + 1) as usize) };
    let below_left = unsafe { *directions.index_unchecked((below - 1) as usize) };
    let below_centre = unsafe { *directions.index_unchecked(below as usize) };
    let below_right = unsafe { *directions.index_unchecked((below + 1) as usize) };

    let mut values = [0.0f32; 6];
    let mut length = push_present(&mut values, 0, above_left, peak);
    length = push_present(&mut values, length, above_centre, peak);
    length = push_present(&mut values, length, above_right, peak);
    length = push_present(&mut values, length, below_left, peak);
    length = push_present(&mut values, length, below_centre, peak);
    length = push_present(&mut values, length, below_right, peak);

    let mut result = peak;
    if length >= 3 {
        let vote = consensus(&values, length, scale);
        let left_agrees = agrees(above_left, below_left, below_left == peak, vote.lim, peak);
        let centre_agrees = agrees(above_centre, below_centre, below_centre == peak, vote.lim, peak);
        let right_agrees = agrees(above_right, below_left, below_right == peak, vote.lim, peak);
        let agreeing = left_agrees + centre_agrees + right_agrees;
        let enough_agree = vote.count + 2 >= length && vote.count >= 2;

        if agreeing >= 2 && enough_agree {
            result = round_average(vote.sum + vote.mid, vote.count + 1);
        }
    }

    result
}

#[spirv(compute(threads(256)))]
pub fn eedi2_gap_directions_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &DirectionMapPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] directions: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] edges: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] gaps: &mut [f32],
) {
    let position = linear_id_2d(gid.x, gid.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let gap = position / push.width;
    let column = position % push.width;
    let inside = column >= 1 && column + 1 < push.width;
    let mut value = push.peak;

    if inside && touches_edge(edges, push.width, gap, column) {
        let scale = MapScale::new(push.peak, push.neutral, push.unit, push.reduce_quarter);
        value = gap_direction(directions, push.width, gap, column, &scale);
    }

    unsafe {
        *gaps.index_unchecked_mut(position as usize) = value;
    }
}

#[inline(always)]
fn gap_rows_around(gap: u32, gap_rows: u32) -> (u32, u32) {
    let first = if gap >= 1 { gap - 1 } else { gap };
    let last = if gap + 1 < gap_rows { gap + 1 } else { gap };
    (first, last)
}

#[spirv(compute(threads(256)))]
pub fn eedi2_filter_gaps_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &DirectionMapPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] source: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] edges: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] destination: &mut [f32],
) {
    let position = linear_id_2d(gid.x, gid.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let gap = position / push.width;
    let column = position % push.width;
    let inside = column >= 1 && column + 1 < push.width;
    let centre = unsafe { *source.index_unchecked(position as usize) };
    let mut value = centre;

    if inside && touches_edge(edges, push.width, gap, column) {
        let scale = MapScale::new(push.peak, push.neutral, push.unit, push.reduce_quarter);
        let (first_row, last_row) = gap_rows_around(gap, push.rows);
        let mut values = [0.0f32; 9];
        let length = gather_block(
            source,
            push.width,
            first_row,
            last_row,
            gap,
            column,
            push.peak,
            true,
            &mut values,
        );
        value = filter_vote(&values, length, centre, &scale);
    }

    unsafe {
        *destination.index_unchecked_mut(position as usize) = value;
    }
}

#[spirv(compute(threads(256)))]
pub fn eedi2_expand_gaps_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &DirectionMapPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] source: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] edges: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] destination: &mut [f32],
) {
    let position = linear_id_2d(gid.x, gid.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let gap = position / push.width;
    let column = position % push.width;
    let inside = column >= 1 && column + 1 < push.width;
    let centre = unsafe { *source.index_unchecked(position as usize) };
    let mut value = centre;

    if inside && centre == push.peak && touches_edge(edges, push.width, gap, column) {
        let scale = MapScale::new(push.peak, push.neutral, push.unit, push.reduce_quarter);
        let (first_row, last_row) = gap_rows_around(gap, push.rows);
        let mut values = [0.0f32; 9];
        let length = gather_block(
            source,
            push.width,
            first_row,
            last_row,
            gap,
            column,
            push.peak,
            false,
            &mut values,
        );
        value = expand_vote(&values, length, &scale);
    }

    unsafe {
        *destination.index_unchecked_mut(position as usize) = value;
    }
}
