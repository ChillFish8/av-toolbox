use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::field_sample;
use super::votes::{MapScale, lim};

#[repr(C)]
#[derive(Copy, Clone)]
pub struct LatticeCandidatesPush {
    pub width: u32,
    pub rows: u32,
    pub offset: u32,
    pub peak: f32,
    pub neutral: f32,
    pub unit: f32,
    pub reduce: f32,
    pub reduce_quarter: f32,
    pub three: f32,
    pub nine: f32,
    pub nt4: f32,
    pub nt7: f32,
    pub nt8: f32,
    pub dt: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct LatticeResolvePush {
    pub width: u32,
    pub gap_rows: u32,
    pub offset: u32,
    pub peak: f32,
    pub neutral: f32,
    pub unit: f32,
    pub reduce_quarter: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct Eedi2AssemblePush {
    pub samples: u32,
    pub row_stride: u32,
    pub width: u32,
    pub height: u32,
    pub offset: u32,
    pub pp: u32,
    pub peak: f32,
    pub neutral: f32,
    pub unit: f32,
    pub reduce_quarter: f32,
}

#[derive(Copy, Clone)]
struct LatticeScale {
    map: MapScale,
    reduce: f32,
    three: f32,
    nine: f32,
    nt4: f32,
    nt7: f32,
    nt8: f32,
    dt: u32,
}

#[derive(Copy, Clone)]
struct GapRows {
    width: u32,
    offset: u32,
    gap: u32,
}

impl GapRows {
    #[inline(always)]
    fn up(&self, input: &[f32], column: u32) -> f32 {
        field_sample(input, self.width, self.offset, self.gap, column)
    }

    #[inline(always)]
    fn down(&self, input: &[f32], column: u32) -> f32 {
        field_sample(input, self.width, self.offset, self.gap + 1, column)
    }

    #[inline(always)]
    fn up_direction(&self, directions: &[f32], column: u32) -> f32 {
        unsafe { *directions.index_unchecked((self.gap * self.width + column) as usize) }
    }

    #[inline(always)]
    fn down_direction(&self, directions: &[f32], column: u32) -> f32 {
        unsafe { *directions.index_unchecked(((self.gap + 1) * self.width + column) as usize) }
    }

    #[inline(always)]
    fn vertical(&self, input: &[f32], column: u32) -> f32 {
        let up = self.up(input, column);
        let down = self.down(input, column);
        ((up + down + 1.0) * 0.5).floor()
    }
}

#[inline(always)]
fn half_toward_zero(value: i32) -> i32 {
    if value < 0 { -((-value) / 2) } else { value / 2 }
}

#[inline(always)]
fn shifted(column: u32, shift: i32) -> u32 {
    (column as i32 + shift) as u32
}

#[derive(Copy, Clone)]
struct HalfPair {
    above_down: u32,
    above_up: u32,
    below_down: u32,
    below_up: u32,
}

impl HalfPair {
    #[inline(always)]
    fn of(column: u32, shift: i32) -> Self {
        let half_down = half_toward_zero(shift);
        let half_up = half_toward_zero(shift + 1);

        Self {
            above_down: shifted(column, half_down),
            above_up: shifted(column, half_up),
            below_down: shifted(column, -half_down),
            below_up: shifted(column, -half_up),
        }
    }
}

#[inline(always)]
fn has_low_variance(input: &[f32], rows: &GapRows, column: u32, reduce: f32) -> bool {
    let mut sum = 0.0f32;
    let mut sum_of_squares = 0.0f32;

    let mut tap = 0u32;
    while tap < 3 {
        let tap_column = column + tap - 1;
        let up = rows.up(input, tap_column);
        let down = rows.down(input, tap_column);
        let reduced_up = (up * reduce).floor();
        let reduced_down = (down * reduce).floor();
        sum += up + down;
        sum_of_squares += reduced_up * reduced_up + reduced_down * reduced_down;
        tap += 1;
    }

    let reduced_sum = (sum * reduce).floor();
    let variance = 6.0 * sum_of_squares - reduced_sum * reduced_sum;

    (0.0..576.0).contains(&variance)
}

#[derive(Copy, Clone)]
struct Neighbourhood {
    two_before: f32,
    one_before: f32,
    centre: f32,
    one_after: f32,
    two_after: f32,
}

#[inline(always)]
fn neighbourhood(input: &[f32], rows: &GapRows, row: u32, column: u32) -> Neighbourhood {
    let width = rows.width;
    let offset = rows.offset;

    Neighbourhood {
        two_before: field_sample(input, width, offset, row, column - 2),
        one_before: field_sample(input, width, offset, row, column - 1),
        centre: field_sample(input, width, offset, row, column),
        one_after: field_sample(input, width, offset, row, column + 1),
        two_after: field_sample(input, width, offset, row, column + 2),
    }
}

#[inline(always)]
fn is_valley(samples: &Neighbourhood, three: f32) -> bool {
    let before = samples.two_before.max(samples.one_before);
    let after = samples.two_after.max(samples.one_after);

    samples.centre < before - three && samples.centre < after - three
}

#[inline(always)]
fn is_ridge(samples: &Neighbourhood, three: f32) -> bool {
    let before = samples.two_before.min(samples.one_before);
    let after = samples.two_after.min(samples.one_after);

    samples.centre > before + three && samples.centre > after + three
}

#[inline(always)]
fn is_extremum(input: &[f32], rows: &GapRows, column: u32, three: f32) -> bool {
    let up = neighbourhood(input, rows, rows.gap, column);
    let down = neighbourhood(input, rows, rows.gap + 1, column);
    let valleys = is_valley(&up, three) && is_valley(&down, three);
    let ridges = is_ridge(&up, three) && is_ridge(&down, three);

    valleys || ridges
}

#[inline(always)]
fn crossing_cost(input: &[f32], rows: &GapRows, column: u32, shift: i32) -> f32 {
    let mut total = 0.0f32;

    let mut tap = 0u32;
    while tap < 3 {
        let own = column + tap - 1;
        let down_column = shifted(own, -shift);
        let up_column = shifted(own, shift);
        let up_own = rows.up(input, own);
        let down_shifted = rows.down(input, down_column);
        let down_own = rows.down(input, own);
        let up_shifted = rows.up(input, up_column);
        total += (up_own - down_shifted).abs() + (down_own - up_shifted).abs();
        tap += 1;
    }

    total
}

#[derive(Copy, Clone)]
struct Claim {
    direction: f32,
    lim: f32,
    peak: f32,
}

#[inline(always)]
fn within(first: f32, second: f32, lim: f32) -> bool {
    (first - second).abs() <= lim
}

#[inline(always)]
fn is_near(value: f32, claim: &Claim) -> bool {
    value != claim.peak && within(value, claim.direction, claim.lim)
}

#[inline(always)]
fn is_supported(directions: &[f32], rows: &GapRows, column: u32, shift: i32, claim: &Claim) -> bool {
    let mut near_above = false;
    let mut near_below = false;

    let mut tap = 0u32;
    while tap < 3 {
        let own = column + tap - 1;
        let above = rows.up_direction(directions, shifted(own, shift));
        let below = rows.down_direction(directions, shifted(own, -shift));
        near_above = near_above || is_near(above, claim);
        near_below = near_below || is_near(below, claim);
        tap += 1;
    }

    near_above && near_below
}

#[inline(always)]
fn pairs_below(above: f32, below_down: f32, below_up: f32, claim: &Claim) -> bool {
    let close_down = within(above, below_down, claim.lim);
    let close_up = within(above, below_up, claim.lim);

    (close_down || close_up) && above != claim.peak
}

#[inline(always)]
fn is_matched(directions: &[f32], rows: &GapRows, column: u32, shift: i32, claim: &Claim) -> bool {
    let pair = HalfPair::of(column, shift);
    let above_down = rows.up_direction(directions, pair.above_down);
    let above_up = rows.up_direction(directions, pair.above_up);
    let below_down = rows.down_direction(directions, pair.below_down);
    let below_up = rows.down_direction(directions, pair.below_up);

    let pair_a = pairs_below(above_down, below_down, below_up, claim);
    let pair_b = pairs_below(above_up, below_down, below_up, claim);
    let above_matches =
        within(claim.direction, above_down, claim.lim) || within(claim.direction, above_up, claim.lim);
    let below_matches =
        within(claim.direction, below_down, claim.lim) || within(claim.direction, below_up, claim.lim);

    (pair_a || pair_b) && above_matches && below_matches
}

#[inline(always)]
fn half_cost(input: &[f32], rows: &GapRows, column: u32, shift: i32) -> f32 {
    let half_down = half_toward_zero(shift);
    let mut total = 0.0f32;

    let mut tap = 0u32;
    while tap < 3 {
        let own = column + tap - 1;
        let up = rows.up(input, shifted(own, half_down));
        let down = rows.down(input, shifted(own, -half_down));
        total += (up - down).abs();
        tap += 1;
    }

    total
}

#[derive(Copy, Clone)]
struct PairSums {
    above: f32,
    below: f32,
}

#[inline(always)]
fn pair_sums(input: &[f32], rows: &GapRows, column: u32, shift: i32) -> PairSums {
    let pair = HalfPair::of(column, shift);
    let above_down = rows.up(input, pair.above_down);
    let above_up = rows.up(input, pair.above_up);
    let below_down = rows.down(input, pair.below_down);
    let below_up = rows.down(input, pair.below_up);

    PairSums {
        above: above_down + above_up,
        below: below_down + below_up,
    }
}

#[inline(always)]
fn pair_average(sums: &PairSums) -> f32 {
    ((sums.above + sums.below + 2.0) * 0.25).floor()
}

#[derive(Copy, Clone)]
struct Pick {
    value: f32,
    shift: i32,
    found: bool,
}

#[inline(always)]
fn directional_pick(
    input: &[f32],
    directions: &[f32],
    rows: &GapRows,
    column: u32,
    claim: &Claim,
    scale: &LatticeScale,
) -> Pick {
    let centred = (claim.direction - scale.map.neutral + 2.0 * scale.map.unit) * scale.map.reduce_quarter;
    let rounded = centred.floor() as i32;
    let room_left = column - 1;
    let room_right = rows.width - 2 - column;
    let reach = room_left.min(room_right) as i32;
    let first = (rounded - 2).clamp(-reach, reach);
    let last = (rounded + 2).clamp(-reach, reach);

    let mut best = scale.nt8;
    let mut pick = Pick {
        value: 0.0,
        shift: 0,
        found: false,
    };

    let span = (last - first + 1) as u32;
    let mut step = 0u32;
    while step < span {
        let shift = first + step as i32;
        let cost = crossing_cost(input, rows, column, shift);

        if cost < best && is_supported(directions, rows, column, shift, claim) {
            let half_difference = half_cost(input, rows, column, shift);

            if half_difference < scale.nt4 && is_matched(directions, rows, column, shift, claim) {
                let sums = pair_sums(input, rows, column, shift);
                pick.value = pair_average(&sums);
                pick.shift = shift;
                pick.found = true;
                best = cost;
            }
        }
        step += 1;
    }

    pick
}

#[inline(always)]
fn fallback_pick(input: &[f32], rows: &GapRows, column: u32, scale: &LatticeScale) -> Pick {
    let room_left = column - 1;
    let room_right = rows.width - 2 - column;
    let room = room_left.min(room_right);
    let reach = scale.dt.min(room) as i32;
    let up = rows.up(input, column);
    let down = rows.down(input, column);
    let lowest = up.min(down);
    let highest = up.max(down);

    let mut best = scale.nt7;
    let mut pick = Pick {
        value: 0.0,
        shift: 0,
        found: false,
    };

    let span = (2 * reach + 1) as u32;
    let mut step = 0u32;
    while step < span {
        let shift = step as i32 - reach;
        let sums = pair_sums(input, rows, column, shift);
        let crossing = crossing_cost(input, rows, column, shift);
        let cost = (sums.above - sums.below).abs() + crossing;

        if cost < best {
            let candidate = pair_average(&sums);
            if candidate >= lowest && candidate <= highest {
                pick.value = candidate;
                pick.shift = shift;
                pick.found = true;
                best = cost;
            }
        }
        step += 1;
    }

    pick
}

#[derive(Copy, Clone)]
struct Rebuilt {
    value: f32,
    direction: f32,
}

#[inline(always)]
fn rebuild(
    input: &[f32],
    directions: &[f32],
    rows: &GapRows,
    column: u32,
    claim: &Claim,
    scale: &LatticeScale,
) -> Rebuilt {
    let four_unit = 4.0 * scale.map.unit;
    let mut value = rows.vertical(input, column);
    let mut direction = scale.map.neutral;
    let mut decided = false;

    if claim.lim < scale.nine && has_low_variance(input, rows, column, scale.reduce) {
        direction = scale.map.peak;
        decided = true;
    }

    let far_from_sides = column > 1 && column + 2 < rows.width;
    if !decided && far_from_sides && is_extremum(input, rows, column, scale.three) {
        decided = true;
    }

    if !decided {
        let pick = directional_pick(input, directions, rows, column, claim, scale);
        if pick.found {
            value = pick.value;
            direction = scale.map.neutral + pick.shift as f32 * four_unit;
            decided = true;
        }
    }

    if !decided {
        let pick = fallback_pick(input, rows, column, scale);
        if pick.found {
            value = pick.value;
            direction = scale.map.neutral + pick.shift as f32 * four_unit;
        }
    }

    Rebuilt { value, direction }
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn eedi2_lattice_candidates_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &LatticeCandidatesPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] directions: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] gaps: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] values: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] candidate_directions: &mut [f32],
) {
    let column = gid.x;
    let gap = gid.y;
    if column >= push.width || gap >= push.rows {
        return;
    }

    let position = gap * push.width + column;
    let rows = GapRows {
        width: push.width,
        offset: push.offset,
        gap,
    };
    let direction = unsafe { *gaps.index_unchecked(position as usize) };
    let inside = column >= 1 && column + 1 < push.width;
    let mut value = rows.vertical(input, column);
    let mut new_direction = push.peak;

    if inside && direction != push.peak {
        let scale = LatticeScale {
            map: MapScale::new(push.peak, push.neutral, push.unit, push.reduce_quarter),
            reduce: push.reduce,
            three: push.three,
            nine: push.nine,
            nt4: push.nt4,
            nt7: push.nt7,
            nt8: push.nt8,
            dt: push.dt,
        };
        let claim = Claim {
            direction,
            lim: lim(direction, &scale.map),
            peak: push.peak,
        };
        let rebuilt = rebuild(input, directions, &rows, column, &claim, &scale);
        value = rebuilt.value;
        new_direction = rebuilt.direction;
    }

    unsafe {
        *values.index_unchecked_mut(position as usize) = value;
        *candidate_directions.index_unchecked_mut(position as usize) = new_direction;
    }
}

#[inline(always)]
fn needs_left_check(gaps: &[f32], row_start: u32, column: u32, scale: &MapScale) -> bool {
    let index = (row_start + column) as usize;
    let direction = unsafe { *gaps.index_unchecked(index) };
    if direction == scale.peak {
        return false;
    }

    let threshold = lim(direction, scale);
    let right = unsafe { *gaps.index_unchecked(index + 1) };
    (direction - right).abs() > threshold
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(clippy::too_many_arguments, reason = "SPIR-V entry point binds buffers")]
pub fn eedi2_lattice_resolve_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &LatticeResolvePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] gaps: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] values: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] candidate_directions: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] used: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] rebuilt: &mut [f32],
) {
    let column = gid.x;
    let gap = gid.y;
    if column >= push.width || gap >= push.gap_rows {
        return;
    }

    let row_start = gap * push.width;
    let index = (row_start + column) as usize;
    let mut value = unsafe { *values.index_unchecked(index) };
    let mut new_direction = unsafe { *candidate_directions.index_unchecked(index) };

    let inside = column >= 1 && column + 1 < push.width;
    if inside {
        let scale = MapScale::new(push.peak, push.neutral, push.unit, push.reduce_quarter);
        if needs_left_check(gaps, row_start, column, &scale) {
            let mut anchor = column - 1;
            while anchor >= 1 && needs_left_check(gaps, row_start, anchor, &scale) {
                anchor -= 1;
            }

            let mut previous =
                unsafe { *candidate_directions.index_unchecked((row_start + anchor) as usize) };
            let mut step_col = anchor + 1;
            while step_col <= column {
                let step_idx = (row_start + step_col) as usize;
                let dir_step = unsafe { *gaps.index_unchecked(step_idx) };
                let threshold = lim(dir_step, &scale);
                let left_far = (dir_step - previous).abs() > threshold;

                if left_far {
                    if step_col == column {
                        let rows = GapRows {
                            width: push.width,
                            offset: push.offset,
                            gap,
                        };
                        value = rows.vertical(input, column);
                        new_direction = push.neutral;
                    }
                    previous = push.neutral;
                } else {
                    previous = unsafe { *candidate_directions.index_unchecked(step_idx) };
                }
                step_col += 1;
            }
        }
    }

    unsafe {
        *rebuilt.index_unchecked_mut(index) = value;
        *used.index_unchecked_mut(index) = new_direction;
    }
}

#[spirv(compute(threads(256)))]
pub fn eedi2_assemble_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &Eedi2AssemblePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] used: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] refiltered: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] rebuilt: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] output: &mut [f32],
) {
    let position = linear_id_2d(gid.x, gid.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let row = position / push.width;
    let column = position % push.width;
    let top_edge = push.offset == 1 && row == 0;
    let bottom_edge = push.offset == 0 && row == push.height - 1;

    let value = if row % 2 == push.offset {
        unsafe { *input.index_unchecked(position as usize) }
    } else if top_edge {
        unsafe { *input.index_unchecked((push.width + column) as usize) }
    } else if bottom_edge {
        unsafe { *input.index_unchecked(((push.height - 2) * push.width + column) as usize) }
    } else {
        let gap = (row - 1 - push.offset) / 2;
        let index = (gap * push.width + column) as usize;
        let mut rebuilt_value = unsafe { *rebuilt.index_unchecked(index) };

        if push.pp == 1 {
            let scale = MapScale::new(push.peak, push.neutral, push.unit, push.reduce_quarter);
            let fresh = unsafe { *refiltered.index_unchecked(index) };
            let kept = unsafe { *used.index_unchecked(index) };
            let threshold = lim(fresh, &scale);
            let disagrees = (fresh - kept).abs() > threshold;
            let turned = kept != push.peak && kept != push.neutral;

            if disagrees && turned {
                let up = unsafe { *input.index_unchecked((position - push.width) as usize) };
                let down = unsafe { *input.index_unchecked((position + push.width) as usize) };
                rebuilt_value = ((up + down + 1.0) * 0.5).floor();
            }
        }

        rebuilt_value
    };

    unsafe {
        *output.index_unchecked_mut(position as usize) = value;
    }
}
