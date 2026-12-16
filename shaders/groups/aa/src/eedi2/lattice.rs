use av_toolbox_shader_common::border::clamp_index;
use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::field_sample;
use super::votes::{MapScale, lim};

const LATTICE_TILE_W: u32 = 128;
const LATTICE_HALO: u32 = 35;
const LATTICE_STRIP_W: u32 = LATTICE_TILE_W + 2 * LATTICE_HALO;
const LATTICE_STRIP_LEN: usize = LATTICE_STRIP_W as usize;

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
    fn vertical(&self, input: &[f32], column: u32) -> f32 {
        let up = field_sample(input, self.width, self.offset, self.gap, column);
        let down = field_sample(input, self.width, self.offset, self.gap + 1, column);
        ((up + down + 1.0) * 0.5).floor()
    }
}

#[derive(Copy, Clone)]
struct StripRows<'a> {
    up: &'a [f32; LATTICE_STRIP_LEN],
    down: &'a [f32; LATTICE_STRIP_LEN],
    up_dir: &'a [f32; LATTICE_STRIP_LEN],
    down_dir: &'a [f32; LATTICE_STRIP_LEN],
    width: u32,
}

impl StripRows<'_> {
    #[inline(always)]
    fn up(&self, local_col: u32) -> f32 {
        unsafe { *self.up.index_unchecked(local_col as usize) }
    }

    #[inline(always)]
    fn down(&self, local_col: u32) -> f32 {
        unsafe { *self.down.index_unchecked(local_col as usize) }
    }

    #[inline(always)]
    fn up_direction(&self, local_col: u32) -> f32 {
        unsafe { *self.up_dir.index_unchecked(local_col as usize) }
    }

    #[inline(always)]
    fn down_direction(&self, local_col: u32) -> f32 {
        unsafe { *self.down_dir.index_unchecked(local_col as usize) }
    }

    #[inline(always)]
    fn vertical(&self, local_col: u32) -> f32 {
        let up = self.up(local_col);
        let down = self.down(local_col);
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
fn has_low_variance(rows: &StripRows<'_>, local_col: u32, reduce: f32) -> bool {
    let mut sum = 0.0f32;
    let mut sum_of_squares = 0.0f32;

    let mut tap = 0u32;
    while tap < 3 {
        let tap_column = local_col + tap - 1;
        let up = rows.up(tap_column);
        let down = rows.down(tap_column);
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
fn strip_neighbourhood(strip: &[f32; LATTICE_STRIP_LEN], local_col: u32) -> Neighbourhood {
    Neighbourhood {
        two_before: unsafe { *strip.index_unchecked((local_col - 2) as usize) },
        one_before: unsafe { *strip.index_unchecked((local_col - 1) as usize) },
        centre: unsafe { *strip.index_unchecked(local_col as usize) },
        one_after: unsafe { *strip.index_unchecked((local_col + 1) as usize) },
        two_after: unsafe { *strip.index_unchecked((local_col + 2) as usize) },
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
fn is_extremum(rows: &StripRows<'_>, local_col: u32, three: f32) -> bool {
    let up = strip_neighbourhood(rows.up, local_col);
    let down = strip_neighbourhood(rows.down, local_col);
    let valleys = is_valley(&up, three) && is_valley(&down, three);
    let ridges = is_ridge(&up, three) && is_ridge(&down, three);

    valleys || ridges
}

#[inline(always)]
fn crossing_cost(rows: &StripRows<'_>, local_col: u32, shift: i32) -> f32 {
    let mut total = 0.0f32;

    let mut tap = 0u32;
    while tap < 3 {
        let own = local_col + tap - 1;
        let down_column = shifted(own, -shift);
        let up_column = shifted(own, shift);
        let up_own = rows.up(own);
        let down_shifted = rows.down(down_column);
        let down_own = rows.down(own);
        let up_shifted = rows.up(up_column);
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
fn is_supported(rows: &StripRows<'_>, local_col: u32, shift: i32, claim: &Claim) -> bool {
    let mut near_above = false;
    let mut near_below = false;

    let mut tap = 0u32;
    while tap < 3 {
        let own = local_col + tap - 1;
        let above = rows.up_direction(shifted(own, shift));
        let below = rows.down_direction(shifted(own, -shift));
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
fn is_matched(rows: &StripRows<'_>, local_col: u32, shift: i32, claim: &Claim) -> bool {
    let pair = HalfPair::of(local_col, shift);
    let above_down = rows.up_direction(pair.above_down);
    let above_up = rows.up_direction(pair.above_up);
    let below_down = rows.down_direction(pair.below_down);
    let below_up = rows.down_direction(pair.below_up);

    let pair_a = pairs_below(above_down, below_down, below_up, claim);
    let pair_b = pairs_below(above_up, below_down, below_up, claim);
    let above_matches =
        within(claim.direction, above_down, claim.lim) || within(claim.direction, above_up, claim.lim);
    let below_matches =
        within(claim.direction, below_down, claim.lim) || within(claim.direction, below_up, claim.lim);

    (pair_a || pair_b) && above_matches && below_matches
}

#[inline(always)]
fn half_cost(rows: &StripRows<'_>, local_col: u32, shift: i32) -> f32 {
    let half_down = half_toward_zero(shift);
    let mut total = 0.0f32;

    let mut tap = 0u32;
    while tap < 3 {
        let own = local_col + tap - 1;
        let up = rows.up(shifted(own, half_down));
        let down = rows.down(shifted(own, -half_down));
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
fn pair_sums(rows: &StripRows<'_>, local_col: u32, shift: i32) -> PairSums {
    let pair = HalfPair::of(local_col, shift);
    let above_down = rows.up(pair.above_down);
    let above_up = rows.up(pair.above_up);
    let below_down = rows.down(pair.below_down);
    let below_up = rows.down(pair.below_up);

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
    rows: &StripRows<'_>,
    column: u32,
    local_col: u32,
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
        let cost = crossing_cost(rows, local_col, shift);

        if cost < best && is_supported(rows, local_col, shift, claim) {
            let half_difference = half_cost(rows, local_col, shift);

            if half_difference < scale.nt4 && is_matched(rows, local_col, shift, claim) {
                let sums = pair_sums(rows, local_col, shift);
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
fn fallback_pick(rows: &StripRows<'_>, column: u32, local_col: u32, scale: &LatticeScale) -> Pick {
    let room_left = column - 1;
    let room_right = rows.width - 2 - column;
    let room = room_left.min(room_right);
    let reach = scale.dt.min(room) as i32;
    let up = rows.up(local_col);
    let down = rows.down(local_col);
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
        let sums = pair_sums(rows, local_col, shift);
        let crossing = crossing_cost(rows, local_col, shift);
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
    rows: &StripRows<'_>,
    column: u32,
    local_col: u32,
    claim: &Claim,
    scale: &LatticeScale,
) -> Rebuilt {
    let four_unit = 4.0 * scale.map.unit;
    let mut value = rows.vertical(local_col);
    let mut direction = scale.map.neutral;
    let mut decided = false;

    if claim.lim < scale.nine && has_low_variance(rows, local_col, scale.reduce) {
        direction = scale.map.peak;
        decided = true;
    }

    let far_from_sides = column > 1 && column + 2 < rows.width;
    if !decided && far_from_sides && is_extremum(rows, local_col, scale.three) {
        decided = true;
    }

    if !decided {
        let pick = directional_pick(rows, column, local_col, claim, scale);
        if pick.found {
            value = pick.value;
            direction = scale.map.neutral + pick.shift as f32 * four_unit;
            decided = true;
        }
    }

    if !decided {
        let pick = fallback_pick(rows, column, local_col, scale);
        if pick.found {
            value = pick.value;
            direction = scale.map.neutral + pick.shift as f32 * four_unit;
        }
    }

    Rebuilt { value, direction }
}

trait LatticeCandidatesField {
    fn read_direction(&self, index: usize) -> f32;
    fn read_gap(&self, index: usize) -> f32;
    fn write_outputs(&mut self, index: usize, value: f32, direction: f32);
}

struct SingleLatticeCandidates<'a> {
    directions: &'a [f32],
    gaps: &'a [f32],
    values: &'a mut [f32],
    candidate_directions: &'a mut [f32],
}

impl LatticeCandidatesField for SingleLatticeCandidates<'_> {
    #[inline(always)]
    fn read_direction(&self, index: usize) -> f32 {
        unsafe { *self.directions.index_unchecked(index) }
    }

    #[inline(always)]
    fn read_gap(&self, index: usize) -> f32 {
        unsafe { *self.gaps.index_unchecked(index) }
    }

    #[inline(always)]
    fn write_outputs(&mut self, index: usize, value: f32, direction: f32) {
        unsafe {
            *self.values.index_unchecked_mut(index) = value;
            *self.candidate_directions.index_unchecked_mut(index) = direction;
        }
    }
}

struct BothLatticeCandidates<'a> {
    even_directions: &'a [f32],
    even_gaps: &'a [f32],
    even_values: &'a mut [f32],
    even_candidate_directions: &'a mut [f32],
    odd_directions: &'a [f32],
    odd_gaps: &'a [f32],
    odd_values: &'a mut [f32],
    odd_candidate_directions: &'a mut [f32],
    is_odd: bool,
}

impl LatticeCandidatesField for BothLatticeCandidates<'_> {
    #[inline(always)]
    fn read_direction(&self, index: usize) -> f32 {
        if self.is_odd {
            unsafe { *self.odd_directions.index_unchecked(index) }
        } else {
            unsafe { *self.even_directions.index_unchecked(index) }
        }
    }

    #[inline(always)]
    fn read_gap(&self, index: usize) -> f32 {
        if self.is_odd {
            unsafe { *self.odd_gaps.index_unchecked(index) }
        } else {
            unsafe { *self.even_gaps.index_unchecked(index) }
        }
    }

    #[inline(always)]
    fn write_outputs(&mut self, index: usize, value: f32, direction: f32) {
        if self.is_odd {
            unsafe {
                *self.odd_values.index_unchecked_mut(index) = value;
                *self.odd_candidate_directions.index_unchecked_mut(index) = direction;
            }
        } else {
            unsafe {
                *self.even_values.index_unchecked_mut(index) = value;
                *self.even_candidate_directions.index_unchecked_mut(index) = direction;
            }
        }
    }
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "Shared EEDI2 LDS lattice candidates body"
)]
fn lattice_candidates_body<F: LatticeCandidatesField>(
    wg_id: UVec3,
    lid: UVec3,
    push: &LatticeCandidatesPush,
    offset: u32,
    input: &[f32],
    field: &mut F,
    shared_up: &mut [f32; LATTICE_STRIP_LEN],
    shared_down: &mut [f32; LATTICE_STRIP_LEN],
    shared_up_dir: &mut [f32; LATTICE_STRIP_LEN],
    shared_down_dir: &mut [f32; LATTICE_STRIP_LEN],
) {
    let gap = wg_id.y;
    if gap >= push.rows {
        return;
    }

    let tile_x = wg_id.x * LATTICE_TILE_W;
    let origin_x = tile_x as i32 - LATTICE_HALO as i32;
    let up_dir_row = gap * push.width;
    let down_dir_row = (gap + 1) * push.width;

    let mut lx = lid.x;
    while lx < LATTICE_STRIP_W {
        let gx = origin_x + lx as i32;
        let sample_col = clamp_index(gx, push.width);
        let up_sample = field_sample(input, push.width, offset, gap, sample_col);
        let down_sample = field_sample(input, push.width, offset, gap + 1, sample_col);
        let up_dir = field.read_direction((up_dir_row + sample_col) as usize);
        let down_dir = field.read_direction((down_dir_row + sample_col) as usize);
        let idx = lx as usize;
        unsafe {
            *shared_up.index_unchecked_mut(idx) = up_sample;
            *shared_down.index_unchecked_mut(idx) = down_sample;
            *shared_up_dir.index_unchecked_mut(idx) = up_dir;
            *shared_down_dir.index_unchecked_mut(idx) = down_dir;
        }
        lx += LATTICE_TILE_W;
    }

    workgroup_memory_barrier_with_group_sync();

    let column = tile_x + lid.x;
    if column >= push.width {
        return;
    }

    let local_col = lid.x + LATTICE_HALO;
    let position = gap * push.width + column;
    let rows = StripRows {
        up: shared_up,
        down: shared_down,
        up_dir: shared_up_dir,
        down_dir: shared_down_dir,
        width: push.width,
    };
    let direction = field.read_gap(position as usize);
    let inside = column >= 1 && column + 1 < push.width;
    let mut value = rows.vertical(local_col);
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
        let rebuilt = rebuild(&rows, column, local_col, &claim, &scale);
        value = rebuilt.value;
        new_direction = rebuilt.direction;
    }

    field.write_outputs(position as usize, value, new_direction);
}

#[spirv(compute(threads(128, 1, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup scratch and buffers"
)]
pub fn eedi2_lattice_candidates_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &LatticeCandidatesPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] directions: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] gaps: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] values: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] candidate_directions: &mut [f32],
    #[spirv(workgroup)] shared_up: &mut [f32; LATTICE_STRIP_LEN],
    #[spirv(workgroup)] shared_down: &mut [f32; LATTICE_STRIP_LEN],
    #[spirv(workgroup)] shared_up_dir: &mut [f32; LATTICE_STRIP_LEN],
    #[spirv(workgroup)] shared_down_dir: &mut [f32; LATTICE_STRIP_LEN],
) {
    let mut field = SingleLatticeCandidates {
        directions,
        gaps,
        values,
        candidate_directions,
    };
    lattice_candidates_body(
        wg_id,
        lid,
        push,
        push.offset,
        input,
        &mut field,
        shared_up,
        shared_down,
        shared_up_dir,
        shared_down_dir,
    );
}

#[spirv(compute(threads(128, 1, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds both fields' buffers and workgroup scratch"
)]
pub fn eedi2_lattice_candidates_both_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &LatticeCandidatesPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] even_directions: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] even_gaps: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] even_values: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] even_candidate_directions: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] odd_directions: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] odd_gaps: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] odd_values: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] odd_candidate_directions: &mut [f32],
    #[spirv(workgroup)] shared_up: &mut [f32; LATTICE_STRIP_LEN],
    #[spirv(workgroup)] shared_down: &mut [f32; LATTICE_STRIP_LEN],
    #[spirv(workgroup)] shared_up_dir: &mut [f32; LATTICE_STRIP_LEN],
    #[spirv(workgroup)] shared_down_dir: &mut [f32; LATTICE_STRIP_LEN],
) {
    let offset = wg_id.z;
    let mut field = BothLatticeCandidates {
        even_directions,
        even_gaps,
        even_values,
        even_candidate_directions,
        odd_directions,
        odd_gaps,
        odd_values,
        odd_candidate_directions,
        is_odd: offset != 0,
    };
    lattice_candidates_body(
        wg_id,
        lid,
        push,
        offset,
        input,
        &mut field,
        shared_up,
        shared_down,
        shared_up_dir,
        shared_down_dir,
    );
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

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "Shared EEDI2 lattice resolve body")]
fn lattice_resolve_body(
    gid: UVec3,
    push: &LatticeResolvePush,
    offset: u32,
    input: &[f32],
    gaps: &[f32],
    values: &[f32],
    candidate_directions: &[f32],
    used: &mut [f32],
    rebuilt: &mut [f32],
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
                            offset,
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
    lattice_resolve_body(
        gid,
        push,
        push.offset,
        input,
        gaps,
        values,
        candidate_directions,
        used,
        rebuilt,
    );
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds both fields' buffers"
)]
pub fn eedi2_lattice_resolve_both_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &LatticeResolvePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] even_gaps: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] even_values: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] even_candidate_directions: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] even_used: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] even_rebuilt: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] odd_gaps: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] odd_values: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] odd_candidate_directions: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] odd_used: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 10)] odd_rebuilt: &mut [f32],
) {
    if wg_id.z == 0 {
        lattice_resolve_body(
            gid,
            push,
            0,
            input,
            even_gaps,
            even_values,
            even_candidate_directions,
            even_used,
            even_rebuilt,
        );
    } else {
        lattice_resolve_body(
            gid,
            push,
            1,
            input,
            odd_gaps,
            odd_values,
            odd_candidate_directions,
            odd_used,
            odd_rebuilt,
        );
    }
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "Shared EEDI2 assemble body")]
fn assemble_body(
    gid: UVec3,
    push: &Eedi2AssemblePush,
    offset: u32,
    input: &[f32],
    used: &[f32],
    refiltered: &[f32],
    rebuilt: &[f32],
    output: &mut [f32],
) {
    let position = linear_id_2d(gid.x, gid.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let row = position / push.width;
    let column = position % push.width;
    let top_edge = offset == 1 && row == 0;
    let bottom_edge = offset == 0 && row == push.height - 1;

    let value = if row % 2 == offset {
        unsafe { *input.index_unchecked(position as usize) }
    } else if top_edge {
        unsafe { *input.index_unchecked((push.width + column) as usize) }
    } else if bottom_edge {
        unsafe { *input.index_unchecked(((push.height - 2) * push.width + column) as usize) }
    } else {
        let gap = (row - 1 - offset) / 2;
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
    assemble_body(gid, push, push.offset, input, used, refiltered, rebuilt, output);
}

#[spirv(compute(threads(256)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds both fields' buffers"
)]
pub fn eedi2_assemble_both_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &Eedi2AssemblePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] even_used: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] even_refiltered: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] even_rebuilt: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] even_output: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] odd_used: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] odd_refiltered: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] odd_rebuilt: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] odd_output: &mut [f32],
) {
    if wg_id.z == 0 {
        assemble_body(
            gid,
            push,
            0,
            input,
            even_used,
            even_refiltered,
            even_rebuilt,
            even_output,
        );
    } else {
        assemble_body(
            gid,
            push,
            1,
            input,
            odd_used,
            odd_refiltered,
            odd_rebuilt,
            odd_output,
        );
    }
}
