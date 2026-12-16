use av_toolbox_shader_common::subgroup::subgroup_shuffle_f32;
use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::mask::ActiveWindow;
use super::{
    ACTIVE_PER_WORD,
    BACKPOINTERS_PER_WORD,
    EEDI3_MAX_MDIS,
    TO_ZERO_CODE,
    plane_row,
    reflect,
    row_start,
    sample_at,
};

const BANDS: u32 = 3;
const LEFT_BAND: usize = 0;
const CONNECTION_BAND: usize = 1;
const RIGHT_BAND: usize = 2;
const MAX_WINDOW: usize = 7;
const MAX_DELAYS: usize = BANDS as usize * MAX_WINDOW;
const PATH_HALF: usize = (2 * EEDI3_MAX_MDIS + 1) as usize;
const PATH_COSTS_LEN: usize = 2 * PATH_HALF;
const TILED_THREADS: u32 = 64;
const TILED_PATH_HALF: usize = TILED_THREADS as usize;
const TILED_PATH_COSTS_LEN: usize = 2 * TILED_PATH_HALF;
const RING_LEN: usize = 256;
const RING_MASK: u32 = (RING_LEN - 1) as u32;
const SHARED_ROWS_LEN: usize = 4 * RING_LEN;
const PRELOAD_START: i32 = -65;
const PRELOAD_COUNT: u32 = 194;
const REFILL_OFFSET: i32 = 65;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct PathPush {
    pub rows: u32,
    pub row_stride: u32,
    pub width: u32,
    pub groups: u32,
    pub active_words: u32,
    pub height: u32,
    pub first_rebuilt: u32,
    pub mdis: u32,
    pub nrad: u32,
    pub alpha3: f32,
    pub beta: f32,
    pub vertical: f32,
    pub gamma: f32,
}

#[derive(Copy, Clone)]
struct KeptRows {
    far_above: u32,
    above: u32,
    below: u32,
    far_below: u32,
}

impl KeptRows {
    #[inline(always)]
    fn new(row: u32, width: u32, height: u32) -> Self {
        let signed_row = row as i32;
        Self {
            far_above: row_start(signed_row - 3, width, height),
            above: row_start(signed_row - 1, width, height),
            below: row_start(signed_row + 1, width, height),
            far_below: row_start(signed_row + 3, width, height),
        }
    }
}

#[inline(always)]
fn column_difference(input: &[f32], rows: &KeptRows, width: u32, upper: i32, lower: i32) -> i32 {
    let far_above = sample_at(input, rows.far_above, upper, width);
    let above_upper = sample_at(input, rows.above, upper, width);
    let below_upper = sample_at(input, rows.below, upper, width);
    let above_lower = sample_at(input, rows.above, lower, width);
    let below_lower = sample_at(input, rows.below, lower, width);
    let far_below = sample_at(input, rows.far_below, lower, width);

    (far_above - above_lower).abs() + (above_upper - below_lower).abs() + (below_upper - far_below).abs()
}

#[inline(always)]
fn band_sum(
    input: &[f32],
    rows: &KeptRows,
    width: u32,
    column: i32,
    upper_shift: i32,
    lower_shift: i32,
    nrad: u32,
) -> i32 {
    let mut total = 0i32;
    let window = 2 * nrad + 1;
    let mut step = 0u32;
    while step < window {
        let tap = step as i32 - nrad as i32;
        let upper = column + upper_shift + tap;
        let lower = column + lower_shift + tap;
        total += column_difference(input, rows, width, upper, lower);
        step += 1;
    }

    total
}

#[inline(always)]
fn bands_along(connection: i32, left: i32, right: i32, column: i32, direction: i32, width: u32) -> i32 {
    let left_column = column - 2 * direction;
    let right_column = column + 2 * direction;
    let left_valid = left_column >= 0 && left_column < width as i32;
    let right_valid = right_column >= 0 && right_column < width as i32;

    let mut left_band = connection;
    let mut right_band = connection;
    if left_valid {
        left_band = left;
        right_band = left;
    }

    if right_valid {
        right_band = right;
        if !left_valid {
            left_band = right;
        }
    }

    connection + left_band + right_band
}

#[inline(always)]
fn band_total(input: &[f32], rows: &KeptRows, width: u32, column: i32, direction: i32, nrad: u32) -> i32 {
    let connection = band_sum(input, rows, width, column, direction, -direction, nrad);
    let left = band_sum(input, rows, width, column, 0, -2 * direction, nrad);
    let right = band_sum(input, rows, width, column, 2 * direction, 0, nrad);

    bands_along(connection, left, right, column, direction, width)
}

#[inline(always)]
fn vertical_difference(input: &[f32], rows: &KeptRows, width: u32, column: i32, direction: i32) -> i32 {
    let above = sample_at(input, rows.above, column + direction, width);
    let below = sample_at(input, rows.below, column - direction, width);
    let average = (above + below + 1) >> 1;
    let straight_above = sample_at(input, rows.above, column, width);
    let straight_below = sample_at(input, rows.below, column, width);

    (straight_above - average).abs() + (straight_below - average).abs()
}

#[derive(Copy, Clone)]
struct CostWeights {
    alpha3: f32,
    beta: f32,
    vertical: f32,
}

#[inline(always)]
fn cost_of(bands: i32, difference: i32, direction: i32, weights: &CostWeights) -> f32 {
    let band_term = weights.alpha3 * bands as f32;
    let lean_term = weights.beta * direction.abs() as f32;
    let vertical_term = weights.vertical * difference as f32;
    let partial = band_term + lean_term;

    partial + vertical_term
}

#[inline(always)]
fn connection_cost(
    input: &[f32],
    rows: &KeptRows,
    width: u32,
    column: i32,
    direction: i32,
    weights: &CostWeights,
    nrad: u32,
) -> f32 {
    let bands = band_total(input, rows, width, column, direction, nrad);
    let difference = vertical_difference(input, rows, width, column, direction);

    cost_of(bands, difference, direction, weights)
}

#[inline(always)]
fn load_row_column(
    input: &[f32],
    rows: &KeptRows,
    width: u32,
    column: i32,
    shared_rows: &mut [i32; SHARED_ROWS_LEN],
) {
    let inside = reflect(column, width);
    let slot = (column as u32 & RING_MASK) as usize;
    let far_above = unsafe { *input.index_unchecked((rows.far_above + inside) as usize) as i32 };
    let above = unsafe { *input.index_unchecked((rows.above + inside) as usize) as i32 };
    let below = unsafe { *input.index_unchecked((rows.below + inside) as usize) as i32 };
    let far_below = unsafe { *input.index_unchecked((rows.far_below + inside) as usize) as i32 };

    unsafe {
        *shared_rows.index_unchecked_mut(slot) = far_above;
        *shared_rows.index_unchecked_mut(RING_LEN + slot) = above;
        *shared_rows.index_unchecked_mut(2 * RING_LEN + slot) = below;
        *shared_rows.index_unchecked_mut(3 * RING_LEN + slot) = far_below;
    }
}

#[inline(always)]
fn column_difference_lds(shared_rows: &[i32; SHARED_ROWS_LEN], upper: i32, lower: i32) -> i32 {
    let upper_slot = (upper as u32 & RING_MASK) as usize;
    let lower_slot = (lower as u32 & RING_MASK) as usize;
    let far_above = unsafe { *shared_rows.index_unchecked(upper_slot) };
    let above_upper = unsafe { *shared_rows.index_unchecked(RING_LEN + upper_slot) };
    let below_upper = unsafe { *shared_rows.index_unchecked(2 * RING_LEN + upper_slot) };
    let above_lower = unsafe { *shared_rows.index_unchecked(RING_LEN + lower_slot) };
    let below_lower = unsafe { *shared_rows.index_unchecked(2 * RING_LEN + lower_slot) };
    let far_below = unsafe { *shared_rows.index_unchecked(3 * RING_LEN + lower_slot) };

    (far_above - above_lower).abs() + (above_upper - below_lower).abs() + (below_upper - far_below).abs()
}

#[inline(always)]
fn vertical_difference_lds(shared_rows: &[i32; SHARED_ROWS_LEN], column: i32, direction: i32) -> i32 {
    let upper_slot = ((column + direction) as u32 & RING_MASK) as usize;
    let lower_slot = ((column - direction) as u32 & RING_MASK) as usize;
    let centre_slot = (column as u32 & RING_MASK) as usize;
    let above = unsafe { *shared_rows.index_unchecked(RING_LEN + upper_slot) };
    let below = unsafe { *shared_rows.index_unchecked(2 * RING_LEN + lower_slot) };
    let average = (above + below + 1) >> 1;
    let straight_above = unsafe { *shared_rows.index_unchecked(RING_LEN + centre_slot) };
    let straight_below = unsafe { *shared_rows.index_unchecked(2 * RING_LEN + centre_slot) };

    (straight_above - average).abs() + (straight_below - average).abs()
}

struct BandSums {
    delays: [i32; MAX_DELAYS],
    sums: [i32; BANDS as usize],
    head: u32,
}

impl BandSums {
    #[inline(always)]
    fn new() -> Self {
        Self {
            delays: [0; MAX_DELAYS],
            sums: [0; BANDS as usize],
            head: 0,
        }
    }

    #[inline(always)]
    fn fill(&mut self, input: &[f32], rows: &KeptRows, width: u32, column: i32, direction: i32, nrad: u32) {
        let window = 2 * nrad + 1;
        self.head = 0;

        let mut band = 0u32;
        while band < BANDS {
            let centre = column + band as i32 * direction;
            let mut total = 0i32;

            let mut step = 0u32;
            while step < window {
                let upper = centre + step as i32 - nrad as i32;
                let lower = upper - 2 * direction;
                let difference = column_difference(input, rows, width, upper, lower);
                unsafe {
                    *self.delays.index_unchecked_mut((band * window + step) as usize) = difference;
                }
                total += difference;
                step += 1;
            }

            unsafe {
                *self.sums.index_unchecked_mut(band as usize) = total;
            }
            band += 1;
        }
    }

    #[inline(always)]
    fn slide(&mut self, input: &[f32], rows: &KeptRows, width: u32, column: i32, direction: i32, nrad: u32) {
        let window = 2 * nrad + 1;
        let head = self.head;

        let mut band = 0u32;
        while band < BANDS {
            let slot = (band * window + head) as usize;
            let upper = column + band as i32 * direction + nrad as i32;
            let lower = upper - 2 * direction;
            let entering = column_difference(input, rows, width, upper, lower);
            let leaving = unsafe { *self.delays.index_unchecked(slot) };

            unsafe {
                *self.delays.index_unchecked_mut(slot) = entering;
                *self.sums.index_unchecked_mut(band as usize) += entering - leaving;
            }
            band += 1;
        }

        self.head = if head + 1 == window { 0 } else { head + 1 };
    }

    #[inline(always)]
    fn fill_lds(&mut self, shared_rows: &[i32; SHARED_ROWS_LEN], column: i32, direction: i32, nrad: u32) {
        let window = 2 * nrad + 1;
        self.head = 0;

        let mut band = 0u32;
        while band < BANDS {
            let centre = column + band as i32 * direction;
            let mut total = 0i32;

            let mut step = 0u32;
            while step < window {
                let upper = centre + step as i32 - nrad as i32;
                let lower = upper - 2 * direction;
                let difference = column_difference_lds(shared_rows, upper, lower);
                unsafe {
                    *self.delays.index_unchecked_mut((band * window + step) as usize) = difference;
                }
                total += difference;
                step += 1;
            }

            unsafe {
                *self.sums.index_unchecked_mut(band as usize) = total;
            }
            band += 1;
        }
    }

    #[inline(always)]
    fn slide_lds(&mut self, shared_rows: &[i32; SHARED_ROWS_LEN], column: i32, direction: i32, nrad: u32) {
        let window = 2 * nrad + 1;
        let head = self.head;

        let mut band = 0u32;
        while band < BANDS {
            let slot = (band * window + head) as usize;
            let upper = column + band as i32 * direction + nrad as i32;
            let lower = upper - 2 * direction;
            let entering = column_difference_lds(shared_rows, upper, lower);
            let leaving = unsafe { *self.delays.index_unchecked(slot) };

            unsafe {
                *self.delays.index_unchecked_mut(slot) = entering;
                *self.sums.index_unchecked_mut(band as usize) += entering - leaving;
            }
            band += 1;
        }

        self.head = if head + 1 == window { 0 } else { head + 1 };
    }

    #[inline(always)]
    fn total(&self, column: i32, direction: i32, width: u32) -> i32 {
        let connection = unsafe { *self.sums.index_unchecked(CONNECTION_BAND) };
        let left = unsafe { *self.sums.index_unchecked(LEFT_BAND) };
        let right = unsafe { *self.sums.index_unchecked(RIGHT_BAND) };

        bands_along(connection, left, right, column, direction, width)
    }
}

#[inline(always)]
fn reach(column: u32, width: u32, mdis: u32) -> i32 {
    let room = column.min(width - 1 - column);
    room.min(mdis) as i32
}

#[derive(Copy, Clone)]
struct RowShape {
    width: u32,
    height: u32,
    first_rebuilt: u32,
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "EEDI3 lent cost helper")]
fn lent_cost(
    input: &[f32],
    lenders: &[i32],
    slot: u32,
    shape: &RowShape,
    column: i32,
    direction: i32,
    weights: &CostWeights,
    nrad: u32,
) -> f32 {
    let lender = unsafe { *lenders.index_unchecked(slot as usize) };
    if lender >= 0 {
        let row = plane_row(lender as u32, shape.first_rebuilt);
        let kept = KeptRows::new(row, shape.width, shape.height);
        connection_cost(input, &kept, shape.width, column, direction, weights, nrad)
    } else {
        0.0
    }
}

#[inline(always)]
fn copied_code(previous_code: u32, column: u32, width: u32, direction: i32, mdis: u32) -> u32 {
    let edge = (column - 1).min(width - column) as i32;

    let mut code = previous_code;
    if edge < mdis as i32 {
        if direction == -edge {
            code = 2;
        }
        if direction == edge {
            code = 0;
        }
    }

    code
}

#[spirv(compute(threads(128)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup state and buffers"
)]
pub fn eedi3_path_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &PathPush,
    #[spirv(spec_constant(id = 0, default = 0))] masked_flag: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] mclip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] lenders: &mut [i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] backpointers: &mut [u32],
    #[spirv(workgroup)] path_costs: &mut [f32; PATH_COSTS_LEN],
) {
    let field_row = wg_id.y * push.row_stride + wg_id.x;
    if field_row >= push.rows {
        return;
    }

    let masked = masked_flag != 0;
    let lane = lid.x;
    let span = 2 * push.mdis + 1;
    let lane_valid = lane < span;
    let direction = lane as i32 - push.mdis as i32;
    let word_start = (field_row * span + lane) * push.groups;
    let row = plane_row(field_row, push.first_rebuilt);
    let kept = KeptRows::new(row, push.width, push.height);
    let shape = RowShape {
        width: push.width,
        height: push.height,
        first_rebuilt: push.first_rebuilt,
    };
    let weights = CostWeights {
        alpha3: push.alpha3,
        beta: push.beta,
        vertical: push.vertical,
    };

    let mask_start = row * push.width;
    let leaving_distance = push.mdis as i32 + 1;
    let mut window = if lane_valid {
        ActiveWindow::new(mclip, mask_start, 0, push.mdis, push.width, masked)
    } else {
        ActiveWindow::new(mclip, mask_start, 0, 0, push.width, false)
    };

    let mut band_sums = BandSums::new();
    let mut warm = false;

    let active_start = 3 * push.rows + field_row * push.active_words;
    let mut active_word = 0i32;

    let mut word = 0u32;
    let mut previous_code = TO_ZERO_CODE;

    let mut column = 0u32;
    while column < push.width {
        if lane_valid {
            let widest = reach(column, push.width, push.mdis);
            let current = (column % 2) as usize * PATH_HALF;
            let previous = PATH_HALF - current;
            let inside = direction.abs() <= widest;
            let signed_column = column as i32;
            let entering = signed_column + push.mdis as i32;
            let leaving = signed_column - leaving_distance;
            let active = window.slide(mclip, mask_start, entering, leaving, push.width, masked);

            if masked {
                let bit = column % ACTIVE_PER_WORD;
                if active {
                    active_word |= 1i32 << bit;
                }

                let word_full = bit == ACTIVE_PER_WORD - 1;
                if lane == 0 && (word_full || column + 1 == push.width) {
                    let index = (active_start + column / ACTIVE_PER_WORD) as usize;
                    unsafe {
                        *lenders.index_unchecked_mut(index) = active_word;
                    }
                }

                if word_full {
                    active_word = 0;
                }
            }

            let mut path_cost = 0.0f32;
            let mut code = TO_ZERO_CODE;
            if active && inside {
                if warm {
                    band_sums.slide(input, &kept, push.width, signed_column, direction, push.nrad);
                } else {
                    band_sums.fill(input, &kept, push.width, signed_column, direction, push.nrad);
                }

                warm = true;

                let bands = band_sums.total(signed_column, direction, push.width);
                let difference = vertical_difference(input, &kept, push.width, signed_column, direction);
                let cost = cost_of(bands, difference, direction, &weights);

                if column == 0 {
                    path_cost = cost;
                } else {
                    let previous_widest = reach(column - 1, push.width, push.mdis);
                    let mut best = 0.0f32;
                    let mut chosen = direction;
                    let mut found = false;

                    if direction > -previous_widest {
                        best =
                            unsafe { *path_costs.index_unchecked(previous + lane as usize - 1) } + push.gamma;
                        chosen = direction - 1;
                        found = true;
                    }

                    if direction.abs() <= previous_widest {
                        let candidate = unsafe { *path_costs.index_unchecked(previous + lane as usize) };
                        if !found || candidate < best {
                            best = candidate;
                            chosen = direction;
                            found = true;
                        }
                    }

                    if direction < previous_widest {
                        let candidate =
                            unsafe { *path_costs.index_unchecked(previous + lane as usize + 1) } + push.gamma;
                        if !found || candidate < best {
                            best = candidate;
                            chosen = direction + 1;
                        }
                    }

                    path_cost = best + cost;
                    code = (chosen - direction + 1) as u32;
                }
            } else {
                warm = false;
            }

            if masked {
                let lent_slot = push.rows + 2 * field_row;

                if !active && column == 0 {
                    if direction == 0 {
                        path_cost = lent_cost(input, lenders, lent_slot, &shape, 0, 0, &weights, push.nrad);
                    }
                } else if !active && column == 1 {
                    if inside {
                        let slot = lent_slot + 1;
                        path_cost =
                            lent_cost(input, lenders, slot, &shape, 1, direction, &weights, push.nrad);
                    }
                } else if !active {
                    path_cost = unsafe { *path_costs.index_unchecked(previous + lane as usize) };
                    code = copied_code(previous_code, column, push.width, direction, push.mdis);
                }
            }

            unsafe {
                *path_costs.index_unchecked_mut(current + lane as usize) = path_cost;
            }

            if column >= 1 {
                let back_column = column - 1;
                let shift = (back_column % BACKPOINTERS_PER_WORD) * 2;
                word |= code << shift;
                previous_code = code;

                let word_full = back_column % BACKPOINTERS_PER_WORD == BACKPOINTERS_PER_WORD - 1;
                if word_full || back_column + 2 == push.width {
                    let index = (word_start + back_column / BACKPOINTERS_PER_WORD) as usize;
                    unsafe {
                        *backpointers.index_unchecked_mut(index) = word;
                    }
                    word = 0;
                }
            }
        }

        workgroup_memory_barrier_with_group_sync();
        column += 1;
    }
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "Shared 64-lane path search helper binds workgroup state and buffers"
)]
fn path_search_64<const USE_SUBGROUP: bool, const COSTS_LEN: usize>(
    wg_id: UVec3,
    lid: UVec3,
    push: &PathPush,
    masked_flag: u32,
    input: &[f32],
    mclip: &[f32],
    lenders: &mut [i32],
    backpointers: &mut [u32],
    shared_rows: &mut [i32; SHARED_ROWS_LEN],
    path_costs: &mut [f32; COSTS_LEN],
) {
    let field_row = wg_id.y * push.row_stride + wg_id.x;
    if field_row >= push.rows {
        return;
    }

    let masked = masked_flag != 0;
    let lane = lid.x;
    let span = 2 * push.mdis + 1;
    let lane_valid = lane < span;
    let direction = lane as i32 - push.mdis as i32;
    let word_start = (field_row * span + lane) * push.groups;
    let row = plane_row(field_row, push.first_rebuilt);
    let kept = KeptRows::new(row, push.width, push.height);
    let shape = RowShape {
        width: push.width,
        height: push.height,
        first_rebuilt: push.first_rebuilt,
    };
    let weights = CostWeights {
        alpha3: push.alpha3,
        beta: push.beta,
        vertical: push.vertical,
    };

    let mut preload = lane;
    while preload < PRELOAD_COUNT {
        let preload_column = PRELOAD_START + preload as i32;
        load_row_column(input, &kept, push.width, preload_column, shared_rows);
        preload += TILED_THREADS;
    }
    workgroup_memory_barrier_with_group_sync();

    let mask_start = row * push.width;
    let leaving_distance = push.mdis as i32 + 1;
    let mut window = if lane_valid {
        ActiveWindow::new(mclip, mask_start, 0, push.mdis, push.width, masked)
    } else {
        ActiveWindow::new(mclip, mask_start, 0, 0, push.width, false)
    };

    let mut band_sums = BandSums::new();
    let mut warm = false;

    let active_start = 3 * push.rows + field_row * push.active_words;
    let mut active_word = 0i32;

    let mut word = 0u32;
    let mut previous_code = TO_ZERO_CODE;
    let mut prev_path_cost = 0.0f32;

    let mut column = 0u32;
    while column < push.width {
        if column > 0 && (column & 63) == 0 {
            let refill_column = column as i32 + REFILL_OFFSET + lane as i32;
            load_row_column(input, &kept, push.width, refill_column, shared_rows);
            workgroup_memory_barrier_with_group_sync();
        }

        let left_lane = if lane > 0 { lane - 1 } else { 0 };
        let left_prev = if USE_SUBGROUP {
            subgroup_shuffle_f32(prev_path_cost, left_lane)
        } else {
            0.0
        };
        let right_prev = if USE_SUBGROUP {
            subgroup_shuffle_f32(prev_path_cost, (lane + 1).min(TILED_THREADS - 1))
        } else {
            0.0
        };

        if lane_valid {
            let widest = reach(column, push.width, push.mdis);
            let current = (column % 2) as usize * TILED_PATH_HALF;
            let previous = TILED_PATH_HALF - current;
            let inside = direction.abs() <= widest;
            let signed_column = column as i32;
            let entering = signed_column + push.mdis as i32;
            let leaving = signed_column - leaving_distance;
            let active = window.slide(mclip, mask_start, entering, leaving, push.width, masked);

            if masked {
                let bit = column % ACTIVE_PER_WORD;
                if active {
                    active_word |= 1i32 << bit;
                }

                let word_full = bit == ACTIVE_PER_WORD - 1;
                if lane == 0 && (word_full || column + 1 == push.width) {
                    let index = (active_start + column / ACTIVE_PER_WORD) as usize;
                    unsafe {
                        *lenders.index_unchecked_mut(index) = active_word;
                    }
                }

                if word_full {
                    active_word = 0;
                }
            }

            let mut path_cost = 0.0f32;
            let mut code = TO_ZERO_CODE;
            if active && inside {
                if warm {
                    band_sums.slide_lds(shared_rows, signed_column, direction, push.nrad);
                } else {
                    band_sums.fill_lds(shared_rows, signed_column, direction, push.nrad);
                }

                warm = true;

                let bands = band_sums.total(signed_column, direction, push.width);
                let difference = vertical_difference_lds(shared_rows, signed_column, direction);
                let cost = cost_of(bands, difference, direction, &weights);

                if column == 0 {
                    path_cost = cost;
                } else {
                    let previous_widest = reach(column - 1, push.width, push.mdis);
                    let mut best = 0.0f32;
                    let mut chosen = direction;
                    let mut found = false;

                    if direction > -previous_widest {
                        let candidate_base = if USE_SUBGROUP {
                            left_prev
                        } else {
                            unsafe { *path_costs.index_unchecked(previous + lane as usize - 1) }
                        };
                        best = candidate_base + push.gamma;
                        chosen = direction - 1;
                        found = true;
                    }

                    if direction.abs() <= previous_widest {
                        let candidate = if USE_SUBGROUP {
                            prev_path_cost
                        } else {
                            unsafe { *path_costs.index_unchecked(previous + lane as usize) }
                        };
                        if !found || candidate < best {
                            best = candidate;
                            chosen = direction;
                            found = true;
                        }
                    }

                    if direction < previous_widest {
                        let candidate_base = if USE_SUBGROUP {
                            right_prev
                        } else {
                            unsafe { *path_costs.index_unchecked(previous + lane as usize + 1) }
                        };
                        let candidate = candidate_base + push.gamma;
                        if !found || candidate < best {
                            best = candidate;
                            chosen = direction + 1;
                        }
                    }

                    path_cost = best + cost;
                    code = (chosen - direction + 1) as u32;
                }
            } else {
                warm = false;
            }

            if masked {
                let lent_slot = push.rows + 2 * field_row;

                if !active && column == 0 {
                    if direction == 0 {
                        path_cost = lent_cost(input, lenders, lent_slot, &shape, 0, 0, &weights, push.nrad);
                    }
                } else if !active && column == 1 {
                    if inside {
                        let slot = lent_slot + 1;
                        path_cost =
                            lent_cost(input, lenders, slot, &shape, 1, direction, &weights, push.nrad);
                    }
                } else if !active {
                    path_cost = if USE_SUBGROUP {
                        prev_path_cost
                    } else {
                        unsafe { *path_costs.index_unchecked(previous + lane as usize) }
                    };
                    code = copied_code(previous_code, column, push.width, direction, push.mdis);
                }
            }

            if USE_SUBGROUP {
                prev_path_cost = path_cost;
            } else {
                unsafe {
                    *path_costs.index_unchecked_mut(current + lane as usize) = path_cost;
                }
            }

            if column >= 1 {
                let back_column = column - 1;
                let shift = (back_column % BACKPOINTERS_PER_WORD) * 2;
                word |= code << shift;
                previous_code = code;

                let word_full = back_column % BACKPOINTERS_PER_WORD == BACKPOINTERS_PER_WORD - 1;
                if word_full || back_column + 2 == push.width {
                    let index = (word_start + back_column / BACKPOINTERS_PER_WORD) as usize;
                    unsafe {
                        *backpointers.index_unchecked_mut(index) = word;
                    }
                    word = 0;
                }
            }
        }

        if !USE_SUBGROUP {
            workgroup_memory_barrier_with_group_sync();
        }
        column += 1;
    }
}

#[spirv(compute(threads(64)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup state and buffers"
)]
pub fn eedi3_path_w64_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &PathPush,
    #[spirv(spec_constant(id = 0, default = 0))] masked_flag: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] mclip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] lenders: &mut [i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] backpointers: &mut [u32],
    #[spirv(workgroup)] shared_rows: &mut [i32; SHARED_ROWS_LEN],
) {
    let mut unused_costs = [0.0f32; 1];
    path_search_64::<true, 1>(
        wg_id,
        lid,
        push,
        masked_flag,
        input,
        mclip,
        lenders,
        backpointers,
        shared_rows,
        &mut unused_costs,
    );
}

#[spirv(compute(threads(64)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup state and buffers"
)]
pub fn eedi3_path_tiled_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &PathPush,
    #[spirv(spec_constant(id = 0, default = 0))] masked_flag: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] mclip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] lenders: &mut [i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] backpointers: &mut [u32],
    #[spirv(workgroup)] shared_rows: &mut [i32; SHARED_ROWS_LEN],
    #[spirv(workgroup)] path_costs: &mut [f32; TILED_PATH_COSTS_LEN],
) {
    path_search_64::<false, TILED_PATH_COSTS_LEN>(
        wg_id,
        lid,
        push,
        masked_flag,
        input,
        mclip,
        lenders,
        backpointers,
        shared_rows,
        path_costs,
    );
}
