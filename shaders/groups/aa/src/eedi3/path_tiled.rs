use av_toolbox_shader_common::subgroup::subgroup_shuffle_f32;
use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::{IVec4, UVec2, UVec3};
use spirv_std::spirv;

use super::path::{CostWeights, KeptRows, PathPush, RowShape, bands_along, copied_code, lent_cost, reach};
use super::{TO_ZERO_CODE, plane_row, reflect};

const TILED_THREADS: u32 = 64;
const TILED_PATH_HALF: usize = TILED_THREADS as usize;
const TILED_PATH_COSTS_LEN: usize = 2 * TILED_PATH_HALF;
const RING_LEN: usize = 256;
const RING_MASK: u32 = (RING_LEN - 1) as u32;
const PRELOAD_START: i32 = -66;
const PRELOAD_COUNT: u32 = 195;
const REFILL_OFFSET: i32 = 65;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct PathBothPush {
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
    pub other_first_rebuilt: u32,
}

impl PathBothPush {
    #[inline(always)]
    fn as_path_push(&self) -> PathPush {
        PathPush {
            rows: self.rows,
            row_stride: self.row_stride,
            width: self.width,
            groups: self.groups,
            active_words: self.active_words,
            height: self.height,
            first_rebuilt: self.first_rebuilt,
            mdis: self.mdis,
            nrad: self.nrad,
            alpha3: self.alpha3,
            beta: self.beta,
            vertical: self.vertical,
            gamma: self.gamma,
        }
    }
}

trait PackedRows {
    fn store_col(&mut self, slot: usize, far_above: i32, above: i32, below: i32, far_below: i32);
    fn load_col(&self, slot: usize) -> IVec4;
    fn load_above(&self, slot: usize) -> i32;
    fn load_below(&self, slot: usize) -> i32;
}

impl PackedRows for [UVec2; RING_LEN] {
    #[inline(always)]
    fn store_col(&mut self, slot: usize, far_above: i32, above: i32, below: i32, far_below: i32) {
        let packed_x = (far_above as u32 & 0xffff) | ((above as u32 & 0xffff) << 16);
        let packed_y = (below as u32 & 0xffff) | ((far_below as u32 & 0xffff) << 16);
        unsafe {
            *self.index_unchecked_mut(slot) = UVec2::new(packed_x, packed_y);
        }
    }

    #[inline(always)]
    fn load_col(&self, slot: usize) -> IVec4 {
        let packed = unsafe { *self.index_unchecked(slot) };
        IVec4::new(
            (packed.x & 0xffff) as i32,
            (packed.x >> 16) as i32,
            (packed.y & 0xffff) as i32,
            (packed.y >> 16) as i32,
        )
    }

    #[inline(always)]
    fn load_above(&self, slot: usize) -> i32 {
        let packed = unsafe { *self.index_unchecked(slot) };
        (packed.x >> 16) as i32
    }

    #[inline(always)]
    fn load_below(&self, slot: usize) -> i32 {
        let packed = unsafe { *self.index_unchecked(slot) };
        (packed.y & 0xffff) as i32
    }
}

impl PackedRows for [u32; RING_LEN] {
    #[inline(always)]
    fn store_col(&mut self, slot: usize, far_above: i32, above: i32, below: i32, far_below: i32) {
        let packed = (far_above as u32 & 0xff)
            | ((above as u32 & 0xff) << 8)
            | ((below as u32 & 0xff) << 16)
            | ((far_below as u32 & 0xff) << 24);
        unsafe {
            *self.index_unchecked_mut(slot) = packed;
        }
    }

    #[inline(always)]
    fn load_col(&self, slot: usize) -> IVec4 {
        let packed = unsafe { *self.index_unchecked(slot) };
        IVec4::new(
            (packed & 0xff) as i32,
            ((packed >> 8) & 0xff) as i32,
            ((packed >> 16) & 0xff) as i32,
            (packed >> 24) as i32,
        )
    }

    #[inline(always)]
    fn load_above(&self, slot: usize) -> i32 {
        let packed = unsafe { *self.index_unchecked(slot) };
        ((packed >> 8) & 0xff) as i32
    }

    #[inline(always)]
    fn load_below(&self, slot: usize) -> i32 {
        let packed = unsafe { *self.index_unchecked(slot) };
        ((packed >> 16) & 0xff) as i32
    }
}

struct RowContext {
    field_row: u32,
    lane: u32,
    span: u32,
    lane_valid: bool,
    direction: i32,
    row_words: u32,
    active_start: u32,
    mask_start: u32,
    kept: KeptRows,
    shape: RowShape,
    weights: CostWeights,
    lean_term: f32,
    masked: bool,
    nrad: u32,
}

trait PathOutputs {
    fn write_lender(&mut self, index: usize, value: i32);
    fn write_backpointer(&mut self, index: usize, value: u32);
    fn lent_cost(&self, input: &[f32], slot: u32, ctx: &RowContext, col: i32, dir: i32) -> f32;
}

struct SingleOutputs<'a> {
    lenders: &'a mut [i32],
    backpointers: &'a mut [u32],
}

impl PathOutputs for SingleOutputs<'_> {
    #[inline(always)]
    fn write_lender(&mut self, index: usize, value: i32) {
        unsafe { *self.lenders.index_unchecked_mut(index) = value };
    }

    #[inline(always)]
    fn write_backpointer(&mut self, index: usize, value: u32) {
        unsafe { *self.backpointers.index_unchecked_mut(index) = value };
    }

    #[inline(always)]
    fn lent_cost(&self, input: &[f32], slot: u32, ctx: &RowContext, col: i32, dir: i32) -> f32 {
        lent_cost(
            input,
            self.lenders,
            slot,
            &ctx.shape,
            col,
            dir,
            &ctx.weights,
            ctx.nrad,
        )
    }
}

struct BothOutputs<'a> {
    lenders: &'a mut [i32],
    backpointers: &'a mut [u32],
    other_lenders: &'a mut [i32],
    other_backpointers: &'a mut [u32],
    is_other: bool,
}

impl PathOutputs for BothOutputs<'_> {
    #[inline(always)]
    fn write_lender(&mut self, index: usize, value: i32) {
        if self.is_other {
            unsafe { *self.other_lenders.index_unchecked_mut(index) = value };
        } else {
            unsafe { *self.lenders.index_unchecked_mut(index) = value };
        }
    }

    #[inline(always)]
    fn write_backpointer(&mut self, index: usize, value: u32) {
        if self.is_other {
            unsafe { *self.other_backpointers.index_unchecked_mut(index) = value };
        } else {
            unsafe { *self.backpointers.index_unchecked_mut(index) = value };
        }
    }

    #[inline(always)]
    fn lent_cost(&self, input: &[f32], slot: u32, ctx: &RowContext, col: i32, dir: i32) -> f32 {
        if self.is_other {
            lent_cost(
                input,
                self.other_lenders,
                slot,
                &ctx.shape,
                col,
                dir,
                &ctx.weights,
                ctx.nrad,
            )
        } else {
            lent_cost(
                input,
                self.lenders,
                slot,
                &ctx.shape,
                col,
                dir,
                &ctx.weights,
                ctx.nrad,
            )
        }
    }
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "Ring buffer refill helper")]
fn load_ring_column<R: PackedRows>(
    input: &[f32],
    mclip: &[f32],
    rows: &KeptRows,
    mask_start: u32,
    width: u32,
    column: i32,
    masked: bool,
    shared_rows: &mut R,
    shared_mclip: &mut [u32; RING_LEN],
) {
    let inside = reflect(column, width);
    let slot = (column as u32 & RING_MASK) as usize;
    let far_above = unsafe { *input.index_unchecked((rows.far_above + inside) as usize) as i32 };
    let above = unsafe { *input.index_unchecked((rows.above + inside) as usize) as i32 };
    let below = unsafe { *input.index_unchecked((rows.below + inside) as usize) as i32 };
    let far_below = unsafe { *input.index_unchecked((rows.far_below + inside) as usize) as i32 };
    shared_rows.store_col(slot, far_above, above, below, far_below);

    if masked {
        let flag = if column >= 0 && column < width as i32 {
            let value = unsafe { *mclip.index_unchecked((mask_start + column as u32) as usize) };
            u32::from(value != 0.0)
        } else {
            0
        };
        unsafe {
            *shared_mclip.index_unchecked_mut(slot) = flag;
        }
    }
}

#[inline(always)]
fn col_diff_ivec4(upper: IVec4, lower: IVec4) -> i32 {
    (upper.x - lower.y).abs() + (upper.y - lower.z).abs() + (upper.z - lower.w).abs()
}

#[inline(always)]
fn band_diffs_at<R: PackedRows>(shared_rows: &R, col_offset: i32, direction: i32) -> (i32, i32, i32) {
    let col_m2 = shared_rows.load_col(((col_offset - 2 * direction) as u32 & RING_MASK) as usize);
    let col_m1 = shared_rows.load_col(((col_offset - direction) as u32 & RING_MASK) as usize);
    let col_0 = shared_rows.load_col((col_offset as u32 & RING_MASK) as usize);
    let col_p1 = shared_rows.load_col(((col_offset + direction) as u32 & RING_MASK) as usize);
    let col_p2 = shared_rows.load_col(((col_offset + 2 * direction) as u32 & RING_MASK) as usize);

    let left = col_diff_ivec4(col_0, col_m2);
    let connection = col_diff_ivec4(col_p1, col_m1);
    let right = col_diff_ivec4(col_p2, col_0);

    (left, connection, right)
}

#[inline(always)]
fn band_total_at<R: PackedRows>(shared_rows: &R, col_offset: i32, direction: i32) -> i32 {
    let (left, connection, right) = band_diffs_at(shared_rows, col_offset, direction);
    left + connection + right
}

#[inline(always)]
fn vertical_difference_packed<R: PackedRows>(shared_rows: &R, column: i32, direction: i32) -> i32 {
    let upper_slot = ((column + direction) as u32 & RING_MASK) as usize;
    let lower_slot = ((column - direction) as u32 & RING_MASK) as usize;
    let centre_slot = (column as u32 & RING_MASK) as usize;
    let above = shared_rows.load_above(upper_slot);
    let below = shared_rows.load_below(lower_slot);
    let average = (above + below + 1) >> 1;
    let centre = shared_rows.load_col(centre_slot);

    (centre.y - average).abs() + (centre.z - average).abs()
}

#[derive(Copy, Clone)]
struct SlidingBands {
    left: i32,
    connection: i32,
    right: i32,
}

impl SlidingBands {
    #[inline(always)]
    fn new() -> Self {
        Self {
            left: 0,
            connection: 0,
            right: 0,
        }
    }

    #[inline(always)]
    fn fill_lds<R: PackedRows>(&mut self, shared_rows: &R, column: i32, direction: i32, nrad: u32) {
        let mut left_total = 0i32;
        let mut connection_total = 0i32;
        let mut right_total = 0i32;
        let window = 2 * nrad + 1;

        let mut step = 0u32;
        while step < window {
            let tap = step as i32 - nrad as i32;
            let (left, connection, right) = band_diffs_at(shared_rows, column + tap, direction);
            left_total += left;
            connection_total += connection;
            right_total += right;
            step += 1;
        }

        self.left = left_total;
        self.connection = connection_total;
        self.right = right_total;
    }

    #[inline(always)]
    fn slide_lds<R: PackedRows>(&mut self, shared_rows: &R, column: i32, direction: i32, nrad: u32) {
        if nrad == 0 {
            let (left, connection, right) = band_diffs_at(shared_rows, column, direction);
            self.left = left;
            self.connection = connection;
            self.right = right;
        } else {
            let radius = nrad as i32;
            let (enter_left, enter_connection, enter_right) =
                band_diffs_at(shared_rows, column + radius, direction);
            let (leave_left, leave_connection, leave_right) =
                band_diffs_at(shared_rows, column - radius - 1, direction);
            self.left += enter_left - leave_left;
            self.connection += enter_connection - leave_connection;
            self.right += enter_right - leave_right;
        }
    }

    #[inline(always)]
    fn total(&self, column: i32, direction: i32, width: u32) -> i32 {
        bands_along(self.connection, self.left, self.right, column, direction, width)
    }
}

struct SearchState {
    band_sums: SlidingBands,
    warm: bool,
    set_nearby: u32,
    active_word: i32,
    word: u32,
    previous_code: u32,
    prev_path_cost: f32,
}

#[inline(always)]
fn step_active_mask<O: PathOutputs>(
    column: u32,
    push: &PathPush,
    leaving_distance: i32,
    ctx: &RowContext,
    shared_mclip: &[u32; RING_LEN],
    outputs: &mut O,
    state: &mut SearchState,
) -> bool {
    if !ctx.masked {
        return true;
    }

    let signed_column = column as i32;
    let entering = signed_column + push.mdis as i32;
    let leaving = signed_column - leaving_distance;
    let entered = unsafe { *shared_mclip.index_unchecked((entering as u32 & RING_MASK) as usize) };
    let left = unsafe { *shared_mclip.index_unchecked((leaving as u32 & RING_MASK) as usize) };
    state.set_nearby = state.set_nearby + entered - left;
    let active = state.set_nearby > 0;

    let bit = column & 31;
    if active {
        state.active_word |= 1i32 << bit;
    }

    let word_full = bit == 31;
    if ctx.lane == 0 && (word_full || column + 1 == push.width) {
        let index = (ctx.active_start + (column >> 5)) as usize;
        outputs.write_lender(index, state.active_word);
    }

    if word_full {
        state.active_word = 0;
    }

    active
}

#[inline(always)]
fn push_backpointer<O: PathOutputs>(
    column: u32,
    width: u32,
    ctx: &RowContext,
    code: u32,
    check_tail: bool,
    outputs: &mut O,
    state: &mut SearchState,
) {
    let back_column = column - 1;
    let shift = (back_column & 15) * 2;
    state.word |= code << shift;
    state.previous_code = code;

    let word_full = (back_column & 15) == 15;
    if word_full || (check_tail && back_column + 2 == width) {
        let group = back_column >> 4;
        let index = (ctx.row_words + group * ctx.span + ctx.lane) as usize;
        outputs.write_backpointer(index, state.word);
        state.word = 0;
    }
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "General column range helper for 64-lane path search"
)]
fn run_general_columns<R: PackedRows, O: PathOutputs, const USE_SUBGROUP: bool, const COSTS_LEN: usize>(
    start_column: u32,
    end_column: u32,
    ctx: &RowContext,
    push: &PathPush,
    input: &[f32],
    mclip: &[f32],
    outputs: &mut O,
    shared_rows: &mut R,
    shared_mclip: &mut [u32; RING_LEN],
    path_costs: &mut [f32; COSTS_LEN],
    state: &mut SearchState,
) {
    let leaving_distance = push.mdis as i32 + 1;
    let left_lane = if ctx.lane > 0 { ctx.lane - 1 } else { 0 };
    let right_lane = (ctx.lane + 1).min(TILED_THREADS - 1);

    let mut column = start_column;
    while column < end_column {
        if column > 0 && (column & 63) == 0 {
            let refill_column = column as i32 + REFILL_OFFSET + ctx.lane as i32;
            load_ring_column(
                input,
                mclip,
                &ctx.kept,
                ctx.mask_start,
                push.width,
                refill_column,
                ctx.masked,
                shared_rows,
                shared_mclip,
            );
            workgroup_memory_barrier_with_group_sync();
        }

        let signed_column = column as i32;
        let active = step_active_mask(column, push, leaving_distance, ctx, shared_mclip, outputs, state);

        if !active && column >= 2 {
            state.warm = false;
            if ctx.lane_valid {
                if !USE_SUBGROUP {
                    let current = (column & 1) as usize * TILED_PATH_HALF;
                    let previous = TILED_PATH_HALF - current;
                    let prev_cost = unsafe { *path_costs.index_unchecked(previous + ctx.lane as usize) };
                    unsafe { *path_costs.index_unchecked_mut(current + ctx.lane as usize) = prev_cost };
                }

                let code = copied_code(state.previous_code, column, push.width, ctx.direction, push.mdis);
                push_backpointer(column, push.width, ctx, code, true, outputs, state);
            }
        } else {
            let left_prev = if USE_SUBGROUP {
                subgroup_shuffle_f32(state.prev_path_cost, left_lane)
            } else {
                0.0
            };
            let right_prev = if USE_SUBGROUP {
                subgroup_shuffle_f32(state.prev_path_cost, right_lane)
            } else {
                0.0
            };

            if ctx.lane_valid {
                let widest = reach(column, push.width, push.mdis);
                let current = (column & 1) as usize * TILED_PATH_HALF;
                let previous = TILED_PATH_HALF - current;
                let inside = ctx.direction.abs() <= widest;

                let mut path_cost = 0.0f32;
                let mut code = TO_ZERO_CODE;
                if active && inside {
                    if state.warm {
                        state
                            .band_sums
                            .slide_lds(shared_rows, signed_column, ctx.direction, push.nrad);
                    } else {
                        state
                            .band_sums
                            .fill_lds(shared_rows, signed_column, ctx.direction, push.nrad);
                    }

                    state.warm = true;

                    let bands = state.band_sums.total(signed_column, ctx.direction, push.width);
                    let difference = vertical_difference_packed(shared_rows, signed_column, ctx.direction);
                    let band_term = ctx.weights.alpha3 * bands as f32;
                    let vertical_term = ctx.weights.vertical * difference as f32;
                    let partial = band_term + ctx.lean_term;
                    let cost = partial + vertical_term;

                    if column == 0 {
                        path_cost = cost;
                    } else {
                        let previous_widest = reach(column - 1, push.width, push.mdis);
                        let mut best = 0.0f32;
                        let mut chosen = ctx.direction;
                        let mut found = false;

                        if ctx.direction > -previous_widest {
                            let candidate_base = if USE_SUBGROUP {
                                left_prev
                            } else {
                                unsafe { *path_costs.index_unchecked(previous + left_lane as usize) }
                            };
                            best = candidate_base + push.gamma;
                            chosen = ctx.direction - 1;
                            found = true;
                        }

                        if ctx.direction.abs() <= previous_widest {
                            let candidate = if USE_SUBGROUP {
                                state.prev_path_cost
                            } else {
                                unsafe { *path_costs.index_unchecked(previous + ctx.lane as usize) }
                            };
                            if !found || candidate < best {
                                best = candidate;
                                chosen = ctx.direction;
                                found = true;
                            }
                        }

                        if ctx.direction < previous_widest {
                            let candidate_base = if USE_SUBGROUP {
                                right_prev
                            } else {
                                unsafe { *path_costs.index_unchecked(previous + right_lane as usize) }
                            };
                            let candidate = candidate_base + push.gamma;
                            if !found || candidate < best {
                                best = candidate;
                                chosen = ctx.direction + 1;
                            }
                        }

                        path_cost = best + cost;
                        code = (chosen - ctx.direction + 1) as u32;
                    }
                } else {
                    state.warm = false;
                }

                if ctx.masked && !active {
                    let lent_slot = push.rows + 2 * ctx.field_row;

                    if column == 0 {
                        if ctx.direction == 0 {
                            path_cost = outputs.lent_cost(input, lent_slot, ctx, 0, 0);
                        }
                    } else if inside {
                        let slot = lent_slot + 1;
                        path_cost = outputs.lent_cost(input, slot, ctx, 1, ctx.direction);
                    }
                }

                if USE_SUBGROUP {
                    state.prev_path_cost = path_cost;
                } else {
                    unsafe { *path_costs.index_unchecked_mut(current + ctx.lane as usize) = path_cost };
                }

                if column >= 1 {
                    push_backpointer(column, push.width, ctx, code, true, outputs, state);
                }
            }
        }

        if !USE_SUBGROUP {
            workgroup_memory_barrier_with_group_sync();
        }
        column += 1;
    }
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "Shared 64-lane path search helper binds workgroup state and buffers"
)]
fn path_search_64<R: PackedRows, O: PathOutputs, const USE_SUBGROUP: bool, const COSTS_LEN: usize>(
    field_row: u32,
    first_rebuilt: u32,
    lid: UVec3,
    push: &PathPush,
    masked_flag: u32,
    input: &[f32],
    mclip: &[f32],
    outputs: &mut O,
    shared_rows: &mut R,
    shared_mclip: &mut [u32; RING_LEN],
    path_costs: &mut [f32; COSTS_LEN],
) {
    let masked = masked_flag != 0;
    let lane = lid.x;
    let span = 2 * push.mdis + 1;
    let direction = lane as i32 - push.mdis as i32;
    let row = plane_row(field_row, first_rebuilt);
    let weights = CostWeights {
        alpha3: push.alpha3,
        beta: push.beta,
        vertical: push.vertical,
    };
    let ctx = RowContext {
        field_row,
        lane,
        span,
        lane_valid: lane < span,
        direction,
        row_words: field_row * push.groups * span,
        active_start: 3 * push.rows + field_row * push.active_words,
        mask_start: row * push.width,
        kept: KeptRows::new(row, push.width, push.height),
        shape: RowShape {
            width: push.width,
            height: push.height,
            first_rebuilt,
        },
        weights,
        lean_term: weights.beta * direction.abs() as f32,
        masked,
        nrad: push.nrad,
    };

    let mut preload = lane;
    while preload < PRELOAD_COUNT {
        let preload_column = PRELOAD_START + preload as i32;
        load_ring_column(
            input,
            mclip,
            &ctx.kept,
            ctx.mask_start,
            push.width,
            preload_column,
            masked,
            shared_rows,
            shared_mclip,
        );
        preload += TILED_THREADS;
    }
    workgroup_memory_barrier_with_group_sync();

    let mut set_nearby = 0u32;
    if masked {
        let mut step = 0u32;
        while step < push.mdis {
            set_nearby += unsafe { *shared_mclip.index_unchecked((step & RING_MASK) as usize) };
            step += 1;
        }
    }

    let mut state = SearchState {
        band_sums: SlidingBands::new(),
        warm: false,
        set_nearby,
        active_word: 0,
        word: 0,
        previous_code: TO_ZERO_CODE,
        prev_path_cost: 0.0,
    };

    let fast_interior = push.nrad == 2 && push.mdis >= 1 && push.width > 4 * push.mdis + 2;
    let left_end = if fast_interior { 2 * push.mdis } else { push.width };

    run_general_columns::<R, O, USE_SUBGROUP, COSTS_LEN>(
        0,
        left_end,
        &ctx,
        push,
        input,
        mclip,
        outputs,
        shared_rows,
        shared_mclip,
        path_costs,
        &mut state,
    );

    if fast_interior {
        let interior_start = left_end;
        let interior_end = push.width - 2 * push.mdis;
        let leaving_distance = push.mdis as i32 + 1;
        let left_lane = if lane > 0 { lane - 1 } else { 0 };
        let right_lane = (lane + 1).min(TILED_THREADS - 1);
        let has_left = lane > 0;
        let has_right = lane + 1 < span;

        let mut s0 = 0i32;
        let mut s1 = 0i32;
        let mut s2 = 0i32;
        let mut s3 = 0i32;
        let mut s4 = 0i32;
        let mut band_total = 0i32;
        let mut fast_warm = false;

        let mut column = interior_start;
        while column < interior_end {
            if (column & 63) == 0 {
                let refill_column = column as i32 + REFILL_OFFSET + lane as i32;
                load_ring_column(
                    input,
                    mclip,
                    &ctx.kept,
                    ctx.mask_start,
                    push.width,
                    refill_column,
                    masked,
                    shared_rows,
                    shared_mclip,
                );
                workgroup_memory_barrier_with_group_sync();
            }

            let signed_column = column as i32;
            let active = step_active_mask(
                column,
                push,
                leaving_distance,
                &ctx,
                shared_mclip,
                outputs,
                &mut state,
            );

            if !active {
                fast_warm = false;
                if ctx.lane_valid {
                    if !USE_SUBGROUP {
                        let current = (column & 1) as usize * TILED_PATH_HALF;
                        let previous = TILED_PATH_HALF - current;
                        let prev_cost = unsafe { *path_costs.index_unchecked(previous + lane as usize) };
                        unsafe { *path_costs.index_unchecked_mut(current + lane as usize) = prev_cost };
                    }

                    let code = copied_code(state.previous_code, column, push.width, direction, push.mdis);
                    push_backpointer(column, push.width, &ctx, code, false, outputs, &mut state);
                }
            } else {
                let left_prev = if USE_SUBGROUP {
                    subgroup_shuffle_f32(state.prev_path_cost, left_lane)
                } else {
                    0.0
                };
                let right_prev = if USE_SUBGROUP {
                    subgroup_shuffle_f32(state.prev_path_cost, right_lane)
                } else {
                    0.0
                };

                if ctx.lane_valid {
                    if fast_warm {
                        let enter = band_total_at(shared_rows, signed_column + 2, direction);
                        band_total += enter - s0;
                        s0 = s1;
                        s1 = s2;
                        s2 = s3;
                        s3 = s4;
                        s4 = enter;
                    } else {
                        s0 = band_total_at(shared_rows, signed_column - 2, direction);
                        s1 = band_total_at(shared_rows, signed_column - 1, direction);
                        s2 = band_total_at(shared_rows, signed_column, direction);
                        s3 = band_total_at(shared_rows, signed_column + 1, direction);
                        s4 = band_total_at(shared_rows, signed_column + 2, direction);
                        band_total = s0 + s1 + s2 + s3 + s4;
                        fast_warm = true;
                    }

                    let difference = vertical_difference_packed(shared_rows, signed_column, direction);
                    let band_term = weights.alpha3 * band_total as f32;
                    let vertical_term = weights.vertical * difference as f32;
                    let partial = band_term + ctx.lean_term;
                    let cost = partial + vertical_term;

                    let current = (column & 1) as usize * TILED_PATH_HALF;
                    let previous = TILED_PATH_HALF - current;

                    let center_prev = if USE_SUBGROUP {
                        state.prev_path_cost
                    } else {
                        unsafe { *path_costs.index_unchecked(previous + lane as usize) }
                    };
                    let mut best = center_prev;
                    let mut chosen = direction;

                    if has_left {
                        let left_base = if USE_SUBGROUP {
                            left_prev
                        } else {
                            unsafe { *path_costs.index_unchecked(previous + left_lane as usize) }
                        };
                        let left_cand = left_base + push.gamma;
                        if left_cand <= best {
                            best = left_cand;
                            chosen = direction - 1;
                        }
                    }

                    if has_right {
                        let right_base = if USE_SUBGROUP {
                            right_prev
                        } else {
                            unsafe { *path_costs.index_unchecked(previous + right_lane as usize) }
                        };
                        let right_cand = right_base + push.gamma;
                        if right_cand < best {
                            best = right_cand;
                            chosen = direction + 1;
                        }
                    }

                    let path_cost = best + cost;
                    let code = (chosen - direction + 1) as u32;

                    if USE_SUBGROUP {
                        state.prev_path_cost = path_cost;
                    } else {
                        unsafe { *path_costs.index_unchecked_mut(current + lane as usize) = path_cost };
                    }

                    push_backpointer(column, push.width, &ctx, code, false, outputs, &mut state);
                }
            }

            if !USE_SUBGROUP {
                workgroup_memory_barrier_with_group_sync();
            }
            column += 1;
        }

        state.warm = false;
        run_general_columns::<R, O, USE_SUBGROUP, COSTS_LEN>(
            interior_end,
            push.width,
            &ctx,
            push,
            input,
            mclip,
            outputs,
            shared_rows,
            shared_mclip,
            path_costs,
            &mut state,
        );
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
    #[spirv(workgroup)] shared_rows: &mut [UVec2; RING_LEN],
    #[spirv(workgroup)] shared_mclip: &mut [u32; RING_LEN],
) {
    let field_row = wg_id.y * push.row_stride + wg_id.x;
    if field_row >= push.rows {
        return;
    }

    let mut outputs = SingleOutputs {
        lenders,
        backpointers,
    };
    let mut unused_costs = [0.0f32; 1];
    path_search_64::<[UVec2; RING_LEN], SingleOutputs<'_>, true, 1>(
        field_row,
        push.first_rebuilt,
        lid,
        push,
        masked_flag,
        input,
        mclip,
        &mut outputs,
        shared_rows,
        shared_mclip,
        &mut unused_costs,
    );
}

#[spirv(compute(threads(64)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup state and buffers"
)]
pub fn eedi3_path_w64_u8_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &PathPush,
    #[spirv(spec_constant(id = 0, default = 0))] masked_flag: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] mclip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] lenders: &mut [i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] backpointers: &mut [u32],
    #[spirv(workgroup)] shared_rows: &mut [u32; RING_LEN],
    #[spirv(workgroup)] shared_mclip: &mut [u32; RING_LEN],
) {
    let field_row = wg_id.y * push.row_stride + wg_id.x;
    if field_row >= push.rows {
        return;
    }

    let mut outputs = SingleOutputs {
        lenders,
        backpointers,
    };
    let mut unused_costs = [0.0f32; 1];
    path_search_64::<[u32; RING_LEN], SingleOutputs<'_>, true, 1>(
        field_row,
        push.first_rebuilt,
        lid,
        push,
        masked_flag,
        input,
        mclip,
        &mut outputs,
        shared_rows,
        shared_mclip,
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
    #[spirv(workgroup)] shared_rows: &mut [UVec2; RING_LEN],
    #[spirv(workgroup)] shared_mclip: &mut [u32; RING_LEN],
    #[spirv(workgroup)] path_costs: &mut [f32; TILED_PATH_COSTS_LEN],
) {
    let field_row = wg_id.y * push.row_stride + wg_id.x;
    if field_row >= push.rows {
        return;
    }

    let mut outputs = SingleOutputs {
        lenders,
        backpointers,
    };
    path_search_64::<[UVec2; RING_LEN], SingleOutputs<'_>, false, TILED_PATH_COSTS_LEN>(
        field_row,
        push.first_rebuilt,
        lid,
        push,
        masked_flag,
        input,
        mclip,
        &mut outputs,
        shared_rows,
        shared_mclip,
        path_costs,
    );
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "Shared paired-field path search helper")]
fn path_search_both_64<R: PackedRows, const USE_SUBGROUP: bool, const COSTS_LEN: usize>(
    wg_id: UVec3,
    lid: UVec3,
    push: &PathBothPush,
    masked_flag: u32,
    input: &[f32],
    mclip: &[f32],
    lenders: &mut [i32],
    backpointers: &mut [u32],
    other_lenders: &mut [i32],
    other_backpointers: &mut [u32],
    shared_rows: &mut R,
    shared_mclip: &mut [u32; RING_LEN],
    path_costs: &mut [f32; COSTS_LEN],
) {
    let wg_linear = wg_id.y * push.row_stride + wg_id.x;
    if wg_linear >= 2 * push.rows {
        return;
    }

    let is_other = wg_linear >= push.rows;
    let field_row = if is_other {
        wg_linear - push.rows
    } else {
        wg_linear
    };
    let first_rebuilt = if is_other {
        push.other_first_rebuilt
    } else {
        push.first_rebuilt
    };
    let path_push = push.as_path_push();
    let mut outputs = BothOutputs {
        lenders,
        backpointers,
        other_lenders,
        other_backpointers,
        is_other,
    };

    path_search_64::<R, BothOutputs<'_>, USE_SUBGROUP, COSTS_LEN>(
        field_row,
        first_rebuilt,
        lid,
        &path_push,
        masked_flag,
        input,
        mclip,
        &mut outputs,
        shared_rows,
        shared_mclip,
        path_costs,
    );
}

#[spirv(compute(threads(64)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup state and buffers"
)]
pub fn eedi3_path_both_w64_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &PathBothPush,
    #[spirv(spec_constant(id = 0, default = 0))] masked_flag: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] mclip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] lenders: &mut [i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] backpointers: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] other_lenders: &mut [i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] other_backpointers: &mut [u32],
    #[spirv(workgroup)] shared_rows: &mut [UVec2; RING_LEN],
    #[spirv(workgroup)] shared_mclip: &mut [u32; RING_LEN],
) {
    let mut unused_costs = [0.0f32; 1];
    path_search_both_64::<[UVec2; RING_LEN], true, 1>(
        wg_id,
        lid,
        push,
        masked_flag,
        input,
        mclip,
        lenders,
        backpointers,
        other_lenders,
        other_backpointers,
        shared_rows,
        shared_mclip,
        &mut unused_costs,
    );
}

#[spirv(compute(threads(64)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup state and buffers"
)]
pub fn eedi3_path_both_w64_u8_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &PathBothPush,
    #[spirv(spec_constant(id = 0, default = 0))] masked_flag: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] mclip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] lenders: &mut [i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] backpointers: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] other_lenders: &mut [i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] other_backpointers: &mut [u32],
    #[spirv(workgroup)] shared_rows: &mut [u32; RING_LEN],
    #[spirv(workgroup)] shared_mclip: &mut [u32; RING_LEN],
) {
    let mut unused_costs = [0.0f32; 1];
    path_search_both_64::<[u32; RING_LEN], true, 1>(
        wg_id,
        lid,
        push,
        masked_flag,
        input,
        mclip,
        lenders,
        backpointers,
        other_lenders,
        other_backpointers,
        shared_rows,
        shared_mclip,
        &mut unused_costs,
    );
}

#[spirv(compute(threads(64)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup state and buffers"
)]
pub fn eedi3_path_both_tiled_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &PathBothPush,
    #[spirv(spec_constant(id = 0, default = 0))] masked_flag: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] mclip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] lenders: &mut [i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] backpointers: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] other_lenders: &mut [i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] other_backpointers: &mut [u32],
    #[spirv(workgroup)] shared_rows: &mut [UVec2; RING_LEN],
    #[spirv(workgroup)] shared_mclip: &mut [u32; RING_LEN],
    #[spirv(workgroup)] path_costs: &mut [f32; TILED_PATH_COSTS_LEN],
) {
    path_search_both_64::<[UVec2; RING_LEN], false, TILED_PATH_COSTS_LEN>(
        wg_id,
        lid,
        push,
        masked_flag,
        input,
        mclip,
        lenders,
        backpointers,
        other_lenders,
        other_backpointers,
        shared_rows,
        shared_mclip,
        path_costs,
    );
}
