use av_toolbox_shader_common::subgroup::subgroup_shuffle_f32;
use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::{IVec4, UVec3};
use spirv_std::spirv;

use super::mask::ActiveWindow;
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

#[inline(always)]
fn load_row_column_ivec4(
    input: &[f32],
    rows: &KeptRows,
    width: u32,
    column: i32,
    shared_rows: &mut [IVec4; RING_LEN],
) {
    let inside = reflect(column, width);
    let slot = (column as u32 & RING_MASK) as usize;
    let far_above = unsafe { *input.index_unchecked((rows.far_above + inside) as usize) as i32 };
    let above = unsafe { *input.index_unchecked((rows.above + inside) as usize) as i32 };
    let below = unsafe { *input.index_unchecked((rows.below + inside) as usize) as i32 };
    let far_below = unsafe { *input.index_unchecked((rows.far_below + inside) as usize) as i32 };

    unsafe {
        *shared_rows.index_unchecked_mut(slot) = IVec4::new(far_above, above, below, far_below);
    }
}

#[inline(always)]
fn col_diff_ivec4(upper: IVec4, lower: IVec4) -> i32 {
    (upper.x - lower.y).abs() + (upper.y - lower.z).abs() + (upper.z - lower.w).abs()
}

#[inline(always)]
fn band_diffs_at(shared_rows: &[IVec4; RING_LEN], col_offset: i32, direction: i32) -> (i32, i32, i32) {
    let col_m2 =
        unsafe { *shared_rows.index_unchecked(((col_offset - 2 * direction) as u32 & RING_MASK) as usize) };
    let col_m1 =
        unsafe { *shared_rows.index_unchecked(((col_offset - direction) as u32 & RING_MASK) as usize) };
    let col_0 = unsafe { *shared_rows.index_unchecked((col_offset as u32 & RING_MASK) as usize) };
    let col_p1 =
        unsafe { *shared_rows.index_unchecked(((col_offset + direction) as u32 & RING_MASK) as usize) };
    let col_p2 =
        unsafe { *shared_rows.index_unchecked(((col_offset + 2 * direction) as u32 & RING_MASK) as usize) };

    let left = col_diff_ivec4(col_0, col_m2);
    let connection = col_diff_ivec4(col_p1, col_m1);
    let right = col_diff_ivec4(col_p2, col_0);

    (left, connection, right)
}

#[inline(always)]
fn vertical_difference_ivec4(shared_rows: &[IVec4; RING_LEN], column: i32, direction: i32) -> i32 {
    let upper_slot = ((column + direction) as u32 & RING_MASK) as usize;
    let lower_slot = ((column - direction) as u32 & RING_MASK) as usize;
    let centre_slot = (column as u32 & RING_MASK) as usize;
    let above = unsafe { shared_rows.index_unchecked(upper_slot).y };
    let below = unsafe { shared_rows.index_unchecked(lower_slot).z };
    let average = (above + below + 1) >> 1;
    let centre = unsafe { *shared_rows.index_unchecked(centre_slot) };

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
    fn fill_lds(&mut self, shared_rows: &[IVec4; RING_LEN], column: i32, direction: i32, nrad: u32) {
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
    fn slide_lds(&mut self, shared_rows: &[IVec4; RING_LEN], column: i32, direction: i32, nrad: u32) {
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

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "Shared 64-lane path search helper binds workgroup state and buffers"
)]
fn path_search_64<const USE_SUBGROUP: bool, const COSTS_LEN: usize>(
    field_row: u32,
    first_rebuilt: u32,
    lid: UVec3,
    push: &PathPush,
    masked_flag: u32,
    input: &[f32],
    mclip: &[f32],
    lenders: &mut [i32],
    backpointers: &mut [u32],
    shared_rows: &mut [IVec4; RING_LEN],
    path_costs: &mut [f32; COSTS_LEN],
) {
    let masked = masked_flag != 0;
    let lane = lid.x;
    let span = 2 * push.mdis + 1;
    let lane_valid = lane < span;
    let direction = lane as i32 - push.mdis as i32;
    let row_words = field_row * push.groups * span;
    let row = plane_row(field_row, first_rebuilt);
    let kept = KeptRows::new(row, push.width, push.height);
    let shape = RowShape {
        width: push.width,
        height: push.height,
        first_rebuilt,
    };
    let weights = CostWeights {
        alpha3: push.alpha3,
        beta: push.beta,
        vertical: push.vertical,
    };
    let lean_term = weights.beta * direction.abs() as f32;

    let mut preload = lane;
    while preload < PRELOAD_COUNT {
        let preload_column = PRELOAD_START + preload as i32;
        load_row_column_ivec4(input, &kept, push.width, preload_column, shared_rows);
        preload += TILED_THREADS;
    }
    workgroup_memory_barrier_with_group_sync();

    let mask_start = row * push.width;
    let leaving_distance = push.mdis as i32 + 1;
    let mut window = ActiveWindow::new(mclip, mask_start, 0, push.mdis, push.width, masked);

    let mut band_sums = SlidingBands::new();
    let mut warm = false;

    let active_start = 3 * push.rows + field_row * push.active_words;
    let mut active_word = 0i32;

    let mut word = 0u32;
    let mut previous_code = TO_ZERO_CODE;
    let mut prev_path_cost = 0.0f32;

    let left_lane = if lane > 0 { lane - 1 } else { 0 };
    let right_lane = (lane + 1).min(TILED_THREADS - 1);

    let mut column = 0u32;
    while column < push.width {
        if column > 0 && (column & 63) == 0 {
            let refill_column = column as i32 + REFILL_OFFSET + lane as i32;
            load_row_column_ivec4(input, &kept, push.width, refill_column, shared_rows);
            workgroup_memory_barrier_with_group_sync();
        }

        let signed_column = column as i32;
        let entering = signed_column + push.mdis as i32;
        let leaving = signed_column - leaving_distance;
        let active = window.slide(mclip, mask_start, entering, leaving, push.width, masked);

        if masked {
            let bit = column & 31;
            if active {
                active_word |= 1i32 << bit;
            }

            let word_full = bit == 31;
            if lane == 0 && (word_full || column + 1 == push.width) {
                let index = (active_start + (column >> 5)) as usize;
                unsafe {
                    *lenders.index_unchecked_mut(index) = active_word;
                }
            }

            if word_full {
                active_word = 0;
            }
        }

        let left_prev = if USE_SUBGROUP {
            subgroup_shuffle_f32(prev_path_cost, left_lane)
        } else {
            0.0
        };
        let right_prev = if USE_SUBGROUP {
            subgroup_shuffle_f32(prev_path_cost, right_lane)
        } else {
            0.0
        };

        if lane_valid {
            let widest = reach(column, push.width, push.mdis);
            let current = (column & 1) as usize * TILED_PATH_HALF;
            let previous = TILED_PATH_HALF - current;
            let inside = direction.abs() <= widest;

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
                let difference = vertical_difference_ivec4(shared_rows, signed_column, direction);
                let band_term = weights.alpha3 * bands as f32;
                let vertical_term = weights.vertical * difference as f32;
                let partial = band_term + lean_term;
                let cost = partial + vertical_term;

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
                            unsafe { *path_costs.index_unchecked(previous + left_lane as usize) }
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
                            unsafe { *path_costs.index_unchecked(previous + right_lane as usize) }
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
                let shift = (back_column & 15) * 2;
                word |= code << shift;
                previous_code = code;

                let word_full = (back_column & 15) == 15;
                if word_full || back_column + 2 == push.width {
                    let group = back_column >> 4;
                    let index = (row_words + group * span + lane) as usize;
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
    #[spirv(workgroup)] shared_rows: &mut [IVec4; RING_LEN],
) {
    let field_row = wg_id.y * push.row_stride + wg_id.x;
    if field_row >= push.rows {
        return;
    }

    let mut unused_costs = [0.0f32; 1];
    path_search_64::<true, 1>(
        field_row,
        push.first_rebuilt,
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
    #[spirv(workgroup)] shared_rows: &mut [IVec4; RING_LEN],
    #[spirv(workgroup)] path_costs: &mut [f32; TILED_PATH_COSTS_LEN],
) {
    let field_row = wg_id.y * push.row_stride + wg_id.x;
    if field_row >= push.rows {
        return;
    }

    path_search_64::<false, TILED_PATH_COSTS_LEN>(
        field_row,
        push.first_rebuilt,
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
    #[spirv(workgroup)] shared_rows: &mut [IVec4; RING_LEN],
) {
    let wg_linear = wg_id.y * push.row_stride + wg_id.x;
    if wg_linear >= 2 * push.rows {
        return;
    }

    let path_push = push.as_path_push();
    let mut unused_costs = [0.0f32; 1];

    if wg_linear < push.rows {
        path_search_64::<true, 1>(
            wg_linear,
            push.first_rebuilt,
            lid,
            &path_push,
            masked_flag,
            input,
            mclip,
            lenders,
            backpointers,
            shared_rows,
            &mut unused_costs,
        );
    } else {
        path_search_64::<true, 1>(
            wg_linear - push.rows,
            push.other_first_rebuilt,
            lid,
            &path_push,
            masked_flag,
            input,
            mclip,
            other_lenders,
            other_backpointers,
            shared_rows,
            &mut unused_costs,
        );
    }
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
    #[spirv(workgroup)] shared_rows: &mut [IVec4; RING_LEN],
    #[spirv(workgroup)] path_costs: &mut [f32; TILED_PATH_COSTS_LEN],
) {
    let wg_linear = wg_id.y * push.row_stride + wg_id.x;
    if wg_linear >= 2 * push.rows {
        return;
    }

    let path_push = push.as_path_push();

    if wg_linear < push.rows {
        path_search_64::<false, TILED_PATH_COSTS_LEN>(
            wg_linear,
            push.first_rebuilt,
            lid,
            &path_push,
            masked_flag,
            input,
            mclip,
            lenders,
            backpointers,
            shared_rows,
            path_costs,
        );
    } else {
        path_search_64::<false, TILED_PATH_COSTS_LEN>(
            wg_linear - push.rows,
            push.other_first_rebuilt,
            lid,
            &path_push,
            masked_flag,
            input,
            mclip,
            other_lenders,
            other_backpointers,
            shared_rows,
            path_costs,
        );
    }
}
