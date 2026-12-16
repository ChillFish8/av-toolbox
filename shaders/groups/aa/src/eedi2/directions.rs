use av_toolbox_shader_common::border::clamp_index;
use spirv_std::arch::{
    IndexUnchecked,
    atomic_load,
    atomic_or,
    atomic_store,
    workgroup_memory_barrier_with_group_sync,
};
use spirv_std::glam::UVec3;
use spirv_std::memory::{Scope, Semantics};
use spirv_std::spirv;

use super::field_sample;
use super::votes::{
    MISSING_SENTINEL,
    MapScale,
    consensus_9,
    expand_vote_8,
    filter_vote_9,
    round_average,
    sort_5,
};

const TWO_ABOVE: u32 = 0;
const ABOVE: u32 = 1;
const OWN: u32 = 2;
const BELOW: u32 = 3;
const TWO_BELOW: u32 = 4;

const RAW_TILE_W: u32 = 128;
const RAW_MAX_HALO: u32 = 30;
const RAW_STRIP_W: u32 = RAW_TILE_W + 2 * RAW_MAX_HALO;
pub(super) const RAW_IN_LEN: usize = (5 * RAW_STRIP_W) as usize;
pub(super) const RAW_EDGES_LEN: usize = (3 * RAW_STRIP_W) as usize;

const VOTE_TILE_DIM: u32 = 18;
const VOTE_TILE_STRIDE: u32 = 19;
pub(super) const VOTE_TILE_LEN: usize = (VOTE_TILE_DIM * VOTE_TILE_STRIDE) as usize;

const GAP_DIR_TILE_ROWS: u32 = 17;
const GAP_DIR_TILE_COLS: u32 = 18;
const GAP_DIR_TILE_STRIDE: u32 = 19;
pub(super) const GAP_DIR_TILE_LEN: usize = (GAP_DIR_TILE_ROWS * GAP_DIR_TILE_STRIDE) as usize;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct RawDirectionsPush {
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
fn load_center_triplet(shared_in: &[f32; RAW_IN_LEN], row_slot: u32, local_col: u32) -> [f32; 3] {
    let base = (row_slot * RAW_STRIP_W + local_col) as usize;
    [
        unsafe { *shared_in.index_unchecked(base - 1) },
        unsafe { *shared_in.index_unchecked(base) },
        unsafe { *shared_in.index_unchecked(base + 1) },
    ]
}

#[inline(always)]
fn window_difference_hoisted(
    own: [f32; 3],
    shared_in: &[f32; RAW_IN_LEN],
    local_col: u32,
    other_slot: u32,
    shift: i32,
) -> f32 {
    let other_base = (other_slot * RAW_STRIP_W) as i32 + local_col as i32 + shift;
    let other0 = unsafe { *shared_in.index_unchecked((other_base - 1) as usize) };
    let other1 = unsafe { *shared_in.index_unchecked(other_base as usize) };
    let other2 = unsafe { *shared_in.index_unchecked((other_base + 1) as usize) };

    (own[0] - other0).abs() + (own[1] - other1).abs() + (own[2] - other2).abs()
}

#[inline(always)]
fn any_edge_lds(shared_edges: &[u32; RAW_EDGES_LEN], row_slot: u32, local_col: i32) -> bool {
    let centre = (row_slot * RAW_STRIP_W) as i32 + local_col;
    let before = unsafe { *shared_edges.index_unchecked((centre - 1) as usize) };
    let here = unsafe { *shared_edges.index_unchecked(centre as usize) };
    let after = unsafe { *shared_edges.index_unchecked((centre + 1) as usize) };

    (before | here | after) != 0
}

#[derive(Copy, Clone)]
struct Best {
    cost: f32,
    direction: f32,
}

impl Best {
    #[inline(always)]
    fn starting_at(cost: f32) -> Self {
        Self {
            cost,
            direction: MISSING_SENTINEL,
        }
    }

    #[inline(always)]
    fn offer(&mut self, cost: f32, direction: i32) {
        if cost < self.cost {
            self.cost = cost;
            self.direction = direction as f32;
        }
    }
}

#[inline(always)]
fn found_or_sentinel(best: &Best) -> (f32, u32) {
    (best.direction, u32::from(best.direction != MISSING_SENTINEL))
}

#[inline(always)]
fn accumulate_agreed(value: f32, mid: f32, threshold: f32, count: &mut u32, sum: &mut i32) {
    if value != MISSING_SENTINEL && (value - mid).abs() <= threshold {
        *count += 1;
        *sum += value as i32;
    }
}

#[inline(always)]
fn agreed_direction(best_a: &Best, best_b: &Best, best_c: &Best, best_d: &Best, best_e: &Best) -> i32 {
    let (m0, c0) = found_or_sentinel(best_a);
    let (m1, c1) = found_or_sentinel(best_b);
    let (m2, c2) = found_or_sentinel(best_c);
    let (m3, c3) = found_or_sentinel(best_d);
    let (m4, c4) = found_or_sentinel(best_e);
    let length = c0 + c1 + c2 + c3 + c4;

    let mut result = 0i32;

    if length > 1 {
        let (v0, v1, v2, v3, v4) = sort_5(m0, m1, m2, m3, m4);
        let mid = if length == 2 {
            ((v0 + v1 + 1.0) * 0.5).trunc()
        } else if length == 3 {
            v1
        } else if length == 4 {
            ((v1 + v2 + 1.0) * 0.5).trunc()
        } else {
            v2
        };

        let threshold = if mid.abs() >= 13.0 { 3.0 } else { 2.0 };
        let mut count = 0u32;
        let mut sum = 0i32;
        accumulate_agreed(v0, mid, threshold, &mut count, &mut sum);
        accumulate_agreed(v1, mid, threshold, &mut count, &mut sum);
        accumulate_agreed(v2, mid, threshold, &mut count, &mut sum);
        accumulate_agreed(v3, mid, threshold, &mut count, &mut sum);
        accumulate_agreed(v4, mid, threshold, &mut count, &mut sum);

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
#[expect(clippy::too_many_arguments, reason = "EEDI2 LDS raw direction search helper")]
fn raw_direction_lds(
    shared_in: &[f32; RAW_IN_LEN],
    shared_edges: &[u32; RAW_EDGES_LEN],
    width: u32,
    rows: u32,
    row: u32,
    column: u32,
    local_col: u32,
    limits: &SearchLimits,
) -> i32 {
    let reach_left = limits.maxd.min(column - 1);
    let reach = reach_left.min(width - 2 - column) as i32;

    let own_taps = load_center_triplet(shared_in, OWN, local_col);
    let above_taps = load_center_triplet(shared_in, ABOVE, local_col);
    let below_taps = load_center_triplet(shared_in, BELOW, local_col);
    let two_above_taps = load_center_triplet(shared_in, TWO_ABOVE, local_col);
    let two_below_taps = load_center_triplet(shared_in, TWO_BELOW, local_col);
    let vertical = (own_taps[1] - below_taps[1]).abs() + (own_taps[1] - above_taps[1]).abs();

    let start_a = limits.nt19.min(9.0 * vertical);
    let start_b = limits.nt13.min(6.0 * vertical);
    let mut best_a = Best::starting_at(start_a);
    let mut best_b = Best::starting_at(start_b);
    let mut best_c = Best::starting_at(start_a);
    let mut best_d = Best::starting_at(start_b);
    let mut best_e = Best::starting_at(start_b);

    let has_two_above = row > 1;
    let has_two_below = row + 2 < rows;
    let span = (2 * reach + 1) as u32;
    let signed_local = local_col as i32;
    let mut step = 0u32;
    while step < span {
        let shift = step as i32 - reach;
        let edge_above = !has_two_above || any_edge_lds(shared_edges, 0, signed_local + shift);
        let edge_below = !has_two_below || any_edge_lds(shared_edges, 2, signed_local - shift);

        if edge_above && edge_below {
            let mut cost_d = window_difference_hoisted(own_taps, shared_in, local_col, ABOVE, shift)
                + window_difference_hoisted(below_taps, shared_in, local_col, OWN, shift);
            let mut cost_e = window_difference_hoisted(own_taps, shared_in, local_col, BELOW, -shift)
                + window_difference_hoisted(above_taps, shared_in, local_col, OWN, -shift);
            let cost = cost_d + cost_e;
            best_b.offer(cost, shift);

            if has_two_above {
                let two_above_to_above =
                    window_difference_hoisted(two_above_taps, shared_in, local_col, ABOVE, -shift);
                let above_to_two_above =
                    window_difference_hoisted(above_taps, shared_in, local_col, TWO_ABOVE, shift);
                let cost_a = cost + two_above_to_above + above_to_two_above;
                cost_d += above_to_two_above;
                cost_e += two_above_to_above;
                best_a.offer(cost_a, shift);
            }

            if has_two_below {
                let two_below_to_below =
                    window_difference_hoisted(two_below_taps, shared_in, local_col, BELOW, shift);
                let below_to_two_below =
                    window_difference_hoisted(below_taps, shared_in, local_col, TWO_BELOW, -shift);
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

    agreed_direction(&best_a, &best_b, &best_c, &best_d, &best_e)
}

pub(super) trait RawDirectionField {
    fn read_edge(&self, index: usize) -> f32;
    fn write_direction(&mut self, index: usize, value: f32);
}

struct SingleRawDirectionField<'a> {
    edges: &'a [f32],
    directions: &'a mut [f32],
}

impl RawDirectionField for SingleRawDirectionField<'_> {
    #[inline(always)]
    fn read_edge(&self, index: usize) -> f32 {
        unsafe { *self.edges.index_unchecked(index) }
    }

    #[inline(always)]
    fn write_direction(&mut self, index: usize, value: f32) {
        unsafe { *self.directions.index_unchecked_mut(index) = value };
    }
}

pub(super) struct BothRawDirectionField<'a> {
    pub(super) even_edges: &'a [f32],
    pub(super) even_directions: &'a mut [f32],
    pub(super) odd_edges: &'a [f32],
    pub(super) odd_directions: &'a mut [f32],
    pub(super) is_odd: bool,
}

impl RawDirectionField for BothRawDirectionField<'_> {
    #[inline(always)]
    fn read_edge(&self, index: usize) -> f32 {
        if self.is_odd {
            unsafe { *self.odd_edges.index_unchecked(index) }
        } else {
            unsafe { *self.even_edges.index_unchecked(index) }
        }
    }

    #[inline(always)]
    fn write_direction(&mut self, index: usize, value: f32) {
        if self.is_odd {
            unsafe { *self.odd_directions.index_unchecked_mut(index) = value };
        } else {
            unsafe { *self.even_directions.index_unchecked_mut(index) = value };
        }
    }
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "Shared EEDI2 raw direction body helper")]
pub(super) fn raw_directions_body<F: RawDirectionField>(
    wg_id: UVec3,
    lid: UVec3,
    push: &RawDirectionsPush,
    offset: u32,
    input: &[f32],
    field: &mut F,
    shared_in: &mut [f32; RAW_IN_LEN],
    shared_edges: &mut [u32; RAW_EDGES_LEN],
    shared_active: &mut [u32; 1],
) {
    let row = wg_id.y;
    let tile_x = wg_id.x * RAW_TILE_W;
    let col = tile_x + lid.x;
    let edge_row_base = row * push.width;

    if row == 0 || row + 1 >= push.rows {
        if row < push.rows && col < push.width {
            field.write_direction((edge_row_base + col) as usize, push.peak);
        }
        return;
    }

    let interior = col >= 1 && col + 1 < push.width;
    let active_slot = unsafe { shared_active.index_unchecked_mut(0) };

    if lid.x == 0 {
        unsafe {
            atomic_store::<u32, { Scope::Workgroup as u32 }, { Semantics::NONE.bits() }>(active_slot, 0);
        }
    }

    let first_edge_x = tile_x as i32 - 1 + lid.x as i32;
    let first_edge_val = if first_edge_x >= 0 && (first_edge_x as u32) < push.width {
        let index = (edge_row_base + first_edge_x as u32) as usize;
        u32::from(field.read_edge(index) == 1.0)
    } else {
        0u32
    };
    unsafe {
        *shared_edges.index_unchecked_mut((RAW_STRIP_W + RAW_MAX_HALO - 1 + lid.x) as usize) = first_edge_val;
    }

    if lid.x < 2 {
        let extra_x = tile_x as i32 - 1 + RAW_TILE_W as i32 + lid.x as i32;
        let extra_val = if extra_x >= 0 && (extra_x as u32) < push.width {
            let index = (edge_row_base + extra_x as u32) as usize;
            u32::from(field.read_edge(index) == 1.0)
        } else {
            0u32
        };
        let dst = RAW_STRIP_W + RAW_MAX_HALO - 1 + RAW_TILE_W + lid.x;
        unsafe {
            *shared_edges.index_unchecked_mut(dst as usize) = extra_val;
        }
    }

    workgroup_memory_barrier_with_group_sync();

    let local_col = RAW_MAX_HALO + lid.x;
    let own_edge_base = RAW_STRIP_W + local_col;
    let edge_before = unsafe { *shared_edges.index_unchecked((own_edge_base - 1) as usize) };
    let edge_here = unsafe { *shared_edges.index_unchecked(own_edge_base as usize) };
    let edge_after = unsafe { *shared_edges.index_unchecked((own_edge_base + 1) as usize) };
    let active = interior && edge_here == 1 && (edge_before == 1 || edge_after == 1);

    if active {
        unsafe {
            atomic_or::<u32, { Scope::Workgroup as u32 }, { Semantics::NONE.bits() }>(active_slot, 1);
        }
    }

    workgroup_memory_barrier_with_group_sync();

    let any_active =
        unsafe { atomic_load::<u32, { Scope::Workgroup as u32 }, { Semantics::NONE.bits() }>(active_slot) };

    if any_active == 0 {
        if col < push.width {
            field.write_direction((edge_row_base + col) as usize, push.peak);
        }
        return;
    }

    let origin_x = tile_x as i32 - RAW_MAX_HALO as i32;
    let above_edge_base = (row - 1) * push.width;
    let below_edge_base = (row + 1) * push.width;
    let mut local_x = lid.x;
    while local_x < RAW_STRIP_W {
        let gx = origin_x + local_x as i32;
        let in_x = gx >= 0 && (gx as u32) < push.width;
        let sample_col = if in_x { gx as u32 } else { 0u32 };

        let mut slot = 0u32;
        while slot < 5 {
            let exists = in_x && row + slot >= 2 && row + slot < push.rows + 2;
            let sample = if exists {
                field_sample(input, push.width, offset, row + slot - 2, sample_col)
            } else {
                0.0
            };
            unsafe {
                *shared_in.index_unchecked_mut((slot * RAW_STRIP_W + local_x) as usize) = sample;
            }
            slot += 1;
        }

        let above_edge = if in_x {
            u32::from(field.read_edge((above_edge_base + sample_col) as usize) == 1.0)
        } else {
            0u32
        };
        let below_edge = if in_x {
            u32::from(field.read_edge((below_edge_base + sample_col) as usize) == 1.0)
        } else {
            0u32
        };
        unsafe {
            *shared_edges.index_unchecked_mut(local_x as usize) = above_edge;
            *shared_edges.index_unchecked_mut((2 * RAW_STRIP_W + local_x) as usize) = below_edge;
        }

        local_x += RAW_TILE_W;
    }

    workgroup_memory_barrier_with_group_sync();

    if col < push.width {
        let mut value = push.peak;

        if active {
            let limits = SearchLimits {
                maxd: push.maxd,
                nt13: push.nt13,
                nt19: push.nt19,
            };
            let pixels = raw_direction_lds(
                shared_in,
                shared_edges,
                push.width,
                push.rows,
                row,
                col,
                local_col,
                &limits,
            );
            value = push.neutral + pixels as f32 * push.four_unit;
        }

        field.write_direction((edge_row_base + col) as usize, value);
    }
}

#[spirv(compute(threads(128, 1, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup scratch and buffers"
)]
pub fn eedi2_raw_directions_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &RawDirectionsPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] edges: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] directions: &mut [f32],
    #[spirv(workgroup)] shared_in: &mut [f32; RAW_IN_LEN],
    #[spirv(workgroup)] shared_edges: &mut [u32; RAW_EDGES_LEN],
    #[spirv(workgroup)] shared_active: &mut [u32; 1],
) {
    let mut field = SingleRawDirectionField { edges, directions };
    raw_directions_body(
        wg_id,
        lid,
        push,
        push.offset,
        input,
        &mut field,
        shared_in,
        shared_edges,
        shared_active,
    );
}

#[inline(always)]
fn load_clamped_tile(
    source: &[f32],
    tile: &mut [f32; VOTE_TILE_LEN],
    wg_id: UVec3,
    lid: UVec3,
    width: u32,
    rows: u32,
) {
    let flat_id = lid.y * 16 + lid.x;
    let base_x = (wg_id.x * 16) as i32 - 1;
    let base_y = (wg_id.y * 16) as i32 - 1;
    let total = VOTE_TILE_DIM * VOTE_TILE_DIM;

    let mut idx = flat_id;
    while idx < total {
        let local_x = idx % VOTE_TILE_DIM;
        let local_y = idx / VOTE_TILE_DIM;
        let src_x = clamp_index(base_x + local_x as i32, width);
        let src_y = clamp_index(base_y + local_y as i32, rows);
        let sample = unsafe { *source.index_unchecked((src_y * width + src_x) as usize) };
        unsafe {
            *tile.index_unchecked_mut((local_y * VOTE_TILE_STRIDE + local_x) as usize) = sample;
        }
        idx += 256;
    }
}

#[inline(always)]
fn load_gap_tile(
    source: &[f32],
    tile: &mut [f32; VOTE_TILE_LEN],
    wg_id: UVec3,
    lid: UVec3,
    width: u32,
    rows: u32,
    peak: f32,
) {
    let flat_id = lid.y * 16 + lid.x;
    let base_x = (wg_id.x * 16) as i32 - 1;
    let base_y = (wg_id.y * 16) as i32 - 1;
    let total = VOTE_TILE_DIM * VOTE_TILE_DIM;

    let mut idx = flat_id;
    while idx < total {
        let local_x = idx % VOTE_TILE_DIM;
        let local_y = idx / VOTE_TILE_DIM;
        let src_y = base_y + local_y as i32;
        let sample = if src_y < 0 || src_y >= rows as i32 {
            peak
        } else {
            let src_x = clamp_index(base_x + local_x as i32, width);
            unsafe { *source.index_unchecked((src_y as u32 * width + src_x) as usize) }
        };
        unsafe {
            *tile.index_unchecked_mut((local_y * VOTE_TILE_STRIDE + local_x) as usize) = sample;
        }
        idx += 256;
    }
}

#[inline(always)]
fn read_tile_3x3(
    tile: &[f32; VOTE_TILE_LEN],
    lx: u32,
    ly: u32,
) -> (f32, f32, f32, f32, f32, f32, f32, f32, f32) {
    let row0 = ly * VOTE_TILE_STRIDE + lx;
    let row1 = (ly + 1) * VOTE_TILE_STRIDE + lx;
    let row2 = (ly + 2) * VOTE_TILE_STRIDE + lx;

    let v0 = unsafe { *tile.index_unchecked(row0 as usize) };
    let v1 = unsafe { *tile.index_unchecked((row0 + 1) as usize) };
    let v2 = unsafe { *tile.index_unchecked((row0 + 2) as usize) };
    let v3 = unsafe { *tile.index_unchecked(row1 as usize) };
    let v4 = unsafe { *tile.index_unchecked((row1 + 1) as usize) };
    let v5 = unsafe { *tile.index_unchecked((row1 + 2) as usize) };
    let v6 = unsafe { *tile.index_unchecked(row2 as usize) };
    let v7 = unsafe { *tile.index_unchecked((row2 + 1) as usize) };
    let v8 = unsafe { *tile.index_unchecked((row2 + 2) as usize) };

    (v0, v1, v2, v3, v4, v5, v6, v7, v8)
}

#[inline(always)]
pub(super) fn filter_directions_body(
    wg_id: UVec3,
    lid: UVec3,
    push: &DirectionMapPush,
    source: &[f32],
    edges: &[f32],
    destination: &mut [f32],
    tile: &mut [f32; VOTE_TILE_LEN],
) {
    load_clamped_tile(source, tile, wg_id, lid, push.width, push.rows);
    workgroup_memory_barrier_with_group_sync();

    let column = wg_id.x * 16 + lid.x;
    let row = wg_id.y * 16 + lid.y;
    if column >= push.width || row >= push.rows {
        return;
    }

    let position = (row * push.width + column) as usize;
    let interior = row >= 1 && row + 1 < push.rows && column >= 1 && column + 1 < push.width;
    let centre = unsafe { *tile.index_unchecked(((lid.y + 1) * VOTE_TILE_STRIDE + lid.x + 1) as usize) };
    let mut value = centre;

    if interior && unsafe { *edges.index_unchecked(position) } == 1.0 {
        let scale = MapScale::new(push.peak, push.neutral, push.unit, push.reduce_quarter);
        let (v0, v1, v2, v3, v4, v5, v6, v7, v8) = read_tile_3x3(tile, lid.x, lid.y);
        value = filter_vote_9(v0, v1, v2, v3, v4, v5, v6, v7, v8, centre, &scale);
    }

    unsafe {
        *destination.index_unchecked_mut(position) = value;
    }
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn eedi2_filter_directions_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &DirectionMapPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] source: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] edges: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] destination: &mut [f32],
    #[spirv(workgroup)] tile: &mut [f32; VOTE_TILE_LEN],
) {
    filter_directions_body(wg_id, lid, push, source, edges, destination, tile);
}

#[inline(always)]
pub(super) fn expand_directions_body(
    wg_id: UVec3,
    lid: UVec3,
    push: &DirectionMapPush,
    source: &[f32],
    edges: &[f32],
    destination: &mut [f32],
    tile: &mut [f32; VOTE_TILE_LEN],
) {
    load_clamped_tile(source, tile, wg_id, lid, push.width, push.rows);
    workgroup_memory_barrier_with_group_sync();

    let column = wg_id.x * 16 + lid.x;
    let row = wg_id.y * 16 + lid.y;
    if column >= push.width || row >= push.rows {
        return;
    }

    let position = (row * push.width + column) as usize;
    let interior = row >= 1 && row + 1 < push.rows && column >= 1 && column + 1 < push.width;
    let centre = unsafe { *tile.index_unchecked(((lid.y + 1) * VOTE_TILE_STRIDE + lid.x + 1) as usize) };
    let mut value = centre;

    if interior && centre == push.peak && unsafe { *edges.index_unchecked(position) } == 1.0 {
        let scale = MapScale::new(push.peak, push.neutral, push.unit, push.reduce_quarter);
        let (v0, v1, v2, v3, _v4, v5, v6, v7, v8) = read_tile_3x3(tile, lid.x, lid.y);
        value = expand_vote_8(v0, v1, v2, v3, v5, v6, v7, v8, &scale);
    }

    unsafe {
        *destination.index_unchecked_mut(position) = value;
    }
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn eedi2_expand_directions_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &DirectionMapPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] source: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] edges: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] destination: &mut [f32],
    #[spirv(workgroup)] tile: &mut [f32; VOTE_TILE_LEN],
) {
    expand_directions_body(wg_id, lid, push, source, edges, destination, tile);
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

#[inline(always)]
pub(super) fn clean_directions_body(
    gid: UVec3,
    push: &CleanDirectionsPush,
    source: &[f32],
    edges: &[f32],
    destination: &mut [f32],
) {
    let column = gid.x;
    let row = gid.y;
    if column >= push.width || row >= push.rows {
        return;
    }

    let position = (row * push.width + column) as usize;
    let interior = row >= 1 && row + 1 < push.rows && column >= 1 && column + 1 < push.width;
    let centre = unsafe { *source.index_unchecked(position) };
    let mut value = centre;

    if interior && centre != push.peak && unsafe { *edges.index_unchecked(position) } == 1.0 {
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
        *destination.index_unchecked_mut(position) = value;
    }
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn eedi2_clean_directions_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &CleanDirectionsPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] source: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] edges: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] destination: &mut [f32],
) {
    clean_directions_body(gid, push, source, edges, destination);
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
fn gap_direction_from_samples(
    above_left: f32,
    above_centre: f32,
    above_right: f32,
    below_left: f32,
    below_centre: f32,
    below_right: f32,
    scale: &MapScale,
) -> f32 {
    let peak = scale.peak;
    let (length, vote) = consensus_9(
        above_left,
        above_centre,
        above_right,
        below_left,
        below_centre,
        below_right,
        peak,
        peak,
        peak,
        scale,
    );

    let mut result = peak;
    if length >= 3 {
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

#[inline(always)]
pub(super) fn gap_directions_body(
    wg_id: UVec3,
    lid: UVec3,
    push: &DirectionMapPush,
    directions: &[f32],
    edges: &[f32],
    gaps: &mut [f32],
    tile: &mut [f32; GAP_DIR_TILE_LEN],
) {
    let flat_id = lid.y * 16 + lid.x;
    let base_x = (wg_id.x * 16) as i32 - 1;
    let base_y = wg_id.y * 16;
    let total = GAP_DIR_TILE_ROWS * GAP_DIR_TILE_COLS;

    let mut idx = flat_id;
    while idx < total {
        let local_x = idx % GAP_DIR_TILE_COLS;
        let local_y = idx / GAP_DIR_TILE_COLS;
        let src_row = (base_y + local_y).min(push.rows);
        let src_col = clamp_index(base_x + local_x as i32, push.width);
        let sample = unsafe { *directions.index_unchecked((src_row * push.width + src_col) as usize) };
        unsafe {
            *tile.index_unchecked_mut((local_y * GAP_DIR_TILE_STRIDE + local_x) as usize) = sample;
        }
        idx += 256;
    }

    workgroup_memory_barrier_with_group_sync();

    let column = wg_id.x * 16 + lid.x;
    let gap = wg_id.y * 16 + lid.y;
    if column >= push.width || gap >= push.rows {
        return;
    }

    let inside = column >= 1 && column + 1 < push.width;
    let mut value = push.peak;

    if inside && touches_edge(edges, push.width, gap, column) {
        let above_row = lid.y * GAP_DIR_TILE_STRIDE + lid.x;
        let below_row = (lid.y + 1) * GAP_DIR_TILE_STRIDE + lid.x;
        let above_left = unsafe { *tile.index_unchecked(above_row as usize) };
        let above_centre = unsafe { *tile.index_unchecked((above_row + 1) as usize) };
        let above_right = unsafe { *tile.index_unchecked((above_row + 2) as usize) };
        let below_left = unsafe { *tile.index_unchecked(below_row as usize) };
        let below_centre = unsafe { *tile.index_unchecked((below_row + 1) as usize) };
        let below_right = unsafe { *tile.index_unchecked((below_row + 2) as usize) };

        let scale = MapScale::new(push.peak, push.neutral, push.unit, push.reduce_quarter);
        value = gap_direction_from_samples(
            above_left,
            above_centre,
            above_right,
            below_left,
            below_centre,
            below_right,
            &scale,
        );
    }

    let position = (gap * push.width + column) as usize;
    unsafe {
        *gaps.index_unchecked_mut(position) = value;
    }
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn eedi2_gap_directions_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &DirectionMapPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] directions: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] edges: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] gaps: &mut [f32],
    #[spirv(workgroup)] tile: &mut [f32; GAP_DIR_TILE_LEN],
) {
    gap_directions_body(wg_id, lid, push, directions, edges, gaps, tile);
}

#[inline(always)]
pub(super) fn filter_gaps_body(
    wg_id: UVec3,
    lid: UVec3,
    push: &DirectionMapPush,
    source: &[f32],
    edges: &[f32],
    destination: &mut [f32],
    tile: &mut [f32; VOTE_TILE_LEN],
) {
    load_gap_tile(source, tile, wg_id, lid, push.width, push.rows, push.peak);
    workgroup_memory_barrier_with_group_sync();

    let column = wg_id.x * 16 + lid.x;
    let gap = wg_id.y * 16 + lid.y;
    if column >= push.width || gap >= push.rows {
        return;
    }

    let inside = column >= 1 && column + 1 < push.width;
    let centre = unsafe { *tile.index_unchecked(((lid.y + 1) * VOTE_TILE_STRIDE + lid.x + 1) as usize) };
    let mut value = centre;

    if inside && touches_edge(edges, push.width, gap, column) {
        let scale = MapScale::new(push.peak, push.neutral, push.unit, push.reduce_quarter);
        let (v0, v1, v2, v3, v4, v5, v6, v7, v8) = read_tile_3x3(tile, lid.x, lid.y);
        value = filter_vote_9(v0, v1, v2, v3, v4, v5, v6, v7, v8, centre, &scale);
    }

    let position = (gap * push.width + column) as usize;
    unsafe {
        *destination.index_unchecked_mut(position) = value;
    }
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn eedi2_filter_gaps_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &DirectionMapPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] source: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] edges: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] destination: &mut [f32],
    #[spirv(workgroup)] tile: &mut [f32; VOTE_TILE_LEN],
) {
    filter_gaps_body(wg_id, lid, push, source, edges, destination, tile);
}

#[inline(always)]
pub(super) fn expand_gaps_body(
    wg_id: UVec3,
    lid: UVec3,
    push: &DirectionMapPush,
    source: &[f32],
    edges: &[f32],
    destination: &mut [f32],
    tile: &mut [f32; VOTE_TILE_LEN],
) {
    load_gap_tile(source, tile, wg_id, lid, push.width, push.rows, push.peak);
    workgroup_memory_barrier_with_group_sync();

    let column = wg_id.x * 16 + lid.x;
    let gap = wg_id.y * 16 + lid.y;
    if column >= push.width || gap >= push.rows {
        return;
    }

    let inside = column >= 1 && column + 1 < push.width;
    let centre = unsafe { *tile.index_unchecked(((lid.y + 1) * VOTE_TILE_STRIDE + lid.x + 1) as usize) };
    let mut value = centre;

    if inside && centre == push.peak && touches_edge(edges, push.width, gap, column) {
        let scale = MapScale::new(push.peak, push.neutral, push.unit, push.reduce_quarter);
        let (v0, v1, v2, v3, _v4, v5, v6, v7, v8) = read_tile_3x3(tile, lid.x, lid.y);
        value = expand_vote_8(v0, v1, v2, v3, v5, v6, v7, v8, &scale);
    }

    let position = (gap * push.width + column) as usize;
    unsafe {
        *destination.index_unchecked_mut(position) = value;
    }
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn eedi2_expand_gaps_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &DirectionMapPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] source: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] edges: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] destination: &mut [f32],
    #[spirv(workgroup)] tile: &mut [f32; VOTE_TILE_LEN],
) {
    expand_gaps_body(wg_id, lid, push, source, edges, destination, tile);
}
