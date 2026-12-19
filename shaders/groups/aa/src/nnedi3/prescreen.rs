use spirv_std::arch::{IndexUnchecked, atomic_i_add, atomic_u_max, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::UVec3;
use spirv_std::memory::{Scope, Semantics};
use spirv_std::spirv;

use super::{
    OUTPUT_DH,
    OUTPUT_FIELD,
    OutputBounds,
    clamp_col,
    clamp_compact_row,
    clamp_kept_row,
    cubic_from_samples,
    elliott,
    write_rebuilt_sample,
};

const OLD_TILE_ROWS: u32 = 7;
const OLD_TILE_STRIDE: u32 = 76;
const OLD_TILE_LEN: u32 = OLD_TILE_ROWS * OLD_TILE_STRIDE;
const OLD_TILE_SIZE: usize = OLD_TILE_LEN as usize;
const OLD_WG_THREADS: u32 = 256;
const OLD_SCAN_STEPS: u32 = 8;
const OLD_SCAN_SIZE: usize = (OLD_WG_THREADS * 2) as usize;

const NEW_TILE_ROWS: u32 = 7;
const NEW_TILE_STRIDE: u32 = 140;
const NEW_TILE_LEN: u32 = NEW_TILE_ROWS * NEW_TILE_STRIDE;
const NEW_TILE_SIZE: usize = NEW_TILE_LEN as usize;
const NEW_WG_THREADS: u32 = 128;
const NEW_SCAN_STEPS: u32 = 7;
const NEW_SCAN_SIZE: usize = (NEW_WG_THREADS * 2) as usize;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct Nnedi3PrescreenPush {
    pub width: u32,
    pub height: u32,
    pub first_rebuilt: u32,
    pub row_step: u32,
    pub pixels_per_wg: u32,
    pub clamp_limit: f32,
    pub peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct Nnedi3PrepareIndirectPush {
    pub pixels_per_wg: u32,
    pub group_stride: u32,
}

#[inline(always)]
fn row_base_for_wg(push: &Nnedi3PrescreenPush, wg_id: UVec3) -> u32 {
    if push.row_step == 1 {
        wg_id.y * 8 + wg_id.z
    } else {
        push.first_rebuilt + wg_id.y * 8
    }
}

#[inline(always)]
fn dot4_bias(weights: &[f32], base: usize, v0: f32, v1: f32, v2: f32, v3: f32, bias: f32) -> f32 {
    let w0 = unsafe { *weights.index_unchecked(base) };
    let w1 = unsafe { *weights.index_unchecked(base + 1) };
    let w2 = unsafe { *weights.index_unchecked(base + 2) };
    let w3 = unsafe { *weights.index_unchecked(base + 3) };

    let mut acc = 0.0f32;
    acc += w0 * v0;
    acc += w1 * v1;
    acc += w2 * v2;
    acc += w3 * v3;
    acc + bias
}

#[inline(always)]
fn dot8_bias(
    weights: &[f32],
    base: usize,
    hidden: (f32, f32, f32, f32),
    layer1: (f32, f32, f32, f32),
    bias: f32,
) -> f32 {
    let w0 = unsafe { *weights.index_unchecked(base) };
    let w1 = unsafe { *weights.index_unchecked(base + 1) };
    let w2 = unsafe { *weights.index_unchecked(base + 2) };
    let w3 = unsafe { *weights.index_unchecked(base + 3) };
    let w4 = unsafe { *weights.index_unchecked(base + 4) };
    let w5 = unsafe { *weights.index_unchecked(base + 5) };
    let w6 = unsafe { *weights.index_unchecked(base + 6) };
    let w7 = unsafe { *weights.index_unchecked(base + 7) };

    let mut acc = 0.0f32;
    acc += w0 * hidden.0;
    acc += w1 * hidden.1;
    acc += w2 * hidden.2;
    acc += w3 * hidden.3;
    acc += w4 * layer1.0;
    acc += w5 * layer1.1;
    acc += w6 * layer1.2;
    acc += w7 * layer1.3;
    acc + bias
}

#[inline(always)]
#[expect(clippy::manual_checked_ops)]
fn update_indirect_groups_x(counter: &mut [u32], base: u32, total: u32, pixels_per_wg: u32) {
    if pixels_per_wg != 0 {
        let needed = ((base + total) - 1) / pixels_per_wg + 1;
        let groups_x = unsafe { counter.index_unchecked_mut(1) };
        unsafe {
            atomic_u_max::<u32, { Scope::Device as u32 }, { Semantics::NONE.bits() }>(groups_x, needed);
        }
    }
}

#[inline(always)]
fn hillis_steele_exclusive_scan<const THREADS: u32, const LOG2_THREADS: u32, const SCAN_LEN: usize>(
    scan: &mut [u32; SCAN_LEN],
    flat_lid: u32,
    need_count: u32,
) -> (u32, u32) {
    unsafe {
        *scan.index_unchecked_mut(flat_lid as usize) = need_count;
    }
    workgroup_memory_barrier_with_group_sync();

    let mut step = 0u32;
    while step < LOG2_THREADS {
        let offset = 1u32 << step;
        let src_base = if (step & 1) == 0 { 0 } else { THREADS };
        let dst_base = if (step & 1) == 0 { THREADS } else { 0 };

        let mut sum = unsafe { *scan.index_unchecked((src_base + flat_lid) as usize) };
        if flat_lid >= offset {
            let prev = unsafe { *scan.index_unchecked((src_base + flat_lid - offset) as usize) };
            sum += prev;
        }

        unsafe {
            *scan.index_unchecked_mut((dst_base + flat_lid) as usize) = sum;
        }
        workgroup_memory_barrier_with_group_sync();

        step += 1;
    }

    let final_base = if (LOG2_THREADS & 1) == 1 { THREADS } else { 0 };
    let inclusive = unsafe { *scan.index_unchecked((final_base + flat_lid) as usize) };
    let total = unsafe { *scan.index_unchecked((final_base + THREADS - 1) as usize) };
    let local_slot = inclusive - need_count;
    (local_slot, total)
}

#[spirv(compute(threads(1)))]
pub fn nnedi3_prepare_indirect_kernel(
    #[spirv(push_constant)] push: &Nnedi3PrepareIndirectPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] counter: &mut [u32],
) {
    let count = unsafe { *counter.index_unchecked(0) };
    if count == 0 {
        unsafe {
            *counter.index_unchecked_mut(1) = 0;
            *counter.index_unchecked_mut(2) = 1;
            *counter.index_unchecked_mut(3) = 1;
        }
        return;
    }

    let total_groups = (count - 1) / push.pixels_per_wg + 1;
    let (groups_x, groups_y) = if total_groups <= push.group_stride {
        (total_groups, 1)
    } else {
        let rows = (total_groups - 1) / push.group_stride + 1;
        (push.group_stride, rows)
    };

    unsafe {
        *counter.index_unchecked_mut(1) = groups_x;
        *counter.index_unchecked_mut(2) = groups_y;
        *counter.index_unchecked_mut(3) = 1;
    }
}

#[expect(clippy::too_many_arguments)]
#[spirv(compute(threads(64, 4)))]
pub fn nnedi3_prescreen_old_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &Nnedi3PrescreenPush,
    #[spirv(spec_constant(id = 0, default = 0))] output_mode: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] prescreener: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] rebuilt: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] queue: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] counter: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] output: &mut [f32],
    #[spirv(workgroup)] tile: &mut [f32; OLD_TILE_SIZE],
    #[spirv(workgroup)] scan: &mut [u32; OLD_SCAN_SIZE],
    #[spirv(workgroup)] wg_base: &mut [u32; 1],
) {
    let row_base = if output_mode == OUTPUT_DH {
        wg_id.y * 4
    } else {
        row_base_for_wg(push, wg_id)
    };
    let parity = if output_mode == OUTPUT_DH {
        0
    } else {
        1 - (row_base & 1)
    };
    let wg_col_base = wg_id.x * 64;
    let flat_lid = lid.y * 64 + lid.x;

    let mut tile_index = flat_lid;
    while tile_index < OLD_TILE_LEN {
        let tile_row = tile_index / OLD_TILE_STRIDE;
        let tile_col = tile_index % OLD_TILE_STRIDE;
        let clamped_row = if output_mode == OUTPUT_DH {
            let sample_row = row_base as i32 - 1 + tile_row as i32;
            clamp_compact_row(sample_row, push.height)
        } else {
            let sample_row = row_base as i32 - 3 + (tile_row * 2) as i32;
            clamp_kept_row(sample_row, parity, push.height)
        };
        let sample_col = wg_col_base as i32 - 5 + tile_col as i32;
        let clamped_col = clamp_col(sample_col, push.width);
        let input_index = (clamped_row * push.width + clamped_col) as usize;
        let sample = unsafe { *input.index_unchecked(input_index) };
        unsafe {
            *tile.index_unchecked_mut(tile_index as usize) = sample;
        }

        tile_index += OLD_WG_THREADS;
    }

    workgroup_memory_barrier_with_group_sync();

    let row = if output_mode == OUTPUT_DH {
        row_base + lid.y
    } else {
        row_base + lid.y * 2
    };
    let col = wg_col_base + lid.x;
    let in_bounds = col < push.width && row < push.height;

    let mut needs_predict = false;
    let mut sample_pos = 0u32;

    if in_bounds {
        sample_pos = row * push.width + col;

        if output_mode == OUTPUT_FIELD {
            let kept_tile_index = ((lid.y + 1 + parity) * OLD_TILE_STRIDE + (lid.x + 5)) as usize;
            let kept = unsafe { *tile.index_unchecked(kept_tile_index) };
            let kept_pos = ((row ^ 1) * push.width + col) as usize;
            unsafe {
                *output.index_unchecked_mut(kept_pos) = kept;
            }
        } else if output_mode == OUTPUT_DH {
            let kept_tile_index = ((lid.y + 1) * OLD_TILE_STRIDE + (lid.x + 5)) as usize;
            let kept = unsafe { *tile.index_unchecked(kept_tile_index) };
            let kept_pos = ((2 * row) * push.width + col) as usize;
            unsafe {
                *output.index_unchecked_mut(kept_pos) = kept;
            }
        }

        let mut h0 = 0.0f32;
        let mut h1 = 0.0f32;
        let mut h2 = 0.0f32;
        let mut h3 = 0.0f32;

        let mut row_offset = 0u32;
        while row_offset < 4 {
            let tile_row_base = (lid.y + row_offset) * OLD_TILE_STRIDE + lid.x;
            let tap_row = row_offset * 12;

            let mut col_offset = 0u32;
            while col_offset < 12 {
                let sample = unsafe { *tile.index_unchecked((tile_row_base + col_offset) as usize) };
                let tap = (tap_row + col_offset) as usize;

                let w0 = unsafe { *prescreener.index_unchecked(tap) };
                let w1 = unsafe { *prescreener.index_unchecked(48 + tap) };
                let w2 = unsafe { *prescreener.index_unchecked(96 + tap) };
                let w3 = unsafe { *prescreener.index_unchecked(144 + tap) };

                h0 += w0 * sample;
                h1 += w1 * sample;
                h2 += w2 * sample;
                h3 += w3 * sample;
                col_offset += 1;
            }

            row_offset += 1;
        }

        let b0_0 = unsafe { *prescreener.index_unchecked(192) };
        let b0_1 = unsafe { *prescreener.index_unchecked(193) };
        let b0_2 = unsafe { *prescreener.index_unchecked(194) };
        let b0_3 = unsafe { *prescreener.index_unchecked(195) };

        h0 += b0_0;
        h1 = elliott(h1 + b0_1);
        h2 = elliott(h2 + b0_2);
        h3 = elliott(h3 + b0_3);

        let b1_0 = unsafe { *prescreener.index_unchecked(212) };
        let b1_1 = unsafe { *prescreener.index_unchecked(213) };
        let b1_2 = unsafe { *prescreener.index_unchecked(214) };
        let b1_3 = unsafe { *prescreener.index_unchecked(215) };

        let g0_raw = dot4_bias(prescreener, 196, h0, h1, h2, h3, b1_0);
        let g1_raw = dot4_bias(prescreener, 200, h0, h1, h2, h3, b1_1);
        let g2_raw = dot4_bias(prescreener, 204, h0, h1, h2, h3, b1_2);
        let g3_raw = dot4_bias(prescreener, 208, h0, h1, h2, h3, b1_3);

        let g0 = elliott(g0_raw);
        let g1 = elliott(g1_raw);
        let g2 = elliott(g2_raw);
        let g3 = elliott(g3_raw);

        let b2_0 = unsafe { *prescreener.index_unchecked(248) };
        let b2_1 = unsafe { *prescreener.index_unchecked(249) };
        let b2_2 = unsafe { *prescreener.index_unchecked(250) };
        let b2_3 = unsafe { *prescreener.index_unchecked(251) };

        let hidden = (h0, h1, h2, h3);
        let layer1 = (g0, g1, g2, g3);
        let q0 = dot8_bias(prescreener, 216, hidden, layer1, b2_0);
        let q1 = dot8_bias(prescreener, 224, hidden, layer1, b2_1);
        let q2 = dot8_bias(prescreener, 232, hidden, layer1, b2_2);
        let q3 = dot8_bias(prescreener, 240, hidden, layer1, b2_3);

        let keep = if q0 < q1 { q1 } else { q0 };
        let other = if q2 < q3 { q3 } else { q2 };
        if other <= keep {
            let center_col = lid.x + 5;
            let sample_a = unsafe { *tile.index_unchecked((lid.y * OLD_TILE_STRIDE + center_col) as usize) };
            let sample_b =
                unsafe { *tile.index_unchecked(((lid.y + 1) * OLD_TILE_STRIDE + center_col) as usize) };
            let sample_c =
                unsafe { *tile.index_unchecked(((lid.y + 2) * OLD_TILE_STRIDE + center_col) as usize) };
            let sample_d =
                unsafe { *tile.index_unchecked(((lid.y + 3) * OLD_TILE_STRIDE + center_col) as usize) };
            let cubic = cubic_from_samples(sample_a, sample_b, sample_c, sample_d);
            let bounds = OutputBounds {
                clamp_limit: push.clamp_limit,
                peak: push.peak,
            };
            write_rebuilt_sample(
                output_mode,
                row,
                col,
                push.width,
                cubic,
                bounds,
                input,
                rebuilt,
                output,
            );
        } else {
            needs_predict = true;
        }
    }

    let need_count = u32::from(needs_predict);
    let (local_slot, total) = hillis_steele_exclusive_scan::<OLD_WG_THREADS, OLD_SCAN_STEPS, OLD_SCAN_SIZE>(
        scan, flat_lid, need_count,
    );

    if flat_lid == 0 && total > 0 {
        let global_counter = unsafe { counter.index_unchecked_mut(0) };
        let base = unsafe {
            atomic_i_add::<u32, { Scope::Device as u32 }, { Semantics::NONE.bits() }>(global_counter, total)
        };
        unsafe {
            *wg_base.index_unchecked_mut(0) = base;
        }
        update_indirect_groups_x(counter, base, total, push.pixels_per_wg);
    }

    workgroup_memory_barrier_with_group_sync();

    if needs_predict {
        let base = unsafe { *wg_base.index_unchecked(0) };
        let queue_index = (base + local_slot) as usize;
        unsafe {
            *queue.index_unchecked_mut(queue_index) = sample_pos;
        }
    }
}

#[expect(clippy::too_many_arguments)]
#[spirv(compute(threads(32, 4)))]
pub fn nnedi3_prescreen_new_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &Nnedi3PrescreenPush,
    #[spirv(spec_constant(id = 0, default = 0))] output_mode: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] prescreener: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] rebuilt: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] queue: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] counter: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] output: &mut [f32],
    #[spirv(workgroup)] tile: &mut [f32; NEW_TILE_SIZE],
    #[spirv(workgroup)] scan: &mut [u32; NEW_SCAN_SIZE],
    #[spirv(workgroup)] wg_base: &mut [u32; 1],
) {
    let row_base = if output_mode == OUTPUT_DH {
        wg_id.y * 4
    } else {
        row_base_for_wg(push, wg_id)
    };
    let parity = if output_mode == OUTPUT_DH {
        0
    } else {
        1 - (row_base & 1)
    };
    let wg_col_base = wg_id.x * 128;
    let flat_lid = lid.y * 32 + lid.x;

    let mut tile_index = flat_lid;
    while tile_index < NEW_TILE_LEN {
        let tile_row = tile_index / NEW_TILE_STRIDE;
        let tile_col = tile_index % NEW_TILE_STRIDE;
        let clamped_row = if output_mode == OUTPUT_DH {
            let sample_row = row_base as i32 - 1 + tile_row as i32;
            clamp_compact_row(sample_row, push.height)
        } else {
            let sample_row = row_base as i32 - 3 + (tile_row * 2) as i32;
            clamp_kept_row(sample_row, parity, push.height)
        };
        let sample_col = wg_col_base as i32 - 6 + tile_col as i32;
        let clamped_col = clamp_col(sample_col, push.width);
        let input_index = (clamped_row * push.width + clamped_col) as usize;
        let sample = unsafe { *input.index_unchecked(input_index) };
        unsafe {
            *tile.index_unchecked_mut(tile_index as usize) = sample;
        }

        tile_index += NEW_WG_THREADS;
    }

    workgroup_memory_barrier_with_group_sync();

    let row = if output_mode == OUTPUT_DH {
        row_base + lid.y
    } else {
        row_base + lid.y * 2
    };
    let col_base = wg_col_base + lid.x * 4;
    let in_bounds = col_base < push.width && row < push.height;

    let mut predict_mask = 0u32;

    if in_bounds {
        let tile_col_base = lid.x * 4;

        let mut h0 = 0.0f32;
        let mut h1 = 0.0f32;
        let mut h2 = 0.0f32;
        let mut h3 = 0.0f32;

        let mut row_offset = 0u32;
        while row_offset < 4 {
            let tile_row_base = (lid.y + row_offset) * NEW_TILE_STRIDE + tile_col_base;
            let tap_row = row_offset * 16;

            let mut col_offset = 0u32;
            while col_offset < 16 {
                let sample = unsafe { *tile.index_unchecked((tile_row_base + col_offset) as usize) };
                let tap = (tap_row + col_offset) as usize;

                let w0 = unsafe { *prescreener.index_unchecked(tap) };
                let w1 = unsafe { *prescreener.index_unchecked(64 + tap) };
                let w2 = unsafe { *prescreener.index_unchecked(128 + tap) };
                let w3 = unsafe { *prescreener.index_unchecked(192 + tap) };

                h0 += w0 * sample;
                h1 += w1 * sample;
                h2 += w2 * sample;
                h3 += w3 * sample;
                col_offset += 1;
            }

            row_offset += 1;
        }

        let b0_0 = unsafe { *prescreener.index_unchecked(256) };
        let b0_1 = unsafe { *prescreener.index_unchecked(257) };
        let b0_2 = unsafe { *prescreener.index_unchecked(258) };
        let b0_3 = unsafe { *prescreener.index_unchecked(259) };

        h0 = elliott(h0 + b0_0);
        h1 = elliott(h1 + b0_1);
        h2 = elliott(h2 + b0_2);
        h3 = elliott(h3 + b0_3);

        let b1_0 = unsafe { *prescreener.index_unchecked(276) };
        let b1_1 = unsafe { *prescreener.index_unchecked(277) };
        let b1_2 = unsafe { *prescreener.index_unchecked(278) };
        let b1_3 = unsafe { *prescreener.index_unchecked(279) };

        let d0 = dot4_bias(prescreener, 260, h0, h1, h2, h3, b1_0);
        let d1 = dot4_bias(prescreener, 264, h0, h1, h2, h3, b1_1);
        let d2 = dot4_bias(prescreener, 268, h0, h1, h2, h3, b1_2);
        let d3 = dot4_bias(prescreener, 272, h0, h1, h2, h3, b1_3);

        let kept_tile_row = lid.y + 1 + parity;
        let mut lane = 0u32;
        while lane < 4 {
            let col = col_base + lane;
            if col < push.width {
                let center_col = tile_col_base + 6 + lane;

                if output_mode == OUTPUT_FIELD {
                    let kept_tile_index = (kept_tile_row * NEW_TILE_STRIDE + center_col) as usize;
                    let kept = unsafe { *tile.index_unchecked(kept_tile_index) };
                    let kept_pos = ((row ^ 1) * push.width + col) as usize;
                    unsafe {
                        *output.index_unchecked_mut(kept_pos) = kept;
                    }
                } else if output_mode == OUTPUT_DH {
                    let kept_tile_index = ((lid.y + 1) * NEW_TILE_STRIDE + center_col) as usize;
                    let kept = unsafe { *tile.index_unchecked(kept_tile_index) };
                    let kept_pos = ((2 * row) * push.width + col) as usize;
                    unsafe {
                        *output.index_unchecked_mut(kept_pos) = kept;
                    }
                }

                let decision = match lane {
                    0 => d0,
                    1 => d1,
                    2 => d2,
                    _ => d3,
                };
                if decision > 0.0 {
                    let sample_a =
                        unsafe { *tile.index_unchecked((lid.y * NEW_TILE_STRIDE + center_col) as usize) };
                    let sample_b = unsafe {
                        *tile.index_unchecked(((lid.y + 1) * NEW_TILE_STRIDE + center_col) as usize)
                    };
                    let sample_c = unsafe {
                        *tile.index_unchecked(((lid.y + 2) * NEW_TILE_STRIDE + center_col) as usize)
                    };
                    let sample_d = unsafe {
                        *tile.index_unchecked(((lid.y + 3) * NEW_TILE_STRIDE + center_col) as usize)
                    };
                    let cubic = cubic_from_samples(sample_a, sample_b, sample_c, sample_d);
                    let bounds = OutputBounds {
                        clamp_limit: push.clamp_limit,
                        peak: push.peak,
                    };
                    write_rebuilt_sample(
                        output_mode,
                        row,
                        col,
                        push.width,
                        cubic,
                        bounds,
                        input,
                        rebuilt,
                        output,
                    );
                } else {
                    predict_mask |= 1u32 << lane;
                }
            }

            lane += 1;
        }
    }

    let need_count = predict_mask.count_ones();
    let (local_slot, total) = hillis_steele_exclusive_scan::<NEW_WG_THREADS, NEW_SCAN_STEPS, NEW_SCAN_SIZE>(
        scan, flat_lid, need_count,
    );

    if flat_lid == 0 && total > 0 {
        let global_counter = unsafe { counter.index_unchecked_mut(0) };
        let base = unsafe {
            atomic_i_add::<u32, { Scope::Device as u32 }, { Semantics::NONE.bits() }>(global_counter, total)
        };
        unsafe {
            *wg_base.index_unchecked_mut(0) = base;
        }
        update_indirect_groups_x(counter, base, total, push.pixels_per_wg);
    }

    workgroup_memory_barrier_with_group_sync();

    if need_count > 0 {
        let base = unsafe { *wg_base.index_unchecked(0) };
        let mut write_index = base + local_slot;
        let mut lane = 0u32;
        while lane < 4 {
            if (predict_mask & (1u32 << lane)) != 0 {
                let sample_pos = row * push.width + (col_base + lane);
                unsafe {
                    *queue.index_unchecked_mut(write_index as usize) = sample_pos;
                }
                write_index += 1;
            }

            lane += 1;
        }
    }
}
