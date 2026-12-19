use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::{
    IndexUnchecked,
    atomic_i_add,
    atomic_load,
    atomic_store,
    atomic_u_max,
    workgroup_memory_barrier_with_group_sync,
};
use spirv_std::glam::UVec3;
use spirv_std::memory::{Scope, Semantics};
use spirv_std::spirv;

use super::{
    OUTPUT_FIELD,
    OutputBounds,
    clamp_col,
    clamp_kept_row,
    copy_paired_kept,
    cubic_sample,
    elliott,
    write_rebuilt_sample,
};

#[repr(C)]
#[derive(Copy, Clone)]
pub struct Nnedi3PrescreenPush {
    pub width: u32,
    pub height: u32,
    pub first_rebuilt: u32,
    pub row_step: u32,
    pub total_units: u32,
    pub row_stride: u32,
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
#[spirv(compute(threads(256)))]
pub fn nnedi3_prescreen_old_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &Nnedi3PrescreenPush,
    #[spirv(spec_constant(id = 0, default = 0))] output_mode: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] prescreener: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] rebuilt: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] queue: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] counter: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] output: &mut [f32],
    #[spirv(workgroup)] wg_count: &mut [u32; 1],
    #[spirv(workgroup)] wg_base: &mut [u32; 1],
) {
    let unit_index = linear_id_2d(gid.x, gid.y, push.row_stride);
    let in_bounds = unit_index < push.total_units;

    let mut needs_predict = false;
    let mut sample_pos = 0u32;

    if in_bounds {
        let field_row = unit_index / push.width;
        let col = unit_index % push.width;
        let row = push.first_rebuilt + push.row_step * field_row;
        let parity = 1 - (row & 1);
        sample_pos = row * push.width + col;

        if output_mode == OUTPUT_FIELD {
            copy_paired_kept(input, output, row, col, push.width);
        }

        let mut h0 = 0.0f32;
        let mut h1 = 0.0f32;
        let mut h2 = 0.0f32;
        let mut h3 = 0.0f32;

        let mut row_offset = 0u32;
        while row_offset < 4 {
            let sample_row = row as i32 - 3 + (row_offset * 2) as i32;
            let clamped_row = clamp_kept_row(sample_row, parity, push.height);
            let row_base = clamped_row * push.width;
            let tap_row = row_offset * 12;

            let mut col_offset = 0u32;
            while col_offset < 12 {
                let sample_col = col as i32 - 5 + col_offset as i32;
                let clamped_col = clamp_col(sample_col, push.width);
                let sample = unsafe { *input.index_unchecked((row_base + clamped_col) as usize) };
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
            let cubic = cubic_sample(input, push.width, push.height, parity, row as i32, col as i32);
            let bounds = OutputBounds {
                clamp_limit: push.clamp_limit,
                peak: push.peak,
            };
            write_rebuilt_sample(output_mode, sample_pos, cubic, bounds, input, rebuilt, output);
        } else {
            needs_predict = true;
        }
    }

    let count_slot = unsafe { wg_count.index_unchecked_mut(0) };
    if lid.x == 0 {
        unsafe {
            atomic_store::<u32, { Scope::Workgroup as u32 }, { Semantics::NONE.bits() }>(count_slot, 0);
        }
    }

    workgroup_memory_barrier_with_group_sync();

    let mut local_slot = 0u32;
    if needs_predict {
        local_slot = unsafe {
            atomic_i_add::<u32, { Scope::Workgroup as u32 }, { Semantics::NONE.bits() }>(count_slot, 1)
        };
    }

    workgroup_memory_barrier_with_group_sync();

    if lid.x == 0 {
        let total = unsafe {
            atomic_load::<u32, { Scope::Workgroup as u32 }, { Semantics::NONE.bits() }>(count_slot)
        };
        if total > 0 {
            let global_counter = unsafe { counter.index_unchecked_mut(0) };
            let base = unsafe {
                atomic_i_add::<u32, { Scope::Device as u32 }, { Semantics::NONE.bits() }>(
                    global_counter,
                    total,
                )
            };
            unsafe {
                *wg_base.index_unchecked_mut(0) = base;
            }
            update_indirect_groups_x(counter, base, total, push.pixels_per_wg);
        }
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
#[spirv(compute(threads(64)))]
pub fn nnedi3_prescreen_new_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &Nnedi3PrescreenPush,
    #[spirv(spec_constant(id = 0, default = 0))] output_mode: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] prescreener: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] rebuilt: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] queue: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] counter: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] output: &mut [f32],
    #[spirv(workgroup)] wg_count: &mut [u32; 1],
    #[spirv(workgroup)] wg_base: &mut [u32; 1],
) {
    let unit_index = linear_id_2d(gid.x, gid.y, push.row_stride);
    let in_bounds = unit_index < push.total_units;

    let mut predict_mask = 0u32;
    let mut row = 0u32;
    let mut col_base = 0u32;

    if in_bounds {
        let groups_per_row = push.width.div_ceil(4);
        let field_row = unit_index / groups_per_row;
        let group_col = unit_index % groups_per_row;
        col_base = group_col * 4;
        row = push.first_rebuilt + push.row_step * field_row;
        let parity = 1 - (row & 1);

        let mut h0 = 0.0f32;
        let mut h1 = 0.0f32;
        let mut h2 = 0.0f32;
        let mut h3 = 0.0f32;

        let mut row_offset = 0u32;
        while row_offset < 4 {
            let sample_row = row as i32 - 3 + (row_offset * 2) as i32;
            let clamped_row = clamp_kept_row(sample_row, parity, push.height);
            let row_base = clamped_row * push.width;
            let tap_row = row_offset * 16;

            let mut col_offset = 0u32;
            while col_offset < 16 {
                let sample_col = col_base as i32 - 6 + col_offset as i32;
                let clamped_col = clamp_col(sample_col, push.width);
                let sample = unsafe { *input.index_unchecked((row_base + clamped_col) as usize) };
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

        let mut lane = 0u32;
        while lane < 4 {
            let col = col_base + lane;
            if col < push.width {
                if output_mode == OUTPUT_FIELD {
                    copy_paired_kept(input, output, row, col, push.width);
                }

                let decision = match lane {
                    0 => d0,
                    1 => d1,
                    2 => d2,
                    _ => d3,
                };
                if decision > 0.0 {
                    let sample_pos = row * push.width + col;
                    let cubic = cubic_sample(input, push.width, push.height, parity, row as i32, col as i32);
                    let bounds = OutputBounds {
                        clamp_limit: push.clamp_limit,
                        peak: push.peak,
                    };
                    write_rebuilt_sample(output_mode, sample_pos, cubic, bounds, input, rebuilt, output);
                } else {
                    predict_mask |= 1u32 << lane;
                }
            }

            lane += 1;
        }
    }

    let need_count = predict_mask.count_ones();
    let count_slot = unsafe { wg_count.index_unchecked_mut(0) };
    if lid.x == 0 {
        unsafe {
            atomic_store::<u32, { Scope::Workgroup as u32 }, { Semantics::NONE.bits() }>(count_slot, 0);
        }
    }

    workgroup_memory_barrier_with_group_sync();

    let mut local_slot = 0u32;
    if need_count > 0 {
        local_slot = unsafe {
            atomic_i_add::<u32, { Scope::Workgroup as u32 }, { Semantics::NONE.bits() }>(
                count_slot, need_count,
            )
        };
    }

    workgroup_memory_barrier_with_group_sync();

    if lid.x == 0 {
        let total = unsafe {
            atomic_load::<u32, { Scope::Workgroup as u32 }, { Semantics::NONE.bits() }>(count_slot)
        };
        if total > 0 {
            let global_counter = unsafe { counter.index_unchecked_mut(0) };
            let base = unsafe {
                atomic_i_add::<u32, { Scope::Device as u32 }, { Semantics::NONE.bits() }>(
                    global_counter,
                    total,
                )
            };
            unsafe {
                *wg_base.index_unchecked_mut(0) = base;
            }
            update_indirect_groups_x(counter, base, total, push.pixels_per_wg);
        }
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
