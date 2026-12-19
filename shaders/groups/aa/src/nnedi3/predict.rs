use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::UVec3;
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;
use spirv_std::spirv;

use super::stats::{U64, WindowStats, window_stats_u32};
use super::{clamp_col, clamp_kept_row, elliott};

const SHARED_WEIGHTS: usize = 3072;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct Nnedi3PredictPush {
    pub width: u32,
    pub height: u32,
    pub xdim: u32,
    pub ydim: u32,
    pub neurons: u32,
    pub qual: u32,
    pub group_stride: u32,
}

#[expect(clippy::too_many_arguments)]
#[spirv(compute(threads(64)))]
pub fn nnedi3_predict_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &Nnedi3PredictPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] filters: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] biases: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] queue: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] counter: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] rebuilt: &mut [f32],
    #[spirv(workgroup)] shared_weights: &mut [f32; SHARED_WEIGHTS],
) {
    let count = unsafe { *counter.index_unchecked(0) };
    if count == 0 {
        return;
    }

    let active_groups = (count - 1) / 64 + 1;
    let group_index = wg_id.y * push.group_stride + wg_id.x;
    if group_index >= active_groups {
        return;
    }

    let group_base = group_index * 64;
    let active = group_base + lid.x < count;
    let taps = push.xdim * push.ydim;

    let mut sample_pos = 0u32;
    let mut parity = 0u32;
    let mut x0 = 0i32;
    let mut y_start = 0i32;
    let mut stats = WindowStats::ZERO;

    if active {
        sample_pos = unsafe { *queue.index_unchecked((group_base + lid.x) as usize) };
        let row = sample_pos / push.width;
        let col = sample_pos % push.width;
        parity = 1 - (row & 1);
        x0 = col as i32 - ((push.xdim / 2) as i32 - 1);
        y_start = row as i32 - (push.ydim as i32 - 1);

        let mut sum = 0u32;
        let mut sum_sq = U64::ZERO;
        let mut ry = 0u32;
        while ry < push.ydim {
            let sample_row = y_start + (ry * 2) as i32;
            let clamped_row = clamp_kept_row(sample_row, parity, push.height);
            let row_base = clamped_row * push.width;

            let mut jx = 0u32;
            while jx < push.xdim {
                let clamped_col = clamp_col(x0 + jx as i32, push.width);
                let sample = unsafe { *input.index_unchecked((row_base + clamped_col) as usize) };
                let sample_u32 = sample as u32;
                sum += sample_u32;
                sum_sq = sum_sq.add_u32(sample_u32 * sample_u32);
                jx += 1;
            }

            ry += 1;
        }

        stats = window_stats_u32(sum, sum_sq, taps);
    }

    let run_net = active && !stats.flat;
    let pair_taps = 2 * taps;
    let max_chunk = (SHARED_WEIGHTS as u32) / pair_taps;
    let chunk_neurons = if max_chunk < push.neurons {
        max_chunk
    } else {
        push.neurons
    };

    let mut pred_q0 = stats.mean;
    let mut pred_q1 = stats.mean;

    let mut qual_index = 0u32;
    while qual_index < push.qual {
        let mut v_sum = 0.0f32;
        let mut z_sum = 0.0f32;
        let qual_neuron_base = qual_index * push.neurons;

        let mut neuron_base = 0u32;
        while neuron_base < push.neurons {
            let remaining = push.neurons - neuron_base;
            let chunk = if chunk_neurons < remaining {
                chunk_neurons
            } else {
                remaining
            };
            let total_floats = chunk * pair_taps;
            let global_filter_base = (qual_neuron_base + neuron_base) * pair_taps;

            let mut load_index = lid.x;
            while load_index < total_floats {
                let weight = unsafe { *filters.index_unchecked((global_filter_base + load_index) as usize) };
                unsafe {
                    *shared_weights.index_unchecked_mut(load_index as usize) = weight;
                }
                load_index += 64;
            }

            workgroup_memory_barrier_with_group_sync();

            if run_net {
                let mut local_neuron = 0u32;
                while local_neuron < chunk {
                    let soft_base = local_neuron * pair_taps;
                    let ell_base = soft_base + taps;

                    let mut soft_acc = 0.0f32;
                    let mut ell_acc = 0.0f32;
                    let mut tap = 0u32;

                    let mut ry = 0u32;
                    while ry < push.ydim {
                        let sample_row = y_start + (ry * 2) as i32;
                        let clamped_row = clamp_kept_row(sample_row, parity, push.height);
                        let row_base = clamped_row * push.width;

                        let mut jx = 0u32;
                        while jx < push.xdim {
                            let clamped_col = clamp_col(x0 + jx as i32, push.width);
                            let sample = unsafe { *input.index_unchecked((row_base + clamped_col) as usize) };
                            let soft_weight =
                                unsafe { *shared_weights.index_unchecked((soft_base + tap) as usize) };
                            let ell_weight =
                                unsafe { *shared_weights.index_unchecked((ell_base + tap) as usize) };

                            soft_acc += soft_weight * sample;
                            ell_acc += ell_weight * sample;
                            tap += 1;
                            jx += 1;
                        }

                        ry += 1;
                    }

                    let bias_base = ((qual_neuron_base + neuron_base + local_neuron) * 2) as usize;
                    let soft_bias = unsafe { *biases.index_unchecked(bias_base) };
                    let ell_bias = unsafe { *biases.index_unchecked(bias_base + 1) };

                    let soft_input = soft_acc * stats.rho + soft_bias;
                    let ell_input = ell_acc * stats.rho + ell_bias;
                    let clamped_soft = soft_input.clamp(-80.0, 80.0);
                    let weight = clamped_soft.exp();
                    let ell_out = elliott(ell_input);

                    v_sum += weight * ell_out;
                    z_sum += weight;
                    local_neuron += 1;
                }
            }

            workgroup_memory_barrier_with_group_sync();

            neuron_base += chunk;
        }

        let prediction = if z_sum > 1e-10 {
            let scaled = (5.0 * v_sum) / z_sum;
            scaled * stats.sigma + stats.mean
        } else {
            stats.mean
        };

        if qual_index == 0 {
            pred_q0 = prediction;
        } else {
            pred_q1 = prediction;
        }

        qual_index += 1;
    }

    if active {
        let value = if stats.flat {
            stats.mean
        } else if push.qual == 1 {
            pred_q0
        } else {
            (pred_q0 + pred_q1) * 0.5
        };

        unsafe {
            *rebuilt.index_unchecked_mut(sample_pos as usize) = value;
        }
    }
}
