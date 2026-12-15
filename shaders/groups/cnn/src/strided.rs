use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::Sample;

const TILE_M: usize = 32;
const TILE_N: usize = 32;
const TILE_K: usize = 16;

#[derive(Clone, Copy)]
#[repr(C)]
pub struct StridedPush {
    pub width: u32,
    pub height: u32,
    pub channels: u32,
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "strided down kernel takes built-ins, bindings and shared tiles"
)]
fn strided_down_impl<S: Sample>(
    lid: UVec3,
    wg_id: UVec3,
    push: &StridedPush,
    input: &[S],
    weights: &[S],
    output: &mut [S],
    shared_a: &mut [f32; TILE_M * TILE_K],
    shared_b: &mut [f32; TILE_K * TILE_N],
) {
    let half_w = push.width / 2;
    let half_h = push.height / 2;
    let m_total = half_w * half_h;
    let in_channels = push.channels;
    let k_total = 4 * in_channels;
    let n_total = 2 * in_channels;

    let tile_m_base = wg_id.y * (TILE_M as u32);
    let tile_n_base = wg_id.x * (TILE_N as u32);
    let tid = lid.y * 16 + lid.x;

    let mut acc = [[0.0f32; 2]; 2];
    let mut k_base = 0u32;

    while k_base < k_total {
        let mut idx = tid;
        while idx < (TILE_M * TILE_K) as u32 {
            let m_local = idx / (TILE_K as u32);
            let k_local = idx % (TILE_K as u32);
            let m = tile_m_base + m_local;
            let k = k_base + k_local;

            let value = if m < m_total && k < k_total {
                let out_r = m / half_w;
                let out_c = m % half_w;
                let tap = k / in_channels;
                let ch = k % in_channels;
                let src_r = out_r * 2 + tap / 2;
                let src_c = out_c * 2 + tap % 2;
                let offset = ((src_r * push.width + src_c) * in_channels + ch) as usize;
                unsafe { input.index_unchecked(offset).to_f32() }
            } else {
                0.0f32
            };

            shared_a[idx as usize] = value;
            idx += 256;
        }

        let mut b_idx = tid;
        while b_idx < (TILE_K * TILE_N) as u32 {
            let k_local = b_idx / (TILE_N as u32);
            let n_local = b_idx % (TILE_N as u32);
            let k = k_base + k_local;
            let n = tile_n_base + n_local;

            let value = if k < k_total && n < n_total {
                let offset = (k * n_total + n) as usize;
                unsafe { weights.index_unchecked(offset).to_f32() }
            } else {
                0.0f32
            };

            shared_b[b_idx as usize] = value;
            b_idx += 256;
        }

        workgroup_memory_barrier_with_group_sync();

        let row0 = (lid.y * 2) as usize;
        let col0 = (lid.x * 2) as usize;
        for k in 0..TILE_K {
            let a0 = shared_a[row0 * TILE_K + k];
            let a1 = shared_a[(row0 + 1) * TILE_K + k];
            let b0 = shared_b[k * TILE_N + col0];
            let b1 = shared_b[k * TILE_N + col0 + 1];

            acc[0][0] += a0 * b0;
            acc[0][1] += a0 * b1;
            acc[1][0] += a1 * b0;
            acc[1][1] += a1 * b1;
        }

        workgroup_memory_barrier_with_group_sync();
        k_base += TILE_K as u32;
    }

    for dm in 0..2u32 {
        let m = tile_m_base + lid.y * 2 + dm;
        for dn in 0..2u32 {
            let n = tile_n_base + lid.x * 2 + dn;
            if m < m_total && n < n_total {
                let offset = (m * n_total + n) as usize;
                unsafe {
                    *output.index_unchecked_mut(offset) = S::from_f32(acc[dm as usize][dn as usize]);
                }
            }
        }
    }
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "strided up kernel takes built-ins, bindings and shared tiles"
)]
fn strided_up_impl<S: Sample>(
    lid: UVec3,
    wg_id: UVec3,
    push: &StridedPush,
    input: &[S],
    weights: &[S],
    output: &mut [S],
    shared_a: &mut [f32; TILE_M * TILE_K],
    shared_b: &mut [f32; TILE_K * TILE_N],
) {
    let m_total = push.width * push.height;
    let in_channels = push.channels;
    let out_channels = in_channels / 2;
    let n_total = 4 * out_channels;
    let out_width = push.width * 2;

    let tile_m_base = wg_id.y * (TILE_M as u32);
    let tile_n_base = wg_id.x * (TILE_N as u32);
    let tid = lid.y * 16 + lid.x;

    let mut acc = [[0.0f32; 2]; 2];
    let mut k_base = 0u32;

    while k_base < in_channels {
        let mut idx = tid;
        while idx < (TILE_M * TILE_K) as u32 {
            let m_local = idx / (TILE_K as u32);
            let k_local = idx % (TILE_K as u32);
            let m = tile_m_base + m_local;
            let k = k_base + k_local;

            let value = if m < m_total && k < in_channels {
                let offset = (m * in_channels + k) as usize;
                unsafe { input.index_unchecked(offset).to_f32() }
            } else {
                0.0f32
            };

            shared_a[idx as usize] = value;
            idx += 256;
        }

        let mut b_idx = tid;
        while b_idx < (TILE_K * TILE_N) as u32 {
            let k_local = b_idx / (TILE_N as u32);
            let n_local = b_idx % (TILE_N as u32);
            let k = k_base + k_local;
            let n = tile_n_base + n_local;

            let value = if k < in_channels && n < n_total {
                let offset = (k * n_total + n) as usize;
                unsafe { weights.index_unchecked(offset).to_f32() }
            } else {
                0.0f32
            };

            shared_b[b_idx as usize] = value;
            b_idx += 256;
        }

        workgroup_memory_barrier_with_group_sync();

        let row0 = (lid.y * 2) as usize;
        let col0 = (lid.x * 2) as usize;
        for k in 0..TILE_K {
            let a0 = shared_a[row0 * TILE_K + k];
            let a1 = shared_a[(row0 + 1) * TILE_K + k];
            let b0 = shared_b[k * TILE_N + col0];
            let b1 = shared_b[k * TILE_N + col0 + 1];

            acc[0][0] += a0 * b0;
            acc[0][1] += a0 * b1;
            acc[1][0] += a1 * b0;
            acc[1][1] += a1 * b1;
        }

        workgroup_memory_barrier_with_group_sync();
        k_base += TILE_K as u32;
    }

    for dm in 0..2u32 {
        let m = tile_m_base + lid.y * 2 + dm;
        for dn in 0..2u32 {
            let n = tile_n_base + lid.x * 2 + dn;
            if m < m_total && n < n_total {
                let in_r = m / push.width;
                let in_c = m % push.width;
                let tap = n / out_channels;
                let ch = n % out_channels;
                let out_r = in_r * 2 + tap / 2;
                let out_c = in_c * 2 + tap % 2;
                let offset = ((out_r * out_width + out_c) * out_channels + ch) as usize;
                unsafe {
                    *output.index_unchecked_mut(offset) = S::from_f32(acc[dm as usize][dn as usize]);
                }
            }
        }
    }
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point takes built-ins, bindings and workgroup scratch"
)]
pub fn cnn_strided_down_f32(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &StridedPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
    #[spirv(workgroup)] shared_a: &mut [f32; TILE_M * TILE_K],
    #[spirv(workgroup)] shared_b: &mut [f32; TILE_K * TILE_N],
) {
    strided_down_impl(lid, wg_id, push, input, weights, output, shared_a, shared_b);
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point takes built-ins, bindings and workgroup scratch"
)]
pub fn cnn_strided_down_f16(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &StridedPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f16],
    #[spirv(workgroup)] shared_a: &mut [f32; TILE_M * TILE_K],
    #[spirv(workgroup)] shared_b: &mut [f32; TILE_K * TILE_N],
) {
    strided_down_impl(lid, wg_id, push, input, weights, output, shared_a, shared_b);
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point takes built-ins, bindings and workgroup scratch"
)]
pub fn cnn_strided_up_f32(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &StridedPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
    #[spirv(workgroup)] shared_a: &mut [f32; TILE_M * TILE_K],
    #[spirv(workgroup)] shared_b: &mut [f32; TILE_K * TILE_N],
) {
    strided_up_impl(lid, wg_id, push, input, weights, output, shared_a, shared_b);
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point takes built-ins, bindings and workgroup scratch"
)]
pub fn cnn_strided_up_f16(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &StridedPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f16],
    #[spirv(workgroup)] shared_a: &mut [f32; TILE_M * TILE_K],
    #[spirv(workgroup)] shared_b: &mut [f32; TILE_K * TILE_N],
) {
    strided_up_impl(lid, wg_id, push, input, weights, output, shared_a, shared_b);
}
