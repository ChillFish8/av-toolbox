use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::{FLAG_BIAS, FLAG_RESIDUAL, FLAG_SKIP, Sample, apply_activation};

const K_TILE: usize = 16;

#[derive(Clone, Copy)]
#[repr(C)]
pub struct IgemmPush {
    pub width: u32,
    pub height: u32,
    pub features: u32,
    pub flags: u32,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct GemmPush {
    pub rows: u32,
    pub depth: u32,
    pub columns: u32,
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "epilogue store takes output buffers, coordinates and accumulator"
)]
fn store_epilogue<S: Sample>(
    value: f32,
    m: u32,
    n: u32,
    m_total: u32,
    features: u32,
    flags: u32,
    bias: &[S],
    residual: &[S],
    skip: &[S],
    output: &mut [S],
) {
    if m >= m_total || n >= features {
        return;
    }

    let out_index = (m * features + n) as usize;
    let mut result = value;

    if (flags & FLAG_BIAS) != 0 {
        result += unsafe { bias.index_unchecked(n as usize).to_f32() };
    }

    result = apply_activation(result, flags);

    if (flags & FLAG_RESIDUAL) != 0 {
        result += unsafe { residual.index_unchecked(out_index).to_f32() };
    }

    if (flags & FLAG_SKIP) != 0 {
        result += unsafe { skip.index_unchecked(out_index).to_f32() };
    }

    unsafe {
        *output.index_unchecked_mut(out_index) = S::from_f32(result);
    }
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "tiled implicit-GEMM helper takes built-ins, buffers and shared tiles"
)]
fn igemm_tiled_impl<S: Sample, const TM: usize, const TN: usize, const SA: usize, const SB: usize>(
    lid: UVec3,
    wg_id: UVec3,
    push: &IgemmPush,
    input: &[S],
    weights: &[S],
    bias: &[S],
    residual: &[S],
    skip: &[S],
    output: &mut [S],
    shared_a: &mut [f32; SA],
    shared_b: &mut [f32; SB],
    shared_coords: &mut [i32; 128],
) {
    let tile_m = 16 * TM;
    let tile_n = 16 * TN;
    let m_total = push.width * push.height;
    let features = push.features;

    let tile_m_base = wg_id.x * (tile_m as u32);
    let tile_n_base = wg_id.y * (tile_n as u32);
    let tid = lid.y * 16 + lid.x;

    if (tid as usize) < tile_m {
        let m = tile_m_base + tid;
        shared_coords[tid as usize] = (m / push.width) as i32;
        shared_coords[64 + tid as usize] = (m % push.width) as i32;
    }

    workgroup_memory_barrier_with_group_sync();

    let mut acc = [[0.0f32; TN]; TM];

    for tap in 0..9u32 {
        let tap_row = (tap / 3) as i32 - 1;
        let tap_col = (tap % 3) as i32 - 1;
        let mut in_ch_base = 0u32;

        while in_ch_base < features {
            let mut a_idx = tid;
            while a_idx < (tile_m * K_TILE) as u32 {
                let m_local = a_idx / (K_TILE as u32);
                let k_local = a_idx % (K_TILE as u32);
                let m = tile_m_base + m_local;
                let in_ch = in_ch_base + k_local;
                let src_row = shared_coords[m_local as usize] + tap_row;
                let src_col = shared_coords[64 + m_local as usize] + tap_col;
                let inside = m < m_total
                    && in_ch < features
                    && src_row >= 0
                    && src_col >= 0
                    && src_row < push.height as i32
                    && src_col < push.width as i32;
                let value = if inside {
                    let offset = ((src_row as u32 * push.width + src_col as u32) * features + in_ch) as usize;
                    unsafe { input.index_unchecked(offset).to_f32() }
                } else {
                    0.0f32
                };
                shared_a[a_idx as usize] = value;
                a_idx += 256;
            }

            let mut b_idx = tid;
            while b_idx < (tile_n * K_TILE) as u32 {
                let n_local = b_idx / (K_TILE as u32);
                let k_local = b_idx % (K_TILE as u32);
                let n = tile_n_base + n_local;
                let in_ch = in_ch_base + k_local;
                let value = if n < features && in_ch < features {
                    let offset = ((n * 9 + tap) * features + in_ch) as usize;
                    unsafe { weights.index_unchecked(offset).to_f32() }
                } else {
                    0.0f32
                };
                shared_b[(k_local as usize) * tile_n + (n_local as usize)] = value;
                b_idx += 256;
            }

            workgroup_memory_barrier_with_group_sync();

            let row_base = (lid.y as usize) * TM;
            let col_base = (lid.x as usize) * TN;
            for k in 0..K_TILE {
                let mut a_reg = [0.0f32; TM];
                for dm in 0..TM {
                    a_reg[dm] = shared_a[(row_base + dm) * K_TILE + k];
                }

                let mut b_reg = [0.0f32; TN];
                for dn in 0..TN {
                    b_reg[dn] = shared_b[k * tile_n + col_base + dn];
                }

                for dm in 0..TM {
                    for dn in 0..TN {
                        acc[dm][dn] += a_reg[dm] * b_reg[dn];
                    }
                }
            }

            workgroup_memory_barrier_with_group_sync();
            in_ch_base += K_TILE as u32;
        }
    }

    #[expect(
        clippy::needless_range_loop,
        reason = "rust-gpu cannot unsize fixed arrays into slice iterators"
    )]
    for dm in 0..TM {
        let m = tile_m_base + (lid.y as usize * TM + dm) as u32;
        for dn in 0..TN {
            let n = tile_n_base + (lid.x as usize * TN + dn) as u32;
            store_epilogue(
                acc[dm][dn],
                m,
                n,
                m_total,
                features,
                push.flags,
                bias,
                residual,
                skip,
                output,
            );
        }
    }
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "tiled GEMM helper takes built-ins, buffers and shared tiles"
)]
fn gemm_32x32_impl<S: Sample>(
    lid: UVec3,
    wg_id: UVec3,
    push: &GemmPush,
    lhs: &[S],
    rhs: &[S],
    output: &mut [S],
    shared_a: &mut [f32; 32 * K_TILE],
    shared_b: &mut [f32; K_TILE * 32],
) {
    let tile_m_base = wg_id.x * 32;
    let tile_n_base = wg_id.y * 32;
    let tid = lid.y * 16 + lid.x;

    let mut acc = [[0.0f32; 2]; 2];
    let mut k_base = 0u32;

    while k_base < push.depth {
        let mut a_idx = tid;
        while a_idx < (32 * K_TILE) as u32 {
            let m_local = a_idx / (K_TILE as u32);
            let k_local = a_idx % (K_TILE as u32);
            let m = tile_m_base + m_local;
            let k = k_base + k_local;
            let value = if m < push.rows && k < push.depth {
                unsafe { lhs.index_unchecked((m * push.depth + k) as usize).to_f32() }
            } else {
                0.0f32
            };
            shared_a[a_idx as usize] = value;
            a_idx += 256;
        }

        let mut b_idx = tid;
        while b_idx < (K_TILE * 32) as u32 {
            let k_local = b_idx / 32;
            let n_local = b_idx % 32;
            let k = k_base + k_local;
            let n = tile_n_base + n_local;
            let value = if k < push.depth && n < push.columns {
                unsafe { rhs.index_unchecked((k * push.columns + n) as usize).to_f32() }
            } else {
                0.0f32
            };
            shared_b[b_idx as usize] = value;
            b_idx += 256;
        }

        workgroup_memory_barrier_with_group_sync();

        let row0 = (lid.y * 2) as usize;
        let col0 = (lid.x * 2) as usize;
        for k in 0..K_TILE {
            let a0 = shared_a[row0 * K_TILE + k];
            let a1 = shared_a[(row0 + 1) * K_TILE + k];
            let b0 = shared_b[k * 32 + col0];
            let b1 = shared_b[k * 32 + col0 + 1];

            acc[0][0] += a0 * b0;
            acc[0][1] += a0 * b1;
            acc[1][0] += a1 * b0;
            acc[1][1] += a1 * b1;
        }

        workgroup_memory_barrier_with_group_sync();
        k_base += K_TILE as u32;
    }

    for dm in 0..2u32 {
        let m = tile_m_base + lid.y * 2 + dm;
        for dn in 0..2u32 {
            let n = tile_n_base + lid.x * 2 + dn;
            if m < push.rows && n < push.columns {
                let offset = (m * push.columns + n) as usize;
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
pub fn cnn_igemm_32x32_f32(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &IgemmPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] bias: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] residual: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] skip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] output: &mut [f32],
    #[spirv(workgroup)] shared_a: &mut [f32; 32 * K_TILE],
    #[spirv(workgroup)] shared_b: &mut [f32; K_TILE * 32],
    #[spirv(workgroup)] shared_coords: &mut [i32; 128],
) {
    igemm_tiled_impl::<f32, 2, 2, { 32 * K_TILE }, { K_TILE * 32 }>(
        lid,
        wg_id,
        push,
        input,
        weights,
        bias,
        residual,
        skip,
        output,
        shared_a,
        shared_b,
        shared_coords,
    );
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point takes built-ins, bindings and workgroup scratch"
)]
pub fn cnn_igemm_32x32_f16(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &IgemmPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] bias: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] residual: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] skip: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] output: &mut [f16],
    #[spirv(workgroup)] shared_a: &mut [f32; 32 * K_TILE],
    #[spirv(workgroup)] shared_b: &mut [f32; K_TILE * 32],
    #[spirv(workgroup)] shared_coords: &mut [i32; 128],
) {
    igemm_tiled_impl::<f16, 2, 2, { 32 * K_TILE }, { K_TILE * 32 }>(
        lid,
        wg_id,
        push,
        input,
        weights,
        bias,
        residual,
        skip,
        output,
        shared_a,
        shared_b,
        shared_coords,
    );
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point takes built-ins, bindings and workgroup scratch"
)]
pub fn cnn_igemm_32x64_f32(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &IgemmPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] bias: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] residual: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] skip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] output: &mut [f32],
    #[spirv(workgroup)] shared_a: &mut [f32; 32 * K_TILE],
    #[spirv(workgroup)] shared_b: &mut [f32; K_TILE * 64],
    #[spirv(workgroup)] shared_coords: &mut [i32; 128],
) {
    igemm_tiled_impl::<f32, 2, 4, { 32 * K_TILE }, { K_TILE * 64 }>(
        lid,
        wg_id,
        push,
        input,
        weights,
        bias,
        residual,
        skip,
        output,
        shared_a,
        shared_b,
        shared_coords,
    );
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point takes built-ins, bindings and workgroup scratch"
)]
pub fn cnn_igemm_32x64_f16(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &IgemmPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] bias: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] residual: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] skip: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] output: &mut [f16],
    #[spirv(workgroup)] shared_a: &mut [f32; 32 * K_TILE],
    #[spirv(workgroup)] shared_b: &mut [f32; K_TILE * 64],
    #[spirv(workgroup)] shared_coords: &mut [i32; 128],
) {
    igemm_tiled_impl::<f16, 2, 4, { 32 * K_TILE }, { K_TILE * 64 }>(
        lid,
        wg_id,
        push,
        input,
        weights,
        bias,
        residual,
        skip,
        output,
        shared_a,
        shared_b,
        shared_coords,
    );
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point takes built-ins, bindings and workgroup scratch"
)]
pub fn cnn_igemm_64x64_f32(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &IgemmPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] bias: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] residual: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] skip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] output: &mut [f32],
    #[spirv(workgroup)] shared_a: &mut [f32; 64 * K_TILE],
    #[spirv(workgroup)] shared_b: &mut [f32; K_TILE * 64],
    #[spirv(workgroup)] shared_coords: &mut [i32; 128],
) {
    igemm_tiled_impl::<f32, 4, 4, { 64 * K_TILE }, { K_TILE * 64 }>(
        lid,
        wg_id,
        push,
        input,
        weights,
        bias,
        residual,
        skip,
        output,
        shared_a,
        shared_b,
        shared_coords,
    );
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point takes built-ins, bindings and workgroup scratch"
)]
pub fn cnn_igemm_64x64_f16(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &IgemmPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] bias: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] residual: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] skip: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] output: &mut [f16],
    #[spirv(workgroup)] shared_a: &mut [f32; 64 * K_TILE],
    #[spirv(workgroup)] shared_b: &mut [f32; K_TILE * 64],
    #[spirv(workgroup)] shared_coords: &mut [i32; 128],
) {
    igemm_tiled_impl::<f16, 4, 4, { 64 * K_TILE }, { K_TILE * 64 }>(
        lid,
        wg_id,
        push,
        input,
        weights,
        bias,
        residual,
        skip,
        output,
        shared_a,
        shared_b,
        shared_coords,
    );
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point takes built-ins, bindings and workgroup scratch"
)]
pub fn cnn_gemm_f32(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &GemmPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] lhs: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] rhs: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
    #[spirv(workgroup)] shared_a: &mut [f32; 32 * K_TILE],
    #[spirv(workgroup)] shared_b: &mut [f32; K_TILE * 32],
) {
    gemm_32x32_impl(lid, wg_id, push, lhs, rhs, output, shared_a, shared_b);
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point takes built-ins, bindings and workgroup scratch"
)]
pub fn cnn_gemm_f16(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &GemmPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] lhs: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] rhs: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f16],
    #[spirv(workgroup)] shared_a: &mut [f32; 32 * K_TILE],
    #[spirv(workgroup)] shared_b: &mut [f32; K_TILE * 32],
) {
    gemm_32x32_impl(lid, wg_id, push, lhs, rhs, output, shared_a, shared_b);
}
