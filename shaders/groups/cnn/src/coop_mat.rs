#[cfg(target_arch = "spirv")]
use core::arch::asm;
#[cfg(target_arch = "spirv")]
use core::mem::MaybeUninit;

use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::cooperative_matrix::{
    COLUMN_MAJOR,
    CooperativeMatrix,
    MATRIX_A,
    MATRIX_ACCUMULATOR,
    MATRIX_B,
    MatrixLayout,
    ROW_MAJOR,
    mul_add,
};
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::{FLAG_BIAS, FLAG_RESIDUAL, FLAG_SKIP, apply_activation};

#[derive(Clone, Copy)]
#[repr(C)]
pub struct CoopIgemmPush {
    pub width: u32,
    pub height: u32,
    pub features: u32,
    pub flags: u32,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct CoopGemmPush {
    pub rows: u32,
    pub depth: u32,
    pub columns: u32,
}

const STRIDE_64: usize = 24;

#[inline(always)]
pub(crate) unsafe fn load_workgroup_at<T, const USE: u32, const R: u32, const C: u32, const N: usize>(
    array: &[T; N],
    offset: usize,
    layout: MatrixLayout,
    stride: u32,
) -> CooperativeMatrix<T, USE, R, C> {
    #[cfg(target_arch = "spirv")]
    unsafe {
        let mut result = MaybeUninit::<CooperativeMatrix<T, USE, R, C>>::uninit();
        let layout_u32 = layout as u32;
        let ptr: *const T = array.index_unchecked(offset);
        asm!(
            "%u32 = OpTypeInt 32 0",
            "%layout = OpLoad %u32 {layout}",
            "%stride = OpLoad %u32 {stride}",
            "%result = OpCooperativeMatrixLoadKHR typeof* {out} {ptr} %layout %stride",
            "OpStore {out} %result",
            ptr = in(reg) ptr,
            layout = in(reg) &layout_u32,
            stride = in(reg) &stride,
            out = in(reg) result.as_mut_ptr(),
        );
        result.assume_init()
    }

    #[cfg(not(target_arch = "spirv"))]
    {
        let _ = (array, offset, layout, stride);
        unreachable!("cooperative matrix load is GPU-only")
    }
}

#[inline(always)]
pub(crate) unsafe fn store_workgroup_at<T, const USE: u32, const R: u32, const C: u32, const N: usize>(
    matrix: CooperativeMatrix<T, USE, R, C>,
    array: &mut [T; N],
    offset: usize,
    layout: MatrixLayout,
    stride: u32,
) {
    #[cfg(target_arch = "spirv")]
    unsafe {
        let layout_u32 = layout as u32;
        let ptr: *mut T = array.index_unchecked_mut(offset);
        asm!(
            "%u32 = OpTypeInt 32 0",
            "%layout = OpLoad %u32 {layout}",
            "%stride = OpLoad %u32 {stride}",
            "%matrix = OpLoad _ {matrix}",
            "OpCooperativeMatrixStoreKHR {ptr} %matrix %layout %stride",
            ptr = in(reg) ptr,
            matrix = in(reg) &matrix,
            layout = in(reg) &layout_u32,
            stride = in(reg) &stride,
        );
    }

    #[cfg(not(target_arch = "spirv"))]
    {
        let _ = (matrix, array, offset, layout, stride);
        unreachable!("cooperative matrix store is GPU-only")
    }
}

#[inline(always)]
unsafe fn load_workgroup<T, const USE: u32, const R: u32, const C: u32>(
    array: &[T; 256],
    layout: MatrixLayout,
    stride: u32,
) -> CooperativeMatrix<T, USE, R, C> {
    unsafe { load_workgroup_at(array, 0, layout, stride) }
}

#[inline(always)]
unsafe fn store_workgroup<T, const USE: u32, const R: u32, const C: u32>(
    matrix: CooperativeMatrix<T, USE, R, C>,
    array: &mut [T; 256],
    layout: MatrixLayout,
    stride: u32,
) {
    unsafe { store_workgroup_at(matrix, array, 0, layout, stride) };
}

#[inline(always)]
fn load_im2col_f16(input: &[f16], m: u32, k: u32, width: u32, height: u32, features: u32) -> f16 {
    let m_total = width * height;
    let k_total = 9 * features;
    if m >= m_total || k >= k_total {
        return 0.0f32 as f16;
    }

    let tap = k / features;
    let in_ch = k % features;
    let out_r = (m / width) as i32;
    let out_c = (m % width) as i32;
    let src_r = out_r + (tap / 3) as i32 - 1;
    let src_c = out_c + (tap % 3) as i32 - 1;
    let inside = src_r >= 0 && src_c >= 0 && src_r < height as i32 && src_c < width as i32;

    if inside {
        let offset = ((src_r as u32 * width + src_c as u32) * features + in_ch) as usize;
        unsafe { *input.index_unchecked(offset) }
    } else {
        0.0f32 as f16
    }
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "cooperative matrix implicit-GEMM helper takes built-ins, buffers and shared tiles"
)]
fn coop_igemm_impl<const WG: u32>(
    lid: UVec3,
    wg_id: UVec3,
    push: &CoopIgemmPush,
    input: &[f16],
    weights: &[f16],
    bias: &[f16],
    residual: &[f16],
    skip: &[f16],
    output: &mut [f16],
    shared_a: &mut [f16; 256],
    shared_b: &mut [f16; 256],
    shared_c: &mut [f32; 256],
) {
    let tid = lid.x;
    let m_total = push.width * push.height;
    let features = push.features;
    let k_total = 9 * features;
    let tile_m_base = wg_id.x * 16;
    let tile_n_base = wg_id.y * 16;

    let mut init_idx = tid;
    while init_idx < 256 {
        shared_c[init_idx as usize] = 0.0f32;
        init_idx += WG;
    }
    workgroup_memory_barrier_with_group_sync();

    let mut acc = unsafe { load_workgroup::<f32, MATRIX_ACCUMULATOR, 16, 16>(shared_c, ROW_MAJOR, 16) };

    let mut k_base = 0u32;
    while k_base < k_total {
        let mut idx = tid;
        while idx < 256 {
            let row = idx / 16;
            let col = idx % 16;
            let m = tile_m_base + row;
            let k = k_base + col;
            shared_a[idx as usize] = load_im2col_f16(input, m, k, push.width, push.height, features);

            let n = tile_n_base + row;
            let w_val = if n < features && k < k_total {
                unsafe { *weights.index_unchecked((n * k_total + k) as usize) }
            } else {
                0.0f32 as f16
            };
            shared_b[idx as usize] = w_val;

            idx += WG;
        }
        workgroup_memory_barrier_with_group_sync();

        let mat_a = unsafe { load_workgroup::<f16, MATRIX_A, 16, 16>(shared_a, ROW_MAJOR, 16) };
        let mat_b = unsafe { load_workgroup::<f16, MATRIX_B, 16, 16>(shared_b, COLUMN_MAJOR, 16) };
        acc = mul_add(mat_a, mat_b, acc);

        workgroup_memory_barrier_with_group_sync();
        k_base += 16;
    }

    unsafe {
        store_workgroup(acc, shared_c, ROW_MAJOR, 16);
    }
    workgroup_memory_barrier_with_group_sync();

    let mut out_idx = tid;
    while out_idx < 256 {
        let m_local = out_idx / 16;
        let n_local = out_idx % 16;
        let m = tile_m_base + m_local;
        let n = tile_n_base + n_local;

        if m < m_total && n < features {
            let global_idx = (m * features + n) as usize;
            let mut value = shared_c[out_idx as usize];

            if (push.flags & FLAG_BIAS) != 0 {
                value += unsafe { *bias.index_unchecked(n as usize) as f32 };
            }

            value = apply_activation(value, push.flags);

            if (push.flags & FLAG_RESIDUAL) != 0 {
                value += unsafe { *residual.index_unchecked(global_idx) as f32 };
            }

            if (push.flags & FLAG_SKIP) != 0 {
                value += unsafe { *skip.index_unchecked(global_idx) as f32 };
            }

            unsafe {
                *output.index_unchecked_mut(global_idx) = value as f16;
            }
        }

        out_idx += WG;
    }
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "cooperative matrix GEMM helper takes built-ins, buffers and shared tiles"
)]
fn coop_gemm_impl<const WG: u32>(
    lid: UVec3,
    wg_id: UVec3,
    push: &CoopGemmPush,
    lhs: &[f16],
    rhs: &[f16],
    output: &mut [f16],
    shared_a: &mut [f16; 256],
    shared_b: &mut [f16; 256],
    shared_c: &mut [f32; 256],
) {
    let tid = lid.x;
    let tile_m_base = wg_id.x * 16;
    let tile_n_base = wg_id.y * 16;

    let mut init_idx = tid;
    while init_idx < 256 {
        shared_c[init_idx as usize] = 0.0f32;
        init_idx += WG;
    }
    workgroup_memory_barrier_with_group_sync();

    let mut acc = unsafe { load_workgroup::<f32, MATRIX_ACCUMULATOR, 16, 16>(shared_c, ROW_MAJOR, 16) };

    let mut k_base = 0u32;
    while k_base < push.depth {
        let mut idx = tid;
        while idx < 256 {
            let row = idx / 16;
            let col = idx % 16;
            let m = tile_m_base + row;
            let k_a = k_base + col;
            let a_val = if m < push.rows && k_a < push.depth {
                unsafe { *lhs.index_unchecked((m * push.depth + k_a) as usize) }
            } else {
                0.0f32 as f16
            };
            shared_a[idx as usize] = a_val;

            let k_b = k_base + row;
            let n = tile_n_base + col;
            let b_val = if k_b < push.depth && n < push.columns {
                unsafe { *rhs.index_unchecked((k_b * push.columns + n) as usize) }
            } else {
                0.0f32 as f16
            };
            shared_b[idx as usize] = b_val;

            idx += WG;
        }
        workgroup_memory_barrier_with_group_sync();

        let mat_a = unsafe { load_workgroup::<f16, MATRIX_A, 16, 16>(shared_a, ROW_MAJOR, 16) };
        let mat_b = unsafe { load_workgroup::<f16, MATRIX_B, 16, 16>(shared_b, ROW_MAJOR, 16) };
        acc = mul_add(mat_a, mat_b, acc);

        workgroup_memory_barrier_with_group_sync();
        k_base += 16;
    }

    unsafe {
        store_workgroup(acc, shared_c, ROW_MAJOR, 16);
    }
    workgroup_memory_barrier_with_group_sync();

    let mut out_idx = tid;
    while out_idx < 256 {
        let m_local = out_idx / 16;
        let n_local = out_idx % 16;
        let m = tile_m_base + m_local;
        let n = tile_n_base + n_local;

        if m < push.rows && n < push.columns {
            let global_idx = (m * push.columns + n) as usize;
            unsafe {
                *output.index_unchecked_mut(global_idx) = shared_c[out_idx as usize] as f16;
            }
        }

        out_idx += WG;
    }
}

#[spirv(compute(threads(32, 1, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point takes built-ins, bindings and workgroup scratch"
)]
pub fn cnn_coop_igemm_w32_f16(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &CoopIgemmPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] bias: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] residual: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] skip: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] output: &mut [f16],
    #[spirv(workgroup)] shared_a: &mut [f16; 256],
    #[spirv(workgroup)] shared_b: &mut [f16; 256],
    #[spirv(workgroup)] shared_c: &mut [f32; 256],
) {
    coop_igemm_impl::<32>(
        lid, wg_id, push, input, weights, bias, residual, skip, output, shared_a, shared_b, shared_c,
    );
}

#[spirv(compute(threads(64, 1, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point takes built-ins, bindings and workgroup scratch"
)]
pub fn cnn_coop_igemm_w64_f16(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &CoopIgemmPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] bias: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] residual: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] skip: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] output: &mut [f16],
    #[spirv(workgroup)] shared_a: &mut [f16; 256],
    #[spirv(workgroup)] shared_b: &mut [f16; 256],
    #[spirv(workgroup)] shared_c: &mut [f32; 256],
) {
    coop_igemm_impl::<64>(
        lid, wg_id, push, input, weights, bias, residual, skip, output, shared_a, shared_b, shared_c,
    );
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "sub-tile epilogue helper takes accumulator, buffers, coordinates and shared staging"
)]
fn epilogue_subtile_64x64<const SUBGROUP: u32>(
    acc: CooperativeMatrix<f32, MATRIX_ACCUMULATOR, 16, 16>,
    wave_c_offset: usize,
    lane_id: u32,
    base_m: u32,
    base_n: u32,
    m_total: u32,
    features: u32,
    flags: u32,
    bias: &[f16],
    residual: &[f16],
    skip: &[f16],
    output: &mut [f16],
    shared_c: &mut [f32; 4 * 256],
) {
    unsafe {
        store_workgroup_at(acc, shared_c, wave_c_offset, ROW_MAJOR, 16);
    }
    workgroup_memory_barrier_with_group_sync();

    let mut elem = lane_id;
    while elem < 256 {
        let m_local = elem / 16;
        let n_local = elem % 16;
        let m = base_m + m_local;
        let n = base_n + n_local;

        if m < m_total && n < features {
            let global_idx = (m * features + n) as usize;
            let mut value = unsafe { *shared_c.index_unchecked(wave_c_offset + elem as usize) };

            if (flags & FLAG_BIAS) != 0 {
                value += unsafe { *bias.index_unchecked(n as usize) as f32 };
            }

            value = apply_activation(value, flags);

            if (flags & FLAG_RESIDUAL) != 0 {
                value += unsafe { *residual.index_unchecked(global_idx) as f32 };
            }

            if (flags & FLAG_SKIP) != 0 {
                value += unsafe { *skip.index_unchecked(global_idx) as f32 };
            }

            unsafe {
                *output.index_unchecked_mut(global_idx) = value as f16;
            }
        }

        elem += SUBGROUP;
    }

    workgroup_memory_barrier_with_group_sync();
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "multi-wave cooperative matrix implicit-GEMM helper takes built-ins, buffers and shared tiles"
)]
fn coop_igemm_64x64_impl<const SUBGROUP: u32, const WG: u32>(
    lid: UVec3,
    wg_id: UVec3,
    push: &CoopIgemmPush,
    input: &[f16],
    weights: &[f16],
    bias: &[f16],
    residual: &[f16],
    skip: &[f16],
    output: &mut [f16],
    shared_a: &mut [f16; 64 * STRIDE_64],
    shared_b: &mut [f16; 64 * STRIDE_64],
    shared_c: &mut [f32; 4 * 256],
    shared_coords: &mut [i32; 128],
) {
    let tid = lid.x;
    let wave_id = tid / SUBGROUP;
    let lane_id = tid % SUBGROUP;
    let wave_m = (wave_id / 2) * 32;
    let wave_n = (wave_id % 2) * 32;
    let m_total = push.width * push.height;
    let features = push.features;
    let tile_m_base = wg_id.x * 64;
    let tile_n_base = wg_id.y * 64;

    if tid < 64 {
        let m = tile_m_base + tid;
        shared_coords[tid as usize] = (m / push.width) as i32;
        shared_coords[64 + tid as usize] = (m % push.width) as i32;
    }

    let mut init_idx = tid;
    while init_idx < 4 * 256 {
        shared_c[init_idx as usize] = 0.0f32;
        init_idx += WG;
    }

    workgroup_memory_barrier_with_group_sync();

    let wave_c_offset = (wave_id * 256) as usize;
    let mut acc00 = unsafe {
        load_workgroup_at::<f32, MATRIX_ACCUMULATOR, 16, 16, 1024>(shared_c, wave_c_offset, ROW_MAJOR, 16)
    };
    let mut acc01 = unsafe {
        load_workgroup_at::<f32, MATRIX_ACCUMULATOR, 16, 16, 1024>(shared_c, wave_c_offset, ROW_MAJOR, 16)
    };
    let mut acc10 = unsafe {
        load_workgroup_at::<f32, MATRIX_ACCUMULATOR, 16, 16, 1024>(shared_c, wave_c_offset, ROW_MAJOR, 16)
    };
    let mut acc11 = unsafe {
        load_workgroup_at::<f32, MATRIX_ACCUMULATOR, 16, 16, 1024>(shared_c, wave_c_offset, ROW_MAJOR, 16)
    };

    let a0_off = (wave_m as usize) * STRIDE_64;
    let a1_off = ((wave_m + 16) as usize) * STRIDE_64;
    let b0_off = (wave_n as usize) * STRIDE_64;
    let b1_off = ((wave_n + 16) as usize) * STRIDE_64;

    for tap in 0..9u32 {
        let tap_row = (tap / 3) as i32 - 1;
        let tap_col = (tap % 3) as i32 - 1;
        let mut in_ch_base = 0u32;

        while in_ch_base < features {
            let mut idx = tid;
            while idx < 1024 {
                let row = idx / 16;
                let k_local = idx % 16;
                let in_ch = in_ch_base + k_local;
                let lds_idx = (row as usize) * STRIDE_64 + (k_local as usize);

                let m = tile_m_base + row;
                let src_row = shared_coords[row as usize] + tap_row;
                let src_col = shared_coords[64 + row as usize] + tap_col;
                let inside = m < m_total
                    && in_ch < features
                    && src_row >= 0
                    && src_col >= 0
                    && src_row < push.height as i32
                    && src_col < push.width as i32;
                let a_val = if inside {
                    let offset = ((src_row as u32 * push.width + src_col as u32) * features + in_ch) as usize;
                    unsafe { *input.index_unchecked(offset) }
                } else {
                    0.0f32 as f16
                };
                shared_a[lds_idx] = a_val;

                let n = tile_n_base + row;
                let b_val = if n < features && in_ch < features {
                    let offset = ((n * 9 + tap) * features + in_ch) as usize;
                    unsafe { *weights.index_unchecked(offset) }
                } else {
                    0.0f32 as f16
                };
                shared_b[lds_idx] = b_val;

                idx += WG;
            }

            workgroup_memory_barrier_with_group_sync();

            let mat_a0 = unsafe {
                load_workgroup_at::<f16, MATRIX_A, 16, 16, { 64 * STRIDE_64 }>(
                    shared_a,
                    a0_off,
                    ROW_MAJOR,
                    STRIDE_64 as u32,
                )
            };
            let mat_a1 = unsafe {
                load_workgroup_at::<f16, MATRIX_A, 16, 16, { 64 * STRIDE_64 }>(
                    shared_a,
                    a1_off,
                    ROW_MAJOR,
                    STRIDE_64 as u32,
                )
            };
            let mat_b0 = unsafe {
                load_workgroup_at::<f16, MATRIX_B, 16, 16, { 64 * STRIDE_64 }>(
                    shared_b,
                    b0_off,
                    COLUMN_MAJOR,
                    STRIDE_64 as u32,
                )
            };
            acc00 = mul_add(mat_a0, mat_b0, acc00);
            acc10 = mul_add(mat_a1, mat_b0, acc10);

            let mat_b1 = unsafe {
                load_workgroup_at::<f16, MATRIX_B, 16, 16, { 64 * STRIDE_64 }>(
                    shared_b,
                    b1_off,
                    COLUMN_MAJOR,
                    STRIDE_64 as u32,
                )
            };
            acc01 = mul_add(mat_a0, mat_b1, acc01);
            acc11 = mul_add(mat_a1, mat_b1, acc11);

            workgroup_memory_barrier_with_group_sync();
            in_ch_base += 16;
        }
    }

    epilogue_subtile_64x64::<SUBGROUP>(
        acc00,
        wave_c_offset,
        lane_id,
        tile_m_base + wave_m,
        tile_n_base + wave_n,
        m_total,
        features,
        push.flags,
        bias,
        residual,
        skip,
        output,
        shared_c,
    );
    epilogue_subtile_64x64::<SUBGROUP>(
        acc01,
        wave_c_offset,
        lane_id,
        tile_m_base + wave_m,
        tile_n_base + wave_n + 16,
        m_total,
        features,
        push.flags,
        bias,
        residual,
        skip,
        output,
        shared_c,
    );
    epilogue_subtile_64x64::<SUBGROUP>(
        acc10,
        wave_c_offset,
        lane_id,
        tile_m_base + wave_m + 16,
        tile_n_base + wave_n,
        m_total,
        features,
        push.flags,
        bias,
        residual,
        skip,
        output,
        shared_c,
    );
    epilogue_subtile_64x64::<SUBGROUP>(
        acc11,
        wave_c_offset,
        lane_id,
        tile_m_base + wave_m + 16,
        tile_n_base + wave_n + 16,
        m_total,
        features,
        push.flags,
        bias,
        residual,
        skip,
        output,
        shared_c,
    );
}

#[spirv(compute(threads(128, 1, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point takes built-ins, bindings and workgroup scratch"
)]
pub fn cnn_coop_igemm_64x64_w32_f16(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &CoopIgemmPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] bias: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] residual: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] skip: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] output: &mut [f16],
    #[spirv(workgroup)] shared_a: &mut [f16; 64 * STRIDE_64],
    #[spirv(workgroup)] shared_b: &mut [f16; 64 * STRIDE_64],
    #[spirv(workgroup)] shared_c: &mut [f32; 4 * 256],
    #[spirv(workgroup)] shared_coords: &mut [i32; 128],
) {
    coop_igemm_64x64_impl::<32, 128>(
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
        shared_c,
        shared_coords,
    );
}

#[spirv(compute(threads(256, 1, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point takes built-ins, bindings and workgroup scratch"
)]
pub fn cnn_coop_igemm_64x64_w64_f16(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &CoopIgemmPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] bias: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] residual: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] skip: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] output: &mut [f16],
    #[spirv(workgroup)] shared_a: &mut [f16; 64 * STRIDE_64],
    #[spirv(workgroup)] shared_b: &mut [f16; 64 * STRIDE_64],
    #[spirv(workgroup)] shared_c: &mut [f32; 4 * 256],
    #[spirv(workgroup)] shared_coords: &mut [i32; 128],
) {
    coop_igemm_64x64_impl::<64, 256>(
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
        shared_c,
        shared_coords,
    );
}

#[spirv(compute(threads(32, 1, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point takes built-ins, bindings and workgroup scratch"
)]
pub fn cnn_coop_gemm_w32_f16(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &CoopGemmPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] lhs: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] rhs: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f16],
    #[spirv(workgroup)] shared_a: &mut [f16; 256],
    #[spirv(workgroup)] shared_b: &mut [f16; 256],
    #[spirv(workgroup)] shared_c: &mut [f32; 256],
) {
    coop_gemm_impl::<32>(lid, wg_id, push, lhs, rhs, output, shared_a, shared_b, shared_c);
}

#[spirv(compute(threads(64, 1, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point takes built-ins, bindings and workgroup scratch"
)]
pub fn cnn_coop_gemm_w64_f16(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &CoopGemmPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] lhs: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] rhs: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f16],
    #[spirv(workgroup)] shared_a: &mut [f16; 256],
    #[spirv(workgroup)] shared_b: &mut [f16; 256],
    #[spirv(workgroup)] shared_c: &mut [f32; 256],
) {
    coop_gemm_impl::<64>(lid, wg_id, push, lhs, rhs, output, shared_a, shared_b, shared_c);
}
