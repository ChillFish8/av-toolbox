#[cfg(target_arch = "spirv")]
use core::arch::asm;
#[cfg(target_arch = "spirv")]
use core::mem::MaybeUninit;

use spirv_std::arch::{IndexUnchecked, subgroup_barrier, workgroup_memory_barrier_with_group_sync};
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
use spirv_std::float::f16x2_to_vec2;
use spirv_std::glam::{UVec3, UVec4, Vec2};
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

pub(crate) const STRIDE_U32: usize = 10;
const BUF_STRIDE_64: usize = 64 * STRIDE_U32;

#[inline(always)]
pub(crate) unsafe fn coop_zero_f32() -> CooperativeMatrix<f32, MATRIX_ACCUMULATOR, 16, 16> {
    #[cfg(target_arch = "spirv")]
    unsafe {
        let mut result = MaybeUninit::<CooperativeMatrix<f32, MATRIX_ACCUMULATOR, 16, 16>>::uninit();
        asm!(
            "%zero = OpConstantNull typeof* {out}",
            "OpStore {out} %zero",
            out = in(reg) result.as_mut_ptr(),
        );
        result.assume_init()
    }

    #[cfg(not(target_arch = "spirv"))]
    {
        unreachable!("cooperative matrix zero is GPU-only")
    }
}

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
pub(crate) unsafe fn load_workgroup_at_u32<const USE: u32, const R: u32, const C: u32, const N: usize>(
    array: &[u32; N],
    offset: usize,
    layout: MatrixLayout,
    stride_u32: u32,
) -> CooperativeMatrix<f16, USE, R, C> {
    #[cfg(target_arch = "spirv")]
    unsafe {
        let mut result = MaybeUninit::<CooperativeMatrix<f16, USE, R, C>>::uninit();
        let layout_u32 = layout as u32;
        let ptr: *const u32 = array.index_unchecked(offset);
        asm!(
            "%u32 = OpTypeInt 32 0",
            "%layout = OpLoad %u32 {layout}",
            "%stride = OpLoad %u32 {stride}",
            "%result = OpCooperativeMatrixLoadKHR typeof* {out} {ptr} %layout %stride",
            "OpStore {out} %result",
            ptr = in(reg) ptr,
            layout = in(reg) &layout_u32,
            stride = in(reg) &stride_u32,
            out = in(reg) result.as_mut_ptr(),
        );
        result.assume_init()
    }

    #[cfg(not(target_arch = "spirv"))]
    {
        let _ = (array, offset, layout, stride_u32);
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
pub(crate) fn store_uvec4_lds<const N: usize>(array: &mut [u32; N], offset: usize, value: UVec4) {
    unsafe {
        *array.index_unchecked_mut(offset) = value.x;
        *array.index_unchecked_mut(offset + 1) = value.y;
        *array.index_unchecked_mut(offset + 2) = value.z;
        *array.index_unchecked_mut(offset + 3) = value.w;
    }
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "im2col UVec4 loader takes input buffer, precomputed row/col and tap offsets"
)]
pub(crate) fn load_im2col_v4(
    input: &[UVec4],
    m_valid: bool,
    out_row: i32,
    out_col: i32,
    tap_row: i32,
    tap_col: i32,
    k_v4: u32,
    width: u32,
    height: u32,
    features_v4: u32,
) -> UVec4 {
    let src_row = out_row + tap_row;
    let src_col = out_col + tap_col;
    let inside = m_valid && src_row >= 0 && src_col >= 0 && src_row < height as i32 && src_col < width as i32;

    if inside {
        let offset = ((src_row as u32 * width + src_col as u32) * features_v4 + k_v4) as usize;
        unsafe { *input.index_unchecked(offset) }
    } else {
        UVec4::ZERO
    }
}

#[inline(always)]
pub(crate) fn load_weight_v4(
    weights: &[UVec4],
    n_valid: bool,
    n_row: u32,
    tap: u32,
    k_v4: u32,
    features_v4: u32,
) -> UVec4 {
    if n_valid {
        let offset = ((n_row * 9 + tap) * features_v4 + k_v4) as usize;
        unsafe { *weights.index_unchecked(offset) }
    } else {
        UVec4::ZERO
    }
}

#[cfg(target_arch = "spirv")]
#[spirv(vector)]
#[derive(Clone, Copy)]
#[expect(dead_code, reason = "SPIR-V vector fields are read via OpBitcast")]
struct F16x2(f16, f16);

#[inline(always)]
pub(crate) fn pack_f16x2_rne(value: Vec2) -> u32 {
    #[cfg(target_arch = "spirv")]
    unsafe {
        let vec = F16x2(value.x as f16, value.y as f16);
        let mut out = 0u32;
        asm!(
            "%u32 = OpTypeInt 32 0",
            "%vec = OpLoad _ {vec}",
            "%bits = OpBitcast %u32 %vec",
            "OpStore {out} %bits",
            vec = in(reg) &vec,
            out = in(reg) &mut out,
        );
        out
    }

    #[cfg(not(target_arch = "spirv"))]
    {
        let lo = (value.x as f16).to_bits() as u32;
        let hi = (value.y as f16).to_bits() as u32;
        lo | (hi << 16)
    }
}

#[inline(always)]
fn apply_activation_vec2(value: Vec2, flags: u32) -> Vec2 {
    Vec2::new(apply_activation(value.x, flags), apply_activation(value.y, flags))
}

#[expect(
    clippy::too_many_arguments,
    reason = "2D sub-tile epilogue helper takes accumulator, buffers, coordinates and shared staging"
)]
pub(crate) fn epilogue_subtile_2d<const C_LEN: usize>(
    acc: CooperativeMatrix<f32, MATRIX_ACCUMULATOR, 16, 16>,
    wave_c_offset: usize,
    lane_id: u32,
    tile_x_base: u32,
    tile_y_base: u32,
    sub_m_base: u32,
    base_n_v4: u32,
    width: u32,
    height: u32,
    features_v4: u32,
    flags: u32,
    bias: &[u32],
    residual: &[u32],
    skip: &[u32],
    output: &mut [UVec4],
    shared_c: &mut [f32; C_LEN],
) {
    unsafe {
        store_workgroup_at(acc, shared_c, wave_c_offset, ROW_MAJOR, 16);
    }
    subgroup_barrier();

    if lane_id < 32 {
        let row = lane_id / 2;
        let col_v4 = lane_id & 1;
        let local_m = sub_m_base + row;
        let oy = tile_y_base + (local_m >> 4);
        let ox = tile_x_base + (local_m & 15);
        let out_n_v4 = base_n_v4 + col_v4;

        if oy < height && ox < width && out_n_v4 < features_v4 {
            let m = oy * width + ox;
            let c_base = wave_c_offset + (row * 16 + col_v4 * 8) as usize;
            let mut v0 = Vec2::new(unsafe { *shared_c.index_unchecked(c_base) }, unsafe {
                *shared_c.index_unchecked(c_base + 1)
            });
            let mut v1 = Vec2::new(unsafe { *shared_c.index_unchecked(c_base + 2) }, unsafe {
                *shared_c.index_unchecked(c_base + 3)
            });
            let mut v2 = Vec2::new(unsafe { *shared_c.index_unchecked(c_base + 4) }, unsafe {
                *shared_c.index_unchecked(c_base + 5)
            });
            let mut v3 = Vec2::new(unsafe { *shared_c.index_unchecked(c_base + 6) }, unsafe {
                *shared_c.index_unchecked(c_base + 7)
            });

            let ch_u32 = (out_n_v4 * 4) as usize;
            if (flags & FLAG_BIAS) != 0 {
                v0 += f16x2_to_vec2(unsafe { *bias.index_unchecked(ch_u32) });
                v1 += f16x2_to_vec2(unsafe { *bias.index_unchecked(ch_u32 + 1) });
                v2 += f16x2_to_vec2(unsafe { *bias.index_unchecked(ch_u32 + 2) });
                v3 += f16x2_to_vec2(unsafe { *bias.index_unchecked(ch_u32 + 3) });
            }

            v0 = apply_activation_vec2(v0, flags);
            v1 = apply_activation_vec2(v1, flags);
            v2 = apply_activation_vec2(v2, flags);
            v3 = apply_activation_vec2(v3, flags);

            let features_u32 = features_v4 * 4;
            let elem_u32 = (m * features_u32) as usize + ch_u32;
            if (flags & FLAG_RESIDUAL) != 0 {
                v0 += f16x2_to_vec2(unsafe { *residual.index_unchecked(elem_u32) });
                v1 += f16x2_to_vec2(unsafe { *residual.index_unchecked(elem_u32 + 1) });
                v2 += f16x2_to_vec2(unsafe { *residual.index_unchecked(elem_u32 + 2) });
                v3 += f16x2_to_vec2(unsafe { *residual.index_unchecked(elem_u32 + 3) });
            }

            if (flags & FLAG_SKIP) != 0 {
                v0 += f16x2_to_vec2(unsafe { *skip.index_unchecked(elem_u32) });
                v1 += f16x2_to_vec2(unsafe { *skip.index_unchecked(elem_u32 + 1) });
                v2 += f16x2_to_vec2(unsafe { *skip.index_unchecked(elem_u32 + 2) });
                v3 += f16x2_to_vec2(unsafe { *skip.index_unchecked(elem_u32 + 3) });
            }

            let packed = UVec4::new(
                pack_f16x2_rne(v0),
                pack_f16x2_rne(v1),
                pack_f16x2_rne(v2),
                pack_f16x2_rne(v3),
            );
            let out_idx = (m * features_v4 + out_n_v4) as usize;
            unsafe {
                *output.index_unchecked_mut(out_idx) = packed;
            }
        }
    }

    subgroup_barrier();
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

    let mut acc = unsafe { coop_zero_f32() };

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

    let mut acc = unsafe { coop_zero_f32() };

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
    reason = "multi-wave cooperative matrix implicit-GEMM helper takes built-ins, buffers and shared tiles"
)]
fn coop_igemm_64x64_impl<const SUBGROUP: u32>(
    lid: UVec3,
    wg_id: UVec3,
    push: &CoopIgemmPush,
    input: &[UVec4],
    weights: &[UVec4],
    bias: &[u32],
    residual: &[u32],
    skip: &[u32],
    output: &mut [UVec4],
    shared_a: &mut [u32; 2 * BUF_STRIDE_64],
    shared_b: &mut [u32; 2 * BUF_STRIDE_64],
    shared_c: &mut [f32; 4 * 256],
) {
    let tid = lid.x;
    let wave_id = tid / SUBGROUP;
    let lane_id = tid % SUBGROUP;
    let wave_m = (wave_id / 2) * 32;
    let wave_n = (wave_id % 2) * 32;
    let features = push.features;
    let features_v4 = features / 8;
    let total_steps = 9 * (features / 16);
    let tile_x_base = wg_id.x * 16;
    let tile_y_base = wg_id.y * 4;
    let tile_n_base = wg_id.z * 64;

    let load_row = (tid & 127) / 2;
    let load_col_v4 = tid & 1;
    let my_out_row = (tile_y_base + (load_row >> 4)) as i32;
    let my_out_col = (tile_x_base + (load_row & 15)) as i32;
    let m_valid = (my_out_row as u32) < push.height && (my_out_col as u32) < push.width;
    let n_row = tile_n_base + load_row;
    let n_valid = n_row < features;
    let lds_off = (load_row as usize) * STRIDE_U32 + (load_col_v4 as usize) * 4;

    if SUBGROUP == 32 || tid < 128 {
        let init_a = load_im2col_v4(
            input,
            m_valid,
            my_out_row,
            my_out_col,
            -1,
            -1,
            load_col_v4,
            push.width,
            push.height,
            features_v4,
        );
        let init_b = load_weight_v4(weights, n_valid, n_row, 0, load_col_v4, features_v4);
        store_uvec4_lds(shared_a, lds_off, init_a);
        store_uvec4_lds(shared_b, lds_off, init_b);
    }

    workgroup_memory_barrier_with_group_sync();

    let mut acc00 = unsafe { coop_zero_f32() };
    let mut acc01 = unsafe { coop_zero_f32() };
    let mut acc10 = unsafe { coop_zero_f32() };
    let mut acc11 = unsafe { coop_zero_f32() };

    let a0_off = (wave_m as usize) * STRIDE_U32;
    let a1_off = ((wave_m + 16) as usize) * STRIDE_U32;
    let b0_off = (wave_n as usize) * STRIDE_U32;
    let b1_off = ((wave_n + 16) as usize) * STRIDE_U32;

    let mut cur_buf = 0usize;
    let mut tap = 0u32;
    let mut tap_row = -1i32;
    let mut tap_col = -1i32;
    let mut k_v4 = 0u32;

    let mut step = 0u32;
    while step + 1 < total_steps {
        k_v4 += 2;
        if k_v4 == features_v4 {
            k_v4 = 0;
            tap += 1;
            tap_col += 1;
            if tap_col == 2 {
                tap_col = -1;
                tap_row += 1;
            }
        }

        let (next_a, next_b) = if SUBGROUP == 32 || tid < 128 {
            let a = load_im2col_v4(
                input,
                m_valid,
                my_out_row,
                my_out_col,
                tap_row,
                tap_col,
                k_v4 + load_col_v4,
                push.width,
                push.height,
                features_v4,
            );
            let b = load_weight_v4(weights, n_valid, n_row, tap, k_v4 + load_col_v4, features_v4);
            (a, b)
        } else {
            (UVec4::ZERO, UVec4::ZERO)
        };

        let buf_off = cur_buf * BUF_STRIDE_64;
        let mat_a0 = unsafe {
            load_workgroup_at_u32::<MATRIX_A, 16, 16, { 2 * BUF_STRIDE_64 }>(
                shared_a,
                buf_off + a0_off,
                ROW_MAJOR,
                STRIDE_U32 as u32,
            )
        };
        let mat_a1 = unsafe {
            load_workgroup_at_u32::<MATRIX_A, 16, 16, { 2 * BUF_STRIDE_64 }>(
                shared_a,
                buf_off + a1_off,
                ROW_MAJOR,
                STRIDE_U32 as u32,
            )
        };
        let mat_b0 = unsafe {
            load_workgroup_at_u32::<MATRIX_B, 16, 16, { 2 * BUF_STRIDE_64 }>(
                shared_b,
                buf_off + b0_off,
                COLUMN_MAJOR,
                STRIDE_U32 as u32,
            )
        };
        acc00 = mul_add(mat_a0, mat_b0, acc00);
        acc10 = mul_add(mat_a1, mat_b0, acc10);

        let mat_b1 = unsafe {
            load_workgroup_at_u32::<MATRIX_B, 16, 16, { 2 * BUF_STRIDE_64 }>(
                shared_b,
                buf_off + b1_off,
                COLUMN_MAJOR,
                STRIDE_U32 as u32,
            )
        };
        acc01 = mul_add(mat_a0, mat_b1, acc01);
        acc11 = mul_add(mat_a1, mat_b1, acc11);

        let next_buf = 1 - cur_buf;
        let next_off = next_buf * BUF_STRIDE_64 + lds_off;
        if SUBGROUP == 32 || tid < 128 {
            store_uvec4_lds(shared_a, next_off, next_a);
            store_uvec4_lds(shared_b, next_off, next_b);
        }

        workgroup_memory_barrier_with_group_sync();
        cur_buf = next_buf;
        step += 1;
    }

    let final_off = cur_buf * BUF_STRIDE_64;
    let mat_a0 = unsafe {
        load_workgroup_at_u32::<MATRIX_A, 16, 16, { 2 * BUF_STRIDE_64 }>(
            shared_a,
            final_off + a0_off,
            ROW_MAJOR,
            STRIDE_U32 as u32,
        )
    };
    let mat_a1 = unsafe {
        load_workgroup_at_u32::<MATRIX_A, 16, 16, { 2 * BUF_STRIDE_64 }>(
            shared_a,
            final_off + a1_off,
            ROW_MAJOR,
            STRIDE_U32 as u32,
        )
    };
    let mat_b0 = unsafe {
        load_workgroup_at_u32::<MATRIX_B, 16, 16, { 2 * BUF_STRIDE_64 }>(
            shared_b,
            final_off + b0_off,
            COLUMN_MAJOR,
            STRIDE_U32 as u32,
        )
    };
    acc00 = mul_add(mat_a0, mat_b0, acc00);
    acc10 = mul_add(mat_a1, mat_b0, acc10);

    let mat_b1 = unsafe {
        load_workgroup_at_u32::<MATRIX_B, 16, 16, { 2 * BUF_STRIDE_64 }>(
            shared_b,
            final_off + b1_off,
            COLUMN_MAJOR,
            STRIDE_U32 as u32,
        )
    };
    acc01 = mul_add(mat_a0, mat_b1, acc01);
    acc11 = mul_add(mat_a1, mat_b1, acc11);

    let wave_c_offset = (wave_id * 256) as usize;
    let base_n_v4 = (tile_n_base + wave_n) / 8;

    epilogue_subtile_2d(
        acc00,
        wave_c_offset,
        lane_id,
        tile_x_base,
        tile_y_base,
        wave_m,
        base_n_v4,
        push.width,
        push.height,
        features_v4,
        push.flags,
        bias,
        residual,
        skip,
        output,
        shared_c,
    );
    epilogue_subtile_2d(
        acc01,
        wave_c_offset,
        lane_id,
        tile_x_base,
        tile_y_base,
        wave_m,
        base_n_v4 + 2,
        push.width,
        push.height,
        features_v4,
        push.flags,
        bias,
        residual,
        skip,
        output,
        shared_c,
    );
    epilogue_subtile_2d(
        acc10,
        wave_c_offset,
        lane_id,
        tile_x_base,
        tile_y_base,
        wave_m + 16,
        base_n_v4,
        push.width,
        push.height,
        features_v4,
        push.flags,
        bias,
        residual,
        skip,
        output,
        shared_c,
    );
    epilogue_subtile_2d(
        acc11,
        wave_c_offset,
        lane_id,
        tile_x_base,
        tile_y_base,
        wave_m + 16,
        base_n_v4 + 2,
        push.width,
        push.height,
        features_v4,
        push.flags,
        bias,
        residual,
        skip,
        output,
        shared_c,
    );
}

#[spirv(compute(threads(256, 1, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point takes built-ins, bindings and workgroup scratch"
)]
pub fn cnn_coop_igemm_64x64_w32_f16(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &CoopIgemmPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] bias: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] residual: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] skip: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] output: &mut [UVec4],
    #[spirv(workgroup)] shared_a: &mut [u32; 2 * BUF_STRIDE_64],
    #[spirv(workgroup)] shared_b: &mut [u32; 2 * BUF_STRIDE_64],
    #[spirv(workgroup)] shared_c: &mut [f32; 4 * 256],
) {
    let tid = lid.x;
    let wave_id = tid / 32;
    let lane_id = tid % 32;
    let wave_m = (wave_id / 2) * 16;
    let wave_n = (wave_id % 2) * 32;
    let features = push.features;
    let features_v4 = features / 8;
    let total_steps = 9 * (features / 16);
    let tile_x_base = wg_id.x * 16;
    let tile_y_base = wg_id.y * 4;
    let tile_n_base = wg_id.z * 64;

    let is_a_loader = tid < 128;
    let load_row = (tid & 127) / 2;
    let load_col_v4 = tid & 1;
    let my_out_row = (tile_y_base + (load_row >> 4)) as i32;
    let my_out_col = (tile_x_base + (load_row & 15)) as i32;
    let m_valid = (my_out_row as u32) < push.height && (my_out_col as u32) < push.width;
    let n_row = tile_n_base + load_row;
    let n_valid = n_row < features;
    let lds_off = (load_row as usize) * STRIDE_U32 + (load_col_v4 as usize) * 4;

    if is_a_loader {
        let init_a = load_im2col_v4(
            input,
            m_valid,
            my_out_row,
            my_out_col,
            -1,
            -1,
            load_col_v4,
            push.width,
            push.height,
            features_v4,
        );
        store_uvec4_lds(shared_a, lds_off, init_a);
    } else {
        let init_b = load_weight_v4(weights, n_valid, n_row, 0, load_col_v4, features_v4);
        store_uvec4_lds(shared_b, lds_off, init_b);
    }

    workgroup_memory_barrier_with_group_sync();

    let mut acc0 = unsafe { coop_zero_f32() };
    let mut acc1 = unsafe { coop_zero_f32() };

    let a_off = (wave_m as usize) * STRIDE_U32;
    let b0_off = (wave_n as usize) * STRIDE_U32;
    let b1_off = ((wave_n + 16) as usize) * STRIDE_U32;

    let mut cur_buf = 0usize;
    let mut tap = 0u32;
    let mut tap_row = -1i32;
    let mut tap_col = -1i32;
    let mut k_v4 = 0u32;

    let mut step = 0u32;
    while step + 1 < total_steps {
        k_v4 += 2;
        if k_v4 == features_v4 {
            k_v4 = 0;
            tap += 1;
            tap_col += 1;
            if tap_col == 2 {
                tap_col = -1;
                tap_row += 1;
            }
        }

        let next_val = if is_a_loader {
            load_im2col_v4(
                input,
                m_valid,
                my_out_row,
                my_out_col,
                tap_row,
                tap_col,
                k_v4 + load_col_v4,
                push.width,
                push.height,
                features_v4,
            )
        } else {
            load_weight_v4(weights, n_valid, n_row, tap, k_v4 + load_col_v4, features_v4)
        };

        let buf_off = cur_buf * BUF_STRIDE_64;
        let mat_a = unsafe {
            load_workgroup_at_u32::<MATRIX_A, 16, 16, { 2 * BUF_STRIDE_64 }>(
                shared_a,
                buf_off + a_off,
                ROW_MAJOR,
                STRIDE_U32 as u32,
            )
        };
        let mat_b0 = unsafe {
            load_workgroup_at_u32::<MATRIX_B, 16, 16, { 2 * BUF_STRIDE_64 }>(
                shared_b,
                buf_off + b0_off,
                COLUMN_MAJOR,
                STRIDE_U32 as u32,
            )
        };
        acc0 = mul_add(mat_a, mat_b0, acc0);

        let mat_b1 = unsafe {
            load_workgroup_at_u32::<MATRIX_B, 16, 16, { 2 * BUF_STRIDE_64 }>(
                shared_b,
                buf_off + b1_off,
                COLUMN_MAJOR,
                STRIDE_U32 as u32,
            )
        };
        acc1 = mul_add(mat_a, mat_b1, acc1);

        let next_buf = 1 - cur_buf;
        let next_off = next_buf * BUF_STRIDE_64 + lds_off;
        if is_a_loader {
            store_uvec4_lds(shared_a, next_off, next_val);
        } else {
            store_uvec4_lds(shared_b, next_off, next_val);
        }

        workgroup_memory_barrier_with_group_sync();
        cur_buf = next_buf;
        step += 1;
    }

    let final_off = cur_buf * BUF_STRIDE_64;
    let mat_a = unsafe {
        load_workgroup_at_u32::<MATRIX_A, 16, 16, { 2 * BUF_STRIDE_64 }>(
            shared_a,
            final_off + a_off,
            ROW_MAJOR,
            STRIDE_U32 as u32,
        )
    };
    let mat_b0 = unsafe {
        load_workgroup_at_u32::<MATRIX_B, 16, 16, { 2 * BUF_STRIDE_64 }>(
            shared_b,
            final_off + b0_off,
            COLUMN_MAJOR,
            STRIDE_U32 as u32,
        )
    };
    acc0 = mul_add(mat_a, mat_b0, acc0);

    let mat_b1 = unsafe {
        load_workgroup_at_u32::<MATRIX_B, 16, 16, { 2 * BUF_STRIDE_64 }>(
            shared_b,
            final_off + b1_off,
            COLUMN_MAJOR,
            STRIDE_U32 as u32,
        )
    };
    acc1 = mul_add(mat_a, mat_b1, acc1);

    let base_n_v4 = (tile_n_base + wave_n) / 8;

    for half in 0..2u32 {
        if (wave_id / 4) == half {
            let wave_c_offset = ((wave_id & 3) * 256) as usize;
            epilogue_subtile_2d(
                acc0,
                wave_c_offset,
                lane_id,
                tile_x_base,
                tile_y_base,
                wave_m,
                base_n_v4,
                push.width,
                push.height,
                features_v4,
                push.flags,
                bias,
                residual,
                skip,
                output,
                shared_c,
            );
            epilogue_subtile_2d(
                acc1,
                wave_c_offset,
                lane_id,
                tile_x_base,
                tile_y_base,
                wave_m,
                base_n_v4 + 2,
                push.width,
                push.height,
                features_v4,
                push.flags,
                bias,
                residual,
                skip,
                output,
                shared_c,
            );
        }

        workgroup_memory_barrier_with_group_sync();
    }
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
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] bias: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] residual: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] skip: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] output: &mut [UVec4],
    #[spirv(workgroup)] shared_a: &mut [u32; 2 * BUF_STRIDE_64],
    #[spirv(workgroup)] shared_b: &mut [u32; 2 * BUF_STRIDE_64],
    #[spirv(workgroup)] shared_c: &mut [f32; 4 * 256],
) {
    coop_igemm_64x64_impl::<64>(
        lid, wg_id, push, input, weights, bias, residual, skip, output, shared_a, shared_b, shared_c,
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
