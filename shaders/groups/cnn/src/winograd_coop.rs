use spirv_std::arch::{IndexUnchecked, subgroup_barrier, workgroup_memory_barrier_with_group_sync};
use spirv_std::cooperative_matrix::{
    COLUMN_MAJOR,
    CooperativeMatrix,
    MATRIX_A,
    MATRIX_ACCUMULATOR,
    MATRIX_B,
    ROW_MAJOR,
    mul_add,
};
use spirv_std::float::f16x2_to_vec2;
use spirv_std::glam::{UVec3, UVec4, Vec2};
use spirv_std::spirv;

use crate::coop_mat::{
    STRIDE_U32,
    coop_zero_f32,
    load_workgroup_at_u32,
    pack_f16x2_rne,
    store_uvec4_lds,
    store_workgroup_at,
};
use crate::{FLAG_BIAS, FLAG_RESIDUAL, FLAG_SKIP, apply_activation};

const HALO_SIDE: usize = 10;
const HALO_PIXELS: usize = HALO_SIDE * HALO_SIDE;
const IN_U32_STRIDE: usize = 32;
const BUF_STRIDE_64: usize = 64 * STRIDE_U32;

#[derive(Clone, Copy)]
#[repr(C)]
pub struct WinogradInPush {
    pub width: u32,
    pub height: u32,
    pub features_v4: u32,
    pub tiles_x: u32,
    pub ty_start: u32,
    pub strip_ty: u32,
    pub padded_tiles: u32,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct WinogradGemmPush {
    pub cur_tiles: u32,
    pub padded_tiles: u32,
    pub features: u32,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct WinogradOutPush {
    pub width: u32,
    pub height: u32,
    pub features_u32: u32,
    pub tiles_x: u32,
    pub ty_start: u32,
    pub strip_ty: u32,
    pub padded_tiles: u32,
    pub flags: u32,
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "Winograd input transform row emitter takes output buffer, indices and four transformed columns"
)]
fn emit_winograd_in_row(
    v_out: &mut [u32],
    pos_row: u32,
    tile_idx: u32,
    padded_tiles: u32,
    features_u32: u32,
    u32_ch: u32,
    t0: Vec2,
    t1: Vec2,
    t2: Vec2,
    t3: Vec2,
) {
    let v0 = t0 - t2;
    let v1 = t1 + t2;
    let v2 = t2 - t1;
    let v3 = t1 - t3;

    let pos_base = pos_row * 4;
    let idx0 = ((pos_base * padded_tiles + tile_idx) * features_u32 + u32_ch) as usize;
    let idx1 = (((pos_base + 1) * padded_tiles + tile_idx) * features_u32 + u32_ch) as usize;
    let idx2 = (((pos_base + 2) * padded_tiles + tile_idx) * features_u32 + u32_ch) as usize;
    let idx3 = (((pos_base + 3) * padded_tiles + tile_idx) * features_u32 + u32_ch) as usize;

    unsafe {
        *v_out.index_unchecked_mut(idx0) = pack_f16x2_rne(v0);
        *v_out.index_unchecked_mut(idx1) = pack_f16x2_rne(v1);
        *v_out.index_unchecked_mut(idx2) = pack_f16x2_rne(v2);
        *v_out.index_unchecked_mut(idx3) = pack_f16x2_rne(v3);
    }
}

#[spirv(compute(threads(128, 1, 1)))]
pub fn cnn_winograd_in_vec4_f16(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &WinogradInPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] v_out: &mut [u32],
    #[spirv(workgroup)] shared_in: &mut [u32; HALO_PIXELS * IN_U32_STRIDE],
) {
    let tid = lid.x;
    let block_sr = ((push.ty_start + wg_id.y * 4) * 2) as i32 - 1;
    let block_sc = (wg_id.x * 8) as i32 - 1;
    let ch_v4_base = wg_id.z * 8;
    let width = push.width as i32;
    let height = push.height as i32;

    let mut load_idx = tid;
    while load_idx < (HALO_PIXELS * 8) as u32 {
        let px = load_idx / 8;
        let cv = load_idx % 8;
        let hy = px / (HALO_SIDE as u32);
        let hx = px % (HALO_SIDE as u32);
        let sr = block_sr + hy as i32;
        let sc = block_sc + hx as i32;
        let ch_v4 = ch_v4_base + cv;
        let inside = sr >= 0 && sc >= 0 && sr < height && sc < width && ch_v4 < push.features_v4;
        let val = if inside {
            let idx = ((sr as u32 * push.width + sc as u32) * push.features_v4 + ch_v4) as usize;
            unsafe { *input.index_unchecked(idx) }
        } else {
            UVec4::ZERO
        };
        store_uvec4_lds(shared_in, (px * (IN_U32_STRIDE as u32) + cv * 4) as usize, val);
        load_idx += 128;
    }

    workgroup_memory_barrier_with_group_sync();

    let features_u32 = push.features_v4 * 4;
    let u32_local = tid % 32;
    let local_tx = tid / 32;
    let u32_ch = wg_id.z * 32 + u32_local;
    let tx = wg_id.x * 4 + local_tx;

    if tx >= push.tiles_x || u32_ch >= features_u32 {
        return;
    }

    let base_c = (local_tx * 2) as usize;
    let u32_local_idx = u32_local as usize;

    for local_ty in 0..4u32 {
        let s_ty = wg_id.y * 4 + local_ty;
        if s_ty < push.strip_ty {
            let tile_idx = s_ty * push.tiles_x + tx;
            let base_r = (local_ty * 2) as usize;

            let r0 = base_r * HALO_SIDE + base_c;
            let r1 = (base_r + 1) * HALO_SIDE + base_c;
            let r2 = (base_r + 2) * HALO_SIDE + base_c;
            let r3 = (base_r + 3) * HALO_SIDE + base_c;

            let d00 = f16x2_to_vec2(shared_in[r0 * IN_U32_STRIDE + u32_local_idx]);
            let d01 = f16x2_to_vec2(shared_in[(r0 + 1) * IN_U32_STRIDE + u32_local_idx]);
            let d02 = f16x2_to_vec2(shared_in[(r0 + 2) * IN_U32_STRIDE + u32_local_idx]);
            let d03 = f16x2_to_vec2(shared_in[(r0 + 3) * IN_U32_STRIDE + u32_local_idx]);

            let d10 = f16x2_to_vec2(shared_in[r1 * IN_U32_STRIDE + u32_local_idx]);
            let d11 = f16x2_to_vec2(shared_in[(r1 + 1) * IN_U32_STRIDE + u32_local_idx]);
            let d12 = f16x2_to_vec2(shared_in[(r1 + 2) * IN_U32_STRIDE + u32_local_idx]);
            let d13 = f16x2_to_vec2(shared_in[(r1 + 3) * IN_U32_STRIDE + u32_local_idx]);

            let d20 = f16x2_to_vec2(shared_in[r2 * IN_U32_STRIDE + u32_local_idx]);
            let d21 = f16x2_to_vec2(shared_in[(r2 + 1) * IN_U32_STRIDE + u32_local_idx]);
            let d22 = f16x2_to_vec2(shared_in[(r2 + 2) * IN_U32_STRIDE + u32_local_idx]);
            let d23 = f16x2_to_vec2(shared_in[(r2 + 3) * IN_U32_STRIDE + u32_local_idx]);

            let d30 = f16x2_to_vec2(shared_in[r3 * IN_U32_STRIDE + u32_local_idx]);
            let d31 = f16x2_to_vec2(shared_in[(r3 + 1) * IN_U32_STRIDE + u32_local_idx]);
            let d32 = f16x2_to_vec2(shared_in[(r3 + 2) * IN_U32_STRIDE + u32_local_idx]);
            let d33 = f16x2_to_vec2(shared_in[(r3 + 3) * IN_U32_STRIDE + u32_local_idx]);

            emit_winograd_in_row(
                v_out,
                0,
                tile_idx,
                push.padded_tiles,
                features_u32,
                u32_ch,
                d00 - d20,
                d01 - d21,
                d02 - d22,
                d03 - d23,
            );
            emit_winograd_in_row(
                v_out,
                1,
                tile_idx,
                push.padded_tiles,
                features_u32,
                u32_ch,
                d10 + d20,
                d11 + d21,
                d12 + d22,
                d13 + d23,
            );
            emit_winograd_in_row(
                v_out,
                2,
                tile_idx,
                push.padded_tiles,
                features_u32,
                u32_ch,
                d20 - d10,
                d21 - d11,
                d22 - d12,
                d23 - d13,
            );
            emit_winograd_in_row(
                v_out,
                3,
                tile_idx,
                push.padded_tiles,
                features_u32,
                u32_ch,
                d10 - d30,
                d11 - d31,
                d12 - d32,
                d13 - d33,
            );
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Winograd GEMM sub-tile store takes accumulator, coordinates, output buffer and staging tile"
)]
fn store_m_subtile(
    acc: CooperativeMatrix<f32, MATRIX_ACCUMULATOR, 16, 16>,
    wave_c_offset: usize,
    lane_id: u32,
    pos: u32,
    base_m: u32,
    base_n_v4: u32,
    padded_tiles: u32,
    features_v4: u32,
    m_out: &mut [UVec4],
    shared_c: &mut [f32; 4 * 256],
) {
    unsafe {
        store_workgroup_at(acc, shared_c, wave_c_offset, ROW_MAJOR, 16);
    }
    subgroup_barrier();

    if lane_id < 32 {
        let row = lane_id / 2;
        let col_v4 = lane_id % 2;
        let out_m = base_m + row;
        let out_n_v4 = base_n_v4 + col_v4;

        if out_n_v4 < features_v4 {
            let c_base = wave_c_offset + (row * 16 + col_v4 * 8) as usize;
            let v0 = Vec2::new(unsafe { *shared_c.index_unchecked(c_base) }, unsafe {
                *shared_c.index_unchecked(c_base + 1)
            });
            let v1 = Vec2::new(unsafe { *shared_c.index_unchecked(c_base + 2) }, unsafe {
                *shared_c.index_unchecked(c_base + 3)
            });
            let v2 = Vec2::new(unsafe { *shared_c.index_unchecked(c_base + 4) }, unsafe {
                *shared_c.index_unchecked(c_base + 5)
            });
            let v3 = Vec2::new(unsafe { *shared_c.index_unchecked(c_base + 6) }, unsafe {
                *shared_c.index_unchecked(c_base + 7)
            });
            let packed = UVec4::new(
                pack_f16x2_rne(v0),
                pack_f16x2_rne(v1),
                pack_f16x2_rne(v2),
                pack_f16x2_rne(v3),
            );
            let out_idx = ((pos * padded_tiles + out_m) * features_v4 + out_n_v4) as usize;
            unsafe {
                *m_out.index_unchecked_mut(out_idx) = packed;
            }
        }
    }

    subgroup_barrier();
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "Winograd batched GEMM helper takes built-ins, buffers and shared tiles"
)]
fn winograd_gemm_64x64_impl<const SUBGROUP: u32>(
    lid: UVec3,
    wg_id: UVec3,
    push: &WinogradGemmPush,
    v_in: &[UVec4],
    u_weights: &[UVec4],
    m_out: &mut [UVec4],
    shared_a: &mut [u32; 2 * BUF_STRIDE_64],
    shared_b: &mut [u32; 2 * BUF_STRIDE_64],
    shared_c: &mut [f32; 4 * 256],
) {
    let tid = lid.x;
    let wave_id = tid / SUBGROUP;
    let lane_id = tid % SUBGROUP;
    let wave_m = (wave_id / 2) * 32;
    let wave_n = (wave_id % 2) * 32;
    let pos = wg_id.z;
    let features = push.features;
    let features_v4 = features / 8;
    let num_steps = features / 16;
    let tile_m_base = wg_id.x * 64;
    let tile_n_base = wg_id.y * 64;

    let active_loader = tid < 128;
    let load_row = (tid & 127) / 2;
    let load_col_v4 = tid & 1;
    let m_row = tile_m_base + load_row;
    let n_row = tile_n_base + load_row;
    let m_valid = m_row < push.cur_tiles;
    let n_valid = n_row < features;
    let a_row_base = (pos * push.padded_tiles + m_row) * features_v4 + load_col_v4;
    let b_row_base = (pos * features + n_row) * features_v4 + load_col_v4;
    let lds_off = (load_row as usize) * STRIDE_U32 + (load_col_v4 as usize) * 4;

    if active_loader {
        let init_a = if m_valid {
            unsafe { *v_in.index_unchecked(a_row_base as usize) }
        } else {
            UVec4::ZERO
        };
        let init_b = if n_valid {
            unsafe { *u_weights.index_unchecked(b_row_base as usize) }
        } else {
            UVec4::ZERO
        };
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
    let mut step = 0u32;
    while step < num_steps {
        let has_next = step + 1 < num_steps;
        let mut next_a = UVec4::ZERO;
        let mut next_b = UVec4::ZERO;

        if has_next && active_loader {
            let next_k_v4 = (step + 1) * 2;
            if m_valid {
                next_a = unsafe { *v_in.index_unchecked((a_row_base + next_k_v4) as usize) };
            }
            if n_valid {
                next_b = unsafe { *u_weights.index_unchecked((b_row_base + next_k_v4) as usize) };
            }
        }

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

        if has_next {
            let next_buf = 1 - cur_buf;
            let next_off = next_buf * BUF_STRIDE_64 + lds_off;
            if active_loader {
                store_uvec4_lds(shared_a, next_off, next_a);
                store_uvec4_lds(shared_b, next_off, next_b);
            }
            workgroup_memory_barrier_with_group_sync();
            cur_buf = next_buf;
        }

        step += 1;
    }

    let wave_c_offset = (wave_id * 256) as usize;
    let base_n_v4 = (tile_n_base + wave_n) / 8;

    store_m_subtile(
        acc00,
        wave_c_offset,
        lane_id,
        pos,
        tile_m_base + wave_m,
        base_n_v4,
        push.padded_tiles,
        features_v4,
        m_out,
        shared_c,
    );
    store_m_subtile(
        acc01,
        wave_c_offset,
        lane_id,
        pos,
        tile_m_base + wave_m,
        base_n_v4 + 2,
        push.padded_tiles,
        features_v4,
        m_out,
        shared_c,
    );
    store_m_subtile(
        acc10,
        wave_c_offset,
        lane_id,
        pos,
        tile_m_base + wave_m + 16,
        base_n_v4,
        push.padded_tiles,
        features_v4,
        m_out,
        shared_c,
    );
    store_m_subtile(
        acc11,
        wave_c_offset,
        lane_id,
        pos,
        tile_m_base + wave_m + 16,
        base_n_v4 + 2,
        push.padded_tiles,
        features_v4,
        m_out,
        shared_c,
    );
}

#[spirv(compute(threads(128, 1, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point takes built-ins, bindings and workgroup scratch"
)]
pub fn cnn_winograd_gemm_64x64_w32_f16(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &WinogradGemmPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] v_in: &[UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] u_weights: &[UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] m_out: &mut [UVec4],
    #[spirv(workgroup)] shared_a: &mut [u32; 2 * BUF_STRIDE_64],
    #[spirv(workgroup)] shared_b: &mut [u32; 2 * BUF_STRIDE_64],
    #[spirv(workgroup)] shared_c: &mut [f32; 4 * 256],
) {
    winograd_gemm_64x64_impl::<32>(
        lid, wg_id, push, v_in, u_weights, m_out, shared_a, shared_b, shared_c,
    );
}

#[spirv(compute(threads(256, 1, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point takes built-ins, bindings and workgroup scratch"
)]
pub fn cnn_winograd_gemm_64x64_w64_f16(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &WinogradGemmPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] v_in: &[UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] u_weights: &[UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] m_out: &mut [UVec4],
    #[spirv(workgroup)] shared_a: &mut [u32; 2 * BUF_STRIDE_64],
    #[spirv(workgroup)] shared_b: &mut [u32; 2 * BUF_STRIDE_64],
    #[spirv(workgroup)] shared_c: &mut [f32; 4 * 256],
) {
    winograd_gemm_64x64_impl::<64>(
        lid, wg_id, push, v_in, u_weights, m_out, shared_a, shared_b, shared_c,
    );
}

#[inline(always)]
fn load_m_row(m_in: &[u32], base: u32, pos_stride: u32, pr: u32) -> (Vec2, Vec2) {
    let p0 = pr * 4;
    let m0 = f16x2_to_vec2(unsafe { *m_in.index_unchecked((base + p0 * pos_stride) as usize) });
    let m1 = f16x2_to_vec2(unsafe { *m_in.index_unchecked((base + (p0 + 1) * pos_stride) as usize) });
    let m2 = f16x2_to_vec2(unsafe { *m_in.index_unchecked((base + (p0 + 2) * pos_stride) as usize) });
    let m3 = f16x2_to_vec2(unsafe { *m_in.index_unchecked((base + (p0 + 3) * pos_stride) as usize) });

    let t0 = m0 + m1 + m2;
    let t1 = m1 - m2 - m3;
    (t0, t1)
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "Winograd output pixel writer takes coordinates, transformed value, bias and epilogue buffers"
)]
fn write_winograd_out_pixel(
    oy: u32,
    ox: u32,
    value: Vec2,
    bias_v2: Vec2,
    u32_ch: u32,
    push: &WinogradOutPush,
    residual: &[u32],
    skip: &[u32],
    output: &mut [u32],
) {
    if oy < push.height && ox < push.width {
        let out_idx = ((oy * push.width + ox) * push.features_u32 + u32_ch) as usize;
        let biased = value + bias_v2;
        let mut res = Vec2::new(
            apply_activation(biased.x, push.flags),
            apply_activation(biased.y, push.flags),
        );

        if (push.flags & FLAG_RESIDUAL) != 0 {
            res += f16x2_to_vec2(unsafe { *residual.index_unchecked(out_idx) });
        }

        if (push.flags & FLAG_SKIP) != 0 {
            res += f16x2_to_vec2(unsafe { *skip.index_unchecked(out_idx) });
        }

        unsafe {
            *output.index_unchecked_mut(out_idx) = pack_f16x2_rne(res);
        }
    }
}

#[spirv(compute(threads(32, 8, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point takes built-ins and storage bindings"
)]
pub fn cnn_winograd_out_vec4_f16(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &WinogradOutPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] m_in: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] bias: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] residual: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] skip: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] output: &mut [u32],
) {
    let tx = wg_id.x * 8 + lid.y;
    let s_ty = wg_id.y;
    let u32_ch = wg_id.z * 32 + lid.x;

    if tx >= push.tiles_x || s_ty >= push.strip_ty || u32_ch >= push.features_u32 {
        return;
    }

    let tile_idx = s_ty * push.tiles_x + tx;
    let ty = push.ty_start + s_ty;
    let pos_stride = push.padded_tiles * push.features_u32;
    let base = tile_idx * push.features_u32 + u32_ch;

    let (r0_0, r0_1) = load_m_row(m_in, base, pos_stride, 0);
    let mut y00 = r0_0;
    let mut y01 = r0_1;

    let (r1_0, r1_1) = load_m_row(m_in, base, pos_stride, 1);
    y00 += r1_0;
    y01 += r1_1;
    let mut y10 = r1_0;
    let mut y11 = r1_1;

    let (r2_0, r2_1) = load_m_row(m_in, base, pos_stride, 2);
    y00 += r2_0;
    y01 += r2_1;
    y10 -= r2_0;
    y11 -= r2_1;

    let (r3_0, r3_1) = load_m_row(m_in, base, pos_stride, 3);
    y10 -= r3_0;
    y11 -= r3_1;

    let bias_v2 = if (push.flags & FLAG_BIAS) != 0 {
        f16x2_to_vec2(unsafe { *bias.index_unchecked(u32_ch as usize) })
    } else {
        Vec2::ZERO
    };

    let base_y = ty * 2;
    let base_x = tx * 2;
    write_winograd_out_pixel(base_y, base_x, y00, bias_v2, u32_ch, push, residual, skip, output);
    write_winograd_out_pixel(
        base_y,
        base_x + 1,
        y01,
        bias_v2,
        u32_ch,
        push,
        residual,
        skip,
        output,
    );
    write_winograd_out_pixel(
        base_y + 1,
        base_x,
        y10,
        bias_v2,
        u32_ch,
        push,
        residual,
        skip,
        output,
    );
    write_winograd_out_pixel(
        base_y + 1,
        base_x + 1,
        y11,
        bias_v2,
        u32_ch,
        push,
        residual,
        skip,
        output,
    );
}
