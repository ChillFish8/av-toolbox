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
const F64_M_ITERS: u32 = 4;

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
    pub features_v4: u32,
    pub tiles_x: u32,
    pub ty_start: u32,
    pub strip_ty: u32,
    pub padded_tiles: u32,
    pub flags: u32,
}

#[derive(Clone, Copy)]
struct Vec2x4 {
    c0: Vec2,
    c1: Vec2,
    c2: Vec2,
    c3: Vec2,
}

impl Vec2x4 {
    const ZERO: Self = Self {
        c0: Vec2::ZERO,
        c1: Vec2::ZERO,
        c2: Vec2::ZERO,
        c3: Vec2::ZERO,
    };

    #[inline(always)]
    fn from_uvec4(bits: UVec4) -> Self {
        Self {
            c0: f16x2_to_vec2(bits.x),
            c1: f16x2_to_vec2(bits.y),
            c2: f16x2_to_vec2(bits.z),
            c3: f16x2_to_vec2(bits.w),
        }
    }

    #[inline(always)]
    fn add(self, other: Self) -> Self {
        Self {
            c0: self.c0 + other.c0,
            c1: self.c1 + other.c1,
            c2: self.c2 + other.c2,
            c3: self.c3 + other.c3,
        }
    }

    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        Self {
            c0: self.c0 - other.c0,
            c1: self.c1 - other.c1,
            c2: self.c2 - other.c2,
            c3: self.c3 - other.c3,
        }
    }

    #[inline(always)]
    fn activate(self, flags: u32) -> Self {
        Self {
            c0: Vec2::new(
                apply_activation(self.c0.x, flags),
                apply_activation(self.c0.y, flags),
            ),
            c1: Vec2::new(
                apply_activation(self.c1.x, flags),
                apply_activation(self.c1.y, flags),
            ),
            c2: Vec2::new(
                apply_activation(self.c2.x, flags),
                apply_activation(self.c2.y, flags),
            ),
            c3: Vec2::new(
                apply_activation(self.c3.x, flags),
                apply_activation(self.c3.y, flags),
            ),
        }
    }

    #[inline(always)]
    fn pack(self) -> UVec4 {
        UVec4::new(
            pack_f16x2_rne(self.c0),
            pack_f16x2_rne(self.c1),
            pack_f16x2_rne(self.c2),
            pack_f16x2_rne(self.c3),
        )
    }
}

#[inline(always)]
fn transform_in_row_lane(
    shared_in: &[u32; HALO_PIXELS * IN_U32_STRIDE],
    row_a: usize,
    row_b: usize,
    u32_off: usize,
    mode: u32,
) -> (u32, u32, u32, u32) {
    let a0 = f16x2_to_vec2(unsafe { *shared_in.index_unchecked(row_a * IN_U32_STRIDE + u32_off) });
    let a1 = f16x2_to_vec2(unsafe { *shared_in.index_unchecked((row_a + 1) * IN_U32_STRIDE + u32_off) });
    let a2 = f16x2_to_vec2(unsafe { *shared_in.index_unchecked((row_a + 2) * IN_U32_STRIDE + u32_off) });
    let a3 = f16x2_to_vec2(unsafe { *shared_in.index_unchecked((row_a + 3) * IN_U32_STRIDE + u32_off) });

    let b0 = f16x2_to_vec2(unsafe { *shared_in.index_unchecked(row_b * IN_U32_STRIDE + u32_off) });
    let b1 = f16x2_to_vec2(unsafe { *shared_in.index_unchecked((row_b + 1) * IN_U32_STRIDE + u32_off) });
    let b2 = f16x2_to_vec2(unsafe { *shared_in.index_unchecked((row_b + 2) * IN_U32_STRIDE + u32_off) });
    let b3 = f16x2_to_vec2(unsafe { *shared_in.index_unchecked((row_b + 3) * IN_U32_STRIDE + u32_off) });

    let (t0, t1, t2, t3) = if mode == 0 {
        (a0 - b0, a1 - b1, a2 - b2, a3 - b3)
    } else if mode == 1 {
        (a0 + b0, a1 + b1, a2 + b2, a3 + b3)
    } else {
        (b0 - a0, b1 - a1, b2 - a2, b3 - a3)
    };

    let p0 = pack_f16x2_rne(t0 - t2);
    let p1 = pack_f16x2_rne(t1 + t2);
    let p2 = pack_f16x2_rne(t2 - t1);
    let p3 = pack_f16x2_rne(t1 - t3);
    (p0, p1, p2, p3)
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "Winograd input row emitter takes output buffer, shared halo, row pair and tile indices"
)]
fn emit_winograd_in_row_v4(
    v_out: &mut [UVec4],
    shared_in: &[u32; HALO_PIXELS * IN_U32_STRIDE],
    pos_row: u32,
    row_a: usize,
    row_b: usize,
    mode: u32,
    u32_local_base: usize,
    tile_idx: u32,
    padded_tiles: u32,
    features_v4: u32,
    ch_v4: u32,
) {
    let (c0_0, c1_0, c2_0, c3_0) = transform_in_row_lane(shared_in, row_a, row_b, u32_local_base, mode);
    let (c0_1, c1_1, c2_1, c3_1) = transform_in_row_lane(shared_in, row_a, row_b, u32_local_base + 1, mode);
    let (c0_2, c1_2, c2_2, c3_2) = transform_in_row_lane(shared_in, row_a, row_b, u32_local_base + 2, mode);
    let (c0_3, c1_3, c2_3, c3_3) = transform_in_row_lane(shared_in, row_a, row_b, u32_local_base + 3, mode);

    let pos_base = pos_row * 4;
    let idx0 = ((pos_base * padded_tiles + tile_idx) * features_v4 + ch_v4) as usize;
    let idx1 = (((pos_base + 1) * padded_tiles + tile_idx) * features_v4 + ch_v4) as usize;
    let idx2 = (((pos_base + 2) * padded_tiles + tile_idx) * features_v4 + ch_v4) as usize;
    let idx3 = (((pos_base + 3) * padded_tiles + tile_idx) * features_v4 + ch_v4) as usize;

    unsafe {
        *v_out.index_unchecked_mut(idx0) = UVec4::new(c0_0, c0_1, c0_2, c0_3);
        *v_out.index_unchecked_mut(idx1) = UVec4::new(c1_0, c1_1, c1_2, c1_3);
        *v_out.index_unchecked_mut(idx2) = UVec4::new(c2_0, c2_1, c2_2, c2_3);
        *v_out.index_unchecked_mut(idx3) = UVec4::new(c3_0, c3_1, c3_2, c3_3);
    }
}

#[spirv(compute(threads(128, 1, 1)))]
pub fn cnn_winograd_in_vec4_f16(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &WinogradInPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] v_out: &mut [UVec4],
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
        let cv = load_idx & 7;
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

    let ch_v4_local = tid & 7;
    let local_tx = (tid >> 3) & 3;
    let local_ty = tid >> 5;
    let ch_v4 = ch_v4_base + ch_v4_local;
    let tx = wg_id.x * 4 + local_tx;
    let s_ty = wg_id.y * 4 + local_ty;

    if tx >= push.tiles_x || s_ty >= push.strip_ty || ch_v4 >= push.features_v4 {
        return;
    }

    let tile_idx = s_ty * push.tiles_x + tx;
    let base_r = (local_ty * 2) as usize;
    let base_c = (local_tx * 2) as usize;
    let u32_local_base = (ch_v4_local * 4) as usize;

    let r0 = base_r * HALO_SIDE + base_c;
    let r1 = (base_r + 1) * HALO_SIDE + base_c;
    let r2 = (base_r + 2) * HALO_SIDE + base_c;
    let r3 = (base_r + 3) * HALO_SIDE + base_c;

    let mut pos_row = 0u32;
    while pos_row < 4 {
        let (row_a, row_b, mode) = if pos_row == 0 {
            (r0, r2, 0u32)
        } else if pos_row == 1 {
            (r1, r2, 1u32)
        } else if pos_row == 2 {
            (r1, r2, 2u32)
        } else {
            (r1, r3, 0u32)
        };

        emit_winograd_in_row_v4(
            v_out,
            shared_in,
            pos_row,
            row_a,
            row_b,
            mode,
            u32_local_base,
            tile_idx,
            push.padded_tiles,
            push.features_v4,
            ch_v4,
        );
        pos_row += 1;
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
        let col_v4 = lane_id & 1;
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

    let load_row = (tid & 127) / 2;
    let load_col_v4 = tid & 1;
    let m_row = tile_m_base + load_row;
    let n_row = tile_n_base + load_row;
    let m_valid = m_row < push.cur_tiles;
    let n_valid = n_row < features;
    let a_row_base = (pos * push.padded_tiles + m_row) * features_v4 + load_col_v4;
    let b_row_base = (pos * features + n_row) * features_v4 + load_col_v4;
    let lds_off = (load_row as usize) * STRIDE_U32 + (load_col_v4 as usize) * 4;

    if SUBGROUP == 32 || tid < 128 {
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
    while step + 1 < num_steps {
        let next_k_v4 = (step + 1) * 2;
        let (next_a, next_b) = if SUBGROUP == 32 || tid < 128 {
            let a = if m_valid {
                unsafe { *v_in.index_unchecked((a_row_base + next_k_v4) as usize) }
            } else {
                UVec4::ZERO
            };
            let b = if n_valid {
                unsafe { *u_weights.index_unchecked((b_row_base + next_k_v4) as usize) }
            } else {
                UVec4::ZERO
            };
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
#[expect(
    clippy::too_many_arguments,
    reason = "Winograd f64 K-step helper takes shared tiles, offsets and four accumulators"
)]
fn winograd_f64_mma_step(
    shared_a: &[u32; 2 * BUF_STRIDE_64],
    shared_b: &[u32; 4 * BUF_STRIDE_64],
    a_buf_off: usize,
    b_chunk_off: usize,
    a0_off: usize,
    a1_off: usize,
    b0_off: usize,
    b1_off: usize,
    acc00: &mut CooperativeMatrix<f32, MATRIX_ACCUMULATOR, 16, 16>,
    acc01: &mut CooperativeMatrix<f32, MATRIX_ACCUMULATOR, 16, 16>,
    acc10: &mut CooperativeMatrix<f32, MATRIX_ACCUMULATOR, 16, 16>,
    acc11: &mut CooperativeMatrix<f32, MATRIX_ACCUMULATOR, 16, 16>,
) {
    let mat_a0 = unsafe {
        load_workgroup_at_u32::<MATRIX_A, 16, 16, { 2 * BUF_STRIDE_64 }>(
            shared_a,
            a_buf_off + a0_off,
            ROW_MAJOR,
            STRIDE_U32 as u32,
        )
    };
    let mat_a1 = unsafe {
        load_workgroup_at_u32::<MATRIX_A, 16, 16, { 2 * BUF_STRIDE_64 }>(
            shared_a,
            a_buf_off + a1_off,
            ROW_MAJOR,
            STRIDE_U32 as u32,
        )
    };
    let mat_b0 = unsafe {
        load_workgroup_at_u32::<MATRIX_B, 16, 16, { 4 * BUF_STRIDE_64 }>(
            shared_b,
            b_chunk_off + b0_off,
            COLUMN_MAJOR,
            STRIDE_U32 as u32,
        )
    };
    *acc00 = mul_add(mat_a0, mat_b0, *acc00);
    *acc10 = mul_add(mat_a1, mat_b0, *acc10);

    let mat_b1 = unsafe {
        load_workgroup_at_u32::<MATRIX_B, 16, 16, { 4 * BUF_STRIDE_64 }>(
            shared_b,
            b_chunk_off + b1_off,
            COLUMN_MAJOR,
            STRIDE_U32 as u32,
        )
    };
    *acc01 = mul_add(mat_a0, mat_b1, *acc01);
    *acc11 = mul_add(mat_a1, mat_b1, *acc11);
}

#[spirv(compute(threads(128, 1, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point takes built-ins, bindings and workgroup scratch"
)]
pub fn cnn_winograd_gemm_f64_w32_f16(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &WinogradGemmPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] v_in: &[UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] u_weights: &[UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] m_out: &mut [UVec4],
    #[spirv(workgroup)] shared_a: &mut [u32; 2 * BUF_STRIDE_64],
    #[spirv(workgroup)] shared_b: &mut [u32; 4 * BUF_STRIDE_64],
    #[spirv(workgroup)] shared_c: &mut [f32; 4 * 256],
) {
    let tid = lid.x;
    let wave_id = tid / 32;
    let lane_id = tid % 32;
    let wave_m = (wave_id / 2) * 32;
    let wave_n = (wave_id % 2) * 32;
    let pos = wg_id.z;

    let load_row = tid / 2;
    let load_col_v4 = tid & 1;
    let lds_off = (load_row as usize) * STRIDE_U32 + (load_col_v4 as usize) * 4;
    let b_row_base = (pos * 64 + load_row) * 8 + load_col_v4;

    for k_step in 0..4usize {
        let b_val = unsafe { *u_weights.index_unchecked((b_row_base + (k_step as u32) * 2) as usize) };
        store_uvec4_lds(shared_b, k_step * BUF_STRIDE_64 + lds_off, b_val);
    }

    workgroup_memory_barrier_with_group_sync();

    let a0_off = (wave_m as usize) * STRIDE_U32;
    let a1_off = ((wave_m + 16) as usize) * STRIDE_U32;
    let b0_off = (wave_n as usize) * STRIDE_U32;
    let b1_off = ((wave_n + 16) as usize) * STRIDE_U32;
    let wave_c_offset = (wave_id * 256) as usize;
    let base_n_v4 = wave_n / 8;

    for m_iter in 0..F64_M_ITERS {
        let tile_m_base = (wg_id.x * F64_M_ITERS + m_iter) * 64;
        if tile_m_base < push.padded_tiles {
            let m_row = tile_m_base + load_row;
            let m_valid = m_row < push.cur_tiles;
            let a_row_base = (pos * push.padded_tiles + m_row) * 8 + load_col_v4;

            let a0 = if m_valid {
                unsafe { *v_in.index_unchecked(a_row_base as usize) }
            } else {
                UVec4::ZERO
            };
            store_uvec4_lds(shared_a, lds_off, a0);
            workgroup_memory_barrier_with_group_sync();

            let mut acc00 = unsafe { coop_zero_f32() };
            let mut acc01 = unsafe { coop_zero_f32() };
            let mut acc10 = unsafe { coop_zero_f32() };
            let mut acc11 = unsafe { coop_zero_f32() };

            let a1 = if m_valid {
                unsafe { *v_in.index_unchecked((a_row_base + 2) as usize) }
            } else {
                UVec4::ZERO
            };
            winograd_f64_mma_step(
                shared_a, shared_b, 0, 0, a0_off, a1_off, b0_off, b1_off, &mut acc00, &mut acc01, &mut acc10,
                &mut acc11,
            );
            store_uvec4_lds(shared_a, BUF_STRIDE_64 + lds_off, a1);
            workgroup_memory_barrier_with_group_sync();

            let a2 = if m_valid {
                unsafe { *v_in.index_unchecked((a_row_base + 4) as usize) }
            } else {
                UVec4::ZERO
            };
            winograd_f64_mma_step(
                shared_a,
                shared_b,
                BUF_STRIDE_64,
                BUF_STRIDE_64,
                a0_off,
                a1_off,
                b0_off,
                b1_off,
                &mut acc00,
                &mut acc01,
                &mut acc10,
                &mut acc11,
            );
            store_uvec4_lds(shared_a, lds_off, a2);
            workgroup_memory_barrier_with_group_sync();

            let a3 = if m_valid {
                unsafe { *v_in.index_unchecked((a_row_base + 6) as usize) }
            } else {
                UVec4::ZERO
            };
            winograd_f64_mma_step(
                shared_a,
                shared_b,
                0,
                2 * BUF_STRIDE_64,
                a0_off,
                a1_off,
                b0_off,
                b1_off,
                &mut acc00,
                &mut acc01,
                &mut acc10,
                &mut acc11,
            );
            store_uvec4_lds(shared_a, BUF_STRIDE_64 + lds_off, a3);
            workgroup_memory_barrier_with_group_sync();

            winograd_f64_mma_step(
                shared_a,
                shared_b,
                BUF_STRIDE_64,
                3 * BUF_STRIDE_64,
                a0_off,
                a1_off,
                b0_off,
                b1_off,
                &mut acc00,
                &mut acc01,
                &mut acc10,
                &mut acc11,
            );

            store_m_subtile(
                acc00,
                wave_c_offset,
                lane_id,
                pos,
                tile_m_base + wave_m,
                base_n_v4,
                push.padded_tiles,
                8,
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
                8,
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
                8,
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
                8,
                m_out,
                shared_c,
            );
        }
    }
}

#[inline(always)]
fn load_m_row_v4(m_in: &[UVec4], base: u32, pos_stride: u32, pr: u32) -> (Vec2x4, Vec2x4) {
    let p0 = pr * 4;
    let m0 = Vec2x4::from_uvec4(unsafe { *m_in.index_unchecked((base + p0 * pos_stride) as usize) });
    let m1 = Vec2x4::from_uvec4(unsafe { *m_in.index_unchecked((base + (p0 + 1) * pos_stride) as usize) });
    let m2 = Vec2x4::from_uvec4(unsafe { *m_in.index_unchecked((base + (p0 + 2) * pos_stride) as usize) });
    let m3 = Vec2x4::from_uvec4(unsafe { *m_in.index_unchecked((base + (p0 + 3) * pos_stride) as usize) });

    let t0 = m0.add(m1).add(m2);
    let t1 = m1.sub(m2).sub(m3);
    (t0, t1)
}

#[inline(always)]
fn load_u32_vec2x4(buf: &[u32], base_u32: usize) -> Vec2x4 {
    let b0 = unsafe { *buf.index_unchecked(base_u32) };
    let b1 = unsafe { *buf.index_unchecked(base_u32 + 1) };
    let b2 = unsafe { *buf.index_unchecked(base_u32 + 2) };
    let b3 = unsafe { *buf.index_unchecked(base_u32 + 3) };
    Vec2x4 {
        c0: f16x2_to_vec2(b0),
        c1: f16x2_to_vec2(b1),
        c2: f16x2_to_vec2(b2),
        c3: f16x2_to_vec2(b3),
    }
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "Winograd output pixel writer takes coordinates, transformed value, bias and epilogue buffers"
)]
fn write_winograd_out_pixel_v4(
    oy: u32,
    ox: u32,
    value: Vec2x4,
    bias_val: Vec2x4,
    ch_v4: u32,
    push: &WinogradOutPush,
    residual: &[u32],
    skip: &[u32],
    output: &mut [UVec4],
) {
    if oy < push.height && ox < push.width {
        let out_idx_v4 = ((oy * push.width + ox) * push.features_v4 + ch_v4) as usize;
        let elem_u32 = out_idx_v4 * 4;
        let mut res = value.add(bias_val).activate(push.flags);

        if (push.flags & FLAG_RESIDUAL) != 0 {
            res = res.add(load_u32_vec2x4(residual, elem_u32));
        }

        if (push.flags & FLAG_SKIP) != 0 {
            res = res.add(load_u32_vec2x4(skip, elem_u32));
        }

        unsafe {
            *output.index_unchecked_mut(out_idx_v4) = res.pack();
        }
    }
}

#[spirv(compute(threads(8, 32, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point takes built-ins and storage bindings"
)]
pub fn cnn_winograd_out_vec4_f16(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &WinogradOutPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] m_in: &[UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] bias: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] residual: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] skip: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] output: &mut [UVec4],
) {
    let ch_v4 = wg_id.z * 8 + lid.x;
    let tx = wg_id.x * 32 + lid.y;
    let s_ty = wg_id.y;

    if tx >= push.tiles_x || s_ty >= push.strip_ty || ch_v4 >= push.features_v4 {
        return;
    }

    let tile_idx = s_ty * push.tiles_x + tx;
    let ty = push.ty_start + s_ty;
    let pos_stride = push.padded_tiles * push.features_v4;
    let base = tile_idx * push.features_v4 + ch_v4;

    let (r0_0, r0_1) = load_m_row_v4(m_in, base, pos_stride, 0);
    let mut y00 = r0_0;
    let mut y01 = r0_1;

    let (r1_0, r1_1) = load_m_row_v4(m_in, base, pos_stride, 1);
    y00 = y00.add(r1_0);
    y01 = y01.add(r1_1);
    let mut y10 = r1_0;
    let mut y11 = r1_1;

    let (r2_0, r2_1) = load_m_row_v4(m_in, base, pos_stride, 2);
    y00 = y00.add(r2_0);
    y01 = y01.add(r2_1);
    y10 = y10.sub(r2_0);
    y11 = y11.sub(r2_1);

    let (r3_0, r3_1) = load_m_row_v4(m_in, base, pos_stride, 3);
    y10 = y10.sub(r3_0);
    y11 = y11.sub(r3_1);

    let bias_val = if (push.flags & FLAG_BIAS) != 0 {
        load_u32_vec2x4(bias, (ch_v4 * 4) as usize)
    } else {
        Vec2x4::ZERO
    };

    let base_y = ty * 2;
    let base_x = tx * 2;
    write_winograd_out_pixel_v4(base_y, base_x, y00, bias_val, ch_v4, push, residual, skip, output);
    write_winograd_out_pixel_v4(
        base_y,
        base_x + 1,
        y01,
        bias_val,
        ch_v4,
        push,
        residual,
        skip,
        output,
    );
    write_winograd_out_pixel_v4(
        base_y + 1,
        base_x,
        y10,
        bias_val,
        ch_v4,
        push,
        residual,
        skip,
        output,
    );
    write_winograd_out_pixel_v4(
        base_y + 1,
        base_x + 1,
        y11,
        bias_val,
        ch_v4,
        push,
        residual,
        skip,
        output,
    );
}
