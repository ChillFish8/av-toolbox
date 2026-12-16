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
    ROW_MAJOR,
    mul_add,
};
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::coop_mat::{load_workgroup_at, store_workgroup_at};
use crate::{FLAG_BIAS, FLAG_RESIDUAL, FLAG_SKIP, apply_activation};

const HALO_SIDE: usize = 10;
const HALO_PIXELS: usize = HALO_SIDE * HALO_SIDE;
const K_TILE: usize = 16;
const PAD_STRIDE: usize = 24;

#[derive(Clone, Copy)]
#[repr(C)]
pub struct WinogradCoopPush {
    pub width: u32,
    pub height: u32,
    pub features: u32,
    pub tiles_x: u32,
    pub tiles_y: u32,
    pub flags: u32,
}

#[inline(always)]
unsafe fn coop_fadd(
    lhs: CooperativeMatrix<f32, MATRIX_ACCUMULATOR, 16, 16>,
    rhs: CooperativeMatrix<f32, MATRIX_ACCUMULATOR, 16, 16>,
) -> CooperativeMatrix<f32, MATRIX_ACCUMULATOR, 16, 16> {
    #[cfg(target_arch = "spirv")]
    unsafe {
        let mut result = MaybeUninit::<CooperativeMatrix<f32, MATRIX_ACCUMULATOR, 16, 16>>::uninit();
        asm!(
            "%lhs = OpLoad _ {lhs}",
            "%rhs = OpLoad _ {rhs}",
            "%sum = OpFAdd typeof* {out} %lhs %rhs",
            "OpStore {out} %sum",
            lhs = in(reg) &lhs,
            rhs = in(reg) &rhs,
            out = in(reg) result.as_mut_ptr(),
        );
        result.assume_init()
    }

    #[cfg(not(target_arch = "spirv"))]
    {
        let _ = (lhs, rhs);
        unreachable!("cooperative matrix add is GPU-only")
    }
}

#[inline(always)]
unsafe fn coop_fsub(
    lhs: CooperativeMatrix<f32, MATRIX_ACCUMULATOR, 16, 16>,
    rhs: CooperativeMatrix<f32, MATRIX_ACCUMULATOR, 16, 16>,
) -> CooperativeMatrix<f32, MATRIX_ACCUMULATOR, 16, 16> {
    #[cfg(target_arch = "spirv")]
    unsafe {
        let mut result = MaybeUninit::<CooperativeMatrix<f32, MATRIX_ACCUMULATOR, 16, 16>>::uninit();
        asm!(
            "%lhs = OpLoad _ {lhs}",
            "%rhs = OpLoad _ {rhs}",
            "%diff = OpFSub typeof* {out} %lhs %rhs",
            "OpStore {out} %diff",
            lhs = in(reg) &lhs,
            rhs = in(reg) &rhs,
            out = in(reg) result.as_mut_ptr(),
        );
        result.assume_init()
    }

    #[cfg(not(target_arch = "spirv"))]
    {
        let _ = (lhs, rhs);
        unreachable!("cooperative matrix sub is GPU-only")
    }
}

#[inline(always)]
fn transform_window_from_lds_f16(
    shared_in: &[f16; HALO_PIXELS * K_TILE],
    base_r: usize,
    base_c: usize,
    k_local: usize,
    pr: u32,
    pc: u32,
) -> f16 {
    let mut row_vals = [0.0f32; 4];
    #[expect(
        clippy::needless_range_loop,
        reason = "rust-gpu cannot unsize fixed arrays into slice iterators"
    )]
    for c in 0..4usize {
        let col = base_c + c;
        let idx0 = (base_r * HALO_SIDE + col) * K_TILE + k_local;
        let idx1 = ((base_r + 1) * HALO_SIDE + col) * K_TILE + k_local;
        let idx2 = ((base_r + 2) * HALO_SIDE + col) * K_TILE + k_local;
        let idx3 = ((base_r + 3) * HALO_SIDE + col) * K_TILE + k_local;
        let val = if pr == 0 {
            shared_in[idx0] as f32 - shared_in[idx2] as f32
        } else if pr == 1 {
            shared_in[idx1] as f32 + shared_in[idx2] as f32
        } else if pr == 2 {
            shared_in[idx2] as f32 - shared_in[idx1] as f32
        } else {
            shared_in[idx1] as f32 - shared_in[idx3] as f32
        };
        row_vals[c] = val;
    }

    let raw = if pc == 0 {
        row_vals[0] - row_vals[2]
    } else if pc == 1 {
        row_vals[1] + row_vals[2]
    } else if pc == 2 {
        row_vals[2] - row_vals[1]
    } else {
        row_vals[1] - row_vals[3]
    };

    raw as f16
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "Winograd epilogue helper takes accumulator, coordinates, buffers and staging tile"
)]
fn store_winograd_pixel<const SUBGROUP: u32>(
    acc: CooperativeMatrix<f32, MATRIX_ACCUMULATOR, 16, 16>,
    wave_c_offset: usize,
    lane_id: u32,
    wg_id: UVec3,
    wave_out_base: u32,
    dy: u32,
    dx: u32,
    push: &WinogradCoopPush,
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

    let features = push.features;
    let mut elem = lane_id;
    while elem < 256 {
        let tile_local = elem / 16;
        let ch_local = elem % 16;
        let local_ty = tile_local / 4;
        let local_tx = tile_local % 4;
        let tile_x = wg_id.x * 4 + local_tx;
        let tile_y = wg_id.y * 4 + local_ty;
        let out_ch = wave_out_base + ch_local;
        let oy = tile_y * 2 + dy;
        let ox = tile_x * 2 + dx;

        if tile_x < push.tiles_x
            && tile_y < push.tiles_y
            && oy < push.height
            && ox < push.width
            && out_ch < features
        {
            let out_index = ((oy * push.width + ox) * features + out_ch) as usize;
            let mut val = unsafe { *shared_c.index_unchecked(wave_c_offset + elem as usize) };

            if (push.flags & FLAG_BIAS) != 0 {
                val += unsafe { *bias.index_unchecked(out_ch as usize) as f32 };
            }

            val = apply_activation(val, push.flags);

            if (push.flags & FLAG_RESIDUAL) != 0 {
                val += unsafe { *residual.index_unchecked(out_index) as f32 };
            }

            if (push.flags & FLAG_SKIP) != 0 {
                val += unsafe { *skip.index_unchecked(out_index) as f32 };
            }

            unsafe {
                *output.index_unchecked_mut(out_index) = val as f16;
            }
        }

        elem += SUBGROUP;
    }

    workgroup_memory_barrier_with_group_sync();
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "cooperative-matrix Winograd helper takes built-ins, buffers and workgroup scratch"
)]
fn winograd_coop_impl<const SUBGROUP: u32, const WG: u32>(
    lid: UVec3,
    wg_id: UVec3,
    push: &WinogradCoopPush,
    input: &[f16],
    transformed_weights: &[f16],
    bias: &[f16],
    residual: &[f16],
    skip: &[f16],
    output: &mut [f16],
    shared_in: &mut [f16; HALO_PIXELS * K_TILE],
    shared_v: &mut [f16; 16 * PAD_STRIDE],
    shared_w: &mut [f16; 64 * PAD_STRIDE],
    shared_c: &mut [f32; 4 * 256],
) {
    let tid = lid.x;
    let wave_id = tid / SUBGROUP;
    let lane_id = tid % SUBGROUP;
    let features = push.features;
    let out_c_base = wg_id.z * 64;
    let wave_out_base = out_c_base + wave_id * 16;
    let block_base_r = (wg_id.y * 8) as i32 - 1;
    let block_base_c = (wg_id.x * 8) as i32 - 1;

    let mut init_idx = tid;
    while init_idx < 4 * 256 {
        shared_c[init_idx as usize] = 0.0f32;
        init_idx += WG;
    }

    workgroup_memory_barrier_with_group_sync();

    let wave_c_offset = (wave_id * 256) as usize;
    let zero_acc = unsafe {
        load_workgroup_at::<f32, MATRIX_ACCUMULATOR, 16, 16, 1024>(shared_c, wave_c_offset, ROW_MAJOR, 16)
    };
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

    let wave_w_offset = (wave_id as usize) * 16 * PAD_STRIDE;

    let mut k_base = 0u32;
    while k_base < features {
        let mut load_idx = tid;
        while load_idx < (HALO_PIXELS * K_TILE) as u32 {
            let pixel_idx = load_idx / (K_TILE as u32);
            let k_local = load_idx % (K_TILE as u32);
            let halo_y = pixel_idx / (HALO_SIDE as u32);
            let halo_x = pixel_idx % (HALO_SIDE as u32);
            let src_r = block_base_r + halo_y as i32;
            let src_c = block_base_c + halo_x as i32;
            let in_ch = k_base + k_local;
            let inside = src_r >= 0
                && src_c >= 0
                && src_r < push.height as i32
                && src_c < push.width as i32
                && in_ch < features;
            let val = if inside {
                let offset = ((src_r as u32 * push.width + src_c as u32) * features + in_ch) as usize;
                unsafe { *input.index_unchecked(offset) }
            } else {
                0.0f32 as f16
            };
            shared_in[load_idx as usize] = val;
            load_idx += WG;
        }

        workgroup_memory_barrier_with_group_sync();

        for pos in 0..16u32 {
            let pr = pos / 4;
            let pc = pos % 4;

            let mut v_idx = tid;
            while v_idx < 256 {
                let tile_local = v_idx / 16;
                let k_local = v_idx % 16;
                let local_ty = tile_local / 4;
                let local_tx = tile_local % 4;
                let tile_x = wg_id.x * 4 + local_tx;
                let tile_y = wg_id.y * 4 + local_ty;
                let in_ch = k_base + k_local;
                let v_val = if tile_x < push.tiles_x && tile_y < push.tiles_y && in_ch < features {
                    transform_window_from_lds_f16(
                        shared_in,
                        (local_ty * 2) as usize,
                        (local_tx * 2) as usize,
                        k_local as usize,
                        pr,
                        pc,
                    )
                } else {
                    0.0f32 as f16
                };
                shared_v[(tile_local as usize) * PAD_STRIDE + (k_local as usize)] = v_val;
                v_idx += WG;
            }

            let mut w_idx = tid;
            while w_idx < 1024 {
                let n_local = w_idx / 16;
                let k_local = w_idx % 16;
                let out_ch = out_c_base + n_local;
                let in_ch = k_base + k_local;
                let w_val = if out_ch < features && in_ch < features {
                    let offset = ((pos * features + out_ch) * features + in_ch) as usize;
                    unsafe { *transformed_weights.index_unchecked(offset) }
                } else {
                    0.0f32 as f16
                };
                shared_w[(n_local as usize) * PAD_STRIDE + (k_local as usize)] = w_val;
                w_idx += WG;
            }

            workgroup_memory_barrier_with_group_sync();

            let mat_v = unsafe {
                load_workgroup_at::<f16, MATRIX_A, 16, 16, { 16 * PAD_STRIDE }>(
                    shared_v,
                    0,
                    ROW_MAJOR,
                    PAD_STRIDE as u32,
                )
            };
            let mat_w = unsafe {
                load_workgroup_at::<f16, MATRIX_B, 16, 16, { 64 * PAD_STRIDE }>(
                    shared_w,
                    wave_w_offset,
                    COLUMN_MAJOR,
                    PAD_STRIDE as u32,
                )
            };
            let m_pos = mul_add(mat_v, mat_w, zero_acc);

            if pr < 3 && pc < 3 {
                acc00 = unsafe { coop_fadd(acc00, m_pos) };
            }

            if pr < 3 && pc == 1 {
                acc01 = unsafe { coop_fadd(acc01, m_pos) };
            } else if pr < 3 && pc >= 2 {
                acc01 = unsafe { coop_fsub(acc01, m_pos) };
            }

            if pr == 1 && pc < 3 {
                acc10 = unsafe { coop_fadd(acc10, m_pos) };
            } else if pr >= 2 && pc < 3 {
                acc10 = unsafe { coop_fsub(acc10, m_pos) };
            }

            if (pr == 1 && pc == 1) || (pr >= 2 && pc >= 2) {
                acc11 = unsafe { coop_fadd(acc11, m_pos) };
            } else if (pr == 1 && pc >= 2) || (pr >= 2 && pc == 1) {
                acc11 = unsafe { coop_fsub(acc11, m_pos) };
            }

            workgroup_memory_barrier_with_group_sync();
        }

        k_base += K_TILE as u32;
    }

    store_winograd_pixel::<SUBGROUP>(
        acc00,
        wave_c_offset,
        lane_id,
        wg_id,
        wave_out_base,
        0,
        0,
        push,
        bias,
        residual,
        skip,
        output,
        shared_c,
    );
    store_winograd_pixel::<SUBGROUP>(
        acc01,
        wave_c_offset,
        lane_id,
        wg_id,
        wave_out_base,
        0,
        1,
        push,
        bias,
        residual,
        skip,
        output,
        shared_c,
    );
    store_winograd_pixel::<SUBGROUP>(
        acc10,
        wave_c_offset,
        lane_id,
        wg_id,
        wave_out_base,
        1,
        0,
        push,
        bias,
        residual,
        skip,
        output,
        shared_c,
    );
    store_winograd_pixel::<SUBGROUP>(
        acc11,
        wave_c_offset,
        lane_id,
        wg_id,
        wave_out_base,
        1,
        1,
        push,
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
pub fn cnn_winograd_coop_w32_f16(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &WinogradCoopPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] transformed_weights: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] bias: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] residual: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] skip: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] output: &mut [f16],
    #[spirv(workgroup)] shared_in: &mut [f16; HALO_PIXELS * K_TILE],
    #[spirv(workgroup)] shared_v: &mut [f16; 16 * PAD_STRIDE],
    #[spirv(workgroup)] shared_w: &mut [f16; 64 * PAD_STRIDE],
    #[spirv(workgroup)] shared_c: &mut [f32; 4 * 256],
) {
    winograd_coop_impl::<32, 128>(
        lid,
        wg_id,
        push,
        input,
        transformed_weights,
        bias,
        residual,
        skip,
        output,
        shared_in,
        shared_v,
        shared_w,
        shared_c,
    );
}

#[spirv(compute(threads(256, 1, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point takes built-ins, bindings and workgroup scratch"
)]
pub fn cnn_winograd_coop_w64_f16(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &WinogradCoopPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] transformed_weights: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] bias: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] residual: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] skip: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] output: &mut [f16],
    #[spirv(workgroup)] shared_in: &mut [f16; HALO_PIXELS * K_TILE],
    #[spirv(workgroup)] shared_v: &mut [f16; 16 * PAD_STRIDE],
    #[spirv(workgroup)] shared_w: &mut [f16; 64 * PAD_STRIDE],
    #[spirv(workgroup)] shared_c: &mut [f32; 4 * 256],
) {
    winograd_coop_impl::<64, 256>(
        lid,
        wg_id,
        push,
        input,
        transformed_weights,
        bias,
        residual,
        skip,
        output,
        shared_in,
        shared_v,
        shared_w,
        shared_c,
    );
}
