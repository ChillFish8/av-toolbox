use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::cooperative_matrix::{COLUMN_MAJOR, MATRIX_A, MATRIX_B, ROW_MAJOR, mul_add};
use spirv_std::glam::{UVec3, UVec4};
use spirv_std::spirv;

use crate::coop_mat::{CoopIgemmPush, coop_zero_f32};
use crate::coop_mat_halo::{
    BAND_W,
    PACKED_B_STRIDE_U32,
    PACKED_B_TILE_U32,
    SHARED_C_LEN,
    flush_wave_epilogue_spec,
    load_storage_at_u32,
    load_workgroup_v4_at,
};

const HALO_W: u32 = 18;
const HALO_H: u32 = 18;
const HALO_PIXELS: usize = (HALO_W * HALO_H) as usize;
const HALO_STRIDE_V4: usize = 2;
const HALO_LDS_V4_LEN: usize = HALO_PIXELS * HALO_STRIDE_V4;
const HALO_V4_COUNT: u32 = (HALO_PIXELS * 2) as u32;

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "halo triple loader issues all three global loads before any LDS store"
)]
fn load_halo_triple(
    input: &[UVec4],
    shared_halo: &mut [UVec4; HALO_LDS_V4_LEN],
    valid0: bool,
    pix_off0: u32,
    lds_v4_off0: usize,
    valid1: bool,
    pix_off1: u32,
    lds_v4_off1: usize,
    has_third: bool,
    valid2: bool,
    pix_off2: u32,
    lds_v4_off2: usize,
    k_v4: u32,
) {
    let val0 = if valid0 {
        unsafe { *input.index_unchecked((pix_off0 + k_v4) as usize) }
    } else {
        UVec4::ZERO
    };
    let val1 = if valid1 {
        unsafe { *input.index_unchecked((pix_off1 + k_v4) as usize) }
    } else {
        UVec4::ZERO
    };
    let val2 = if has_third && valid2 {
        unsafe { *input.index_unchecked((pix_off2 + k_v4) as usize) }
    } else {
        UVec4::ZERO
    };

    unsafe {
        *shared_halo.index_unchecked_mut(lds_v4_off0) = val0;
        *shared_halo.index_unchecked_mut(lds_v4_off1) = val1;
    }
    if has_third {
        unsafe {
            *shared_halo.index_unchecked_mut(lds_v4_off2) = val2;
        }
    }
}

#[spirv(compute(threads(256, 1, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point takes built-ins, bindings and workgroup scratch"
)]
pub fn cnn_coop_halo_256x64_w32_f16(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &CoopIgemmPush,
    #[spirv(spec_constant(id = 0, default = 0))] epilogue_flags: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] bias: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] residual: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] skip: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] output: &mut [UVec4],
    #[spirv(workgroup)] shared_halo: &mut [UVec4; HALO_LDS_V4_LEN],
    #[spirv(workgroup)] shared_c: &mut [f32; SHARED_C_LEN],
) {
    let tid = lid.x;
    let wave_id = tid >> 5;
    let lane_id = tid & 31;
    let features = push.features;
    let features_v4 = features >> 3;
    let k_chunks = features >> 4;
    let oc_tiles = ((features + 63) >> 6) * 4;

    let tiles_x = (push.width + 15) >> 4;
    let tiles_y = (push.height + 15) >> 4;
    let tile_linear = wg_id.y * tiles_x + wg_id.x;
    let tiles_per_band = BAND_W * tiles_y;
    let band_idx = tile_linear / tiles_per_band;
    let within_band = tile_linear - band_idx * tiles_per_band;
    let band_x = band_idx * BAND_W;
    let remaining_x = tiles_x - band_x;
    let band_w = if remaining_x < BAND_W { remaining_x } else { BAND_W };
    let tile_y = within_band / band_w;
    let tile_x = band_x + (within_band - tile_y * band_w);

    let tile_x_base = tile_x * 16;
    let tile_y_base = tile_y * 16;
    let wg_oc_tile = wg_id.z * 4;
    let tile_n_base = wg_id.z * 64;

    let p0 = tid >> 1;
    let h0 = tid & 1;
    let hr0 = p0 / HALO_W;
    let hc0 = p0 - hr0 * HALO_W;
    let src_r0 = (tile_y_base + hr0).wrapping_sub(1);
    let src_c0 = (tile_x_base + hc0).wrapping_sub(1);
    let valid0 = src_r0 < push.height && src_c0 < push.width;
    let pix_off0 = src_r0
        .wrapping_mul(push.width)
        .wrapping_add(src_c0)
        .wrapping_mul(features_v4)
        .wrapping_add(h0);
    let lds_v4_off0 = (p0 as usize) * HALO_STRIDE_V4 + (h0 as usize);

    let idx1 = tid + 256;
    let p1 = idx1 >> 1;
    let h1 = idx1 & 1;
    let hr1 = p1 / HALO_W;
    let hc1 = p1 - hr1 * HALO_W;
    let src_r1 = (tile_y_base + hr1).wrapping_sub(1);
    let src_c1 = (tile_x_base + hc1).wrapping_sub(1);
    let valid1 = src_r1 < push.height && src_c1 < push.width;
    let pix_off1 = src_r1
        .wrapping_mul(push.width)
        .wrapping_add(src_c1)
        .wrapping_mul(features_v4)
        .wrapping_add(h1);
    let lds_v4_off1 = (p1 as usize) * HALO_STRIDE_V4 + (h1 as usize);

    let idx2 = tid + 512;
    let has_third = idx2 < HALO_V4_COUNT;
    let p2 = idx2 >> 1;
    let h2 = idx2 & 1;
    let hr2 = p2 / HALO_W;
    let hc2 = p2 - hr2 * HALO_W;
    let src_r2 = (tile_y_base + hr2).wrapping_sub(1);
    let src_c2 = (tile_x_base + hc2).wrapping_sub(1);
    let valid2 = src_r2 < push.height && src_c2 < push.width;
    let pix_off2 = src_r2
        .wrapping_mul(push.width)
        .wrapping_add(src_c2)
        .wrapping_mul(features_v4)
        .wrapping_add(h2);
    let lds_v4_off2 = (p2 as usize) * HALO_STRIDE_V4 + (h2 as usize);

    let mut acc0_0 = unsafe { coop_zero_f32() };
    let mut acc0_1 = unsafe { coop_zero_f32() };
    let mut acc0_2 = unsafe { coop_zero_f32() };
    let mut acc0_3 = unsafe { coop_zero_f32() };
    let mut acc1_0 = unsafe { coop_zero_f32() };
    let mut acc1_1 = unsafe { coop_zero_f32() };
    let mut acc1_2 = unsafe { coop_zero_f32() };
    let mut acc1_3 = unsafe { coop_zero_f32() };

    let wave_row0 = wave_id * 2;
    let mut k_chunk = 0u32;
    while k_chunk < k_chunks {
        load_halo_triple(
            input,
            shared_halo,
            valid0,
            pix_off0,
            lds_v4_off0,
            valid1,
            pix_off1,
            lds_v4_off1,
            has_third,
            valid2,
            pix_off2,
            lds_v4_off2,
            k_chunk * 2,
        );
        workgroup_memory_barrier_with_group_sync();

        let mut dx = 0u32;
        while dx < 3 {
            let init_halo_off = ((wave_row0 * HALO_W + dx) as usize) * HALO_STRIDE_V4;
            let mut mat_a0 = unsafe {
                load_workgroup_v4_at::<MATRIX_A, 16, 16, HALO_LDS_V4_LEN>(
                    shared_halo,
                    init_halo_off,
                    ROW_MAJOR,
                    HALO_STRIDE_V4 as u32,
                )
            };

            let mut dy = 0u32;
            while dy < 3 {
                let next_halo_off = (((wave_row0 + dy + 1) * HALO_W + dx) as usize) * HALO_STRIDE_V4;
                let mat_a1 = unsafe {
                    load_workgroup_v4_at::<MATRIX_A, 16, 16, HALO_LDS_V4_LEN>(
                        shared_halo,
                        next_halo_off,
                        ROW_MAJOR,
                        HALO_STRIDE_V4 as u32,
                    )
                };

                let tap = dy * 3 + dx;
                let w_tap_base = ((k_chunk * 9 + tap) * oc_tiles + wg_oc_tile) as usize * PACKED_B_TILE_U32;

                let mat_b0 = unsafe {
                    load_storage_at_u32::<MATRIX_B, 16, 16>(
                        weights,
                        w_tap_base,
                        COLUMN_MAJOR,
                        PACKED_B_STRIDE_U32,
                    )
                };
                let mat_b1 = unsafe {
                    load_storage_at_u32::<MATRIX_B, 16, 16>(
                        weights,
                        w_tap_base + PACKED_B_TILE_U32,
                        COLUMN_MAJOR,
                        PACKED_B_STRIDE_U32,
                    )
                };
                acc0_0 = mul_add(mat_a0, mat_b0, acc0_0);
                acc1_0 = mul_add(mat_a1, mat_b0, acc1_0);
                acc0_1 = mul_add(mat_a0, mat_b1, acc0_1);
                acc1_1 = mul_add(mat_a1, mat_b1, acc1_1);

                let mat_b2 = unsafe {
                    load_storage_at_u32::<MATRIX_B, 16, 16>(
                        weights,
                        w_tap_base + 2 * PACKED_B_TILE_U32,
                        COLUMN_MAJOR,
                        PACKED_B_STRIDE_U32,
                    )
                };
                let mat_b3 = unsafe {
                    load_storage_at_u32::<MATRIX_B, 16, 16>(
                        weights,
                        w_tap_base + 3 * PACKED_B_TILE_U32,
                        COLUMN_MAJOR,
                        PACKED_B_STRIDE_U32,
                    )
                };
                acc0_2 = mul_add(mat_a0, mat_b2, acc0_2);
                acc1_2 = mul_add(mat_a1, mat_b2, acc1_2);
                acc0_3 = mul_add(mat_a0, mat_b3, acc0_3);
                acc1_3 = mul_add(mat_a1, mat_b3, acc1_3);

                mat_a0 = mat_a1;
                dy += 1;
            }
            dx += 1;
        }

        k_chunk += 1;
        if k_chunk < k_chunks {
            workgroup_memory_barrier_with_group_sync();
        }
    }

    let has_oc0 = tile_n_base < features;
    let has_oc1 = tile_n_base + 16 < features;
    let has_oc2 = tile_n_base + 32 < features;
    let has_oc3 = tile_n_base + 48 < features;
    let sub_m_base0 = wave_row0 * 16;
    let sub_m_base1 = (wave_row0 + 1) * 16;
    let base_n_v4 = tile_n_base >> 3;

    if wave_id < 4 {
        let wave_c_offset = (wave_id as usize) * 256;
        flush_wave_epilogue_spec(
            acc0_0,
            acc0_1,
            acc0_2,
            acc0_3,
            has_oc0,
            has_oc1,
            has_oc2,
            has_oc3,
            wave_c_offset,
            lane_id,
            tile_x_base,
            tile_y_base,
            sub_m_base0,
            base_n_v4,
            push.width,
            push.height,
            features_v4,
            epilogue_flags,
            bias,
            residual,
            skip,
            output,
            shared_c,
        );
        flush_wave_epilogue_spec(
            acc1_0,
            acc1_1,
            acc1_2,
            acc1_3,
            has_oc0,
            has_oc1,
            has_oc2,
            has_oc3,
            wave_c_offset,
            lane_id,
            tile_x_base,
            tile_y_base,
            sub_m_base1,
            base_n_v4,
            push.width,
            push.height,
            features_v4,
            epilogue_flags,
            bias,
            residual,
            skip,
            output,
            shared_c,
        );
    }

    workgroup_memory_barrier_with_group_sync();

    if wave_id >= 4 {
        let wave_c_offset = ((wave_id - 4) as usize) * 256;
        flush_wave_epilogue_spec(
            acc0_0,
            acc0_1,
            acc0_2,
            acc0_3,
            has_oc0,
            has_oc1,
            has_oc2,
            has_oc3,
            wave_c_offset,
            lane_id,
            tile_x_base,
            tile_y_base,
            sub_m_base0,
            base_n_v4,
            push.width,
            push.height,
            features_v4,
            epilogue_flags,
            bias,
            residual,
            skip,
            output,
            shared_c,
        );
        flush_wave_epilogue_spec(
            acc1_0,
            acc1_1,
            acc1_2,
            acc1_3,
            has_oc0,
            has_oc1,
            has_oc2,
            has_oc3,
            wave_c_offset,
            lane_id,
            tile_x_base,
            tile_y_base,
            sub_m_base1,
            base_n_v4,
            push.width,
            push.height,
            features_v4,
            epilogue_flags,
            bias,
            residual,
            skip,
            output,
            shared_c,
        );
    }
}
