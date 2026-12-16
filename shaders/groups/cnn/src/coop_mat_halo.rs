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
use spirv_std::glam::{UVec3, UVec4};
use spirv_std::spirv;

use crate::coop_mat::{
    CoopIgemmPush,
    STRIDE_U32,
    coop_zero_f32,
    epilogue_subtile_2d,
    load_workgroup_at_u32,
    store_uvec4_lds,
    store_workgroup_at,
};

const BAND_W: u32 = 8;
const HALO_W: u32 = 18;
const HALO_H: u32 = 10;
const HALO_PIXELS: usize = (HALO_W * HALO_H) as usize;
const HALO_LDS_LEN: usize = HALO_PIXELS * STRIDE_U32;
const HALO_V4_COUNT: u32 = (HALO_PIXELS * 2) as u32;
const B_BUF_STRIDE: usize = 64 * STRIDE_U32;
const SHARED_B_LEN: usize = 2 * B_BUF_STRIDE;
const SHARED_C_LEN: usize = 4 * 256;
const SHARED_C_QUARTER_LEN: usize = 2 * 256;

#[derive(Clone, Copy)]
#[repr(C)]
pub struct LastLayerPush {
    pub output_width: u32,
    pub region_x: u32,
    pub region_y: u32,
    pub region_width: u32,
    pub region_height: u32,
    pub core_x: u32,
    pub core_y: u32,
    pub core_width: u32,
    pub core_height: u32,
    pub features: u32,
    pub rounded: u32,
    pub peak: f32,
}

#[inline(always)]
unsafe fn load_storage_at_u32<const USE: u32, const R: u32, const C: u32>(
    slice: &[u32],
    offset: usize,
    layout: MatrixLayout,
    stride_u32: u32,
) -> CooperativeMatrix<f16, USE, R, C> {
    #[cfg(target_arch = "spirv")]
    unsafe {
        let mut result = MaybeUninit::<CooperativeMatrix<f16, USE, R, C>>::uninit();
        let layout_u32 = layout as u32;
        let ptr: *const u32 = slice.index_unchecked(offset);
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
        let _ = (slice, offset, layout, stride_u32);
        unreachable!("cooperative matrix load is GPU-only")
    }
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "pixel-shuffle write takes output buffer, coordinates, value and scaling parameters"
)]
fn write_doubled(
    output: &mut [f32],
    output_width: u32,
    plane_column: u32,
    plane_row: u32,
    channel: u32,
    value: f32,
    peak: f32,
    rounded: u32,
) {
    let clamped = value.clamp(0.0, 1.0);
    let mut scaled = clamped * peak;
    if rounded != 0 {
        scaled = (scaled + 0.5).floor();
    }

    let out_row = plane_row * 2 + (channel >> 1);
    let out_column = plane_column * 2 + (channel & 1);
    let out_idx = (out_row * output_width + out_column) as usize;
    unsafe {
        *output.index_unchecked_mut(out_idx) = scaled;
    }
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "halo loader precomputes per-thread source offsets for a 18x10 spatial tile"
)]
fn load_halo_v4(
    input: &[UVec4],
    shared_halo: &mut [u32; HALO_LDS_LEN],
    valid0: bool,
    pix_off0: u32,
    lds_off0: usize,
    has_second: bool,
    valid1: bool,
    pix_off1: u32,
    lds_off1: usize,
    k_v4: u32,
) {
    let val0 = if valid0 {
        unsafe { *input.index_unchecked((pix_off0 + k_v4) as usize) }
    } else {
        UVec4::ZERO
    };
    store_uvec4_lds(shared_halo, lds_off0, val0);

    if has_second {
        let val1 = if valid1 {
            unsafe { *input.index_unchecked((pix_off1 + k_v4) as usize) }
        } else {
            UVec4::ZERO
        };
        store_uvec4_lds(shared_halo, lds_off1, val1);
    }
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "epilogue flush takes all four channel accumulators, buffers, coordinates and shared staging"
)]
fn flush_wave_epilogue<const C_LEN: usize>(
    acc0: CooperativeMatrix<f32, MATRIX_ACCUMULATOR, 16, 16>,
    acc1: CooperativeMatrix<f32, MATRIX_ACCUMULATOR, 16, 16>,
    acc2: CooperativeMatrix<f32, MATRIX_ACCUMULATOR, 16, 16>,
    acc3: CooperativeMatrix<f32, MATRIX_ACCUMULATOR, 16, 16>,
    has_oc0: bool,
    has_oc1: bool,
    has_oc2: bool,
    has_oc3: bool,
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
    if has_oc0 {
        epilogue_subtile_2d(
            acc0,
            wave_c_offset,
            lane_id,
            tile_x_base,
            tile_y_base,
            sub_m_base,
            base_n_v4,
            width,
            height,
            features_v4,
            flags,
            bias,
            residual,
            skip,
            output,
            shared_c,
        );
    }
    if has_oc1 {
        epilogue_subtile_2d(
            acc1,
            wave_c_offset,
            lane_id,
            tile_x_base,
            tile_y_base,
            sub_m_base,
            base_n_v4 + 2,
            width,
            height,
            features_v4,
            flags,
            bias,
            residual,
            skip,
            output,
            shared_c,
        );
    }
    if has_oc2 {
        epilogue_subtile_2d(
            acc2,
            wave_c_offset,
            lane_id,
            tile_x_base,
            tile_y_base,
            sub_m_base,
            base_n_v4 + 4,
            width,
            height,
            features_v4,
            flags,
            bias,
            residual,
            skip,
            output,
            shared_c,
        );
    }
    if has_oc3 {
        epilogue_subtile_2d(
            acc3,
            wave_c_offset,
            lane_id,
            tile_x_base,
            tile_y_base,
            sub_m_base,
            base_n_v4 + 6,
            width,
            height,
            features_v4,
            flags,
            bias,
            residual,
            skip,
            output,
            shared_c,
        );
    }
}

#[spirv(compute(threads(256, 1, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point takes built-ins, bindings and workgroup scratch"
)]
pub fn cnn_coop_halo_128x64_w32_f16(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &CoopIgemmPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] bias: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] residual: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] skip: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] output: &mut [UVec4],
    #[spirv(workgroup)] shared_halo: &mut [u32; HALO_LDS_LEN],
    #[spirv(workgroup)] shared_b: &mut [u32; SHARED_B_LEN],
    #[spirv(workgroup)] shared_c: &mut [f32; SHARED_C_QUARTER_LEN],
) {
    let tid = lid.x;
    let wave_id = tid >> 5;
    let lane_id = tid & 31;
    let features = push.features;
    let features_v4 = features >> 3;

    let tiles_x = (push.width + 15) >> 4;
    let tiles_y = (push.height + 7) >> 3;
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
    let tile_y_base = tile_y * 8;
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
    let lds_off0 = (p0 as usize) * STRIDE_U32 + (h0 as usize) * 4;

    let idx1 = tid + 256;
    let has_second = idx1 < HALO_V4_COUNT;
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
    let lds_off1 = (p1 as usize) * STRIDE_U32 + (h1 as usize) * 4;

    let b_slot = tid >> 7;
    let b_row = (tid >> 1) & 63;
    let b_h = tid & 1;
    let b_n = tile_n_base + b_row;
    let b_valid = b_n < features;
    let b_row_base = (b_n * 9) * features_v4 + b_h;
    let b_lds_off = (b_slot as usize) * B_BUF_STRIDE + (b_row as usize) * STRIDE_U32 + (b_h as usize) * 4;

    let oc0 = tile_n_base;
    let oc1 = tile_n_base + 16;
    let oc2 = tile_n_base + 32;
    let oc3 = tile_n_base + 48;
    let has_oc0 = oc0 < features;
    let has_oc1 = oc1 < features;
    let has_oc2 = oc2 < features;
    let has_oc3 = oc3 < features;

    let mut acc0 = unsafe { coop_zero_f32() };
    let mut acc1 = unsafe { coop_zero_f32() };
    let mut acc2 = unsafe { coop_zero_f32() };
    let mut acc3 = unsafe { coop_zero_f32() };

    let mut k_v4 = 0u32;
    while k_v4 < features_v4 {
        load_halo_v4(
            input,
            shared_halo,
            valid0,
            pix_off0,
            lds_off0,
            has_second,
            valid1,
            pix_off1,
            lds_off1,
            k_v4,
        );

        let mut pair = 0u32;
        while pair < 5 {
            let tap = pair * 2 + b_slot;
            if tap < 9 {
                let w_val = if b_valid {
                    let w_off = (b_row_base + tap * features_v4 + k_v4) as usize;
                    unsafe { *weights.index_unchecked(w_off) }
                } else {
                    UVec4::ZERO
                };
                store_uvec4_lds(shared_b, b_lds_off, w_val);
            }

            workgroup_memory_barrier_with_group_sync();

            let mut sub_tap = 0u32;
            while sub_tap < 2 {
                let cur_tap = pair * 2 + sub_tap;
                if cur_tap < 9 {
                    let dy = cur_tap / 3;
                    let dx = cur_tap - dy * 3;
                    let halo_off = (((wave_id + dy) * HALO_W + dx) as usize) * STRIDE_U32;
                    let mat_a = unsafe {
                        load_workgroup_at_u32::<MATRIX_A, 16, 16, HALO_LDS_LEN>(
                            shared_halo,
                            halo_off,
                            ROW_MAJOR,
                            STRIDE_U32 as u32,
                        )
                    };
                    let b_base = (sub_tap as usize) * B_BUF_STRIDE;

                    if has_oc0 {
                        let mat_b = unsafe {
                            load_workgroup_at_u32::<MATRIX_B, 16, 16, SHARED_B_LEN>(
                                shared_b,
                                b_base,
                                COLUMN_MAJOR,
                                STRIDE_U32 as u32,
                            )
                        };
                        acc0 = mul_add(mat_a, mat_b, acc0);
                    }
                    if has_oc1 {
                        let mat_b = unsafe {
                            load_workgroup_at_u32::<MATRIX_B, 16, 16, SHARED_B_LEN>(
                                shared_b,
                                b_base + 16 * STRIDE_U32,
                                COLUMN_MAJOR,
                                STRIDE_U32 as u32,
                            )
                        };
                        acc1 = mul_add(mat_a, mat_b, acc1);
                    }
                    if has_oc2 {
                        let mat_b = unsafe {
                            load_workgroup_at_u32::<MATRIX_B, 16, 16, SHARED_B_LEN>(
                                shared_b,
                                b_base + 32 * STRIDE_U32,
                                COLUMN_MAJOR,
                                STRIDE_U32 as u32,
                            )
                        };
                        acc2 = mul_add(mat_a, mat_b, acc2);
                    }
                    if has_oc3 {
                        let mat_b = unsafe {
                            load_workgroup_at_u32::<MATRIX_B, 16, 16, SHARED_B_LEN>(
                                shared_b,
                                b_base + 48 * STRIDE_U32,
                                COLUMN_MAJOR,
                                STRIDE_U32 as u32,
                            )
                        };
                        acc3 = mul_add(mat_a, mat_b, acc3);
                    }
                }
                sub_tap += 1;
            }

            pair += 1;
            if pair < 5 || k_v4 + 2 < features_v4 {
                workgroup_memory_barrier_with_group_sync();
            }
        }

        k_v4 += 2;
    }

    let sub_m_base = wave_id * 16;
    let base_n_v4 = tile_n_base >> 3;

    let mut q = 0u32;
    while q < 4 {
        if (wave_id >> 1) == q {
            let wave_c_offset = ((wave_id & 1) as usize) * 256;
            flush_wave_epilogue(
                acc0,
                acc1,
                acc2,
                acc3,
                has_oc0,
                has_oc1,
                has_oc2,
                has_oc3,
                wave_c_offset,
                lane_id,
                tile_x_base,
                tile_y_base,
                sub_m_base,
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
        }
        q += 1;
        if q < 4 {
            workgroup_memory_barrier_with_group_sync();
        }
    }
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "last-layer flush stores one wave's 16x16 accumulator and writes 2x2 pixel-shuffled outputs"
)]
fn flush_last_layer_wave(
    acc: CooperativeMatrix<f32, MATRIX_ACCUMULATOR, 16, 16>,
    wave_c_offset: usize,
    lane_id: u32,
    core_x_base: u32,
    core_y_row: u32,
    push: &LastLayerPush,
    bias: &[f32],
    output: &mut [f32],
    shared_c: &mut [f32; SHARED_C_LEN],
) {
    unsafe {
        store_workgroup_at(acc, shared_c, wave_c_offset, ROW_MAJOR, 16);
    }
    subgroup_barrier();

    let px = lane_id >> 1;
    let pair = lane_id & 1;
    let cx = core_x_base + px;
    if cx < push.core_width && core_y_row < push.core_height {
        let ch0 = pair * 2;
        let ch1 = ch0 + 1;
        let c_base = wave_c_offset + (px * 16 + ch0) as usize;
        let val0 =
            unsafe { *shared_c.index_unchecked(c_base) } + unsafe { *bias.index_unchecked(ch0 as usize) };
        let val1 =
            unsafe { *shared_c.index_unchecked(c_base + 1) } + unsafe { *bias.index_unchecked(ch1 as usize) };

        let plane_col = push.core_x + cx;
        let plane_row = push.core_y + core_y_row;
        write_doubled(
            output,
            push.output_width,
            plane_col,
            plane_row,
            ch0,
            val0,
            push.peak,
            push.rounded,
        );
        write_doubled(
            output,
            push.output_width,
            plane_col,
            plane_row,
            ch1,
            val1,
            push.peak,
            push.rounded,
        );
    }

    subgroup_barrier();
}

#[spirv(compute(threads(256, 1, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point takes built-ins, bindings and workgroup scratch"
)]
pub fn artcnn_last_layer_wmma_f16(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &LastLayerPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] bias: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
    #[spirv(workgroup)] shared_halo: &mut [u32; HALO_LDS_LEN],
    #[spirv(workgroup)] shared_c: &mut [f32; SHARED_C_LEN],
) {
    let tid = lid.x;
    let wave_id = tid >> 5;
    let lane_id = tid & 31;
    let features = push.features;
    let features_v4 = features >> 3;
    let features_u32 = features >> 1;
    let weight_stride_u32 = 9 * features_u32;

    let core_x_base = wg_id.x * 16;
    let core_y_base = wg_id.y * 8;
    let region_col_base = (push.core_x - push.region_x) + core_x_base;
    let region_row_base = (push.core_y - push.region_y) + core_y_base;

    let p0 = tid >> 1;
    let h0 = tid & 1;
    let hr0 = p0 / HALO_W;
    let hc0 = p0 - hr0 * HALO_W;
    let src_r0 = (region_row_base + hr0).wrapping_sub(1);
    let src_c0 = (region_col_base + hc0).wrapping_sub(1);
    let valid0 = src_r0 < push.region_height && src_c0 < push.region_width;
    let pix_off0 = src_r0
        .wrapping_mul(push.region_width)
        .wrapping_add(src_c0)
        .wrapping_mul(features_v4)
        .wrapping_add(h0);
    let lds_off0 = (p0 as usize) * STRIDE_U32 + (h0 as usize) * 4;

    let idx1 = tid + 256;
    let has_second = idx1 < HALO_V4_COUNT;
    let p1 = idx1 >> 1;
    let h1 = idx1 & 1;
    let hr1 = p1 / HALO_W;
    let hc1 = p1 - hr1 * HALO_W;
    let src_r1 = (region_row_base + hr1).wrapping_sub(1);
    let src_c1 = (region_col_base + hc1).wrapping_sub(1);
    let valid1 = src_r1 < push.region_height && src_c1 < push.region_width;
    let pix_off1 = src_r1
        .wrapping_mul(push.region_width)
        .wrapping_add(src_c1)
        .wrapping_mul(features_v4)
        .wrapping_add(h1);
    let lds_off1 = (p1 as usize) * STRIDE_U32 + (h1 as usize) * 4;

    let mut acc = unsafe { coop_zero_f32() };

    let mut k_v4 = 0u32;
    while k_v4 < features_v4 {
        load_halo_v4(
            input,
            shared_halo,
            valid0,
            pix_off0,
            lds_off0,
            has_second,
            valid1,
            pix_off1,
            lds_off1,
            k_v4,
        );

        workgroup_memory_barrier_with_group_sync();

        let k_u32 = (k_v4 * 4) as usize;
        let mut dy = 0u32;
        while dy < 3 {
            let row_pixel_base = (wave_id + dy) * HALO_W;
            let mut dx = 0u32;
            while dx < 3 {
                let tap = dy * 3 + dx;
                let halo_off = ((row_pixel_base + dx) as usize) * STRIDE_U32;
                let mat_a = unsafe {
                    load_workgroup_at_u32::<MATRIX_A, 16, 16, HALO_LDS_LEN>(
                        shared_halo,
                        halo_off,
                        ROW_MAJOR,
                        STRIDE_U32 as u32,
                    )
                };
                let tap_u32 = (tap * features_u32) as usize + k_u32;
                let mat_b = unsafe {
                    load_storage_at_u32::<MATRIX_B, 16, 16>(weights, tap_u32, COLUMN_MAJOR, weight_stride_u32)
                };
                acc = mul_add(mat_a, mat_b, acc);

                dx += 1;
            }
            dy += 1;
        }

        k_v4 += 2;
        if k_v4 < features_v4 {
            workgroup_memory_barrier_with_group_sync();
        }
    }

    let core_y_row = core_y_base + wave_id;
    if wave_id < 4 {
        let wave_c_offset = (wave_id as usize) * 256;
        flush_last_layer_wave(
            acc,
            wave_c_offset,
            lane_id,
            core_x_base,
            core_y_row,
            push,
            bias,
            output,
            shared_c,
        );
    }

    workgroup_memory_barrier_with_group_sync();

    if wave_id >= 4 {
        let wave_c_offset = ((wave_id - 4) as usize) * 256;
        flush_last_layer_wave(
            acc,
            wave_c_offset,
            lane_id,
            core_x_base,
            core_y_row,
            push,
            bias,
            output,
            shared_c,
        );
    }
}
