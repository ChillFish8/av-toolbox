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

use crate::coop_mat::{CoopIgemmPush, coop_zero_f32, pack_f16x2_rne, store_workgroup_at};
use crate::{FLAG_BIAS, FLAG_RESIDUAL, FLAG_SKIP, apply_activation};

pub(crate) const BAND_W: u32 = 8;
pub(crate) const PACKED_B_STRIDE_U32: u32 = 8;
pub(crate) const PACKED_B_TILE_U32: usize = 128;
pub(crate) const SHARED_C_LEN: usize = 4 * 256;

const HALO_W: u32 = 18;
const HALO_H: u32 = 10;
const HALO_PIXELS: usize = (HALO_W * HALO_H) as usize;
const HALO_STRIDE_V4: usize = 3;
const HALO_LDS_V4_LEN: usize = HALO_PIXELS * HALO_STRIDE_V4;
const HALO_V4_COUNT: u32 = (HALO_PIXELS * 2) as u32;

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
pub(crate) unsafe fn load_storage_at_u32<const USE: u32, const R: u32, const C: u32>(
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
pub(crate) unsafe fn load_workgroup_v4_at<const USE: u32, const R: u32, const C: u32, const N: usize>(
    array: &[UVec4; N],
    offset: usize,
    layout: MatrixLayout,
    stride_v4: u32,
) -> CooperativeMatrix<f16, USE, R, C> {
    #[cfg(target_arch = "spirv")]
    unsafe {
        let mut result = MaybeUninit::<CooperativeMatrix<f16, USE, R, C>>::uninit();
        let layout_u32 = layout as u32;
        let ptr: *const UVec4 = array.index_unchecked(offset);
        asm!(
            "%u32 = OpTypeInt 32 0",
            "%layout = OpLoad %u32 {layout}",
            "%stride = OpLoad %u32 {stride}",
            "%result = OpCooperativeMatrixLoadKHR typeof* {out} {ptr} %layout %stride",
            "OpStore {out} %result",
            ptr = in(reg) ptr,
            layout = in(reg) &layout_u32,
            stride = in(reg) &stride_v4,
            out = in(reg) result.as_mut_ptr(),
        );
        result.assume_init()
    }

    #[cfg(not(target_arch = "spirv"))]
    {
        let _ = (array, offset, layout, stride_v4);
        unreachable!("cooperative matrix load is GPU-only")
    }
}

#[inline(always)]
fn apply_activation_vec2_spec(value: Vec2, epilogue_flags: u32) -> Vec2 {
    Vec2::new(
        apply_activation(value.x, epilogue_flags),
        apply_activation(value.y, epilogue_flags),
    )
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "specialized 2D sub-tile epilogue takes accumulator, buffers, coordinates and shared staging"
)]
pub(crate) fn epilogue_subtile_spec<const C_LEN: usize>(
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
    epilogue_flags: u32,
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

    let row = lane_id >> 1;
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
        if (epilogue_flags & FLAG_BIAS) != 0 {
            v0 += f16x2_to_vec2(unsafe { *bias.index_unchecked(ch_u32) });
            v1 += f16x2_to_vec2(unsafe { *bias.index_unchecked(ch_u32 + 1) });
            v2 += f16x2_to_vec2(unsafe { *bias.index_unchecked(ch_u32 + 2) });
            v3 += f16x2_to_vec2(unsafe { *bias.index_unchecked(ch_u32 + 3) });
        }

        v0 = apply_activation_vec2_spec(v0, epilogue_flags);
        v1 = apply_activation_vec2_spec(v1, epilogue_flags);
        v2 = apply_activation_vec2_spec(v2, epilogue_flags);
        v3 = apply_activation_vec2_spec(v3, epilogue_flags);

        let features_u32 = features_v4 * 4;
        let elem_u32 = (m * features_u32) as usize + ch_u32;
        if (epilogue_flags & FLAG_RESIDUAL) != 0 {
            v0 += f16x2_to_vec2(unsafe { *residual.index_unchecked(elem_u32) });
            v1 += f16x2_to_vec2(unsafe { *residual.index_unchecked(elem_u32 + 1) });
            v2 += f16x2_to_vec2(unsafe { *residual.index_unchecked(elem_u32 + 2) });
            v3 += f16x2_to_vec2(unsafe { *residual.index_unchecked(elem_u32 + 3) });
        }

        if (epilogue_flags & FLAG_SKIP) != 0 {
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

    subgroup_barrier();
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "epilogue flush takes all four channel accumulators, buffers, coordinates and shared staging"
)]
pub(crate) fn flush_wave_epilogue_spec<const C_LEN: usize>(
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
    epilogue_flags: u32,
    bias: &[u32],
    residual: &[u32],
    skip: &[u32],
    output: &mut [UVec4],
    shared_c: &mut [f32; C_LEN],
) {
    if has_oc0 {
        epilogue_subtile_spec(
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
            epilogue_flags,
            bias,
            residual,
            skip,
            output,
            shared_c,
        );
    }
    if has_oc1 {
        epilogue_subtile_spec(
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
            epilogue_flags,
            bias,
            residual,
            skip,
            output,
            shared_c,
        );
    }
    if has_oc2 {
        epilogue_subtile_spec(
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
            epilogue_flags,
            bias,
            residual,
            skip,
            output,
            shared_c,
        );
    }
    if has_oc3 {
        epilogue_subtile_spec(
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
            epilogue_flags,
            bias,
            residual,
            skip,
            output,
            shared_c,
        );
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
fn fetch_halo_pair(
    input: &[UVec4],
    valid0: bool,
    pix_off0: u32,
    has_second: bool,
    valid1: bool,
    pix_off1: u32,
    k_v4: u32,
) -> (UVec4, UVec4) {
    let val0 = if valid0 {
        unsafe { *input.index_unchecked((pix_off0 + k_v4) as usize) }
    } else {
        UVec4::ZERO
    };
    let val1 = if has_second && valid1 {
        unsafe { *input.index_unchecked((pix_off1 + k_v4) as usize) }
    } else {
        UVec4::ZERO
    };
    (val0, val1)
}

#[inline(always)]
fn store_halo_pair(
    shared_halo: &mut [UVec4; HALO_LDS_V4_LEN],
    lds_v4_off0: usize,
    val0: UVec4,
    has_second: bool,
    lds_v4_off1: usize,
    val1: UVec4,
) {
    unsafe {
        *shared_halo.index_unchecked_mut(lds_v4_off0) = val0;
    }
    if has_second {
        unsafe {
            *shared_halo.index_unchecked_mut(lds_v4_off1) = val1;
        }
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
    let lds_v4_off1 = (p1 as usize) * HALO_STRIDE_V4 + (h1 as usize);

    let mut acc0 = unsafe { coop_zero_f32() };
    let mut acc1 = unsafe { coop_zero_f32() };
    let mut acc2 = unsafe { coop_zero_f32() };
    let mut acc3 = unsafe { coop_zero_f32() };

    let (init_v0, init_v1) = fetch_halo_pair(input, valid0, pix_off0, has_second, valid1, pix_off1, 0);
    store_halo_pair(
        shared_halo,
        lds_v4_off0,
        init_v0,
        has_second,
        lds_v4_off1,
        init_v1,
    );
    workgroup_memory_barrier_with_group_sync();

    let mut k_chunk = 0u32;
    while k_chunk < k_chunks {
        let has_next = k_chunk + 1 < k_chunks;
        let (next_v0, next_v1) = if has_next {
            fetch_halo_pair(
                input,
                valid0,
                pix_off0,
                has_second,
                valid1,
                pix_off1,
                (k_chunk + 1) * 2,
            )
        } else {
            (UVec4::ZERO, UVec4::ZERO)
        };

        let mut dy = 0u32;
        while dy < 3 {
            let row_pixel_base = (wave_id + dy) * HALO_W;
            let mut dx = 0u32;
            while dx < 3 {
                let tap = dy * 3 + dx;
                let halo_v4_off = ((row_pixel_base + dx) as usize) * HALO_STRIDE_V4;
                let mat_a = unsafe {
                    load_workgroup_v4_at::<MATRIX_A, 16, 16, HALO_LDS_V4_LEN>(
                        shared_halo,
                        halo_v4_off,
                        ROW_MAJOR,
                        HALO_STRIDE_V4 as u32,
                    )
                };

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
                acc0 = mul_add(mat_a, mat_b0, acc0);
                acc1 = mul_add(mat_a, mat_b1, acc1);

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
                acc2 = mul_add(mat_a, mat_b2, acc2);
                acc3 = mul_add(mat_a, mat_b3, acc3);

                dx += 1;
            }
            dy += 1;
        }

        if has_next {
            workgroup_memory_barrier_with_group_sync();
            store_halo_pair(
                shared_halo,
                lds_v4_off0,
                next_v0,
                has_second,
                lds_v4_off1,
                next_v1,
            );
            workgroup_memory_barrier_with_group_sync();
        }

        k_chunk += 1;
    }

    let has_oc0 = tile_n_base < features;
    let has_oc1 = tile_n_base + 16 < features;
    let has_oc2 = tile_n_base + 32 < features;
    let has_oc3 = tile_n_base + 48 < features;
    let sub_m_base = wave_id * 16;
    let base_n_v4 = tile_n_base >> 3;

    if wave_id < 4 {
        let wave_c_offset = (wave_id as usize) * 256;
        flush_wave_epilogue_spec(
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
            epilogue_flags,
            bias,
            residual,
            skip,
            output,
            shared_c,
        );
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
    #[spirv(workgroup)] shared_halo: &mut [UVec4; HALO_LDS_V4_LEN],
    #[spirv(workgroup)] shared_c: &mut [f32; SHARED_C_LEN],
) {
    let tid = lid.x;
    let wave_id = tid >> 5;
    let lane_id = tid & 31;
    let features = push.features;
    let features_v4 = features >> 3;
    let k_chunks = features >> 4;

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
    let lds_v4_off0 = (p0 as usize) * HALO_STRIDE_V4 + (h0 as usize);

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
    let lds_v4_off1 = (p1 as usize) * HALO_STRIDE_V4 + (h1 as usize);

    let mut acc = unsafe { coop_zero_f32() };

    let (init_v0, init_v1) = fetch_halo_pair(input, valid0, pix_off0, has_second, valid1, pix_off1, 0);
    store_halo_pair(
        shared_halo,
        lds_v4_off0,
        init_v0,
        has_second,
        lds_v4_off1,
        init_v1,
    );
    workgroup_memory_barrier_with_group_sync();

    let mut k_chunk = 0u32;
    while k_chunk < k_chunks {
        let has_next = k_chunk + 1 < k_chunks;
        let (next_v0, next_v1) = if has_next {
            fetch_halo_pair(
                input,
                valid0,
                pix_off0,
                has_second,
                valid1,
                pix_off1,
                (k_chunk + 1) * 2,
            )
        } else {
            (UVec4::ZERO, UVec4::ZERO)
        };

        let mut dy = 0u32;
        while dy < 3 {
            let row_pixel_base = (wave_id + dy) * HALO_W;
            let mut dx = 0u32;
            while dx < 3 {
                let tap = dy * 3 + dx;
                let halo_v4_off = ((row_pixel_base + dx) as usize) * HALO_STRIDE_V4;
                let mat_a = unsafe {
                    load_workgroup_v4_at::<MATRIX_A, 16, 16, HALO_LDS_V4_LEN>(
                        shared_halo,
                        halo_v4_off,
                        ROW_MAJOR,
                        HALO_STRIDE_V4 as u32,
                    )
                };
                let tap_u32 = ((k_chunk * 9 + tap) as usize) * PACKED_B_TILE_U32;
                let mat_b = unsafe {
                    load_storage_at_u32::<MATRIX_B, 16, 16>(
                        weights,
                        tap_u32,
                        COLUMN_MAJOR,
                        PACKED_B_STRIDE_U32,
                    )
                };
                acc = mul_add(mat_a, mat_b, acc);

                dx += 1;
            }
            dy += 1;
        }

        if has_next {
            workgroup_memory_barrier_with_group_sync();
            store_halo_pair(
                shared_halo,
                lds_v4_off0,
                next_v0,
                has_second,
                lds_v4_off1,
                next_v1,
            );
            workgroup_memory_barrier_with_group_sync();
        }

        k_chunk += 1;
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
