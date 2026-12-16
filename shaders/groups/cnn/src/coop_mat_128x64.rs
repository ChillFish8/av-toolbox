use spirv_std::arch::workgroup_memory_barrier_with_group_sync;
use spirv_std::cooperative_matrix::{COLUMN_MAJOR, MATRIX_A, MATRIX_B, ROW_MAJOR, mul_add};
use spirv_std::glam::{UVec3, UVec4};
use spirv_std::spirv;

use crate::coop_mat::{
    CoopIgemmPush,
    STRIDE_U32,
    coop_zero_f32,
    epilogue_subtile_2d,
    load_im2col_v4,
    load_weight_v4,
    load_workgroup_at_u32,
    store_uvec4_lds,
};

const BUF_STRIDE_A: usize = 128 * STRIDE_U32;
const BUF_STRIDE_B: usize = 64 * STRIDE_U32;

#[spirv(compute(threads(256, 1, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point takes built-ins, bindings and workgroup scratch"
)]
pub fn cnn_coop_igemm_128x64_w32_f16(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &CoopIgemmPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] bias: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] residual: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] skip: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] output: &mut [UVec4],
    #[spirv(workgroup)] shared_a: &mut [u32; 2 * BUF_STRIDE_A],
    #[spirv(workgroup)] shared_b: &mut [u32; 2 * BUF_STRIDE_B],
    #[spirv(workgroup)] shared_c: &mut [f32; 8 * 256],
) {
    let tid = lid.x;
    let wave_id = tid / 32;
    let lane_id = tid % 32;
    let wave_m = (wave_id / 2) * 32;
    let wave_n = (wave_id % 2) * 32;
    let features = push.features;
    let features_v4 = features / 8;
    let total_steps = 9 * (features / 16);
    let tile_x_base = wg_id.x * 16;
    let tile_y_base = wg_id.y * 8;
    let tile_n_base = wg_id.z * 64;

    let a_row = tid / 2;
    let a_col_v4 = tid & 1;
    let my_out_row = (tile_y_base + (a_row >> 4)) as i32;
    let my_out_col = (tile_x_base + (a_row & 15)) as i32;
    let m_valid = (my_out_row as u32) < push.height && (my_out_col as u32) < push.width;
    let a_lds_off = (a_row as usize) * STRIDE_U32 + (a_col_v4 as usize) * 4;

    let b_loader = tid < 128;
    let b_row = (tid & 127) / 2;
    let b_col_v4 = tid & 1;
    let n_row = tile_n_base + b_row;
    let n_valid = n_row < features;
    let b_lds_off = (b_row as usize) * STRIDE_U32 + (b_col_v4 as usize) * 4;

    let init_a = load_im2col_v4(
        input,
        m_valid,
        my_out_row,
        my_out_col,
        -1,
        -1,
        a_col_v4,
        push.width,
        push.height,
        features_v4,
    );
    store_uvec4_lds(shared_a, a_lds_off, init_a);

    if b_loader {
        let init_b = load_weight_v4(weights, n_valid, n_row, 0, b_col_v4, features_v4);
        store_uvec4_lds(shared_b, b_lds_off, init_b);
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

        let next_a = load_im2col_v4(
            input,
            m_valid,
            my_out_row,
            my_out_col,
            tap_row,
            tap_col,
            k_v4 + a_col_v4,
            push.width,
            push.height,
            features_v4,
        );
        let next_b = if b_loader {
            load_weight_v4(weights, n_valid, n_row, tap, k_v4 + b_col_v4, features_v4)
        } else {
            UVec4::ZERO
        };

        let buf_a_off = cur_buf * BUF_STRIDE_A;
        let buf_b_off = cur_buf * BUF_STRIDE_B;
        let mat_a0 = unsafe {
            load_workgroup_at_u32::<MATRIX_A, 16, 16, { 2 * BUF_STRIDE_A }>(
                shared_a,
                buf_a_off + a0_off,
                ROW_MAJOR,
                STRIDE_U32 as u32,
            )
        };
        let mat_a1 = unsafe {
            load_workgroup_at_u32::<MATRIX_A, 16, 16, { 2 * BUF_STRIDE_A }>(
                shared_a,
                buf_a_off + a1_off,
                ROW_MAJOR,
                STRIDE_U32 as u32,
            )
        };
        let mat_b0 = unsafe {
            load_workgroup_at_u32::<MATRIX_B, 16, 16, { 2 * BUF_STRIDE_B }>(
                shared_b,
                buf_b_off + b0_off,
                COLUMN_MAJOR,
                STRIDE_U32 as u32,
            )
        };
        acc00 = mul_add(mat_a0, mat_b0, acc00);
        acc10 = mul_add(mat_a1, mat_b0, acc10);

        let mat_b1 = unsafe {
            load_workgroup_at_u32::<MATRIX_B, 16, 16, { 2 * BUF_STRIDE_B }>(
                shared_b,
                buf_b_off + b1_off,
                COLUMN_MAJOR,
                STRIDE_U32 as u32,
            )
        };
        acc01 = mul_add(mat_a0, mat_b1, acc01);
        acc11 = mul_add(mat_a1, mat_b1, acc11);

        let next_buf = 1 - cur_buf;
        store_uvec4_lds(shared_a, next_buf * BUF_STRIDE_A + a_lds_off, next_a);
        if b_loader {
            store_uvec4_lds(shared_b, next_buf * BUF_STRIDE_B + b_lds_off, next_b);
        }

        workgroup_memory_barrier_with_group_sync();
        cur_buf = next_buf;
        step += 1;
    }

    let final_a_off = cur_buf * BUF_STRIDE_A;
    let final_b_off = cur_buf * BUF_STRIDE_B;
    let mat_a0 = unsafe {
        load_workgroup_at_u32::<MATRIX_A, 16, 16, { 2 * BUF_STRIDE_A }>(
            shared_a,
            final_a_off + a0_off,
            ROW_MAJOR,
            STRIDE_U32 as u32,
        )
    };
    let mat_a1 = unsafe {
        load_workgroup_at_u32::<MATRIX_A, 16, 16, { 2 * BUF_STRIDE_A }>(
            shared_a,
            final_a_off + a1_off,
            ROW_MAJOR,
            STRIDE_U32 as u32,
        )
    };
    let mat_b0 = unsafe {
        load_workgroup_at_u32::<MATRIX_B, 16, 16, { 2 * BUF_STRIDE_B }>(
            shared_b,
            final_b_off + b0_off,
            COLUMN_MAJOR,
            STRIDE_U32 as u32,
        )
    };
    acc00 = mul_add(mat_a0, mat_b0, acc00);
    acc10 = mul_add(mat_a1, mat_b0, acc10);

    let mat_b1 = unsafe {
        load_workgroup_at_u32::<MATRIX_B, 16, 16, { 2 * BUF_STRIDE_B }>(
            shared_b,
            final_b_off + b1_off,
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
