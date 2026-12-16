use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::{FLAG_BIAS, FLAG_RESIDUAL, FLAG_SKIP, Sample, apply_activation};

const TILE_H: u32 = 4;
const TILE_W: u32 = 4;
const HALO_H: u32 = TILE_H + 2;
const HALO_W: u32 = TILE_W + 2;
const HALO_PIXELS: usize = (HALO_H * HALO_W) as usize;
const TILE_C: usize = 16;
const K_TILE: usize = 16;

#[derive(Clone, Copy)]
#[repr(C)]
pub struct DirectConvPush {
    pub width: u32,
    pub height: u32,
    pub features: u32,
    pub flags: u32,
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "direct convolution kernel binds input, weights, epilogue buffers and shared tiles"
)]
fn direct_3x3_impl<S: Sample>(
    lid: UVec3,
    wg_id: UVec3,
    push: &DirectConvPush,
    input: &[S],
    weights: &[S],
    bias: &[S],
    residual: &[S],
    skip: &[S],
    output: &mut [S],
    shared_in: &mut [f32; HALO_PIXELS * K_TILE],
    shared_w: &mut [f32; TILE_C * K_TILE],
) {
    let tid = lid.y * 16 + lid.x;
    let pixel_local = lid.x;
    let out_c_local = lid.y;
    let local_row = pixel_local / TILE_W;
    let local_col = pixel_local % TILE_W;

    let base_col = wg_id.x * TILE_W;
    let base_row = wg_id.y * TILE_H;
    let base_out_c = wg_id.z * (TILE_C as u32);

    let out_col = base_col + local_col;
    let out_row = base_row + local_row;
    let out_ch = base_out_c + out_c_local;
    let features = push.features;

    let mut acc = 0.0f32;

    let mut k_base = 0u32;
    while k_base < features {
        let mut load_idx = tid;
        while load_idx < (HALO_PIXELS * K_TILE) as u32 {
            let hp = load_idx / (K_TILE as u32);
            let k_off = load_idx % (K_TILE as u32);
            let h_row = hp / HALO_W;
            let h_col = hp % HALO_W;
            let src_row = base_row as i32 + h_row as i32 - 1;
            let src_col = base_col as i32 + h_col as i32 - 1;
            let in_ch = k_base + k_off;
            let inside = src_row >= 0
                && src_col >= 0
                && src_row < push.height as i32
                && src_col < push.width as i32
                && in_ch < features;

            let value = if inside {
                let offset = ((src_row as u32 * push.width + src_col as u32) * features + in_ch) as usize;
                unsafe { input.index_unchecked(offset).to_f32() }
            } else {
                0.0f32
            };

            shared_in[load_idx as usize] = value;
            load_idx += 256;
        }

        workgroup_memory_barrier_with_group_sync();

        for tap in 0..9u32 {
            let tap_row = tap / 3;
            let tap_col = tap % 3;
            let w_out_ch = base_out_c + lid.y;
            let w_in_ch = k_base + lid.x;
            let w_val = if w_out_ch < features && w_in_ch < features {
                let w_idx = ((w_out_ch * 9 + tap) * features + w_in_ch) as usize;
                unsafe { weights.index_unchecked(w_idx).to_f32() }
            } else {
                0.0f32
            };

            shared_w[(lid.y * (K_TILE as u32) + lid.x) as usize] = w_val;
            workgroup_memory_barrier_with_group_sync();

            let hp_row = local_row + tap_row;
            let hp_col = local_col + tap_col;
            let in_base = ((hp_row * HALO_W + hp_col) * (K_TILE as u32)) as usize;
            let w_base = (out_c_local * (K_TILE as u32)) as usize;

            for k in 0..K_TILE {
                acc += shared_in[in_base + k] * shared_w[w_base + k];
            }

            workgroup_memory_barrier_with_group_sync();
        }

        k_base += K_TILE as u32;
    }

    if out_row < push.height && out_col < push.width && out_ch < features {
        let out_index = ((out_row * push.width + out_col) * features + out_ch) as usize;

        if (push.flags & FLAG_BIAS) != 0 {
            acc += unsafe { bias.index_unchecked(out_ch as usize).to_f32() };
        }

        acc = apply_activation(acc, push.flags);

        if (push.flags & FLAG_RESIDUAL) != 0 {
            acc += unsafe { residual.index_unchecked(out_index).to_f32() };
        }

        if (push.flags & FLAG_SKIP) != 0 {
            acc += unsafe { skip.index_unchecked(out_index).to_f32() };
        }

        unsafe {
            *output.index_unchecked_mut(out_index) = S::from_f32(acc);
        }
    }
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point takes built-ins, bindings and workgroup scratch"
)]
pub fn cnn_direct_3x3_f32(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &DirectConvPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] bias: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] residual: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] skip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] output: &mut [f32],
    #[spirv(workgroup)] shared_in: &mut [f32; HALO_PIXELS * K_TILE],
    #[spirv(workgroup)] shared_w: &mut [f32; TILE_C * K_TILE],
) {
    direct_3x3_impl(
        lid, wg_id, push, input, weights, bias, residual, skip, output, shared_in, shared_w,
    );
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point takes built-ins, bindings and workgroup scratch"
)]
pub fn cnn_direct_3x3_f16(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &DirectConvPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] bias: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] residual: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] skip: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] output: &mut [f16],
    #[spirv(workgroup)] shared_in: &mut [f32; HALO_PIXELS * K_TILE],
    #[spirv(workgroup)] shared_w: &mut [f32; TILE_C * K_TILE],
) {
    direct_3x3_impl(
        lid, wg_id, push, input, weights, bias, residual, skip, output, shared_in, shared_w,
    );
}
