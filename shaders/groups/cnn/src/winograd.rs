use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::{FLAG_BIAS, FLAG_RESIDUAL, FLAG_SKIP, apply_activation};

const TILE_T: usize = 16;
const TILE_C: usize = 16;
const TILE_K: usize = 16;

#[derive(Clone, Copy)]
#[repr(C)]
pub struct WinogradTransformPush {
    pub width: u32,
    pub height: u32,
    pub features: u32,
    pub tiles_x: u32,
    pub tiles_y: u32,
    pub count: u32,
    pub row_stride: u32,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct WinogradConvPush {
    pub width: u32,
    pub height: u32,
    pub features: u32,
    pub tiles_x: u32,
    pub tiles_y: u32,
    pub flags: u32,
}

#[inline(always)]
fn load_clamped_zero(
    input: &[f16],
    row: i32,
    col: i32,
    width: u32,
    height: u32,
    features: u32,
    ch: u32,
) -> f32 {
    let inside = row >= 0 && col >= 0 && row < height as i32 && col < width as i32 && ch < features;
    if inside {
        let offset = ((row as u32 * width + col as u32) * features + ch) as usize;
        unsafe { *input.index_unchecked(offset) as f32 }
    } else {
        0.0f32
    }
}

/// Computes `B^T d B` at position `(pr, pc)` for the 4x4 window starting at `(base_r, base_c)`.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "Winograd input transform takes window coordinates, dimensions and position"
)]
fn transform_window_at(
    input: &[f16],
    base_r: i32,
    base_c: i32,
    width: u32,
    height: u32,
    features: u32,
    ch: u32,
    pr: u32,
    pc: u32,
) -> f32 {
    let mut row_vals = [0.0f32; 4];
    #[expect(
        clippy::needless_range_loop,
        reason = "rust-gpu cannot unsize fixed arrays into slice iterators"
    )]
    for c in 0..4usize {
        let col = base_c + c as i32;
        let val = if pr == 0 {
            let d0 = load_clamped_zero(input, base_r, col, width, height, features, ch);
            let d2 = load_clamped_zero(input, base_r + 2, col, width, height, features, ch);
            d0 - d2
        } else if pr == 1 {
            let d1 = load_clamped_zero(input, base_r + 1, col, width, height, features, ch);
            let d2 = load_clamped_zero(input, base_r + 2, col, width, height, features, ch);
            d1 + d2
        } else if pr == 2 {
            let d1 = load_clamped_zero(input, base_r + 1, col, width, height, features, ch);
            let d2 = load_clamped_zero(input, base_r + 2, col, width, height, features, ch);
            d2 - d1
        } else {
            let d1 = load_clamped_zero(input, base_r + 1, col, width, height, features, ch);
            let d3 = load_clamped_zero(input, base_r + 3, col, width, height, features, ch);
            d1 - d3
        };
        row_vals[c] = val;
    }

    if pc == 0 {
        row_vals[0] - row_vals[2]
    } else if pc == 1 {
        row_vals[1] + row_vals[2]
    } else if pc == 2 {
        row_vals[2] - row_vals[1]
    } else {
        row_vals[1] - row_vals[3]
    }
}

#[inline(always)]
fn at_weight(out_idx: u32, pos: u32) -> f32 {
    if out_idx == 0 {
        if pos < 3 { 1.0 } else { 0.0 }
    } else if pos == 1 {
        1.0
    } else if pos == 2 || pos == 3 {
        -1.0
    } else {
        0.0
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn cnn_winograd_input_transform_f16(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &WinogradTransformPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f16],
) {
    let position = gid.y * push.row_stride + gid.x;
    if position >= push.count {
        return;
    }

    let ch = position % push.features;
    let tile_idx = position / push.features;
    let tile_y = tile_idx / push.tiles_x;
    let tile_x = tile_idx % push.tiles_x;
    let num_tiles = push.tiles_x * push.tiles_y;
    let base_r = (tile_y * 2) as i32 - 1;
    let base_c = (tile_x * 2) as i32 - 1;

    for pos in 0..16u32 {
        let pr = pos / 4;
        let pc = pos % 4;
        let transformed = transform_window_at(
            input,
            base_r,
            base_c,
            push.width,
            push.height,
            push.features,
            ch,
            pr,
            pc,
        );
        let out_idx = ((pos * num_tiles + tile_idx) * push.features + ch) as usize;
        unsafe {
            *output.index_unchecked_mut(out_idx) = transformed as f16;
        }
    }
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point takes built-ins, bindings and workgroup scratch"
)]
pub fn cnn_winograd_fused_f16(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &WinogradConvPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] transformed_weights: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] bias: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] residual: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] skip: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] output: &mut [f16],
    #[spirv(workgroup)] shared_v: &mut [f32; TILE_T * TILE_K],
    #[spirv(workgroup)] shared_w: &mut [f32; TILE_C * TILE_K],
) {
    let num_tiles = push.tiles_x * push.tiles_y;
    let tile_base = wg_id.x * (TILE_T as u32);
    let out_c_base = wg_id.y * (TILE_C as u32);
    let features = push.features;

    let tile_idx = tile_base + lid.x;
    let out_ch = out_c_base + lid.y;
    let tile_y = tile_idx / push.tiles_x;
    let tile_x = tile_idx % push.tiles_x;
    let base_r = (tile_y * 2) as i32 - 1;
    let base_c = (tile_x * 2) as i32 - 1;

    let mut y00 = 0.0f32;
    let mut y01 = 0.0f32;
    let mut y10 = 0.0f32;
    let mut y11 = 0.0f32;

    for pos in 0..16u32 {
        let pr = pos / 4;
        let pc = pos % 4;
        let mut m_val = 0.0f32;

        let mut k_base = 0u32;
        while k_base < features {
            let in_ch_v = k_base + lid.y;
            let v_val = if tile_idx < num_tiles && in_ch_v < features {
                let raw = transform_window_at(
                    input,
                    base_r,
                    base_c,
                    push.width,
                    push.height,
                    features,
                    in_ch_v,
                    pr,
                    pc,
                );
                (raw as f16) as f32
            } else {
                0.0f32
            };
            shared_v[(lid.x * (TILE_K as u32) + lid.y) as usize] = v_val;

            let w_out_ch = out_c_base + lid.y;
            let w_in_ch = k_base + lid.x;
            let w_val = if w_out_ch < features && w_in_ch < features {
                let w_idx = ((pos * features + w_out_ch) * features + w_in_ch) as usize;
                unsafe { *transformed_weights.index_unchecked(w_idx) as f32 }
            } else {
                0.0f32
            };
            shared_w[(lid.y * (TILE_K as u32) + lid.x) as usize] = w_val;

            workgroup_memory_barrier_with_group_sync();

            let v_base = (lid.x * (TILE_K as u32)) as usize;
            let w_base = (lid.y * (TILE_K as u32)) as usize;
            for k in 0..TILE_K {
                m_val += shared_v[v_base + k] * shared_w[w_base + k];
            }

            workgroup_memory_barrier_with_group_sync();
            k_base += TILE_K as u32;
        }

        let ar0 = at_weight(0, pr);
        let ar1 = at_weight(1, pr);
        let ac0 = at_weight(0, pc);
        let ac1 = at_weight(1, pc);

        y00 += ar0 * ac0 * m_val;
        y01 += ar0 * ac1 * m_val;
        y10 += ar1 * ac0 * m_val;
        y11 += ar1 * ac1 * m_val;
    }

    if tile_idx < num_tiles && out_ch < features {
        let bias_val = if (push.flags & FLAG_BIAS) != 0 {
            unsafe { *bias.index_unchecked(out_ch as usize) as f32 }
        } else {
            0.0f32
        };

        let out_ys = [tile_y * 2, tile_y * 2, tile_y * 2 + 1, tile_y * 2 + 1];
        let out_xs = [tile_x * 2, tile_x * 2 + 1, tile_x * 2, tile_x * 2 + 1];
        let vals = [y00, y01, y10, y11];

        for i in 0..4usize {
            let oy = out_ys[i];
            let ox = out_xs[i];
            if oy < push.height && ox < push.width {
                let out_index = ((oy * push.width + ox) * features + out_ch) as usize;
                let mut val = apply_activation(vals[i] + bias_val, push.flags);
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
        }
    }
}
