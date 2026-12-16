use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::float::f16x2_to_vec2;
use spirv_std::glam::{UVec3, UVec4, Vec2};
use spirv_std::spirv;

use crate::Sample;

const FIRST_TILE_W: usize = 16;
const FIRST_TILE_H: usize = 4;
const FIRST_HALO_W: usize = FIRST_TILE_W + 2;
const FIRST_HALO_H: usize = FIRST_TILE_H + 2;

const LAST_TILE: usize = 8;
const LAST_HALO: usize = LAST_TILE + 2;
const LAST_HALO_PIXELS: usize = LAST_HALO * LAST_HALO;
const LAST_K_CHUNK_F16: usize = 32;
const LAST_K_CHUNK_F32: usize = 16;
const LAST_K_CHUNK_V4: usize = 8;

#[derive(Clone, Copy)]
#[repr(C)]
pub struct FirstLayerPush {
    pub plane_width: u32,
    pub region_x: u32,
    pub region_y: u32,
    pub region_width: u32,
    pub region_height: u32,
    pub features: u32,
    pub peak: f32,
}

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

#[derive(Clone, Copy)]
#[repr(C)]
pub struct ShufflePush {
    pub output_width: u32,
    pub region_x: u32,
    pub region_y: u32,
    pub region_width: u32,
    pub core_x: u32,
    pub core_y: u32,
    pub core_width: u32,
    pub core_samples: u32,
    pub channels: u32,
    pub rounded: u32,
    pub row_stride: u32,
    pub peak: f32,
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

    let out_row = plane_row * 2 + channel / 2;
    let out_column = plane_column * 2 + channel % 2;
    unsafe {
        *output.index_unchecked_mut((out_row * output_width + out_column) as usize) = scaled;
    }
}

#[inline(always)]
fn dot_f16x8(in0: Vec2, in1: Vec2, in2: Vec2, in3: Vec2, weights: UVec4) -> f32 {
    let w0 = f16x2_to_vec2(weights.x);
    let w1 = f16x2_to_vec2(weights.y);
    let w2 = f16x2_to_vec2(weights.z);
    let w3 = f16x2_to_vec2(weights.w);

    in0.x * w0.x
        + in0.y * w0.y
        + in1.x * w1.x
        + in1.y * w1.y
        + in2.x * w2.x
        + in2.y * w2.y
        + in3.x * w3.x
        + in3.y * w3.y
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "tiled first-layer helper takes built-ins, buffers and workgroup halo"
)]
fn first_layer_impl<S: Sample>(
    lid: UVec3,
    wg_id: UVec3,
    push: &FirstLayerPush,
    input: &[f32],
    weights: &[S],
    bias: &[S],
    output: &mut [S],
    shared_in: &mut [f32; FIRST_HALO_W * FIRST_HALO_H],
) {
    let tid = lid.y * 64 + lid.x;
    if tid < (FIRST_HALO_W * FIRST_HALO_H) as u32 {
        let local_row = (tid / (FIRST_HALO_W as u32)) as i32;
        let local_col = (tid % (FIRST_HALO_W as u32)) as i32;
        let src_row = (wg_id.y * (FIRST_TILE_H as u32)) as i32 + local_row - 1;
        let src_col = (wg_id.x * (FIRST_TILE_W as u32)) as i32 + local_col - 1;
        let inside = src_col >= 0
            && src_row >= 0
            && src_col < push.region_width as i32
            && src_row < push.region_height as i32;
        let value = if inside {
            let plane_col = push.region_x + src_col as u32;
            let plane_row = push.region_y + src_row as u32;
            let raw = unsafe { *input.index_unchecked((plane_row * push.plane_width + plane_col) as usize) };
            raw / push.peak
        } else {
            0.0f32
        };
        unsafe {
            *shared_in.index_unchecked_mut(tid as usize) = value;
        }
    }

    workgroup_memory_barrier_with_group_sync();

    let channel = wg_id.z * 64 + lid.x;
    let row = wg_id.y * (FIRST_TILE_H as u32) + lid.y;
    if channel >= push.features || row >= push.region_height {
        return;
    }

    let w_base = (channel * 9) as usize;
    let bias_val = unsafe { bias.index_unchecked(channel as usize).to_f32() };
    let w0 = unsafe { weights.index_unchecked(w_base).to_f32() };
    let w1 = unsafe { weights.index_unchecked(w_base + 1).to_f32() };
    let w2 = unsafe { weights.index_unchecked(w_base + 2).to_f32() };
    let w3 = unsafe { weights.index_unchecked(w_base + 3).to_f32() };
    let w4 = unsafe { weights.index_unchecked(w_base + 4).to_f32() };
    let w5 = unsafe { weights.index_unchecked(w_base + 5).to_f32() };
    let w6 = unsafe { weights.index_unchecked(w_base + 6).to_f32() };
    let w7 = unsafe { weights.index_unchecked(w_base + 7).to_f32() };
    let w8 = unsafe { weights.index_unchecked(w_base + 8).to_f32() };

    let base_row = lid.y as usize;
    let row0 = base_row * FIRST_HALO_W;
    let row1 = (base_row + 1) * FIRST_HALO_W;
    let row2 = (base_row + 2) * FIRST_HALO_W;
    let col_base = wg_id.x * (FIRST_TILE_W as u32);
    let row_out_base = row * push.region_width;

    for dx in 0..(FIRST_TILE_W as u32) {
        let column = col_base + dx;
        if column < push.region_width {
            let col = dx as usize;
            let mut sum = bias_val;
            sum += w0 * unsafe { *shared_in.index_unchecked(row0 + col) };
            sum += w1 * unsafe { *shared_in.index_unchecked(row0 + col + 1) };
            sum += w2 * unsafe { *shared_in.index_unchecked(row0 + col + 2) };
            sum += w3 * unsafe { *shared_in.index_unchecked(row1 + col) };
            sum += w4 * unsafe { *shared_in.index_unchecked(row1 + col + 1) };
            sum += w5 * unsafe { *shared_in.index_unchecked(row1 + col + 2) };
            sum += w6 * unsafe { *shared_in.index_unchecked(row2 + col) };
            sum += w7 * unsafe { *shared_in.index_unchecked(row2 + col + 1) };
            sum += w8 * unsafe { *shared_in.index_unchecked(row2 + col + 2) };

            let out_idx = ((row_out_base + column) * push.features + channel) as usize;
            unsafe {
                *output.index_unchecked_mut(out_idx) = S::from_f32(sum);
            }
        }
    }
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "LDS-tiled last-layer helper takes built-ins, buffers and shared tiles"
)]
fn last_layer_impl<S: Sample, const K_CHUNK: usize, const IN_LEN: usize>(
    lid: UVec3,
    wg_id: UVec3,
    push: &LastLayerPush,
    input: &[S],
    weights: &[S],
    bias: &[S],
    output: &mut [f32],
    shared_in: &mut [S; IN_LEN],
    shared_red: &mut [f32; 64 * 4 * 4],
) {
    let tid = lid.x;
    let px = tid / 4;
    let sub = tid % 4;
    let local_y = px / (LAST_TILE as u32);
    let local_x = px % (LAST_TILE as u32);
    let tile_col_base = (push.core_x - push.region_x + wg_id.x * (LAST_TILE as u32)) as i32;
    let tile_row_base = (push.core_y - push.region_y + wg_id.y * (LAST_TILE as u32)) as i32;
    let width = push.region_width as i32;
    let height = push.region_height as i32;
    let features = push.features;
    let k_slice = (K_CHUNK / 4) as u32;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    let mut k_base = 0u32;
    while k_base < features {
        let mut load_idx = tid;
        while load_idx < (LAST_HALO_PIXELS * K_CHUNK) as u32 {
            let hp = load_idx / (K_CHUNK as u32);
            let k_off = load_idx % (K_CHUNK as u32);
            let hy = hp / (LAST_HALO as u32);
            let hx = hp % (LAST_HALO as u32);
            let src_r = tile_row_base + hy as i32 - 1;
            let src_c = tile_col_base + hx as i32 - 1;
            let in_ch = k_base + k_off;
            let inside = src_r >= 0 && src_c >= 0 && src_r < height && src_c < width && in_ch < features;
            let val = if inside {
                let idx = ((src_r as u32 * push.region_width + src_c as u32) * features + in_ch) as usize;
                unsafe { *input.index_unchecked(idx) }
            } else {
                S::from_f32(0.0)
            };
            unsafe {
                *shared_in.index_unchecked_mut(load_idx as usize) = val;
            }
            load_idx += 256;
        }

        workgroup_memory_barrier_with_group_sync();

        for tap in 0..9u32 {
            let ty = tap / 3;
            let tx = tap % 3;
            let in_base = ((local_y + ty) * (LAST_HALO as u32) + (local_x + tx)) * (K_CHUNK as u32);
            let w0_base = tap * features;
            let w1_base = (9 + tap) * features;
            let w2_base = (18 + tap) * features;
            let w3_base = (27 + tap) * features;

            for dk in 0..k_slice {
                let k_local = sub * k_slice + dk;
                let in_ch = k_base + k_local;
                if in_ch < features {
                    let value = unsafe { shared_in.index_unchecked((in_base + k_local) as usize).to_f32() };
                    acc0 += unsafe { weights.index_unchecked((w0_base + in_ch) as usize).to_f32() } * value;
                    acc1 += unsafe { weights.index_unchecked((w1_base + in_ch) as usize).to_f32() } * value;
                    acc2 += unsafe { weights.index_unchecked((w2_base + in_ch) as usize).to_f32() } * value;
                    acc3 += unsafe { weights.index_unchecked((w3_base + in_ch) as usize).to_f32() } * value;
                }
            }
        }

        k_base += K_CHUNK as u32;
        if k_base < features {
            workgroup_memory_barrier_with_group_sync();
        }
    }

    let red_base = (px * 16 + sub * 4) as usize;
    unsafe {
        *shared_red.index_unchecked_mut(red_base) = acc0;
        *shared_red.index_unchecked_mut(red_base + 1) = acc1;
        *shared_red.index_unchecked_mut(red_base + 2) = acc2;
        *shared_red.index_unchecked_mut(red_base + 3) = acc3;
    }

    workgroup_memory_barrier_with_group_sync();

    let cx = wg_id.x * (LAST_TILE as u32) + local_x;
    let cy = wg_id.y * (LAST_TILE as u32) + local_y;
    if cx < push.core_width && cy < push.core_height {
        let oc = sub;
        let px_base = (px * 16 + oc) as usize;
        let total = unsafe { bias.index_unchecked(oc as usize).to_f32() }
            + unsafe { *shared_red.index_unchecked(px_base) }
            + unsafe { *shared_red.index_unchecked(px_base + 4) }
            + unsafe { *shared_red.index_unchecked(px_base + 8) }
            + unsafe { *shared_red.index_unchecked(px_base + 12) };

        write_doubled(
            output,
            push.output_width,
            push.core_x + cx,
            push.core_y + cy,
            oc,
            total,
            push.peak,
            push.rounded,
        );
    }
}

#[spirv(compute(threads(64, 4, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point takes built-ins, bindings and workgroup scratch"
)]
pub fn artcnn_first_layer_f32(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &FirstLayerPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] bias: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
    #[spirv(workgroup)] shared_in: &mut [f32; FIRST_HALO_W * FIRST_HALO_H],
) {
    first_layer_impl(lid, wg_id, push, input, weights, bias, output, shared_in);
}

#[spirv(compute(threads(64, 4, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point takes built-ins, bindings and workgroup scratch"
)]
pub fn artcnn_first_layer_f16(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &FirstLayerPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] bias: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f16],
    #[spirv(workgroup)] shared_in: &mut [f32; FIRST_HALO_W * FIRST_HALO_H],
) {
    first_layer_impl(lid, wg_id, push, input, weights, bias, output, shared_in);
}

#[spirv(compute(threads(256, 1, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point takes built-ins, bindings and workgroup scratch"
)]
pub fn artcnn_last_layer_f32(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &LastLayerPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] bias: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
    #[spirv(workgroup)] shared_in: &mut [f32; LAST_HALO_PIXELS * LAST_K_CHUNK_F32],
    #[spirv(workgroup)] shared_red: &mut [f32; 64 * 4 * 4],
) {
    last_layer_impl::<f32, LAST_K_CHUNK_F32, { LAST_HALO_PIXELS * LAST_K_CHUNK_F32 }>(
        lid, wg_id, push, input, weights, bias, output, shared_in, shared_red,
    );
}

#[spirv(compute(threads(256, 1, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point takes built-ins, bindings and workgroup scratch"
)]
pub fn artcnn_last_layer_f16(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &LastLayerPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] bias: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
    #[spirv(workgroup)] shared_in: &mut [f16; LAST_HALO_PIXELS * LAST_K_CHUNK_F16],
    #[spirv(workgroup)] shared_red: &mut [f32; 64 * 4 * 4],
) {
    last_layer_impl::<f16, LAST_K_CHUNK_F16, { LAST_HALO_PIXELS * LAST_K_CHUNK_F16 }>(
        lid, wg_id, push, input, weights, bias, output, shared_in, shared_red,
    );
}

#[spirv(compute(threads(256, 1, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point takes built-ins, bindings and workgroup scratch"
)]
pub fn artcnn_last_layer_vec4_f16(
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(push_constant)] push: &LastLayerPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[UVec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] bias: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
    #[spirv(workgroup)] shared_in: &mut [UVec4; LAST_HALO_PIXELS * LAST_K_CHUNK_V4],
    #[spirv(workgroup)] shared_w: &mut [UVec4; 36 * LAST_K_CHUNK_V4],
    #[spirv(workgroup)] shared_red: &mut [f32; 64 * 4 * 4],
) {
    let tid = lid.x;
    let px = tid / 4;
    let sub = tid % 4;
    let local_y = px / (LAST_TILE as u32);
    let local_x = px % (LAST_TILE as u32);
    let tile_col_base = (push.core_x - push.region_x + wg_id.x * (LAST_TILE as u32)) as i32;
    let tile_row_base = (push.core_y - push.region_y + wg_id.y * (LAST_TILE as u32)) as i32;
    let width = push.region_width as i32;
    let height = push.region_height as i32;
    let features_v4 = push.features / 8;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    let mut k_base_v4 = 0u32;
    while k_base_v4 < features_v4 {
        let mut load_idx = tid;
        while load_idx < (LAST_HALO_PIXELS * LAST_K_CHUNK_V4) as u32 {
            let hp = load_idx / (LAST_K_CHUNK_V4 as u32);
            let cv = load_idx % (LAST_K_CHUNK_V4 as u32);
            let hy = hp / (LAST_HALO as u32);
            let hx = hp % (LAST_HALO as u32);
            let src_r = tile_row_base + hy as i32 - 1;
            let src_c = tile_col_base + hx as i32 - 1;
            let ch_v4 = k_base_v4 + cv;
            let inside = src_r >= 0 && src_c >= 0 && src_r < height && src_c < width && ch_v4 < features_v4;
            let val = if inside {
                let idx = ((src_r as u32 * push.region_width + src_c as u32) * features_v4 + ch_v4) as usize;
                unsafe { *input.index_unchecked(idx) }
            } else {
                UVec4::ZERO
            };
            unsafe {
                *shared_in.index_unchecked_mut(load_idx as usize) = val;
            }
            load_idx += 256;
        }

        let mut w_idx = tid;
        while w_idx < (36 * LAST_K_CHUNK_V4) as u32 {
            let w_row = w_idx / (LAST_K_CHUNK_V4 as u32);
            let cv = w_idx % (LAST_K_CHUNK_V4 as u32);
            let ch_v4 = k_base_v4 + cv;
            let val = if ch_v4 < features_v4 {
                let idx = (w_row * features_v4 + ch_v4) as usize;
                unsafe { *weights.index_unchecked(idx) }
            } else {
                UVec4::ZERO
            };
            unsafe {
                *shared_w.index_unchecked_mut(w_idx as usize) = val;
            }
            w_idx += 256;
        }

        workgroup_memory_barrier_with_group_sync();

        for tap in 0..9u32 {
            let ty = tap / 3;
            let tx = tap % 3;
            let in_base = ((local_y + ty) * (LAST_HALO as u32) + (local_x + tx)) * (LAST_K_CHUNK_V4 as u32);
            let w0_base = tap * (LAST_K_CHUNK_V4 as u32);
            let w1_base = (9 + tap) * (LAST_K_CHUNK_V4 as u32);
            let w2_base = (18 + tap) * (LAST_K_CHUNK_V4 as u32);
            let w3_base = (27 + tap) * (LAST_K_CHUNK_V4 as u32);

            for c_off in 0..2u32 {
                let cv = sub * 2 + c_off;
                let in_v4 = unsafe { *shared_in.index_unchecked((in_base + cv) as usize) };
                let in0 = f16x2_to_vec2(in_v4.x);
                let in1 = f16x2_to_vec2(in_v4.y);
                let in2 = f16x2_to_vec2(in_v4.z);
                let in3 = f16x2_to_vec2(in_v4.w);

                let w0 = unsafe { *shared_w.index_unchecked((w0_base + cv) as usize) };
                let w1 = unsafe { *shared_w.index_unchecked((w1_base + cv) as usize) };
                let w2 = unsafe { *shared_w.index_unchecked((w2_base + cv) as usize) };
                let w3 = unsafe { *shared_w.index_unchecked((w3_base + cv) as usize) };

                acc0 += dot_f16x8(in0, in1, in2, in3, w0);
                acc1 += dot_f16x8(in0, in1, in2, in3, w1);
                acc2 += dot_f16x8(in0, in1, in2, in3, w2);
                acc3 += dot_f16x8(in0, in1, in2, in3, w3);
            }
        }

        k_base_v4 += LAST_K_CHUNK_V4 as u32;
        if k_base_v4 < features_v4 {
            workgroup_memory_barrier_with_group_sync();
        }
    }

    let red_base = (px * 16 + sub * 4) as usize;
    unsafe {
        *shared_red.index_unchecked_mut(red_base) = acc0;
        *shared_red.index_unchecked_mut(red_base + 1) = acc1;
        *shared_red.index_unchecked_mut(red_base + 2) = acc2;
        *shared_red.index_unchecked_mut(red_base + 3) = acc3;
    }

    workgroup_memory_barrier_with_group_sync();

    let cx = wg_id.x * (LAST_TILE as u32) + local_x;
    let cy = wg_id.y * (LAST_TILE as u32) + local_y;
    if cx < push.core_width && cy < push.core_height {
        let oc = sub;
        let px_base = (px * 16 + oc) as usize;
        let total = unsafe { *bias.index_unchecked(oc as usize) as f32 }
            + unsafe { *shared_red.index_unchecked(px_base) }
            + unsafe { *shared_red.index_unchecked(px_base + 4) }
            + unsafe { *shared_red.index_unchecked(px_base + 8) }
            + unsafe { *shared_red.index_unchecked(px_base + 12) };

        write_doubled(
            output,
            push.output_width,
            push.core_x + cx,
            push.core_y + cy,
            oc,
            total,
            push.peak,
            push.rounded,
        );
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn artcnn_shuffle(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &ShufflePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] scratch: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    let position = gid.y * push.row_stride + gid.x;
    if position >= push.core_samples * 4 {
        return;
    }

    let sample = position / 4;
    let channel = position % 4;
    let plane_column = push.core_x + sample % push.core_width;
    let plane_row = push.core_y + sample / push.core_width;
    let column = plane_column - push.region_x;
    let row = plane_row - push.region_y;
    let source = (row * push.region_width + column) * push.channels + channel;
    let value = unsafe { *scratch.index_unchecked(source as usize) };

    write_doubled(
        output,
        push.output_width,
        plane_column,
        plane_row,
        channel,
        value,
        push.peak,
        push.rounded,
    );
}
