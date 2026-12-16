use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::Sample;

const FIRST_TILE: usize = 16;
const FIRST_HALO: usize = FIRST_TILE + 2;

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
    shared_in: &mut [f32; FIRST_HALO * FIRST_HALO],
) {
    let tile_col_base = (wg_id.x * (FIRST_TILE as u32)) as i32;
    let tile_row_base = (wg_id.y * (FIRST_TILE as u32)) as i32;
    let tid = lid.y * (FIRST_TILE as u32) + lid.x;

    let mut load_idx = tid;
    while load_idx < (FIRST_HALO * FIRST_HALO) as u32 {
        let local_row = (load_idx / (FIRST_HALO as u32)) as i32;
        let local_col = (load_idx % (FIRST_HALO as u32)) as i32;
        let src_row = tile_row_base + local_row - 1;
        let src_col = tile_col_base + local_col - 1;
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
        shared_in[load_idx as usize] = value;
        load_idx += 256;
    }

    workgroup_memory_barrier_with_group_sync();

    let column = wg_id.x * (FIRST_TILE as u32) + lid.x;
    let row = wg_id.y * (FIRST_TILE as u32) + lid.y;
    if column >= push.region_width || row >= push.region_height {
        return;
    }

    let base_row = lid.y as usize;
    let base_col = lid.x as usize;
    let tap0 = shared_in[base_row * FIRST_HALO + base_col];
    let tap1 = shared_in[base_row * FIRST_HALO + base_col + 1];
    let tap2 = shared_in[base_row * FIRST_HALO + base_col + 2];
    let tap3 = shared_in[(base_row + 1) * FIRST_HALO + base_col];
    let tap4 = shared_in[(base_row + 1) * FIRST_HALO + base_col + 1];
    let tap5 = shared_in[(base_row + 1) * FIRST_HALO + base_col + 2];
    let tap6 = shared_in[(base_row + 2) * FIRST_HALO + base_col];
    let tap7 = shared_in[(base_row + 2) * FIRST_HALO + base_col + 1];
    let tap8 = shared_in[(base_row + 2) * FIRST_HALO + base_col + 2];

    let out_base = (row * push.region_width + column) * push.features;
    for channel in 0..push.features {
        let w_base = (channel * 9) as usize;
        let mut sum = unsafe { bias.index_unchecked(channel as usize).to_f32() };
        sum += unsafe { weights.index_unchecked(w_base).to_f32() } * tap0;
        sum += unsafe { weights.index_unchecked(w_base + 1).to_f32() } * tap1;
        sum += unsafe { weights.index_unchecked(w_base + 2).to_f32() } * tap2;
        sum += unsafe { weights.index_unchecked(w_base + 3).to_f32() } * tap3;
        sum += unsafe { weights.index_unchecked(w_base + 4).to_f32() } * tap4;
        sum += unsafe { weights.index_unchecked(w_base + 5).to_f32() } * tap5;
        sum += unsafe { weights.index_unchecked(w_base + 6).to_f32() } * tap6;
        sum += unsafe { weights.index_unchecked(w_base + 7).to_f32() } * tap7;
        sum += unsafe { weights.index_unchecked(w_base + 8).to_f32() } * tap8;

        unsafe {
            *output.index_unchecked_mut((out_base + channel) as usize) = S::from_f32(sum);
        }
    }
}

#[inline(always)]
fn last_layer_impl<S: Sample>(
    gid: UVec3,
    push: &LastLayerPush,
    input: &[S],
    weights: &[S],
    bias: &[S],
    output: &mut [f32],
) {
    let cx = gid.x;
    let cy = gid.y;
    if cx >= push.core_width || cy >= push.core_height {
        return;
    }

    let plane_column = push.core_x + cx;
    let plane_row = push.core_y + cy;
    let column = (plane_column - push.region_x) as i32;
    let row = (plane_row - push.region_y) as i32;
    let width = push.region_width as i32;
    let height = push.region_height as i32;
    let features = push.features;

    let mut acc0 = unsafe { bias.index_unchecked(0).to_f32() };
    let mut acc1 = unsafe { bias.index_unchecked(1).to_f32() };
    let mut acc2 = unsafe { bias.index_unchecked(2).to_f32() };
    let mut acc3 = unsafe { bias.index_unchecked(3).to_f32() };

    for tap in 0..9u32 {
        let source_column = column + (tap % 3) as i32 - 1;
        let source_row = row + (tap / 3) as i32 - 1;
        let inside = source_column >= 0 && source_row >= 0 && source_column < width && source_row < height;

        if inside {
            let source = (source_row as u32 * push.region_width + source_column as u32) * features;
            let w0_base = tap * features;
            let w1_base = (9 + tap) * features;
            let w2_base = (18 + tap) * features;
            let w3_base = (27 + tap) * features;

            for feature in 0..features {
                let value = unsafe { input.index_unchecked((source + feature) as usize).to_f32() };
                acc0 += unsafe { weights.index_unchecked((w0_base + feature) as usize).to_f32() } * value;
                acc1 += unsafe { weights.index_unchecked((w1_base + feature) as usize).to_f32() } * value;
                acc2 += unsafe { weights.index_unchecked((w2_base + feature) as usize).to_f32() } * value;
                acc3 += unsafe { weights.index_unchecked((w3_base + feature) as usize).to_f32() } * value;
            }
        }
    }

    write_doubled(
        output,
        push.output_width,
        plane_column,
        plane_row,
        0,
        acc0,
        push.peak,
        push.rounded,
    );
    write_doubled(
        output,
        push.output_width,
        plane_column,
        plane_row,
        1,
        acc1,
        push.peak,
        push.rounded,
    );
    write_doubled(
        output,
        push.output_width,
        plane_column,
        plane_row,
        2,
        acc2,
        push.peak,
        push.rounded,
    );
    write_doubled(
        output,
        push.output_width,
        plane_column,
        plane_row,
        3,
        acc3,
        push.peak,
        push.rounded,
    );
}

#[spirv(compute(threads(16, 16, 1)))]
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
    #[spirv(workgroup)] shared_in: &mut [f32; FIRST_HALO * FIRST_HALO],
) {
    first_layer_impl(lid, wg_id, push, input, weights, bias, output, shared_in);
}

#[spirv(compute(threads(16, 16, 1)))]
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
    #[spirv(workgroup)] shared_in: &mut [f32; FIRST_HALO * FIRST_HALO],
) {
    first_layer_impl(lid, wg_id, push, input, weights, bias, output, shared_in);
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn artcnn_last_layer_f32(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &LastLayerPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] bias: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
) {
    last_layer_impl(gid, push, input, weights, bias, output);
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn artcnn_last_layer_f16(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &LastLayerPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] bias: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
) {
    last_layer_impl(gid, push, input, weights, bias, output);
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
