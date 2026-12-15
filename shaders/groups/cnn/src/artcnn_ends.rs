use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::Sample;
use crate::taps::add_taps;

#[derive(Clone, Copy)]
#[repr(C)]
pub struct FirstLayerPush {
    pub plane_width: u32,
    pub region_x: u32,
    pub region_y: u32,
    pub region_width: u32,
    pub region_height: u32,
    pub features: u32,
    pub count: u32,
    pub row_stride: u32,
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
    pub core_samples: u32,
    pub features: u32,
    pub rounded: u32,
    pub row_stride: u32,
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
fn first_layer_impl<S: Sample>(
    gid: UVec3,
    push: &FirstLayerPush,
    input: &[f32],
    weights: &[S],
    bias: &[S],
    output: &mut [S],
) {
    let position = gid.y * push.row_stride + gid.x;
    if position >= push.count {
        return;
    }

    let channel = position % push.features;
    let sample = position / push.features;
    let column = (sample % push.region_width) as i32;
    let row = (sample / push.region_width) as i32;
    let width = push.region_width as i32;
    let height = push.region_height as i32;
    let mut sum = unsafe { bias.index_unchecked(channel as usize).to_f32() };

    for tap in 0..9u32 {
        let source_column = column + (tap % 3) as i32 - 1;
        let source_row = row + (tap / 3) as i32 - 1;
        let inside = source_column >= 0 && source_row >= 0 && source_column < width && source_row < height;

        if inside {
            let plane_column = push.region_x + source_column as u32;
            let plane_row = push.region_y + source_row as u32;
            let value =
                unsafe { *input.index_unchecked((plane_row * push.plane_width + plane_column) as usize) }
                    / push.peak;
            let weight = unsafe { weights.index_unchecked((channel * 9 + tap) as usize).to_f32() };
            sum += weight * value;
        }
    }

    unsafe {
        *output.index_unchecked_mut(position as usize) = S::from_f32(sum);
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
    let position = gid.y * push.row_stride + gid.x;
    if position >= push.core_samples * 4 {
        return;
    }

    let sample = position / 4;
    let channel = position % 4;
    let plane_column = push.core_x + sample % push.core_width;
    let plane_row = push.core_y + sample / push.core_width;
    let column = (plane_column - push.region_x) as i32;
    let row = (plane_row - push.region_y) as i32;
    let bias_value = unsafe { bias.index_unchecked(channel as usize).to_f32() };
    let sum = add_taps(
        bias_value,
        input,
        weights,
        column,
        row,
        push.region_width,
        push.region_height,
        channel,
        push.features,
    );

    write_doubled(
        output,
        push.output_width,
        plane_column,
        plane_row,
        channel,
        sum,
        push.peak,
        push.rounded,
    );
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn artcnn_first_layer_f32(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &FirstLayerPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] bias: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
) {
    first_layer_impl(gid, push, input, weights, bias, output);
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn artcnn_first_layer_f16(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &FirstLayerPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] bias: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f16],
) {
    first_layer_impl(gid, push, input, weights, bias, output);
}

#[spirv(compute(threads(256, 1, 1)))]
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

#[spirv(compute(threads(256, 1, 1)))]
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
