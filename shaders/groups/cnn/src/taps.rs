use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::Sample;

#[derive(Clone, Copy)]
#[repr(C)]
pub struct PaddedLastPush {
    pub region_width: u32,
    pub region_height: u32,
    pub in_channels: u32,
    pub out_channels: u32,
    pub scratch_channels: u32,
    pub count: u32,
    pub row_stride: u32,
}

/// Adds the 3x3 taps of output `channel` around `column` and `row` to `sum`, in f32.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a distinct input of the 3x3 tap sum"
)]
pub(crate) fn add_taps<S: Sample>(
    sum: f32,
    input: &[S],
    weights: &[S],
    column: i32,
    row: i32,
    region_width: u32,
    region_height: u32,
    channel: u32,
    features: u32,
) -> f32 {
    let mut total = sum;
    let width = region_width as i32;
    let height = region_height as i32;

    for tap in 0..9u32 {
        let source_column = column + (tap % 3) as i32 - 1;
        let source_row = row + (tap / 3) as i32 - 1;
        let inside = source_column >= 0 && source_row >= 0 && source_column < width && source_row < height;

        if inside {
            let source = (source_row as u32 * region_width + source_column as u32) * features;
            let tap_start = (channel * 9 + tap) * features;

            for feature in 0..features {
                let weight = unsafe { weights.index_unchecked((tap_start + feature) as usize).to_f32() };
                let value = unsafe { input.index_unchecked((source + feature) as usize).to_f32() };
                total += weight * value;
            }
        }
    }

    total
}

#[inline(always)]
fn padded_last_impl<S: Sample>(
    gid: UVec3,
    push: &PaddedLastPush,
    input: &[S],
    weights: &[S],
    bias: &[f32],
    scratch: &mut [f32],
) {
    let position = gid.y * push.row_stride + gid.x;
    if position >= push.count {
        return;
    }

    let channel = position % push.scratch_channels;
    let sample = position / push.scratch_channels;
    let column = (sample % push.region_width) as i32;
    let row = (sample / push.region_width) as i32;
    let mut sum = 0.0f32;

    if channel < push.out_channels {
        let bias_value = unsafe { *bias.index_unchecked(channel as usize) };
        sum = add_taps(
            bias_value,
            input,
            weights,
            column,
            row,
            push.region_width,
            push.region_height,
            channel,
            push.in_channels,
        );
    }

    unsafe {
        *scratch.index_unchecked_mut(position as usize) = sum;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn cnn_padded_last_f32(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &PaddedLastPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] bias: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] scratch: &mut [f32],
) {
    padded_last_impl(gid, push, input, weights, bias, scratch);
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn cnn_padded_last_f16(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &PaddedLastPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] bias: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] scratch: &mut [f32],
) {
    padded_last_impl(gid, push, input, weights, bias, scratch);
}
