use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::Sample;

#[derive(Clone, Copy)]
#[repr(C)]
pub struct HeadPush {
    pub plane_width: u32,
    pub plane_height: u32,
    pub region_x: u32,
    pub region_y: u32,
    pub region_width: u32,
    pub region_height: u32,
    pub left: u32,
    pub top: u32,
    pub image_channels: u32,
    pub features: u32,
    pub count: u32,
    pub row_stride: u32,
    pub peak: f32,
    pub strength: f32,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct GatherScatterPush {
    pub width: u32,
    pub channels: u32,
    pub count: u32,
    pub row_stride: u32,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct WriteOutPush {
    pub plane_width: u32,
    pub plane_height: u32,
    pub region_x: u32,
    pub region_y: u32,
    pub region_width: u32,
    pub left: u32,
    pub top: u32,
    pub core_x: u32,
    pub core_y: u32,
    pub core_width: u32,
    pub core_samples: u32,
    pub channels: u32,
    pub scratch_channels: u32,
    pub row_stride: u32,
    pub peak: f32,
}

#[inline(always)]
fn mirror_repeat(index: i32, length: i32) -> u32 {
    let period = 2 * length;
    let mut folded = index;
    if folded < 0 {
        folded = -folded - 1;
    }

    folded %= period;
    if folded >= length {
        folded = period - 1 - folded;
    }

    folded as u32
}

#[inline(always)]
fn plane_sample(first: &[f32], second: &[f32], third: &[f32], channel: u32, index: usize) -> f32 {
    if channel == 0 {
        unsafe { *first.index_unchecked(index) }
    } else if channel == 1 {
        unsafe { *second.index_unchecked(index) }
    } else {
        unsafe { *third.index_unchecked(index) }
    }
}

#[inline(always)]
fn head_impl<S: Sample>(
    gid: UVec3,
    push: &HeadPush,
    first: &[f32],
    second: &[f32],
    third: &[f32],
    weights: &[S],
    output: &mut [S],
) {
    let position = gid.y * push.row_stride + gid.x;
    if position >= push.count {
        return;
    }

    let feature = position % push.features;
    let sample = position / push.features;
    let column = (sample % push.region_width) as i32;
    let row = (sample / push.region_width) as i32;
    let in_channels = push.image_channels + 1;
    let width = push.region_width as i32;
    let height = push.region_height as i32;
    let mut sum = 0.0f32;

    for tap in 0..9u32 {
        let source_column = column + (tap % 3) as i32 - 1;
        let source_row = row + (tap / 3) as i32 - 1;
        let inside = source_column >= 0 && source_row >= 0 && source_column < width && source_row < height;

        if inside {
            let padded_column = push.region_x as i32 + source_column - push.left as i32;
            let padded_row = push.region_y as i32 + source_row - push.top as i32;
            let plane_column = mirror_repeat(padded_column, push.plane_width as i32);
            let plane_row = mirror_repeat(padded_row, push.plane_height as i32);
            let index = (plane_row * push.plane_width + plane_column) as usize;
            let tap_start = (feature * 9 + tap) * in_channels;

            for channel in 0..push.image_channels {
                let sample_value = plane_sample(first, second, third, channel, index);
                let weight = unsafe { weights.index_unchecked((tap_start + channel) as usize).to_f32() };
                sum += weight * (sample_value / push.peak);
            }

            let strength_weight = unsafe {
                weights
                    .index_unchecked((tap_start + push.image_channels) as usize)
                    .to_f32()
            };
            sum += strength_weight * push.strength;
        }
    }

    unsafe {
        *output.index_unchecked_mut(position as usize) = S::from_f32(sum);
    }
}

#[inline(always)]
fn gather_impl<S: Sample>(gid: UVec3, push: &GatherScatterPush, input: &[S], output: &mut [S]) {
    let position = gid.y * push.row_stride + gid.x;
    if position >= push.count {
        return;
    }

    let gathered = 4 * push.channels;
    let gathered_channel = position % gathered;
    let sample = position / gathered;
    let half_width = push.width / 2;
    let tap = gathered_channel / push.channels;
    let channel = gathered_channel % push.channels;
    let tap_row = tap / 2;
    let tap_column = tap % 2;
    let source_row = (sample / half_width) * 2 + tap_row;
    let source_column = (sample % half_width) * 2 + tap_column;
    let source = (source_row * push.width + source_column) * push.channels + channel;

    unsafe {
        *output.index_unchecked_mut(position as usize) = *input.index_unchecked(source as usize);
    }
}

#[inline(always)]
fn scatter_impl<S: Sample>(gid: UVec3, push: &GatherScatterPush, input: &[S], output: &mut [S]) {
    let position = gid.y * push.row_stride + gid.x;
    if position >= push.count {
        return;
    }

    let channel = position % push.channels;
    let sample = position / push.channels;
    let doubled_width = push.width * 2;
    let out_column = sample % doubled_width;
    let out_row = sample / doubled_width;
    let tap_row = out_row % 2;
    let tap_column = out_column % 2;
    let source_sample = (out_row / 2) * push.width + out_column / 2;
    let tap = tap_row * 2 + tap_column;
    let source = source_sample * 4 * push.channels + tap * push.channels + channel;

    unsafe {
        *output.index_unchecked_mut(position as usize) = *input.index_unchecked(source as usize);
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn dpir_head_f32(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &HeadPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] first: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] second: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] third: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] output: &mut [f32],
) {
    head_impl(gid, push, first, second, third, weights, output);
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn dpir_head_f16(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &HeadPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] first: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] second: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] third: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] weights: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] output: &mut [f16],
) {
    head_impl(gid, push, first, second, third, weights, output);
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn dpir_gather_f32(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &GatherScatterPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    gather_impl(gid, push, input, output);
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn dpir_gather_f16(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &GatherScatterPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f16],
) {
    gather_impl(gid, push, input, output);
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn dpir_scatter_f32(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &GatherScatterPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    scatter_impl(gid, push, input, output);
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn dpir_scatter_f16(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &GatherScatterPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f16],
) {
    scatter_impl(gid, push, input, output);
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn dpir_write_out(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &WriteOutPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] scratch: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] first: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] second: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] third: &mut [f32],
) {
    let position = gid.y * push.row_stride + gid.x;
    if position >= push.core_samples * push.channels {
        return;
    }

    let channel = position % push.channels;
    let sample = position / push.channels;
    let padded_column = push.core_x + sample % push.core_width;
    let padded_row = push.core_y + sample / push.core_width;
    let plane_column = padded_column as i32 - push.left as i32;
    let plane_row = padded_row as i32 - push.top as i32;
    let inside = plane_column >= 0
        && plane_row >= 0
        && plane_column < push.plane_width as i32
        && plane_row < push.plane_height as i32;

    if inside {
        let local = (padded_row - push.region_y) * push.region_width + padded_column - push.region_x;
        let value = unsafe { *scratch.index_unchecked((local * push.scratch_channels + channel) as usize) };
        let scaled = value.clamp(0.0, 1.0) * push.peak;
        let index = (plane_row as u32 * push.plane_width + plane_column as u32) as usize;

        if channel == 0 {
            unsafe {
                *first.index_unchecked_mut(index) = scaled;
            }
        } else if channel == 1 {
            unsafe {
                *second.index_unchecked_mut(index) = scaled;
            }
        } else {
            unsafe {
                *third.index_unchecked_mut(index) = scaled;
            }
        }
    }
}
