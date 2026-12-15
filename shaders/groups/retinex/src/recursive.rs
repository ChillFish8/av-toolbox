use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct RecursivePush {
    pub width: u32,
    pub height: u32,
    pub row_stride: u32,
    pub real_gain: f32,
    pub pair_gain: f32,
    pub pair_b: f32,
    pub edge_00: f32,
    pub edge_01: f32,
    pub edge_02: f32,
    pub edge_10: f32,
    pub edge_11: f32,
    pub edge_12: f32,
    pub edge_20: f32,
    pub edge_21: f32,
    pub edge_22: f32,
}

#[inline(always)]
fn edge_offset(
    weight_first: f32,
    weight_last: f32,
    weight_difference: f32,
    deviation_first: f32,
    deviation_last: f32,
    deviation_difference: f32,
) -> f32 {
    weight_first * deviation_first + weight_last * deviation_last + weight_difference * deviation_difference
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn recursive_rows(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &RecursivePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    let row = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if row >= push.height {
        return;
    }

    let width = push.width;
    let base = row * width;
    let start = unsafe { *input.index_unchecked(base as usize) };
    let edge = unsafe { *input.index_unchecked((base + width - 1) as usize) };

    let mut forward_first = start;
    for column in 0..width {
        let index = (base + column) as usize;
        let value = unsafe { *input.index_unchecked(index) };
        forward_first += push.real_gain * (value - forward_first);
        unsafe {
            *output.index_unchecked_mut(index) = forward_first;
        }
    }

    let mut forward_last = start;
    let mut forward_difference = 0.0f32;
    for column in 0..width {
        let index = (base + column) as usize;
        let value = unsafe { *output.index_unchecked(index) };
        let step = push.pair_gain * (value - forward_last) - push.pair_b * forward_difference;

        forward_last += step;
        forward_difference = step;
        unsafe {
            *output.index_unchecked_mut(index) = forward_last;
        }
    }

    let deviation_first = forward_first - edge;
    let deviation_last = forward_last - edge;
    let offset_first = edge_offset(
        push.edge_00,
        push.edge_01,
        push.edge_02,
        deviation_first,
        deviation_last,
        forward_difference,
    );
    let offset_last = edge_offset(
        push.edge_10,
        push.edge_11,
        push.edge_12,
        deviation_first,
        deviation_last,
        forward_difference,
    );
    let seed_difference = edge_offset(
        push.edge_20,
        push.edge_21,
        push.edge_22,
        deviation_first,
        deviation_last,
        forward_difference,
    );

    let mut backward_first = edge + offset_first;
    for step in 0..width {
        let column = width - 1 - step;
        let index = (base + column) as usize;
        let value = unsafe { *output.index_unchecked(index) };

        backward_first += push.real_gain * (value - backward_first);
        unsafe {
            *output.index_unchecked_mut(index) = backward_first;
        }
    }

    let mut backward_last = edge + offset_last;
    let mut backward_difference = seed_difference;
    for step in 0..width {
        let column = width - 1 - step;
        let index = (base + column) as usize;
        let value = unsafe { *output.index_unchecked(index) };
        let update = push.pair_gain * (value - backward_last) - push.pair_b * backward_difference;

        backward_last += update;
        backward_difference = update;
        unsafe {
            *output.index_unchecked_mut(index) = backward_last;
        }
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn recursive_columns(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &RecursivePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] output: &mut [f32],
) {
    let column = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if column >= push.width {
        return;
    }

    let width = push.width;
    let height = push.height;
    let start = unsafe { *output.index_unchecked(column as usize) };
    let edge = unsafe { *output.index_unchecked(((height - 1) * width + column) as usize) };

    let mut forward_first = start;
    for row in 0..height {
        let index = (row * width + column) as usize;
        let value = unsafe { *output.index_unchecked(index) };

        forward_first += push.real_gain * (value - forward_first);
        unsafe {
            *output.index_unchecked_mut(index) = forward_first;
        }
    }

    let mut forward_last = start;
    let mut forward_difference = 0.0f32;
    for row in 0..height {
        let index = (row * width + column) as usize;
        let value = unsafe { *output.index_unchecked(index) };
        let step = push.pair_gain * (value - forward_last) - push.pair_b * forward_difference;

        forward_last += step;
        forward_difference = step;
        unsafe {
            *output.index_unchecked_mut(index) = forward_last;
        }
    }

    let deviation_first = forward_first - edge;
    let deviation_last = forward_last - edge;
    let offset_first = edge_offset(
        push.edge_00,
        push.edge_01,
        push.edge_02,
        deviation_first,
        deviation_last,
        forward_difference,
    );
    let offset_last = edge_offset(
        push.edge_10,
        push.edge_11,
        push.edge_12,
        deviation_first,
        deviation_last,
        forward_difference,
    );
    let seed_difference = edge_offset(
        push.edge_20,
        push.edge_21,
        push.edge_22,
        deviation_first,
        deviation_last,
        forward_difference,
    );

    let mut backward_first = edge + offset_first;
    for step in 0..height {
        let row = height - 1 - step;
        let index = (row * width + column) as usize;
        let value = unsafe { *output.index_unchecked(index) };

        backward_first += push.real_gain * (value - backward_first);
        unsafe {
            *output.index_unchecked_mut(index) = backward_first;
        }
    }

    let mut backward_last = edge + offset_last;
    let mut backward_difference = seed_difference;
    for step in 0..height {
        let row = height - 1 - step;
        let index = (row * width + column) as usize;
        let value = unsafe { *output.index_unchecked(index) };
        let update = push.pair_gain * (value - backward_last) - push.pair_b * backward_difference;

        backward_last += update;
        backward_difference = update;
        unsafe {
            *output.index_unchecked_mut(index) = backward_last;
        }
    }
}
