use av_toolbox_shader_common::border::mirror_index;
use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct EdgesPush {
    pub samples: u32,
    pub row_stride: u32,
    pub width: u32,
    pub height: u32,
    pub multi: f32,
    pub low: f32,
    pub high: f32,
    pub peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct BinarizePush {
    pub samples: u32,
    pub row_stride: u32,
    pub threshold: f32,
    pub peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct AddCappedPush {
    pub samples: u32,
    pub row_stride: u32,
    pub peak: f32,
}

#[inline(always)]
fn tap(input: &[f32], width: u32, height: u32, column: i32, row: i32) -> f32 {
    let x = mirror_index(column, width);
    let y = mirror_index(row, height);
    let index = (y * width + x) as usize;
    unsafe { *input.index_unchecked(index) }
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "8-neighbour ring lookup helper")]
fn ring_value(
    top_left: f32,
    top: f32,
    top_right: f32,
    right: f32,
    bottom_right: f32,
    bottom: f32,
    bottom_left: f32,
    left: f32,
    slot: u32,
) -> f32 {
    if slot == 0 {
        top_left
    } else if slot == 1 {
        top
    } else if slot == 2 {
        top_right
    } else if slot == 3 {
        right
    } else if slot == 4 {
        bottom_right
    } else if slot == 5 {
        bottom
    } else if slot == 6 {
        bottom_left
    } else {
        left
    }
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "8-neighbour Kirsch operator")]
fn kirsch_magnitude(
    top_left: f32,
    top: f32,
    top_right: f32,
    right: f32,
    bottom_right: f32,
    bottom: f32,
    bottom_left: f32,
    left: f32,
) -> f32 {
    let ring_total = top_left + top + top_right + right + bottom_right + bottom + bottom_left + left;
    let mut strongest = 0.0f32;

    let mut start = 0u32;
    while start < 8 {
        let second_slot = (start + 1) & 7;
        let third_slot = (start + 2) & 7;
        let first = ring_value(
            top_left,
            top,
            top_right,
            right,
            bottom_right,
            bottom,
            bottom_left,
            left,
            start,
        );
        let second = ring_value(
            top_left,
            top,
            top_right,
            right,
            bottom_right,
            bottom,
            bottom_left,
            left,
            second_slot,
        );
        let third = ring_value(
            top_left,
            top,
            top_right,
            right,
            bottom_right,
            bottom,
            bottom_left,
            left,
            third_slot,
        );
        let run = first + second + third;
        let value = 8.0 * run - 3.0 * ring_total;
        strongest = strongest.max(value.abs());
        start += 1;
    }

    strongest
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn edges_kernel(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &EdgesPush,
    #[spirv(spec_constant(id = 0, default = 0))] operator: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let x = (index % push.width) as i32;
    let y = (index / push.width) as i32;

    let top_left = tap(input, push.width, push.height, x - 1, y - 1);
    let top = tap(input, push.width, push.height, x, y - 1);
    let top_right = tap(input, push.width, push.height, x + 1, y - 1);
    let left = tap(input, push.width, push.height, x - 1, y);
    let right = tap(input, push.width, push.height, x + 1, y);
    let bottom_left = tap(input, push.width, push.height, x - 1, y + 1);
    let bottom = tap(input, push.width, push.height, x, y + 1);
    let bottom_right = tap(input, push.width, push.height, x + 1, y + 1);

    let magnitude = if operator == 0 {
        let gx = top_left + left + bottom_left - top_right - right - bottom_right;
        let gy = top_left + top + top_right - bottom_left - bottom - bottom_right;
        (gx * gx + gy * gy).sqrt()
    } else if operator == 1 {
        let gx = top_left + 2.0 * left + bottom_left - top_right - 2.0 * right - bottom_right;
        let gy = top_left + 2.0 * top + top_right - bottom_left - 2.0 * bottom - bottom_right;
        (gx * gx + gy * gy).sqrt()
    } else {
        kirsch_magnitude(
            top_left,
            top,
            top_right,
            right,
            bottom_right,
            bottom,
            bottom_left,
            left,
        )
    };

    let scaled = magnitude * push.multi;
    let limited = if scaled < push.low {
        0.0
    } else if scaled > push.high {
        push.peak
    } else {
        scaled
    };

    let clamped = limited.clamp(0.0, push.peak);
    unsafe {
        *output.index_unchecked_mut(index as usize) = clamped;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn binarize_kernel(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &BinarizePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let value = unsafe { *input.index_unchecked(index as usize) };
    let binarized = if value < push.threshold { 0.0 } else { push.peak };
    unsafe {
        *output.index_unchecked_mut(index as usize) = binarized;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn add_capped_kernel(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &AddCappedPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] first: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] second: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let left = unsafe { *first.index_unchecked(index as usize) };
    let right = unsafe { *second.index_unchecked(index as usize) };
    let combined = (left + right).min(push.peak);
    unsafe {
        *output.index_unchecked_mut(index as usize) = combined;
    }
}
