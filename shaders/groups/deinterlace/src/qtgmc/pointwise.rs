use av_toolbox_shader_common::border::clamp_index;
use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct SearchClipPush {
    pub samples: u32,
    pub row_stride: u32,
    pub tolerance: f32,
    pub near: f32,
    pub far: f32,
    pub peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ResharpenPush {
    pub samples: u32,
    pub row_stride: u32,
    pub strength: f32,
    pub peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct VerticalMidpointPush {
    pub samples: u32,
    pub width: u32,
    pub height: u32,
    pub row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct SubtractPush {
    pub samples: u32,
    pub row_stride: u32,
    pub peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ClampBetweenPush {
    pub samples: u32,
    pub row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct MergePush {
    pub samples: u32,
    pub row_stride: u32,
    pub weight: f32,
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn search_clip(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &SearchClipPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] blur: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] repaired: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] bob: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
) {
    let position = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let index = position as usize;
    let centre = unsafe { *repaired.index_unchecked(index) };
    let bob_sample = unsafe { *bob.index_unchecked(index) };
    let limited = bob_sample.clamp(centre - push.tolerance, centre + push.tolerance);
    let tweaked = limited.clamp(0.0, push.peak);

    let smoothed = unsafe { *blur.index_unchecked(index) };
    let mut result = (smoothed * 51.0 + tweaked * 49.0) / 100.0;
    if smoothed + push.far < tweaked {
        result = smoothed + push.near;
    }
    if smoothed - push.far > tweaked {
        result = smoothed - push.near;
    }

    let clamped = result.clamp(0.0, push.peak);
    unsafe {
        *output.index_unchecked_mut(index) = clamped;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn resharpen(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ResharpenPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] blurred: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
) {
    let position = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let index = position as usize;
    let sample = unsafe { *input.index_unchecked(index) };
    let blur_sample = unsafe { *blurred.index_unchecked(index) };
    let sharpened = sample + (sample - blur_sample) * push.strength;
    let clamped = sharpened.clamp(0.0, push.peak);

    unsafe {
        *output.index_unchecked_mut(index) = clamped;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn vertical_midpoint(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &VerticalMidpointPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    let position = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let column = position % push.width;
    let row = (position / push.width) as i32;
    let above = clamp_index(row - 1, push.height);
    let below = clamp_index(row + 1, push.height);

    let index = position as usize;
    let top = unsafe { *input.index_unchecked((above * push.width + column) as usize) };
    let centre = unsafe { *input.index_unchecked(index) };
    let bottom = unsafe { *input.index_unchecked((below * push.width + column) as usize) };

    let largest = centre.max(top.max(bottom));
    let smallest = centre.min(top.min(bottom));
    let midpoint = ((largest + smallest) * 0.5 + 0.5).floor();

    unsafe {
        *output.index_unchecked_mut(index) = midpoint;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn subtract(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &SubtractPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] blurred: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
) {
    let position = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let index = position as usize;
    let difference = unsafe { *input.index_unchecked(index) } - unsafe { *blurred.index_unchecked(index) };
    let clamped = difference.clamp(0.0, push.peak);

    unsafe {
        *output.index_unchecked_mut(index) = clamped;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn clamp_between(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ClampBetweenPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] upper: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] lower: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
) {
    let position = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let index = position as usize;
    let sample = unsafe { *input.index_unchecked(index) };
    let capped = sample.min(unsafe { *upper.index_unchecked(index) });
    let result = capped.max(unsafe { *lower.index_unchecked(index) });

    unsafe {
        *output.index_unchecked_mut(index) = result;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn merge(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &MergePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] first: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] second: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
) {
    let position = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let index = position as usize;
    let a = unsafe { *first.index_unchecked(index) };
    let b = unsafe { *second.index_unchecked(index) };
    let blended = a * (1.0 - push.weight) + b * push.weight;

    unsafe {
        *output.index_unchecked_mut(index) = blended;
    }
}
