use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ContrastPush {
    pub samples: u32,
    pub row_stride: u32,
    pub level: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct RampPush {
    pub samples: u32,
    pub row_stride: u32,
    pub low: f32,
    pub range: f32,
    pub peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ScalePush {
    pub samples: u32,
    pub row_stride: u32,
    pub factor: f32,
    pub peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct OutsidePush {
    pub samples: u32,
    pub row_stride: u32,
    pub excl: u32,
    pub edgeproc: f32,
    pub peak: f32,
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn contrasharpen(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ContrastPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] dehaloed: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] blurred: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] repaired: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] clip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let slot = index as usize;
    let smoothed = unsafe { *dehaloed.index_unchecked(slot) };
    let blurred_value = unsafe { *blurred.index_unchecked(slot) };
    let repaired_value = unsafe { *repaired.index_unchecked(slot) };
    let clip_value = unsafe { *clip.index_unchecked(slot) };

    let detail = (blurred_value - repaired_value) * 2.49 * push.level;
    let removed = clip_value - smoothed;
    let restored = if detail * removed < 0.0 {
        0.0
    } else if detail.abs() < removed.abs() {
        detail
    } else {
        removed
    };

    unsafe {
        *output.index_unchecked_mut(slot) = smoothed + restored;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn ramp(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &RampPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let slot = index as usize;
    let value = unsafe { *input.index_unchecked(slot) };
    let stretched = (value - push.low) / push.range * 255.0;
    let clamped = stretched.clamp(0.0, push.peak);

    unsafe {
        *output.index_unchecked_mut(slot) = clamped;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn scale_values(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ScalePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let slot = index as usize;
    let value = unsafe { *input.index_unchecked(slot) };
    let scaled = value * push.factor;
    let clamped = scaled.clamp(0.0, push.peak);

    unsafe {
        *output.index_unchecked_mut(slot) = clamped;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn outside_mask(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &OutsidePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] large: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] strong: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] shrink: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let slot = index as usize;
    let large_value = unsafe { *large.index_unchecked(slot) };
    let edge = unsafe { *strong.index_unchecked(slot) };
    let shrink_value = unsafe { *shrink.index_unchecked(slot) };

    let inside = if push.excl == 1 {
        edge.max(shrink_value)
    } else {
        edge
    };
    let doubled = (large_value - inside) * 2.0;
    let mut band = doubled.clamp(0.0, push.peak);
    if push.edgeproc > 0.0 {
        let widened = band + edge * push.edgeproc * 0.66;
        band = widened.clamp(0.0, push.peak);
    }

    unsafe {
        *output.index_unchecked_mut(slot) = band;
    }
}
