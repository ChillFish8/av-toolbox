use av_toolbox_shader_common::coords::linear_id_2d;
use av_toolbox_shader_common::packed::pack_u8x4;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct DogPush {
    pub samples: u32,
    pub row_stride: u32,
    pub tau: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ResolveParametersPush {
    pub fixed_eps: f32,
    pub fixed_phi: f32,
    pub automatic_eps: u32,
    pub automatic_phi: u32,
    pub samples: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct SoftThresholdPush {
    pub samples: u32,
    pub row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct StretchIntoMaskPush {
    pub samples: u32,
    pub row_stride: u32,
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn difference_of_gaussians(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &DogPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] near: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] far: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let near_value = unsafe { *near.index_unchecked(index as usize) };
    let far_value = unsafe { *far.index_unchecked(index as usize) };
    unsafe {
        *output.index_unchecked_mut(index as usize) = near_value - push.tau * far_value;
    }
}

#[spirv(compute(threads(1, 1, 1)))]
pub fn resolve_parameters(
    #[spirv(push_constant)] push: &ResolveParametersPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] found_eps: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] totals: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] parameters: &mut [f32],
) {
    let eps = if push.automatic_eps == 1 {
        unsafe { *found_eps.index_unchecked(0) }
    } else {
        push.fixed_eps
    };

    let phi = if push.automatic_phi == 1 {
        let sum = unsafe { *totals.index_unchecked(0) };
        let sum_squares = unsafe { *totals.index_unchecked(1) };
        let mean = sum / push.samples;
        let variance = (sum_squares / push.samples - mean * mean).max(0.0);
        4.0 / (variance.sqrt() + 0.000001)
    } else {
        push.fixed_phi
    };

    unsafe {
        *parameters.index_unchecked_mut(0) = eps;
        *parameters.index_unchecked_mut(1) = phi;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn soft_threshold(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &SoftThresholdPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] difference: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] parameters: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let eps = unsafe { *parameters.index_unchecked(0) };
    let phi = unsafe { *parameters.index_unchecked(1) };
    let value = unsafe { *difference.index_unchecked(index as usize) };

    let mut edge = 1.0f32;
    if value < eps {
        edge = 1.0 + (phi * (value - eps)).tanh();
    }

    unsafe {
        *output.index_unchecked_mut(index as usize) = edge.clamp(0.0, 1.0);
    }
}

#[inline(always)]
fn stretch_lane(edges: &[f32], index: u32, samples: u32, low: f32, high: f32) -> u32 {
    if index >= samples {
        return 0;
    }

    let mut edge = unsafe { *edges.index_unchecked(index as usize) };
    if high > low {
        edge = (edge - low) / (high - low);
    }

    let rounded = ((1.0 - edge) * 255.0).round();
    rounded.clamp(0.0, 255.0) as u32
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn stretch_into_mask(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &StretchIntoMaskPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] edges: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] range: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [u32],
) {
    let word_index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    let base = word_index * 4;
    if base >= push.samples {
        return;
    }

    let low = unsafe { *range.index_unchecked(0) };
    let high = unsafe { *range.index_unchecked(1) };

    let lane0 = stretch_lane(edges, base, push.samples, low, high);
    let lane1 = stretch_lane(edges, base + 1, push.samples, low, high);
    let lane2 = stretch_lane(edges, base + 2, push.samples, low, high);
    let lane3 = stretch_lane(edges, base + 3, push.samples, low, high);
    let packed = pack_u8x4(lane0, lane1, lane2, lane3);

    unsafe {
        *output.index_unchecked_mut(word_index as usize) = packed;
    }
}
