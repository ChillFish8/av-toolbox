use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct TemporalLimitsPush {
    pub samples: u32,
    pub row_stride: u32,
}

#[spirv(compute(threads(256, 1, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "temporal_limits binds centre, 2 neighbours, upper, and lower"
)]
pub fn temporal_limits(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(spec_constant(id = 0, default = 0))] count: u32,
    #[spirv(push_constant)] push: &TemporalLimitsPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] centre: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] neighbour0: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] neighbour1: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] upper: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] lower: &mut [f32],
) {
    let position = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let index = position as usize;
    let mut largest = unsafe { *centre.index_unchecked(index) };
    let mut smallest = largest;

    if count >= 1 {
        let sample = unsafe { *neighbour0.index_unchecked(index) };
        largest = largest.max(sample);
        smallest = smallest.min(sample);
    }

    if count >= 2 {
        let sample = unsafe { *neighbour1.index_unchecked(index) };
        largest = largest.max(sample);
        smallest = smallest.min(sample);
    }

    unsafe {
        *upper.index_unchecked_mut(index) = largest;
        *lower.index_unchecked_mut(index) = smallest;
    }
}
