use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct BilateralPush {
    pub width: u32,
    pub height: u32,
    pub count: u32,
    pub step: u32,
    pub sigma_s: f32,
    pub sigma_r: f32,
    pub cutoff: f32,
    pub peak: f32,
}

#[inline(always)]
fn clamp_coord(index: i32, limit: u32) -> u32 {
    if index >= 0 && (index as u32) < limit {
        index as u32
    } else if index < 0 {
        0
    } else {
        limit - 1
    }
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn bilateral(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] reference: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
    #[spirv(push_constant)] push: &BilateralPush,
    #[spirv(spec_constant(id = 0, default = 0))] self_guided: u32,
) {
    if gid.x >= push.width || gid.y >= push.height {
        return;
    }

    let x = gid.x as i32;
    let y = gid.y as i32;
    let centre_index = (gid.y * push.width + gid.x) as usize;
    let centre_input = unsafe { *input.index_unchecked(centre_index) };
    let centre_reference = if self_guided != 0 {
        centre_input
    } else {
        unsafe { *reference.index_unchecked(centre_index) }
    };

    let mut weight_sum = 1.0f32;
    let mut value_sum = centre_input;
    let inv_2sigma_s2 = -0.5 / (push.sigma_s * push.sigma_s);
    let range_scale = push.sigma_r * push.peak;
    let inv_2sigma_r2 = -0.5 / (range_scale * range_scale);

    for row_index in 0..push.count {
        let offset_y = 1i32 + (row_index * push.step) as i32;

        for column_index in 0..push.count {
            let offset_x = 1i32 + (column_index * push.step) as i32;

            let squared_offset = (offset_x * offset_x + offset_y * offset_y) as f32;
            let spatial = (squared_offset * inv_2sigma_s2).exp();

            for quadrant in 0..4u32 {
                let sign_x = (quadrant & 1) as i32 * 2 - 1;
                let sign_y = (quadrant >> 1) as i32 * 2 - 1;
                let sample_x = clamp_coord(x + sign_x * offset_x, push.width);
                let sample_y = clamp_coord(y + sign_y * offset_y, push.height);

                let sample_index = (sample_y * push.width + sample_x) as usize;
                let sample_input = unsafe { *input.index_unchecked(sample_index) };
                let sample_reference = if self_guided != 0 {
                    sample_input
                } else {
                    unsafe { *reference.index_unchecked(sample_index) }
                };
                let distance = (sample_reference - centre_reference).abs();
                let limited = if distance < push.cutoff {
                    distance
                } else {
                    push.cutoff
                };
                let range = (limited * limited * inv_2sigma_r2).exp();
                let weight = spatial * range;

                weight_sum += weight;
                value_sum += weight * sample_input;
            }
        }
    }

    unsafe {
        *output.index_unchecked_mut(centre_index) = value_sum / weight_sum;
    }
}
