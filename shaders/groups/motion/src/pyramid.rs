use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct DownscalePush {
    pub source_width: u32,
    pub source_height: u32,
    pub width: u32,
    pub samples: u32,
    pub row_stride: u32,
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn downscale(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &DownscalePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] source: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    let position = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let x = position % push.width;
    let y = position / push.width;

    let sx = x * 2;
    let sy = y * 2;
    let sx1 = if sx + 1 < push.source_width { sx + 1 } else { sx };
    let sy1 = if sy + 1 < push.source_height { sy + 1 } else { sy };

    let s00 = unsafe { *source.index_unchecked((sy * push.source_width + sx) as usize) };
    let s10 = unsafe { *source.index_unchecked((sy * push.source_width + sx1) as usize) };
    let s01 = unsafe { *source.index_unchecked((sy1 * push.source_width + sx) as usize) };
    let s11 = unsafe { *source.index_unchecked((sy1 * push.source_width + sx1) as usize) };

    let average = (s00 + s10 + s01 + s11) * 0.25;
    unsafe {
        *output.index_unchecked_mut(position as usize) = average;
    }
}
