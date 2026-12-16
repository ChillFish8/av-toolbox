use av_toolbox_shader_common::border::clamp_index;
use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct BobPush {
    pub samples: u32,
    pub width: u32,
    pub field_height: u32,
    pub count: u32,
    pub parity: u32,
    pub row_stride: u32,
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn bob(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &BobPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] frame: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] starts: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] weights: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
) {
    let position = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let column = position % push.width;
    let row = position / push.width;
    let start = unsafe { *starts.index_unchecked(row as usize) };

    let mut total = 0.0f32;
    let mut step = 0u32;
    while step < push.count {
        let field_row = clamp_index(start + step as i32, push.field_height);
        let frame_row = field_row * 2 + push.parity;
        let sample = unsafe { *frame.index_unchecked((frame_row * push.width + column) as usize) };
        let weight = unsafe { *weights.index_unchecked((row * push.count + step) as usize) };
        total += sample * weight;
        step += 1;
    }

    unsafe {
        *output.index_unchecked_mut(position as usize) = total;
    }
}
