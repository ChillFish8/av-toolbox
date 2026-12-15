#![no_std]

use av_toolbox_shader_common::coords::linear_id_2d;
use av_toolbox_shader_common::packed::{unpack_u8, unpack_u16};
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct DebandPush {
    pub samples: u32,
    pub row_stride: u32,
    pub width: u32,
    pub height: u32,
    pub iterations: u32,
    pub draws: u32,
    pub radius: f32,
    pub threshold: f32,
    pub grain: f32,
    pub neutral: f32,
    pub peak: f32,
    pub salt: u32,
}

#[inline(always)]
fn load_source(input: &[u32], index: u32, source: u32) -> f32 {
    if source == 0 {
        let word = unsafe { *input.index_unchecked((index >> 2) as usize) };
        unpack_u8(word, index & 3) as f32
    } else if source == 1 {
        let word = unsafe { *input.index_unchecked((index >> 1) as usize) };
        unpack_u16(word, index & 1) as f32
    } else {
        let bits = unsafe { *input.index_unchecked(index as usize) };
        f32::from_bits(bits)
    }
}

#[inline(always)]
fn nearest(
    input: &[u32],
    column: u32,
    row: u32,
    offset_x: f32,
    offset_y: f32,
    push: &DebandPush,
    source: u32,
) -> f32 {
    let x = (column as f32 + 0.5 + offset_x).floor();
    let y = (row as f32 + 0.5 + offset_y).floor();

    let last_column = (push.width - 1) as f32;
    let last_row = (push.height - 1) as f32;
    let clamped_x = (x.clamp(0.0, last_column) as u32).min(push.width - 1);
    let clamped_y = (y.clamp(0.0, last_row) as u32).min(push.height - 1);
    let index = clamped_y * push.width + clamped_x;

    load_source(input, index, source)
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn deband_plane(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &DebandPush,
    #[spirv(spec_constant(id = 0, default = 0))] source: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    let position = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let column = position % push.width;
    let row = position / push.width;

    let mut lane_x = column;
    let mut lane_y = row;
    let mut lane_z = push.salt;
    let mut result = load_source(input, position, source) / push.peak;

    for draw in 0..push.draws {
        lane_x = lane_x.wrapping_mul(1664525).wrapping_add(1013904223);
        lane_y = lane_y.wrapping_mul(1664525).wrapping_add(1013904223);
        lane_z = lane_z.wrapping_mul(1664525).wrapping_add(1013904223);
        lane_x = lane_x.wrapping_add(lane_y.wrapping_mul(lane_z));
        lane_y = lane_y.wrapping_add(lane_z.wrapping_mul(lane_x));
        lane_z = lane_z.wrapping_add(lane_x.wrapping_mul(lane_y));
        lane_x ^= lane_x >> 16;
        lane_y ^= lane_y >> 16;
        lane_z ^= lane_z >> 16;
        lane_x = lane_x.wrapping_add(lane_y.wrapping_mul(lane_z));
        lane_y = lane_y.wrapping_add(lane_z.wrapping_mul(lane_x));
        lane_z = lane_z.wrapping_add(lane_x.wrapping_mul(lane_y));

        let first = lane_x as f32 * 2.3283064e-10_f32;
        let second = lane_y as f32 * 2.3283064e-10_f32;

        if draw < push.iterations {
            let step = (draw + 1) as f32;
            let distance = first * step * push.radius;
            let angle = second * 6.2831855_f32;
            let offset_x = distance * angle.cos();
            let offset_y = distance * angle.sin();

            let total = nearest(input, column, row, offset_x, offset_y, push, source)
                + nearest(input, column, row, -offset_x, offset_y, push, source)
                + nearest(input, column, row, -offset_x, -offset_y, push, source)
                + nearest(input, column, row, offset_x, -offset_y, push, source);
            let average = total / (4.0 * push.peak);
            let bound = push.threshold / step;
            let distance_from_average = (result - average).abs();

            if distance_from_average <= bound {
                result = average;
            }
        } else {
            let distance_from_neutral = (result - push.neutral).abs();
            let strength = distance_from_neutral.min(push.grain);
            result += strength * (first - 0.5);
        }
    }

    unsafe {
        *output.index_unchecked_mut(position as usize) = result * push.peak;
    }
}
