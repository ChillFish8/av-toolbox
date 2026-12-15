use av_toolbox_shader_common::border::reflect_index;
use av_toolbox_shader_common::coords::linear_id_2d;
use av_toolbox_shader_common::packed::{pack_u8x4, pack_u16x2};
use spirv_std::arch::{IndexUnchecked, atomic_load, atomic_store, control_barrier};
use spirv_std::glam::UVec3;
use spirv_std::memory::{Scope, Semantics};
use spirv_std::spirv;

use crate::{load_u8, load_u16};

const REGION_VALUES: usize = 7;
const WAVEFRONT_UNITS: i32 = 256;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct H264PadPush {
    pub padded_samples: u32,
    pub row_stride: u32,
    pub input_width: u32,
    pub input_height: u32,
    pub offset: u32,
    pub padded_width: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct H264WavefrontPush {
    pub peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct H264CropPush {
    pub output_samples: u32,
    pub row_stride: u32,
    pub offset: u32,
    pub padded_width: u32,
    pub output_width: u32,
}

struct IntegerLimits {
    alpha: i32,
    beta: i32,
    c0: i32,
    c1: i32,
    peak: i32,
}

struct FloatLimits {
    alpha: f32,
    beta: f32,
    c0: f32,
    c1: f32,
}

#[inline(always)]
fn load_atomic(samples: &mut [u32], index: usize) -> u32 {
    unsafe {
        let slot = samples.index_unchecked_mut(index);
        atomic_load::<u32, { Scope::Device as u32 }, { Semantics::ACQUIRE.bits() }>(slot)
    }
}

#[inline(always)]
fn store_atomic(samples: &mut [u32], index: usize, word: u32) {
    unsafe {
        let slot = samples.index_unchecked_mut(index);
        atomic_store::<u32, { Scope::Device as u32 }, { Semantics::RELEASE.bits() }>(slot, word);
    }
}

#[inline(always)]
fn sync_storage() {
    control_barrier::<
        { Scope::Workgroup as u32 },
        { Scope::Device as u32 },
        { Semantics::ACQUIRE_RELEASE.bits() | Semantics::UNIFORM_MEMORY.bits() },
    >();
}

#[inline(always)]
fn filter_integer_line(samples: &mut [u32], first_after: u32, stride: u32, limits: &IntegerLimits) {
    let p0_index = (first_after - stride) as usize;
    let p1_index = (first_after - 2 * stride) as usize;
    let p2_index = (first_after - 3 * stride) as usize;
    let q0_index = first_after as usize;
    let q1_index = (first_after + stride) as usize;
    let q2_index = (first_after + 2 * stride) as usize;

    let p0 = load_atomic(samples, p0_index) as i32;
    let p1 = load_atomic(samples, p1_index) as i32;
    let p2 = load_atomic(samples, p2_index) as i32;
    let q0 = load_atomic(samples, q0_index) as i32;
    let q1 = load_atomic(samples, q1_index) as i32;
    let q2 = load_atomic(samples, q2_index) as i32;

    let edge_passes = (p0 - q0).abs() < limits.alpha;
    let sides_pass = (p1 - p0).abs() < limits.beta && (q1 - q0).abs() < limits.beta;
    if edge_passes && sides_pass {
        let p_flat = (p2 - p0).abs() < limits.beta;
        let q_flat = (q2 - q0).abs() < limits.beta;
        let mut limit = limits.c0;
        if p_flat {
            limit += limits.c1;
        }

        if q_flat {
            limit += limits.c1;
        }

        let average = (p0 + q0 + 1) >> 1;
        let raw_delta = (((q0 - p0) << 2) + p1 - q1 + 4) >> 3;
        let delta = raw_delta.clamp(-limit, limit);
        let new_p0 = (p0 + delta).clamp(0, limits.peak);
        let new_q0 = (q0 - delta).clamp(0, limits.peak);
        store_atomic(samples, p0_index, new_p0 as u32);
        store_atomic(samples, q0_index, new_q0 as u32);

        if p_flat {
            let raw_p1 = (p2 + average - (p1 << 1)) >> 1;
            let delta_p1 = raw_p1.clamp(-limits.c0, limits.c0);
            let new_p1 = (p1 + delta_p1).clamp(0, limits.peak);
            store_atomic(samples, p1_index, new_p1 as u32);
        }

        if q_flat {
            let raw_q1 = (q2 + average - (q1 << 1)) >> 1;
            let delta_q1 = raw_q1.clamp(-limits.c0, limits.c0);
            let new_q1 = (q1 + delta_q1).clamp(0, limits.peak);
            store_atomic(samples, q1_index, new_q1 as u32);
        }
    }
}

#[inline(always)]
fn filter_float_line(samples: &mut [u32], first_after: u32, stride: u32, limits: &FloatLimits) {
    let p0_index = (first_after - stride) as usize;
    let p1_index = (first_after - 2 * stride) as usize;
    let p2_index = (first_after - 3 * stride) as usize;
    let q0_index = first_after as usize;
    let q1_index = (first_after + stride) as usize;
    let q2_index = (first_after + 2 * stride) as usize;

    let p0 = f32::from_bits(load_atomic(samples, p0_index));
    let p1 = f32::from_bits(load_atomic(samples, p1_index));
    let p2 = f32::from_bits(load_atomic(samples, p2_index));
    let q0 = f32::from_bits(load_atomic(samples, q0_index));
    let q1 = f32::from_bits(load_atomic(samples, q1_index));
    let q2 = f32::from_bits(load_atomic(samples, q2_index));

    let edge_passes = (p0 - q0).abs() < limits.alpha;
    let sides_pass = (p1 - p0).abs() < limits.beta && (q1 - q0).abs() < limits.beta;
    if edge_passes && sides_pass {
        let p_flat = (p2 - p0).abs() < limits.beta;
        let q_flat = (q2 - q0).abs() < limits.beta;
        let mut limit = limits.c0;
        if p_flat {
            limit += limits.c1;
        }

        if q_flat {
            limit += limits.c1;
        }

        let average = (p0 + q0) * 0.5;
        let raw_delta = ((q0 - p0) * 4.0 + p1 - q1) * 0.125;
        let delta = raw_delta.clamp(-limit, limit);
        store_atomic(samples, p0_index, (p0 + delta).to_bits());
        store_atomic(samples, q0_index, (q0 - delta).to_bits());

        if p_flat {
            let raw_p1 = (p2 + average - p1 * 2.0) * 0.5;
            let delta_p1 = raw_p1.clamp(-limits.c0, limits.c0);
            store_atomic(samples, p1_index, (p1 + delta_p1).to_bits());
        }

        if q_flat {
            let raw_q1 = (q2 + average - q1 * 2.0) * 0.5;
            let delta_q1 = raw_q1.clamp(-limits.c0, limits.c0);
            store_atomic(samples, q1_index, (q1 + delta_q1).to_bits());
        }
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn h264_pad(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &H264PadPush,
    #[spirv(spec_constant(id = 0, default = 0))] sample_kind: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] samples: &mut [u32],
) {
    let position = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if position >= push.padded_samples {
        return;
    }

    let column = (position % push.padded_width) as i32;
    let row = (position / push.padded_width) as i32;
    let source_column = reflect_index(column, push.input_width);
    let source_row = reflect_index(row, push.input_height);
    let source = source_row * push.input_width + source_column;

    let word = if sample_kind == 0 {
        load_u8(input, source)
    } else if sample_kind == 1 {
        load_u16(input, source)
    } else {
        unsafe { *input.index_unchecked(source as usize) }
    };

    unsafe {
        *samples.index_unchecked_mut((push.offset + position) as usize) = word;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn h264_wavefront(
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(push_constant)] push: &H264WavefrontPush,
    #[spirv(spec_constant(id = 0, default = 0))] is_float: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] samples: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] layout: &[u32],
) {
    let entry = workgroup_id.x as usize * REGION_VALUES;
    let offset = unsafe { *layout.index_unchecked(entry) };
    let width = unsafe { *layout.index_unchecked(entry + 1) };
    let height = unsafe { *layout.index_unchecked(entry + 2) };
    let alpha = f32::from_bits(unsafe { *layout.index_unchecked(entry + 3) });
    let beta = f32::from_bits(unsafe { *layout.index_unchecked(entry + 4) });
    let c0 = f32::from_bits(unsafe { *layout.index_unchecked(entry + 5) });
    let c1 = f32::from_bits(unsafe { *layout.index_unchecked(entry + 6) });
    let across = (width / 4) as i32;
    let down = (height / 4) as i32;
    let steps = (across + 2 * down - 2) as u32;

    let integer_limits = IntegerLimits {
        alpha: alpha as i32,
        beta: beta as i32,
        c0: c0 as i32,
        c1: c1 as i32,
        peak: push.peak as i32,
    };
    let float_limits = FloatLimits { alpha, beta, c0, c1 };

    for step_index in 0..steps {
        let step = step_index as i32;
        let first_row = ((step - across + 2) / 2).max(0);
        let last_row = (step / 2).min(down - 1);
        let lines = (last_row - first_row + 1) * 4;

        let mut top_line = local_id.x as i32;
        while top_line < lines {
            let row = first_row + top_line / 4;
            let column = step - 2 * row;

            if row > 0 {
                let x = (column * 4 + top_line % 4) as u32;
                let y = (row * 4) as u32;
                let first_after = offset + y * width + x;
                if is_float != 0 {
                    filter_float_line(samples, first_after, width, &float_limits);
                } else {
                    filter_integer_line(samples, first_after, width, &integer_limits);
                }
            }

            top_line += WAVEFRONT_UNITS;
        }

        sync_storage();

        let mut left_line = local_id.x as i32;
        while left_line < lines {
            let row = first_row + left_line / 4;
            let column = step - 2 * row;

            if column > 0 {
                let x = (column * 4) as u32;
                let y = (row * 4 + left_line % 4) as u32;
                let first_after = offset + y * width + x;
                if is_float != 0 {
                    filter_float_line(samples, first_after, 1, &float_limits);
                } else {
                    filter_integer_line(samples, first_after, 1, &integer_limits);
                }
            }

            left_line += WAVEFRONT_UNITS;
        }

        sync_storage();
    }
}

#[inline(always)]
fn crop_sample(samples: &[u32], position: u32, push: &H264CropPush) -> u32 {
    if position >= push.output_samples {
        return 0;
    }

    let column = position % push.output_width;
    let row = position / push.output_width;
    let source = push.offset + row * push.padded_width + column;
    unsafe { *samples.index_unchecked(source as usize) }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn h264_crop(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &H264CropPush,
    #[spirv(spec_constant(id = 0, default = 0))] sample_kind: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] samples: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [u32],
) {
    let word_index = linear_id_2d(global_id.x, global_id.y, push.row_stride);

    if sample_kind == 0 {
        let base = word_index * 4;
        if base >= push.output_samples {
            return;
        }

        let first = crop_sample(samples, base, push);
        let second = crop_sample(samples, base + 1, push);
        let third = crop_sample(samples, base + 2, push);
        let fourth = crop_sample(samples, base + 3, push);
        let packed = pack_u8x4(first, second, third, fourth);
        unsafe {
            *output.index_unchecked_mut(word_index as usize) = packed;
        }
    } else if sample_kind == 1 {
        let base = word_index * 2;
        if base >= push.output_samples {
            return;
        }

        let low = crop_sample(samples, base, push);
        let high = crop_sample(samples, base + 1, push);
        let packed = pack_u16x2(low, high);
        unsafe {
            *output.index_unchecked_mut(word_index as usize) = packed;
        }
    } else {
        if word_index >= push.output_samples {
            return;
        }

        let word = crop_sample(samples, word_index, push);
        unsafe {
            *output.index_unchecked_mut(word_index as usize) = word;
        }
    }
}
