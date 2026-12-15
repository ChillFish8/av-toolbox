use av_toolbox_shader_common::coords::linear_id_2d;
use av_toolbox_shader_common::packed::{pack_u8x4, pack_u16x2};
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::{load_u8, load_u16};

#[repr(C)]
#[derive(Copy, Clone)]
pub struct MatrixPush {
    pub samples: u32,
    pub row_stride: u32,
    pub largest: f32,
}

#[inline(always)]
fn load_sample(plane: &[u32], index: u32, input_kind: u32) -> f32 {
    if input_kind == 0 {
        load_u8(plane, index) as f32
    } else if input_kind == 1 {
        load_u16(plane, index) as f32
    } else {
        let bits = unsafe { *plane.index_unchecked(index as usize) };
        f32::from_bits(bits)
    }
}

#[inline(always)]
fn affine_row(affine: &[f32], row: usize, first: f32, second: f32, third: f32) -> f32 {
    let start = row * 3;
    let w0 = unsafe { *affine.index_unchecked(start) };
    let w1 = unsafe { *affine.index_unchecked(start + 1) };
    let w2 = unsafe { *affine.index_unchecked(start + 2) };
    let offset = unsafe { *affine.index_unchecked(9 + row) };
    w0 * first + w1 * second + w2 * third + offset
}

#[inline(always)]
fn quantize(value: f32, largest: f32) -> u32 {
    let rounded = (value + 0.5).floor();
    rounded.clamp(0.0, largest) as u32
}

#[inline(always)]
fn convert_pixel_u32(
    first: &[u32],
    second: &[u32],
    third: &[u32],
    affine: &[f32],
    push: &MatrixPush,
    index: u32,
    input_kind: u32,
) -> [u32; 3] {
    if index >= push.samples {
        return [0, 0, 0];
    }

    let first_value = load_sample(first, index, input_kind);
    let second_value = load_sample(second, index, input_kind);
    let third_value = load_sample(third, index, input_kind);

    let first_mapped = affine_row(affine, 0, first_value, second_value, third_value);
    let second_mapped = affine_row(affine, 1, first_value, second_value, third_value);
    let third_mapped = affine_row(affine, 2, first_value, second_value, third_value);

    [
        quantize(first_mapped, push.largest),
        quantize(second_mapped, push.largest),
        quantize(third_mapped, push.largest),
    ]
}

#[expect(
    clippy::too_many_arguments,
    reason = "spirv compute entry point binds three inputs, affine table, and three outputs"
)]
#[spirv(compute(threads(256, 1, 1)))]
pub fn matrix_convert(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &MatrixPush,
    #[spirv(spec_constant(id = 0, default = 0))] input_kind: u32,
    #[spirv(spec_constant(id = 1, default = 0))] output_kind: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] first: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] second: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] third: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] affine: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] first_out: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] second_out: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] third_out: &mut [u32],
) {
    let work_index = linear_id_2d(global_id.x, global_id.y, push.row_stride);

    if output_kind == 0 {
        let base = work_index * 4;
        if base >= push.samples {
            return;
        }

        let p0 = convert_pixel_u32(first, second, third, affine, push, base, input_kind);
        let p1 = convert_pixel_u32(first, second, third, affine, push, base + 1, input_kind);
        let p2 = convert_pixel_u32(first, second, third, affine, push, base + 2, input_kind);
        let p3 = convert_pixel_u32(first, second, third, affine, push, base + 3, input_kind);

        let w0 = pack_u8x4(p0[0], p1[0], p2[0], p3[0]);
        let w1 = pack_u8x4(p0[1], p1[1], p2[1], p3[1]);
        let w2 = pack_u8x4(p0[2], p1[2], p2[2], p3[2]);
        unsafe {
            *first_out.index_unchecked_mut(work_index as usize) = w0;
            *second_out.index_unchecked_mut(work_index as usize) = w1;
            *third_out.index_unchecked_mut(work_index as usize) = w2;
        }
    } else if output_kind == 1 {
        let base = work_index * 2;
        if base >= push.samples {
            return;
        }

        let p0 = convert_pixel_u32(first, second, third, affine, push, base, input_kind);
        let p1 = convert_pixel_u32(first, second, third, affine, push, base + 1, input_kind);

        let w0 = pack_u16x2(p0[0], p1[0]);
        let w1 = pack_u16x2(p0[1], p1[1]);
        let w2 = pack_u16x2(p0[2], p1[2]);
        unsafe {
            *first_out.index_unchecked_mut(work_index as usize) = w0;
            *second_out.index_unchecked_mut(work_index as usize) = w1;
            *third_out.index_unchecked_mut(work_index as usize) = w2;
        }
    } else {
        if work_index >= push.samples {
            return;
        }

        let first_value = load_sample(first, work_index, input_kind);
        let second_value = load_sample(second, work_index, input_kind);
        let third_value = load_sample(third, work_index, input_kind);

        let first_mapped = affine_row(affine, 0, first_value, second_value, third_value);
        let second_mapped = affine_row(affine, 1, first_value, second_value, third_value);
        let third_mapped = affine_row(affine, 2, first_value, second_value, third_value);

        unsafe {
            *first_out.index_unchecked_mut(work_index as usize) = first_mapped.to_bits();
            *second_out.index_unchecked_mut(work_index as usize) = second_mapped.to_bits();
            *third_out.index_unchecked_mut(work_index as usize) = third_mapped.to_bits();
        }
    }
}
