use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::{FLAG_BIAS, FLAG_RESIDUAL, FLAG_SKIP, Sample, apply_activation};

#[derive(Clone, Copy)]
#[repr(C)]
pub struct EpiloguePush {
    pub count: u32,
    pub features: u32,
    pub flags: u32,
    pub row_stride: u32,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct AddPush {
    pub count: u32,
    pub row_stride: u32,
}

#[inline(always)]
fn epilogue_impl<S: Sample>(
    gid: UVec3,
    push: &EpiloguePush,
    values: &mut [S],
    bias: &[S],
    residual: &[S],
    skip: &[S],
) {
    let position = gid.y * push.row_stride + gid.x;
    if position >= push.count {
        return;
    }

    let index = position as usize;
    let mut value = unsafe { values.index_unchecked(index).to_f32() };

    if (push.flags & FLAG_BIAS) != 0 {
        let channel = (position % push.features) as usize;
        value += unsafe { bias.index_unchecked(channel).to_f32() };
    }

    value = apply_activation(value, push.flags);

    if (push.flags & FLAG_RESIDUAL) != 0 {
        value += unsafe { residual.index_unchecked(index).to_f32() };
    }

    if (push.flags & FLAG_SKIP) != 0 {
        value += unsafe { skip.index_unchecked(index).to_f32() };
    }

    unsafe {
        *values.index_unchecked_mut(index) = S::from_f32(value);
    }
}

#[inline(always)]
fn add_in_place_impl<S: Sample>(gid: UVec3, push: &AddPush, values: &mut [S], addend: &[S]) {
    let position = gid.y * push.row_stride + gid.x;
    if position >= push.count {
        return;
    }

    let index = position as usize;
    let sum = unsafe { values.index_unchecked(index).to_f32() + addend.index_unchecked(index).to_f32() };
    unsafe {
        *values.index_unchecked_mut(index) = S::from_f32(sum);
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn cnn_epilogue_f32(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &EpiloguePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] values: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] bias: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] residual: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] skip: &[f32],
) {
    epilogue_impl(gid, push, values, bias, residual, skip);
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn cnn_epilogue_f16(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &EpiloguePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] values: &mut [f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] bias: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] residual: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] skip: &[f16],
) {
    epilogue_impl(gid, push, values, bias, residual, skip);
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn cnn_add_in_place_f32(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &AddPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] values: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] addend: &[f32],
) {
    add_in_place_impl(gid, push, values, addend);
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn cnn_add_in_place_f16(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &AddPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] values: &mut [f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] addend: &[f16],
) {
    add_in_place_impl(gid, push, values, addend);
}
