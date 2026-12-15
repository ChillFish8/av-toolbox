use av_toolbox_shader_common::coords::linear_id_2d;
use av_toolbox_shader_common::packed::pack_u8x4;
use spirv_std::arch::{IndexUnchecked, atomic_i_add, atomic_load, atomic_store, atomic_u_min};
use spirv_std::glam::UVec3;
use spirv_std::memory::{Scope, Semantics};
use spirv_std::spirv;

use crate::load_u8;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct LabelsCountPush {
    pub samples: u32,
    pub row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct LabelsMergePush {
    pub samples: u32,
    pub row_stride: u32,
    pub width: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct LabelsKeepPush {
    pub samples: u32,
    pub words: u32,
    pub row_stride: u32,
    pub minimum: u32,
}

#[inline(always)]
fn load_atomic(labels: &mut [u32], index: u32) -> u32 {
    unsafe {
        let slot = labels.index_unchecked_mut(index as usize);
        atomic_load::<u32, { Scope::Device as u32 }, { Semantics::NONE.bits() }>(slot)
    }
}

#[inline(always)]
fn store_atomic(labels: &mut [u32], index: u32, value: u32) {
    unsafe {
        let slot = labels.index_unchecked_mut(index as usize);
        atomic_store::<u32, { Scope::Device as u32 }, { Semantics::NONE.bits() }>(slot, value);
    }
}

#[inline(always)]
fn fetch_min_atomic(labels: &mut [u32], index: u32, value: u32) -> u32 {
    unsafe {
        let slot = labels.index_unchecked_mut(index as usize);
        atomic_u_min::<u32, { Scope::Device as u32 }, { Semantics::NONE.bits() }>(slot, value)
    }
}

#[inline(always)]
fn root(labels: &mut [u32], start: u32) -> u32 {
    let mut current = start;
    let mut parent = load_atomic(labels, current);
    while parent != current {
        current = parent;
        parent = load_atomic(labels, current);
    }

    current
}

#[inline(always)]
fn join(labels: &mut [u32], first: u32, second: u32) {
    let mut left = first;
    let mut right = second;
    let mut joined = false;

    while !joined {
        let left_root = root(labels, left);
        let right_root = root(labels, right);
        let larger = left_root.max(right_root);
        let smaller = left_root.min(right_root);

        if larger == smaller {
            joined = true;
        } else {
            let held = fetch_min_atomic(labels, larger, smaller);
            if held == larger {
                joined = true;
            } else {
                left = held;
                right = smaller;
            }
        }
    }
}

#[inline(always)]
fn join_if_set(marks: &[u32], labels: &mut [u32], position: u32, neighbour: u32) {
    if load_u8(marks, neighbour) != 0 {
        join(labels, position, neighbour);
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn labels_seed(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &LabelsCountPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] marks: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] labels: &mut [u32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let label = if load_u8(marks, index) == 0 {
        u32::MAX
    } else {
        index
    };
    unsafe {
        *labels.index_unchecked_mut(index as usize) = label;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn labels_clear_u32(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &LabelsCountPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] values: &mut [u32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    unsafe {
        *values.index_unchecked_mut(index as usize) = 0;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn labels_merge(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &LabelsMergePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] marks: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] labels: &mut [u32],
) {
    let position = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    if load_u8(marks, position) != 0 {
        let column = position % push.width;
        let row = position / push.width;

        if column > 0 {
            join_if_set(marks, labels, position, position - 1);
        }

        if row > 0 {
            let above = position - push.width;

            if column > 0 {
                join_if_set(marks, labels, position, above - 1);
            }

            join_if_set(marks, labels, position, above);

            if column + 1 < push.width {
                join_if_set(marks, labels, position, above + 1);
            }
        }
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn labels_compress(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &LabelsCountPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] labels: &mut [u32],
) {
    let position = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let current = load_atomic(labels, position);
    if current != u32::MAX {
        let found = root(labels, position);
        store_atomic(labels, position, found);
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn labels_count_marked(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &LabelsCountPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] labels: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] marks: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] counts: &mut [u32],
) {
    let position = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let current = unsafe { *labels.index_unchecked(position as usize) };
    let marked = load_u8(marks, position) != 0;
    if current != u32::MAX && marked {
        unsafe {
            let slot = counts.index_unchecked_mut(current as usize);
            atomic_i_add::<u32, { Scope::Device as u32 }, { Semantics::NONE.bits() }>(slot, 1);
        }
    }
}

#[inline(always)]
fn keep_lane(labels: &[u32], counts: &[u32], index: u32, samples: u32, minimum: u32) -> u32 {
    if index >= samples {
        return 0;
    }

    let current = unsafe { *labels.index_unchecked(index as usize) };
    if current != u32::MAX {
        let count = unsafe { *counts.index_unchecked(current as usize) };
        if count >= minimum {
            return 255;
        }
    }

    0
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn labels_keep_counted(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &LabelsKeepPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] labels: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] counts: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [u32],
) {
    let word_index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if word_index >= push.words {
        return;
    }

    let base = word_index * 4;
    let first = keep_lane(labels, counts, base, push.samples, push.minimum);
    let second = keep_lane(labels, counts, base + 1, push.samples, push.minimum);
    let third = keep_lane(labels, counts, base + 2, push.samples, push.minimum);
    let fourth = keep_lane(labels, counts, base + 3, push.samples, push.minimum);
    let packed = pack_u8x4(first, second, third, fourth);

    unsafe {
        *output.index_unchecked_mut(word_index as usize) = packed;
    }
}
