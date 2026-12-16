use av_toolbox_shader_common::coords::linear_id_2d;
use av_toolbox_shader_common::packed::pack_u8x4;
use spirv_std::arch::{
    IndexUnchecked,
    atomic_i_add,
    atomic_load,
    atomic_store,
    atomic_u_min,
    workgroup_memory_barrier_with_group_sync,
};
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
pub struct LabelsGridPush {
    pub width: u32,
    pub height: u32,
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
fn load_local_atomic(parents: &mut [u32; 256], index: u32) -> u32 {
    unsafe {
        let slot = parents.index_unchecked_mut(index as usize);
        atomic_load::<u32, { Scope::Workgroup as u32 }, { Semantics::NONE.bits() }>(slot)
    }
}

#[inline(always)]
fn store_local_atomic(parents: &mut [u32; 256], index: u32, value: u32) {
    unsafe {
        let slot = parents.index_unchecked_mut(index as usize);
        atomic_store::<u32, { Scope::Workgroup as u32 }, { Semantics::NONE.bits() }>(slot, value);
    }
}

#[inline(always)]
fn fetch_min_local_atomic(parents: &mut [u32; 256], index: u32, value: u32) -> u32 {
    unsafe {
        let slot = parents.index_unchecked_mut(index as usize);
        atomic_u_min::<u32, { Scope::Workgroup as u32 }, { Semantics::NONE.bits() }>(slot, value)
    }
}

#[inline(always)]
fn root(labels: &mut [u32], start: u32) -> u32 {
    let mut current = start;
    let mut parent = load_atomic(labels, current);
    while parent != current {
        let grand = load_atomic(labels, parent);
        if grand != parent {
            fetch_min_atomic(labels, current, grand);
        }

        current = grand;
        parent = load_atomic(labels, current);
    }

    current
}

#[inline(always)]
fn join(labels: &mut [u32], first: u32, second: u32) {
    let first_parent = load_atomic(labels, first);
    let second_parent = load_atomic(labels, second);
    if first_parent == second_parent {
        return;
    }

    let mut left = first_parent;
    let mut right = second_parent;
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
fn root_local(parents: &mut [u32; 256], start: u32) -> u32 {
    let mut current = start;
    let mut parent = load_local_atomic(parents, current);
    while parent != current {
        let grand = load_local_atomic(parents, parent);
        if grand != parent {
            fetch_min_local_atomic(parents, current, grand);
        }

        current = grand;
        parent = load_local_atomic(parents, current);
    }

    current
}

#[inline(always)]
fn join_local(parents: &mut [u32; 256], first: u32, second: u32) {
    let first_parent = load_local_atomic(parents, first);
    let second_parent = load_local_atomic(parents, second);
    if first_parent == second_parent {
        return;
    }

    let mut left = first_parent;
    let mut right = second_parent;
    let mut joined = false;

    while !joined {
        let left_root = root_local(parents, left);
        let right_root = root_local(parents, right);
        let larger = left_root.max(right_root);
        let smaller = left_root.min(right_root);

        if larger == smaller {
            joined = true;
        } else {
            let held = fetch_min_local_atomic(parents, larger, smaller);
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

#[inline(always)]
fn join_local_if_set(shared_marks: &[u32; 256], shared_parent: &mut [u32; 256], local: u32, neighbour: u32) {
    let is_set = unsafe { *shared_marks.index_unchecked(neighbour as usize) != 0 };
    if is_set {
        join_local(shared_parent, local, neighbour);
    }
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn labels_tile_local(
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(push_constant)] push: &LabelsGridPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] marks: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] labels: &mut [u32],
    #[spirv(workgroup)] shared_marks: &mut [u32; 256],
    #[spirv(workgroup)] shared_parent: &mut [u32; 256],
) {
    let local_x = local_id.x;
    let local_y = local_id.y;
    let local = (local_y << 4) | local_x;
    let tile_x = workgroup_id.x * 16;
    let tile_y = workgroup_id.y * 16;
    let column = tile_x + local_x;
    let row = tile_y + local_y;
    let in_bounds = column < push.width && row < push.height;
    let position = row * push.width + column;

    let marked = if in_bounds && load_u8(marks, position) != 0 {
        1u32
    } else {
        0u32
    };
    unsafe {
        *shared_marks.index_unchecked_mut(local as usize) = marked;
    }

    let initial_parent = if marked != 0 { local } else { u32::MAX };
    store_local_atomic(shared_parent, local, initial_parent);
    workgroup_memory_barrier_with_group_sync();

    if marked != 0 {
        if local_x > 0 {
            join_local_if_set(shared_marks, shared_parent, local, local - 1);
        }

        if local_y > 0 {
            let above = local - 16;

            if local_x > 0 {
                join_local_if_set(shared_marks, shared_parent, local, above - 1);
            }

            join_local_if_set(shared_marks, shared_parent, local, above);

            if local_x + 1 < 16 {
                join_local_if_set(shared_marks, shared_parent, local, above + 1);
            }
        }
    }

    workgroup_memory_barrier_with_group_sync();

    if in_bounds {
        let label = if marked != 0 {
            let local_root = root_local(shared_parent, local);
            let root_row = tile_y + (local_root >> 4);
            let root_column = tile_x + (local_root & 15);
            root_row * push.width + root_column
        } else {
            u32::MAX
        };
        unsafe {
            *labels.index_unchecked_mut(position as usize) = label;
        }
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn labels_merge_h_seams(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(push_constant)] push: &LabelsGridPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] marks: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] labels: &mut [u32],
) {
    let column = global_id.x;
    let row = (workgroup_id.y + 1) * 16;
    if column >= push.width || row >= push.height {
        return;
    }

    let position = row * push.width + column;
    if load_u8(marks, position) == 0 {
        return;
    }

    let above = position - push.width;
    let same_left = (column & 15) != 0;
    let same_right = ((column + 1) & 15) != 0;
    let has_above = load_u8(marks, above) != 0;

    if has_above {
        let redundant = same_left && load_u8(marks, position - 1) != 0 && load_u8(marks, above - 1) != 0;
        if !redundant {
            join(labels, position, above);
        }

        if !same_left && column > 0 {
            join_if_set(marks, labels, position, above - 1);
        }

        if !same_right && column + 1 < push.width {
            join_if_set(marks, labels, position, above + 1);
        }
    } else {
        if column > 0 {
            join_if_set(marks, labels, position, above - 1);
        }

        if column + 1 < push.width {
            join_if_set(marks, labels, position, above + 1);
        }
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn labels_merge_v_seams(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(push_constant)] push: &LabelsGridPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] marks: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] labels: &mut [u32],
) {
    let row = global_id.x;
    let column = (workgroup_id.y + 1) * 16;
    if row >= push.height || column >= push.width {
        return;
    }

    let position = row * push.width + column;
    if load_u8(marks, position) == 0 {
        return;
    }

    let left = position - 1;
    let same_up = (row & 15) != 0;
    let same_down = ((row + 1) & 15) != 0;
    let has_left = load_u8(marks, left) != 0;

    if has_left {
        let redundant =
            same_up && load_u8(marks, position - push.width) != 0 && load_u8(marks, left - push.width) != 0;
        if !redundant {
            join(labels, position, left);
        }

        if !same_up && row > 0 {
            join_if_set(marks, labels, position, left - push.width);
        }

        if !same_down && row + 1 < push.height {
            join_if_set(marks, labels, position, left + push.width);
        }
    } else {
        if row > 0 {
            join_if_set(marks, labels, position, left - push.width);
        }

        if row + 1 < push.height {
            join_if_set(marks, labels, position, left + push.width);
        }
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
