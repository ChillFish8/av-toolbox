use av_toolbox_shader_common::border::mirror_index;
use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::common::{
    LinearPush,
    PlanePush,
    binomial_3x3_from_tile,
    load_tile_18x18,
    load_tile_20x20,
    median_3x3_from_tile,
    prewitt_4dir_from_tile,
    repair_mode1_from_tile,
    threshold_sample,
};

#[repr(C)]
#[derive(Copy, Clone)]
pub struct LimitPush {
    pub samples: u32,
    pub row_stride: u32,
    pub thr: f32,
    pub darkthr: f32,
    pub elast: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct RingMaskPush {
    pub samples: u32,
    pub row_stride: u32,
    pub incedge: u32,
    pub peak: f32,
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn contra_limit(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &LinearPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] smoothed: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] sharpened: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] repaired: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let slot = index as usize;
    let smoothed_value = unsafe { *smoothed.index_unchecked(slot) };
    let sharp_value = unsafe { *sharpened.index_unchecked(slot) };
    let repair_value = unsafe { *repaired.index_unchecked(slot) };

    let chosen = if repair_value.abs() > sharp_value.abs() {
        sharp_value
    } else {
        repair_value
    };

    unsafe {
        *output.index_unchecked_mut(slot) = smoothed_value + chosen;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn limit_filter(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &LimitPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] plane: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] filtered: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let slot = index as usize;
    let plane_value = unsafe { *plane.index_unchecked(slot) };
    let filtered_value = unsafe { *filtered.index_unchecked(slot) };
    let difference = filtered_value - plane_value;
    let threshold = if difference > 0.0 { push.darkthr } else { push.thr };
    let size = difference.abs();
    let elastic_threshold = threshold * push.elast;

    let result = if size <= threshold {
        filtered_value
    } else if size >= elastic_threshold {
        plane_value
    } else {
        plane_value + difference * (elastic_threshold - size) / (elastic_threshold - threshold)
    };

    unsafe {
        *output.index_unchecked_mut(slot) = result;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn ring_mask(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &RingMaskPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] outer: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] inner: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let slot = index as usize;
    let outer_value = unsafe { *outer.index_unchecked(slot) };
    let inner_value = unsafe { *inner.index_unchecked(slot) };
    let result = if push.incedge == 1 {
        outer_value
    } else {
        outer_value * (push.peak - inner_value) / push.peak
    };

    unsafe {
        *output.index_unchecked_mut(slot) = result;
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct PrewittThresholdPush {
    pub width: u32,
    pub height: u32,
    pub low: f32,
    pub high: f32,
    pub peak: f32,
    pub invert: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct LimitRingMergePush {
    pub samples: u32,
    pub row_stride: u32,
    pub thr: f32,
    pub darkthr: f32,
    pub elast: f32,
    pub incedge: u32,
    pub peak: f32,
}

#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup tile and storage buffers explicitly"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn contra_sharpen_fused(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &PlanePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] min_blurred: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] pre: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] method: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] output: &mut [f32],
    #[spirv(workgroup)] shared_removed: &mut [f32; 18 * 18],
) {
    let base_x = (wg_id.x * 16) as i32 - 1;
    let base_y = (wg_id.y * 16) as i32 - 1;
    let local_index = lid.y * 16 + lid.x;

    let first_row = local_index / 18;
    let first_col = local_index % 18;
    let first_x = mirror_index(base_x + first_col as i32, push.width);
    let first_y = mirror_index(base_y + first_row as i32, push.height);
    let first_src = (first_y * push.width + first_x) as usize;
    let first_in = unsafe { *input.index_unchecked(first_src) };
    let first_mb = unsafe { *min_blurred.index_unchecked(first_src) };
    unsafe {
        *shared_removed.index_unchecked_mut(local_index as usize) = first_in - first_mb;
    }

    let second = local_index + 256;
    if second < 18 * 18 {
        let second_row = second / 18;
        let second_col = second % 18;
        let second_x = mirror_index(base_x + second_col as i32, push.width);
        let second_y = mirror_index(base_y + second_row as i32, push.height);
        let second_src = (second_y * push.width + second_x) as usize;
        let second_in = unsafe { *input.index_unchecked(second_src) };
        let second_mb = unsafe { *min_blurred.index_unchecked(second_src) };
        unsafe {
            *shared_removed.index_unchecked_mut(second as usize) = second_in - second_mb;
        }
    }

    workgroup_memory_barrier_with_group_sync();

    if gid.x >= push.width || gid.y >= push.height {
        return;
    }

    let slot = (gid.y * push.width + gid.x) as usize;
    let smoothed = unsafe { *min_blurred.index_unchecked(slot) };
    let pre_value = unsafe { *pre.index_unchecked(slot) };
    let method_value = unsafe { *method.index_unchecked(slot) };
    let sharpened = pre_value - method_value;
    let repaired = repair_mode1_from_tile(
        sharpened,
        shared_removed,
        lid.x + 1,
        lid.y + 1,
        gid.x,
        gid.y,
        push.width,
        push.height,
    );
    let chosen = if repaired.abs() > sharpened.abs() {
        sharpened
    } else {
        repaired
    };

    unsafe {
        *output.index_unchecked_mut(slot) = smoothed + chosen;
    }
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn prewitt_threshold(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &PrewittThresholdPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(workgroup)] shared_in: &mut [f32; 18 * 18],
) {
    load_tile_18x18(input, push.width, push.height, wg_id, lid, shared_in);
    workgroup_memory_barrier_with_group_sync();

    if gid.x >= push.width || gid.y >= push.height {
        return;
    }

    let edge = prewitt_4dir_from_tile::<18, { 18 * 18 }>(shared_in, lid.x + 1, lid.y + 1, push.peak);
    let result = threshold_sample(edge, push.low, push.high, push.peak, push.invert);
    let slot = (gid.y * push.width + gid.x) as usize;

    unsafe {
        *output.index_unchecked_mut(slot) = result;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn limit_ring_merge(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &LimitRingMergePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] repaired: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] outer: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] inner: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let slot = index as usize;
    let plane_value = unsafe { *input.index_unchecked(slot) };
    let filtered_value = unsafe { *repaired.index_unchecked(slot) };
    let outer_value = unsafe { *outer.index_unchecked(slot) };
    let inner_value = unsafe { *inner.index_unchecked(slot) };

    let difference = filtered_value - plane_value;
    let threshold = if difference > 0.0 { push.darkthr } else { push.thr };
    let size = difference.abs();
    let elastic_threshold = threshold * push.elast;
    let limited = if size <= threshold {
        filtered_value
    } else if size >= elastic_threshold {
        plane_value
    } else {
        plane_value + difference * (elastic_threshold - size) / (elastic_threshold - threshold)
    };

    let mask = if push.incedge == 1 {
        outer_value
    } else {
        outer_value * (push.peak - inner_value) / push.peak
    };
    let merged = plane_value + (limited - plane_value) * mask / push.peak;

    unsafe {
        *output.index_unchecked_mut(slot) = merged;
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct RingMaskLimitMerge2DPush {
    pub width: u32,
    pub height: u32,
    pub thr: f32,
    pub darkthr: f32,
    pub elast: f32,
    pub incedge: u32,
    pub peak: f32,
}

#[inline(always)]
fn max_3x3_from_tile<const STRIDE: usize, const N: usize>(tile: &[f32; N], lx: u32, ly: u32) -> f32 {
    let col = lx as usize;
    let row = ly as usize;
    let mut best = unsafe { *tile.index_unchecked(row * STRIDE + col) };

    for step_y in 0..3usize {
        let row_base = (row + step_y - 1) * STRIDE;
        for step_x in 0..3usize {
            let value = unsafe { *tile.index_unchecked(row_base + col + step_x - 1) };
            best = best.max(value);
        }
    }

    best
}

#[inline(always)]
fn min_3x3_from_tile<const STRIDE: usize, const N: usize>(tile: &[f32; N], lx: u32, ly: u32) -> f32 {
    let col = lx as usize;
    let row = ly as usize;
    let mut best = unsafe { *tile.index_unchecked(row * STRIDE + col) };

    for step_y in 0..3usize {
        let row_base = (row + step_y - 1) * STRIDE;
        for step_x in 0..3usize {
            let value = unsafe { *tile.index_unchecked(row_base + col + step_x - 1) };
            best = best.min(value);
        }
    }

    best
}

#[inline(always)]
fn inflate_3x3_from_tile<const STRIDE: usize, const N: usize>(tile: &[f32; N], lx: u32, ly: u32) -> f32 {
    let col = lx as usize;
    let row = ly as usize;
    let above = (row - 1) * STRIDE;
    let mid = row * STRIDE;
    let below = (row + 1) * STRIDE;

    let t0 = unsafe { *tile.index_unchecked(above + col - 1) };
    let t1 = unsafe { *tile.index_unchecked(above + col) };
    let t2 = unsafe { *tile.index_unchecked(above + col + 1) };
    let t3 = unsafe { *tile.index_unchecked(mid + col - 1) };
    let centre = unsafe { *tile.index_unchecked(mid + col) };
    let t5 = unsafe { *tile.index_unchecked(mid + col + 1) };
    let t6 = unsafe { *tile.index_unchecked(below + col - 1) };
    let t7 = unsafe { *tile.index_unchecked(below + col) };
    let t8 = unsafe { *tile.index_unchecked(below + col + 1) };

    let total = ((((((t0 + t1) + t2) + t3) + t5) + t6) + t7) + t8;
    let mean = total * 0.125;

    mean.max(centre)
}

#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup tiles and storage buffers explicitly"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn prewitt_threshold_median_lds(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &PrewittThresholdPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] pm: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] pm_median: &mut [f32],
    #[spirv(workgroup)] shared_in: &mut [f32; 20 * 20],
    #[spirv(workgroup)] shared_pm: &mut [f32; 18 * 18],
) {
    load_tile_20x20(input, push.width, push.height, wg_id, lid, shared_in);
    workgroup_memory_barrier_with_group_sync();

    let local_index = lid.y * 16 + lid.x;

    let first_row = local_index / 18;
    let first_col = local_index % 18;
    let first_edge =
        prewitt_4dir_from_tile::<20, { 20 * 20 }>(shared_in, first_col + 1, first_row + 1, push.peak);
    let first_pm = threshold_sample(first_edge, push.low, push.high, push.peak, push.invert);
    unsafe {
        *shared_pm.index_unchecked_mut(local_index as usize) = first_pm;
    }

    let second = local_index + 256;
    if second < 18 * 18 {
        let second_row = second / 18;
        let second_col = second % 18;
        let second_edge =
            prewitt_4dir_from_tile::<20, { 20 * 20 }>(shared_in, second_col + 1, second_row + 1, push.peak);
        let second_pm = threshold_sample(second_edge, push.low, push.high, push.peak, push.invert);
        unsafe {
            *shared_pm.index_unchecked_mut(second as usize) = second_pm;
        }
    }

    workgroup_memory_barrier_with_group_sync();

    if gid.x >= push.width || gid.y >= push.height {
        return;
    }

    let lx = lid.x + 1;
    let ly = lid.y + 1;
    let pm_value = unsafe { *shared_pm.index_unchecked((ly * 18 + lx) as usize) };
    let median_value = median_3x3_from_tile::<18, { 18 * 18 }>(shared_pm, lx, ly);
    let slot = (gid.y * push.width + gid.x) as usize;

    unsafe {
        *pm.index_unchecked_mut(slot) = pm_value;
        *pm_median.index_unchecked_mut(slot) = median_value;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup tiles and storage buffers explicitly"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn contra_sharpen_s1_lds(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &PlanePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] min_blurred: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
    #[spirv(workgroup)] shared_mb: &mut [f32; 20 * 20],
    #[spirv(workgroup)] shared_pre: &mut [f32; 18 * 18],
    #[spirv(workgroup)] shared_removed: &mut [f32; 18 * 18],
) {
    load_tile_20x20(min_blurred, push.width, push.height, wg_id, lid, shared_mb);
    workgroup_memory_barrier_with_group_sync();

    let base_x = (wg_id.x * 16) as i32 - 1;
    let base_y = (wg_id.y * 16) as i32 - 1;
    let local_index = lid.y * 16 + lid.x;

    let first_row = local_index / 18;
    let first_col = local_index % 18;
    let first_x = mirror_index(base_x + first_col as i32, push.width);
    let first_y = mirror_index(base_y + first_row as i32, push.height);
    let first_in = unsafe { *input.index_unchecked((first_y * push.width + first_x) as usize) };
    let first_mb = unsafe { *shared_mb.index_unchecked(((first_row + 1) * 20 + (first_col + 1)) as usize) };
    let first_pre = median_3x3_from_tile::<20, { 20 * 20 }>(shared_mb, first_col + 1, first_row + 1);
    unsafe {
        *shared_pre.index_unchecked_mut(local_index as usize) = first_pre;
        *shared_removed.index_unchecked_mut(local_index as usize) = first_in - first_mb;
    }

    let second = local_index + 256;
    if second < 18 * 18 {
        let second_row = second / 18;
        let second_col = second % 18;
        let second_x = mirror_index(base_x + second_col as i32, push.width);
        let second_y = mirror_index(base_y + second_row as i32, push.height);
        let second_in = unsafe { *input.index_unchecked((second_y * push.width + second_x) as usize) };
        let second_mb =
            unsafe { *shared_mb.index_unchecked(((second_row + 1) * 20 + (second_col + 1)) as usize) };
        let second_pre = median_3x3_from_tile::<20, { 20 * 20 }>(shared_mb, second_col + 1, second_row + 1);
        unsafe {
            *shared_pre.index_unchecked_mut(second as usize) = second_pre;
            *shared_removed.index_unchecked_mut(second as usize) = second_in - second_mb;
        }
    }

    workgroup_memory_barrier_with_group_sync();

    if gid.x >= push.width || gid.y >= push.height {
        return;
    }

    let lx = lid.x + 1;
    let ly = lid.y + 1;
    let pre_value = unsafe { *shared_pre.index_unchecked((ly * 18 + lx) as usize) };
    let method_value = binomial_3x3_from_tile(shared_pre, lx, ly);
    let sharpened = pre_value - method_value;
    let repaired = repair_mode1_from_tile(
        sharpened,
        shared_removed,
        lx,
        ly,
        gid.x,
        gid.y,
        push.width,
        push.height,
    );
    let chosen = if repaired.abs() > sharpened.abs() {
        sharpened
    } else {
        repaired
    };
    let smoothed = unsafe { *shared_mb.index_unchecked(((lid.y + 2) * 20 + (lid.x + 2)) as usize) };
    let slot = (gid.y * push.width + gid.x) as usize;

    unsafe {
        *output.index_unchecked_mut(slot) = smoothed + chosen;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup tiles and storage buffers explicitly"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn ring_mask_limit_merge_lds(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &RingMaskLimitMerge2DPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] repaired: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] fmask: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
    #[spirv(workgroup)] shared_fmask: &mut [f32; 20 * 20],
    #[spirv(workgroup)] shared_max: &mut [f32; 18 * 18],
    #[spirv(workgroup)] shared_inf: &mut [f32; 18 * 18],
) {
    load_tile_20x20(fmask, push.width, push.height, wg_id, lid, shared_fmask);
    workgroup_memory_barrier_with_group_sync();

    let local_index = lid.y * 16 + lid.x;

    let first_row = local_index / 18;
    let first_col = local_index % 18;
    let first_max = max_3x3_from_tile::<20, { 20 * 20 }>(shared_fmask, first_col + 1, first_row + 1);
    let first_inf = inflate_3x3_from_tile::<20, { 20 * 20 }>(shared_fmask, first_col + 1, first_row + 1);
    unsafe {
        *shared_max.index_unchecked_mut(local_index as usize) = first_max;
        *shared_inf.index_unchecked_mut(local_index as usize) = first_inf;
    }

    let second = local_index + 256;
    if second < 18 * 18 {
        let second_row = second / 18;
        let second_col = second % 18;
        let second_max = max_3x3_from_tile::<20, { 20 * 20 }>(shared_fmask, second_col + 1, second_row + 1);
        let second_inf =
            inflate_3x3_from_tile::<20, { 20 * 20 }>(shared_fmask, second_col + 1, second_row + 1);
        unsafe {
            *shared_max.index_unchecked_mut(second as usize) = second_max;
            *shared_inf.index_unchecked_mut(second as usize) = second_inf;
        }
    }

    workgroup_memory_barrier_with_group_sync();

    if gid.x >= push.width || gid.y >= push.height {
        return;
    }

    let lx = lid.x + 1;
    let ly = lid.y + 1;
    let outer_value = inflate_3x3_from_tile::<18, { 18 * 18 }>(shared_max, lx, ly);
    let inner_value = min_3x3_from_tile::<18, { 18 * 18 }>(shared_inf, lx, ly);

    let slot = (gid.y * push.width + gid.x) as usize;
    let plane_value = unsafe { *input.index_unchecked(slot) };
    let filtered_value = unsafe { *repaired.index_unchecked(slot) };

    let difference = filtered_value - plane_value;
    let threshold = if difference > 0.0 { push.darkthr } else { push.thr };
    let size = difference.abs();
    let elastic_threshold = threshold * push.elast;
    let limited = if size <= threshold {
        filtered_value
    } else if size >= elastic_threshold {
        plane_value
    } else {
        plane_value + difference * (elastic_threshold - size) / (elastic_threshold - threshold)
    };

    let mask = if push.incedge == 1 {
        outer_value
    } else {
        outer_value * (push.peak - inner_value) / push.peak
    };
    let merged = plane_value + (limited - plane_value) * mask / push.peak;

    unsafe {
        *output.index_unchecked_mut(slot) = merged;
    }
}
