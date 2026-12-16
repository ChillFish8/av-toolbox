use av_toolbox_shader_common::border::mirror_index;
use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::common::{
    PlanePush,
    box_3x3_from_tile,
    load_tile_18x18,
    load_tile_20x20,
    prewitt_4dir_from_tile,
    repair_mode1_from_tile,
};

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ContrastPush {
    pub samples: u32,
    pub row_stride: u32,
    pub level: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct RampPush {
    pub samples: u32,
    pub row_stride: u32,
    pub low: f32,
    pub range: f32,
    pub peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ScalePush {
    pub samples: u32,
    pub row_stride: u32,
    pub factor: f32,
    pub peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct OutsidePush {
    pub samples: u32,
    pub row_stride: u32,
    pub excl: u32,
    pub edgeproc: f32,
    pub peak: f32,
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn contrasharpen(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ContrastPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] dehaloed: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] blurred: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] repaired: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] clip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let slot = index as usize;
    let smoothed = unsafe { *dehaloed.index_unchecked(slot) };
    let blurred_value = unsafe { *blurred.index_unchecked(slot) };
    let repaired_value = unsafe { *repaired.index_unchecked(slot) };
    let clip_value = unsafe { *clip.index_unchecked(slot) };

    let detail = (blurred_value - repaired_value) * 2.49 * push.level;
    let removed = clip_value - smoothed;
    let restored = if detail * removed < 0.0 {
        0.0
    } else if detail.abs() < removed.abs() {
        detail
    } else {
        removed
    };

    unsafe {
        *output.index_unchecked_mut(slot) = smoothed + restored;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn ramp(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &RampPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let slot = index as usize;
    let value = unsafe { *input.index_unchecked(slot) };
    let stretched = (value - push.low) / push.range * 255.0;
    let clamped = stretched.clamp(0.0, push.peak);

    unsafe {
        *output.index_unchecked_mut(slot) = clamped;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn scale_values(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ScalePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let slot = index as usize;
    let value = unsafe { *input.index_unchecked(slot) };
    let scaled = value * push.factor;
    let clamped = scaled.clamp(0.0, push.peak);

    unsafe {
        *output.index_unchecked_mut(slot) = clamped;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn outside_mask(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &OutsidePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] large: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] strong: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] shrink: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let slot = index as usize;
    let large_value = unsafe { *large.index_unchecked(slot) };
    let edge = unsafe { *strong.index_unchecked(slot) };
    let shrink_value = unsafe { *shrink.index_unchecked(slot) };

    let inside = if push.excl == 1 {
        edge.max(shrink_value)
    } else {
        edge
    };
    let doubled = (large_value - inside) * 2.0;
    let mut band = doubled.clamp(0.0, push.peak);
    if push.edgeproc > 0.0 {
        let widened = band + edge * push.edgeproc * 0.66;
        band = widened.clamp(0.0, push.peak);
    }

    unsafe {
        *output.index_unchecked_mut(slot) = band;
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct PrewittDualRampPush {
    pub width: u32,
    pub height: u32,
    pub strong_low: f32,
    pub strong_range: f32,
    pub light_low: f32,
    pub light_range: f32,
    pub peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ScaledExtremePush {
    pub width: u32,
    pub height: u32,
    pub factor: f32,
    pub peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct OutsideBoxScaleMergePush {
    pub width: u32,
    pub height: u32,
    pub excl: u32,
    pub edgeproc: f32,
    pub peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct RepairContrasharpenPush {
    pub width: u32,
    pub height: u32,
    pub level: f32,
}

#[inline(always)]
fn in_shape(shape: u32, offset_x: i32, offset_y: i32) -> bool {
    let square = shape == 0;
    let plus = shape == 1 && (offset_x == 0 || offset_y == 0);
    let horizontal = shape == 2 && offset_y == 0;
    let vertical = shape == 3 && offset_x == 0;
    let corners = shape == 4 && offset_x != 0 && offset_y != 0;

    square || plus || horizontal || vertical || corners
}

#[inline(always)]
fn outside_sample(large: f32, edge: f32, shrink: f32, excl: u32, edgeproc: f32, peak: f32) -> f32 {
    let inside = if excl == 1 { edge.max(shrink) } else { edge };
    let doubled = (large - inside) * 2.0;
    let mut band = doubled.clamp(0.0, peak);
    if edgeproc > 0.0 {
        let widened = band + edge * edgeproc * 0.66;
        band = widened.clamp(0.0, peak);
    }

    band
}

#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup tile and storage buffers explicitly"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn prewitt_dual_ramp(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &PrewittDualRampPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] strong: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] light: &mut [f32],
    #[spirv(workgroup)] shared_in: &mut [f32; 18 * 18],
) {
    load_tile_18x18(input, push.width, push.height, wg_id, lid, shared_in);
    workgroup_memory_barrier_with_group_sync();

    if gid.x >= push.width || gid.y >= push.height {
        return;
    }

    let edge = prewitt_4dir_from_tile::<18, { 18 * 18 }>(shared_in, lid.x + 1, lid.y + 1, push.peak);
    let strong_value = ((edge - push.strong_low) / push.strong_range * 255.0).clamp(0.0, push.peak);
    let light_value = ((edge - push.light_low) / push.light_range * 255.0).clamp(0.0, push.peak);
    let slot = (gid.y * push.width + gid.x) as usize;

    unsafe {
        *strong.index_unchecked_mut(slot) = strong_value;
        *light.index_unchecked_mut(slot) = light_value;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup tile, spec constants, and storage buffers explicitly"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn scaled_extreme_3x3(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &ScaledExtremePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(workgroup)] shared_in: &mut [f32; 18 * 18],
    #[spirv(spec_constant(id = 0, default = 0))] shape: u32,
    #[spirv(spec_constant(id = 1, default = 0))] maximum: u32,
) {
    let base_x = (wg_id.x * 16) as i32 - 1;
    let base_y = (wg_id.y * 16) as i32 - 1;
    let local_index = lid.y * 16 + lid.x;

    let first_row = local_index / 18;
    let first_col = local_index % 18;
    let first_x = mirror_index(base_x + first_col as i32, push.width);
    let first_y = mirror_index(base_y + first_row as i32, push.height);
    let first_raw = unsafe { *input.index_unchecked((first_y * push.width + first_x) as usize) };
    let first_scaled = (first_raw * push.factor).clamp(0.0, push.peak);
    unsafe {
        *shared_in.index_unchecked_mut(local_index as usize) = first_scaled;
    }

    let second = local_index + 256;
    if second < 18 * 18 {
        let second_row = second / 18;
        let second_col = second % 18;
        let second_x = mirror_index(base_x + second_col as i32, push.width);
        let second_y = mirror_index(base_y + second_row as i32, push.height);
        let second_raw = unsafe { *input.index_unchecked((second_y * push.width + second_x) as usize) };
        let second_scaled = (second_raw * push.factor).clamp(0.0, push.peak);
        unsafe {
            *shared_in.index_unchecked_mut(second as usize) = second_scaled;
        }
    }

    workgroup_memory_barrier_with_group_sync();

    if gid.x >= push.width || gid.y >= push.height {
        return;
    }

    let col = (lid.x + 1) as usize;
    let row = (lid.y + 1) as usize;
    let mut best = unsafe { *shared_in.index_unchecked(row * 18 + col) };

    for step_y in 0..3u32 {
        let offset_y = step_y as i32 - 1;
        let row_base = (row + step_y as usize - 1) * 18;
        for step_x in 0..3u32 {
            let offset_x = step_x as i32 - 1;
            if in_shape(shape, offset_x, offset_y) {
                let value = unsafe { *shared_in.index_unchecked(row_base + col + step_x as usize - 1) };
                best = if maximum != 0 {
                    best.max(value)
                } else {
                    best.min(value)
                };
            }
        }
    }

    let slot = (gid.y * push.width + gid.x) as usize;
    unsafe {
        *output.index_unchecked_mut(slot) = best;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup tile and storage buffers explicitly"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn outside_box_scale_merge(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &OutsideBoxScaleMergePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] large: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] strong: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] shrink: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] clip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] sharpened: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] output: &mut [f32],
    #[spirv(workgroup)] shared_band: &mut [f32; 18 * 18],
) {
    let base_x = (wg_id.x * 16) as i32 - 1;
    let base_y = (wg_id.y * 16) as i32 - 1;
    let local_index = lid.y * 16 + lid.x;

    let first_row = local_index / 18;
    let first_col = local_index % 18;
    let first_x = mirror_index(base_x + first_col as i32, push.width);
    let first_y = mirror_index(base_y + first_row as i32, push.height);
    let first_src = (first_y * push.width + first_x) as usize;
    let first_large = unsafe { *large.index_unchecked(first_src) };
    let first_strong = unsafe { *strong.index_unchecked(first_src) };
    let first_shrink = unsafe { *shrink.index_unchecked(first_src) };
    let first_band = outside_sample(
        first_large,
        first_strong,
        first_shrink,
        push.excl,
        push.edgeproc,
        push.peak,
    );
    unsafe {
        *shared_band.index_unchecked_mut(local_index as usize) = first_band;
    }

    let second = local_index + 256;
    if second < 18 * 18 {
        let second_row = second / 18;
        let second_col = second % 18;
        let second_x = mirror_index(base_x + second_col as i32, push.width);
        let second_y = mirror_index(base_y + second_row as i32, push.height);
        let second_src = (second_y * push.width + second_x) as usize;
        let second_large = unsafe { *large.index_unchecked(second_src) };
        let second_strong = unsafe { *strong.index_unchecked(second_src) };
        let second_shrink = unsafe { *shrink.index_unchecked(second_src) };
        let second_band = outside_sample(
            second_large,
            second_strong,
            second_shrink,
            push.excl,
            push.edgeproc,
            push.peak,
        );
        unsafe {
            *shared_band.index_unchecked_mut(second as usize) = second_band;
        }
    }

    workgroup_memory_barrier_with_group_sync();

    if gid.x >= push.width || gid.y >= push.height {
        return;
    }

    let blurred = box_3x3_from_tile(shared_band, lid.x + 1, lid.y + 1);
    let mask = (blurred * 2.0).clamp(0.0, push.peak);
    let slot = (gid.y * push.width + gid.x) as usize;
    let clip_value = unsafe { *clip.index_unchecked(slot) };
    let sharp_value = unsafe { *sharpened.index_unchecked(slot) };
    let merged = clip_value + (sharp_value - clip_value) * mask / push.peak;

    unsafe {
        *output.index_unchecked_mut(slot) = merged;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup tile and storage buffers explicitly"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn repair1_contrasharpen(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &RepairContrasharpenPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] dehaloed: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] blurred: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] first: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] clip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] output: &mut [f32],
    #[spirv(workgroup)] shared_first: &mut [f32; 18 * 18],
) {
    load_tile_18x18(first, push.width, push.height, wg_id, lid, shared_first);
    workgroup_memory_barrier_with_group_sync();

    if gid.x >= push.width || gid.y >= push.height {
        return;
    }

    let slot = (gid.y * push.width + gid.x) as usize;
    let smoothed = unsafe { *dehaloed.index_unchecked(slot) };
    let blurred_value = unsafe { *blurred.index_unchecked(slot) };
    let clip_value = unsafe { *clip.index_unchecked(slot) };
    let repaired_value = repair_mode1_from_tile(
        blurred_value,
        shared_first,
        lid.x + 1,
        lid.y + 1,
        gid.x,
        gid.y,
        push.width,
        push.height,
    );

    let detail = (blurred_value - repaired_value) * 2.49 * push.level;
    let removed = clip_value - smoothed;
    let restored = if detail * removed < 0.0 {
        0.0
    } else if detail.abs() < removed.abs() {
        detail
    } else {
        removed
    };

    unsafe {
        *output.index_unchecked_mut(slot) = smoothed + restored;
    }
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "internal shader helper")]
fn repair_mode1_from_tile_20x20(
    clip_value: f32,
    ref_tile: &[f32; 20 * 20],
    lx: u32,
    ly: u32,
    gx: u32,
    gy: u32,
    width: u32,
    height: u32,
) -> f32 {
    if gx == 0 || gy == 0 || gx + 1 == width || gy + 1 == height {
        return clip_value;
    }

    let col = lx as usize;
    let row = ly as usize;
    let mut lowest = unsafe { *ref_tile.index_unchecked(row * 20 + col) };
    let mut highest = lowest;

    for step_y in 0..3usize {
        let row_base = (row + step_y - 1) * 20;
        for step_x in 0..3usize {
            let neighbour = unsafe { *ref_tile.index_unchecked(row_base + col + step_x - 1) };
            lowest = lowest.min(neighbour);
            highest = highest.max(neighbour);
        }
    }

    clip_value.clamp(lowest, highest)
}

#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup tile, spec constants, and storage buffers explicitly"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn extreme_5x5_lds(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &ScaledExtremePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(workgroup)] shared_in: &mut [f32; 20 * 20],
    #[spirv(spec_constant(id = 0, default = 0))] octagon: u32,
    #[spirv(spec_constant(id = 1, default = 0))] maximum: u32,
    #[spirv(spec_constant(id = 2, default = 0))] scaled: u32,
) {
    let base_x = (wg_id.x * 16) as i32 - 2;
    let base_y = (wg_id.y * 16) as i32 - 2;
    let local_index = lid.y * 16 + lid.x;

    let first_row = local_index / 20;
    let first_col = local_index % 20;
    let first_x = mirror_index(base_x + first_col as i32, push.width);
    let first_y = mirror_index(base_y + first_row as i32, push.height);
    let first_raw = unsafe { *input.index_unchecked((first_y * push.width + first_x) as usize) };
    let first_val = if scaled != 0 {
        (first_raw * push.factor).clamp(0.0, push.peak)
    } else {
        first_raw
    };
    unsafe {
        *shared_in.index_unchecked_mut(local_index as usize) = first_val;
    }

    let second = local_index + 256;
    if second < 20 * 20 {
        let second_row = second / 20;
        let second_col = second % 20;
        let second_x = mirror_index(base_x + second_col as i32, push.width);
        let second_y = mirror_index(base_y + second_row as i32, push.height);
        let second_raw = unsafe { *input.index_unchecked((second_y * push.width + second_x) as usize) };
        let second_val = if scaled != 0 {
            (second_raw * push.factor).clamp(0.0, push.peak)
        } else {
            second_raw
        };
        unsafe {
            *shared_in.index_unchecked_mut(second as usize) = second_val;
        }
    }

    workgroup_memory_barrier_with_group_sync();

    if gid.x >= push.width || gid.y >= push.height {
        return;
    }

    let col = lid.x as usize;
    let row = lid.y as usize;
    let mut best = unsafe { *shared_in.index_unchecked((row + 2) * 20 + (col + 2)) };

    for step_y in 0..5usize {
        let row_base = (row + step_y) * 20;
        let edge_y = step_y == 0 || step_y == 4;
        for step_x in 0..5usize {
            let corner = edge_y && (step_x == 0 || step_x == 4);
            if octagon == 0 || !corner {
                let value = unsafe { *shared_in.index_unchecked(row_base + col + step_x) };
                best = if maximum != 0 {
                    best.max(value)
                } else {
                    best.min(value)
                };
            }
        }
    }

    let slot = (gid.y * push.width + gid.x) as usize;
    unsafe {
        *output.index_unchecked_mut(slot) = best;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup tiles and storage buffers explicitly"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn shrink_blur_5x5_lds(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &PlanePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(workgroup)] shared_in: &mut [f32; 20 * 20],
    #[spirv(workgroup)] shared_horiz: &mut [f32; 20 * 16],
) {
    load_tile_20x20(input, push.width, push.height, wg_id, lid, shared_in);
    workgroup_memory_barrier_with_group_sync();

    let col = lid.x as usize;
    let row0 = lid.y as usize;
    let base0 = row0 * 20 + col;
    let s0 = unsafe { *shared_in.index_unchecked(base0) };
    let s1 = unsafe { *shared_in.index_unchecked(base0 + 1) };
    let s2 = unsafe { *shared_in.index_unchecked(base0 + 2) };
    let s3 = unsafe { *shared_in.index_unchecked(base0 + 3) };
    let s4 = unsafe { *shared_in.index_unchecked(base0 + 4) };
    let h0 = (s0 + 2.0 * s1 + 3.0 * s2 + 2.0 * s3 + s4) * (1.0 / 9.0);
    unsafe {
        *shared_horiz.index_unchecked_mut(row0 * 16 + col) = h0;
    }

    if lid.y < 4 {
        let row1 = (lid.y + 16) as usize;
        let base1 = row1 * 20 + col;
        let t0 = unsafe { *shared_in.index_unchecked(base1) };
        let t1 = unsafe { *shared_in.index_unchecked(base1 + 1) };
        let t2 = unsafe { *shared_in.index_unchecked(base1 + 2) };
        let t3 = unsafe { *shared_in.index_unchecked(base1 + 3) };
        let t4 = unsafe { *shared_in.index_unchecked(base1 + 4) };
        let h1 = (t0 + 2.0 * t1 + 3.0 * t2 + 2.0 * t3 + t4) * (1.0 / 9.0);
        unsafe {
            *shared_horiz.index_unchecked_mut(row1 * 16 + col) = h1;
        }
    }

    workgroup_memory_barrier_with_group_sync();

    if gid.x >= push.width || gid.y >= push.height {
        return;
    }

    let v0 = unsafe { *shared_horiz.index_unchecked(row0 * 16 + col) };
    let v1 = unsafe { *shared_horiz.index_unchecked((row0 + 1) * 16 + col) };
    let v2 = unsafe { *shared_horiz.index_unchecked((row0 + 2) * 16 + col) };
    let v3 = unsafe { *shared_horiz.index_unchecked((row0 + 3) * 16 + col) };
    let v4 = unsafe { *shared_horiz.index_unchecked((row0 + 4) * 16 + col) };
    let result = (v0 + 2.0 * v1 + 3.0 * v2 + 2.0 * v3 + v4) * (1.0 / 9.0);

    let slot = (gid.y * push.width + gid.x) as usize;
    unsafe {
        *output.index_unchecked_mut(slot) = result;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup tiles and storage buffers explicitly"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn repair1_double_contra_lds(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &RepairContrasharpenPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] dehaloed: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] blurred: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] median_plane: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] clip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] output: &mut [f32],
    #[spirv(workgroup)] shared_median: &mut [f32; 20 * 20],
    #[spirv(workgroup)] shared_first: &mut [f32; 18 * 18],
) {
    load_tile_20x20(median_plane, push.width, push.height, wg_id, lid, shared_median);
    workgroup_memory_barrier_with_group_sync();

    let base_x = (wg_id.x * 16) as i32 - 1;
    let base_y = (wg_id.y * 16) as i32 - 1;
    let local_index = lid.y * 16 + lid.x;

    let first_row = local_index / 18;
    let first_col = local_index % 18;
    let first_x = mirror_index(base_x + first_col as i32, push.width);
    let first_y = mirror_index(base_y + first_row as i32, push.height);
    let first_blurred = unsafe { *blurred.index_unchecked((first_y * push.width + first_x) as usize) };
    let first_val = repair_mode1_from_tile_20x20(
        first_blurred,
        shared_median,
        first_col + 1,
        first_row + 1,
        first_x,
        first_y,
        push.width,
        push.height,
    );
    unsafe {
        *shared_first.index_unchecked_mut(local_index as usize) = first_val;
    }

    let second = local_index + 256;
    if second < 18 * 18 {
        let second_row = second / 18;
        let second_col = second % 18;
        let second_x = mirror_index(base_x + second_col as i32, push.width);
        let second_y = mirror_index(base_y + second_row as i32, push.height);
        let second_blurred = unsafe { *blurred.index_unchecked((second_y * push.width + second_x) as usize) };
        let second_val = repair_mode1_from_tile_20x20(
            second_blurred,
            shared_median,
            second_col + 1,
            second_row + 1,
            second_x,
            second_y,
            push.width,
            push.height,
        );
        unsafe {
            *shared_first.index_unchecked_mut(second as usize) = second_val;
        }
    }

    workgroup_memory_barrier_with_group_sync();

    if gid.x >= push.width || gid.y >= push.height {
        return;
    }

    let slot = (gid.y * push.width + gid.x) as usize;
    let smoothed = unsafe { *dehaloed.index_unchecked(slot) };
    let blurred_value = unsafe { *blurred.index_unchecked(slot) };
    let clip_value = unsafe { *clip.index_unchecked(slot) };
    let repaired_value = repair_mode1_from_tile(
        blurred_value,
        shared_first,
        lid.x + 1,
        lid.y + 1,
        gid.x,
        gid.y,
        push.width,
        push.height,
    );

    let detail = (blurred_value - repaired_value) * 2.49 * push.level;
    let removed = clip_value - smoothed;
    let restored = if detail * removed < 0.0 {
        0.0
    } else if detail.abs() < removed.abs() {
        detail
    } else {
        removed
    };

    unsafe {
        *output.index_unchecked_mut(slot) = smoothed + restored;
    }
}
