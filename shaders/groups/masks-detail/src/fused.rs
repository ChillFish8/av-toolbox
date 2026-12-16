use av_toolbox_shader_common::border::mirror_index;
use av_toolbox_shader_common::coords::{in_bounds, linear_id_2d, plane_index};
use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::UVec3;
use spirv_std::spirv;

const TILE_18: u32 = 18;
const TILE_20: u32 = 20;
const TILE_22: u32 = 22;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct PlanePush {
    pub width: u32,
    pub height: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct PrewittFusedPush {
    pub width: u32,
    pub height: u32,
    pub peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct BinarizeAddPush {
    pub samples: u32,
    pub row_stride: u32,
    pub detail_threshold: f32,
    pub lines_threshold: f32,
    pub has_detail_brz: u32,
    pub has_lines_brz: u32,
    pub peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct RangeEllipsePush {
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub shape_bits: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct KirschJoinPush {
    pub width: u32,
    pub height: u32,
    pub range_threshold: f32,
    pub edge_threshold: f32,
    pub peak: f32,
}

#[inline(always)]
fn spread_from_tile<const N: usize>(
    tile: &[f32; N],
    stride: u32,
    centre_x: u32,
    centre_y: u32,
    inflate: bool,
) -> f32 {
    let row_above = (centre_y - 1) * stride;
    let row_mid = centre_y * stride;
    let row_below = (centre_y + 1) * stride;

    let top_left = unsafe { *tile.index_unchecked((row_above + centre_x - 1) as usize) };
    let top = unsafe { *tile.index_unchecked((row_above + centre_x) as usize) };
    let top_right = unsafe { *tile.index_unchecked((row_above + centre_x + 1) as usize) };
    let left = unsafe { *tile.index_unchecked((row_mid + centre_x - 1) as usize) };
    let centre = unsafe { *tile.index_unchecked((row_mid + centre_x) as usize) };
    let right = unsafe { *tile.index_unchecked((row_mid + centre_x + 1) as usize) };
    let bottom_left = unsafe { *tile.index_unchecked((row_below + centre_x - 1) as usize) };
    let bottom = unsafe { *tile.index_unchecked((row_below + centre_x) as usize) };
    let bottom_right = unsafe { *tile.index_unchecked((row_below + centre_x + 1) as usize) };

    let total = top_left + top + top_right + left + right + bottom_left + bottom + bottom_right;
    let mean = total / 8.0f32;
    if inflate {
        mean.max(centre)
    } else {
        mean.min(centre)
    }
}

#[inline(always)]
fn extreme_from_tile<const N: usize>(
    tile: &[f32; N],
    stride: u32,
    centre_x: u32,
    centre_y: u32,
    plus: bool,
    maximum: bool,
) -> f32 {
    let row_above = (centre_y - 1) * stride;
    let row_mid = centre_y * stride;
    let row_below = (centre_y + 1) * stride;

    let top = unsafe { *tile.index_unchecked((row_above + centre_x) as usize) };
    let left = unsafe { *tile.index_unchecked((row_mid + centre_x - 1) as usize) };
    let centre = unsafe { *tile.index_unchecked((row_mid + centre_x) as usize) };
    let right = unsafe { *tile.index_unchecked((row_mid + centre_x + 1) as usize) };
    let bottom = unsafe { *tile.index_unchecked((row_below + centre_x) as usize) };

    let mut best = if maximum {
        centre.max(top).max(left).max(right).max(bottom)
    } else {
        centre.min(top).min(left).min(right).min(bottom)
    };

    if !plus {
        let top_left = unsafe { *tile.index_unchecked((row_above + centre_x - 1) as usize) };
        let top_right = unsafe { *tile.index_unchecked((row_above + centre_x + 1) as usize) };
        let bottom_left = unsafe { *tile.index_unchecked((row_below + centre_x - 1) as usize) };
        let bottom_right = unsafe { *tile.index_unchecked((row_below + centre_x + 1) as usize) };

        best = if maximum {
            best.max(top_left)
                .max(top_right)
                .max(bottom_left)
                .max(bottom_right)
        } else {
            best.min(top_left)
                .min(top_right)
                .min(bottom_left)
                .min(bottom_right)
        };
    }

    best
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "8-neighbour ring lookup helper")]
fn ring_value(
    top_left: f32,
    top: f32,
    top_right: f32,
    right: f32,
    bottom_right: f32,
    bottom: f32,
    bottom_left: f32,
    left: f32,
    slot: u32,
) -> f32 {
    if slot == 0 {
        top_left
    } else if slot == 1 {
        top
    } else if slot == 2 {
        top_right
    } else if slot == 3 {
        right
    } else if slot == 4 {
        bottom_right
    } else if slot == 5 {
        bottom
    } else if slot == 6 {
        bottom_left
    } else {
        left
    }
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "8-neighbour Kirsch operator")]
fn kirsch_magnitude(
    top_left: f32,
    top: f32,
    top_right: f32,
    right: f32,
    bottom_right: f32,
    bottom: f32,
    bottom_left: f32,
    left: f32,
) -> f32 {
    let ring_total = top_left + top + top_right + right + bottom_right + bottom + bottom_left + left;
    let mut strongest = 0.0f32;

    let mut start = 0u32;
    while start < 8 {
        let second_slot = (start + 1) & 7;
        let third_slot = (start + 2) & 7;
        let first = ring_value(
            top_left,
            top,
            top_right,
            right,
            bottom_right,
            bottom,
            bottom_left,
            left,
            start,
        );
        let second = ring_value(
            top_left,
            top,
            top_right,
            right,
            bottom_right,
            bottom,
            bottom_left,
            left,
            second_slot,
        );
        let third = ring_value(
            top_left,
            top,
            top_right,
            right,
            bottom_right,
            bottom,
            bottom_left,
            left,
            third_slot,
        );
        let run = first + second + third;
        let value = 8.0 * run - 3.0 * ring_total;
        strongest = strongest.max(value.abs());
        start += 1;
    }

    strongest
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point bindings and LDS"
)]
pub fn excess_deflate_fused(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(push_constant)] push: &PlanePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] guided: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] luma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
    #[spirv(workgroup)] tile: &mut [f32; (TILE_18 * TILE_18) as usize],
) {
    let origin_x = (workgroup_id.x * 16) as i32 - 1;
    let origin_y = (workgroup_id.y * 16) as i32 - 1;
    let mut load_index = local_id.y * 16 + local_id.x;

    while load_index < TILE_18 * TILE_18 {
        let ty = load_index / TILE_18;
        let tx = load_index % TILE_18;
        let src_x = mirror_index(origin_x + tx as i32, push.width);
        let src_y = mirror_index(origin_y + ty as i32, push.height);
        let src_index = plane_index(src_x, src_y, push.width);
        let guided_val = unsafe { *guided.index_unchecked(src_index) };
        let luma_val = unsafe { *luma.index_unchecked(src_index) };

        unsafe {
            *tile.index_unchecked_mut(load_index as usize) = (guided_val - luma_val).max(0.0);
        }

        load_index += 256;
    }

    workgroup_memory_barrier_with_group_sync();

    if !in_bounds(global_id.x, global_id.y, push.width, push.height) {
        return;
    }

    let deflated = spread_from_tile(tile, TILE_18, local_id.x + 1, local_id.y + 1, false);
    let out_index = plane_index(global_id.x, global_id.y, push.width);
    unsafe {
        *output.index_unchecked_mut(out_index) = deflated;
    }
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point bindings and LDS"
)]
pub fn inflate_2x_fused(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(push_constant)] push: &PlanePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(workgroup)] tile_a: &mut [f32; (TILE_20 * TILE_20) as usize],
    #[spirv(workgroup)] tile_b: &mut [f32; (TILE_18 * TILE_18) as usize],
) {
    let origin_x = (workgroup_id.x * 16) as i32 - 2;
    let origin_y = (workgroup_id.y * 16) as i32 - 2;
    let local_linear = local_id.y * 16 + local_id.x;

    let mut load_index = local_linear;
    while load_index < TILE_20 * TILE_20 {
        let ty = load_index / TILE_20;
        let tx = load_index % TILE_20;
        let src_x = mirror_index(origin_x + tx as i32, push.width);
        let src_y = mirror_index(origin_y + ty as i32, push.height);
        let src_index = plane_index(src_x, src_y, push.width);
        let sample = unsafe { *input.index_unchecked(src_index) };

        unsafe {
            *tile_a.index_unchecked_mut(load_index as usize) = sample;
        }

        load_index += 256;
    }

    workgroup_memory_barrier_with_group_sync();

    let mut pass_index = local_linear;
    while pass_index < TILE_18 * TILE_18 {
        let ty = pass_index / TILE_18;
        let tx = pass_index % TILE_18;
        let inflated = spread_from_tile(tile_a, TILE_20, tx + 1, ty + 1, true);

        unsafe {
            *tile_b.index_unchecked_mut(pass_index as usize) = inflated;
        }

        pass_index += 256;
    }

    workgroup_memory_barrier_with_group_sync();

    if !in_bounds(global_id.x, global_id.y, push.width, push.height) {
        return;
    }

    let final_val = spread_from_tile(tile_b, TILE_18, local_id.x + 1, local_id.y + 1, true);
    let out_index = plane_index(global_id.x, global_id.y, push.width);
    unsafe {
        *output.index_unchecked_mut(out_index) = final_val;
    }
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point bindings and LDS"
)]
pub fn prewitt_deflate_inflate_fused(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(push_constant)] push: &PrewittFusedPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] luma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(workgroup)] tile_a: &mut [f32; (TILE_22 * TILE_22) as usize],
    #[spirv(workgroup)] tile_b: &mut [f32; (TILE_20 * TILE_20) as usize],
) {
    let origin_x = (workgroup_id.x * 16) as i32 - 3;
    let origin_y = (workgroup_id.y * 16) as i32 - 3;
    let local_linear = local_id.y * 16 + local_id.x;

    let mut load_index = local_linear;
    while load_index < TILE_22 * TILE_22 {
        let ty = load_index / TILE_22;
        let tx = load_index % TILE_22;
        let src_x = mirror_index(origin_x + tx as i32, push.width);
        let src_y = mirror_index(origin_y + ty as i32, push.height);
        let src_index = plane_index(src_x, src_y, push.width);
        let sample = unsafe { *luma.index_unchecked(src_index) };

        unsafe {
            *tile_a.index_unchecked_mut(load_index as usize) = sample;
        }

        load_index += 256;
    }

    workgroup_memory_barrier_with_group_sync();

    let mut prewitt_index = local_linear;
    while prewitt_index < TILE_20 * TILE_20 {
        let py = prewitt_index / TILE_20;
        let px = prewitt_index % TILE_20;
        let row_above = py * TILE_22;
        let row_mid = (py + 1) * TILE_22;
        let row_below = (py + 2) * TILE_22;

        let top_left = unsafe { *tile_a.index_unchecked((row_above + px) as usize) };
        let top = unsafe { *tile_a.index_unchecked((row_above + px + 1) as usize) };
        let top_right = unsafe { *tile_a.index_unchecked((row_above + px + 2) as usize) };
        let left = unsafe { *tile_a.index_unchecked((row_mid + px) as usize) };
        let right = unsafe { *tile_a.index_unchecked((row_mid + px + 2) as usize) };
        let bottom_left = unsafe { *tile_a.index_unchecked((row_below + px) as usize) };
        let bottom = unsafe { *tile_a.index_unchecked((row_below + px + 1) as usize) };
        let bottom_right = unsafe { *tile_a.index_unchecked((row_below + px + 2) as usize) };

        let gx = top_left + left + bottom_left - top_right - right - bottom_right;
        let gy = top_left + top + top_right - bottom_left - bottom - bottom_right;
        let magnitude = (gx * gx + gy * gy).sqrt().clamp(0.0, push.peak);

        unsafe {
            *tile_b.index_unchecked_mut(prewitt_index as usize) = magnitude;
        }

        prewitt_index += 256;
    }

    workgroup_memory_barrier_with_group_sync();

    let mut deflate_index = local_linear;
    while deflate_index < TILE_18 * TILE_18 {
        let dy = deflate_index / TILE_18;
        let dx = deflate_index % TILE_18;
        let deflated = spread_from_tile(tile_b, TILE_20, dx + 1, dy + 1, false);

        unsafe {
            *tile_a.index_unchecked_mut(deflate_index as usize) = deflated;
        }

        deflate_index += 256;
    }

    workgroup_memory_barrier_with_group_sync();

    if !in_bounds(global_id.x, global_id.y, push.width, push.height) {
        return;
    }

    let inflated = spread_from_tile(tile_a, TILE_18, local_id.x + 1, local_id.y + 1, true);
    let out_index = plane_index(global_id.x, global_id.y, push.width);
    unsafe {
        *output.index_unchecked_mut(out_index) = inflated;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn binarize_add_capped_fused(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &BinarizeAddPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] detail: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] lines: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let raw_detail = unsafe { *detail.index_unchecked(index as usize) };
    let detail_value = if push.has_detail_brz != 0 {
        if raw_detail < push.detail_threshold {
            0.0
        } else {
            push.peak
        }
    } else {
        raw_detail
    };

    let raw_lines = unsafe { *lines.index_unchecked(index as usize) };
    let lines_value = if push.has_lines_brz != 0 {
        if raw_lines < push.lines_threshold {
            0.0
        } else {
            push.peak
        }
    } else {
        raw_lines
    };

    unsafe {
        *output.index_unchecked_mut(index as usize) = (detail_value + lines_value).min(push.peak);
    }
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point bindings and LDS"
)]
pub fn range_ellipse_fused(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(push_constant)] push: &RangeEllipsePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(workgroup)] max_a: &mut [f32; (TILE_22 * TILE_22) as usize],
    #[spirv(workgroup)] max_b: &mut [f32; (TILE_20 * TILE_20) as usize],
    #[spirv(workgroup)] min_a: &mut [f32; (TILE_22 * TILE_22) as usize],
    #[spirv(workgroup)] min_b: &mut [f32; (TILE_20 * TILE_20) as usize],
) {
    let load_side = 16 + 2 * push.steps;
    let load_elements = load_side * load_side;
    let origin_x = (workgroup_id.x * 16) as i32 - push.steps as i32;
    let origin_y = (workgroup_id.y * 16) as i32 - push.steps as i32;
    let local_linear = local_id.y * 16 + local_id.x;

    let mut load_index = local_linear;
    while load_index < load_elements {
        let ty = load_index / load_side;
        let tx = load_index % load_side;
        let src_x = mirror_index(origin_x + tx as i32, push.width);
        let src_y = mirror_index(origin_y + ty as i32, push.height);
        let src_index = plane_index(src_x, src_y, push.width);
        let sample = unsafe { *input.index_unchecked(src_index) };

        unsafe {
            *max_a.index_unchecked_mut(load_index as usize) = sample;
            *min_a.index_unchecked_mut(load_index as usize) = sample;
        }

        load_index += 256;
    }

    workgroup_memory_barrier_with_group_sync();

    let mut step = 0u32;
    let last_step = push.steps - 1;
    while step < last_step {
        let in_side = load_side - 2 * step;
        let out_side = in_side - 2;
        let out_elements = out_side * out_side;
        let plus = ((push.shape_bits >> step) & 1) != 0;

        let mut pass_index = local_linear;
        while pass_index < out_elements {
            let oy = pass_index / out_side;
            let ox = pass_index % out_side;

            if (step & 1) == 0 {
                let next_max = extreme_from_tile(max_a, in_side, ox + 1, oy + 1, plus, true);
                let next_min = extreme_from_tile(min_a, in_side, ox + 1, oy + 1, plus, false);

                unsafe {
                    *max_b.index_unchecked_mut(pass_index as usize) = next_max;
                    *min_b.index_unchecked_mut(pass_index as usize) = next_min;
                }
            } else {
                let next_max = extreme_from_tile(max_b, in_side, ox + 1, oy + 1, plus, true);
                let next_min = extreme_from_tile(min_b, in_side, ox + 1, oy + 1, plus, false);

                unsafe {
                    *max_a.index_unchecked_mut(pass_index as usize) = next_max;
                    *min_a.index_unchecked_mut(pass_index as usize) = next_min;
                }
            }

            pass_index += 256;
        }

        workgroup_memory_barrier_with_group_sync();
        step += 1;
    }

    if !in_bounds(global_id.x, global_id.y, push.width, push.height) {
        return;
    }

    let final_plus = ((push.shape_bits >> last_step) & 1) != 0;
    let (final_max, final_min) = if (last_step & 1) == 0 {
        let max_val = extreme_from_tile(max_a, TILE_18, local_id.x + 1, local_id.y + 1, final_plus, true);
        let min_val = extreme_from_tile(min_a, TILE_18, local_id.x + 1, local_id.y + 1, final_plus, false);
        (max_val, min_val)
    } else {
        let max_val = extreme_from_tile(max_b, TILE_18, local_id.x + 1, local_id.y + 1, final_plus, true);
        let min_val = extreme_from_tile(min_b, TILE_18, local_id.x + 1, local_id.y + 1, final_plus, false);
        (max_val, min_val)
    };

    let out_index = plane_index(global_id.x, global_id.y, push.width);
    unsafe {
        *output.index_unchecked_mut(out_index) = final_max - final_min;
    }
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point bindings and LDS"
)]
pub fn kirsch_binarize_join_fused(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(push_constant)] push: &KirschJoinPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] base: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] range: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
    #[spirv(workgroup)] tile: &mut [f32; (TILE_18 * TILE_18) as usize],
) {
    let origin_x = (workgroup_id.x * 16) as i32 - 1;
    let origin_y = (workgroup_id.y * 16) as i32 - 1;
    let mut load_index = local_id.y * 16 + local_id.x;

    while load_index < TILE_18 * TILE_18 {
        let ty = load_index / TILE_18;
        let tx = load_index % TILE_18;
        let src_x = mirror_index(origin_x + tx as i32, push.width);
        let src_y = mirror_index(origin_y + ty as i32, push.height);
        let src_index = plane_index(src_x, src_y, push.width);
        let sample = unsafe { *base.index_unchecked(src_index) };

        unsafe {
            *tile.index_unchecked_mut(load_index as usize) = sample;
        }

        load_index += 256;
    }

    workgroup_memory_barrier_with_group_sync();

    if !in_bounds(global_id.x, global_id.y, push.width, push.height) {
        return;
    }

    let cx = local_id.x + 1;
    let cy = local_id.y + 1;
    let row_above = (cy - 1) * TILE_18;
    let row_mid = cy * TILE_18;
    let row_below = (cy + 1) * TILE_18;

    let top_left = unsafe { *tile.index_unchecked((row_above + cx - 1) as usize) };
    let top = unsafe { *tile.index_unchecked((row_above + cx) as usize) };
    let top_right = unsafe { *tile.index_unchecked((row_above + cx + 1) as usize) };
    let left = unsafe { *tile.index_unchecked((row_mid + cx - 1) as usize) };
    let right = unsafe { *tile.index_unchecked((row_mid + cx + 1) as usize) };
    let bottom_left = unsafe { *tile.index_unchecked((row_below + cx - 1) as usize) };
    let bottom = unsafe { *tile.index_unchecked((row_below + cx) as usize) };
    let bottom_right = unsafe { *tile.index_unchecked((row_below + cx + 1) as usize) };

    let kirsch = kirsch_magnitude(
        top_left,
        top,
        top_right,
        right,
        bottom_right,
        bottom,
        bottom_left,
        left,
    )
    .clamp(0.0, push.peak);

    let out_index = plane_index(global_id.x, global_id.y, push.width);
    let range_value = unsafe { *range.index_unchecked(out_index) };

    let range_bin = if range_value < push.range_threshold {
        0.0
    } else {
        push.peak
    };
    let edge_bin = if kirsch < push.edge_threshold {
        0.0
    } else {
        push.peak
    };

    unsafe {
        *output.index_unchecked_mut(out_index) = range_bin.max(edge_bin);
    }
}
