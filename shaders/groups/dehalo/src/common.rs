use av_toolbox_shader_common::border::mirror_index;
use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct LinearPush {
    pub samples: u32,
    pub row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct PlanePush {
    pub width: u32,
    pub height: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct MergeMaskedPush {
    pub samples: u32,
    pub row_stride: u32,
    pub peak: f32,
}

#[inline(always)]
pub fn load_tile_18x18(
    input: &[f32],
    width: u32,
    height: u32,
    wg_id: UVec3,
    lid: UVec3,
    tile: &mut [f32; 18 * 18],
) {
    let base_x = (wg_id.x * 16) as i32 - 1;
    let base_y = (wg_id.y * 16) as i32 - 1;
    let local_index = lid.y * 16 + lid.x;

    let first_row = local_index / 18;
    let first_col = local_index % 18;
    let first_x = mirror_index(base_x + first_col as i32, width);
    let first_y = mirror_index(base_y + first_row as i32, height);
    let first_src = (first_y * width + first_x) as usize;
    unsafe {
        *tile.index_unchecked_mut(local_index as usize) = *input.index_unchecked(first_src);
    }

    let second = local_index + 256;
    if second < 18 * 18 {
        let second_row = second / 18;
        let second_col = second % 18;
        let second_x = mirror_index(base_x + second_col as i32, width);
        let second_y = mirror_index(base_y + second_row as i32, height);
        let second_src = (second_y * width + second_x) as usize;
        unsafe {
            *tile.index_unchecked_mut(second as usize) = *input.index_unchecked(second_src);
        }
    }
}

#[inline(always)]
pub fn load_tile_20x20(
    input: &[f32],
    width: u32,
    height: u32,
    wg_id: UVec3,
    lid: UVec3,
    tile: &mut [f32; 20 * 20],
) {
    let base_x = (wg_id.x * 16) as i32 - 2;
    let base_y = (wg_id.y * 16) as i32 - 2;
    let local_index = lid.y * 16 + lid.x;

    let first_row = local_index / 20;
    let first_col = local_index % 20;
    let first_x = mirror_index(base_x + first_col as i32, width);
    let first_y = mirror_index(base_y + first_row as i32, height);
    let first_src = (first_y * width + first_x) as usize;
    unsafe {
        *tile.index_unchecked_mut(local_index as usize) = *input.index_unchecked(first_src);
    }

    let second = local_index + 256;
    if second < 20 * 20 {
        let second_row = second / 20;
        let second_col = second % 20;
        let second_x = mirror_index(base_x + second_col as i32, width);
        let second_y = mirror_index(base_y + second_row as i32, height);
        let second_src = (second_y * width + second_x) as usize;
        unsafe {
            *tile.index_unchecked_mut(second as usize) = *input.index_unchecked(second_src);
        }
    }
}

#[inline(always)]
pub fn prewitt_4dir_from_tile<const STRIDE: usize, const N: usize>(
    tile: &[f32; N],
    lx: u32,
    ly: u32,
    peak: f32,
) -> f32 {
    let col = lx as usize;
    let row = ly as usize;
    let above = (row - 1) * STRIDE;
    let mid = row * STRIDE;
    let below = (row + 1) * STRIDE;

    let top_left = unsafe { *tile.index_unchecked(above + col - 1) };
    let top = unsafe { *tile.index_unchecked(above + col) };
    let top_right = unsafe { *tile.index_unchecked(above + col + 1) };
    let left = unsafe { *tile.index_unchecked(mid + col - 1) };
    let right = unsafe { *tile.index_unchecked(mid + col + 1) };
    let bottom_left = unsafe { *tile.index_unchecked(below + col - 1) };
    let bottom = unsafe { *tile.index_unchecked(below + col) };
    let bottom_right = unsafe { *tile.index_unchecked(below + col + 1) };

    let diagonal = top_left + top + left - right - bottom - bottom_right;
    let vertical = top_left + top + top_right - bottom_left - bottom - bottom_right;
    let horizontal = top_left - top_right + left - right + bottom_left - bottom_right;
    let anti_diagonal = left - top - top_right - right + bottom_left + bottom;

    let first = diagonal.abs().max(vertical.abs());
    let second = horizontal.abs().max(anti_diagonal.abs());
    let strongest = first.max(second);

    strongest.min(peak)
}

#[inline(always)]
pub fn box_3x3_from_tile(tile: &[f32; 18 * 18], lx: u32, ly: u32) -> f32 {
    let col = lx as usize;
    let row = ly as usize;
    let above = (row - 1) * 18;
    let mid = row * 18;
    let below = (row + 1) * 18;

    let top_left = unsafe { *tile.index_unchecked(above + col - 1) };
    let top = unsafe { *tile.index_unchecked(above + col) };
    let top_right = unsafe { *tile.index_unchecked(above + col + 1) };
    let left = unsafe { *tile.index_unchecked(mid + col - 1) };
    let centre = unsafe { *tile.index_unchecked(mid + col) };
    let right = unsafe { *tile.index_unchecked(mid + col + 1) };
    let bottom_left = unsafe { *tile.index_unchecked(below + col - 1) };
    let bottom = unsafe { *tile.index_unchecked(below + col) };
    let bottom_right = unsafe { *tile.index_unchecked(below + col + 1) };

    let top_sum = top_left + top + top_right;
    let mid_sum = left + centre + right;
    let bottom_sum = bottom_left + bottom + bottom_right;

    (top_sum + mid_sum + bottom_sum) / 9.0
}

#[inline(always)]
pub fn binomial_3x3_from_tile(tile: &[f32; 18 * 18], lx: u32, ly: u32) -> f32 {
    let col = lx as usize;
    let row = ly as usize;
    let above = (row - 1) * 18;
    let mid = row * 18;
    let below = (row + 1) * 18;

    let top_left = unsafe { *tile.index_unchecked(above + col - 1) };
    let top = unsafe { *tile.index_unchecked(above + col) };
    let top_right = unsafe { *tile.index_unchecked(above + col + 1) };
    let left = unsafe { *tile.index_unchecked(mid + col - 1) };
    let centre = unsafe { *tile.index_unchecked(mid + col) };
    let right = unsafe { *tile.index_unchecked(mid + col + 1) };
    let bottom_left = unsafe { *tile.index_unchecked(below + col - 1) };
    let bottom = unsafe { *tile.index_unchecked(below + col) };
    let bottom_right = unsafe { *tile.index_unchecked(below + col + 1) };

    let top_sum = top_left + 2.0 * top + top_right;
    let mid_sum = left + 2.0 * centre + right;
    let bottom_sum = bottom_left + 2.0 * bottom + bottom_right;

    (top_sum + 2.0 * mid_sum + bottom_sum) / 16.0
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "internal shader helper")]
pub fn repair_mode1_from_tile(
    clip_value: f32,
    ref_tile: &[f32; 18 * 18],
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
    let mut lowest = unsafe { *ref_tile.index_unchecked(row * 18 + col) };
    let mut highest = lowest;

    for step_y in 0..3usize {
        let row_base = (row + step_y - 1) * 18;
        for step_x in 0..3usize {
            let neighbour = unsafe { *ref_tile.index_unchecked(row_base + col + step_x - 1) };
            lowest = lowest.min(neighbour);
            highest = highest.max(neighbour);
        }
    }

    clip_value.clamp(lowest, highest)
}

#[inline(always)]
fn sort_pair(first: &mut f32, second: &mut f32) {
    let low = first.min(*second);
    let high = first.max(*second);
    *first = low;
    *second = high;
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "internal shader helper")]
pub fn repair_mode13_from_tile(
    clip_value: f32,
    ref_tile: &[f32; 18 * 18],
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
    let above = (row - 1) * 18;
    let mid = row * 18;
    let below = (row + 1) * 18;

    let centre = unsafe { *ref_tile.index_unchecked(mid + col) };
    let mut s0 = unsafe { *ref_tile.index_unchecked(above + col - 1) };
    let mut s1 = unsafe { *ref_tile.index_unchecked(above + col) };
    let mut s2 = unsafe { *ref_tile.index_unchecked(above + col + 1) };
    let mut s3 = unsafe { *ref_tile.index_unchecked(mid + col - 1) };
    let mut s4 = unsafe { *ref_tile.index_unchecked(mid + col + 1) };
    let mut s5 = unsafe { *ref_tile.index_unchecked(below + col - 1) };
    let mut s6 = unsafe { *ref_tile.index_unchecked(below + col) };
    let mut s7 = unsafe { *ref_tile.index_unchecked(below + col + 1) };

    // Batcher odd-even mergesort network for 8 elements.
    sort_pair(&mut s0, &mut s1);
    sort_pair(&mut s2, &mut s3);
    sort_pair(&mut s4, &mut s5);
    sort_pair(&mut s6, &mut s7);

    sort_pair(&mut s0, &mut s2);
    sort_pair(&mut s1, &mut s3);
    sort_pair(&mut s4, &mut s6);
    sort_pair(&mut s5, &mut s7);

    sort_pair(&mut s1, &mut s2);
    sort_pair(&mut s5, &mut s6);

    sort_pair(&mut s0, &mut s4);
    sort_pair(&mut s1, &mut s5);
    sort_pair(&mut s2, &mut s6);
    sort_pair(&mut s3, &mut s7);

    sort_pair(&mut s2, &mut s4);
    sort_pair(&mut s3, &mut s5);

    sort_pair(&mut s1, &mut s2);
    sort_pair(&mut s3, &mut s4);
    sort_pair(&mut s5, &mut s6);

    let low = s2.min(centre);
    let high = s5.max(centre);

    clip_value.clamp(low, high)
}

#[inline(always)]
pub fn threshold_sample(value: f32, low: f32, high: f32, peak: f32, invert: u32) -> f32 {
    let clamped = if value < low {
        0.0
    } else if value > high {
        peak
    } else {
        value
    };

    if invert == 1 { peak - clamped } else { clamped }
}

#[inline(always)]
pub fn median_3x3_from_tile<const STRIDE: usize, const N: usize>(tile: &[f32; N], lx: u32, ly: u32) -> f32 {
    let col = lx as usize;
    let row = ly as usize;
    let above = (row - 1) * STRIDE;
    let mid = row * STRIDE;
    let below = (row + 1) * STRIDE;

    let mut v0 = unsafe { *tile.index_unchecked(above + col - 1) };
    let mut v1 = unsafe { *tile.index_unchecked(above + col) };
    let mut v2 = unsafe { *tile.index_unchecked(above + col + 1) };
    let mut v3 = unsafe { *tile.index_unchecked(mid + col - 1) };
    let mut v4 = unsafe { *tile.index_unchecked(mid + col) };
    let mut v5 = unsafe { *tile.index_unchecked(mid + col + 1) };
    let mut v6 = unsafe { *tile.index_unchecked(below + col - 1) };
    let mut v7 = unsafe { *tile.index_unchecked(below + col) };
    let mut v8 = unsafe { *tile.index_unchecked(below + col + 1) };

    sort_pair(&mut v1, &mut v2);
    sort_pair(&mut v4, &mut v5);
    sort_pair(&mut v7, &mut v8);
    sort_pair(&mut v0, &mut v1);
    sort_pair(&mut v3, &mut v4);
    sort_pair(&mut v6, &mut v7);
    sort_pair(&mut v1, &mut v2);
    sort_pair(&mut v4, &mut v5);
    sort_pair(&mut v7, &mut v8);
    sort_pair(&mut v0, &mut v3);
    sort_pair(&mut v5, &mut v8);
    sort_pair(&mut v4, &mut v7);
    sort_pair(&mut v3, &mut v6);
    sort_pair(&mut v1, &mut v4);
    sort_pair(&mut v2, &mut v5);
    sort_pair(&mut v4, &mut v7);
    sort_pair(&mut v4, &mut v2);
    sort_pair(&mut v6, &mut v4);
    sort_pair(&mut v4, &mut v2);

    v4
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn merge_masked(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &MergeMaskedPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] clip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] filtered: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] mask: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let slot = index as usize;
    let value = unsafe { *clip.index_unchecked(slot) };
    let target = unsafe { *filtered.index_unchecked(slot) };
    let weight = unsafe { *mask.index_unchecked(slot) };
    let change = target - value;
    let merged = value + change * weight / push.peak;

    unsafe {
        *output.index_unchecked_mut(slot) = merged;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn difference(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &LinearPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] first: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] second: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let slot = index as usize;
    let left = unsafe { *first.index_unchecked(slot) };
    let right = unsafe { *second.index_unchecked(slot) };

    unsafe {
        *output.index_unchecked_mut(slot) = left - right;
    }
}
