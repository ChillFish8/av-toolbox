use av_toolbox_shader_common::border::mirror_index;
use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

const UNITS_ACROSS: u32 = 32;
const UNITS_DOWN: u32 = 8;
const OUTPUTS_DOWN: u32 = 8;
const TILE_WIDTH: u32 = UNITS_ACROSS;
const TILE_HEIGHT: u32 = UNITS_DOWN * OUTPUTS_DOWN;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct MergePush {
    pub samples: u32,
    pub row_stride: u32,
    pub weight_peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ClampedMergePush {
    pub samples: u32,
    pub row_stride: u32,
    pub weight_peak: f32,
    pub peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct SbrPush {
    pub width: u32,
    pub height: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct VinversePush {
    pub samples: u32,
    pub row_stride: u32,
    pub contra_str: f32,
    pub scl: f32,
    pub limit: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct LimitPush {
    pub samples: u32,
    pub row_stride: u32,
    pub limit: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct DarkenPush {
    pub samples: u32,
    pub row_stride: u32,
    pub cap: f32,
    pub thr: f32,
    pub s: f32,
    pub n: f32,
    pub peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct LineWeightPush {
    pub samples: u32,
    pub row_stride: u32,
    pub n: f32,
    pub t: f32,
    pub peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ThinPush {
    pub samples: u32,
    pub row_stride: u32,
    pub s: f32,
    pub n: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ToonDifferencePush {
    pub samples: u32,
    pub row_stride: u32,
    pub n: f32,
    pub peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ToonLimitPush {
    pub samples: u32,
    pub row_stride: u32,
    pub n: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ToonPush {
    pub samples: u32,
    pub row_stride: u32,
    pub l: f32,
    pub u: f32,
    pub strength: f32,
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn lineart_merge(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &MergePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] filtered: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] weight: &[f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let i = index as usize;
    let share = unsafe { *weight.index_unchecked(i) } / push.weight_peak;
    let kept = unsafe { *input.index_unchecked(i) } * (1.0 - share);
    let taken = unsafe { *filtered.index_unchecked(i) } * share;
    unsafe {
        *filtered.index_unchecked_mut(i) = kept + taken;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn lineart_clamped_merge(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ClampedMergePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] filtered: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] weight: &[f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let i = index as usize;
    let share = unsafe { *weight.index_unchecked(i) } / push.weight_peak;
    let target = unsafe { *filtered.index_unchecked(i) }.clamp(0.0, push.peak);
    let kept = unsafe { *input.index_unchecked(i) } * (1.0 - share);
    let taken = target * share;
    unsafe {
        *filtered.index_unchecked_mut(i) = kept + taken;
    }
}

#[inline(always)]
fn column_sample(input: &[f32], width: u32, height: u32, column: u32, row: i32) -> f32 {
    let folded = mirror_index(row, height);
    unsafe { *input.index_unchecked((folded * width + column) as usize) }
}

#[inline(always)]
fn comb_of(above: f32, centre: f32, below: f32) -> f32 {
    let blurred = (above + 2.0 * centre + below) / 4.0;
    centre - blurred
}

#[inline(always)]
fn without_comb(value: f32, comb: f32, comb_blurred: f32) -> f32 {
    let residual = comb - comb_blurred;
    let removed = if residual.abs() < comb.abs() {
        residual
    } else {
        comb
    };
    if residual * comb < 0.0 {
        value
    } else {
        value - removed
    }
}

#[inline(always)]
fn sbr_run(input: &[f32], sbr: &mut [f32], width: u32, height: u32, column: u32, first_row: u32) {
    let first = first_row as i32;
    let two_above = column_sample(input, width, height, column, first - 2);
    let one_above = column_sample(input, width, height, column, first - 1);
    let mut centre = column_sample(input, width, height, column, first);
    let mut below = column_sample(input, width, height, column, first + 1);
    let mut comb_above = comb_of(two_above, one_above, centre);
    let mut comb_centre = comb_of(one_above, centre, below);

    let mut step = 0u32;
    while step < OUTPUTS_DOWN {
        let row = first_row + step;
        let two_below = column_sample(input, width, height, column, row as i32 + 2);
        let comb_below = comb_of(centre, below, two_below);

        if row < height {
            let comb_blurred = (comb_above + 2.0 * comb_centre + comb_below) / 4.0;
            let result = without_comb(centre, comb_centre, comb_blurred);
            unsafe {
                *sbr.index_unchecked_mut((row * width + column) as usize) = result;
            }
        }

        comb_above = comb_centre;
        comb_centre = comb_below;
        centre = below;
        below = two_below;
        step += 1;
    }
}

#[spirv(compute(threads(32, 8, 1)))]
pub fn lineart_sbr(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(num_workgroups)] num_wg: UVec3,
    #[spirv(push_constant)] push: &SbrPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] sbr: &mut [f32],
) {
    let mut tile_down = wg_id.y;
    while tile_down * TILE_HEIGHT < push.height {
        let first_row = tile_down * TILE_HEIGHT + lid.y * OUTPUTS_DOWN;
        let mut tile_across = wg_id.x;

        while tile_across * TILE_WIDTH < push.width {
            let column = tile_across * TILE_WIDTH + lid.x;
            if column < push.width && first_row < push.height {
                sbr_run(input, sbr, push.width, push.height, column, first_row);
            }
            tile_across += num_wg.x;
        }

        tile_down += num_wg.y;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn lineart_vinverse(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &VinversePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] sbr: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] sbr_blurred: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let i = index as usize;
    let value = unsafe { *input.index_unchecked(i) };
    let base = unsafe { *sbr.index_unchecked(i) };
    let blurred = unsafe { *sbr_blurred.index_unchecked(i) };
    let contra = (base - blurred) * push.contra_str;
    let removed = value - base;

    let smaller = if contra.abs() < removed.abs() {
        contra
    } else {
        removed
    };
    let step = if contra * removed < 0.0 {
        smaller * push.scl
    } else {
        smaller
    };

    let result = base + step;
    let capped = result.min(value + push.limit).max(value - push.limit);
    unsafe {
        *output.index_unchecked_mut(i) = capped;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn lineart_limit(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &LimitPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] maxed: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] limited: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let i = index as usize;
    let value = unsafe { *input.index_unchecked(i) };
    let grown = unsafe { *maxed.index_unchecked(i) };
    unsafe {
        *limited.index_unchecked_mut(i) = grown.min(value + push.limit);
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn lineart_darken(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &DarkenPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] closed: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] sharp: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] diff: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let i = index as usize;
    let value = unsafe { *input.index_unchecked(i) };
    let closing = unsafe { *closed.index_unchecked(i) }.min(push.cap);

    let mut deepened = value;
    let mut offset = push.n;
    if closing > value + push.thr {
        deepened = value + (value - closing) * push.s;
        offset = value - closing + push.n;
    }

    unsafe {
        *sharp.index_unchecked_mut(i) = deepened;
        *diff.index_unchecked_mut(i) = offset.clamp(0.0, push.peak);
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn lineart_line_weight(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &LineWeightPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] lines: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let i = index as usize;
    let value = unsafe { *lines.index_unchecked(i) };
    let weight = (value - push.n) * push.t + push.peak;
    unsafe {
        *lines.index_unchecked_mut(i) = weight.clamp(0.0, push.peak);
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn lineart_thin(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ThinPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] maxed: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] diff: &[f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let i = index as usize;
    let grown = unsafe { *maxed.index_unchecked(i) };
    let delta = unsafe { *diff.index_unchecked(i) };
    unsafe {
        *maxed.index_unchecked_mut(i) = grown + (delta - push.n) * (push.s + 1.0);
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn lineart_toon_difference(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ToonDifferencePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] closed: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] diff: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] shifted: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let i = index as usize;
    let below = unsafe { *closed.index_unchecked(i) } - unsafe { *input.index_unchecked(i) };
    let held = below.min(push.peak - push.n);
    unsafe {
        *diff.index_unchecked_mut(i) = held;
        *shifted.index_unchecked_mut(i) = held + push.n;
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn lineart_toon_limit(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ToonLimitPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] diff: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] warped: &[f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let i = index as usize;
    let current = unsafe { *diff.index_unchecked(i) };
    let warped_val = unsafe { *warped.index_unchecked(i) };
    unsafe {
        *diff.index_unchecked_mut(i) = current.min(warped_val - push.n);
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn lineart_toon(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &ToonPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] diff: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] widest: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let i = index as usize;
    let value = unsafe { *input.index_unchecked(i) };
    let darkness = unsafe { *diff.index_unchecked(i) };
    let around = unsafe { *widest.index_unchecked(i) };

    let dark = if around <= push.l {
        0.0
    } else if around < push.u {
        darkness * (around - push.l) / (push.u - push.l)
    } else {
        darkness
    };

    unsafe {
        *output.index_unchecked_mut(i) = value - dark * push.strength;
    }
}
