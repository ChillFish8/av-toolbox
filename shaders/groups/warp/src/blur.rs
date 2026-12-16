use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::average;

const TILE_WIDTH: u32 = 32;
const UNITS_DOWN: u32 = 8;
const UNITS: u32 = TILE_WIDTH * UNITS_DOWN;
const SINGLE_ACROSS_STRIDE: u32 = TILE_WIDTH | 1;

const R6_1_TILE_HEIGHT: u32 = 16;
const R6_1_HALO: u32 = 6;
const R6_1_STAGED_LEN: usize =
    ((R6_1_TILE_HEIGHT + 2 * R6_1_HALO) * ((TILE_WIDTH + 2 * R6_1_HALO) | 1)) as usize;
const R6_1_ACROSS_LEN: usize = ((R6_1_TILE_HEIGHT + 2 * R6_1_HALO) * SINGLE_ACROSS_STRIDE) as usize;

const R2_1_TILE_HEIGHT: u32 = 32;
const R2_1_HALO: u32 = 2;
const R2_1_STAGED_LEN: usize =
    ((R2_1_TILE_HEIGHT + 2 * R2_1_HALO) * ((TILE_WIDTH + 2 * R2_1_HALO) | 1)) as usize;
const R2_1_ACROSS_LEN: usize = ((R2_1_TILE_HEIGHT + 2 * R2_1_HALO) * SINGLE_ACROSS_STRIDE) as usize;

const R2_2_TILE_HEIGHT: u32 = 16;
const R2_2_BORDER: u32 = 4;
const R2_2_SPREAD: u32 = 2;
const R2_2_STAGED_WIDTH: u32 = TILE_WIDTH + 2 * R2_2_BORDER;
const R2_2_STAGED_HEIGHT: u32 = R2_2_TILE_HEIGHT + 2 * R2_2_BORDER;
const R2_2_STRIDE: u32 = R2_2_STAGED_WIDTH | 1;
const R2_2_LEN: usize = (R2_2_STAGED_HEIGHT * R2_2_STRIDE) as usize;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct BlurStagedPush {
    pub width: u32,
    pub height: u32,
}

#[inline(always)]
fn blur_r2_values(before_two: i32, before_one: i32, middle: i32, after_one: i32, after_two: i32) -> u32 {
    let inner = average(before_one, after_one);
    let outer = average(before_two, after_two);
    let first = average(outer, middle);
    let second = average(first, middle);
    let blurred = average(second, inner);

    blurred as u32
}

#[inline(always)]
fn blur_r6_lds<const N: usize, const STEP: usize>(
    lds: &[u32; N],
    centre: usize,
    position: i32,
    length: i32,
    start_wins: bool,
) -> u32 {
    let middle_tap = unsafe { *lds.index_unchecked(centre) } as i32;
    let before_one = unsafe { *lds.index_unchecked(centre - STEP) } as i32;
    let after_one = unsafe { *lds.index_unchecked(centre + STEP) } as i32;
    let before_two = unsafe { *lds.index_unchecked(centre - 2 * STEP) } as i32;
    let after_two = unsafe { *lds.index_unchecked(centre + 2 * STEP) } as i32;
    let before_three = unsafe { *lds.index_unchecked(centre - 3 * STEP) } as i32;
    let after_three = unsafe { *lds.index_unchecked(centre + 3 * STEP) } as i32;
    let before_four = unsafe { *lds.index_unchecked(centre - 4 * STEP) } as i32;
    let after_four = unsafe { *lds.index_unchecked(centre + 4 * STEP) } as i32;
    let before_five = unsafe { *lds.index_unchecked(centre - 5 * STEP) } as i32;
    let after_five = unsafe { *lds.index_unchecked(centre + 5 * STEP) } as i32;
    let before_six = unsafe { *lds.index_unchecked(centre - 6 * STEP) } as i32;
    let after_six = unsafe { *lds.index_unchecked(centre + 6 * STEP) } as i32;

    let near_start = position < 6;
    let near_end = position >= length - 6;

    let mut direction = 0i32;
    if near_start && (start_wins || !near_end) {
        direction = 1;
    } else if near_end {
        direction = -1;
    }

    let pick = |before: i32, after: i32| {
        if direction == 0 {
            average(before, after)
        } else if direction > 0 {
            after
        } else {
            before
        }
    };

    let tap_one = pick(before_one, after_one);
    let tap_two = pick(before_two, after_two);
    let tap_three = pick(before_three, after_three);
    let tap_four = pick(before_four, after_four);
    let tap_five = pick(before_five, after_five);
    let tap_six = pick(before_six, after_six);
    let near = average(tap_one, tap_two);
    let middle = average(tap_three, tap_four);
    let far = average(tap_five, tap_six);

    let with_centre = average(middle_tap, near);
    let outer = average(middle, far);
    let everything = average(with_centre, outer);
    let blurred = average(with_centre, everything);

    blurred as u32
}

#[inline(always)]
fn blur_r2_lds<const N: usize, const STEP: usize>(lds: &[u32; N], centre: usize) -> u32 {
    let before_two = unsafe { *lds.index_unchecked(centre - 2 * STEP) } as i32;
    let before_one = unsafe { *lds.index_unchecked(centre - STEP) } as i32;
    let middle = unsafe { *lds.index_unchecked(centre) } as i32;
    let after_one = unsafe { *lds.index_unchecked(centre + STEP) } as i32;
    let after_two = unsafe { *lds.index_unchecked(centre + 2 * STEP) } as i32;

    blur_r2_values(before_two, before_one, middle, after_one, after_two)
}

#[inline(always)]
fn blur_r2_clamped_lds<const N: usize, const STEP: usize>(
    lds: &[u32; N],
    origin: usize,
    centre: i32,
    min_valid: i32,
    max_valid: i32,
) -> u32 {
    let index_m2 = (centre - 2).clamp(min_valid, max_valid) as usize;
    let index_m1 = (centre - 1).clamp(min_valid, max_valid) as usize;
    let index_0 = centre as usize;
    let index_p1 = (centre + 1).clamp(min_valid, max_valid) as usize;
    let index_p2 = (centre + 2).clamp(min_valid, max_valid) as usize;

    let before_two = unsafe { *lds.index_unchecked(origin + index_m2 * STEP) } as i32;
    let before_one = unsafe { *lds.index_unchecked(origin + index_m1 * STEP) } as i32;
    let middle = unsafe { *lds.index_unchecked(origin + index_0 * STEP) } as i32;
    let after_one = unsafe { *lds.index_unchecked(origin + index_p1 * STEP) } as i32;
    let after_two = unsafe { *lds.index_unchecked(origin + index_p2 * STEP) } as i32;

    blur_r2_values(before_two, before_one, middle, after_one, after_two)
}

#[inline(always)]
fn load_clamped_tile<const N: usize>(
    input: &[u32],
    staged: &mut [u32; N],
    staged_dims: [u32; 3],
    origin: [i32; 2],
    size: [i32; 2],
    flat_id: u32,
) {
    let [staged_width, staged_height, staged_stride] = staged_dims;
    let [left, top] = origin;
    let [width, height] = size;
    let samples = staged_width * staged_height;
    let last_row = height - 1;
    let last_column = width - 1;

    let mut item = flat_id;
    while item < samples {
        let local_row = item / staged_width;
        let local_column = item % staged_width;
        let row = (top + local_row as i32).clamp(0, last_row);
        let column = (left + local_column as i32).clamp(0, last_column);
        let value = unsafe { *input.index_unchecked((row * width + column) as usize) };
        let slot = (local_row * staged_stride + local_column) as usize;
        unsafe { *staged.index_unchecked_mut(slot) = value };
        item += UNITS;
    }
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "internal shader helper")]
fn run_single_pass<const WIDE: bool, const STAGED_LEN: usize, const ACROSS_LEN: usize>(
    wg_id: UVec3,
    num_workgroups: UVec3,
    lid: UVec3,
    push: &BlurStagedPush,
    input: &[u32],
    output: &mut [u32],
    staged: &mut [u32; STAGED_LEN],
    across: &mut [u32; ACROSS_LEN],
) {
    let tile_height = if WIDE { R6_1_TILE_HEIGHT } else { R2_1_TILE_HEIGHT };
    let halo = if WIDE { R6_1_HALO } else { R2_1_HALO };
    let staged_width = TILE_WIDTH + 2 * halo;
    let staged_height = tile_height + 2 * halo;
    let staged_stride = staged_width | 1;
    let flat_id = lid.y * TILE_WIDTH + lid.x;
    let width = push.width as i32;
    let height = push.height as i32;

    let mut tile_down = wg_id.y;
    while tile_down * tile_height < push.height {
        let first_row = (tile_down * tile_height) as i32;
        let mut tile_across = wg_id.x;

        while tile_across * TILE_WIDTH < push.width {
            let first_column = (tile_across * TILE_WIDTH) as i32;
            let origin = [first_column - halo as i32, first_row - halo as i32];
            load_clamped_tile(
                input,
                staged,
                [staged_width, staged_height, staged_stride],
                origin,
                [width, height],
                flat_id,
            );
            workgroup_memory_barrier_with_group_sync();

            let column = first_column + lid.x as i32;
            if column < width {
                let mut local_row = lid.y;
                while local_row < staged_height {
                    let centre = (local_row * staged_stride + lid.x + halo) as usize;
                    let blurred = if WIDE {
                        blur_r6_lds::<STAGED_LEN, 1>(staged, centre, column, width, false)
                    } else {
                        blur_r2_lds::<STAGED_LEN, 1>(staged, centre)
                    };
                    let slot = (local_row * SINGLE_ACROSS_STRIDE + lid.x) as usize;
                    unsafe { *across.index_unchecked_mut(slot) = blurred };
                    local_row += UNITS_DOWN;
                }
            }
            workgroup_memory_barrier_with_group_sync();

            if column < width {
                for step in 0..(tile_height / UNITS_DOWN) {
                    let local_y = lid.y + step * UNITS_DOWN;
                    let row = first_row + local_y as i32;
                    if row < height {
                        let centre = ((local_y + halo) * SINGLE_ACROSS_STRIDE + lid.x) as usize;
                        let blurred = if WIDE {
                            blur_r6_lds::<ACROSS_LEN, { SINGLE_ACROSS_STRIDE as usize }>(
                                across, centre, row, height, true,
                            )
                        } else {
                            blur_r2_lds::<ACROSS_LEN, { SINGLE_ACROSS_STRIDE as usize }>(across, centre)
                        };
                        unsafe {
                            *output.index_unchecked_mut((row * width + column) as usize) = blurred;
                        }
                    }
                }
            }
            workgroup_memory_barrier_with_group_sync();

            tile_across += num_workgroups.x;
        }

        tile_down += num_workgroups.y;
    }
}

#[expect(clippy::too_many_arguments, reason = "SPIR-V entry point")]
#[spirv(compute(threads(32, 8, 1)))]
pub fn blur_staged_r6_1(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(num_workgroups)] num_workgroups: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &BlurStagedPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [u32],
    #[spirv(workgroup)] staged: &mut [u32; R6_1_STAGED_LEN],
    #[spirv(workgroup)] across: &mut [u32; R6_1_ACROSS_LEN],
) {
    run_single_pass::<true, R6_1_STAGED_LEN, R6_1_ACROSS_LEN>(
        wg_id,
        num_workgroups,
        lid,
        push,
        input,
        output,
        staged,
        across,
    );
}

#[expect(clippy::too_many_arguments, reason = "SPIR-V entry point")]
#[spirv(compute(threads(32, 8, 1)))]
pub fn blur_staged_r2_1(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(num_workgroups)] num_workgroups: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &BlurStagedPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [u32],
    #[spirv(workgroup)] staged: &mut [u32; R2_1_STAGED_LEN],
    #[spirv(workgroup)] across: &mut [u32; R2_1_ACROSS_LEN],
) {
    run_single_pass::<false, R2_1_STAGED_LEN, R2_1_ACROSS_LEN>(
        wg_id,
        num_workgroups,
        lid,
        push,
        input,
        output,
        staged,
        across,
    );
}

#[expect(clippy::too_many_arguments, reason = "SPIR-V entry point")]
#[spirv(compute(threads(32, 8, 1)))]
pub fn blur_staged_r2_2(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(num_workgroups)] num_workgroups: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &BlurStagedPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [u32],
    #[spirv(workgroup)] staged: &mut [u32; R2_2_LEN],
    #[spirv(workgroup)] across: &mut [u32; R2_2_LEN],
) {
    let flat_id = lid.y * TILE_WIDTH + lid.x;
    let width = push.width as i32;
    let height = push.height as i32;
    let pass1_width = TILE_WIDTH + 2 * R2_2_SPREAD;
    let pass1_height = R2_2_TILE_HEIGHT + 2 * R2_2_SPREAD;
    let pass1_row_items = R2_2_STAGED_HEIGHT * pass1_width;
    let pass1_col_items = pass1_height * pass1_width;

    let mut tile_down = wg_id.y;
    while tile_down * R2_2_TILE_HEIGHT < push.height {
        let first_row = (tile_down * R2_2_TILE_HEIGHT) as i32;
        let mut tile_across = wg_id.x;

        while tile_across * TILE_WIDTH < push.width {
            let first_column = (tile_across * TILE_WIDTH) as i32;
            let left = first_column - R2_2_BORDER as i32;
            let top = first_row - R2_2_BORDER as i32;

            load_clamped_tile(
                input,
                staged,
                [R2_2_STAGED_WIDTH, R2_2_STAGED_HEIGHT, R2_2_STRIDE],
                [left, top],
                [width, height],
                flat_id,
            );
            workgroup_memory_barrier_with_group_sync();

            let mut item = flat_id;
            while item < pass1_row_items {
                let local_row = item / pass1_width;
                let local_column = R2_2_SPREAD + item % pass1_width;
                let slot = (local_row * R2_2_STRIDE + local_column) as usize;
                let blurred = blur_r2_lds::<R2_2_LEN, 1>(staged, slot);
                unsafe { *across.index_unchecked_mut(slot) = blurred };
                item += UNITS;
            }
            workgroup_memory_barrier_with_group_sync();

            let mut item = flat_id;
            while item < pass1_col_items {
                let local_row = R2_2_SPREAD + item / pass1_width;
                let local_column = R2_2_SPREAD + item % pass1_width;
                let slot = (local_row * R2_2_STRIDE + local_column) as usize;
                let blurred = blur_r2_lds::<R2_2_LEN, { R2_2_STRIDE as usize }>(across, slot);
                unsafe { *staged.index_unchecked_mut(slot) = blurred };
                item += UNITS;
            }
            workgroup_memory_barrier_with_group_sync();

            let min_col_local = (-left).max(R2_2_SPREAD as i32);
            let max_col_local = (width - 1 - left).min((R2_2_SPREAD + pass1_width - 1) as i32);
            let min_row_local = (-top).max(R2_2_SPREAD as i32);
            let max_row_local = (height - 1 - top).min((R2_2_SPREAD + pass1_height - 1) as i32);

            let column = first_column + lid.x as i32;
            let local_column = lid.x + R2_2_BORDER;
            if column < width {
                let mut local_row = R2_2_SPREAD + lid.y;
                while local_row < R2_2_SPREAD + pass1_height {
                    let local_row_i = local_row as i32;
                    if local_row_i >= min_row_local && local_row_i <= max_row_local {
                        let origin = (local_row * R2_2_STRIDE) as usize;
                        let blurred = blur_r2_clamped_lds::<R2_2_LEN, 1>(
                            staged,
                            origin,
                            local_column as i32,
                            min_col_local,
                            max_col_local,
                        );
                        unsafe { *across.index_unchecked_mut(origin + local_column as usize) = blurred };
                    }
                    local_row += UNITS_DOWN;
                }
            }
            workgroup_memory_barrier_with_group_sync();

            if column < width {
                for step in 0..(R2_2_TILE_HEIGHT / UNITS_DOWN) {
                    let local_y = lid.y + step * UNITS_DOWN;
                    let row = first_row + local_y as i32;
                    if row < height {
                        let local_row = (local_y + R2_2_BORDER) as i32;
                        let blurred = blur_r2_clamped_lds::<R2_2_LEN, { R2_2_STRIDE as usize }>(
                            across,
                            local_column as usize,
                            local_row,
                            min_row_local,
                            max_row_local,
                        );
                        unsafe { *output.index_unchecked_mut((row * width + column) as usize) = blurred };
                    }
                }
            }
            workgroup_memory_barrier_with_group_sync();

            tile_across += num_workgroups.x;
        }

        tile_down += num_workgroups.y;
    }
}
