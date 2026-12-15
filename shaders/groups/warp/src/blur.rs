use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::average;

const TILE_WIDTH: u32 = 64;
const UNITS: u32 = 256;
const SHARED_VALUES: u32 = 32 * 1024 / 4;
const RUN_ACROSS: u32 = 16;
const MAX_TAPS: usize = 28;

const fn reach_of(wide: bool) -> u32 {
    if wide { 6 } else { 2 }
}

const fn border_of(wide: bool, passes: u32) -> u32 {
    reach_of(wide) * passes
}

const fn stride_of(wide: bool, passes: u32) -> u32 {
    (TILE_WIDTH + 2 * border_of(wide, passes)) | 1
}

const fn tile_height_of(wide: bool, passes: u32) -> u32 {
    let staged_rows = SHARED_VALUES / 2 / stride_of(wide, passes);
    let tile_rows = staged_rows - 2 * border_of(wide, passes);
    tile_rows / 4 * 4
}

const fn run_down_of(wide: bool, passes: u32) -> u32 {
    tile_height_of(wide, passes) * TILE_WIDTH / UNITS
}

const fn staged_height_of(wide: bool, passes: u32) -> u32 {
    tile_height_of(wide, passes) + 2 * border_of(wide, passes)
}

const fn staged_samples_of(wide: bool, passes: u32) -> usize {
    (stride_of(wide, passes) * staged_height_of(wide, passes)) as usize
}

const R6_1_SAMPLES: usize = staged_samples_of(true, 1);
const R2_1_SAMPLES: usize = staged_samples_of(false, 1);
const R2_2_SAMPLES: usize = staged_samples_of(false, 2);

#[repr(C)]
#[derive(Copy, Clone)]
pub struct BlurStagedPush {
    pub width: u32,
    pub height: u32,
}

#[derive(Copy, Clone)]
struct Window {
    columns: i32,
    rows: i32,
    left: i32,
    top: i32,
    first_column: i32,
    first_row: i32,
}

#[inline(always)]
fn span(first: i32, tile: i32, spread: i32, length: i32) -> (i32, i32) {
    let start = (first - spread).max(0);
    let end = (first + tile + spread).min(length);
    (start, end)
}

#[inline(always)]
fn blur_taps<const WIDE: bool>(
    taps: &[i32; MAX_TAPS],
    position: i32,
    length: i32,
    start_wins: bool,
    centre: u32,
) -> u32 {
    let middle_tap = unsafe { *taps.index_unchecked(centre as usize) };

    if WIDE {
        let near_start = position < 6;
        let near_end = position >= length - 6;

        let mut direction = 0i32;
        if near_start && (start_wins || !near_end) {
            direction = 1;
        } else if near_end {
            direction = -1;
        }

        let before_one = unsafe { *taps.index_unchecked((centre - 1) as usize) };
        let after_one = unsafe { *taps.index_unchecked((centre + 1) as usize) };
        let before_two = unsafe { *taps.index_unchecked((centre - 2) as usize) };
        let after_two = unsafe { *taps.index_unchecked((centre + 2) as usize) };
        let before_three = unsafe { *taps.index_unchecked((centre - 3) as usize) };
        let after_three = unsafe { *taps.index_unchecked((centre + 3) as usize) };
        let before_four = unsafe { *taps.index_unchecked((centre - 4) as usize) };
        let after_four = unsafe { *taps.index_unchecked((centre + 4) as usize) };
        let before_five = unsafe { *taps.index_unchecked((centre - 5) as usize) };
        let after_five = unsafe { *taps.index_unchecked((centre + 5) as usize) };
        let before_six = unsafe { *taps.index_unchecked((centre - 6) as usize) };
        let after_six = unsafe { *taps.index_unchecked((centre + 6) as usize) };

        let (near, middle, far) = if direction == 0 {
            let pair_one = average(before_one, after_one);
            let pair_two = average(before_two, after_two);
            let pair_three = average(before_three, after_three);
            let pair_four = average(before_four, after_four);
            let pair_five = average(before_five, after_five);
            let pair_six = average(before_six, after_six);

            let near = average(pair_one, pair_two);
            let middle = average(pair_three, pair_four);
            let far = average(pair_five, pair_six);
            (near, middle, far)
        } else {
            let forward = direction > 0;
            let tap_one = if forward { after_one } else { before_one };
            let tap_two = if forward { after_two } else { before_two };
            let tap_three = if forward { after_three } else { before_three };
            let tap_four = if forward { after_four } else { before_four };
            let tap_five = if forward { after_five } else { before_five };
            let tap_six = if forward { after_six } else { before_six };

            let near = average(tap_one, tap_two);
            let middle = average(tap_three, tap_four);
            let far = average(tap_five, tap_six);
            (near, middle, far)
        };

        let with_centre = average(middle_tap, near);
        let outer = average(middle, far);
        let everything = average(with_centre, outer);
        let blurred = average(with_centre, everything);

        blurred as u32
    } else {
        let before_one = unsafe { *taps.index_unchecked((centre - 1) as usize) };
        let after_one = unsafe { *taps.index_unchecked((centre + 1) as usize) };
        let before_two = unsafe { *taps.index_unchecked((centre - 2) as usize) };
        let after_two = unsafe { *taps.index_unchecked((centre + 2) as usize) };

        let inner = average(before_one, after_one);
        let outer = average(before_two, after_two);
        let first = average(outer, middle_tap);
        let second = average(first, middle_tap);
        let blurred = average(second, inner);

        blurred as u32
    }
}

#[inline(always)]
fn load_staged<const WIDE: bool, const PASSES: u32, const N: usize>(
    input: &[u32],
    staged: &mut [u32; N],
    window: Window,
    unit_pos: u32,
) {
    let stride = stride_of(WIDE, PASSES);
    let staged_width = TILE_WIDTH + 2 * border_of(WIDE, PASSES);
    let samples = staged_width * staged_height_of(WIDE, PASSES);
    let steps = samples.div_ceil(UNITS);

    let last_row = window.rows - 1;
    let last_column = window.columns - 1;

    for step in 0..steps {
        let item = unit_pos + step * UNITS;
        if item < samples {
            let local_row = item / staged_width;
            let local_column = item % staged_width;
            let row = (window.top + local_row as i32).clamp(0, last_row);
            let column = (window.left + local_column as i32).clamp(0, last_column);
            let value = unsafe { *input.index_unchecked((row * window.columns + column) as usize) };
            let slot = (local_row * stride + local_column) as usize;
            unsafe {
                *staged.index_unchecked_mut(slot) = value;
            }
        }
    }
}

#[inline(always)]
fn blur_staged_rows<const WIDE: bool, const PASSES: u32, const N: usize>(
    staged: &[u32; N],
    across: &mut [u32; N],
    window: Window,
    row_spread: i32,
    column_spread: i32,
    unit_pos: u32,
) {
    let reach = reach_of(WIDE);
    let stride = stride_of(WIDE, PASSES) as i32;
    let tile_width = TILE_WIDTH as i32;
    let tile_height = tile_height_of(WIDE, PASSES) as i32;
    let run_length = RUN_ACROSS as i32;
    let rows_most = tile_height + 2 * row_spread;
    let runs = (tile_width + 2 * column_spread + run_length - 1) / run_length;
    let items = rows_most * runs;
    let (row_start, row_end) = span(window.first_row, tile_height, row_spread, window.rows);
    let (column_start, column_end) = span(window.first_column, tile_width, column_spread, window.columns);
    let reach_spread = column_spread + reach as i32;
    let (read_start, read_end) = span(window.first_column, tile_width, reach_spread, window.columns);
    let read_last = read_end - 1;
    let tap_count = RUN_ACROSS + 2 * reach;

    let mut item = unit_pos as i32;
    while item < items {
        let row = window.first_row - row_spread + item % rows_most;
        let first = window.first_column - column_spread + (item / rows_most) * run_length;

        if row >= row_start && row < row_end {
            let origin = (row - window.top) * stride - window.left;
            let mut taps = [0i32; MAX_TAPS];

            for tap in 0..tap_count {
                let position = first - reach as i32 + tap as i32;
                let clamped = position.clamp(read_start, read_last);
                let value = unsafe { *staged.index_unchecked((origin + clamped) as usize) };
                unsafe {
                    *taps.index_unchecked_mut(tap as usize) = value as i32;
                }
            }

            for step in 0..RUN_ACROSS {
                let column = first + step as i32;

                if column >= column_start && column < column_end {
                    let blurred = blur_taps::<WIDE>(&taps, column, window.columns, false, step + reach);
                    unsafe {
                        *across.index_unchecked_mut((origin + column) as usize) = blurred;
                    }
                }
            }
        }

        item += UNITS as i32;
    }
}

#[inline(always)]
fn blur_staged_columns<const WIDE: bool, const PASSES: u32, const N: usize, const LAST: bool>(
    across: &[u32; N],
    staged: &mut [u32; N],
    output: &mut [u32],
    window: Window,
    spread: i32,
    unit_pos: u32,
) {
    let reach = reach_of(WIDE);
    let stride = stride_of(WIDE, PASSES) as i32;
    let tile_width = TILE_WIDTH as i32;
    let tile_height = tile_height_of(WIDE, PASSES) as i32;
    let run = run_down_of(WIDE, PASSES);
    let run_length = run as i32;
    let columns_most = tile_width + 2 * spread;
    let runs = (tile_height + 2 * spread + run_length - 1) / run_length;
    let items = columns_most * runs;
    let (row_start, row_end) = span(window.first_row, tile_height, spread, window.rows);
    let (column_start, column_end) = span(window.first_column, tile_width, spread, window.columns);
    let reach_spread = spread + reach as i32;
    let (read_start, read_end) = span(window.first_row, tile_height, reach_spread, window.rows);
    let read_last = read_end - 1;
    let tap_count = run + 2 * reach;

    let mut item = unit_pos as i32;
    while item < items {
        let column = window.first_column - spread + item % columns_most;
        let first = window.first_row - spread + (item / columns_most) * run_length;

        if column >= column_start && column < column_end {
            let origin = column - window.left - window.top * stride;
            let mut taps = [0i32; MAX_TAPS];

            for tap in 0..tap_count {
                let position = first - reach as i32 + tap as i32;
                let clamped = position.clamp(read_start, read_last);
                let value = unsafe { *across.index_unchecked((origin + clamped * stride) as usize) };
                unsafe {
                    *taps.index_unchecked_mut(tap as usize) = value as i32;
                }
            }

            for step in 0..run {
                let row = first + step as i32;

                if row >= row_start && row < row_end {
                    let blurred = blur_taps::<WIDE>(&taps, row, window.rows, true, step + reach);

                    if LAST {
                        unsafe {
                            *output.index_unchecked_mut((row * window.columns + column) as usize) = blurred;
                        }
                    } else {
                        unsafe {
                            *staged.index_unchecked_mut((origin + row * stride) as usize) = blurred;
                        }
                    }
                }
            }
        }

        item += UNITS as i32;
    }
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "internal shader helper")]
fn run_blur_staged<const WIDE: bool, const PASSES: u32, const N: usize>(
    wg_id: UVec3,
    num_workgroups: UVec3,
    unit_pos: u32,
    push: &BlurStagedPush,
    input: &[u32],
    output: &mut [u32],
    staged: &mut [u32; N],
    across: &mut [u32; N],
) {
    let reach = reach_of(WIDE) as i32;
    let border = border_of(WIDE, PASSES) as i32;
    let tile_height = tile_height_of(WIDE, PASSES);

    let mut tile_down = wg_id.y;
    while tile_down * tile_height < push.height {
        let first_row = (tile_down * tile_height) as i32;
        let mut tile_across = wg_id.x;

        while tile_across * TILE_WIDTH < push.width {
            let first_column = (tile_across * TILE_WIDTH) as i32;
            let window = Window {
                columns: push.width as i32,
                rows: push.height as i32,
                left: first_column - border,
                top: first_row - border,
                first_column,
                first_row,
            };

            load_staged::<WIDE, PASSES, N>(input, staged, window, unit_pos);
            workgroup_memory_barrier_with_group_sync();

            for pass in 0..(PASSES - 1) {
                let row_spread = border - reach * pass as i32;
                let column_spread = row_spread - reach;

                blur_staged_rows::<WIDE, PASSES, N>(
                    staged,
                    across,
                    window,
                    row_spread,
                    column_spread,
                    unit_pos,
                );
                workgroup_memory_barrier_with_group_sync();

                blur_staged_columns::<WIDE, PASSES, N, false>(
                    across,
                    staged,
                    output,
                    window,
                    column_spread,
                    unit_pos,
                );
                workgroup_memory_barrier_with_group_sync();
            }

            blur_staged_rows::<WIDE, PASSES, N>(staged, across, window, reach, 0, unit_pos);
            workgroup_memory_barrier_with_group_sync();

            blur_staged_columns::<WIDE, PASSES, N, true>(across, staged, output, window, 0, unit_pos);
            workgroup_memory_barrier_with_group_sync();

            tile_across += num_workgroups.x;
        }

        tile_down += num_workgroups.y;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup state and buffers"
)]
#[spirv(compute(threads(256, 1, 1)))]
pub fn blur_staged_r6_1(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(num_workgroups)] num_workgroups: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &BlurStagedPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [u32],
    #[spirv(workgroup)] staged: &mut [u32; R6_1_SAMPLES],
    #[spirv(workgroup)] across: &mut [u32; R6_1_SAMPLES],
) {
    run_blur_staged::<true, 1, R6_1_SAMPLES>(
        wg_id,
        num_workgroups,
        lid.x,
        push,
        input,
        output,
        staged,
        across,
    );
}

#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup state and buffers"
)]
#[spirv(compute(threads(256, 1, 1)))]
pub fn blur_staged_r2_1(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(num_workgroups)] num_workgroups: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &BlurStagedPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [u32],
    #[spirv(workgroup)] staged: &mut [u32; R2_1_SAMPLES],
    #[spirv(workgroup)] across: &mut [u32; R2_1_SAMPLES],
) {
    run_blur_staged::<false, 1, R2_1_SAMPLES>(
        wg_id,
        num_workgroups,
        lid.x,
        push,
        input,
        output,
        staged,
        across,
    );
}

#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry point binds workgroup state and buffers"
)]
#[spirv(compute(threads(256, 1, 1)))]
pub fn blur_staged_r2_2(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(num_workgroups)] num_workgroups: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &BlurStagedPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [u32],
    #[spirv(workgroup)] staged: &mut [u32; R2_2_SAMPLES],
    #[spirv(workgroup)] across: &mut [u32; R2_2_SAMPLES],
) {
    run_blur_staged::<false, 2, R2_2_SAMPLES>(
        wg_id,
        num_workgroups,
        lid.x,
        push,
        input,
        output,
        staged,
        across,
    );
}
