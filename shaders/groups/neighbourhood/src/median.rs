use av_toolbox_shader_common::border::mirror_index;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::PlanePush;

const MEDIAN_OF_9: [(usize, usize); 19] = [
    (1, 2),
    (4, 5),
    (7, 8),
    (0, 1),
    (3, 4),
    (6, 7),
    (1, 2),
    (4, 5),
    (7, 8),
    (0, 3),
    (5, 8),
    (4, 7),
    (3, 6),
    (1, 4),
    (2, 5),
    (4, 7),
    (4, 2),
    (6, 4),
    (4, 2),
];

const MEDIAN_OF_25: [(usize, usize); 99] = [
    (0, 1),
    (3, 4),
    (2, 4),
    (2, 3),
    (6, 7),
    (5, 7),
    (5, 6),
    (9, 10),
    (8, 10),
    (8, 9),
    (12, 13),
    (11, 13),
    (11, 12),
    (15, 16),
    (14, 16),
    (14, 15),
    (18, 19),
    (17, 19),
    (17, 18),
    (21, 22),
    (20, 22),
    (20, 21),
    (23, 24),
    (2, 5),
    (3, 6),
    (0, 6),
    (0, 3),
    (4, 7),
    (1, 7),
    (1, 4),
    (11, 14),
    (8, 14),
    (8, 11),
    (12, 15),
    (9, 15),
    (9, 12),
    (13, 16),
    (10, 16),
    (10, 13),
    (20, 23),
    (17, 23),
    (17, 20),
    (21, 24),
    (18, 24),
    (18, 21),
    (19, 22),
    (8, 17),
    (9, 18),
    (0, 18),
    (0, 9),
    (10, 19),
    (1, 19),
    (1, 10),
    (11, 20),
    (2, 20),
    (2, 11),
    (12, 21),
    (3, 21),
    (3, 12),
    (13, 22),
    (4, 22),
    (4, 13),
    (14, 23),
    (5, 23),
    (5, 14),
    (15, 24),
    (6, 24),
    (6, 15),
    (7, 16),
    (7, 19),
    (13, 21),
    (15, 23),
    (7, 13),
    (7, 15),
    (1, 9),
    (3, 11),
    (5, 17),
    (11, 17),
    (9, 17),
    (4, 10),
    (6, 12),
    (7, 14),
    (4, 6),
    (4, 7),
    (12, 14),
    (10, 14),
    (6, 7),
    (10, 12),
    (6, 10),
    (6, 17),
    (12, 17),
    (7, 17),
    (7, 10),
    (12, 18),
    (7, 12),
    (10, 18),
    (12, 20),
    (10, 20),
    (10, 12),
];

#[inline(always)]
fn exchange<const N: usize>(window: &mut [f32; N], first: usize, second: usize) {
    let first_value = unsafe { *window.index_unchecked(first) };
    let second_value = unsafe { *window.index_unchecked(second) };
    unsafe {
        *window.index_unchecked_mut(first) = first_value.min(second_value);
        *window.index_unchecked_mut(second) = first_value.max(second_value);
    }
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn median_3x3(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(push_constant)] push: &PlanePush,
) {
    if gid.x >= push.width || gid.y >= push.height {
        return;
    }

    let x = gid.x as i32;
    let y = gid.y as i32;
    let mut columns = [0u32; 3];
    let mut row_starts = [0u32; 3];
    for offset in 0..3usize {
        let shift = offset as i32 - 1;
        columns[offset] = mirror_index(x + shift, push.width);
        row_starts[offset] = mirror_index(y + shift, push.height) * push.width;
    }

    let mut window = [0.0f32; 9];
    for window_row in 0..3usize {
        for window_column in 0..3usize {
            let index = (row_starts[window_row] + columns[window_column]) as usize;
            window[window_row * 3 + window_column] = unsafe { *input.index_unchecked(index) };
        }
    }

    #[expect(
        clippy::needless_range_loop,
        reason = "rust-gpu cannot lower slice iterators over const arrays"
    )]
    for step in 0..MEDIAN_OF_9.len() {
        let (first, second) = MEDIAN_OF_9[step];
        exchange(&mut window, first, second);
    }

    let out_index = (gid.y * push.width + gid.x) as usize;
    unsafe {
        *output.index_unchecked_mut(out_index) = window[4];
    }
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn median_5x5(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(push_constant)] push: &PlanePush,
) {
    if gid.x >= push.width || gid.y >= push.height {
        return;
    }

    let x = gid.x as i32;
    let y = gid.y as i32;
    let mut columns = [0u32; 5];
    let mut row_starts = [0u32; 5];
    for offset in 0..5usize {
        let shift = offset as i32 - 2;
        columns[offset] = mirror_index(x + shift, push.width);
        row_starts[offset] = mirror_index(y + shift, push.height) * push.width;
    }

    let mut window = [0.0f32; 25];
    for window_row in 0..5usize {
        for window_column in 0..5usize {
            let index = (row_starts[window_row] + columns[window_column]) as usize;
            window[window_row * 5 + window_column] = unsafe { *input.index_unchecked(index) };
        }
    }

    #[expect(
        clippy::needless_range_loop,
        reason = "rust-gpu cannot lower slice iterators over const arrays"
    )]
    for step in 0..MEDIAN_OF_25.len() {
        let (first, second) = MEDIAN_OF_25[step];
        exchange(&mut window, first, second);
    }

    let out_index = (gid.y * push.width + gid.x) as usize;
    unsafe {
        *output.index_unchecked_mut(out_index) = window[12];
    }
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn median_7x7(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(push_constant)] push: &PlanePush,
) {
    if gid.x >= push.width || gid.y >= push.height {
        return;
    }

    let x = gid.x as i32;
    let y = gid.y as i32;
    let mut columns = [0u32; 7];
    let mut row_starts = [0u32; 7];
    for offset in 0..7usize {
        let shift = offset as i32 - 3;
        columns[offset] = mirror_index(x + shift, push.width);
        row_starts[offset] = mirror_index(y + shift, push.height) * push.width;
    }

    let mut window = [0.0f32; 49];
    for window_row in 0..7usize {
        for window_column in 0..7usize {
            let index = (row_starts[window_row] + columns[window_column]) as usize;
            window[window_row * 7 + window_column] = unsafe { *input.index_unchecked(index) };
        }
    }

    let mut start = 0usize;
    let mut end = 26usize;
    while start < 48 {
        let mut index = start + 1;
        while index < end {
            exchange(&mut window, start, index);
            index += 1;
        }

        let mut index = start + 2;
        while index < end {
            exchange(&mut window, index, start + 1);
            index += 1;
        }

        start += 2;
        if end < 49 {
            end += 1;
        }
    }

    let out_index = (gid.y * push.width + gid.x) as usize;
    unsafe {
        *output.index_unchecked_mut(out_index) = window[48];
    }
}
