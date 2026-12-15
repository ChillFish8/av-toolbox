use av_toolbox_shader_common::coords::linear_id_2d;
use av_toolbox_shader_common::packed::pack_u8x4;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct SuppressPush {
    pub samples: u32,
    pub width: u32,
    pub height: u32,
    pub row_stride: u32,
    pub low: f32,
    pub high: f32,
}

#[inline(always)]
fn magnitude_at(horizontal: &[f32], vertical: &[f32], width: u32, height: u32, column: i32, row: i32) -> f32 {
    if column < 0 || column >= width as i32 || row < 0 || row >= height as i32 {
        return 0.0;
    }

    let index = (row as u32 * width + column as u32) as usize;
    let across = unsafe { *horizontal.index_unchecked(index) };
    let down = unsafe { *vertical.index_unchecked(index) };
    across.abs() + down.abs()
}

#[inline(always)]
fn classify_sample(horizontal: &[f32], vertical: &[f32], push: &SuppressPush, position: u32) -> (u32, u32) {
    if position >= push.samples {
        return (0, 0);
    }

    let column = (position % push.width) as i32;
    let row = (position / push.width) as i32;
    let across = unsafe { *horizontal.index_unchecked(position as usize) };
    let down = unsafe { *vertical.index_unchecked(position as usize) };
    let abs_across = across.abs();
    let abs_down = down.abs();
    let magnitude = abs_across + abs_down;

    let mut step_x = 1i32;
    let mut step_y = 0i32;
    if abs_down > abs_across * 2.4142135 {
        step_x = 0;
        step_y = 1;
    } else if abs_down > abs_across * 0.41421357 {
        if across * down > 0.0 {
            step_y = 1;
        } else {
            step_y = -1;
        }
    }

    let ahead = magnitude_at(
        horizontal,
        vertical,
        push.width,
        push.height,
        column + step_x,
        row + step_y,
    );
    let behind = magnitude_at(
        horizontal,
        vertical,
        push.width,
        push.height,
        column - step_x,
        row - step_y,
    );
    let kept = magnitude > behind && magnitude >= ahead;

    let candidate = if kept && magnitude > push.low { 255 } else { 0 };
    let strong = if kept && magnitude > push.high { 255 } else { 0 };
    (candidate, strong)
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn suppress(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &SuppressPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] horizontal: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] vertical: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] candidates: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] strong: &mut [u32],
) {
    let word_index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    let base = word_index * 4;
    if base >= push.samples {
        return;
    }

    let (candidate0, strong0) = classify_sample(horizontal, vertical, push, base);
    let (candidate1, strong1) = classify_sample(horizontal, vertical, push, base + 1);
    let (candidate2, strong2) = classify_sample(horizontal, vertical, push, base + 2);
    let (candidate3, strong3) = classify_sample(horizontal, vertical, push, base + 3);

    let packed_candidates = pack_u8x4(candidate0, candidate1, candidate2, candidate3);
    let packed_strong = pack_u8x4(strong0, strong1, strong2, strong3);

    unsafe {
        *candidates.index_unchecked_mut(word_index as usize) = packed_candidates;
        *strong.index_unchecked_mut(word_index as usize) = packed_strong;
    }
}
