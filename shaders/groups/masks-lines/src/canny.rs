use av_toolbox_shader_common::border::mirror_index;
use av_toolbox_shader_common::coords::linear_id_2d;
use av_toolbox_shader_common::packed::pack_u8x4;
use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::UVec3;
use spirv_std::spirv;

const IN_SIDE: u32 = 20;
const IN_ELEMENTS: u32 = IN_SIDE * IN_SIDE;
const MAG_SIDE: u32 = 18;
const MAG_ELEMENTS: u32 = MAG_SIDE * MAG_SIDE;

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

#[repr(C)]
#[derive(Copy, Clone)]
pub struct SobelSuppressPush {
    pub width: u32,
    pub height: u32,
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

#[inline(always)]
fn sobel_from_tile(shared_in: &[f32; IN_ELEMENTS as usize], centre_x: u32, centre_y: u32) -> (f32, f32) {
    let row_above = (centre_y - 1) * IN_SIDE;
    let row_mid = centre_y * IN_SIDE;
    let row_below = (centre_y + 1) * IN_SIDE;

    let up_left = unsafe { *shared_in.index_unchecked((row_above + centre_x - 1) as usize) };
    let up = unsafe { *shared_in.index_unchecked((row_above + centre_x) as usize) };
    let up_right = unsafe { *shared_in.index_unchecked((row_above + centre_x + 1) as usize) };
    let left = unsafe { *shared_in.index_unchecked((row_mid + centre_x - 1) as usize) };
    let right = unsafe { *shared_in.index_unchecked((row_mid + centre_x + 1) as usize) };
    let down_left = unsafe { *shared_in.index_unchecked((row_below + centre_x - 1) as usize) };
    let down = unsafe { *shared_in.index_unchecked((row_below + centre_x) as usize) };
    let down_right = unsafe { *shared_in.index_unchecked((row_below + centre_x + 1) as usize) };

    let across = (up_right + 2.0 * right + down_right) - (up_left + 2.0 * left + down_left);
    let down_grad = (down_left + 2.0 * down + down_right) - (up_left + 2.0 * up + up_right);
    (across, down_grad)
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

#[spirv(compute(threads(16, 16, 1)))]
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point bindings and LDS"
)]
pub fn sobel_suppress_tiled(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(push_constant)] push: &SobelSuppressPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] smoothed: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] candidates: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] strong: &mut [u32],
    #[spirv(workgroup)] shared_in: &mut [f32; IN_ELEMENTS as usize],
    #[spirv(workgroup)] shared_mag: &mut [f32; MAG_ELEMENTS as usize],
    #[spirv(workgroup)] shared_pack: &mut [u32; 256],
) {
    let tile_x = (workgroup_id.x * 16) as i32;
    let tile_y = (workgroup_id.y * 16) as i32;
    let local_linear = local_id.y * 16 + local_id.x;

    let mut load_index = local_linear;
    while load_index < IN_ELEMENTS {
        let sy = load_index / IN_SIDE;
        let sx = load_index % IN_SIDE;
        let src_x = mirror_index(tile_x - 2 + sx as i32, push.width);
        let src_y = mirror_index(tile_y - 2 + sy as i32, push.height);
        let sample = unsafe { *smoothed.index_unchecked((src_y * push.width + src_x) as usize) };

        unsafe {
            *shared_in.index_unchecked_mut(load_index as usize) = sample;
        }

        load_index += 256;
    }

    workgroup_memory_barrier_with_group_sync();

    let width_i32 = push.width as i32;
    let height_i32 = push.height as i32;
    let mut mag_index = local_linear;
    while mag_index < MAG_ELEMENTS {
        let my = mag_index / MAG_SIDE;
        let mx = mag_index % MAG_SIDE;
        let pixel_x = tile_x - 1 + mx as i32;
        let pixel_y = tile_y - 1 + my as i32;

        let mag = if pixel_x < 0 || pixel_x >= width_i32 || pixel_y < 0 || pixel_y >= height_i32 {
            0.0
        } else {
            let (across, down_grad) = sobel_from_tile(shared_in, mx + 1, my + 1);
            across.abs() + down_grad.abs()
        };

        unsafe {
            *shared_mag.index_unchecked_mut(mag_index as usize) = mag;
        }

        mag_index += 256;
    }

    workgroup_memory_barrier_with_group_sync();

    let packed_pair = if global_id.x < push.width && global_id.y < push.height {
        let (across, down_grad) = sobel_from_tile(shared_in, local_id.x + 2, local_id.y + 2);
        let abs_across = across.abs();
        let abs_down = down_grad.abs();
        let magnitude = abs_across + abs_down;

        let mut step_x = 1i32;
        let mut step_y = 0i32;
        if abs_down > abs_across * 2.4142135 {
            step_x = 0;
            step_y = 1;
        } else if abs_down > abs_across * 0.41421357 {
            if across * down_grad > 0.0 {
                step_y = 1;
            } else {
                step_y = -1;
            }
        }

        let mag_x = local_id.x as i32 + 1;
        let mag_y = local_id.y as i32 + 1;
        let ahead_index = ((mag_y + step_y) as u32 * MAG_SIDE + (mag_x + step_x) as u32) as usize;
        let behind_index = ((mag_y - step_y) as u32 * MAG_SIDE + (mag_x - step_x) as u32) as usize;
        let ahead = unsafe { *shared_mag.index_unchecked(ahead_index) };
        let behind = unsafe { *shared_mag.index_unchecked(behind_index) };
        let kept = magnitude > behind && magnitude >= ahead;

        let candidate = if kept && magnitude > push.low {
            255u32
        } else {
            0u32
        };
        let strong_mark = if kept && magnitude > push.high {
            255u32
        } else {
            0u32
        };
        candidate | (strong_mark << 8)
    } else {
        0u32
    };

    unsafe {
        *shared_pack.index_unchecked_mut(local_linear as usize) = packed_pair;
    }

    workgroup_memory_barrier_with_group_sync();

    if (local_id.x & 3) == 0 && global_id.x < push.width && global_id.y < push.height {
        let base = local_linear as usize;
        let pair0 = unsafe { *shared_pack.index_unchecked(base) };
        let pair1 = unsafe { *shared_pack.index_unchecked(base + 1) };
        let pair2 = unsafe { *shared_pack.index_unchecked(base + 2) };
        let pair3 = unsafe { *shared_pack.index_unchecked(base + 3) };

        let packed_candidates = pack_u8x4(pair0 & 0xFF, pair1 & 0xFF, pair2 & 0xFF, pair3 & 0xFF);
        let packed_strong = pack_u8x4(pair0 >> 8, pair1 >> 8, pair2 >> 8, pair3 >> 8);
        let words_per_row = push.width >> 2;
        let word_index = (global_id.y * words_per_row + (global_id.x >> 2)) as usize;

        unsafe {
            *candidates.index_unchecked_mut(word_index) = packed_candidates;
            *strong.index_unchecked_mut(word_index) = packed_strong;
        }
    }
}
