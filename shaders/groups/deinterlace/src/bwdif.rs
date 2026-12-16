use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

const LOW_CENTRE: f32 = 4309.0 / 8192.0;
const LOW_OUTER: f32 = 213.0 / 8192.0;
const HIGH_CENTRE: f32 = 5570.0 / 8192.0;
const HIGH_NEAR: f32 = 3801.0 / 8192.0;
const HIGH_FAR: f32 = 1016.0 / 8192.0;
const CUBIC_CENTRE: f32 = 5077.0 / 8192.0;
const CUBIC_OUTER: f32 = 981.0 / 8192.0;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct BwdifPush {
    pub samples: u32,
    pub width: u32,
    pub height: u32,
    pub rebuilt: u32,
    pub row_stride: u32,
}

#[inline(always)]
fn index_at(width: u32, x: u32, y: u32, offset: i32) -> usize {
    let row = (y as i32 + offset) as u32;
    (row * width + x) as usize
}

#[spirv(compute(threads(256, 1, 1)))]
#[expect(clippy::too_many_arguments, reason = "bwdif takes 7 storage buffer bindings")]
pub fn bwdif(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(spec_constant(id = 0, default = 0))] has_spatial: u32,
    #[spirv(push_constant)] push: &BwdifPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] previous: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] current: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] next: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] earlier: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] later: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] spatial: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] output: &mut [f32],
) {
    let position = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let pos = position as usize;
    let x = position % push.width;
    let y = position / push.width;

    if y % 2 != push.rebuilt {
        let value = unsafe { *current.index_unchecked(pos) };
        unsafe {
            *output.index_unchecked_mut(pos) = value;
        }
        return;
    }

    let above = if y > 0 { -1i32 } else { 1i32 };
    let below = if y + 1 >= push.height { -1i32 } else { 1i32 };
    let above_index = index_at(push.width, x, y, above);
    let below_index = index_at(push.width, x, y, below);

    let current_above = unsafe { *current.index_unchecked(above_index) };
    let current_below = unsafe { *current.index_unchecked(below_index) };
    let earlier_here = unsafe { *earlier.index_unchecked(pos) };
    let later_here = unsafe { *later.index_unchecked(pos) };
    let average = (earlier_here + later_here) * 0.5;

    let temporal_diff0 = (earlier_here - later_here).abs();
    let previous_above = (unsafe { *previous.index_unchecked(above_index) } - current_above).abs();
    let previous_below = (unsafe { *previous.index_unchecked(below_index) } - current_below).abs();
    let temporal_diff1 = (previous_above + previous_below) * 0.5;
    let next_above = (unsafe { *next.index_unchecked(above_index) } - current_above).abs();
    let next_below = (unsafe { *next.index_unchecked(below_index) } - current_below).abs();
    let temporal_diff2 = (next_above + next_below) * 0.5;

    let half_diff0 = temporal_diff0 * 0.5;
    let spread = half_diff0.max(temporal_diff1);
    let mut diff = spread.max(temporal_diff2);

    if diff == 0.0 {
        unsafe {
            *output.index_unchecked_mut(pos) = average;
        }
        return;
    }

    let inner = y >= 4 && y + 5 <= push.height;
    let reaches_two = y >= 2 && y + 3 <= push.height;

    if reaches_two {
        let above_two = index_at(push.width, x, y, -2);
        let below_two = index_at(push.width, x, y, 2);
        let earlier_above_two = unsafe { *earlier.index_unchecked(above_two) };
        let later_above_two = unsafe { *later.index_unchecked(above_two) };
        let earlier_below_two = unsafe { *earlier.index_unchecked(below_two) };
        let later_below_two = unsafe { *later.index_unchecked(below_two) };
        let outer_above = (earlier_above_two + later_above_two) * 0.5 - current_above;
        let outer_below = (earlier_below_two + later_below_two) * 0.5 - current_below;
        let towards_above = average - current_above;
        let towards_below = average - current_below;

        let near_high = towards_below.max(towards_above);
        let outer_low = outer_above.min(outer_below);
        let maximum = near_high.max(outer_low);
        let near_low = towards_below.min(towards_above);
        let outer_high = outer_above.max(outer_below);
        let minimum = near_low.min(outer_high);

        let widened = diff.max(minimum);
        diff = widened.max(-maximum);
    }

    let use_spatial = has_spatial != 0;
    let pair = current_above + current_below;
    let mut interpolated = if use_spatial {
        unsafe { *spatial.index_unchecked(pos) }
    } else {
        pair * 0.5
    };

    if inner {
        let above_three = index_at(push.width, x, y, -3);
        let below_three = index_at(push.width, x, y, 3);
        let current_outer = unsafe { *current.index_unchecked(above_three) }
            + unsafe { *current.index_unchecked(below_three) };

        if (current_above - current_below).abs() > temporal_diff0 {
            let above_two = index_at(push.width, x, y, -2);
            let below_two = index_at(push.width, x, y, 2);
            let above_four = index_at(push.width, x, y, -4);
            let below_four = index_at(push.width, x, y, 4);
            let centre = earlier_here + later_here;
            let near = unsafe { *earlier.index_unchecked(above_two) }
                + unsafe { *later.index_unchecked(above_two) }
                + unsafe { *earlier.index_unchecked(below_two) }
                + unsafe { *later.index_unchecked(below_two) };
            let far = unsafe { *earlier.index_unchecked(above_four) }
                + unsafe { *later.index_unchecked(above_four) }
                + unsafe { *earlier.index_unchecked(below_four) }
                + unsafe { *later.index_unchecked(below_four) };
            let temporal = (HIGH_CENTRE * centre - HIGH_NEAR * near + HIGH_FAR * far) * 0.25;
            interpolated = temporal + LOW_CENTRE * pair - LOW_OUTER * current_outer;
        } else if !use_spatial {
            interpolated = CUBIC_CENTRE * pair - CUBIC_OUTER * current_outer;
        }
    }

    let low = average - diff;
    let high = average + diff;
    let clamped = interpolated.clamp(low, high);
    unsafe {
        *output.index_unchecked_mut(pos) = clamped;
    }
}
