use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::read_reflected;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct PrewittPush {
    pub width: u32,
    pub height: u32,
    pub peak: f32,
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn prewitt(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(push_constant)] push: &PrewittPush,
) {
    if gid.x >= push.width || gid.y >= push.height {
        return;
    }

    let x = gid.x as i32;
    let y = gid.y as i32;

    let top_left = read_reflected(input, push.width, push.height, x - 1, y - 1);
    let top = read_reflected(input, push.width, push.height, x, y - 1);
    let top_right = read_reflected(input, push.width, push.height, x + 1, y - 1);
    let left = read_reflected(input, push.width, push.height, x - 1, y);
    let right = read_reflected(input, push.width, push.height, x + 1, y);
    let bottom_left = read_reflected(input, push.width, push.height, x - 1, y + 1);
    let bottom = read_reflected(input, push.width, push.height, x, y + 1);
    let bottom_right = read_reflected(input, push.width, push.height, x + 1, y + 1);

    let diagonal = top_left + top + left - right - bottom - bottom_right;
    let vertical = top_left + top + top_right - bottom_left - bottom - bottom_right;
    let horizontal = top_left - top_right + left - right + bottom_left - bottom_right;
    let anti_diagonal = left - top - top_right - right + bottom_left + bottom;

    let first = diagonal.abs().max(vertical.abs());
    let second = horizontal.abs().max(anti_diagonal.abs());
    let strongest = first.max(second);

    let index = (gid.y * push.width + gid.x) as usize;
    unsafe {
        *output.index_unchecked_mut(index) = strongest.min(push.peak);
    }
}
