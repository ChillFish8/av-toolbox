use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::plane_row;

const FIRST_ACTIVE: i32 = 1;
const SECOND_ACTIVE: i32 = 2;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct EdgeFlagsPush {
    pub rows: u32,
    pub row_stride: u32,
    pub width: u32,
    pub first_rebuilt: u32,
    pub mdis: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct LendersPush {
    pub rows: u32,
    pub row_stride: u32,
}

#[inline(always)]
fn mask_set(mclip: &[f32], row_start: u32, column: i32, width: u32) -> u32 {
    if column >= 0 && column < width as i32 {
        let value = unsafe { *mclip.index_unchecked((row_start + column as u32) as usize) };
        if value != 0.0 { 1 } else { 0 }
    } else {
        0
    }
}

#[derive(Copy, Clone)]
pub(crate) struct ActiveWindow {
    set_nearby: u32,
}

impl ActiveWindow {
    #[inline(always)]
    pub(crate) fn new(
        mclip: &[f32],
        row_start: u32,
        first: i32,
        count: u32,
        width: u32,
        masked: bool,
    ) -> Self {
        let mut set_nearby = 0u32;
        if masked {
            let mut step = 0u32;
            while step < count {
                let column = first + step as i32;
                set_nearby += mask_set(mclip, row_start, column, width);
                step += 1;
            }
        }

        Self { set_nearby }
    }

    #[inline(always)]
    pub(crate) fn slide(
        &mut self,
        mclip: &[f32],
        row_start: u32,
        entering: i32,
        leaving: i32,
        width: u32,
        masked: bool,
    ) -> bool {
        if masked {
            let entered = mask_set(mclip, row_start, entering, width);
            let left = mask_set(mclip, row_start, leaving, width);
            self.set_nearby = self.set_nearby + entered - left;
            self.set_nearby > 0
        } else {
            true
        }
    }
}

#[inline(always)]
fn first_set_column(mclip: &[f32], row_start: u32, last: u32, width: u32) -> u32 {
    let mut column = 0u32;
    let mut found = false;
    while !found && column <= last {
        found = mask_set(mclip, row_start, column as i32, width) == 1;
        if !found {
            column += 1;
        }
    }

    column
}

#[spirv(compute(threads(8)))]
pub fn eedi3_edge_flags_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &EdgeFlagsPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] mclip: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] lenders: &mut [i32],
) {
    let field_row = linear_id_2d(gid.x, gid.y, push.row_stride);
    if field_row >= push.rows {
        return;
    }

    let row_start = plane_row(field_row, push.first_rebuilt) * push.width;
    let nearest = first_set_column(mclip, row_start, push.mdis + 1, push.width);

    let mut flags = 0i32;
    if nearest <= push.mdis {
        flags |= FIRST_ACTIVE;
    }
    if nearest <= push.mdis + 1 {
        flags |= SECOND_ACTIVE;
    }

    unsafe {
        *lenders.index_unchecked_mut(field_row as usize) = flags;
    }
}

#[spirv(compute(threads(8)))]
pub fn eedi3_lenders_kernel(
    #[spirv(global_invocation_id)] gid: UVec3,
    #[spirv(push_constant)] push: &LendersPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] lenders: &mut [i32],
) {
    let field_row = linear_id_2d(gid.x, gid.y, push.row_stride);
    if field_row >= push.rows {
        return;
    }

    let mut first_lender = -1i32;
    let mut second_lender = -1i32;
    let mut above = field_row;
    while first_lender < 0 && above > 0 {
        above -= 1;
        let flags = unsafe { *lenders.index_unchecked(above as usize) };

        if second_lender < 0 && (flags & SECOND_ACTIVE) != 0 {
            second_lender = above as i32;
        }

        if (flags & FIRST_ACTIVE) != 0 {
            first_lender = above as i32;
        }
    }

    let lent_start = push.rows + 2 * field_row;
    unsafe {
        *lenders.index_unchecked_mut(lent_start as usize) = first_lender;
        *lenders.index_unchecked_mut((lent_start + 1) as usize) = second_lender;
    }
}
