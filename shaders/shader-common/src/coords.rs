#[inline(always)]
pub fn plane_index(x: u32, y: u32, width: u32) -> usize {
    (y * width + x) as usize
}

#[inline(always)]
pub fn linear_id_2d(gid_x: u32, gid_y: u32, row_stride: u32) -> u32 {
    gid_y * row_stride + gid_x
}

#[inline(always)]
pub fn in_bounds(x: u32, y: u32, width: u32, height: u32) -> bool {
    x < width && y < height
}
