/// The flat index in a plane `width` samples wide of the sample at `position` along `line`.
#[inline(always)]
pub(crate) fn sample_index(line: u32, position: u32, width: u32, along_rows: u32) -> u32 {
    if along_rows != 0 {
        line * width + position
    } else {
        position * width + line
    }
}

/// The length of one line and the number of lines in a `width` by `height` plane.
#[inline(always)]
pub(crate) fn line_shape(width: u32, height: u32, along_rows: u32) -> (u32, u32) {
    if along_rows != 0 {
        (width, height)
    } else {
        (height, width)
    }
}
