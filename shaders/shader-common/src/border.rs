/// Clamps `index` to `0..limit`.
#[inline(always)]
pub fn clamp_index(index: i32, limit: u32) -> u32 {
    if limit <= 1 || index <= 0 {
        return 0;
    }

    let max_index = limit - 1;
    let unsigned = index as u32;
    if unsigned > max_index { max_index } else { unsigned }
}

/// Mirrors `index` across the edge pixels of `0..limit` (reflect-101).
#[inline(always)]
pub fn mirror_index(index: i32, limit: u32) -> u32 {
    if limit <= 1 {
        return 0;
    }

    let period = (limit - 1) * 2;
    let remainder = index.rem_euclid(period as i32) as u32;
    if remainder < limit {
        remainder
    } else {
        period - remainder
    }
}

/// Reflects `index` across the half-sample boundary of `0..limit`.
#[inline(always)]
pub fn reflect_index(index: i32, limit: u32) -> u32 {
    if limit <= 1 {
        return 0;
    }

    let period = limit * 2;
    let remainder = index.rem_euclid(period as i32) as u32;
    if remainder < limit {
        remainder
    } else {
        period - 1 - remainder
    }
}
