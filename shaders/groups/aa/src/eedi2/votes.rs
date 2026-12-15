use spirv_std::arch::IndexUnchecked;

#[inline(always)]
fn limlut(index: f32) -> f32 {
    if index < 2.0 {
        6.0
    } else if index < 4.0 {
        7.0
    } else if index < 6.0 {
        8.0
    } else if index < 9.0 {
        9.0
    } else if index < 11.0 {
        10.0
    } else if index < 13.0 {
        11.0
    } else if index < 31.0 {
        12.0
    } else {
        -1.0
    }
}

#[derive(Copy, Clone)]
pub(crate) struct MapScale {
    pub(crate) peak: f32,
    pub(crate) neutral: f32,
    pub(crate) unit: f32,
    pub(crate) reduce_quarter: f32,
}

impl MapScale {
    #[inline(always)]
    pub(crate) fn new(peak: f32, neutral: f32, unit: f32, reduce_quarter: f32) -> Self {
        Self {
            peak,
            neutral,
            unit,
            reduce_quarter,
        }
    }
}

#[inline(always)]
pub(crate) fn lim(value: f32, scale: &MapScale) -> f32 {
    let distance = (value - scale.neutral).abs();
    let index = (distance * scale.reduce_quarter).floor();

    limlut(index) * scale.unit
}

#[inline(always)]
pub(crate) fn round_average(total: f32, count: u32) -> f32 {
    let total = total as u32;
    let numerator = 2 * total + count;
    let denominator = 2 * count;

    (numerator / denominator) as f32
}

#[inline(always)]
pub(crate) fn ranked<const N: usize>(values: &[f32; N], length: u32, rank: u32) -> f32 {
    let mut chosen = 0.0f32;

    let mut candidate_slot = 0u32;
    while candidate_slot < length {
        let candidate = unsafe { *values.index_unchecked(candidate_slot as usize) };
        let mut below = 0u32;
        let mut equal = 0u32;

        let mut other_slot = 0u32;
        while other_slot < length {
            let other = unsafe { *values.index_unchecked(other_slot as usize) };
            if other < candidate {
                below += 1;
            } else if other == candidate {
                equal += 1;
            }
            other_slot += 1;
        }

        if below <= rank && rank < below + equal {
            chosen = candidate;
        }
        candidate_slot += 1;
    }

    chosen
}

#[inline(always)]
fn median<const N: usize>(values: &[f32; N], length: u32) -> f32 {
    let upper = ranked(values, length, length / 2);
    if length.is_multiple_of(2) {
        let lower = ranked(values, length, length / 2 - 1);
        ((lower + upper + 1.0) * 0.5).floor()
    } else {
        upper
    }
}

#[derive(Copy, Clone)]
pub(crate) struct Consensus {
    pub(crate) mid: f32,
    pub(crate) lim: f32,
    pub(crate) count: u32,
    pub(crate) sum: f32,
}

#[inline(always)]
pub(crate) fn consensus<const N: usize>(values: &[f32; N], length: u32, scale: &MapScale) -> Consensus {
    let mid = median(values, length);
    let threshold = lim(mid, scale);
    let mut count = 0u32;
    let mut sum = 0.0f32;

    let mut slot = 0u32;
    while slot < length {
        let value = unsafe { *values.index_unchecked(slot as usize) };
        if (value - mid).abs() <= threshold {
            count += 1;
            sum += value;
        }
        slot += 1;
    }

    Consensus {
        mid,
        lim: threshold,
        count,
        sum,
    }
}

#[inline(always)]
pub(crate) fn push_present<const N: usize>(values: &mut [f32; N], length: u32, value: f32, peak: f32) -> u32 {
    if value != peak {
        unsafe {
            *values.index_unchecked_mut(length as usize) = value;
        }
        length + 1
    } else {
        length
    }
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "EEDI2 3x3 block gather helper")]
pub(crate) fn gather_block(
    map: &[f32],
    width: u32,
    first_row: u32,
    last_row: u32,
    row: u32,
    column: u32,
    peak: f32,
    with_centre: bool,
    values: &mut [f32; 9],
) -> u32 {
    let mut length = 0u32;

    let mut map_row = first_row;
    while map_row <= last_row {
        let mut step = 0u32;
        while step < 3 {
            let map_column = column + step - 1;
            let is_centre = map_row == row && step == 1;
            let value = unsafe { *map.index_unchecked((map_row * width + map_column) as usize) };

            if with_centre || !is_centre {
                length = push_present(values, length, value, peak);
            }
            step += 1;
        }
        map_row += 1;
    }

    length
}

#[inline(always)]
pub(crate) fn filter_vote<const N: usize>(
    values: &[f32; N],
    length: u32,
    centre: f32,
    scale: &MapScale,
) -> f32 {
    let mut result = scale.peak;

    if length >= 4 {
        let vote = consensus(values, length, scale);
        let centre_missing = centre == scale.peak;
        let rejected = vote.count < 4 || (vote.count < 5 && centre_missing);

        if !rejected {
            result = round_average(vote.sum + vote.mid, vote.count + 1);
        }
    }

    result
}

#[inline(always)]
pub(crate) fn expand_vote<const N: usize>(values: &[f32; N], length: u32, scale: &MapScale) -> f32 {
    let mut result = scale.peak;

    if length >= 5 {
        let vote = consensus(values, length, scale);

        if vote.count >= 5 {
            result = round_average(vote.sum + vote.mid, vote.count + 1);
        }
    }

    result
}
