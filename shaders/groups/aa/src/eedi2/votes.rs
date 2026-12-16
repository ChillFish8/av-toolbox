pub(crate) const MISSING_SENTINEL: f32 = 1.0e20;

macro_rules! cswap {
    ($a:ident, $b:ident) => {
        let lo = $a.min($b);
        let hi = $a.max($b);
        $a = lo;
        $b = hi;
    };
}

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

#[derive(Copy, Clone)]
pub(crate) struct Consensus {
    pub(crate) mid: f32,
    pub(crate) lim: f32,
    pub(crate) count: u32,
    pub(crate) sum: f32,
}

#[inline(always)]
fn mask_missing(value: f32, peak: f32) -> (f32, u32) {
    if value != peak {
        (value, 1)
    } else {
        (MISSING_SENTINEL, 0)
    }
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "9-scalar branchless sorting network")]
fn sort_9(
    mut v0: f32,
    mut v1: f32,
    mut v2: f32,
    mut v3: f32,
    mut v4: f32,
    mut v5: f32,
    mut v6: f32,
    mut v7: f32,
    mut v8: f32,
) -> (f32, f32, f32, f32, f32, f32, f32, f32, f32) {
    cswap!(v0, v1);
    cswap!(v3, v4);
    cswap!(v6, v7);
    cswap!(v1, v2);
    cswap!(v4, v5);
    cswap!(v7, v8);
    cswap!(v0, v1);
    cswap!(v3, v4);
    cswap!(v6, v7);
    cswap!(v0, v3);
    cswap!(v3, v6);
    cswap!(v0, v3);
    cswap!(v1, v4);
    cswap!(v4, v7);
    cswap!(v1, v4);
    cswap!(v2, v5);
    cswap!(v5, v8);
    cswap!(v2, v5);
    cswap!(v1, v3);
    cswap!(v5, v7);
    cswap!(v2, v6);
    cswap!(v4, v6);
    cswap!(v2, v4);
    cswap!(v2, v3);
    cswap!(v5, v6);

    (v0, v1, v2, v3, v4, v5, v6, v7, v8)
}

#[inline(always)]
pub(crate) fn sort_5(
    mut v0: f32,
    mut v1: f32,
    mut v2: f32,
    mut v3: f32,
    mut v4: f32,
) -> (f32, f32, f32, f32, f32) {
    cswap!(v0, v1);
    cswap!(v3, v4);
    cswap!(v2, v4);
    cswap!(v2, v3);
    cswap!(v1, v4);
    cswap!(v0, v3);
    cswap!(v0, v2);
    cswap!(v1, v3);
    cswap!(v1, v2);

    (v0, v1, v2, v3, v4)
}

#[inline(always)]
fn accumulate_vote(value: f32, mid: f32, threshold: f32, count: &mut u32, sum: &mut f32) {
    if value != MISSING_SENTINEL && (value - mid).abs() <= threshold {
        *count += 1;
        *sum += value;
    }
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "9-scalar EEDI2 consensus vote")]
pub(crate) fn consensus_9(
    raw0: f32,
    raw1: f32,
    raw2: f32,
    raw3: f32,
    raw4: f32,
    raw5: f32,
    raw6: f32,
    raw7: f32,
    raw8: f32,
    scale: &MapScale,
) -> (u32, Consensus) {
    let (m0, c0) = mask_missing(raw0, scale.peak);
    let (m1, c1) = mask_missing(raw1, scale.peak);
    let (m2, c2) = mask_missing(raw2, scale.peak);
    let (m3, c3) = mask_missing(raw3, scale.peak);
    let (m4, c4) = mask_missing(raw4, scale.peak);
    let (m5, c5) = mask_missing(raw5, scale.peak);
    let (m6, c6) = mask_missing(raw6, scale.peak);
    let (m7, c7) = mask_missing(raw7, scale.peak);
    let (m8, c8) = mask_missing(raw8, scale.peak);
    let length = c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7 + c8;

    let (v0, v1, v2, v3, v4, v5, v6, v7, v8) = sort_9(m0, m1, m2, m3, m4, m5, m6, m7, m8);

    let mid = if length == 3 {
        v1
    } else if length == 4 {
        ((v1 + v2 + 1.0) * 0.5).floor()
    } else if length == 5 {
        v2
    } else if length == 6 {
        ((v2 + v3 + 1.0) * 0.5).floor()
    } else if length == 7 {
        v3
    } else if length == 8 {
        ((v3 + v4 + 1.0) * 0.5).floor()
    } else {
        v4
    };

    let threshold = lim(mid, scale);
    let mut count = 0u32;
    let mut sum = 0.0f32;
    accumulate_vote(v0, mid, threshold, &mut count, &mut sum);
    accumulate_vote(v1, mid, threshold, &mut count, &mut sum);
    accumulate_vote(v2, mid, threshold, &mut count, &mut sum);
    accumulate_vote(v3, mid, threshold, &mut count, &mut sum);
    accumulate_vote(v4, mid, threshold, &mut count, &mut sum);
    accumulate_vote(v5, mid, threshold, &mut count, &mut sum);
    accumulate_vote(v6, mid, threshold, &mut count, &mut sum);
    accumulate_vote(v7, mid, threshold, &mut count, &mut sum);
    accumulate_vote(v8, mid, threshold, &mut count, &mut sum);

    let vote = Consensus {
        mid,
        lim: threshold,
        count,
        sum,
    };

    (length, vote)
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "9-scalar EEDI2 filter vote")]
pub(crate) fn filter_vote_9(
    v0: f32,
    v1: f32,
    v2: f32,
    v3: f32,
    v4: f32,
    v5: f32,
    v6: f32,
    v7: f32,
    v8: f32,
    centre: f32,
    scale: &MapScale,
) -> f32 {
    let (length, vote) = consensus_9(v0, v1, v2, v3, v4, v5, v6, v7, v8, scale);
    let mut result = scale.peak;

    if length >= 4 {
        let centre_missing = centre == scale.peak;
        let rejected = vote.count < 4 || (vote.count < 5 && centre_missing);

        if !rejected {
            result = round_average(vote.sum + vote.mid, vote.count + 1);
        }
    }

    result
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "8-neighbour EEDI2 expand vote")]
pub(crate) fn expand_vote_8(
    v0: f32,
    v1: f32,
    v2: f32,
    v3: f32,
    v5: f32,
    v6: f32,
    v7: f32,
    v8: f32,
    scale: &MapScale,
) -> f32 {
    let (length, vote) = consensus_9(v0, v1, v2, v3, scale.peak, v5, v6, v7, v8, scale);
    let mut result = scale.peak;

    if length >= 5 && vote.count >= 5 {
        result = round_average(vote.sum + vote.mid, vote.count + 1);
    }

    result
}
