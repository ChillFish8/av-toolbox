use std::iter::Sum;
use std::ops::{Add, AddAssign};

use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::combed::clear;
use super::difference::segments;
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::shaders::ivtc as shader;
use crate::{DevicePlane, assert_plane};

/// How many sums one field compare writes per row pair and segment.
///
/// They are the first match's combing, motion and isolated sums, then the same for the second match.
pub const FIELD_SUMS: usize = 6;

/// The three sums VFM's field compare gathers for one match.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct MatchSums {
    pub combing: u64,
    pub motion: u64,
    pub isolated: u64,
}

impl Add for MatchSums {
    type Output = MatchSums;

    fn add(self, other: MatchSums) -> MatchSums {
        MatchSums {
            combing: self.combing + other.combing,
            motion: self.motion + other.motion,
            isolated: self.isolated + other.isolated,
        }
    }
}

impl AddAssign for MatchSums {
    fn add_assign(&mut self, other: MatchSums) {
        *self = *self + other;
    }
}

impl Sum for MatchSums {
    fn sum<I: Iterator<Item = MatchSums>>(sums: I) -> MatchSums {
        sums.fold(MatchSums::default(), Add::add)
    }
}

/// The sums of both matches of one field compare, VFM's `match1` first.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct FieldSums {
    pub first: MatchSums,
    pub second: MatchSums,
}

impl Add for FieldSums {
    type Output = FieldSums;

    fn add(self, other: FieldSums) -> FieldSums {
        FieldSums {
            first: self.first + other.first,
            second: self.second + other.second,
        }
    }
}

impl AddAssign for FieldSums {
    fn add_assign(&mut self, other: FieldSums) {
        *self = *self + other;
    }
}

impl Sum for FieldSums {
    fn sum<I: Iterator<Item = FieldSums>>(sums: I) -> FieldSums {
        sums.fold(FieldSums::default(), Add::add)
    }
}

impl FieldSums {
    /// Adds the partial sums [compare_fields] writes, [FIELD_SUMS] at a time, into one set of sums.
    pub fn from_partials(partials: &[u32]) -> FieldSums {
        assert!(
            partials.len().is_multiple_of(FIELD_SUMS),
            "{} partial sums do not split into groups of {FIELD_SUMS}",
            partials.len(),
        );

        let mut totals = [0u64; FIELD_SUMS];
        let (groups, _) = partials.as_chunks::<FIELD_SUMS>();
        for group in groups {
            for (total, partial) in totals.iter_mut().zip(group) {
                *total += u64::from(*partial);
            }
        }

        let [
            first_combing,
            first_motion,
            first_isolated,
            second_combing,
            second_motion,
            second_isolated,
        ] = totals;
        FieldSums {
            first: MatchSums {
                combing: first_combing,
                motion: first_motion,
                isolated: first_isolated,
            },
            second: MatchSums {
                combing: second_combing,
                motion: second_motion,
                isolated: second_isolated,
            },
        }
    }
}

/// The settings of one plane's field compare.
///
/// `first` and `second` are VFM's `match1` and `match2`, each 0, 1 or 2 for the previous, current or next
/// frame. `field` is VFM's field. Row pairs whose loop row lies between `exclude_from` and `exclude_to` are
/// left out of the sums, unless the two are equal. Each row sums the columns from `start_x` up to
/// `width - start_x`. `shift` is the bit depth less 8.
#[derive(Debug, Clone, Copy)]
pub struct ComparePass {
    pub first: u32,
    pub second: u32,
    pub field: u32,
    pub exclude_from: u32,
    pub exclude_to: u32,
    pub start_x: u32,
    pub shift: u32,
}

/// How many row pairs a field compare sums, the rows `2, 4, ..` below `height - 2`.
fn compare_rows(height: u32) -> u32 {
    height.saturating_sub(3) / 2
}

/// How many `u32` partial sums [compare_fields] writes for one plane.
pub fn compare_sums_len(width: u32, height: u32) -> usize {
    compare_rows(height) as usize * segments(width) as usize * FIELD_SUMS
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct FieldDifferencesPush {
    count: u32,
    width: u32,
    start_row: u32,
    row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct DiffMapPush {
    units: u32,
    width: u32,
    height: u32,
    map_start: u32,
    shift: u32,
    row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct FieldSumsPush {
    units: u32,
    width: u32,
    field: u32,
    exclude_from: u32,
    exclude_to: u32,
    start_x: u32,
    shift: u32,
    segments: u32,
    row_stride: u32,
}

/// The planes one field compare reads and writes.
///
/// `frames` are the previous, current and next frames' f32 code values. `differences` holds `width` by
/// `height / 2` `u32` values, and `map` one `u32` per sample. `sums` holds [compare_sums_len] `u32` values.
#[derive(Debug, Clone, Copy)]
pub struct ComparePlanes<'a> {
    pub frames: [DevicePlane<'a>; 3],
    pub differences: DevicePlane<'a>,
    pub map: DevicePlane<'a>,
    pub sums: DevicePlane<'a>,
}

/// Runs VFM's `compareFieldsSlow` on one plane, building its difference map and partial sums.
///
/// The map gets VFM's 0, 1, 3 or 5 per sample. For each row pair and [SEGMENT](super::SEGMENT) of columns,
/// `sums` gets the [FIELD_SUMS] sums, which [FieldSums::from_partials] adds up. An excluded row pair's sums
/// are 0. The plane must have an even height of at least 4 rows.
pub fn compare_fields(
    client: &GpuClient,
    planes: ComparePlanes<'_>,
    pass: ComparePass,
) -> Result<(), GpuError> {
    assert!(
        pass.first < 3 && pass.second < 3,
        "the field compare takes matches 0, 1 or 2, not {} and {}",
        pass.first,
        pass.second,
    );
    assert!(pass.field < 2, "a field is 0 or 1, not {}", pass.field);

    let width = planes.map.width();
    let height = planes.map.height();
    assert!(
        height >= 4 && height.is_multiple_of(2),
        "the field compare needs an even height of at least 4, the plane has {height}",
    );
    assert!(
        2 * pass.start_x <= width,
        "the {width} column plane is narrower than twice start_x {}",
        pass.start_x,
    );
    for (index, frame) in planes.frames.iter().enumerate() {
        let name = format!("frame {index}");
        assert_plane(frame, width, height, &name);
    }
    assert_plane(&planes.differences, width, height / 2, "differences");
    assert_plane(&planes.map, width, height, "map");

    let sums_len = compare_sums_len(width, height);
    assert!(
        planes.sums.samples() == sums_len,
        "the sums hold {} values, expected {sums_len}",
        planes.sums.samples(),
    );

    let first = planes.frames[pass.first as usize];
    let second = planes.frames[pass.second as usize];
    let current = planes.frames[1];
    let max_workgroups = client.properties().max_workgroups;

    // `buildDiffMap` differences rows `field`, `field + 2`, and so on, and maps them onto the same rows.
    let difference_units = planes.differences.samples();
    let diff_kernel = &shader::FIELD_DIFFERENCES;
    let (diff_groups, diff_stride) =
        row_stride_1d(difference_units, diff_kernel.workgroup[0], max_workgroups);
    let diff_push = FieldDifferencesPush {
        count: difference_units as u32,
        width,
        start_row: pass.field,
        row_stride: diff_stride,
    };
    let diff_bindings = [first.range(), second.range(), planes.differences.range()];
    launch_groups(client, diff_kernel, &[], &diff_push, &diff_bindings, diff_groups)?;

    clear(client, planes.map)?;

    let map_units = compare_rows(height) as usize * width as usize;
    let map_kernel = &shader::DIFF_MAP;
    let (map_groups, map_stride) = row_stride_1d(map_units, map_kernel.workgroup[0], max_workgroups);
    let map_push = DiffMapPush {
        units: map_units as u32,
        width,
        height,
        map_start: 2 + pass.field,
        shift: pass.shift,
        row_stride: map_stride,
    };
    let map_bindings = [planes.differences.range(), planes.map.range()];
    launch_groups(client, map_kernel, &[], &map_push, &map_bindings, map_groups)?;

    let segment_count = segments(width);
    let sum_units = sums_len / FIELD_SUMS;
    let sums_kernel = &shader::FIELD_SUMS;
    let (sums_groups, sums_stride) = row_stride_1d(sum_units, sums_kernel.workgroup[0], max_workgroups);
    let sums_push = FieldSumsPush {
        units: sum_units as u32,
        width,
        field: pass.field,
        exclude_from: pass.exclude_from,
        exclude_to: pass.exclude_to,
        start_x: pass.start_x,
        shift: pass.shift,
        segments: segment_count,
        row_stride: sums_stride,
    };
    let sums_bindings = [
        first.range(),
        second.range(),
        current.range(),
        planes.map.range(),
        planes.sums.range(),
    ];

    launch_groups(client, sums_kernel, &[], &sums_push, &sums_bindings, sums_groups)
}
