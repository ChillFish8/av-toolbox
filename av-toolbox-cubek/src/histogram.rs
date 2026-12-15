use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use crate::DevicePlane;
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::shaders::core_ops;

/// How many bins the range between the smallest and largest value is split into.
pub const BINS: u32 = 4096;

/// A plane, its range, the bins to count it into, and where the percentile lands.
#[derive(Debug, Clone, Copy)]
pub struct PercentilePlanes<'a> {
    pub input: DevicePlane<'a>,
    pub range: DevicePlane<'a>,
    pub bins: DevicePlane<'a>,
    pub result: DevicePlane<'a>,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ClearBinsPush {
    bin_count: u32,
    row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct CountBinsPush {
    samples: u32,
    bin_count: u32,
    row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct FindPercentilePush {
    target: f32,
    bin_count: u32,
}

/// Writes the value `percentile` percent of the way through `input` to the result.
///
/// The value is the centre of the bin it falls in, so it is within half a bin of the exact
/// percentile. A plane whose values are all equal gives that value.
pub fn percentile(client: &GpuClient, planes: PercentilePlanes<'_>, percentile: f32) -> Result<(), GpuError> {
    let max_workgroups = client.properties().max_workgroups;

    let (clear_groups, clear_stride) =
        row_stride_1d(BINS as usize, core_ops::CLEAR_BINS.workgroup[0], max_workgroups);
    let clear_push = ClearBinsPush {
        bin_count: BINS,
        row_stride: clear_stride,
    };
    let clear_bindings = [planes.bins.range()];
    launch_groups(
        client,
        &core_ops::CLEAR_BINS,
        &[],
        &clear_push,
        &clear_bindings,
        clear_groups,
    )?;

    let samples = planes.input.samples();
    let (count_groups, count_stride) =
        row_stride_1d(samples, core_ops::COUNT_BINS.workgroup[0], max_workgroups);
    let count_push = CountBinsPush {
        samples: samples as u32,
        bin_count: BINS,
        row_stride: count_stride,
    };
    let count_bindings = [planes.input.range(), planes.range.range(), planes.bins.range()];
    launch_groups(
        client,
        &core_ops::COUNT_BINS,
        &[],
        &count_push,
        &count_bindings,
        count_groups,
    )?;

    let target = percentile / 100.0 * samples as f32;
    let find_push = FindPercentilePush {
        target,
        bin_count: BINS,
    };
    let find_bindings = [planes.bins.range(), planes.range.range(), planes.result.range()];
    launch_groups(
        client,
        &core_ops::FIND_PERCENTILE,
        &[],
        &find_push,
        &find_bindings,
        [1, 1, 1],
    )
}
