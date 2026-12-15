use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use crate::DevicePlane;
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::shaders::core_ops;

/// How many values one unit folds together in each pass.
const CHUNK: u32 = 256;

/// How many f32 values each of a reduction's two scratch planes has to hold.
pub const fn scratch_len(samples: usize) -> usize {
    2 * samples.div_ceil(CHUNK as usize)
}

/// A plane to reduce, two scratch planes to pass through, and where the result lands.
#[derive(Debug, Clone, Copy)]
pub struct ReducePlanes<'a> {
    pub input: DevicePlane<'a>,
    pub first: DevicePlane<'a>,
    pub second: DevicePlane<'a>,
    pub result: DevicePlane<'a>,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ReducePush {
    count: u32,
    chunk: u32,
    row_stride: u32,
}

#[derive(Debug, Clone, Copy)]
enum Statistic {
    Extremes,
    Sums,
}

/// Folds a plane into pairs, then pairs into fewer pairs, until one pair is left in the result.
fn reduce(client: &GpuClient, planes: ReducePlanes<'_>, statistic: Statistic) -> Result<(), GpuError> {
    let length = planes.input.samples() as u32;
    let mut groups = length.div_ceil(CHUNK);

    let first_target = if groups == 1 { planes.result } else { planes.first };
    let first_kernel = match statistic {
        Statistic::Extremes => &core_ops::EXTREMES_OF_PLANE,
        Statistic::Sums => &core_ops::SUMS_OF_PLANE,
    };
    let max_workgroups = client.properties().max_workgroups;
    let (workgroups, row_stride) = row_stride_1d(groups as usize, first_kernel.workgroup[0], max_workgroups);
    let push = ReducePush {
        count: length,
        chunk: CHUNK,
        row_stride,
    };
    let bindings = [planes.input.range(), first_target.range()];
    launch_groups(client, first_kernel, &[], &push, &bindings, workgroups)?;

    let mut current = planes.first;
    let mut spare = planes.second;
    let pair_kernel = match statistic {
        Statistic::Extremes => &core_ops::EXTREMES_OF_PAIRS,
        Statistic::Sums => &core_ops::SUMS_OF_PAIRS,
    };

    while groups > 1 {
        let next = groups.div_ceil(CHUNK);
        let target = if next == 1 { planes.result } else { spare };

        let (workgroups, row_stride) = row_stride_1d(next as usize, pair_kernel.workgroup[0], max_workgroups);
        let push = ReducePush {
            count: groups,
            chunk: CHUNK,
            row_stride,
        };
        let bindings = [current.range(), target.range()];
        launch_groups(client, pair_kernel, &[], &push, &bindings, workgroups)?;

        std::mem::swap(&mut current, &mut spare);
        groups = next;
    }

    Ok(())
}

/// Writes the smallest and largest value of `input` to the result, in that order.
pub fn extremes(client: &GpuClient, planes: ReducePlanes<'_>) -> Result<(), GpuError> {
    reduce(client, planes, Statistic::Extremes)
}

/// Writes the sum and the sum of squares of `input` to the result, in that order.
pub fn sums(client: &GpuClient, planes: ReducePlanes<'_>) -> Result<(), GpuError> {
    reduce(client, planes, Statistic::Sums)
}
