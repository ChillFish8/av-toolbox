use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use crate::dispatch::{launch_groups, row_stride_1d};
use crate::shaders::deinterlace as shader;
use crate::{DevicePlane, assert_plane};

/// The largest number of planes one weighted sum takes.
pub const MAX_AVERAGED: usize = 5;

/// The weight `Merge(ts1, ts2, ...)` gives `ts2` at TR0 2.
const TS2_WEIGHT: f32 = 0.357;

/// The weight the bob takes when merged with `ts1` at TR0 1.
const BOB_WEIGHT_TR0_1: f32 = 0.25;
/// The weight the bob takes when merged with the `ts1` and `ts2` blend at TR0 2.
const BOB_WEIGHT_TR0_2: f32 = 0.125;

/// The TR0 weights of bobs -2..=2 for `tr0`, combining `ts1`, `ts2` and the bob as QTGMC merges them.
///
/// `ts1` averages bobs -1..=1 and `ts2` averages bobs -2..=2. A `tr0` of 0 keeps the centre bob alone, and
/// anything above 2 weighs as 2.
pub fn tr0_weights(tr0: u32) -> [f32; MAX_AVERAGED] {
    let ts1 = [0.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0];
    let ts2 = [0.2; MAX_AVERAGED];
    let bob = [0.0, 0.0, 1.0, 0.0, 0.0];

    let mut weights = [0.0f32; MAX_AVERAGED];
    for (index, weight) in weights.iter_mut().enumerate() {
        *weight = match tr0 {
            0 => bob[index],
            1 => ts1[index] * (1.0 - BOB_WEIGHT_TR0_1) + bob[index] * BOB_WEIGHT_TR0_1,
            _ => {
                let smoothed = ts1[index] * (1.0 - TS2_WEIGHT) + ts2[index] * TS2_WEIGHT;

                smoothed * (1.0 - BOB_WEIGHT_TR0_2) + bob[index] * BOB_WEIGHT_TR0_2
            },
        };
    }

    weights
}

/// The live taps of TR0 as offsets from the centre bob and their weights.
///
/// The same weights as [tr0_weights], without the zero ones.
pub fn tr0_taps(tr0: u32) -> Vec<(i32, f32)> {
    let centre = (MAX_AVERAGED / 2) as i32;

    tr0_weights(tr0)
        .into_iter()
        .enumerate()
        .filter(|(_, weight)| *weight != 0.0)
        .map(|(index, weight)| (index as i32 - centre, weight))
        .collect()
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct WeightedSumPush {
    samples: u32,
    row_stride: u32,
    w0: f32,
    w1: f32,
    w2: f32,
    w3: f32,
    w4: f32,
}

/// Writes `Σ weights[i] × planes[i]` into `output`.
///
/// The same plane may appear more than once, to weigh it again.
pub fn weighted_sum(
    client: &GpuClient,
    planes: &[DevicePlane<'_>],
    weights: &[f32],
    output: DevicePlane<'_>,
) -> Result<(), GpuError> {
    assert!(
        (1..=MAX_AVERAGED).contains(&planes.len()),
        "{} planes, expected 1..={MAX_AVERAGED}",
        planes.len()
    );
    assert_eq!(
        planes.len(),
        weights.len(),
        "{} planes with {} weights",
        planes.len(),
        weights.len()
    );

    let width = output.width();
    let height = output.height();
    assert_plane(&output, width, height, "output");

    let mut padded_weights = [0.0f32; MAX_AVERAGED];
    let mut padded_ranges = [planes[0].range(); MAX_AVERAGED];
    for (index, (plane, weight)) in planes.iter().zip(weights).enumerate() {
        assert_plane(plane, width, height, "plane");
        padded_ranges[index] = plane.range();
        padded_weights[index] = *weight;
    }

    let samples = output.samples();
    let kernel = &shader::WEIGHTED_SUM;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = WeightedSumPush {
        samples: samples as u32,
        row_stride,
        w0: padded_weights[0],
        w1: padded_weights[1],
        w2: padded_weights[2],
        w3: padded_weights[3],
        w4: padded_weights[4],
    };
    let bindings = [
        padded_ranges[0],
        padded_ranges[1],
        padded_ranges[2],
        padded_ranges[3],
        padded_ranges[4],
        output.range(),
    ];

    launch_groups(client, kernel, &[planes.len() as u32], &push, &bindings, groups)
}
