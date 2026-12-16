use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use crate::dispatch::{launch_groups, row_stride_1d};
use crate::shaders::deinterlace as shader;
use crate::{DevicePlane, assert_plane};

/// The most neighbours [temporal_limits] takes.
const MAX_NEIGHBOURS: usize = 2;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct TemporalLimitsPush {
    samples: u32,
    row_stride: u32,
}

/// The per-sample maximum and minimum of `centre` and its compensated neighbours.
///
/// There may be up to 2 neighbours. With none, both limits equal `centre`.
pub fn temporal_limits(
    client: &GpuClient,
    centre: DevicePlane<'_>,
    neighbours: &[DevicePlane<'_>],
    upper: DevicePlane<'_>,
    lower: DevicePlane<'_>,
) -> Result<(), GpuError> {
    assert!(
        neighbours.len() <= MAX_NEIGHBOURS,
        "{} neighbours, expected at most {MAX_NEIGHBOURS}",
        neighbours.len()
    );

    let (width, height) = (centre.width(), centre.height());
    assert_plane(&centre, width, height, "centre");
    assert_plane(&upper, width, height, "upper");
    assert_plane(&lower, width, height, "lower");

    let mut neighbour_ranges = [centre.range(); MAX_NEIGHBOURS];
    for (index, neighbour) in neighbours.iter().enumerate() {
        assert_plane(neighbour, width, height, "neighbour");
        neighbour_ranges[index] = neighbour.range();
    }

    let samples = centre.samples();
    let kernel = &shader::TEMPORAL_LIMITS;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = TemporalLimitsPush {
        samples: samples as u32,
        row_stride,
    };
    let bindings = [
        centre.range(),
        neighbour_ranges[0],
        neighbour_ranges[1],
        upper.range(),
        lower.range(),
    ];

    launch_groups(
        client,
        kernel,
        &[neighbours.len() as u32],
        &push,
        &bindings,
        groups,
    )
}
