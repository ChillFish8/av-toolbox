use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::{MotionField, SceneFlag, assert_blocks, assert_field, assert_flag};
use crate::DevicePlane;
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::shaders::motion as motion_shaders;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct CompensatePush {
    flag_index: u32,
    width: u32,
    height: u32,
    samples: u32,
    row_stride: u32,
    blksize: u32,
    step: u32,
    across: u32,
    down: u32,
    pel: u32,
    shift_x: u32,
    shift_y: u32,
}

/// The planes `compensate` reads and writes, both the same size and holding f32.
#[derive(Debug, Clone, Copy)]
pub struct CompensatePlanes<'a> {
    pub centre: DevicePlane<'a>,
    pub neighbour: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
}

/// How much smaller a plane is than luma, as a right shift along each axis.
///
/// It is 0 for luma and the chroma subsampling for chroma.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlaneScale {
    pub shift_x: u32,
    pub shift_y: u32,
}

impl PlaneScale {
    /// A plane the size of luma.
    pub const LUMA: Self = Self {
        shift_x: 0,
        shift_y: 0,
    };

    /// The scale of a plane that is `factor_x` by `factor_y` times smaller than luma.
    ///
    /// Each factor is 1 or 2, as a chroma subsampling gives them.
    pub const fn from_factors((factor_x, factor_y): (u32, u32)) -> Self {
        assert!(
            matches!(factor_x, 1 | 2) && matches!(factor_y, 1 | 2),
            "a subsampling factor is 1 or 2"
        );

        Self {
            shift_x: factor_x.trailing_zeros(),
            shift_y: factor_y.trailing_zeros(),
        }
    }
}

/// The raised-cosine weight of sample `position` along one axis of a block `length` long.
///
/// It ramps up across the first `overlap` samples, unless the block is the first along the axis, and down
/// across the last `overlap`, unless it is the last. It is 1 everywhere else.
pub fn window_weight(position: u32, length: u32, overlap: u32, first: bool, last: bool) -> f32 {
    if overlap == 0 {
        return 1.0;
    }

    let rising = !first && position < overlap;
    let falling = !last && position >= length - overlap;
    let mut weight = 1.0f32;
    if rising {
        let phase = (position as f32 + 0.5) / overlap as f32;
        weight *= 0.5 - 0.5 * (std::f32::consts::PI * phase).cos();
    }

    if falling {
        let from_end = length - 1 - position;
        let phase = (from_end as f32 + 0.5) / overlap as f32;
        weight *= 0.5 - 0.5 * (std::f32::consts::PI * phase).cos();
    }

    weight
}

/// Lines `neighbour` up with the centre frame by the luma motion `field`.
///
/// If `flag` marks the field as a scene change, the output is `centre` unchanged.
///
/// Each output sample is the sum, over every block of the field's grid covering it, of the block's
/// window weight times the neighbour read at the sample plus the block's vector, divided by the sum of
/// the weights.
/// Reads between samples are bilinear, and reads past the frame take its nearest edge sample.
///
/// The vectors are in units of `1 / field.pel` pixel. On a plane smaller than luma, `scale` shrinks the
/// blocks and overlap by the same shifts, and each vector is shifted right by them, rounding towards
/// negative infinity.
pub fn compensate(
    client: &GpuClient,
    planes: CompensatePlanes<'_>,
    field: &MotionField<'_>,
    flag: SceneFlag<'_>,
    scale: PlaneScale,
) -> Result<(), GpuError> {
    assert_field(field);
    assert_flag(&flag);

    let grid = &field.grid;
    let width = planes.neighbour.width();
    let height = planes.neighbour.height();
    crate::assert_plane(&planes.centre, width, height, "centre");
    crate::assert_plane(&planes.neighbour, width, height, "neighbour");
    crate::assert_plane(&planes.output, width, height, "output");
    assert_blocks(grid, (width, height), scale);

    let samples = planes.output.samples();
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) =
        row_stride_1d(samples, motion_shaders::COMPENSATE.workgroup[0], max_workgroups);
    let push = CompensatePush {
        flag_index: flag.index,
        width,
        height,
        samples: samples as u32,
        row_stride,
        blksize: grid.blksize,
        step: grid.step,
        across: grid.across,
        down: grid.down,
        pel: field.pel,
        shift_x: scale.shift_x,
        shift_y: scale.shift_y,
    };
    let bindings = [
        planes.centre.range(),
        planes.neighbour.range(),
        field.planes.vectors.range(),
        flag.flags.range(),
        planes.output.range(),
    ];

    launch_groups(client, &motion_shaders::COMPENSATE, &[], &push, &bindings, groups)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_two_ramps_over_an_overlap_sum_to_one() {
        for position in 0..8 {
            let next_block = window_weight(position, 16, 8, false, false);
            let previous_block = window_weight(position + 8, 16, 8, false, false);

            assert!(
                (next_block + previous_block - 1.0).abs() < 1e-6,
                "ramps at {position} do not sum to 1"
            );
        }
    }

    #[test]
    fn the_outer_sides_of_the_edge_blocks_have_no_ramp() {
        assert_eq!(window_weight(0, 16, 8, true, false), 1.0);
        assert_eq!(window_weight(15, 16, 8, false, true), 1.0);
        assert_eq!(window_weight(3, 16, 0, false, false), 1.0);
    }
}
