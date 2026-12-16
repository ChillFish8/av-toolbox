use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use crate::dispatch::{launch_groups, row_stride_1d};
use crate::shaders::ivtc as shader;
use crate::{DevicePlane, assert_plane};

/// The size of one half block of a plane, half of VDecimate's `blockx` and `blocky` scaled down by the
/// plane's subsampling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HalfBlocks {
    pub x: u32,
    pub y: u32,
}

/// How many half blocks cover a plane `width` by `height`, across and then down.
///
/// A half block cut short by the right or bottom edge still counts.
pub fn half_block_grid(width: u32, height: u32, half: HalfBlocks) -> (u32, u32) {
    let across = width.div_ceil(half.x);
    let down = height.div_ceil(half.y);

    (across, down)
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct HalfBlockDifferencesPush {
    units: u32,
    width: u32,
    height: u32,
    half_x: u32,
    half_y: u32,
    across: u32,
    row_stride: u32,
}

/// The two planes one half block difference compares and the cells it writes.
///
/// `cells` holds one `u32` per cell of the luma grid, row by row.
#[derive(Debug, Clone, Copy)]
pub struct BlockPlanes<'a> {
    pub previous: DevicePlane<'a>,
    pub current: DevicePlane<'a>,
    pub cells: DevicePlane<'a>,
}

/// Sums `|previous - current|` over every half block of one plane, the way VDecimate's `calcMetric` does.
///
/// `across` is how many cells the luma grid has in each row. A cell past this plane's own grid is set to 0.
pub fn half_block_differences(
    client: &GpuClient,
    planes: BlockPlanes<'_>,
    half: HalfBlocks,
    across: u32,
) -> Result<(), GpuError> {
    let width = planes.previous.width();
    let height = planes.previous.height();
    assert_plane(&planes.previous, width, height, "previous");
    assert_plane(&planes.current, width, height, "current");
    assert!(
        half.x > 0 && half.y > 0,
        "a half block is {}x{}, expected at least one sample each way",
        half.x,
        half.y,
    );

    let units = planes.cells.samples();
    assert!(
        across > 0 && units.is_multiple_of(across as usize),
        "the cells hold {units} values, which is not whole rows of {across}",
    );

    let down = (units / across as usize) as u32;
    let (plane_across, plane_down) = half_block_grid(width, height, half);
    assert!(
        plane_across <= across && plane_down <= down,
        "the plane has {plane_across}x{plane_down} half blocks, more than the {across}x{down} cells",
    );

    let kernel = &shader::HALF_BLOCK_DIFFERENCES;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(units, kernel.workgroup[0], max_workgroups);
    let push = HalfBlockDifferencesPush {
        units: units as u32,
        width,
        height,
        half_x: half.x,
        half_y: half.y,
        across,
        row_stride,
    };
    let bindings = [
        planes.previous.range(),
        planes.current.range(),
        planes.cells.range(),
    ];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}

/// VDecimate's two measures of how much a frame differs from the one before.
///
/// `max_block` is the highest sum of a 2x2 window of half blocks, which is a whole block, and `total` the
/// sum of every half block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecimateMetric {
    pub max_block: i64,
    pub total: i64,
}

impl DecimateMetric {
    /// Folds a grid of half block sums, `across` cells by `down`, into the two measures.
    ///
    /// Windows overlap, one cell apart. `max_block` is -1 when the grid is one cell across or down, as there
    /// is no window.
    pub fn from_cells(cells: &[u64], across: usize, down: usize) -> Self {
        assert_eq!(cells.len(), across * down, "the cells should be {across}x{down}");

        let mut max_block = -1i64;
        for row in 0..down.saturating_sub(1) {
            for column in 0..across.saturating_sub(1) {
                let top = row * across + column;
                let bottom = top + across;
                let window = cells[top] + cells[top + 1] + cells[bottom] + cells[bottom + 1];
                max_block = max_block.max(window as i64);
            }
        }

        let total: u64 = cells.iter().sum();

        Self {
            max_block,
            total: total as i64,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_grid_one_cell_across_has_no_window() {
        let metric = DecimateMetric::from_cells(&[5, 7], 1, 2);

        assert_eq!(
            metric,
            DecimateMetric {
                max_block: -1,
                total: 12
            }
        );
    }

    #[test]
    fn the_highest_window_is_the_max_block() {
        let cells = [1, 2, 3, 4, 5, 6, 7, 8, 100];

        let metric = DecimateMetric::from_cells(&cells, 3, 3);

        assert_eq!(metric.max_block, 5 + 6 + 8 + 100);
        assert_eq!(metric.total, 136);
    }

    #[test]
    fn a_short_half_block_still_counts() {
        let half = HalfBlocks { x: 16, y: 16 };

        assert_eq!(half_block_grid(33, 16, half), (3, 1));
    }
}
