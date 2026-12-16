use av_toolbox_gpu::{GpuBuffer, GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::{BlockGrid, MotionField, SceneFlag, assert_field, assert_flag};
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::shaders::motion as motion_shaders;
use crate::{DevicePlane, assert_plane};

/// QTGMC's `ProgSADMask` at "Slower".
pub const PROGRESSIVE_SAD_MASK: f32 = 10.0;

/// How many bits of fraction `SimpleResize`'s weights hold.
pub(crate) const WEIGHT_SHIFT: u32 = 14;

/// The weight of a whole sample, `simple_resize_weight_max`.
pub(crate) const WEIGHT_MAX: u32 = 1 << WEIGHT_SHIFT;

/// The rounding added before the shift, `simple_resize_weight_half`.
#[cfg(any(test, feature = "test-support"))]
pub(crate) const WEIGHT_HALF: u32 = WEIGHT_MAX / 2;

/// How many mask bytes lie above 0.
const LEVELS: usize = 255;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct SadMaskPush {
    flag_index: u32,
    width: u32,
    samples: u32,
    row_stride: u32,
    across: u32,
    down: u32,
    inverse_peak: f32,
}

/// MVTools' `ByteNorm` at `gamma = 1` for a block of normalised SAD `sad`.
///
/// The SAD is put on the 8-bit scale, times 255, then `255 × sad × 4 / (ml × blksize²)` is worked out in f64
/// and truncated to a byte, saturating at 255.
pub(crate) fn sad_byte(sad: f32, ml: f32, blksize: u32) -> u32 {
    let mask_norm_factor = 1.0f32 / ml;
    let samples = f64::from(blksize * blksize);
    let sad_norm_factor = 4.0 * f64::from(mask_norm_factor) / samples;
    let sad_8_bit = f64::from(sad) * 255.0;

    let level = 255.0 * (sad_8_bit * sad_norm_factor);
    let saturated = level.min(255.0);

    saturated as u32
}

/// The smallest SAD giving each mask byte from 1 to 255.
///
/// [sad_byte] never falls as the SAD grows, so a block's byte is how many of these it reaches. Each is found
/// by bisecting the bit patterns of positive f32s, which sort as the values do.
fn byte_thresholds(ml: f32, blksize: u32) -> Vec<f32> {
    let highest = f32::INFINITY.to_bits();

    let mut thresholds = Vec::with_capacity(LEVELS);
    for level in 1..=LEVELS as u32 {
        let mut low = 0u32;
        let mut high = highest;
        while low < high {
            let middle = low + (high - low) / 2;
            let sad = f32::from_bits(middle);

            if sad_byte(sad, ml, blksize) >= level {
                high = middle;
            } else {
                low = middle + 1;
            }
        }

        thresholds.push(f32::from_bits(low));
    }

    thresholds
}

/// MVTools' `InitTables` from `SimpleResize.cpp`, resizing `input` samples to `output`.
///
/// Each output reads the pair of inputs from its offset, the second weighed by its weight out of
/// [WEIGHT_MAX]. Positions are worked out in f32 as MVTools does. With one input, the last outputs have an
/// offset of -1 and a weight of [WEIGHT_MAX], so they read only the input.
pub(crate) fn simple_resize_tables(output: u32, input: u32) -> (Vec<i32>, Vec<u32>) {
    let leftmost = 0.5f32;
    let rightmost = input as f32 - 0.5;
    let leftmost_index = (leftmost as i32).max(0);
    let rightmost_index = (rightmost as i32).min(input as i32 - 1);

    let mut offsets = Vec::with_capacity(output as usize);
    let mut weights = Vec::with_capacity(output as usize);
    for index in 0..output {
        let position = (index as f32 + 0.5) * input as f32 / output as f32;

        let (offset, weight) = if position <= leftmost {
            (leftmost_index, 0.0f32)
        } else if position >= rightmost {
            (rightmost_index - 1, 1.0f32)
        } else {
            let offset = (position - leftmost) as i32;
            (offset, position - leftmost - offset as f32)
        };

        offsets.push(offset);
        weights.push((weight * WEIGHT_MAX as f32) as u32);
    }

    (offsets, weights)
}

/// The resize of `blocks` blocks to `covered` samples as `(first block, weight)` pairs for a plane `length`
/// long.
///
/// Samples past the covered area take the last covered sample's pair. The first block is clamped into the
/// grid, which only moves reads that weigh 0.
fn axis_table(covered: u32, blocks: u32, length: u32) -> Vec<u32> {
    let (offsets, weights) = simple_resize_tables(covered, blocks);
    let last = covered as usize - 1;

    let mut table = Vec::with_capacity(2 * length as usize);
    for index in 0..length as usize {
        let source = index.min(last);
        let first = offsets[source].clamp(0, blocks as i32 - 1);

        table.push(first as u32);
        table.push(weights[source]);
    }

    table
}

/// The width and height the blocks of `grid` cover, MVTools' `nWidthB` and `nHeightB`.
pub(crate) fn covered_area(grid: &BlockGrid) -> (u32, u32) {
    let width = (grid.across - 1) * grid.step + grid.blksize;
    let height = (grid.down - 1) * grid.step + grid.blksize;

    (width, height)
}

/// The tables [sad_mask] reads for one grid, threshold and output size, uploaded once.
///
/// Each SAD byte's threshold comes from `ml` and the grid's block size. The resize tables map each column
/// and row of the output to the blocks around it, as `SimpleResize` does.
pub struct SadMaskTables {
    thresholds: GpuBuffer,
    across: GpuBuffer,
    down: GpuBuffer,
    grid: BlockGrid,
    width: u32,
    height: u32,
}

impl SadMaskTables {
    /// The tables for masks of `width` by `height` from fields on `grid`, at `ml`.
    pub fn new(
        client: &GpuClient,
        grid: &BlockGrid,
        ml: f32,
        (width, height): (u32, u32),
    ) -> Result<Self, GpuError> {
        assert!(
            ml > 0.0 && ml.is_finite(),
            "ml is {ml}, expected a positive value"
        );
        assert!(grid.blocks() > 0, "the grid holds no blocks");

        let (covered_width, covered_height) = covered_area(grid);
        let thresholds = byte_thresholds(ml, grid.blksize);
        let across_table = axis_table(covered_width, grid.across, width);
        let down_table = axis_table(covered_height, grid.down, height);

        let thresholds_buffer = client.upload_read_only(&thresholds)?;
        let across_buffer = client.upload_read_only(&across_table)?;
        let down_buffer = client.upload_read_only(&down_table)?;

        Ok(Self {
            thresholds: thresholds_buffer,
            across: across_buffer,
            down: down_buffer,
            grid: *grid,
            width,
            height,
        })
    }

    /// The thresholds and both resize tables as planes.
    fn planes(&self) -> [DevicePlane<'_>; 3] {
        [
            DevicePlane::whole(&self.thresholds, LEVELS as u32, 1),
            DevicePlane::whole(&self.across, 2 * self.width, 1),
            DevicePlane::whole(&self.down, 2 * self.height, 1),
        ]
    }
}

/// Writes MVTools' `Mask(kind=1)` of `field` as a plane between 0 and 1, zero where `flag` is set.
///
/// This follows `Mask` at `time = 100`, `gamma = 1` and `ysc = 0`. Each block's SAD becomes a byte as
/// `ByteNorm` makes it with the `ml` of `tables`, and the bytes are resized to the area the blocks cover as
/// `SimpleResize` does, in fixed point. Columns and rows past the covered area repeat its last column and
/// row, and a byte is stored as its value times `1 / 255`.
pub fn sad_mask(
    client: &GpuClient,
    field: &MotionField<'_>,
    flag: SceneFlag<'_>,
    tables: &SadMaskTables,
    output: DevicePlane<'_>,
) -> Result<(), GpuError> {
    assert_field(field);
    assert_flag(&flag);
    assert_eq!(
        field.grid, tables.grid,
        "the field and the tables are on other grids"
    );

    let grid = &field.grid;
    let (width, height) = (tables.width, tables.height);
    assert_plane(&output, width, height, "output");

    let [threshold_plane, across_plane, down_plane] = tables.planes();
    assert_plane(&threshold_plane, LEVELS as u32, 1, "thresholds");
    assert_plane(&across_plane, 2 * width, 1, "across table");
    assert_plane(&down_plane, 2 * height, 1, "down table");

    let samples = output.samples();
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, motion_shaders::SAD_MASK.workgroup[0], max_workgroups);
    let push = SadMaskPush {
        flag_index: flag.index,
        width,
        samples: samples as u32,
        row_stride,
        across: grid.across,
        down: grid.down,
        inverse_peak: 1.0f32 / 255.0,
    };
    let bindings = [
        field.planes.sads.range(),
        threshold_plane.range(),
        across_plane.range(),
        down_plane.range(),
        flag.flags.range(),
        output.range(),
    ];

    launch_groups(client, &motion_shaders::SAD_MASK, &[], &push, &bindings, groups)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_threshold_is_the_first_sad_reaching_its_byte() {
        for (ml, blksize) in [(10.0, 16), (10.0, 8), (20.0, 4), (3.0, 32)] {
            let thresholds = byte_thresholds(ml, blksize);

            for (index, threshold) in thresholds.iter().enumerate() {
                let level = index as u32 + 1;
                let below = f32::from_bits(threshold.to_bits() - 1);

                assert!(
                    sad_byte(*threshold, ml, blksize) >= level,
                    "ml {ml} level {level}"
                );
                assert!(sad_byte(below, ml, blksize) < level, "ml {ml} level {level}");
            }
        }
    }

    #[test]
    fn three_blocks_to_eight_samples_match_init_tables() {
        let (offsets, weights) = simple_resize_tables(8, 3);

        assert_eq!(offsets, [0, 0, 0, 0, 1, 1, 1, 1]);
        assert_eq!(weights, [0, 1024, 7168, 13312, 3072, 9216, 15360, 16384]);
    }

    #[test]
    fn one_block_reads_only_itself() {
        let (offsets, weights) = simple_resize_tables(4, 1);

        assert_eq!(offsets, [0, 0, -1, -1]);
        assert_eq!(weights, [0, 0, WEIGHT_MAX, WEIGHT_MAX]);
        assert_eq!(
            axis_table(4, 1, 6),
            [0, 0, 0, 0, 0, 16384, 0, 16384, 0, 16384, 0, 16384]
        );
    }
}
