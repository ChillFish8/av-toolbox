use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::{MotionField, assert_field};
use crate::DevicePlane;
use crate::dispatch::launch_groups;
use crate::shaders::motion as motion_shaders;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct SceneFlagPush {
    flag_index: u32,
    blocks: u32,
    thscd2: u32,
    threshold: f32,
}

/// MVTools' scene-change rule. A field with more than `thscd2` of every 255 blocks above `thscd1` is a
/// scene change.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SceneChange {
    /// Per 8x8 block, on the 8-bit scale.
    pub thscd1: f32,
    pub thscd2: u32,
}

impl SceneChange {
    /// `thscd1` as a normalised SAD of a block `blksize` across.
    pub fn threshold(&self, blksize: u32) -> f32 {
        normalised_threshold(self.thscd1, blksize)
    }
}

/// An 8-bit, 8x8 block threshold as a normalised SAD of a block `blksize` across.
pub(crate) fn normalised_threshold(value: f32, blksize: u32) -> f32 {
    let samples = (blksize * blksize) as f32;

    value * samples / 64.0 / 255.0
}

/// One field's flag in a plane of `u32` flags, 1 where the field is a scene change.
#[derive(Debug, Clone, Copy)]
pub struct SceneFlag<'a> {
    pub flags: DevicePlane<'a>,
    pub index: u32,
}

/// Asserts that `flag` points inside its plane.
pub(crate) fn assert_flag(flag: &SceneFlag<'_>) {
    let held = flag.flags.samples();

    assert!(
        (flag.index as usize) < held,
        "the flag index is {}, but its plane holds {held}",
        flag.index
    );
}

/// Writes one flag per field into `flags`, 1 where the field is a scene change under `rule`.
///
/// `flags` is a plane of `u32`, `fields.len()` wide and 1 high. A field is a scene change when more than
/// `rule.thscd2` of every 255 blocks have a SAD above `rule.thscd1`. There must be at least one field,
/// all on one grid.
pub fn scene_change_flags(
    client: &GpuClient,
    fields: &[MotionField<'_>],
    flags: DevicePlane<'_>,
    rule: SceneChange,
) -> Result<(), GpuError> {
    let first = fields
        .first()
        .expect("scene_change_flags needs at least one field");
    let grid = first.grid;
    assert!(
        rule.thscd2 <= 255,
        "thscd2 is {}, expected at most 255",
        rule.thscd2
    );
    assert!(
        grid.blocks() <= (u32::MAX / 255) as usize,
        "{} blocks per field are too many to count",
        grid.blocks()
    );
    crate::assert_plane(&flags, fields.len() as u32, 1, "flags");

    for field in fields {
        assert_field(field);
        assert_eq!(field.grid, grid, "the fields' grids differ");
    }

    let threshold = rule.threshold(grid.blksize);
    let blocks = grid.blocks() as u32;
    let flags_range = flags.range();

    for (index, field) in fields.iter().enumerate() {
        let push = SceneFlagPush {
            flag_index: index as u32,
            blocks,
            thscd2: rule.thscd2,
            threshold,
        };
        let bindings = [field.planes.sads.range(), flags_range];

        launch_groups(
            client,
            &motion_shaders::SCENE_FLAG,
            &[],
            &push,
            &bindings,
            [1, 1, 1],
        )?;
    }

    Ok(())
}
