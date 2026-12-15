use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use crate::dispatch::{launch_groups, row_stride_1d};
use crate::shaders::motion as motion_shaders;
use crate::{DevicePlane, assert_plane};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct DownscalePush {
    source_width: u32,
    source_height: u32,
    width: u32,
    samples: u32,
    row_stride: u32,
}

/// The size of pyramid `level` for a frame `width` by `height`, each level half the one before and
/// never under 1.
pub fn level_dims(width: u32, height: u32, level: u32) -> (u32, u32) {
    let mut level_width = width;
    let mut level_height = height;
    for _ in 0..level {
        level_width = (level_width / 2).max(1);
        level_height = (level_height / 2).max(1);
    }

    (level_width, level_height)
}

/// One frame's luma at every level, each `f32` between 0 and 1.
///
/// Level 0 is the normalised luma itself, and each level after it is sized by [level_dims].
pub struct Pyramid<'a> {
    pub levels: Vec<DevicePlane<'a>>,
}

impl Pyramid<'_> {
    pub fn width(&self) -> u32 {
        self.levels[0].width()
    }

    pub fn height(&self) -> u32 {
        self.levels[0].height()
    }
}

/// Fills every level of `pyramid` after the first from the level before it.
///
/// Each sample is the mean of a 2x2 group, the last row or column repeated where the group runs past the
/// edge.
pub fn build_pyramid(client: &GpuClient, pyramid: &Pyramid<'_>) -> Result<(), GpuError> {
    let width = pyramid.width();
    let height = pyramid.height();
    for (level, plane) in pyramid.levels.iter().enumerate() {
        let (level_width, level_height) = level_dims(width, height, level as u32);
        let name = format!("pyramid level {level}");
        assert_plane(plane, level_width, level_height, &name);
    }

    let max_workgroups = client.properties().max_workgroups;
    let workgroup_x = motion_shaders::DOWNSCALE.workgroup[0];

    for pair in pyramid.levels.windows(2) {
        let source = &pair[0];
        let output = &pair[1];
        let samples = output.samples();
        let (groups, row_stride) = row_stride_1d(samples, workgroup_x, max_workgroups);
        let push = DownscalePush {
            source_width: source.width(),
            source_height: source.height(),
            width: output.width(),
            samples: samples as u32,
            row_stride,
        };
        let bindings = [source.range(), output.range()];

        launch_groups(client, &motion_shaders::DOWNSCALE, &[], &push, &bindings, groups)?;
    }

    Ok(())
}
