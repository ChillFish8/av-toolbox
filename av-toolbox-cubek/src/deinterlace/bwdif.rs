use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use crate::dispatch::{launch_groups, row_stride_1d};
use crate::shaders::deinterlace as shader;
use crate::{DevicePlane, assert_plane};

/// The fewest rows a plane needs for a bwdif field pass.
pub const BWDIF_MIN_ROWS: u32 = 4;

#[cfg(any(test, feature = "test-support"))]
pub(crate) const LOW_CENTRE: f32 = 4309.0 / 8192.0;
#[cfg(any(test, feature = "test-support"))]
pub(crate) const LOW_OUTER: f32 = 213.0 / 8192.0;
#[cfg(any(test, feature = "test-support"))]
pub(crate) const HIGH_CENTRE: f32 = 5570.0 / 8192.0;
#[cfg(any(test, feature = "test-support"))]
pub(crate) const HIGH_NEAR: f32 = 3801.0 / 8192.0;
#[cfg(any(test, feature = "test-support"))]
pub(crate) const HIGH_FAR: f32 = 1016.0 / 8192.0;
#[cfg(any(test, feature = "test-support"))]
pub(crate) const CUBIC_CENTRE: f32 = 5077.0 / 8192.0;
#[cfg(any(test, feature = "test-support"))]
pub(crate) const CUBIC_OUTER: f32 = 981.0 / 8192.0;

/// The planes one bwdif field pass reads and writes, all f32 code values of one size.
#[derive(Debug, Clone, Copy)]
pub struct BwdifPlanes<'a> {
    pub previous: DevicePlane<'a>,
    pub current: DevicePlane<'a>,
    pub next: DevicePlane<'a>,
    /// A spatial prediction of the rebuilt rows, read in place of bwdif's own cubic.
    pub spatial: Option<DevicePlane<'a>>,
    pub output: DevicePlane<'a>,
}

/// Which rows a bwdif field pass rebuilds, and when the field it keeps was captured.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct BwdifField {
    /// The parity of the rows rebuilt, 0 for the even rows and 1 for the odd rows.
    pub rebuilt: u32,
    /// Whether the kept field is the first of its frame.
    ///
    /// The rebuilt rows of a first field are judged against the previous frame and this one, and those of a
    /// second field against this frame and the next.
    pub first: bool,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct BwdifPush {
    samples: u32,
    width: u32,
    height: u32,
    rebuilt: u32,
    row_stride: u32,
}

/// Rebuilds the rows of parity `field.rebuilt` of `planes.current` into `planes.output`, copying the others.
///
/// A rebuilt sample blends a spatial prediction with the same sample of the neighbouring fields, clamped by
/// how much the area moves. The prediction is bwdif's cubic down the column, or `planes.spatial` when given.
pub fn bwdif_field(client: &GpuClient, planes: BwdifPlanes<'_>, field: BwdifField) -> Result<(), GpuError> {
    let width = planes.output.width();
    let height = planes.output.height();

    assert!(
        height >= BWDIF_MIN_ROWS,
        "bwdif needs at least {BWDIF_MIN_ROWS} rows, got {height}"
    );
    assert!(
        field.rebuilt < 2,
        "bwdif rebuilds rows of parity 0 or 1, not {}",
        field.rebuilt
    );
    assert_plane(&planes.previous, width, height, "previous");
    assert_plane(&planes.current, width, height, "current");
    assert_plane(&planes.next, width, height, "next");
    assert_plane(&planes.output, width, height, "output");
    if let Some(spatial) = &planes.spatial {
        assert_plane(spatial, width, height, "spatial");
    }

    let (earlier, later) = if field.first {
        (planes.previous, planes.current)
    } else {
        (planes.current, planes.next)
    };

    let has_spatial = u32::from(planes.spatial.is_some());
    let spatial = planes.spatial.unwrap_or(planes.current);

    let samples = planes.output.samples();
    let kernel = &shader::BWDIF;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = BwdifPush {
        samples: samples as u32,
        width,
        height,
        rebuilt: field.rebuilt,
        row_stride,
    };
    let bindings = [
        planes.previous.range(),
        planes.current.range(),
        planes.next.range(),
        earlier.range(),
        later.range(),
        spatial.range(),
        planes.output.range(),
    ];

    launch_groups(client, kernel, &[has_spatial], &push, &bindings, groups)
}
