use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::tables::BobWeights;
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::resize::{Kernel, Taps, taps};
use crate::shaders::deinterlace as shader;
use crate::{DevicePlane, assert_plane};

/// The field of a frame, by the rows it holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Parity {
    Top,
    Bottom,
}

impl Parity {
    /// The first row of the frame the field holds, 0 for the top field and 1 for the bottom.
    pub const fn row_offset(self) -> u32 {
        match self {
            Self::Top => 0,
            Self::Bottom => 1,
        }
    }

    /// The other field of the frame.
    pub const fn other(self) -> Self {
        match self {
            Self::Top => Self::Bottom,
            Self::Bottom => Self::Top,
        }
    }
}

/// The vertical taps that bob a field of `field_height` rows of `parity` to `2 * field_height` rows.
///
/// Output row `y` sits at field position `(y - parity) / 2`, as fmtconv places a field it resizes to a
/// frame. Taps past either end of the field are for the caller to clamp.
pub fn bob_taps(field_height: u32, parity: Parity) -> Taps {
    // fmtconv's `ResampleUtil.cpp` sets `cp_s_v` to 0.25 for a top field and 0.75 for a bottom field,
    // and `cp_d_v` to 0.5 for the frame it makes, for luma and for 4:2:0 `mpeg2` chroma alike.
    // `Scaler.cpp` then starts at `_src_step * center_pos_dst - 1 * center_pos_src`, which with a step
    // of 0.5 is 0 for the top field and -0.5 for the bottom.
    let offset = -(parity.row_offset() as f32) / 2.0;
    let kernel = Kernel::Bicubic { b: 0.0, c: 0.5 };

    taps(2 * field_height, 0.5, offset, &kernel)
}

/// The planes one bob reads and writes.
#[derive(Debug, Clone, Copy)]
pub struct BobPlanes<'a> {
    /// The whole frame, both fields.
    pub frame: DevicePlane<'a>,
    /// The bobbed field, as high as the frame.
    pub output: DevicePlane<'a>,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct BobPush {
    samples: u32,
    width: u32,
    field_height: u32,
    count: u32,
    parity: u32,
    row_stride: u32,
}

/// Bobs the field of `parity` in `frame` to a full-height plane.
///
/// `weights` holds the taps of the field's parity. Rows past the field's ends read its first and last rows.
pub fn bob(client: &GpuClient, planes: BobPlanes<'_>, weights: &BobWeights) -> Result<(), GpuError> {
    let down = weights.taps();
    let parity = weights.parity();

    let width = planes.frame.width();
    let height = planes.frame.height();
    assert!(
        height.is_multiple_of(2) && height >= 2,
        "the frame is {height} rows, expected an even count of at least 2"
    );
    assert_plane(&planes.frame, width, height, "frame");
    assert_plane(&planes.output, width, height, "output");
    assert_eq!(
        down.outputs(),
        height,
        "the table has {} outputs, expected {height}",
        down.outputs()
    );

    let samples = planes.output.samples();
    let kernel = &shader::BOB;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = BobPush {
        samples: samples as u32,
        width,
        field_height: height / 2,
        count: down.count(),
        parity: parity.row_offset(),
        row_stride,
    };
    let bindings = [
        planes.frame.range(),
        down.starts(),
        down.weights(),
        planes.output.range(),
    ];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}
