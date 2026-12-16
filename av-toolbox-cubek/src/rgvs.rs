use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use crate::blur::{self, FilterPlanes, Smooth, Storage};
use crate::dispatch::{launch_2d, launch_groups, row_stride_1d};
use crate::shaders::neighbourhood as nbhd_shaders;
use crate::{DevicePlane, Edge};

/// Which RemoveGrain Repair mode runs.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum RepairMode {
    /// Clamps the clip between the least and greatest of the reference's 3x3 neighbourhood.
    One,
    /// Clamps the clip between the second least and second greatest of the reference's 3x3
    /// neighbourhood.
    Two,
    /// Clamps the clip between the reference's third and sixth ranked neighbours, each pulled
    /// towards the reference's centre.
    Thirteen,
    /// Clamps the clip between the reference's pair bounds, pulled towards the reference's centre.
    Seventeen,
    /// Clamps the reference's centre to the clip's value widened by the reference's pair bounds.
    TwentyFour,
}

impl RepairMode {
    /// The mode this repository supports for Repair's numbered `mode`, or `None` for every other
    /// number.
    pub fn from_number(mode: u32) -> Option<Self> {
        match mode {
            1 => Some(Self::One),
            2 => Some(Self::Two),
            13 => Some(Self::Thirteen),
            17 => Some(Self::Seventeen),
            24 => Some(Self::TwentyFour),
            _ => None,
        }
    }

    fn number(self) -> u32 {
        match self {
            Self::One => 1,
            Self::Two => 2,
            Self::Thirteen => 13,
            Self::Seventeen => 17,
            Self::TwentyFour => 24,
        }
    }
}

/// Which RemoveGrain mode runs.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum RemoveGrainMode {
    /// Clamps the centre to whichever pair bound costs least to reach, weighted by the pair's
    /// spread.
    Seven,
    /// Averages the 3x3 window with a binomial weighting of 4 for the centre, 2 for each edge and
    /// 1 for each corner.
    Eleven,
    /// Clamps the centre between the plane's pair bounds.
    Seventeen,
    /// Clamps the centre between the least and greatest of the pair averages.
    TwentyTwo,
}

impl RemoveGrainMode {
    /// The RemoveGrain mode with this number, or `None` if it is unsupported.
    pub fn from_number(mode: u32) -> Option<Self> {
        match mode {
            7 => Some(Self::Seven),
            11 => Some(Self::Eleven),
            17 => Some(Self::Seventeen),
            22 => Some(Self::TwentyTwo),
            _ => None,
        }
    }

    fn number(self) -> u32 {
        match self {
            Self::Seven => 7,
            Self::Eleven => 11,
            Self::Seventeen => 17,
            Self::TwentyTwo => 22,
        }
    }
}

/// Which samples RemoveGrain reads at the first and last row and column of the plane.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum GrainBorder {
    /// Keeps the first and last row and column unchanged, as rgvs does.
    Copy,
    /// Filters the first and last row and column too, reading past the edge through
    /// [reflect](fn@crate::reflect).
    Reflect,
}

impl GrainBorder {
    fn code(self) -> u32 {
        match self {
            Self::Copy => 0,
            Self::Reflect => 1,
        }
    }
}

/// The planes one repair reads and writes, all f32 and one size.
#[derive(Debug, Clone, Copy)]
pub struct RepairPlanes<'a> {
    pub clip: DevicePlane<'a>,
    pub reference: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
}

/// The plane one RemoveGrain operation reads and the plane it writes, both f32 and one size.
#[derive(Debug, Clone, Copy)]
pub struct RemoveGrainPlanes<'a> {
    pub input: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PlanePush {
    width: u32,
    height: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct CopyBorderPush {
    width: u32,
    height: u32,
    ring: u32,
    row_stride: u32,
}

fn ring_samples(width: u32, height: u32) -> u32 {
    if height == 1 {
        return width;
    }

    2 * width + 2 * (height - 2)
}

/// Repairs `clip` from `reference` with RemoveGrain's `mode`.
///
/// The first and last row and column of the clip are copied unchanged, as rgvs does.
pub fn repair(client: &GpuClient, planes: RepairPlanes<'_>, mode: RepairMode) -> Result<(), GpuError> {
    let width = planes.clip.width();
    let height = planes.clip.height();
    let push = PlanePush { width, height };
    let spec = [mode.number()];
    let bindings = [
        planes.clip.range(),
        planes.reference.range(),
        planes.output.range(),
    ];

    launch_2d(
        client,
        &nbhd_shaders::REPAIR,
        &spec,
        &push,
        &bindings,
        width,
        height,
    )
}

/// Runs RemoveGrain's `mode` on `planes.input` into `planes.output`.
///
/// With [GrainBorder::Copy], the first and last row and column of
/// the plane are copied unchanged, as rgvs does. With
/// [GrainBorder::Reflect], they are filtered too, reading past
/// the edge through [reflect](fn@crate::reflect).
pub fn remove_grain(
    client: &GpuClient,
    planes: RemoveGrainPlanes<'_>,
    mode: RemoveGrainMode,
    border: GrainBorder,
) -> Result<(), GpuError> {
    if mode == RemoveGrainMode::Eleven {
        return remove_grain_eleven(client, planes, border);
    }

    let width = planes.input.width();
    let height = planes.input.height();
    let push = PlanePush { width, height };
    let spec = [mode.number(), border.code()];
    let bindings = [planes.input.range(), planes.output.range()];

    launch_2d(
        client,
        &nbhd_shaders::REMOVE_GRAIN,
        &spec,
        &push,
        &bindings,
        width,
        height,
    )
}

fn remove_grain_eleven(
    client: &GpuClient,
    planes: RemoveGrainPlanes<'_>,
    border: GrainBorder,
) -> Result<(), GpuError> {
    let filter_planes = FilterPlanes {
        input: planes.input,
        output: planes.output,
    };

    blur::smooth(
        client,
        filter_planes,
        Smooth::Binomial,
        Edge::Reflect,
        Storage::F32,
    )?;

    if border == GrainBorder::Copy {
        copy_border(client, planes)?;
    }

    Ok(())
}

fn copy_border(client: &GpuClient, planes: RemoveGrainPlanes<'_>) -> Result<(), GpuError> {
    let width = planes.input.width();
    let height = planes.input.height();
    let ring = ring_samples(width, height);
    let max_workgroups = client.properties().max_workgroups;
    let kernel = &nbhd_shaders::COPY_BORDER;
    let (groups, row_stride) = row_stride_1d(ring as usize, kernel.workgroup[0], max_workgroups);
    let push = CopyBorderPush {
        width,
        height,
        ring,
        row_stride,
    };
    let bindings = [planes.input.range(), planes.output.range()];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}
