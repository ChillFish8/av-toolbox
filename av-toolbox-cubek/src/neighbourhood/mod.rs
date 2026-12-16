mod chain;
mod median;
mod min_blur;
mod prewitt;
#[cfg(test)]
mod tests;

use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

pub use self::chain::{ChainPlanes, Step, chain, chain_with_edge};
pub use self::median::median;
pub use self::min_blur::{BinomialChain, MinBlurPlanes, median_of_three, median_of_three_sample, min_blur};
pub use self::prewitt::prewitt;
pub use crate::Edge;
pub use crate::blur::Smooth;
use crate::blur::{self, FilterPlanes, Storage};
use crate::dispatch::launch_2d;
use crate::shaders::neighbourhood as nbhd_shaders;
use crate::{DevicePlane, assert_plane};

/// The plane one neighbourhood operation reads and the plane it writes, both f32 and one size.
#[derive(Debug, Clone, Copy)]
pub struct NeighbourPlanes<'a> {
    pub input: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum Extreme {
    Maximum,
    Minimum,
}

/// Which of the 8 neighbours an extreme looks at. The centre always counts.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum Shape {
    /// All 8.
    Square,
    /// Top, left, right and bottom.
    Plus,
    /// Left and right.
    Horizontal,
    /// Top and bottom.
    Vertical,
    /// Top left, top right, bottom left and bottom right.
    Corners,
}

impl Shape {
    fn code(self) -> u32 {
        match self {
            Self::Square => 0,
            Self::Plus => 1,
            Self::Horizontal => 2,
            Self::Vertical => 3,
            Self::Corners => 4,
        }
    }
}

/// Moves a sample toward the mean of its 8 neighbours, as havsfunc's `std.Inflate`/`std.Deflate` do.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum Spread {
    /// Replaces the sample with the mean when the mean is larger.
    Inflate,
    /// Replaces the sample with the mean when the mean is smaller.
    Deflate,
}

/// How a run of maximum or minimum passes grows a region, as havsfunc's `mt_expand_multi` does.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum Expansion {
    Rectangle,
    Ellipse,
}

/// The shape of each pass that grows a region by `horizontal` and `vertical` steps.
///
/// While both axes have steps left a pass is square, or for an ellipse plus-shaped unless the
/// horizontal steps left leave 1 over a multiple of 3. Once only one axis has steps left each pass
/// moves along that axis.
pub fn expansion_passes(horizontal: u32, vertical: u32, expansion: Expansion) -> Vec<Shape> {
    let mut passes = Vec::new();
    let mut across = horizontal;
    let mut down = vertical;

    while across > 0 || down > 0 {
        let shape = if across > 0 && down > 0 {
            let plus = expansion == Expansion::Ellipse && across % 3 != 1;
            if plus { Shape::Plus } else { Shape::Square }
        } else if across > 0 {
            Shape::Horizontal
        } else {
            Shape::Vertical
        };

        passes.push(shape);
        across = across.saturating_sub(1);
        down = down.saturating_sub(1);
    }

    passes
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(super) struct PlanePush {
    pub(super) width: u32,
    pub(super) height: u32,
}

/// Writes the largest or smallest value among each sample and its neighbours in `shape`.
pub fn extreme(
    client: &GpuClient,
    planes: NeighbourPlanes<'_>,
    extreme: Extreme,
    shape: Shape,
) -> Result<(), GpuError> {
    let width = planes.input.width();
    let height = planes.input.height();
    assert_plane(&planes.input, width, height, "input");
    assert_plane(&planes.output, width, height, "output");

    let push = PlanePush { width, height };
    let spec = [shape.code(), u32::from(extreme == Extreme::Maximum)];
    let bindings = [planes.input.range(), planes.output.range()];

    launch_2d(
        client,
        &nbhd_shaders::EXTREME,
        &spec,
        &push,
        &bindings,
        width,
        height,
    )
}

/// Blurs a plane with a 3x3 kernel.
pub fn smooth(client: &GpuClient, planes: NeighbourPlanes<'_>, smooth: Smooth) -> Result<(), GpuError> {
    smooth_with_edge(client, planes, smooth, Edge::Reflect)
}

/// The same as [smooth], reading past the plane's edge as `edge` says.
pub fn smooth_with_edge(
    client: &GpuClient,
    planes: NeighbourPlanes<'_>,
    smooth: Smooth,
    edge: Edge,
) -> Result<(), GpuError> {
    let filter_planes = FilterPlanes {
        input: planes.input,
        output: planes.output,
    };

    blur::smooth(client, filter_planes, smooth, edge, Storage::F32)
}

/// Moves each sample to the mean of its 8 neighbours when the mean is larger for inflate, or
/// smaller for deflate.
pub fn spread(client: &GpuClient, planes: NeighbourPlanes<'_>, spread: Spread) -> Result<(), GpuError> {
    spread_with_edge(client, planes, spread, Edge::Reflect)
}

/// The same as [spread], reading past the plane's edge as `edge` says.
pub fn spread_with_edge(
    client: &GpuClient,
    planes: NeighbourPlanes<'_>,
    spread: Spread,
    edge: Edge,
) -> Result<(), GpuError> {
    let width = planes.input.width();
    let height = planes.input.height();
    assert_plane(&planes.input, width, height, "input");
    assert_plane(&planes.output, width, height, "output");

    let push = PlanePush { width, height };
    let spec = [u32::from(spread == Spread::Inflate), edge.as_spec()];
    let bindings = [planes.input.range(), planes.output.range()];

    launch_2d(
        client,
        &nbhd_shaders::SPREAD,
        &spec,
        &push,
        &bindings,
        width,
        height,
    )
}
