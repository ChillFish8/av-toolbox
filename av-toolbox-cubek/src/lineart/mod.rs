#[cfg(test)]
mod tests;

use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use crate::blur::{self, FilterPlanes, Storage, fixed_workgroups};
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::neighbourhood::{Extreme, NeighbourPlanes, Shape, Smooth, extreme, smooth};
use crate::shaders::analysis as analysis_shaders;
use crate::warp::WarpParams;
use crate::{DevicePlane, Edge, assert_plane, assert_plane_sized};

/// The planes one merge reads and writes, all f32 and one size.
#[derive(Debug, Clone, Copy)]
pub struct MergePlanes<'a> {
    /// The unfiltered plane.
    pub input: DevicePlane<'a>,
    /// The filtered plane, overwritten with the merge.
    pub filtered: DevicePlane<'a>,
    /// The weight of the filtered plane at each sample, between 0 and `weight_peak`.
    pub weight: DevicePlane<'a>,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct MergePush {
    samples: u32,
    row_stride: u32,
    weight_peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ClampedMergePush {
    samples: u32,
    row_stride: u32,
    weight_peak: f32,
    peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct SbrPush {
    width: u32,
    height: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct VinversePush {
    samples: u32,
    row_stride: u32,
    contra_str: f32,
    scl: f32,
    limit: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct LimitPush {
    samples: u32,
    row_stride: u32,
    limit: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct DarkenPush {
    samples: u32,
    row_stride: u32,
    cap: f32,
    thr: f32,
    s: f32,
    n: f32,
    peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct LineWeightPush {
    samples: u32,
    row_stride: u32,
    n: f32,
    t: f32,
    peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ThinPush {
    samples: u32,
    row_stride: u32,
    s: f32,
    n: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ToonDifferencePush {
    samples: u32,
    row_stride: u32,
    n: f32,
    peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ToonLimitPush {
    samples: u32,
    row_stride: u32,
    n: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ToonPush {
    samples: u32,
    row_stride: u32,
    l: f32,
    u: f32,
    strength: f32,
}

/// Writes `input + (filtered - input) * weight / weight_peak` into `filtered`.
pub fn merge(client: &GpuClient, planes: MergePlanes<'_>, weight_peak: f32) -> Result<(), GpuError> {
    let width = planes.filtered.width();
    let height = planes.filtered.height();
    assert_plane(&planes.input, width, height, "merge input");
    assert_plane(&planes.filtered, width, height, "merge filtered");
    assert_plane(&planes.weight, width, height, "merge weight");

    let samples = planes.filtered.samples();
    let kernel = &analysis_shaders::LINEART_MERGE;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = MergePush {
        samples: samples as u32,
        row_stride,
        weight_peak,
    };
    let bindings = [
        planes.input.range(),
        planes.filtered.range(),
        planes.weight.range(),
    ];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}

/// Writes `input + (clamp(filtered, 0, peak) - input) * weight / weight_peak` into `filtered`.
///
/// Holding `filtered` to the sample range first means a partial weight lands between the input and
/// the filtered plane as it would be stored.
pub fn clamped_merge(
    client: &GpuClient,
    planes: MergePlanes<'_>,
    weight_peak: f32,
    peak: f32,
) -> Result<(), GpuError> {
    let width = planes.filtered.width();
    let height = planes.filtered.height();
    assert_plane(&planes.input, width, height, "clamped_merge input");
    assert_plane(&planes.filtered, width, height, "clamped_merge filtered");
    assert_plane(&planes.weight, width, height, "clamped_merge weight");

    let samples = planes.filtered.samples();
    let kernel = &analysis_shaders::LINEART_CLAMPED_MERGE;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = ClampedMergePush {
        samples: samples as u32,
        row_stride,
        weight_peak,
        peak,
    };
    let bindings = [
        planes.input.range(),
        planes.filtered.range(),
        planes.weight.range(),
    ];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}

/// The vertical `1 2 1` blur over 4, reading past the top and bottom through `reflect`.
pub fn vertical_121(client: &GpuClient, planes: NeighbourPlanes<'_>) -> Result<(), GpuError> {
    let filter_planes = FilterPlanes {
        input: planes.input,
        output: planes.output,
    };

    blur::vertical_121(client, filter_planes, Edge::Reflect, Storage::F32)
}

/// The settings of one vinverse pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VinverseParams {
    /// How strongly the remaining combing is countered.
    pub contra_str: f32,
    /// How much of a correction that fights the input is kept, between 0 and 1.
    pub scl: f32,
    /// The most a sample may move from the input, in code values. `None` leaves it unlimited.
    pub amnt: Option<f32>,
}

/// The planes one vinverse pass reads, writes and uses as scratch, all f32 and one size.
#[derive(Debug, Clone, Copy)]
pub struct VinversePlanes<'a> {
    pub input: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
    pub blurred: DevicePlane<'a>,
    pub sbr: DevicePlane<'a>,
}

/// Writes `input` into `sbr` with part of its comb taken off, in one launch.
fn remove_comb(client: &GpuClient, input: DevicePlane<'_>, sbr: DevicePlane<'_>) -> Result<(), GpuError> {
    let width = sbr.width();
    let height = sbr.height();
    let bytes = size_of::<f32>();
    assert_plane_sized(&input, width, height, bytes, "vinverse input");
    assert_plane_sized(&sbr, width, height, bytes, "vinverse sbr");

    let groups = fixed_workgroups(width, height);
    let push = SbrPush { width, height };
    let bindings = [input.range(), sbr.range()];

    launch_groups(
        client,
        &analysis_shaders::LINEART_SBR,
        &[],
        &push,
        &bindings,
        groups,
    )
}

/// Removes residual combing from `input` the way vs-jetpack's vinverse does, writing `output`.
///
/// The comb is the part of `input` that a vertical `1 2 1` blur removes. The part of that comb a
/// second blur removes is taken off, unless it points against the comb. A contra-sharpening step
/// then restores detail the first step flattened.
pub fn vinverse(
    client: &GpuClient,
    planes: VinversePlanes<'_>,
    params: &VinverseParams,
) -> Result<(), GpuError> {
    remove_comb(client, planes.input, planes.sbr)?;

    let blur_sbr = NeighbourPlanes {
        input: planes.sbr,
        output: planes.blurred,
    };
    vertical_121(client, blur_sbr)?;

    let width = planes.output.width();
    let height = planes.output.height();
    assert_plane(&planes.output, width, height, "vinverse output");

    let samples = planes.output.samples();
    let kernel = &analysis_shaders::LINEART_VINVERSE;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let limit = params.amnt.unwrap_or(f32::MAX);
    let push = VinversePush {
        samples: samples as u32,
        row_stride,
        contra_str: params.contra_str,
        scl: params.scl,
        limit,
    };
    let bindings = [
        planes.input.range(),
        planes.sbr.range(),
        planes.blurred.range(),
        planes.output.range(),
    ];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}

/// The settings of one darken pass, all in the code values of the plane being filtered.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DarkenSettings {
    /// How strongly a line is deepened, `strength / 128`.
    pub s: f32,
    /// The most a sample may grow while looking for its closing, `peak / (protection + 1)`.
    pub limit: f32,
    /// The brightest a closing may be.
    pub cap: f32,
    /// How far a closing must sit above a sample before the sample counts as a line.
    pub thr: f32,
    /// How hard thinning acts, `thinning / 16`. Thinning is off when this is 0.
    pub t: f32,
    /// The middle of the sample range, where a difference of 0 sits.
    pub n: f32,
    /// The largest sample value.
    pub peak: f32,
}

/// The planes one darken pass reads, writes and uses as scratch, all f32 and one size.
#[derive(Debug, Clone, Copy)]
pub struct DarkenPlanes<'a> {
    pub input: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
    /// The plane grown by one sample, then reused for the thinned plane.
    pub maxed: DevicePlane<'a>,
    /// The grown plane held to `limit` above the input.
    pub limited: DevicePlane<'a>,
    pub closed: DevicePlane<'a>,
    pub diff: DevicePlane<'a>,
    /// Where the thinning step finds the darkest difference. It may be the plane of `closed`.
    pub lines: DevicePlane<'a>,
    /// Where the thinning step blurs `lines` into a weight. It may be the plane of `limited`.
    pub blurred: DevicePlane<'a>,
}

/// Darkens the thin lines of `input` the way vs-jetpack's fast_line_darken does, writing `output`.
///
/// A line is a sample whose closing, the plane grown and shrunk by one sample, sits more than `thr`
/// above it. Lines are deepened by `s` times how far they sit below their closing. When `t` is above
/// 0, lines are also thinned, in the areas where the darkest difference around them says a line is
/// present.
pub fn darken(
    client: &GpuClient,
    planes: DarkenPlanes<'_>,
    settings: &DarkenSettings,
) -> Result<(), GpuError> {
    let grow = NeighbourPlanes {
        input: planes.input,
        output: planes.maxed,
    };
    extreme(client, grow, Extreme::Maximum, Shape::Square)?;

    let samples = planes.output.samples();
    let max_workgroups = client.properties().max_workgroups;

    let limit_kernel = &analysis_shaders::LINEART_LIMIT;
    let (limit_groups, limit_stride) = row_stride_1d(samples, limit_kernel.workgroup[0], max_workgroups);
    let limit_push = LimitPush {
        samples: samples as u32,
        row_stride: limit_stride,
        limit: settings.limit,
    };
    let limit_bindings = [planes.input.range(), planes.maxed.range(), planes.limited.range()];
    launch_groups(
        client,
        limit_kernel,
        &[],
        &limit_push,
        &limit_bindings,
        limit_groups,
    )?;

    let shrink = NeighbourPlanes {
        input: planes.limited,
        output: planes.closed,
    };
    extreme(client, shrink, Extreme::Minimum, Shape::Square)?;

    let darken_kernel = &analysis_shaders::LINEART_DARKEN;
    let (darken_groups, darken_stride) = row_stride_1d(samples, darken_kernel.workgroup[0], max_workgroups);
    let darken_push = DarkenPush {
        samples: samples as u32,
        row_stride: darken_stride,
        cap: settings.cap,
        thr: settings.thr,
        s: settings.s,
        n: settings.n,
        peak: settings.peak,
    };
    let darken_bindings = [
        planes.input.range(),
        planes.closed.range(),
        planes.output.range(),
        planes.diff.range(),
    ];
    launch_groups(
        client,
        darken_kernel,
        &[],
        &darken_push,
        &darken_bindings,
        darken_groups,
    )?;

    if settings.t <= 0.0 {
        return Ok(());
    }

    let darkest = NeighbourPlanes {
        input: planes.diff,
        output: planes.lines,
    };
    extreme(client, darkest, Extreme::Minimum, Shape::Square)?;

    let weight_kernel = &analysis_shaders::LINEART_LINE_WEIGHT;
    let (weight_groups, weight_stride) = row_stride_1d(samples, weight_kernel.workgroup[0], max_workgroups);
    let weight_push = LineWeightPush {
        samples: samples as u32,
        row_stride: weight_stride,
        n: settings.n,
        t: settings.t,
        peak: settings.peak,
    };
    let weight_bindings = [planes.lines.range()];
    launch_groups(
        client,
        weight_kernel,
        &[],
        &weight_push,
        &weight_bindings,
        weight_groups,
    )?;

    let spread = NeighbourPlanes {
        input: planes.lines,
        output: planes.blurred,
    };
    smooth(client, spread, Smooth::Box)?;

    let thin_kernel = &analysis_shaders::LINEART_THIN;
    let (thin_groups, thin_stride) = row_stride_1d(samples, thin_kernel.workgroup[0], max_workgroups);
    let thin_push = ThinPush {
        samples: samples as u32,
        row_stride: thin_stride,
        s: settings.s,
        n: settings.n,
    };
    let thin_bindings = [planes.maxed.range(), planes.diff.range()];
    launch_groups(client, thin_kernel, &[], &thin_push, &thin_bindings, thin_groups)?;

    let mix = MergePlanes {
        input: planes.maxed,
        filtered: planes.output,
        weight: planes.blurred,
    };
    merge(client, mix, settings.peak)
}

/// The settings of one toon pass, all in the code values of the plane being filtered.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ToonSettings {
    /// How strongly a line is deepened.
    pub strength: f32,
    /// The darkness at or below which a line is left alone.
    pub l: f32,
    /// The darkness at or above which a line is deepened in full.
    pub u: f32,
    /// The middle of the sample range, where a difference of 0 sits.
    pub n: f32,
    /// The largest sample value.
    pub peak: f32,
    /// The warp that thins the darkness map.
    pub warp: WarpParams,
}

/// The planes finding the darkness map reads, writes and uses as scratch, all f32 and one size.
#[derive(Debug, Clone, Copy)]
pub struct ToonDifferencePlanes<'a> {
    pub input: DevicePlane<'a>,
    /// The plane grown by one sample.
    pub grown: DevicePlane<'a>,
    /// The grown plane shrunk by one sample.
    pub closed: DevicePlane<'a>,
    /// How far each sample sits below its closing.
    pub diff: DevicePlane<'a>,
    /// `diff` shifted up by `n`, ready to warp.
    pub shifted: DevicePlane<'a>,
}

/// The planes finishing a toon pass reads, writes and uses as scratch, all f32 and one size.
#[derive(Debug, Clone, Copy)]
pub struct ToonFinishPlanes<'a> {
    pub input: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
    /// The darkness map, held to the warped map in place.
    pub diff: DevicePlane<'a>,
    /// The warped darkness map, still shifted up by `n`.
    pub warped: DevicePlane<'a>,
    /// Where the largest darkness around each sample is written.
    pub widest: DevicePlane<'a>,
}

/// Finds how dark each sample is against its closing, and shifts that map up by `n` for the warp.
///
/// The closing is the plane grown then shrunk by one sample. The darkness is how far a sample
/// sits below it, held to `peak - n` so the shifted map stays inside the sample range.
pub fn toon_difference(
    client: &GpuClient,
    planes: ToonDifferencePlanes<'_>,
    settings: &ToonSettings,
) -> Result<(), GpuError> {
    let grow = NeighbourPlanes {
        input: planes.input,
        output: planes.grown,
    };
    extreme(client, grow, Extreme::Maximum, Shape::Square)?;

    let shrink = NeighbourPlanes {
        input: planes.grown,
        output: planes.closed,
    };
    extreme(client, shrink, Extreme::Minimum, Shape::Square)?;

    let samples = planes.diff.samples();
    let kernel = &analysis_shaders::LINEART_TOON_DIFFERENCE;
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = ToonDifferencePush {
        samples: samples as u32,
        row_stride,
        n: settings.n,
        peak: settings.peak,
    };
    let bindings = [
        planes.input.range(),
        planes.closed.range(),
        planes.diff.range(),
        planes.shifted.range(),
    ];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}

/// Deepens lines by their darkness, given the darkness map after the warp.
///
/// The darkness is held to what the warp left of it. Where the largest darkness around a sample is
/// at most `l` nothing changes, from `u` up the whole darkness is taken off, and between the two a
/// share of it is, growing evenly. That is scaled by `strength` and taken off the input.
pub fn toon_finish(
    client: &GpuClient,
    planes: ToonFinishPlanes<'_>,
    settings: &ToonSettings,
) -> Result<(), GpuError> {
    let samples = planes.output.samples();
    let max_workgroups = client.properties().max_workgroups;

    let limit_kernel = &analysis_shaders::LINEART_TOON_LIMIT;
    let (limit_groups, limit_stride) = row_stride_1d(samples, limit_kernel.workgroup[0], max_workgroups);
    let limit_push = ToonLimitPush {
        samples: samples as u32,
        row_stride: limit_stride,
        n: settings.n,
    };
    let limit_bindings = [planes.diff.range(), planes.warped.range()];
    launch_groups(
        client,
        limit_kernel,
        &[],
        &limit_push,
        &limit_bindings,
        limit_groups,
    )?;

    let spread = NeighbourPlanes {
        input: planes.diff,
        output: planes.widest,
    };
    extreme(client, spread, Extreme::Maximum, Shape::Square)?;

    let toon_kernel = &analysis_shaders::LINEART_TOON;
    let (toon_groups, toon_stride) = row_stride_1d(samples, toon_kernel.workgroup[0], max_workgroups);
    let toon_push = ToonPush {
        samples: samples as u32,
        row_stride: toon_stride,
        l: settings.l,
        u: settings.u,
        strength: settings.strength,
    };
    let toon_bindings = [
        planes.input.range(),
        planes.diff.range(),
        planes.widest.range(),
        planes.output.range(),
    ];

    launch_groups(client, toon_kernel, &[], &toon_push, &toon_bindings, toon_groups)
}

/// The settings of one thin pass, all in the code values of the plane being filtered.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThinSettings {
    /// The warp that thins lines.
    pub warp: WarpParams,
    /// The Prewitt magnitude at or above which a sample is part of a line.
    pub threshold: f32,
    /// How many square maximum passes grow the line mask.
    pub radius: u32,
    /// The largest sample value.
    pub peak: f32,
}
