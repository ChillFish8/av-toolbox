mod check;
mod exact;
mod interpolate;
mod mask;
mod path;

use av_toolbox_gpu::{GpuBuffer, GpuClient, GpuError};

#[cfg(any(test, feature = "test-support"))]
pub use self::exact::eedi3_mul_exact;
use crate::DevicePlane;
use crate::plane::{assert_holds, assert_plane};

const EEDI3_MAX_MDIS: u32 = 40;
const BACKPOINTERS_PER_WORD: u32 = 16;
const ACTIVE_PER_WORD: u32 = 32;
pub(super) const PERSISTENT_CAPACITY: u32 = 4096;

/// The arguments of one EEDI3 field pass, on the 8-bit scale.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Eedi3Arguments {
    pub alpha: f32,
    pub beta: f32,
    pub gamma: f32,
    pub nrad: u32,
    pub mdis: u32,
    pub vcheck: u32,
    pub vthresh: [f32; 3],
}

impl Default for Eedi3Arguments {
    fn default() -> Self {
        Self {
            alpha: 0.2,
            beta: 0.25,
            gamma: 20.0,
            nrad: 2,
            mdis: 20,
            vcheck: 2,
            vthresh: [32.0, 64.0, 4.0],
        }
    }
}

/// The f32 weights of the costs and the reliability check, scaled to the plane's bit depth.
///
/// Each is one rounded f32 operation on the arguments, in the order the plugin computes them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Eedi3Weights {
    pub alpha3: f32,
    pub beta: f32,
    pub gamma: f32,
    pub vertical: f32,
    pub reciprocal0: f32,
    pub reciprocal1: f32,
    pub reciprocal2: f32,
    pub vthresh2: f32,
}

/// The settings of one EEDI3 field pass, with its weights computed for the plane's bit depth.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Eedi3Settings {
    weights: Eedi3Weights,
    nrad: u32,
    mdis: u32,
    vcheck: u32,
    peak: u32,
}

fn is_weight(value: f32) -> bool {
    value == 0.0 || (1e-30..=1.0).contains(&value)
}

fn check_arguments(arguments: &Eedi3Arguments, bits: u32) {
    assert!(
        (8..=16).contains(&bits),
        "EEDI3 takes 8 to 16 bits per sample, not {bits}"
    );
    assert!(
        is_weight(arguments.alpha),
        "EEDI3's alpha is 0 or between 1e-30 and 1, not {}",
        arguments.alpha
    );
    assert!(
        is_weight(arguments.beta),
        "EEDI3's beta is 0 or between 1e-30 and 1, not {}",
        arguments.beta
    );

    let weight_sum = arguments.alpha + arguments.beta;
    assert!(
        weight_sum <= 1.0,
        "EEDI3's alpha and beta add up to at most 1, not {weight_sum}"
    );
    assert!(
        (0.0..=1e30).contains(&arguments.gamma),
        "EEDI3's gamma is between 0 and 1e30, not {}",
        arguments.gamma
    );
    assert!(
        arguments.nrad <= 3,
        "EEDI3's nrad is at most 3, not {}",
        arguments.nrad
    );
    assert!(
        (1..=EEDI3_MAX_MDIS).contains(&arguments.mdis),
        "EEDI3's mdis is between 1 and {EEDI3_MAX_MDIS}, not {}",
        arguments.mdis
    );
    assert!(
        arguments.vcheck <= 3,
        "EEDI3's vcheck is at most 3, not {}",
        arguments.vcheck
    );

    for threshold in arguments.vthresh {
        assert!(
            threshold.is_finite() && threshold >= 1e-30,
            "EEDI3's vthresh values are finite and at least 1e-30, not {threshold}"
        );
    }
}

impl Eedi3Settings {
    /// Scales `arguments` to a plane of `bits` per sample.
    ///
    /// `beta`, `gamma`, `vthresh[0]` and `vthresh[1]` scale by `2^(bits - 8)`. `alpha` and `vthresh[2]` do
    /// not. The divisions run here on the host, so the device only multiplies.
    pub fn new(arguments: &Eedi3Arguments, bits: u32) -> Self {
        check_arguments(arguments, bits);

        let unit = (1u32 << (bits - 8)) as f32;
        let without_alpha = 1.0 - arguments.alpha;
        let threshold0 = arguments.vthresh[0] * unit;
        let threshold1 = arguments.vthresh[1] * unit;

        let weights = Eedi3Weights {
            alpha3: arguments.alpha / 3.0,
            beta: arguments.beta * unit,
            gamma: arguments.gamma * unit,
            vertical: without_alpha - arguments.beta,
            reciprocal0: 1.0 / threshold0,
            reciprocal1: 1.0 / threshold1,
            reciprocal2: 1.0 / arguments.vthresh[2],
            vthresh2: arguments.vthresh[2],
        };

        Self {
            weights,
            nrad: arguments.nrad,
            mdis: arguments.mdis,
            vcheck: arguments.vcheck,
            peak: (1u32 << bits) - 1,
        }
    }

    pub fn weights(&self) -> &Eedi3Weights {
        &self.weights
    }

    pub fn mdis(&self) -> u32 {
        self.mdis
    }
}

/// The scratch buffers of one EEDI3 field pass, one row per rebuilt row.
///
/// The four buffers must be distinct. [eedi3_scratch](crate::aa::eedi3_scratch) gives the size of each.
#[derive(Debug, Clone, Copy)]
pub struct Eedi3Scratch<'a> {
    pub rebuilt: &'a GpuBuffer,
    pub directions: &'a GpuBuffer,
    pub backpointers: &'a GpuBuffer,
    pub lenders: &'a GpuBuffer,
}

impl<'a> Eedi3Scratch<'a> {
    fn buffers(&self) -> [(&'static str, &'a GpuBuffer); 4] {
        [
            ("rebuilt", self.rebuilt),
            ("directions", self.directions),
            ("backpointers", self.backpointers),
            ("lenders", self.lenders),
        ]
    }
}

/// The byte size of each buffer of an [Eedi3Scratch](crate::aa::Eedi3Scratch).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Eedi3ScratchSizes {
    pub rebuilt: usize,
    pub directions: usize,
    pub backpointers: usize,
    pub lenders: usize,
}

/// The scratch sizes a `width` by `height` field pass searching up to `mdis` columns needs.
pub fn eedi3_scratch(width: u32, height: u32, mdis: u32) -> Eedi3ScratchSizes {
    let rows = height as usize / 2;
    let rebuilt_samples = rows * width as usize;
    let directions = 2 * mdis as usize + 1;
    let groups = width.div_ceil(BACKPOINTERS_PER_WORD) as usize;
    let words = rows * directions * groups;
    let active_words = width.div_ceil(ACTIVE_PER_WORD) as usize;
    let lenders = 3 * rows + rows * active_words;

    Eedi3ScratchSizes {
        rebuilt: rebuilt_samples * size_of::<f32>(),
        directions: rebuilt_samples * size_of::<i32>(),
        backpointers: words * size_of::<u32>(),
        lenders: lenders * size_of::<i32>(),
    }
}

/// The optional planes a field pass reads beside its input, each at the input's size.
#[derive(Debug, Clone, Copy, Default)]
pub struct Eedi3DeviceClips<'a> {
    pub sclip: Option<DevicePlane<'a>>,
    pub mclip: Option<DevicePlane<'a>>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct FieldPass<'a> {
    input: DevicePlane<'a>,
    output: DevicePlane<'a>,
    sclip: Option<DevicePlane<'a>>,
    mclip: Option<DevicePlane<'a>>,
    scratch: Eedi3Scratch<'a>,
    settings: Eedi3Settings,
    offset: u32,
    first_rebuilt: u32,
    width: u32,
    height: u32,
    rows: u32,
}

impl<'a> FieldPass<'a> {
    fn new(
        input: DevicePlane<'a>,
        output: DevicePlane<'a>,
        scratch: Eedi3Scratch<'a>,
        offset: u32,
        settings: &Eedi3Settings,
        clips: Eedi3DeviceClips<'a>,
    ) -> Self {
        let width = input.width();
        let height = input.height();

        assert!(offset <= 1, "an EEDI3 field offset is 0 or 1, not {offset}");
        assert!(
            width >= 4 && height >= 4 && height.is_multiple_of(2),
            "an EEDI3 plane needs a width and an even height of at least 4, not {width}x{height}"
        );

        let sizes = eedi3_scratch(width, height, settings.mdis);
        let words = sizes.backpointers / size_of::<u32>();
        assert!(
            input.samples() <= u32::MAX as usize && words <= u32::MAX as usize,
            "an EEDI3 plane of {width}x{height} has too many samples to index"
        );

        assert_plane(&input, width, height, "input");
        assert_plane(&output, width, height, "output");
        if let Some(sclip) = clips.sclip {
            assert_plane(&sclip, width, height, "sclip");
        }
        if let Some(mclip) = clips.mclip {
            assert_plane(&mclip, width, height, "mclip");
        }

        assert_holds(scratch.rebuilt.whole(), sizes.rebuilt, "rebuilt scratch");
        assert_holds(scratch.directions.whole(), sizes.directions, "directions scratch");
        assert_holds(
            scratch.backpointers.whole(),
            sizes.backpointers,
            "backpointers scratch",
        );
        assert_holds(scratch.lenders.whole(), sizes.lenders, "lenders scratch");

        Self {
            input,
            output,
            sclip: clips.sclip,
            mclip: clips.mclip,
            scratch,
            settings: *settings,
            offset,
            first_rebuilt: 1 - offset,
            width,
            height,
            rows: height / 2,
        }
    }

    fn rebuilt_samples(&self) -> usize {
        self.rows as usize * self.width as usize
    }

    fn groups(&self) -> u32 {
        self.width.div_ceil(BACKPOINTERS_PER_WORD)
    }

    fn active_words(&self) -> u32 {
        self.width.div_ceil(ACTIVE_PER_WORD)
    }

    fn mask_plane(&self) -> DevicePlane<'a> {
        self.mclip.unwrap_or(self.input)
    }
}

/// Which reliability check a field pass ran.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Eedi3Check {
    Persistent,
    PerRow,
    Skipped,
}

/// The widest plane the persistent check runs on.
pub fn eedi3_check_capacity(client: &GpuClient) -> u32 {
    let shared_bytes = client.properties().max_shared_bytes as usize;
    let samples = shared_bytes / (2 * size_of::<f32>());
    let limit = u32::try_from(samples).unwrap_or(u32::MAX);

    limit.min(PERSISTENT_CAPACITY)
}

/// The check a field pass `width` samples wide runs under `settings` on `client`'s device.
pub fn eedi3_planned_check(client: &GpuClient, settings: &Eedi3Settings, width: u32) -> Eedi3Check {
    let capacity = eedi3_check_capacity(client);

    chosen_check(settings, width, capacity)
}

fn chosen_check(settings: &Eedi3Settings, width: u32, capacity: u32) -> Eedi3Check {
    if settings.vcheck == 0 {
        Eedi3Check::Skipped
    } else if width <= capacity {
        Eedi3Check::Persistent
    } else {
        Eedi3Check::PerRow
    }
}

/// One EEDI3 field pass, keeping the rows of parity `offset` and rebuilding the others into `output`.
pub fn eedi3_field(
    client: &GpuClient,
    input: DevicePlane<'_>,
    output: DevicePlane<'_>,
    scratch: Eedi3Scratch<'_>,
    offset: u32,
    settings: &Eedi3Settings,
    clips: Eedi3DeviceClips<'_>,
) -> Result<Eedi3Check, GpuError> {
    let pass = FieldPass::new(input, output, scratch, offset, settings, clips);
    let capacity = eedi3_check_capacity(client);

    run_fields(client, &[pass], capacity)
}

/// The same as [eedi3_field](crate::aa::eedi3_field), with the persistent check running only on planes
/// at most `capacity` wide.
#[cfg(any(test, feature = "test-support"))]
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a distinct input of the pass"
)]
pub fn eedi3_field_with_check_capacity(
    client: &GpuClient,
    input: DevicePlane<'_>,
    output: DevicePlane<'_>,
    scratch: Eedi3Scratch<'_>,
    offset: u32,
    settings: &Eedi3Settings,
    clips: Eedi3DeviceClips<'_>,
    capacity: u32,
) -> Result<Eedi3Check, GpuError> {
    let pass = FieldPass::new(input, output, scratch, offset, settings, clips);

    run_fields(client, &[pass], capacity.min(PERSISTENT_CAPACITY))
}

fn field_pair<'a>(
    input: DevicePlane<'a>,
    outputs: [DevicePlane<'a>; 2],
    scratches: [Eedi3Scratch<'a>; 2],
    settings: &Eedi3Settings,
    clips: Eedi3DeviceClips<'a>,
) -> [FieldPass<'a>; 2] {
    let [even_output, odd_output] = outputs;
    let [even_scratch, odd_scratch] = scratches;
    assert_separate(&even_scratch, &odd_scratch);
    assert!(
        even_output.range().buffer.id() != odd_output.range().buffer.id(),
        "both EEDI3 field passes were given the same output"
    );

    let even_pass = FieldPass::new(input, even_output, even_scratch, 0, settings, clips);
    let odd_pass = FieldPass::new(input, odd_output, odd_scratch, 1, settings, clips);

    [even_pass, odd_pass]
}

fn assert_separate(scratch: &Eedi3Scratch<'_>, other: &Eedi3Scratch<'_>) {
    let buffers = scratch.buffers();
    let other_buffers = other.buffers();

    for (name, buffer) in buffers {
        let shared = other_buffers
            .iter()
            .any(|(_, other_buffer)| buffer.id() == other_buffer.id());
        assert!(
            !shared,
            "both EEDI3 field passes were given the {name} scratch, each needs its own"
        );
    }
}

/// Both EEDI3 field passes of one plane, `outputs[0]` keeping the even rows and `outputs[1]` the odd ones.
pub fn eedi3_fields(
    client: &GpuClient,
    input: DevicePlane<'_>,
    outputs: [DevicePlane<'_>; 2],
    scratches: [Eedi3Scratch<'_>; 2],
    settings: &Eedi3Settings,
    clips: Eedi3DeviceClips<'_>,
) -> Result<Eedi3Check, GpuError> {
    let passes = field_pair(input, outputs, scratches, settings, clips);
    let capacity = eedi3_check_capacity(client);

    run_fields(client, &passes, capacity)
}

/// The same as [eedi3_fields](crate::aa::eedi3_fields), with the persistent check running only on planes
/// at most `capacity` wide.
#[cfg(any(test, feature = "test-support"))]
pub fn eedi3_fields_with_check_capacity(
    client: &GpuClient,
    input: DevicePlane<'_>,
    outputs: [DevicePlane<'_>; 2],
    scratches: [Eedi3Scratch<'_>; 2],
    settings: &Eedi3Settings,
    clips: Eedi3DeviceClips<'_>,
    capacity: u32,
) -> Result<Eedi3Check, GpuError> {
    let passes = field_pair(input, outputs, scratches, settings, clips);

    run_fields(client, &passes, capacity.min(PERSISTENT_CAPACITY))
}

pub(super) fn same_plane(left: DevicePlane<'_>, right: DevicePlane<'_>) -> bool {
    let left_range = left.range();
    let right_range = right.range();
    let same_buffer = left_range.buffer.id() == right_range.buffer.id();
    let same_slice = left_range.offset == right_range.offset && left_range.bytes == right_range.bytes;
    let same_size = left.width() == right.width() && left.height() == right.height();

    same_buffer && same_slice && same_size
}

pub(super) fn same_optional_plane(left: Option<DevicePlane<'_>>, right: Option<DevicePlane<'_>>) -> bool {
    match (left, right) {
        (Some(left_plane), Some(right_plane)) => same_plane(left_plane, right_plane),
        (None, None) => true,
        _ => false,
    }
}

fn share_path_sources(pass: &FieldPass<'_>, other: &FieldPass<'_>) -> bool {
    let same_input = same_plane(pass.input, other.input);
    let same_mask = same_optional_plane(pass.mclip, other.mclip);
    let same_shape = pass.width == other.width && pass.height == other.height && pass.rows == other.rows;

    same_input && same_mask && same_shape && pass.settings == other.settings
}

fn rebuild_field(client: &GpuClient, pass: &FieldPass<'_>) -> Result<(), GpuError> {
    if pass.mclip.is_some() {
        mask::mark_active_edges(client, pass)?;
        mask::find_lenders(client, pass)?;
    }

    path::search_paths(client, pass)?;
    interpolate::backtrack(client, pass)?;
    interpolate::interpolate(client, pass)
}

fn rebuild_fields(client: &GpuClient, pass: &FieldPass<'_>, other: &FieldPass<'_>) -> Result<(), GpuError> {
    if pass.mclip.is_some() {
        mask::mark_active_edges(client, pass)?;
        mask::find_lenders(client, pass)?;
        mask::mark_active_edges(client, other)?;
        mask::find_lenders(client, other)?;
    }

    path::search_paths_both(client, pass, other)?;
    interpolate::backtrack_both(client, pass, other)?;
    interpolate::interpolate_both(client, pass, other)
}

fn run_fields(client: &GpuClient, passes: &[FieldPass<'_>], capacity: u32) -> Result<Eedi3Check, GpuError> {
    assert!(!passes.is_empty(), "an EEDI3 run needs at least one field pass");

    let first_pass = &passes[0];
    let chosen = chosen_check(&first_pass.settings, first_pass.width, capacity);

    match passes {
        [pass, other] if share_path_sources(pass, other) => {
            rebuild_fields(client, pass, other)?;
        },
        _ => {
            for pass in passes {
                rebuild_field(client, pass)?;
            }
        },
    }

    if chosen == Eedi3Check::Persistent {
        check::persistent_check(client, passes, capacity)?;
        return Ok(chosen);
    }

    for pass in passes {
        check::assemble(client, pass)?;

        if chosen == Eedi3Check::PerRow {
            check::reliability_check(client, pass)?;
        }
    }

    Ok(chosen)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings_with_vcheck(vcheck: u32) -> Eedi3Settings {
        let arguments = Eedi3Arguments {
            vcheck,
            ..Eedi3Arguments::default()
        };

        Eedi3Settings::new(&arguments, 8)
    }

    #[test]
    fn a_plane_within_the_capacity_takes_the_persistent_check() {
        let settings = settings_with_vcheck(2);

        assert_eq!(chosen_check(&settings, 64, 64), Eedi3Check::Persistent);
    }

    #[test]
    fn a_plane_wider_than_the_capacity_takes_the_per_row_check() {
        let settings = settings_with_vcheck(2);

        assert_eq!(chosen_check(&settings, 65, 64), Eedi3Check::PerRow);
    }

    #[test]
    fn vcheck_zero_skips_the_check_at_any_width() {
        let settings = settings_with_vcheck(0);

        assert_eq!(chosen_check(&settings, 64, 64), Eedi3Check::Skipped);
        assert_eq!(chosen_check(&settings, 65, 64), Eedi3Check::Skipped);
    }
}
