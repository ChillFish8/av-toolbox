use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::subpel::refine_half_pel;
use super::{
    BlockGrid,
    ConfidenceScores,
    MAX_SEARCH_RADIUS,
    MotionField,
    MotionSettings,
    Pyramid,
    assert_field,
    assert_scores_match,
    assert_whole_pel_field,
};
use crate::dispatch::launch_groups;
use crate::shaders::motion as motion_shaders;
use crate::{DevicePlane, assert_plane};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct CoarsePush {
    level_width: u32,
    level_height: u32,
    blksize: u32,
    step: u32,
    search_radius: u32,
    level_scale: u32,
    fine_across: u32,
    fine_down: u32,
    fine_step: u32,
    coarse_across: u32,
    coarse_down: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct FinePush {
    width: u32,
    height: u32,
    blksize: u32,
    step: u32,
    search_radius: u32,
    across: u32,
    use_seed: u32,
    write_confidence: u32,
    noise_floor: f32,
    thsad: f32,
}

/// One full resolution search over the grid of `field`.
struct FineSearch<'a, 'b> {
    centre: DevicePlane<'a>,
    neighbour: DevicePlane<'a>,
    field: &'b MotionField<'a>,
    search_radius: u32,
    use_seed: bool,
    scores: Option<ConfidenceScores>,
}

/// The scores a search passes when it writes no confidence, which the kernel never reads.
const UNUSED_SCORES: ConfidenceScores = ConfidenceScores {
    noise_floor: 0.0,
    thsad: 1.0,
};

fn launch_fine(client: &GpuClient, search: FineSearch<'_, '_>) -> Result<(), GpuError> {
    let grid = &search.field.grid;
    let scores = search.scores.unwrap_or(UNUSED_SCORES);
    let confidence_range = match &search.field.planes.confidence {
        Some(plane) => plane.range(),
        None => client.dummy_buffer().whole(),
    };
    let push = FinePush {
        width: search.centre.width(),
        height: search.centre.height(),
        blksize: grid.blksize,
        step: grid.step,
        search_radius: search.search_radius,
        across: grid.across,
        use_seed: u32::from(search.use_seed),
        write_confidence: u32::from(search.scores.is_some()),
        noise_floor: scores.noise_floor,
        thsad: scores.thsad,
    };
    let bindings = [
        search.centre.range(),
        search.neighbour.range(),
        search.field.planes.vectors.range(),
        search.field.planes.sads.range(),
        confidence_range,
    ];

    launch_groups(
        client,
        &motion_shaders::BLOCK_MATCH_FINE,
        &[],
        &push,
        &bindings,
        [grid.across, grid.down, 1],
    )
}

/// The coarse search over the coarsest level, seeding every block of `field`.
fn launch_coarse(
    client: &GpuClient,
    centre: &DevicePlane<'_>,
    neighbour: &DevicePlane<'_>,
    field: &MotionField<'_>,
    settings: &MotionSettings,
) -> Result<(), GpuError> {
    let grid = &field.grid;
    let coarse_level = settings.pyramid_levels - 1;
    let level_scale = 1u32 << coarse_level;
    let blksize = (settings.blksize / level_scale).max(2);
    let step = (grid.step / level_scale).max(1);
    let across = centre.width().div_ceil(step).max(1);
    let down = centre.height().div_ceil(step).max(1);

    let push = CoarsePush {
        level_width: centre.width(),
        level_height: centre.height(),
        blksize,
        step,
        search_radius: settings.search_radius,
        level_scale,
        fine_across: grid.across,
        fine_down: grid.down,
        fine_step: grid.step,
        coarse_across: across,
        coarse_down: down,
    };
    let bindings = [centre.range(), neighbour.range(), field.planes.vectors.range()];

    launch_groups(
        client,
        &motion_shaders::BLOCK_MATCH_COARSE,
        &[],
        &push,
        &bindings,
        [across, down, 1],
    )
}

/// Asserts that `scores`, when given, can score a block.
fn assert_scores(scores: Option<ConfidenceScores>) {
    let Some(scores) = scores else {
        return;
    };

    assert!(
        scores.thsad.is_finite() && scores.thsad > 0.0,
        "thsad is {}, expected a finite value above 0",
        scores.thsad
    );
}

/// Asserts that `centre` and `neighbour` have the same levels, at least `levels` of them.
pub(super) fn assert_pyramids(centre: &Pyramid<'_>, neighbour: &Pyramid<'_>, levels: u32) {
    let held = centre.levels.len().min(neighbour.levels.len());
    assert!(
        held >= levels as usize,
        "the pyramids hold {held} levels, expected at least {levels}"
    );

    for level in 0..levels as usize {
        let plane = &centre.levels[level];
        let name = format!("neighbour level {level}");
        assert_plane(&neighbour.levels[level], plane.width(), plane.height(), &name);
    }
}

/// Searches where each block of `centre` is found in `neighbour`, writing `field`.
///
/// With more than one level, a search of `search_radius` on the coarsest level seeds a search of the
/// same radius at full resolution. With one level, the full resolution search starts from zero motion.
///
/// `field.pel` must equal `settings.pel`. With `pel` 2 the result is then refined to half pixels, as
/// [refine_half_pel] does. `scores` is given exactly when `field` has a confidence plane.
pub fn search(
    client: &GpuClient,
    centre: &Pyramid<'_>,
    neighbour: &Pyramid<'_>,
    field: &MotionField<'_>,
    settings: &MotionSettings,
    scores: Option<ConfidenceScores>,
) -> Result<(), GpuError> {
    debug_assert_eq!(settings.validate(), Ok(()));
    assert_pyramids(centre, neighbour, settings.pyramid_levels);
    assert_field(field);
    assert_scores_match(field, scores);
    assert_scores(scores);
    assert_eq!(
        field.pel, settings.pel,
        "the field's pel does not match the settings' pel"
    );

    let expected = BlockGrid::new(settings, centre.width(), centre.height());
    assert_eq!(field.grid, expected, "the grid does not match the settings");

    let seeded = settings.pyramid_levels > 1;
    if seeded {
        let coarse_level = settings.pyramid_levels as usize - 1;
        let coarse_centre = &centre.levels[coarse_level];
        let coarse_neighbour = &neighbour.levels[coarse_level];
        launch_coarse(client, coarse_centre, coarse_neighbour, field, settings)?;
    }

    let whole_pixels = MotionField { pel: 1, ..*field };
    let fine = FineSearch {
        centre: centre.levels[0],
        neighbour: neighbour.levels[0],
        field: &whole_pixels,
        search_radius: settings.search_radius,
        use_seed: seeded,
        scores,
    };
    launch_fine(client, fine)?;

    if settings.pel == 2 {
        refine_half_pel(client, centre, neighbour, &whole_pixels)?;
    }

    Ok(())
}

/// Searches `refine_radius` pixels around the seed already in `field` at full resolution, writing the
/// refined field over it.
///
/// `field` must have `pel` 1 and keeps it. For half pixels, follow it with [refine_half_pel]. `scores` is
/// given exactly when `field` has a confidence plane.
pub fn refine_seed(
    client: &GpuClient,
    centre: &Pyramid<'_>,
    neighbour: &Pyramid<'_>,
    field: &MotionField<'_>,
    refine_radius: u32,
    scores: Option<ConfidenceScores>,
) -> Result<(), GpuError> {
    assert_pyramids(centre, neighbour, 1);
    assert_field(field);
    assert_whole_pel_field(field, "refine_seed");
    assert_scores_match(field, scores);
    assert_scores(scores);
    assert!(
        refine_radius <= MAX_SEARCH_RADIUS,
        "refine_radius is {refine_radius}, expected at most {MAX_SEARCH_RADIUS}"
    );

    let fine = FineSearch {
        centre: centre.levels[0],
        neighbour: neighbour.levels[0],
        field,
        search_radius: refine_radius,
        use_seed: true,
        scores,
    };
    launch_fine(client, fine)
}
