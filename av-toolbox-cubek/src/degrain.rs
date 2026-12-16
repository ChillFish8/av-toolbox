use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};
use thiserror::Error;

use crate::DevicePlane;
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::motion::{
    MotionField,
    PlaneScale,
    SceneChange,
    SceneFlag,
    assert_blocks,
    assert_field,
    assert_flag,
    normalised_threshold,
};
use crate::shaders::degrain as degrain_shaders;

/// The most neighbours on each side of the centre frame.
pub const MAX_TEMPORAL_RADIUS: u32 = 6;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct CopyPush {
    samples: u32,
    row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct DegrainInitPush {
    width: u32,
    samples: u32,
    row_stride: u32,
    blksize: u32,
    step: u32,
    across: u32,
    down: u32,
    shift_x: u32,
    shift_y: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct DegrainAccumulatePush {
    flag_index: u32,
    width: u32,
    height: u32,
    samples: u32,
    row_stride: u32,
    blksize: u32,
    step: u32,
    across: u32,
    down: u32,
    pel: u32,
    shift_x: u32,
    shift_y: u32,
    threshold: f32,
}

/// How degrain weighs and picks its neighbours.
///
/// `thsad`, `thsad_chroma` and `thscd1` are per 8x8 block on the 8-bit scale. The defaults are MVTools'.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DegrainSettings {
    /// How many frames on each side of the centre are averaged, between 1 and [MAX_TEMPORAL_RADIUS].
    pub temporal_radius: u32,
    /// The SAD at which a luma block's neighbour stops counting.
    pub thsad: f32,
    /// The SAD at which a chroma block's neighbour stops counting.
    pub thsad_chroma: f32,
    /// The SAD above which a block counts as changed between scenes.
    pub thscd1: f32,
    /// How many of every 255 blocks may change before the whole neighbour is a scene change.
    pub thscd2: u32,
}

impl Default for DegrainSettings {
    fn default() -> Self {
        Self {
            temporal_radius: 1,
            thsad: 400.0,
            thsad_chroma: 400.0,
            thscd1: 400.0,
            thscd2: 130,
        }
    }
}

/// A degrain setting outside the range it supports.
#[derive(Debug, Clone, Copy, PartialEq, Error)]
pub enum DegrainError {
    #[error("temporal_radius is {0}, expected 1..={MAX_TEMPORAL_RADIUS}")]
    TemporalRadius(u32),
    #[error("thsad is {0}, expected a finite value above 0")]
    Thsad(f32),
    #[error("thsad_chroma is {0}, expected a finite value above 0")]
    ThsadChroma(f32),
    #[error("thscd1 is {0}, expected a finite value above 0")]
    Thscd1(f32),
    #[error("thscd2 is {0}, expected at most 255")]
    Thscd2(u32),
}

/// Whether a threshold is finite and above 0.
fn is_positive_threshold(value: f32) -> bool {
    value.is_finite() && value > 0.0
}

impl DegrainSettings {
    /// Refuses the first setting outside its range.
    pub fn validate(&self) -> Result<(), DegrainError> {
        if !(1..=MAX_TEMPORAL_RADIUS).contains(&self.temporal_radius) {
            return Err(DegrainError::TemporalRadius(self.temporal_radius));
        }

        if !is_positive_threshold(self.thsad) {
            return Err(DegrainError::Thsad(self.thsad));
        }

        if !is_positive_threshold(self.thsad_chroma) {
            return Err(DegrainError::ThsadChroma(self.thsad_chroma));
        }

        if !is_positive_threshold(self.thscd1) {
            return Err(DegrainError::Thscd1(self.thscd1));
        }

        if self.thscd2 > 255 {
            return Err(DegrainError::Thscd2(self.thscd2));
        }

        Ok(())
    }

    /// The luma or chroma threshold as a normalised block SAD.
    pub fn sad_threshold(&self, blksize: u32, chroma: bool) -> f32 {
        let value = if chroma { self.thsad_chroma } else { self.thsad };

        normalised_threshold(value, blksize)
    }

    /// The rule that marks a neighbour as across a scene change.
    pub const fn scene_change(&self) -> SceneChange {
        SceneChange {
            thscd1: self.thscd1,
            thscd2: self.thscd2,
        }
    }
}

/// One neighbour frame, the field finding the centre's blocks in it and the field's scene-change flag.
///
/// The field runs from the centre to the neighbour, for frames before and after the centre alike.
pub struct DegrainNeighbour<'a> {
    pub plane: DevicePlane<'a>,
    pub field: MotionField<'a>,
    pub flag: SceneFlag<'a>,
}

/// The weight of a block with `sad` against `threshold`, on a scale where the centre weighs 256.
///
/// It falls from 256 at a SAD of 0 to 0 at `threshold`, and stays 0 beyond.
pub fn degrain_weight(sad: f32, threshold: f32) -> f32 {
    if sad >= threshold {
        return 0.0;
    }

    let threshold_squared = threshold * threshold;
    let sad_squared = sad * sad;

    256.0 * (threshold_squared - sad_squared) / (threshold_squared + sad_squared)
}

/// Writes `centre` into `output`, which both hold at `centre`'s size.
fn copy_centre(client: &GpuClient, centre: DevicePlane<'_>, output: DevicePlane<'_>) -> Result<(), GpuError> {
    let samples = output.samples();
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(
        samples,
        degrain_shaders::DEGRAIN_COPY.workgroup[0],
        max_workgroups,
    );
    let push = CopyPush {
        samples: samples as u32,
        row_stride,
    };
    let bindings = [centre.range(), output.range()];

    launch_groups(
        client,
        &degrain_shaders::DEGRAIN_COPY,
        &[],
        &push,
        &bindings,
        groups,
    )
}

/// Averages `centre` with its compensated `neighbours` into `output`.
///
/// Each sample takes the blocks of the neighbours' shared grid covering it. A block weighs its window
/// times 256 for the centre, and its window times its neighbour's [degrain_weight] for each neighbour. The
/// sample is the weighted mean of the centre and each neighbour read at the block's vector. A neighbour
/// whose flag is set weighs nothing.
///
/// `chroma` picks `thsad_chroma` over `thsad`. The vectors and SADs are the luma fields', with `scale`
/// shrinking the blocks and vectors onto a smaller plane. All the planes read and written share one scale
/// of values. Every neighbour's field shares one grid and one `pel`. With no neighbours, `output`
/// is `centre`.
pub fn degrain(
    client: &GpuClient,
    centre: DevicePlane<'_>,
    neighbours: &[DegrainNeighbour<'_>],
    output: DevicePlane<'_>,
    settings: &DegrainSettings,
    scale: PlaneScale,
    chroma: bool,
) -> Result<(), GpuError> {
    debug_assert_eq!(settings.validate(), Ok(()));

    let radius = settings.temporal_radius;
    assert!(
        neighbours.len() <= 2 * radius as usize,
        "{} neighbours, expected at most {}",
        neighbours.len(),
        2 * radius
    );

    let width = centre.width();
    let height = centre.height();
    crate::assert_plane(&centre, width, height, "centre");
    crate::assert_plane(&output, width, height, "output");

    let Some(first) = neighbours.first() else {
        return copy_centre(client, centre, output);
    };
    let grid = &first.field.grid;
    let pel = first.field.pel;
    assert_blocks(grid, (width, height), scale);

    for neighbour in neighbours {
        crate::assert_plane(&neighbour.plane, width, height, "neighbour");
        assert_field(&neighbour.field);
        assert_flag(&neighbour.flag);
        assert_eq!(neighbour.field.grid, *grid, "the neighbours' grids differ");
        assert_eq!(neighbour.field.pel, pel, "the neighbours' pels differ");
    }

    let samples = output.samples();
    let buffer_bytes = (samples * size_of::<f32>()).max(4) as u64;
    let value_sum = client.alloc(buffer_bytes)?;
    let weight_sum = client.alloc(buffer_bytes)?;
    let max_workgroups = client.properties().max_workgroups;

    let (init_groups, init_stride) = row_stride_1d(
        samples,
        degrain_shaders::DEGRAIN_INIT.workgroup[0],
        max_workgroups,
    );
    let init_push = DegrainInitPush {
        width,
        samples: samples as u32,
        row_stride: init_stride,
        blksize: grid.blksize,
        step: grid.step,
        across: grid.across,
        down: grid.down,
        shift_x: scale.shift_x,
        shift_y: scale.shift_y,
    };
    let init_bindings = [centre.range(), value_sum.whole(), weight_sum.whole()];
    launch_groups(
        client,
        &degrain_shaders::DEGRAIN_INIT,
        &[],
        &init_push,
        &init_bindings,
        init_groups,
    )?;

    let threshold = settings.sad_threshold(grid.blksize, chroma);
    let (acc_groups, acc_stride) = row_stride_1d(
        samples,
        degrain_shaders::DEGRAIN_ACCUMULATE.workgroup[0],
        max_workgroups,
    );
    for neighbour in neighbours {
        let push = DegrainAccumulatePush {
            flag_index: neighbour.flag.index,
            width,
            height,
            samples: samples as u32,
            row_stride: acc_stride,
            blksize: grid.blksize,
            step: grid.step,
            across: grid.across,
            down: grid.down,
            pel,
            shift_x: scale.shift_x,
            shift_y: scale.shift_y,
            threshold,
        };
        let bindings = [
            neighbour.plane.range(),
            neighbour.field.planes.vectors.range(),
            neighbour.field.planes.sads.range(),
            neighbour.flag.flags.range(),
            value_sum.whole(),
            weight_sum.whole(),
        ];
        launch_groups(
            client,
            &degrain_shaders::DEGRAIN_ACCUMULATE,
            &[],
            &push,
            &bindings,
            acc_groups,
        )?;
    }

    let (final_groups, final_stride) = row_stride_1d(
        samples,
        degrain_shaders::DEGRAIN_FINALISE.workgroup[0],
        max_workgroups,
    );
    let final_push = CopyPush {
        samples: samples as u32,
        row_stride: final_stride,
    };
    let final_bindings = [value_sum.whole(), weight_sum.whole(), output.range()];
    launch_groups(
        client,
        &degrain_shaders::DEGRAIN_FINALISE,
        &[],
        &final_push,
        &final_bindings,
        final_groups,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn refused(settings: DegrainSettings) -> String {
        let error = settings.validate().expect_err("the settings should be refused");

        error.to_string()
    }

    #[test]
    fn the_default_settings_are_valid() {
        DegrainSettings::default()
            .validate()
            .expect("the defaults should be valid");
    }

    #[test]
    fn invalid_settings_are_refused_naming_the_setting() {
        let defaults = DegrainSettings::default();
        let cases = [
            (
                DegrainSettings {
                    temporal_radius: 0,
                    ..defaults
                },
                "temporal_radius",
            ),
            (
                DegrainSettings {
                    temporal_radius: MAX_TEMPORAL_RADIUS + 1,
                    ..defaults
                },
                "temporal_radius",
            ),
            (
                DegrainSettings {
                    thsad: 0.0,
                    ..defaults
                },
                "thsad is",
            ),
            (
                DegrainSettings {
                    thsad: -1.0,
                    ..defaults
                },
                "thsad is",
            ),
            (
                DegrainSettings {
                    thsad: f32::NAN,
                    ..defaults
                },
                "thsad is",
            ),
            (
                DegrainSettings {
                    thsad: f32::INFINITY,
                    ..defaults
                },
                "thsad is",
            ),
            (
                DegrainSettings {
                    thsad_chroma: 0.0,
                    ..defaults
                },
                "thsad_chroma",
            ),
            (
                DegrainSettings {
                    thsad_chroma: f32::NAN,
                    ..defaults
                },
                "thsad_chroma",
            ),
            (
                DegrainSettings {
                    thscd1: 0.0,
                    ..defaults
                },
                "thscd1",
            ),
            (
                DegrainSettings {
                    thscd1: f32::INFINITY,
                    ..defaults
                },
                "thscd1",
            ),
            (
                DegrainSettings {
                    thscd2: 256,
                    ..defaults
                },
                "thscd2",
            ),
        ];

        for (settings, setting) in cases {
            let message = refused(settings);

            assert!(
                message.starts_with(setting),
                "{settings:?} was refused with `{message}`"
            );
        }
    }

    #[test]
    fn the_largest_scene_change_share_is_valid() {
        let settings = DegrainSettings {
            thscd2: 255,
            temporal_radius: MAX_TEMPORAL_RADIUS,
            ..DegrainSettings::default()
        };

        settings.validate().expect("the largest values should be valid");
    }

    #[test]
    fn a_perfect_match_weighs_256_and_the_threshold_weighs_nothing() {
        assert_eq!(degrain_weight(0.0, 4.0), 256.0);
        assert_eq!(degrain_weight(4.0, 4.0), 0.0);
        assert_eq!(degrain_weight(9.0, 4.0), 0.0);
    }

    #[test]
    fn half_the_threshold_weighs_153_6() {
        assert_eq!(degrain_weight(2.0, 4.0), 256.0 * 12.0 / 20.0);
    }

    #[test]
    fn thresholds_scale_with_the_block_area() {
        let settings = DegrainSettings::default();

        assert_eq!(settings.sad_threshold(8, false), 400.0 / 255.0);
        assert_eq!(settings.sad_threshold(16, false), 4.0 * 400.0 / 255.0);
    }
}
