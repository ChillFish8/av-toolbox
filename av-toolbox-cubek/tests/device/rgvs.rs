use av_toolbox_cubek::neighbourhood::Smooth;
use av_toolbox_cubek::rgvs::{
    GrainBorder,
    RemoveGrainMode,
    RemoveGrainPlanes,
    RepairMode,
    RepairPlanes,
    remove_grain,
    repair,
};
use av_toolbox_cubek::testing::{reference_remove_grain, reference_repair, reference_smooth};

use crate::neighbourhood::busy;
use crate::support::{backend, empty, plane, read_f32, seeded_plane, upload_f32};

fn run_repair(clip: &[f32], reference: &[f32], width: u32, height: u32, mode: RepairMode) -> Vec<f32> {
    let backend = backend();
    let client = backend.client();
    let bytes = size_of_val(clip);

    let clip_buf = upload_f32(client, clip);
    let reference_buf = upload_f32(client, reference);
    let output = empty(client, bytes);
    let planes = RepairPlanes {
        clip: plane(&clip_buf, width, height),
        reference: plane(&reference_buf, width, height),
        output: plane(&output, width, height),
    };
    repair(client, planes, mode).expect("repair should dispatch");

    read_f32(client, &output)
}

fn run_remove_grain(
    input: &[f32],
    width: u32,
    height: u32,
    mode: RemoveGrainMode,
    border: GrainBorder,
) -> Vec<f32> {
    let backend = backend();
    let client = backend.client();
    let bytes = size_of_val(input);

    let input_buf = upload_f32(client, input);
    let output = empty(client, bytes);
    let planes = RemoveGrainPlanes {
        input: plane(&input_buf, width, height),
        output: plane(&output, width, height),
    };
    remove_grain(client, planes, mode, border).expect("remove_grain should dispatch");

    read_f32(client, &output)
}

fn repeated(width: u32, height: u32) -> Vec<f32> {
    let flat_width = width / 2;

    busy(width, height)
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let x = index as u32 % width;

            if x < flat_width {
                100.0
            } else {
                (*value as u32 % 6) as f32 * 50.0
            }
        })
        .collect()
}

fn changed_share(actual: &[f32], clip: &[f32], width: u32, height: u32) -> f64 {
    let mut changed = 0;
    let mut inner = 0;

    for y in 1..height - 1 {
        for x in 1..width - 1 {
            let index = (y * width + x) as usize;
            inner += 1;

            if actual[index] != clip[index] {
                changed += 1;
            }
        }
    }

    changed as f64 / inner as f64
}

#[test]
fn repair_matches_the_reference() {
    let modes = [
        RepairMode::One,
        RepairMode::Two,
        RepairMode::Thirteen,
        RepairMode::Seventeen,
        RepairMode::TwentyFour,
    ];

    for mode in modes {
        for (width, height) in [(37, 23), (2, 2), (1, 6)] {
            let clip = busy(width, height);
            let reference: Vec<f32> = clip.iter().map(|value| (value * 7.0) % 256.0).collect();

            let actual = run_repair(&clip, &reference, width, height, mode);
            let expected = reference_repair(&clip, &reference, width, height, mode);

            assert_eq!(actual, expected, "{mode:?} {width}x{height}");

            if (width, height) == (37, 23) {
                let share = changed_share(&expected, &clip, width, height);

                assert!(
                    share >= 0.05,
                    "{mode:?} only changed {share} of the inner samples"
                );
            }
        }
    }
}

#[test]
fn every_remove_grain_mode_and_border_matches_the_reference() {
    let modes = [
        RemoveGrainMode::Seven,
        RemoveGrainMode::Eleven,
        RemoveGrainMode::Seventeen,
        RemoveGrainMode::TwentyTwo,
    ];
    let borders = [GrainBorder::Copy, GrainBorder::Reflect];

    for mode in modes {
        for border in borders {
            for (width, height) in [(37, 23), (1, 5), (5, 1), (2, 2)] {
                let input = repeated(width, height);

                let actual = run_remove_grain(&input, width, height, mode, border);
                let expected = reference_remove_grain(&input, width, height, mode, border);

                assert_eq!(actual, expected, "{mode:?} {border:?} {width}x{height}");

                if (width, height) == (37, 23) {
                    let share = changed_share(&expected, &input, width, height);

                    assert!(
                        (0.10..=0.90).contains(&share),
                        "{mode:?} {border:?} changed {share} of the inner samples"
                    );
                }
            }
        }
    }
}

#[test]
fn mode_eleven_keeps_the_border_when_copying() {
    for (width, height) in [(33u32, 17u32), (2, 5), (5, 2)] {
        check_mode_eleven_border(width, height);
    }
}

fn check_mode_eleven_border(width: u32, height: u32) {
    let input = seeded_plane(width, height);
    let smoothed = reference_smooth(&input, width, height, Smooth::Binomial);
    let output = run_remove_grain(&input, width, height, RemoveGrainMode::Eleven, GrainBorder::Copy);

    for (index, sample) in output.iter().enumerate() {
        let x = index as u32 % width;
        let y = index as u32 / width;
        let at_border = x == 0 || y == 0 || x + 1 == width || y + 1 == height;

        if at_border {
            assert_eq!(
                *sample, input[index],
                "border sample {x}, {y} of {width}x{height}"
            );
        } else {
            let error = (sample - smoothed[index]).abs();
            assert!(
                error <= 1e-6,
                "sample {x}, {y} was {sample}, expected {}",
                smoothed[index]
            );
        }
    }
}

#[test]
fn repair_and_remove_grain_match_on_non_tile_multiple_sizes() {
    let repair_modes = [
        RepairMode::One,
        RepairMode::Two,
        RepairMode::Thirteen,
        RepairMode::Seventeen,
        RepairMode::TwentyFour,
    ];
    let remove_grain_modes = [
        RemoveGrainMode::Seven,
        RemoveGrainMode::Seventeen,
        RemoveGrainMode::TwentyTwo,
    ];
    let borders = [GrainBorder::Copy, GrainBorder::Reflect];

    for (width, height) in [(17u32, 17u32), (33, 19)] {
        let clip = seeded_plane(width, height);
        let reference = busy(width, height);

        for mode in repair_modes {
            let actual = run_repair(&clip, &reference, width, height, mode);
            let expected = reference_repair(&clip, &reference, width, height, mode);
            assert_eq!(actual, expected, "{mode:?} {width}x{height}");
        }

        for mode in remove_grain_modes {
            for border in borders {
                let actual = run_remove_grain(&clip, width, height, mode, border);
                let expected = reference_remove_grain(&clip, width, height, mode, border);
                assert_eq!(actual, expected, "{mode:?} {border:?} {width}x{height}");
            }
        }
    }
}
