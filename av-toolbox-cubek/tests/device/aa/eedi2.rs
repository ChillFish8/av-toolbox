use av_toolbox_cubek::aa::{
    Eedi2Arguments,
    Eedi2Scratch,
    Eedi2Settings,
    Eedi2Stage,
    eedi2_field,
    eedi2_fields,
    eedi2_fill_round,
    eedi2_passes_through,
    eedi2_scratch,
};
use av_toolbox_cubek::testing::{
    EEDI2_FIXTURES,
    Eedi2Parameters,
    Eedi2Stages,
    assert_same_plane,
    reference_eedi2_field,
    reference_eedi2_field_stages,
    reference_fill_round,
};

use crate::support::{backend, empty, plane, read_f32, upload_f32};

/// The intermediates of the fills, the lattice and `pp` that the device tests compare.
///
/// `Y2` comes last, since it only matters with `pp` 1.
const LATTICE_STAGES: [Eedi2Stage; 4] = [
    Eedi2Stage::FilledGaps,
    Eedi2Stage::Lattice,
    Eedi2Stage::Rebuilt,
    Eedi2Stage::Refiltered,
];

/// Every intermediate the device tests compare, in the order the passes write them.
const STAGES: [Eedi2Stage; 6] = [
    Eedi2Stage::RawEdges,
    Eedi2Stage::Edges,
    Eedi2Stage::RawDirections,
    Eedi2Stage::Directions,
    Eedi2Stage::GapDirections,
    Eedi2Stage::ExpandedGaps,
];

fn settings_for(parameters: &Eedi2Parameters) -> Eedi2Settings {
    let arguments = Eedi2Arguments {
        mthresh: parameters.mthresh,
        lthresh: parameters.lthresh,
        vthresh: parameters.vthresh,
        estr: parameters.estr,
        dstr: parameters.dstr,
        maxd: parameters.maxd,
        nt: parameters.nt,
        pp: parameters.pp,
    };

    Eedi2Settings::new(&arguments, parameters.bits, parameters.ssw)
}

fn is_gap_stage(stage: Eedi2Stage) -> bool {
    matches!(
        stage,
        Eedi2Stage::GapDirections
            | Eedi2Stage::ExpandedGaps
            | Eedi2Stage::FilledGaps
            | Eedi2Stage::Lattice
            | Eedi2Stage::Rebuilt
            | Eedi2Stage::Refiltered
    )
}

fn on_device(
    input: &[f32],
    width: u32,
    height: u32,
    offset: u32,
    parameters: &Eedi2Parameters,
    stages: &'static [Eedi2Stage],
) -> Vec<Vec<f32>> {
    let backend = backend();
    let client = backend.client();
    let settings = settings_for(parameters);
    let sizes = eedi2_scratch(width, height);
    let field_rows = height as usize / 2;
    let field_samples = field_rows * width as usize;
    let gap_samples = (field_rows - 1) * width as usize;

    let input_buffer = upload_f32(client, input);
    let edges = empty(client, sizes.edges);
    let working = empty(client, sizes.working);
    let directions = empty(client, sizes.directions);
    let spare = empty(client, sizes.spare);
    let candidates = empty(client, sizes.candidates);
    let rebuilt = empty(client, sizes.rebuilt);
    let scratch = Eedi2Scratch {
        edges: &edges,
        working: &working,
        directions: &directions,
        spare: &spare,
        candidates: &candidates,
        rebuilt: &rebuilt,
    };

    let mut outputs = Vec::new();
    for stage in stages.iter().copied() {
        let input_plane = plane(&input_buffer, width, height);
        let handle = eedi2_passes_through(client, input_plane, scratch, offset, &settings, stage)
            .expect("eedi2_passes_through should succeed");

        let mut values = read_f32(client, handle);
        let length = if is_gap_stage(stage) {
            gap_samples
        } else {
            field_samples
        };
        values.truncate(length);
        outputs.push(values);
    }

    outputs
}

fn expected_stage(stages: &Eedi2Stages, stage: Eedi2Stage) -> &[f32] {
    match stage {
        Eedi2Stage::RawEdges => &stages.e0,
        Eedi2Stage::Edges => &stages.e,
        Eedi2Stage::RawDirections => &stages.d0,
        Eedi2Stage::Directions => &stages.d3,
        Eedi2Stage::GapDirections => &stages.x0,
        Eedi2Stage::ExpandedGaps => &stages.x2,
        Eedi2Stage::FilledGaps => &stages.x4,
        Eedi2Stage::Lattice => &stages.l,
        Eedi2Stage::Rebuilt => &stages.r,
        Eedi2Stage::Refiltered => &stages.y2,
    }
}

fn assert_matches_reference(
    input: &[f32],
    width: u32,
    height: u32,
    parameters: &Eedi2Parameters,
    label: &str,
) {
    for offset in 0..2 {
        let outputs = on_device(input, width, height, offset, parameters, &STAGES);
        let expected = reference_eedi2_field_stages(input, width, height, offset, parameters);

        for (stage, actual) in STAGES.iter().zip(&outputs) {
            let expected_values = expected_stage(&expected, *stage);
            let stage_label = format!("{label} at offset {offset}, {stage:?}");
            assert_same_plane(actual, expected_values, width, &stage_label);
        }
    }
}

/// A deterministic hash of a sample's position, for noise.
fn scramble(column: u32, row: u32) -> u32 {
    let mut state = column.wrapping_mul(0x9e37_79b1) ^ row.wrapping_mul(0x85eb_ca77);
    state ^= state >> 15;
    state = state.wrapping_mul(0x2c1b_3c6d);
    state ^= state >> 12;

    state
}

/// Diagonal bands of `low` and `high` with some noise, `slope` columns per row.
fn noisy_diagonals(width: u32, height: u32, slope: u32, low: u32, high: u32, noise: u32) -> Vec<f32> {
    let mut input = Vec::new();
    for row in 0..height {
        for column in 0..width {
            let band = (column + slope * row) / 9 % 2;
            let base = if band == 0 { low } else { high };
            let jitter = scramble(column, row) % (noise + 1);
            let value = base + jitter;
            input.push(value as f32);
        }
    }

    input
}

#[test]
fn every_fixture_matches_through_pass_12() {
    for fixture in &EEDI2_FIXTURES {
        let width = fixture.setting("width");
        let height = fixture.setting("height");
        let parameters = fixture.parameters();
        let input = fixture.input_plane();

        assert_matches_reference(&input, width, height, &parameters, fixture.name);
    }
}

/// The 8-bit directions other than 0 in `columns` of every row.
fn count_directions(rows: &[&[f32]], columns: std::ops::Range<usize>) -> usize {
    rows.iter()
        .flat_map(|row| &row[columns.clone()])
        .filter(|value| **value != 255.0 && **value != 128.0)
        .count()
}

#[test]
fn directions_at_the_side_edges_match() {
    let width = 48;
    let height = 40;
    let input = noisy_diagonals(width, height, 1, 30, 220, 6);
    let parameters = Eedi2Parameters::default();

    let offset_0 = reference_eedi2_field_stages(&input, width, height, 0, &parameters);
    let rows: Vec<&[f32]> = offset_0.d0.chunks(width as usize).collect();
    let left_directions = count_directions(&rows, 2..6);
    let right_directions = count_directions(&rows, width as usize - 6..width as usize - 2);

    assert!(
        left_directions > 0,
        "the plane should give directions beside the left edge"
    );
    assert!(
        right_directions > 0,
        "the plane should give directions beside the right edge"
    );
    assert_matches_reference(&input, width, height, &parameters, "side edges");
}

#[test]
fn a_ten_bit_noisy_plane_matches() {
    let width = 200;
    let height = 64;
    let input = noisy_diagonals(width, height, 3, 100, 900, 60);
    let parameters = Eedi2Parameters {
        bits: 10,
        ..Eedi2Parameters::default()
    };

    assert_matches_reference(&input, width, height, &parameters, "10-bit noise");
}

#[test]
fn a_sixteen_bit_chroma_plane_matches() {
    let width = 120;
    let height = 48;
    let input = noisy_diagonals(width, height, 2, 4000, 60000, 3000);
    let parameters = Eedi2Parameters {
        bits: 16,
        ssw: 1,
        ..Eedi2Parameters::default()
    };

    assert_matches_reference(&input, width, height, &parameters, "16-bit chroma");
}

#[test]
#[should_panic(expected = "the spare scratch holds 188 bytes, expected 192")]
fn an_undersized_scratch_is_refused() {
    let backend = backend();
    let client = backend.client();
    let width = 8;
    let height = 14;
    let samples = (width * height) as usize;
    let input_values = vec![0.0; samples];
    let sizes = eedi2_scratch(width, height);
    let short_bytes = sizes.spare - size_of::<f32>();
    let parameters = Eedi2Parameters::default();
    let settings = settings_for(&parameters);

    let input = upload_f32(client, &input_values);
    let edges = empty(client, sizes.edges);
    let working = empty(client, sizes.working);
    let directions = empty(client, sizes.directions);
    let spare = empty(client, short_bytes);
    let candidates = empty(client, sizes.candidates);
    let rebuilt = empty(client, sizes.rebuilt);
    let scratch = Eedi2Scratch {
        edges: &edges,
        working: &working,
        directions: &directions,
        spare: &spare,
        candidates: &candidates,
        rebuilt: &rebuilt,
    };

    let input_plane = plane(&input, width, height);
    let _ = eedi2_passes_through(
        client,
        input_plane,
        scratch,
        0,
        &settings,
        Eedi2Stage::ExpandedGaps,
    );
}

fn fields_on_device(input: &[f32], width: u32, height: u32, parameters: &Eedi2Parameters) -> [Vec<f32>; 2] {
    let backend = backend();
    let client = backend.client();
    let settings = settings_for(parameters);
    let bytes = size_of_val(input);
    let sizes = eedi2_scratch(width, height);

    let input_buffer = upload_f32(client, input);
    let edges = empty(client, sizes.edges);
    let working = empty(client, sizes.working);
    let directions = empty(client, sizes.directions);
    let spare = empty(client, sizes.spare);
    let candidates = empty(client, sizes.candidates);
    let rebuilt = empty(client, sizes.rebuilt);
    let scratch = Eedi2Scratch {
        edges: &edges,
        working: &working,
        directions: &directions,
        spare: &spare,
        candidates: &candidates,
        rebuilt: &rebuilt,
    };
    let outputs = [empty(client, bytes), empty(client, bytes)];

    for (offset, output) in outputs.iter().enumerate() {
        let input_plane = plane(&input_buffer, width, height);
        let output_plane = plane(output, width, height);
        eedi2_field(
            client,
            input_plane,
            output_plane,
            scratch,
            offset as u32,
            &settings,
        )
        .expect("eedi2_field should succeed");
    }

    outputs.map(|output| read_f32(client, &output))
}

fn assert_fields_match_reference(
    input: &[f32],
    width: u32,
    height: u32,
    parameters: &Eedi2Parameters,
    label: &str,
) {
    let outputs = fields_on_device(input, width, height, parameters);

    for (offset, actual) in outputs.iter().enumerate() {
        let expected = reference_eedi2_field(input, width, height, offset as u32, parameters);
        let offset_label = format!("{label} at offset {offset}");
        assert_same_plane(actual, &expected, width, &offset_label);
    }
}

#[test]
fn every_fixture_matches_on_the_device() {
    for fixture in &EEDI2_FIXTURES {
        let width = fixture.setting("width");
        let height = fixture.setting("height");
        let parameters = fixture.parameters();
        let input = fixture.input_plane();
        let expected = [fixture.pass0_plane(), fixture.pass1_plane()];

        let outputs = fields_on_device(&input, width, height, &parameters);

        for (offset, (actual, wanted)) in outputs.iter().zip(&expected).enumerate() {
            let label = format!("{} at offset {offset}", fixture.name);
            assert_same_plane(actual, wanted, width, &label);
        }
    }
}

#[test]
fn the_left_dependency_fixture_matches() {
    let fixture = EEDI2_FIXTURES
        .iter()
        .find(|fixture| fixture.name == "left_dependency")
        .expect("the left dependency fixture should exist");
    let width = fixture.setting("width");
    let height = fixture.setting("height");
    let parameters = fixture.parameters();
    let input = fixture.input_plane();

    assert_fields_match_reference(&input, width, height, &parameters, "left dependency");
}

#[test]
fn a_wide_plane_matches_the_reference() {
    let width = 3840;
    let height = 16;
    let input = noisy_diagonals(width, height, 2, 20, 230, 8);
    let parameters = Eedi2Parameters::default();

    let stages = reference_eedi2_field_stages(&input, width, height, 0, &parameters);
    let rows: Vec<&[f32]> = stages.l.chunks(width as usize).collect();
    let far_directions = count_directions(&rows, 3000..width as usize - 2);

    assert!(
        far_directions > 0,
        "the lattice should follow directions far along the row"
    );
    assert_fields_match_reference(&input, width, height, &parameters, "3840 wide");
}

#[test]
fn a_sixteen_bit_plane_matches() {
    let width = 160;
    let height = 40;
    let input = noisy_diagonals(width, height, 1, 3000, 62000, 2000);
    let parameters = Eedi2Parameters {
        bits: 16,
        ..Eedi2Parameters::default()
    };

    assert_fields_match_reference(&input, width, height, &parameters, "16-bit");
}

#[test]
fn the_lattice_intermediates_match_for_each_pp() {
    for pp in 0..2 {
        let fixture = EEDI2_FIXTURES
            .iter()
            .find(|fixture| fixture.setting("pp") == pp)
            .expect("a fixture should use each pp");
        let width = fixture.setting("width");
        let height = fixture.setting("height");
        let parameters = fixture.parameters();
        let input = fixture.input_plane();

        let stages: &'static [Eedi2Stage] = if pp == 1 {
            &LATTICE_STAGES
        } else {
            &LATTICE_STAGES[..3]
        };

        for offset in 0..2 {
            let outputs = on_device(&input, width, height, offset, &parameters, stages);
            let expected = reference_eedi2_field_stages(&input, width, height, offset, &parameters);

            for (stage, actual) in stages.iter().zip(&outputs) {
                let expected_values = expected_stage(&expected, *stage);
                let stage_label = format!("{} at offset {offset}, {stage:?}", fixture.name);
                assert_same_plane(actual, expected_values, width, &stage_label);
            }
        }
    }
}

/// The arguments the sensitivity test moves off one at a time.
///
/// `mthresh` is above 10, so the Laplacian test decides some 8-bit pixels.
const SENSITIVITY_BASE: Eedi2Parameters = Eedi2Parameters {
    mthresh: 16,
    lthresh: 12,
    vthresh: 30,
    estr: 2,
    dstr: 4,
    maxd: 12,
    nt: 40,
    pp: 1,
    bits: 8,
    ssw: 0,
};

/// Each argument moved alone off [SENSITIVITY_BASE](crate::aa::eedi2::SENSITIVITY_BASE), by name.
fn moved_arguments() -> [(&'static str, Eedi2Parameters); 8] {
    let base = SENSITIVITY_BASE;

    [
        ("mthresh", Eedi2Parameters { mthresh: 24, ..base }),
        ("lthresh", Eedi2Parameters { lthresh: 24, ..base }),
        ("vthresh", Eedi2Parameters { vthresh: 60, ..base }),
        ("estr", Eedi2Parameters { estr: 1, ..base }),
        ("dstr", Eedi2Parameters { dstr: 2, ..base }),
        ("maxd", Eedi2Parameters { maxd: 4, ..base }),
        ("nt", Eedi2Parameters { nt: 10, ..base }),
        ("pp", Eedi2Parameters { pp: 0, ..base }),
    ]
}

/// Faint noisy stripes above shallow noisy diagonals, 64 by 64.
///
/// The stripes leave the edge mask to the thresholds, and the diagonals need a long reach.
fn sensitive_plane() -> Vec<f32> {
    let mut input = noisy_diagonals(64, 32, 9, 70, 130, 20);
    let diagonals = noisy_diagonals(64, 32, 6, 60, 140, 24);
    input.extend(diagonals);

    input
}

/// The reference's field passes at offsets 0 and 1.
fn reference_fields(input: &[f32], width: u32, height: u32, parameters: &Eedi2Parameters) -> [Vec<f32>; 2] {
    [0, 1].map(|offset| reference_eedi2_field(input, width, height, offset, parameters))
}

fn differing_samples(first: &[Vec<f32>; 2], second: &[Vec<f32>; 2]) -> usize {
    first
        .iter()
        .zip(second)
        .flat_map(|(first_pass, second_pass)| first_pass.iter().zip(second_pass))
        .filter(|(first_value, second_value)| first_value != second_value)
        .count()
}

#[test]
fn each_argument_alone_changes_the_field_passes() {
    let width = 64;
    let height = 64;
    let input = sensitive_plane();
    let base_fields = reference_fields(&input, width, height, &SENSITIVITY_BASE);

    assert_fields_match_reference(&input, width, height, &SENSITIVITY_BASE, "the base");

    for (name, parameters) in moved_arguments() {
        let moved_fields = reference_fields(&input, width, height, &parameters);
        let changed = differing_samples(&base_fields, &moved_fields);
        assert!(changed > 0, "moving {name} alone left both passes unchanged");

        let label = format!("{name} moved");
        assert_fields_match_reference(&input, width, height, &parameters, &label);
    }
}

/// The `FILLROUND` cases the device checks, as differences, run lengths and steps.
#[derive(Default)]
struct FillRoundCases {
    differences: Vec<i32>,
    lengths: Vec<u32>,
    steps: Vec<u32>,
}

impl FillRoundCases {
    fn push(&mut self, difference: i32, length: u32, step: u32) {
        self.differences.push(difference);
        self.lengths.push(length);
        self.steps.push(step);
    }

    /// Every step of a run of `length`, or every `stride`-th along with the last two.
    fn push_steps(&mut self, difference: i32, length: u32, stride: usize) {
        for step in (0..length).step_by(stride) {
            self.push(difference, length, step);
        }

        if stride > 1 {
            for step in length - 2..length {
                self.push(difference, length, step);
            }
        }
    }
}

/// Every 8-bit fill up to 64 long, a tie the plugin rounds away from the exact answer, 16-bit differences,
/// long runs and runs near the width cap.
fn fill_round_cases() -> FillRoundCases {
    let mut cases = FillRoundCases::default();
    for difference in -232..=232 {
        for length in 2..=64 {
            cases.push_steps(difference, length, 1);
        }
    }

    cases.push_steps(-232, 432, 1);

    for magnitude in (1..=59392).step_by(61) {
        for length in [2, 3, 5, 7, 16, 33, 64] {
            cases.push_steps(magnitude, length, 1);
            cases.push_steps(-magnitude, length, 1);
        }
    }

    let magnitudes = [1, 7, 116, 216, 232, 464, 3712, 59392, 65535];
    for length in [1000, 3837, 8192, 65533, 65534, 65535] {
        for magnitude in magnitudes {
            cases.push_steps(magnitude, length, 7);
            cases.push_steps(-magnitude, length, 7);
        }
    }

    cases
}

/// `trunc(step * difference / length + 0.5)` in exact arithmetic, which the plugin's f32 rounding departs
/// from at ties.
fn exact_fill_round(difference: i64, length: i64, step: i64) -> i64 {
    (2 * step * difference + length) / (2 * length)
}

#[test]
fn fill_round_matches_the_reference_on_the_device() {
    let cases = fill_round_cases();
    let expected: Vec<i64> = cases
        .differences
        .iter()
        .zip(&cases.lengths)
        .zip(&cases.steps)
        .map(|((difference, length), step)| {
            let difference = i64::from(*difference);
            let length = i64::from(*length);
            let step = i64::from(*step);
            reference_fill_round(difference, length, step)
        })
        .collect();
    let departures = cases
        .differences
        .iter()
        .zip(&cases.lengths)
        .zip(&cases.steps)
        .zip(&expected)
        .filter(|(((difference, length), step), wanted)| {
            let difference = i64::from(**difference);
            let length = i64::from(**length);
            let step = i64::from(**step);
            let exact = exact_fill_round(difference, length, step);
            exact != **wanted
        })
        .count();

    assert!(
        departures > 0,
        "the cases should include ties where the plugin departs from exact arithmetic"
    );

    let backend = backend();
    let client = backend.client();
    let results = eedi2_fill_round(client, &cases.differences, &cases.lengths, &cases.steps)
        .expect("eedi2_fill_round should succeed");
    let actual = read_f32(client, &results);
    assert_eq!(actual.len(), expected.len(), "every case should have a result");

    for (index, (got, want)) in actual.iter().zip(&expected).enumerate() {
        let difference = cases.differences[index];
        let length = cases.lengths[index];
        let step = cases.steps[index];
        assert_eq!(*got as i64, *want, "FILLROUND({difference}, {length}, {step})");
    }
}

#[test]
fn non_tile_multiple_planes_and_maxd_29_match_reference() {
    let backend = backend();
    let client = backend.client();
    let parameters = Eedi2Parameters {
        bits: 8,
        ssw: 0,
        mthresh: 10,
        lthresh: 20,
        vthresh: 20,
        estr: 2,
        dstr: 4,
        maxd: 29,
        nt: 50,
        pp: 1,
    };
    let settings = settings_for(&parameters);

    for (width, height) in [(17u32, 18u32), (129, 20), (257, 22)] {
        let mut input = Vec::with_capacity((width * height) as usize);
        for row in 0..height {
            for column in 0..width {
                let diag = (column + 2 * row) / 6 % 2;
                let value = if diag == 0 { 24.0 } else { 228.0 };
                input.push(value);
            }
        }

        let sizes = eedi2_scratch(width, height);
        let input_buffer = upload_f32(client, &input);
        let output_buffer = empty(client, size_of_val(input.as_slice()));
        let edges = empty(client, sizes.edges);
        let working = empty(client, sizes.working);
        let directions = empty(client, sizes.directions);
        let spare = empty(client, sizes.spare);
        let candidates = empty(client, sizes.candidates);
        let rebuilt = empty(client, sizes.rebuilt);
        let scratch = Eedi2Scratch {
            edges: &edges,
            working: &working,
            directions: &directions,
            spare: &spare,
            candidates: &candidates,
            rebuilt: &rebuilt,
        };

        for offset in [0u32, 1] {
            let input_plane = plane(&input_buffer, width, height);
            let output_plane = plane(&output_buffer, width, height);
            eedi2_field(client, input_plane, output_plane, scratch, offset, &settings)
                .expect("eedi2_field should succeed");

            let actual = read_f32(client, &output_buffer);
            let expected = reference_eedi2_field(&input, width, height, offset, &parameters);
            let label = format!("{width}x{height} maxd=29 offset {offset}");
            assert_same_plane(&actual, &expected, width, &label);
        }
    }
}

#[test]
fn paired_eedi2_fields_match_single_field_passes_including_maxd_29() {
    let backend = backend();
    let client = backend.client();

    for pp in [0u32, 1] {
        let parameters = Eedi2Parameters {
            bits: 8,
            ssw: 0,
            mthresh: 10,
            lthresh: 20,
            vthresh: 20,
            estr: 2,
            dstr: 4,
            maxd: 29,
            nt: 50,
            pp,
        };
        let settings = settings_for(&parameters);

        for (width, height) in [(17u32, 18u32), (129, 20), (257, 22)] {
            let mut input = Vec::with_capacity((width * height) as usize);
            for row in 0..height {
                for column in 0..width {
                    let diag = (column + 2 * row) / 6 % 2;
                    let value = if diag == 0 { 24.0 } else { 228.0 };
                    input.push(value);
                }
            }

            let sizes = eedi2_scratch(width, height);
            let input_buffer = upload_f32(client, &input);
            let even_out = empty(client, size_of_val(input.as_slice()));
            let odd_out = empty(client, size_of_val(input.as_slice()));

            let even_edges = empty(client, sizes.edges);
            let even_working = empty(client, sizes.working);
            let even_directions = empty(client, sizes.directions);
            let even_spare = empty(client, sizes.spare);
            let even_candidates = empty(client, sizes.candidates);
            let even_rebuilt = empty(client, sizes.rebuilt);
            let even_scratch = Eedi2Scratch {
                edges: &even_edges,
                working: &even_working,
                directions: &even_directions,
                spare: &even_spare,
                candidates: &even_candidates,
                rebuilt: &even_rebuilt,
            };

            let odd_edges = empty(client, sizes.edges);
            let odd_working = empty(client, sizes.working);
            let odd_directions = empty(client, sizes.directions);
            let odd_spare = empty(client, sizes.spare);
            let odd_candidates = empty(client, sizes.candidates);
            let odd_rebuilt = empty(client, sizes.rebuilt);
            let odd_scratch = Eedi2Scratch {
                edges: &odd_edges,
                working: &odd_working,
                directions: &odd_directions,
                spare: &odd_spare,
                candidates: &odd_candidates,
                rebuilt: &odd_rebuilt,
            };

            let input_plane = plane(&input_buffer, width, height);
            let even_plane = plane(&even_out, width, height);
            let odd_plane = plane(&odd_out, width, height);
            eedi2_fields(
                client,
                input_plane,
                even_plane,
                odd_plane,
                even_scratch,
                odd_scratch,
                &settings,
            )
            .expect("eedi2_fields should succeed");

            let even_actual = read_f32(client, &even_out);
            let odd_actual = read_f32(client, &odd_out);
            let even_expected = reference_eedi2_field(&input, width, height, 0, &parameters);
            let odd_expected = reference_eedi2_field(&input, width, height, 1, &parameters);

            let even_label = format!("paired {width}x{height} maxd=29 pp={pp} even");
            let odd_label = format!("paired {width}x{height} maxd=29 pp={pp} odd");
            assert_same_plane(&even_actual, &even_expected, width, &even_label);
            assert_same_plane(&odd_actual, &odd_expected, width, &odd_label);
        }
    }
}
