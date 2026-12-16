use av_toolbox_cubek::aa::Eedi3Check;
use av_toolbox_cubek::testing::{CloseDecisionTally, Eedi3Fixture, Eedi3Parameters, assert_same_plane};

use super::{
    Bands,
    PlaneCase,
    assert_tally,
    compare_passes,
    diagonal_bands,
    larger_masked_case,
    on_device,
    on_device_together,
    on_device_with_capacity,
    random_based_case,
};

/// Asserts that `case` runs the persistent check at `persistent` and the per-row check at `per_row`, and
/// that both runs give the same output and directions exactly.
///
/// Without a `persistent` capacity the run takes the device's.
fn assert_checks_agree(case: &PlaneCase, persistent: Option<u32>, per_row: u32) {
    let persistent_passes = on_device_with_capacity(case, persistent);
    let per_row_passes = on_device_with_capacity(case, Some(per_row));

    let pairs = persistent_passes.iter().zip(&per_row_passes);
    for (offset, (persistent_pass, per_row_pass)) in pairs.enumerate() {
        let label = format!("{} at offset {offset}", case.label);
        assert_eq!(persistent_pass.check, Eedi3Check::Persistent, "{label}");
        assert_eq!(per_row_pass.check, Eedi3Check::PerRow, "{label}");

        let output_label = format!("{label}: the output");
        assert_same_plane(
            &persistent_pass.output,
            &per_row_pass.output,
            case.width,
            &output_label,
        );

        let directions_label = format!("{label}: the directions");
        assert_same_plane(
            &persistent_pass.directions,
            &per_row_pass.directions,
            case.width,
            &directions_label,
        );
    }
}

/// Noisy diagonal bands, `width` by `height`, at the default arguments.
fn noisy_bands_case(label: &str, width: u32, height: u32) -> PlaneCase {
    let bands = Bands {
        slope: 3,
        period: 23,
        low: 20,
        high: 215,
        noise: 40,
    };
    let input = diagonal_bands(width, height, &bands);

    PlaneCase::new(label, width, height, Eedi3Parameters::default(), input)
}

#[test]
fn the_persistent_check_matches_the_per_row_check() {
    for seed in 0..=30 {
        let case = random_based_case(seed);
        assert_checks_agree(&case, None, 1);
    }

    let masked = larger_masked_case(Eedi3Parameters::default());
    assert_checks_agree(&masked, None, 1);

    let wide = noisy_bands_case("1500 wide", 1500, 40);
    assert_checks_agree(&wide, None, 1);
}

#[test]
fn the_capacity_edge_picks_the_path() {
    let case = noisy_bands_case("64 wide", 64, 12);

    assert_checks_agree(&case, Some(64), 63);
}

#[test]
fn a_plane_with_no_checked_row_is_still_assembled() {
    let case = noisy_bands_case("9 by 4", 9, 4);

    assert_checks_agree(&case, None, 1);
}

#[test]
fn vcheck_zero_skips_the_check() {
    let mut case = noisy_bands_case("vcheck 0", 240, 48);
    case.parameters.vcheck = 0;

    let passes = on_device(&case);
    let forced_passes = on_device_with_capacity(&case, Some(1));
    let every_pass = passes.iter().chain(&forced_passes);
    for pass in every_pass {
        assert_eq!(pass.check, Eedi3Check::Skipped);
    }

    let mut tally = CloseDecisionTally::new();
    compare_passes(&mut tally, &case, &passes);
    assert_tally(&tally, "vcheck 0");
}

#[test]
fn a_tall_plane_checks_every_row_in_order() {
    let case = noisy_bands_case("200 by 300", 200, 300);

    assert_checks_agree(&case, None, 1);
}

/// Asserts that both passes of `case` through one call match two single passes exactly, with the
/// persistent check running only on planes at most `capacity` wide when there is one.
fn assert_together_matches_single(case: &PlaneCase, capacity: Option<u32>) {
    let together_passes = on_device_together(case, capacity);
    let single_passes = on_device_with_capacity(case, capacity);
    assert_eq!(together_passes.len(), single_passes.len(), "{}", case.label);

    let pairs = together_passes.iter().zip(&single_passes);
    for (offset, (together_pass, single_pass)) in pairs.enumerate() {
        let label = format!("{} at offset {offset}", case.label);
        assert_eq!(together_pass.check, single_pass.check, "{label}");

        let output_label = format!("{label}: the output");
        assert_same_plane(
            &together_pass.output,
            &single_pass.output,
            case.width,
            &output_label,
        );

        let directions_label = format!("{label}: the directions");
        assert_same_plane(
            &together_pass.directions,
            &single_pass.directions,
            case.width,
            &directions_label,
        );
    }
}

#[test]
fn both_parities_in_one_launch_match_two_single_passes() {
    let mut cases: Vec<PlaneCase> = (0..=30).map(random_based_case).collect();
    cases.push(larger_masked_case(Eedi3Parameters::default()));
    cases.push(noisy_bands_case("1500 wide", 1500, 40));

    let fixture = Eedi3Fixture::named("based");
    let mut based = PlaneCase::of_fixture(fixture);
    based.sclip = fixture.sclip_plane();
    based.mclip = fixture.mclip_plane();
    cases.push(based);

    let mut unchecked = noisy_bands_case("vcheck 0", 240, 48);
    unchecked.parameters.vcheck = 0;
    cases.push(unchecked);

    for case in &cases {
        assert_together_matches_single(case, None);
        assert_together_matches_single(case, Some(1));
    }
}

#[test]
fn max_tiled_window_and_vcheck_edges_match_reference() {
    let mut tally = CloseDecisionTally::new();

    for vcheck in [1, 2, 3] {
        let label = format!("mdis 31 nrad 3 vcheck {vcheck}");
        let mut case = noisy_bands_case(&label, 256, 40);
        case.parameters.mdis = 31;
        case.parameters.nrad = 3;
        case.parameters.vcheck = vcheck;

        let passes = on_device(&case);
        compare_passes(&mut tally, &case, &passes);
        assert_checks_agree(&case, None, 1);
        assert_together_matches_single(&case, None);
    }

    let mut wide = noisy_bands_case("1025 wide mdis 31 nrad 3", 1025, 24);
    wide.parameters.mdis = 31;
    wide.parameters.nrad = 3;
    wide.parameters.vcheck = 2;

    let wide_passes = on_device(&wide);
    compare_passes(&mut tally, &wide, &wide_passes);
    assert_checks_agree(&wide, None, 1);
    assert_together_matches_single(&wide, None);

    assert_tally(&tally, "max tiled window and vcheck edges");
}

#[test]
fn compact_prep_check_and_16bit_fallback_match_per_row() {
    for bits in [8u32, 10, 16] {
        let scale = 1u32 << (bits - 8);
        let bands = Bands {
            slope: 3,
            period: 23,
            low: 20 * scale,
            high: 210 * scale,
            noise: 40 * scale,
        };
        let input = diagonal_bands(192, 48, &bands);
        let sclip_bands = Bands {
            slope: 2,
            period: 17,
            low: 32 * scale,
            high: 210 * scale,
            noise: 24 * scale,
        };
        let sclip = diagonal_bands(192, 48, &sclip_bands);

        for vcheck in [1u32, 2, 3] {
            for with_sclip in [false, true] {
                let label = format!("bits {bits} vcheck {vcheck} sclip {with_sclip}");
                let parameters = Eedi3Parameters {
                    bits,
                    vcheck,
                    ..Default::default()
                };
                let mut case = PlaneCase::new(&label, 192, 48, parameters, input.clone());
                if with_sclip {
                    case.sclip = Some(sclip.clone());
                }

                assert_checks_agree(&case, None, 1);
                assert_together_matches_single(&case, None);
            }
        }
    }

    let narrow = noisy_bands_case("narrow 9x20", 9, 20);
    assert_checks_agree(&narrow, None, 1);
    assert_together_matches_single(&narrow, None);
}

#[test]
fn interior_nrad2_and_packed_lds_match_reference() {
    let mut tally = CloseDecisionTally::new();

    for bits in [8u32, 10] {
        let scale = 1u32 << (bits - 8);
        let bands = Bands {
            slope: 4,
            period: 29,
            low: 16 * scale,
            high: 215 * scale,
            noise: 32 * scale,
        };
        let input = diagonal_bands(256, 36, &bands);

        for nrad in [0u32, 1, 2, 3] {
            let label = format!("bits {bits} nrad {nrad} mdis 20");
            let parameters = Eedi3Parameters {
                bits,
                nrad,
                mdis: 20,
                ..Default::default()
            };
            let case = PlaneCase::new(&label, 256, 36, parameters, input.clone());
            let passes = on_device(&case);
            compare_passes(&mut tally, &case, &passes);
            assert_checks_agree(&case, None, 1);
            assert_together_matches_single(&case, None);
        }
    }

    for width in [5u32, 9, 33] {
        let label = format!("narrow {width}x16 nrad 2");
        let case = noisy_bands_case(&label, width, 16);
        let passes = on_device(&case);
        compare_passes(&mut tally, &case, &passes);
        assert_checks_agree(&case, None, 1);
        assert_together_matches_single(&case, None);
    }

    assert_tally(&tally, "interior nrad2 and packed LDS");
}

#[test]
fn masked_fast_interior_and_odd_width_status_u16_match_reference() {
    let mut tally = CloseDecisionTally::new();
    let width = 165u32;
    let height = 36u32;
    let mask = super::column_band_mask(width, height, &[(48, 56), (92, 108), (140, 150)]);

    for bits in [8u32, 10] {
        let scale = 1u32 << (bits - 8);
        let bands = Bands {
            slope: 3,
            period: 25,
            low: 18 * scale,
            high: 215 * scale,
            noise: 36 * scale,
        };
        let input = diagonal_bands(width, height, &bands);

        for vcheck in [0u32, 2] {
            let label = format!("masked fast_interior odd {width}x{height} bits {bits} vcheck {vcheck}");
            let parameters = Eedi3Parameters {
                bits,
                nrad: 2,
                mdis: 20,
                vcheck,
                ..Default::default()
            };
            let mut case = PlaneCase::new(&label, width, height, parameters, input.clone());
            case.mclip = Some(mask.clone());

            let passes = on_device(&case);
            compare_passes(&mut tally, &case, &passes);
            if vcheck > 0 {
                assert_checks_agree(&case, None, 1);
            }
            assert_together_matches_single(&case, None);
        }
    }

    assert_tally(&tally, "masked fast_interior and odd width status_u16");
}
