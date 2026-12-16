use av_toolbox_cubek::testing::{
    CloseDecisionTally,
    Eedi3Parameters,
    SplitMix,
    assert_same_plane,
    random_eedi3_parameters,
};

use super::{Bands, PlaneCase, assert_tally, compare_passes, diagonal_bands, on_device, on_device_together};

/// The columns of a mask set on single columns spaced `gap` apart.
fn island_columns(width: u32, gap: u32) -> Vec<u32> {
    (gap / 2..width).step_by(gap as usize).collect()
}

/// A mask set on `columns` on every row.
fn islands(width: u32, height: u32, columns: &[u32]) -> Vec<f32> {
    let mut mask = vec![0.0; width as usize * height as usize];
    for row in 0..height {
        for column in columns {
            mask[(row * width + column) as usize] = 255.0;
        }
    }

    mask
}

/// The columns further than `mdis` from every island.
fn inactive_columns(width: u32, columns: &[u32], mdis: u32) -> Vec<u32> {
    (0..width)
        .filter(|column| columns.iter().all(|island| column.abs_diff(*island) > mdis))
        .collect()
}

#[test]
fn inactive_columns_beside_active_ones_match() {
    let input_bands = Bands {
        slope: 2,
        period: 9,
        low: 20,
        high: 230,
        noise: 15,
    };
    let mdis = 3;
    let height = 16;

    let mut tally = CloseDecisionTally::new();
    for (width, gap) in [(31, 9), (32, 11), (33, 9), (97, 13), (256, 40)] {
        let mut random = SplitMix(u64::from(width + gap));
        let drawn = random_eedi3_parameters(&mut random, 8);
        let parameters = Eedi3Parameters { mdis, ..drawn };
        let input = diagonal_bands(width, height, &input_bands);
        let columns = island_columns(width, gap);
        let label = format!("{width} wide, islands {gap} apart");

        let mut case = PlaneCase::new(&label, width, height, parameters, input);
        case.mclip = Some(islands(width, height, &columns));
        let passes = on_device(&case);
        compare_passes(&mut tally, &case, &passes);

        let inactive = inactive_columns(width, &columns, mdis);
        assert!(!inactive.is_empty(), "{label}: no column is inactive");

        for pass in &passes {
            for row in pass.directions.chunks(width as usize) {
                for column in &inactive {
                    let direction = row[*column as usize];
                    assert_eq!(direction, 0, "{label}: inactive column {column} took a direction");
                }
            }
        }
    }

    assert_tally(&tally, "islands");
}

#[test]
fn wide_mdis_transposed_backpointers_match_reference() {
    let input_bands = Bands {
        slope: 3,
        period: 48,
        low: 40,
        high: 210,
        noise: 16,
    };
    let width = 240;
    let height = 32;
    let parameters = Eedi3Parameters {
        mdis: 35,
        nrad: 2,
        vcheck: 2,
        ..Eedi3Parameters::default()
    };

    let mut tally = CloseDecisionTally::new();

    let unmasked = PlaneCase::new(
        "wide mdis 35 unmasked",
        width,
        height,
        parameters,
        diagonal_bands(width, height, &input_bands),
    );
    let columns = island_columns(width, 23);
    let mut masked = PlaneCase::new(
        "wide mdis 35 masked",
        width,
        height,
        parameters,
        diagonal_bands(width, height, &input_bands),
    );
    masked.mclip = Some(islands(width, height, &columns));

    for case in [&unmasked, &masked] {
        let single_passes = on_device(case);
        let together_passes = on_device_together(case, None);
        compare_passes(&mut tally, case, &single_passes);
        compare_passes(&mut tally, case, &together_passes);

        let pairs = single_passes.iter().zip(&together_passes);
        for (offset, (single_pass, together_pass)) in pairs.enumerate() {
            let output_label = format!("{} offset {offset} output", case.label);
            assert_same_plane(&together_pass.output, &single_pass.output, width, &output_label);

            let directions_label = format!("{} offset {offset} directions", case.label);
            assert_same_plane(
                &together_pass.directions,
                &single_pass.directions,
                width,
                &directions_label,
            );
        }
    }

    assert_tally(&tally, "wide mdis 35");
}
