use av_toolbox_models::Store;

use crate::aa::{
    NNEDI3_NNS,
    NNEDI3_PACK,
    NNEDI3_WEIGHTS_BYTES,
    NNEDI3_WEIGHTS_FILE,
    NNEDI3_XDIM,
    NNEDI3_YDIM,
    Nnedi3Arguments,
    Nnedi3Clamp,
    PreparedNnedi3Weights,
    predictor_offset,
};
use crate::testing::{
    reference_nnedi3_field,
    reference_nnedi3_fields,
    reference_window_stats_i64,
    reference_window_stats_u32,
    round_half_even_nonneg,
};

#[test]
fn predictor_offsets_match_reference_table() {
    let expected_etype0: [[usize; 7]; 5] = [
        [1092, 4228, 10436, 22788, 41284, 43396, 47556],
        [55812, 62084, 74500, 99204, 136196, 140420, 148740],
        [165252, 177796, 202628, 252036, 326020, 334468, 351108],
        [384132, 409220, 458884, 557700, 705668, 722564, 755844],
        [821892, 872068, 971396, 1169028, 1464964, 1498756, 1565316],
    ];
    let etype_stride = 1_696_320usize;

    for (nns, row) in expected_etype0.iter().enumerate() {
        for (nsize, &expected) in row.iter().enumerate() {
            assert_eq!(
                predictor_offset(0, nns as u32, nsize as u32),
                expected,
                "etype 0, nns {nns}, nsize {nsize}"
            );
            assert_eq!(
                predictor_offset(1, nns as u32, nsize as u32),
                expected + etype_stride,
                "etype 1, nns {nns}, nsize {nsize}"
            );
        }
    }

    let last_offset = predictor_offset(1, 4, 6);
    let last_taps = (NNEDI3_XDIM[6] * NNEDI3_YDIM[6]) as usize;
    let last_neurons = NNEDI3_NNS[4] as usize;
    let end = last_offset + 4 * last_neurons * (last_taps + 1);
    assert_eq!(end * size_of::<f32>(), NNEDI3_WEIGHTS_BYTES);
}

#[test]
fn round_half_even_nonneg_handles_ties_and_bounds() {
    assert_eq!(round_half_even_nonneg(0.0), 0.0);
    assert_eq!(round_half_even_nonneg(0.25), 0.0);
    assert_eq!(round_half_even_nonneg(0.5), 0.0);
    assert_eq!(round_half_even_nonneg(0.75), 1.0);
    assert_eq!(round_half_even_nonneg(1.5), 2.0);
    assert_eq!(round_half_even_nonneg(2.5), 2.0);
    assert_eq!(round_half_even_nonneg(3.5), 4.0);
    assert_eq!(round_half_even_nonneg(254.5), 254.0);
    assert_eq!(round_half_even_nonneg(255.0), 255.0);
    assert_eq!(round_half_even_nonneg(65534.5), 65534.0);
    assert_eq!(round_half_even_nonneg(65535.0), 65535.0);
}

#[test]
fn window_stats_u32_matches_i64_across_depths_and_sizes() {
    let mut state = 0x517C_C1B7_2722_0A95u64;
    let mut next_u64 = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };

    let depths = [8u32, 10, 12, 13, 16];
    let mut checked = 0usize;

    for nsize in 0..7 {
        let taps = NNEDI3_XDIM[nsize] * NNEDI3_YDIM[nsize];
        for &bits in &depths {
            let peak = (1u32 << bits) - 1;

            // Edge cases: all zero, sum=1, sum=2, sum=taps-1, sum=taps, all peak, constant mid,
            // single +1 perturbation, extreme binary.
            let special_cases: [(u32, u64); 9] = [
                (0, 0),
                (1, 1),
                (2, 2),
                (taps - 1, u64::from(taps - 1)),
                (taps, u64::from(taps)),
                (taps * peak, u64::from(taps) * u64::from(peak) * u64::from(peak)),
                (
                    taps * (peak / 2),
                    u64::from(taps) * u64::from(peak / 2) * u64::from(peak / 2),
                ),
                (
                    taps * (peak / 2) + 1,
                    u64::from(taps - 1) * u64::from(peak / 2) * u64::from(peak / 2)
                        + u64::from(peak / 2 + 1) * u64::from(peak / 2 + 1),
                ),
                (
                    (taps / 2) * peak,
                    u64::from(taps / 2) * u64::from(peak) * u64::from(peak),
                ),
            ];
            for (sum, sum_sq) in special_cases {
                let u32_stats = reference_window_stats_u32(sum, sum_sq, taps);
                let i64_stats = reference_window_stats_i64(sum, sum_sq, taps);
                assert_eq!(u32_stats.mean.to_bits(), i64_stats.mean.to_bits());
                assert_eq!(u32_stats.flat, i64_stats.flat);
                assert_eq!(u32_stats.sigma.to_bits(), i64_stats.sigma.to_bits());
                assert_eq!(u32_stats.rho.to_bits(), i64_stats.rho.to_bits());
                checked += 1;
            }

            // 320 randomized windows per (nsize, depth) mixing near-flat and full-range windows.
            for trial in 0..320 {
                let mut sum = 0u32;
                let mut sum_sq = 0u64;
                if trial % 2 == 0 {
                    let base = (next_u64() as u32) % (peak.saturating_sub(2).max(1));
                    let span = ((next_u64() as u32) % 3) + 1;
                    for _ in 0..taps {
                        let sample = (base + ((next_u64() as u32) % span)).min(peak);
                        sum += sample;
                        sum_sq += u64::from(sample) * u64::from(sample);
                    }
                } else {
                    for _ in 0..taps {
                        let sample = (next_u64() as u32) % (peak + 1);
                        sum += sample;
                        sum_sq += u64::from(sample) * u64::from(sample);
                    }
                }

                let u32_stats = reference_window_stats_u32(sum, sum_sq, taps);
                let i64_stats = reference_window_stats_i64(sum, sum_sq, taps);
                assert_eq!(
                    u32_stats.mean.to_bits(),
                    i64_stats.mean.to_bits(),
                    "mean mismatch for taps={taps}, bits={bits}, sum={sum}, sum_sq={sum_sq}"
                );
                assert_eq!(
                    u32_stats.flat, i64_stats.flat,
                    "flat mismatch for taps={taps}, bits={bits}, sum={sum}, sum_sq={sum_sq}"
                );
                assert_eq!(
                    u32_stats.sigma.to_bits(),
                    i64_stats.sigma.to_bits(),
                    "sigma mismatch for taps={taps}, bits={bits}, sum={sum}, sum_sq={sum_sq}"
                );
                assert_eq!(
                    u32_stats.rho.to_bits(),
                    i64_stats.rho.to_bits(),
                    "rho mismatch for taps={taps}, bits={bits}, sum={sum}, sum_sq={sum_sq}"
                );
                checked += 1;
            }
        }
    }

    assert!(checked >= 10_000);
}

#[test]
fn worked_example_from_reference_spec_matches_cpu_reference() {
    let store = Store::from_environment();
    let located = match store.find(NNEDI3_PACK, NNEDI3_WEIGHTS_FILE) {
        Ok(located) => located,
        Err(missing) => {
            println!("NNEDI3 weights are not installed, so the worked example is skipped: {missing}");
            return;
        },
    };

    let bytes = located.read().expect("installed NNEDI3 weights should read");
    let arguments = Nnedi3Arguments::default();
    let weights = PreparedNnedi3Weights::parse_and_prepare(&bytes, &arguments, 8)
        .expect("installed NNEDI3 weights should parse");

    let width = 16u32;
    let height = 8u32;
    let mut input = Vec::with_capacity((width * height) as usize);
    for row in 0..height {
        for col in 0..width {
            let sample = if col >= 2 * row + 3 { 200.0 } else { 40.0 };
            input.push(sample);
        }
    }

    let expected_pass0: [u16; 128] = [
        40, 40, 40, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 40, 39, 37, 98, 123,
        147, 183, 208, 201, 198, 199, 201, 202, 202, 201, 200, 40, 40, 40, 40, 40, 40, 40, 200, 200, 200,
        200, 200, 200, 200, 200, 200, 39, 40, 40, 38, 38, 36, 25, 50, 101, 147, 183, 207, 202, 201, 201, 200,
        40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 200, 200, 200, 200, 200, 40, 40, 40, 39, 38, 40, 41, 42,
        41, 39, 25, 56, 101, 118, 133, 203, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 200,
        40, 40, 40, 40, 40, 40, 40, 39, 38, 40, 41, 40, 40, 40, 37, 200,
    ];
    let expected_pass1: [u16; 128] = [
        40, 39, 39, 38, 40, 202, 201, 199, 199, 201, 202, 202, 201, 200, 201, 200, 40, 40, 40, 40, 40, 200,
        200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 40, 40, 40, 39, 37, 98, 123, 147, 183, 208, 201,
        198, 199, 201, 201, 201, 40, 40, 40, 40, 40, 40, 40, 40, 40, 200, 200, 200, 200, 200, 200, 200, 40,
        40, 39, 40, 40, 38, 38, 36, 25, 50, 101, 147, 183, 210, 204, 201, 40, 40, 40, 40, 40, 40, 40, 40, 40,
        40, 40, 40, 40, 200, 200, 200, 40, 40, 40, 40, 39, 39, 38, 40, 41, 42, 41, 39, 25, 56, 98, 99, 40,
        40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40,
    ];
    let expected_merged: [u16; 128] = [
        40, 40, 40, 119, 120, 201, 201, 200, 200, 201, 201, 201, 201, 200, 201, 200, 40, 40, 39, 69, 82, 174,
        192, 204, 201, 199, 200, 201, 201, 201, 201, 200, 40, 40, 40, 40, 39, 69, 82, 174, 192, 204, 201,
        199, 200, 201, 201, 201, 40, 40, 40, 39, 39, 38, 33, 45, 71, 174, 192, 204, 201, 201, 201, 200, 40,
        40, 40, 40, 40, 39, 39, 38, 33, 45, 71, 174, 192, 205, 202, 201, 40, 40, 40, 40, 39, 40, 41, 41, 41,
        40, 33, 48, 71, 159, 167, 202, 40, 40, 40, 40, 40, 40, 39, 40, 41, 41, 41, 40, 33, 48, 69, 150, 40,
        40, 40, 40, 40, 40, 40, 40, 39, 40, 41, 40, 40, 40, 39, 120,
    ];

    let pass0 = reference_nnedi3_field(&input, width, height, 0, &weights, Nnedi3Clamp::StoreLimit);
    let pass1 = reference_nnedi3_field(&input, width, height, 1, &weights, Nnedi3Clamp::StoreLimit);
    let merged = reference_nnedi3_fields(&input, width, height, &weights);

    let pass0_u16: Vec<u16> = pass0.output.iter().map(|&value| value as u16).collect();
    let pass1_u16: Vec<u16> = pass1.output.iter().map(|&value| value as u16).collect();
    let merged_u16: Vec<u16> = merged.output.iter().map(|&value| value as u16).collect();

    assert_eq!(pass0_u16, expected_pass0);
    assert_eq!(pass1_u16, expected_pass1);
    assert_eq!(merged_u16, expected_merged);
}
