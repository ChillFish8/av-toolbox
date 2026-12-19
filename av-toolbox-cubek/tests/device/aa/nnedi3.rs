use av_toolbox_cubek::aa::{
    NNEDI3_PACK,
    NNEDI3_WEIGHTS_FILE,
    Nnedi3Arguments,
    Nnedi3Clamp,
    Nnedi3Scratch,
    Nnedi3Weights,
    PreparedNnedi3Weights,
    nnedi3_double_height,
    nnedi3_double_height_scratch,
    nnedi3_field,
    nnedi3_fields,
    nnedi3_scratch,
    scatter_even_rows,
};
use av_toolbox_cubek::testing::{
    Nnedi3MatchSummary,
    assert_nnedi3_field_matches,
    assert_nnedi3_merge_matches,
    reference_nnedi3_field,
    reference_nnedi3_fields,
};
use av_toolbox_models::Store;

use crate::support::{backend, empty, plane, read_f32, upload_f32};

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

fn make_test_plane(width: u32, height: u32, bits: u32, seed: u64) -> Vec<f32> {
    let peak = (1u32 << bits) - 1;
    let mut rng = SplitMix64::new(seed);
    let mut data = Vec::with_capacity((width * height) as usize);

    for row in 0..height {
        for col in 0..width {
            let value = match (seed + u64::from(row / 4)) % 3 {
                0 => {
                    // Slanted high-contrast edge with small noise.
                    let threshold = (2 * row + 3) % width.max(1);
                    let base = if col >= threshold { peak * 4 / 5 } else { peak / 5 };
                    let jitter = (rng.next_u64() as u32) % 5;
                    base.saturating_add(jitter).min(peak)
                },
                1 => {
                    // Uniform random samples across the full code range.
                    (rng.next_u64() as u32) % (peak + 1)
                },
                _ => {
                    // Near-flat region with sparse spikes.
                    let base = peak / 2;
                    let roll = (rng.next_u64() as u32) % 16;
                    if roll == 0 {
                        peak
                    } else if roll == 1 {
                        0
                    } else {
                        base.saturating_add(roll % 3).min(peak)
                    }
                },
            };
            data.push(value as f32);
        }
    }

    data
}

fn make_overshoot_plane(width: u32, height: u32, bits: u32) -> Vec<f32> {
    let peak = ((1u32 << bits) - 1) as f32;
    let mut data = Vec::with_capacity((width * height) as usize);
    for row in 0..height {
        for col in 0..width {
            let band = (row / 2) % 4;
            let sample = if band == 1 || band == 2 {
                if (col + row).is_multiple_of(7) { 0.0 } else { peak }
            } else {
                0.0
            };
            data.push(sample);
        }
    }

    data
}

fn run_field_on_device(
    input: &[f32],
    width: u32,
    height: u32,
    offset: u32,
    prepared: &PreparedNnedi3Weights,
    clamp: Nnedi3Clamp,
) -> (Vec<f32>, Vec<f32>) {
    let backend = backend();
    let client = backend.client();
    let weights = Nnedi3Weights::upload(client, prepared).expect("NNEDI3 weights should upload");

    let plane_bytes = size_of_val(input);
    let input_buf = upload_f32(client, input);
    let output_buf = empty(client, plane_bytes);
    let sizes = nnedi3_scratch(width, height, false);
    let rebuilt_buf = empty(client, sizes.rebuilt);
    let queue_buf = empty(client, sizes.queue);
    let counter_buf = empty(client, sizes.counter);

    let input_plane = plane(&input_buf, width, height);
    let output_plane = plane(&output_buf, width, height);
    let scratch = Nnedi3Scratch {
        rebuilt: &rebuilt_buf,
        queue: &queue_buf,
        counter: &counter_buf,
    };

    nnedi3_field(
        client,
        input_plane,
        output_plane,
        scratch,
        offset,
        &weights,
        clamp,
    )
    .expect("nnedi3_field should succeed");

    let found_rebuilt = read_f32(client, &rebuilt_buf);
    let found_output = read_f32(client, &output_buf);
    (found_rebuilt, found_output)
}

fn run_fields_on_device(
    input: &[f32],
    width: u32,
    height: u32,
    prepared: &PreparedNnedi3Weights,
) -> Vec<f32> {
    let backend = backend();
    let client = backend.client();
    let weights = Nnedi3Weights::upload(client, prepared).expect("NNEDI3 weights should upload");

    let plane_bytes = size_of_val(input);
    let input_buf = upload_f32(client, input);
    let output_buf = empty(client, plane_bytes);
    let sizes = nnedi3_scratch(width, height, true);
    let rebuilt_buf = empty(client, sizes.rebuilt);
    let queue_buf = empty(client, sizes.queue);
    let counter_buf = empty(client, sizes.counter);

    let input_plane = plane(&input_buf, width, height);
    let output_plane = plane(&output_buf, width, height);
    let scratch = Nnedi3Scratch {
        rebuilt: &rebuilt_buf,
        queue: &queue_buf,
        counter: &counter_buf,
    };

    nnedi3_fields(client, input_plane, output_plane, scratch, &weights)
        .expect("nnedi3_fields should succeed");

    read_f32(client, &output_buf)
}

fn installed_weights_bytes() -> Option<Vec<u8>> {
    let store = Store::from_environment();
    let located = match store.find(NNEDI3_PACK, NNEDI3_WEIGHTS_FILE) {
        Ok(located) => located,
        Err(missing) => {
            println!("NNEDI3 weights are not installed, so real-weight device tests are skipped: {missing}");
            return None;
        },
    };

    let bytes = located.read().expect("installed NNEDI3 weights should read");
    Some(bytes.into_owned())
}

#[test]
fn synthetic_nnedi3_field_matches_reference_across_all_pscrn_and_shapes() {
    let mut summary = Nnedi3MatchSummary::default();

    // Sweep every pscrn mode (0..=4) across representative shapes, depths, and offsets.
    let shapes = [(1u32, 2u32), (3, 4), (7, 6), (65, 34), (193, 20)];
    let depths = [8u32, 10, 12, 16];

    for pscrn in 0..=4 {
        let (width, height) = shapes[pscrn as usize];
        let bits = depths[(pscrn as usize) % depths.len()];
        let arguments = Nnedi3Arguments {
            nsize: pscrn,
            nns: pscrn % 3,
            qual: if pscrn % 2 == 0 { 2 } else { 1 },
            etype: pscrn % 2,
            pscrn,
        };
        let prepared = PreparedNnedi3Weights::synthetic(&arguments, bits, 0x100 + u64::from(pscrn));
        let input = make_test_plane(width, height, bits, 0x200 + u64::from(pscrn));

        for offset in 0..=1 {
            let clamp = if offset == 0 {
                Nnedi3Clamp::StoreLimit
            } else {
                Nnedi3Clamp::Peak
            };
            let reference = reference_nnedi3_field(&input, width, height, offset, &prepared, clamp);
            let (found_rebuilt, found_output) =
                run_field_on_device(&input, width, height, offset, &prepared, clamp);
            let label = format!("synthetic pscrn={pscrn} {width}x{height} bits={bits} offset={offset}");
            let case_summary =
                assert_nnedi3_field_matches(&found_rebuilt, &found_output, &reference, width, &label);
            summary.accumulate(case_summary);
        }
    }

    // Cover every nsize (0..=6) and every nns (0..=4) with both qual values.
    for nsize in 0..=6 {
        let nns = nsize % 5;
        let qual = if nsize % 2 == 0 { 2 } else { 1 };
        let bits = depths[(nsize as usize) % depths.len()];
        let arguments = Nnedi3Arguments {
            nsize,
            nns,
            qual,
            etype: 0,
            pscrn: if nsize == 3 { 1 } else { 4 },
        };
        let width = 37;
        let height = 16;
        let prepared = PreparedNnedi3Weights::synthetic(&arguments, bits, 0x500 + u64::from(nsize));
        let input = make_test_plane(width, height, bits, 0x600 + u64::from(nsize));
        let reference = reference_nnedi3_field(&input, width, height, 0, &prepared, Nnedi3Clamp::StoreLimit);
        let (found_rebuilt, found_output) =
            run_field_on_device(&input, width, height, 0, &prepared, Nnedi3Clamp::StoreLimit);
        let label = format!("synthetic nsize={nsize} nns={nns} qual={qual} bits={bits}");
        let case_summary =
            assert_nnedi3_field_matches(&found_rebuilt, &found_output, &reference, width, &label);
        summary.accumulate(case_summary);
    }

    summary.assert_rates("synthetic_nnedi3_field_sweep");
}

#[test]
fn synthetic_nnedi3_fields_matches_reference_and_clamps_to_peak() {
    let mut summary = Nnedi3MatchSummary::default();
    let depths = [8u32, 10, 12, 16];

    for (index, &bits) in depths.iter().enumerate() {
        let arguments = Nnedi3Arguments {
            nsize: index as u32,
            nns: 1,
            qual: 2,
            etype: 0,
            pscrn: (index as u32) + 1,
        };
        let prepared = PreparedNnedi3Weights::synthetic(&arguments, bits, 0x900 + index as u64);
        let width = 65;
        let height = 24;
        let input = if bits == 10 {
            make_overshoot_plane(width, height, bits)
        } else {
            make_test_plane(width, height, bits, 0xA00 + index as u64)
        };

        let reference = reference_nnedi3_fields(&input, width, height, &prepared);
        let found_output = run_fields_on_device(&input, width, height, &prepared);
        let peak = prepared.peak();

        for &sample in &found_output {
            assert!(
                (0.0..=peak).contains(&sample),
                "merged sample {sample} exceeded 0..={peak} at {bits} bits"
            );
        }

        let label = format!("synthetic_fields bits={bits}");
        let case_summary = assert_nnedi3_merge_matches(&found_output, &reference, width, &label);
        summary.accumulate(case_summary);
    }

    summary.assert_rates("synthetic_nnedi3_fields_sweep");
}

#[test]
fn worked_example_from_reference_spec_matches_on_device() {
    let Some(bytes) = installed_weights_bytes() else {
        return;
    };

    let arguments = Nnedi3Arguments::default();
    let prepared = PreparedNnedi3Weights::parse_and_prepare(&bytes, &arguments, 8)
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

    for offset in 0..=1 {
        let reference =
            reference_nnedi3_field(&input, width, height, offset, &prepared, Nnedi3Clamp::StoreLimit);
        let (found_rebuilt, found_output) =
            run_field_on_device(&input, width, height, offset, &prepared, Nnedi3Clamp::StoreLimit);
        let label = format!("worked_example pass o={offset}");
        assert_nnedi3_field_matches(&found_rebuilt, &found_output, &reference, width, &label);
    }

    let merge_ref = reference_nnedi3_fields(&input, width, height, &prepared);
    let found_merged = run_fields_on_device(&input, width, height, &prepared);
    assert_nnedi3_merge_matches(&found_merged, &merge_ref, width, "worked_example merged");
}

#[test]
fn real_weights_sweep_across_modes_and_depths() {
    let Some(bytes) = installed_weights_bytes() else {
        return;
    };

    let cases: [(u32, u32, u32, Nnedi3Arguments); 8] = [
        (
            1,
            2,
            8,
            Nnedi3Arguments {
                nsize: 0,
                nns: 0,
                qual: 1,
                etype: 0,
                pscrn: 4,
            },
        ),
        (
            5,
            4,
            10,
            Nnedi3Arguments {
                nsize: 4,
                nns: 1,
                qual: 2,
                etype: 1,
                pscrn: 1,
            },
        ),
        (
            67,
            46,
            8,
            Nnedi3Arguments {
                nsize: 0,
                nns: 4,
                qual: 2,
                etype: 0,
                pscrn: 4,
            },
        ),
        (
            67,
            46,
            10,
            Nnedi3Arguments {
                nsize: 1,
                nns: 2,
                qual: 1,
                etype: 1,
                pscrn: 3,
            },
        ),
        (
            67,
            46,
            12,
            Nnedi3Arguments {
                nsize: 5,
                nns: 3,
                qual: 2,
                etype: 1,
                pscrn: 2,
            },
        ),
        (
            67,
            46,
            16,
            Nnedi3Arguments {
                nsize: 6,
                nns: 1,
                qual: 1,
                etype: 0,
                pscrn: 1,
            },
        ),
        (
            67,
            24,
            8,
            Nnedi3Arguments {
                nsize: 3,
                nns: 0,
                qual: 1,
                etype: 0,
                pscrn: 0,
            },
        ),
        (
            257,
            32,
            10,
            Nnedi3Arguments {
                nsize: 2,
                nns: 2,
                qual: 2,
                etype: 0,
                pscrn: 4,
            },
        ),
    ];

    let mut summary = Nnedi3MatchSummary::default();

    for (index, &(width, height, bits, arguments)) in cases.iter().enumerate() {
        let prepared = PreparedNnedi3Weights::parse_and_prepare(&bytes, &arguments, bits)
            .expect("installed NNEDI3 weights should parse");
        let input = make_test_plane(width, height, bits, 0xC00 + index as u64);

        let reference = reference_nnedi3_field(&input, width, height, 0, &prepared, Nnedi3Clamp::StoreLimit);
        let (found_rebuilt, found_output) =
            run_field_on_device(&input, width, height, 0, &prepared, Nnedi3Clamp::StoreLimit);
        let label = format!(
            "real_weights case {index} {width}x{height} bits={bits} nsize={} nns={} qual={} etype={} pscrn={}",
            arguments.nsize, arguments.nns, arguments.qual, arguments.etype, arguments.pscrn
        );
        let case_summary =
            assert_nnedi3_field_matches(&found_rebuilt, &found_output, &reference, width, &label);
        summary.accumulate(case_summary);

        let merge_ref = reference_nnedi3_fields(&input, width, height, &prepared);
        let found_merged = run_fields_on_device(&input, width, height, &prepared);
        let merge_summary = assert_nnedi3_merge_matches(&found_merged, &merge_ref, width, &label);
        summary.accumulate(merge_summary);
    }

    summary.assert_rates("real_weights_sweep");
}

#[test]
fn predict_tails_and_narrow_widths_match_reference() {
    let backend = backend();
    let client = backend.client();
    let mut summary = Nnedi3MatchSummary::default();
    let widths = [1u32, 3, 7, 15, 31, 47, 48, 63, 65, 127, 129];
    let heights = [2u32, 4, 6];
    let bits = 16u32;

    for nsize in 0..=6 {
        let qual = if nsize % 2 == 0 { 2 } else { 1 };
        let arguments = Nnedi3Arguments {
            nsize,
            nns: 0,
            qual,
            etype: 0,
            pscrn: 0,
        };
        let prepared = PreparedNnedi3Weights::synthetic(&arguments, bits, 0xD00 + u64::from(nsize));
        let weights = Nnedi3Weights::upload(client, &prepared).expect("NNEDI3 weights should upload");

        for (height_index, &height) in heights.iter().enumerate() {
            for (width_index, &width) in widths.iter().enumerate() {
                let seed = 0xE00 + u64::from(nsize) * 100 + (height_index as u64) * 20 + width_index as u64;
                let mut input = make_test_plane(width, height, bits, seed);
                if !input.is_empty() {
                    input[0] = 0.0;
                    let last = input.len() - 1;
                    input[last] = 65535.0;
                }

                let offset = (width_index as u32) & 1;
                let reference =
                    reference_nnedi3_field(&input, width, height, offset, &prepared, Nnedi3Clamp::StoreLimit);

                let plane_bytes = size_of_val(input.as_slice());
                let input_buf = upload_f32(client, &input);
                let output_buf = empty(client, plane_bytes);
                let sizes = nnedi3_scratch(width, height, false);
                let rebuilt_buf = empty(client, sizes.rebuilt);
                let queue_buf = empty(client, sizes.queue);
                let counter_buf = empty(client, sizes.counter);

                let input_plane = plane(&input_buf, width, height);
                let output_plane = plane(&output_buf, width, height);
                let scratch = Nnedi3Scratch {
                    rebuilt: &rebuilt_buf,
                    queue: &queue_buf,
                    counter: &counter_buf,
                };
                nnedi3_field(
                    client,
                    input_plane,
                    output_plane,
                    scratch,
                    offset,
                    &weights,
                    Nnedi3Clamp::StoreLimit,
                )
                .expect("nnedi3_field should succeed");

                let found_rebuilt = read_f32(client, &rebuilt_buf);
                let found_output = read_f32(client, &output_buf);
                let label = format!("tail_narrow nsize={nsize} {width}x{height} qual={qual} offset={offset}");
                let case_summary =
                    assert_nnedi3_field_matches(&found_rebuilt, &found_output, &reference, width, &label);
                summary.accumulate(case_summary);
            }
        }
    }

    summary.assert_rates("predict_tails_and_narrow_widths");
}

#[test]
fn all_cubic_flat_plane_runs_zero_indirect_predict_groups() {
    let mut summary = Nnedi3MatchSummary::default();
    let width = 65u32;
    let height = 24u32;
    let bits = 10u32;
    let input = vec![512.0f32; (width * height) as usize];

    for pscrn in [1u32, 4u32] {
        let arguments = Nnedi3Arguments {
            nsize: 0,
            nns: 1,
            qual: 1,
            etype: 0,
            pscrn,
        };
        let prepared = PreparedNnedi3Weights::synthetic(&arguments, bits, 0xF00 + u64::from(pscrn));

        for offset in 0..=1 {
            let reference =
                reference_nnedi3_field(&input, width, height, offset, &prepared, Nnedi3Clamp::StoreLimit);
            let (found_rebuilt, found_output) =
                run_field_on_device(&input, width, height, offset, &prepared, Nnedi3Clamp::StoreLimit);
            let label = format!("flat_plane field pscrn={pscrn} offset={offset}");
            let case_summary =
                assert_nnedi3_field_matches(&found_rebuilt, &found_output, &reference, width, &label);
            summary.accumulate(case_summary);
        }

        let merge_ref = reference_nnedi3_fields(&input, width, height, &prepared);
        let found_merged = run_fields_on_device(&input, width, height, &prepared);
        let label = format!("flat_plane fields pscrn={pscrn}");
        let merge_summary = assert_nnedi3_merge_matches(&found_merged, &merge_ref, width, &label);
        summary.accumulate(merge_summary);
    }

    summary.assert_rates("all_cubic_flat_plane");
}

#[test]
fn pscrn_zero_produces_exact_reference_without_prescreen_queue() {
    let mut summary = Nnedi3MatchSummary::default();
    let widths = [1u32, 7, 65, 193];
    let height = 10u32;
    let bits = 10u32;

    for nsize in [0u32, 4, 6] {
        let arguments = Nnedi3Arguments {
            nsize,
            nns: 0,
            qual: if nsize == 0 { 2 } else { 1 },
            etype: 0,
            pscrn: 0,
        };
        let prepared = PreparedNnedi3Weights::synthetic(&arguments, bits, 0x1100 + u64::from(nsize));

        for (width_index, &width) in widths.iter().enumerate() {
            let seed = 0x1200 + u64::from(nsize) * 16 + width_index as u64;
            let input = make_test_plane(width, height, bits, seed);

            for offset in 0..=1 {
                let reference =
                    reference_nnedi3_field(&input, width, height, offset, &prepared, Nnedi3Clamp::StoreLimit);
                let (found_rebuilt, found_output) =
                    run_field_on_device(&input, width, height, offset, &prepared, Nnedi3Clamp::StoreLimit);
                let label = format!("pscrn0 field nsize={nsize} {width}x{height} offset={offset}");
                let case_summary =
                    assert_nnedi3_field_matches(&found_rebuilt, &found_output, &reference, width, &label);
                summary.accumulate(case_summary);
            }

            let merge_ref = reference_nnedi3_fields(&input, width, height, &prepared);
            let found_merged = run_fields_on_device(&input, width, height, &prepared);
            let label = format!("pscrn0 fields nsize={nsize} {width}x{height}");
            let merge_summary = assert_nnedi3_merge_matches(&found_merged, &merge_ref, width, &label);
            summary.accumulate(merge_summary);
        }
    }

    summary.assert_rates("pscrn_zero_without_queue");
}

#[test]
fn fused_field_overwrites_sentinel_output_and_rebuilt() {
    let backend = backend();
    let client = backend.client();
    let mut summary = Nnedi3MatchSummary::default();
    let width = 65u32;
    let height = 18u32;
    let bits = 10u32;
    let samples = (width * height) as usize;
    let nan_plane = vec![f32::NAN; samples];

    for pscrn in [0u32, 1, 2, 4] {
        let arguments = Nnedi3Arguments {
            nsize: if pscrn == 0 { 4 } else { 0 },
            nns: 0,
            qual: if pscrn % 2 == 0 { 2 } else { 1 },
            etype: 0,
            pscrn,
        };
        let prepared = PreparedNnedi3Weights::synthetic(&arguments, bits, 0x1300 + u64::from(pscrn));
        let weights = Nnedi3Weights::upload(client, &prepared).expect("NNEDI3 weights should upload");
        let input = make_overshoot_plane(width, height, bits);

        for offset in 0..=1 {
            for clamp in [Nnedi3Clamp::Peak, Nnedi3Clamp::StoreLimit] {
                let reference = reference_nnedi3_field(&input, width, height, offset, &prepared, clamp);
                let input_buf = upload_f32(client, &input);
                let output_buf = upload_f32(client, &nan_plane);
                let sizes = nnedi3_scratch(width, height, false);
                let rebuilt_buf = upload_f32(client, &vec![f32::NAN; sizes.rebuilt / size_of::<f32>()]);
                let queue_buf = empty(client, sizes.queue);
                let counter_buf = empty(client, sizes.counter);

                let input_plane = plane(&input_buf, width, height);
                let output_plane = plane(&output_buf, width, height);
                let scratch = Nnedi3Scratch {
                    rebuilt: &rebuilt_buf,
                    queue: &queue_buf,
                    counter: &counter_buf,
                };

                nnedi3_field(
                    client,
                    input_plane,
                    output_plane,
                    scratch,
                    offset,
                    &weights,
                    clamp,
                )
                .expect("nnedi3_field should succeed");

                let found_rebuilt = read_f32(client, &rebuilt_buf);
                let found_output = read_f32(client, &output_buf);
                let label = format!("fused_field pscrn={pscrn} offset={offset} clamp={clamp:?}");
                let case_summary =
                    assert_nnedi3_field_matches(&found_rebuilt, &found_output, &reference, width, &label);
                summary.accumulate(case_summary);
            }
        }
    }

    summary.assert_rates("fused_field_sentinel");
}

#[test]
fn fused_fields_overshoot_clamps_without_writing_rebuilt() {
    let backend = backend();
    let client = backend.client();
    let mut summary = Nnedi3MatchSummary::default();
    let width = 65u32;
    let height = 24u32;
    let bits = 10u32;
    let samples = (width * height) as usize;
    let nan_plane = vec![f32::NAN; samples];
    let sentinel = 12345.0f32;

    for pscrn in [0u32, 1, 2, 4] {
        let arguments = Nnedi3Arguments {
            nsize: if pscrn == 0 { 4 } else { 0 },
            nns: 1,
            qual: 2,
            etype: 0,
            pscrn,
        };
        let prepared = PreparedNnedi3Weights::synthetic(&arguments, bits, 0x1400 + u64::from(pscrn));
        let weights = Nnedi3Weights::upload(client, &prepared).expect("NNEDI3 weights should upload");
        let input = make_overshoot_plane(width, height, bits);
        let reference = reference_nnedi3_fields(&input, width, height, &prepared);

        let input_buf = upload_f32(client, &input);
        let output_buf = upload_f32(client, &nan_plane);
        let sizes = nnedi3_scratch(width, height, true);
        let rebuilt_len = sizes.rebuilt / size_of::<f32>();
        let rebuilt_buf = upload_f32(client, &vec![sentinel; rebuilt_len]);
        let queue_buf = empty(client, sizes.queue);
        let counter_buf = empty(client, sizes.counter);

        let input_plane = plane(&input_buf, width, height);
        let output_plane = plane(&output_buf, width, height);
        let scratch = Nnedi3Scratch {
            rebuilt: &rebuilt_buf,
            queue: &queue_buf,
            counter: &counter_buf,
        };

        nnedi3_fields(client, input_plane, output_plane, scratch, &weights)
            .expect("nnedi3_fields should succeed");

        let found_output = read_f32(client, &output_buf);
        let peak = prepared.peak();
        for &sample in &found_output {
            assert!(
                (0.0..=peak).contains(&sample),
                "merged sample {sample} exceeded 0..={peak} for pscrn={pscrn}"
            );
        }

        let untouched_rebuilt = read_f32(client, &rebuilt_buf);
        assert!(
            untouched_rebuilt
                .iter()
                .all(|&value| value.to_bits() == sentinel.to_bits()),
            "nnedi3_fields must not write rebuilt scratch for pscrn={pscrn}"
        );

        let label = format!("fused_fields_overshoot pscrn={pscrn}");
        let case_summary = assert_nnedi3_merge_matches(&found_output, &reference, width, &label);
        summary.accumulate(case_summary);
    }

    summary.assert_rates("fused_fields_overshoot");
}

#[test]
#[should_panic(expected = "distinct")]
fn nnedi3_field_rejects_aliased_input_and_output() {
    let backend = backend();
    let client = backend.client();
    let width = 16u32;
    let height = 8u32;
    let arguments = Nnedi3Arguments {
        nsize: 4,
        nns: 0,
        qual: 1,
        etype: 0,
        pscrn: 2,
    };
    let prepared = PreparedNnedi3Weights::synthetic(&arguments, 8, 0x1500);
    let weights = Nnedi3Weights::upload(client, &prepared).expect("NNEDI3 weights should upload");

    let input = make_test_plane(width, height, 8, 0x1501);
    let shared_buf = upload_f32(client, &input);
    let sizes = nnedi3_scratch(width, height, false);
    let rebuilt_buf = empty(client, sizes.rebuilt);
    let queue_buf = empty(client, sizes.queue);
    let counter_buf = empty(client, sizes.counter);

    let input_plane = plane(&shared_buf, width, height);
    let output_plane = plane(&shared_buf, width, height);
    let scratch = Nnedi3Scratch {
        rebuilt: &rebuilt_buf,
        queue: &queue_buf,
        counter: &counter_buf,
    };

    let _ = nnedi3_field(
        client,
        input_plane,
        output_plane,
        scratch,
        0,
        &weights,
        Nnedi3Clamp::Peak,
    );
}

#[test]
fn prescreen_tile_boundaries_match_reference() {
    let backend = backend();
    let client = backend.client();
    let mut summary = Nnedi3MatchSummary::default();
    let widths = [1u32, 3, 4, 5, 63, 64, 65, 127, 128, 129, 255, 256, 257];
    let heights = [2u32, 4, 6, 8, 10, 14, 18];
    let bits = 10u32;

    for pscrn in [1u32, 2, 3, 4] {
        let arguments = Nnedi3Arguments {
            nsize: 4,
            nns: 0,
            qual: 1,
            etype: 0,
            pscrn,
        };
        let prepared = PreparedNnedi3Weights::synthetic(&arguments, bits, 0x1600 + u64::from(pscrn));
        let weights = Nnedi3Weights::upload(client, &prepared).expect("NNEDI3 weights should upload");

        for (height_index, &height) in heights.iter().enumerate() {
            for (width_index, &width) in widths.iter().enumerate() {
                let seed = 0x1700 + u64::from(pscrn) * 200 + (height_index as u64) * 20 + width_index as u64;
                let input = make_test_plane(width, height, bits, seed);
                let plane_bytes = size_of_val(input.as_slice());
                let input_buf = upload_f32(client, &input);
                let output_buf = empty(client, plane_bytes);

                let field_sizes = nnedi3_scratch(width, height, false);
                let field_rebuilt = empty(client, field_sizes.rebuilt);
                let field_queue = empty(client, field_sizes.queue);
                let field_counter = empty(client, field_sizes.counter);

                for offset in 0..=1 {
                    let clamp = if offset == 0 {
                        Nnedi3Clamp::StoreLimit
                    } else {
                        Nnedi3Clamp::Peak
                    };
                    let reference = reference_nnedi3_field(&input, width, height, offset, &prepared, clamp);
                    let input_plane = plane(&input_buf, width, height);
                    let output_plane = plane(&output_buf, width, height);
                    let scratch = Nnedi3Scratch {
                        rebuilt: &field_rebuilt,
                        queue: &field_queue,
                        counter: &field_counter,
                    };
                    nnedi3_field(
                        client,
                        input_plane,
                        output_plane,
                        scratch,
                        offset,
                        &weights,
                        clamp,
                    )
                    .expect("nnedi3_field should succeed");

                    let found_rebuilt = read_f32(client, &field_rebuilt);
                    let found_output = read_f32(client, &output_buf);
                    let label = format!("tile_field pscrn={pscrn} {width}x{height} offset={offset}");
                    let case_summary =
                        assert_nnedi3_field_matches(&found_rebuilt, &found_output, &reference, width, &label);
                    summary.accumulate(case_summary);
                }

                let fields_sizes = nnedi3_scratch(width, height, true);
                let fields_rebuilt = empty(client, fields_sizes.rebuilt);
                let fields_queue = empty(client, fields_sizes.queue);
                let fields_counter = empty(client, fields_sizes.counter);
                let merge_ref = reference_nnedi3_fields(&input, width, height, &prepared);
                let input_plane = plane(&input_buf, width, height);
                let output_plane = plane(&output_buf, width, height);
                let scratch = Nnedi3Scratch {
                    rebuilt: &fields_rebuilt,
                    queue: &fields_queue,
                    counter: &fields_counter,
                };
                nnedi3_fields(client, input_plane, output_plane, scratch, &weights)
                    .expect("nnedi3_fields should succeed");

                let found_merged = read_f32(client, &output_buf);
                let label = format!("tile_fields pscrn={pscrn} {width}x{height}");
                let merge_summary = assert_nnedi3_merge_matches(&found_merged, &merge_ref, width, &label);
                summary.accumulate(merge_summary);
            }
        }
    }

    summary.assert_rates("prescreen_tile_boundaries");
}

#[test]
fn nnedi3_double_height_matches_scatter_plus_field_across_modes() {
    let backend = backend();
    let client = backend.client();
    let sizes = [(1u32, 1u32), (3, 2), (5, 3), (65, 17), (129, 35)];
    let depths = [8u32, 10, 16];
    let nsizes = [0u32, 3, 4, 6];
    let sentinel = 12345.0f32;

    for (depth_index, &bits) in depths.iter().enumerate() {
        for &nsize in &nsizes {
            for pscrn in 0..=4 {
                let arguments = Nnedi3Arguments {
                    nsize,
                    nns: 0,
                    qual: if pscrn % 2 == 0 { 2 } else { 1 },
                    etype: 0,
                    pscrn,
                };
                let seed_base =
                    0x1800 + (depth_index as u64) * 1000 + u64::from(nsize) * 100 + u64::from(pscrn) * 10;
                let prepared = PreparedNnedi3Weights::synthetic(&arguments, bits, seed_base);
                let weights = Nnedi3Weights::upload(client, &prepared).expect("NNEDI3 weights should upload");

                for (size_index, &(width, height)) in sizes.iter().enumerate() {
                    let doubled_height = height * 2;
                    let input = make_test_plane(width, height, bits, seed_base + size_index as u64 + 1);
                    let input_buf = upload_f32(client, &input);
                    let out_samples = (width * doubled_height) as usize;
                    let out_bytes = out_samples * size_of::<f32>();

                    // Reference path: scatter_even_rows + nnedi3_field(offset = 0, Peak).
                    let scattered_buf = empty(client, out_bytes);
                    let ref_output_buf = empty(client, out_bytes);
                    let field_sizes = nnedi3_scratch(width, doubled_height, false);
                    let field_rebuilt = empty(client, field_sizes.rebuilt);
                    let field_queue = empty(client, field_sizes.queue);
                    let field_counter = empty(client, field_sizes.counter);

                    scatter_even_rows(
                        client,
                        plane(&input_buf, width, height),
                        plane(&scattered_buf, width, doubled_height),
                    )
                    .expect("scatter_even_rows should succeed");
                    let field_scratch = Nnedi3Scratch {
                        rebuilt: &field_rebuilt,
                        queue: &field_queue,
                        counter: &field_counter,
                    };
                    nnedi3_field(
                        client,
                        plane(&scattered_buf, width, doubled_height),
                        plane(&ref_output_buf, width, doubled_height),
                        field_scratch,
                        0,
                        &weights,
                        Nnedi3Clamp::Peak,
                    )
                    .expect("nnedi3_field should succeed");
                    let expected = read_f32(client, &ref_output_buf);

                    // Compact dh path: nnedi3_double_height(input -> output).
                    let dh_output_buf = upload_f32(client, &vec![f32::NAN; out_samples]);
                    let dh_sizes = nnedi3_double_height_scratch(width, height);
                    let dh_rebuilt = upload_f32(client, &vec![sentinel; dh_sizes.rebuilt / size_of::<f32>()]);
                    let dh_queue = empty(client, dh_sizes.queue);
                    let dh_counter = empty(client, dh_sizes.counter);
                    let dh_scratch = Nnedi3Scratch {
                        rebuilt: &dh_rebuilt,
                        queue: &dh_queue,
                        counter: &dh_counter,
                    };
                    nnedi3_double_height(
                        client,
                        plane(&input_buf, width, height),
                        plane(&dh_output_buf, width, doubled_height),
                        dh_scratch,
                        &weights,
                    )
                    .expect("nnedi3_double_height should succeed");

                    let found = read_f32(client, &dh_output_buf);
                    assert_eq!(
                        found.len(),
                        expected.len(),
                        "dh output length mismatch for {width}x{height} bits={bits} nsize={nsize} pscrn={pscrn}"
                    );
                    for (index, (&actual, &want)) in found.iter().zip(&expected).enumerate() {
                        assert_eq!(
                            actual.to_bits(),
                            want.to_bits(),
                            "dh mismatch at index {index} ({}x{}) bits={bits} nsize={nsize} pscrn={pscrn}: got {actual}, want {want}",
                            width,
                            height
                        );
                    }

                    let untouched_rebuilt = read_f32(client, &dh_rebuilt);
                    assert!(
                        untouched_rebuilt
                            .iter()
                            .all(|&value| value.to_bits() == sentinel.to_bits()),
                        "nnedi3_double_height must not write rebuilt scratch for pscrn={pscrn}"
                    );
                }
            }
        }
    }
}

#[test]
#[should_panic(expected = "distinct")]
fn nnedi3_double_height_rejects_aliased_input_and_output() {
    let backend = backend();
    let client = backend.client();
    let width = 8u32;
    let height = 4u32;
    let arguments = Nnedi3Arguments {
        nsize: 4,
        nns: 0,
        qual: 1,
        etype: 0,
        pscrn: 2,
    };
    let prepared = PreparedNnedi3Weights::synthetic(&arguments, 8, 0x1900);
    let weights = Nnedi3Weights::upload(client, &prepared).expect("NNEDI3 weights should upload");

    let shared_buf = empty(client, (width * height * 2) as usize * size_of::<f32>());
    let dh_sizes = nnedi3_double_height_scratch(width, height);
    let rebuilt_buf = empty(client, dh_sizes.rebuilt);
    let queue_buf = empty(client, dh_sizes.queue);
    let counter_buf = empty(client, dh_sizes.counter);

    let input_plane = plane(&shared_buf, width, height);
    let output_plane = plane(&shared_buf, width, height * 2);
    let scratch = Nnedi3Scratch {
        rebuilt: &rebuilt_buf,
        queue: &queue_buf,
        counter: &counter_buf,
    };

    let _ = nnedi3_double_height(client, input_plane, output_plane, scratch, &weights);
}
