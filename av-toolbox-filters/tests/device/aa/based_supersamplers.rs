use av_toolbox_cubek::DevicePlane;
use av_toolbox_cubek::aa::{NNEDI3_PACK, NNEDI3_WEIGHTS_FILE, Nnedi3Arguments, PreparedNnedi3Weights};
use av_toolbox_cubek::testing::{
    BasedFinish,
    BasedParameters,
    CloseDecisionTally,
    Direction,
    Eedi3Parameters,
    HalvingGrid,
    assert_plane_within,
    assert_same_plane,
    peak_of,
    reference_based_finish,
    reference_based_mask,
    reference_eedi3_supersample,
    reference_nnedi3_supersample,
};
use av_toolbox_filters::testing::{BasedPlanes, EdgePlanes, based_stages};
use av_toolbox_gpu::{BuildContext, BuildTask, GpuBuffer, SampleFormat};
use av_toolbox_models::Store;
use serde_json::json;

use super::{grey, largest_vertical_step, noisy_diagonals, one_sample_diagonal, yuv420};
use crate::support::{backend, code_bits, encoded, run_into_codes, ten_bit, widened};

const STAGE: &str = "aa/based";

const FIXTURE_WIDTH: u32 = 192;

const FENCE: &[u8] = include_bytes!("fixtures/based_fence.luma");

const CODE_TOLERANCE: f32 = 1e-4;

const SUPERSAMPLE_TOUCHED_BOUND: (usize, usize) = (5, 100);

fn code_tolerance(bits: u32) -> f32 {
    let scale = (1u32 << (bits - 8)) as f32;

    CODE_TOLERANCE * scale
}

fn fixture_crop(width: u32, height: u32, bits: u32) -> Vec<u16> {
    let peak = f64::from((1u32 << bits) - 1);
    let (pairs, _) = FENCE.as_chunks::<2>();
    let mut block = Vec::with_capacity((width * height) as usize);

    for row in 0..height {
        let row_start = (row * FIXTURE_WIDTH) as usize;
        for column in 0..width {
            let ten_bit = u16::from_le_bytes(pairs[row_start + column as usize]);
            let scaled = f64::from(ten_bit) * peak / 1023.0;
            let rounded = (scaled + 0.5).floor();
            block.push(rounded as u16);
        }
    }

    block
}

struct DeviceStages {
    mask: Vec<f32>,
    supersampled: Vec<f32>,
    antialiased: Vec<f32>,
    merged: Vec<f32>,
}

struct ChainRun {
    luma: Vec<f32>,
    width: u32,
    height: u32,
    bits: u32,
    edge_mask: bool,
    args: serde_json::Value,
}

fn plane(buffer: &GpuBuffer, width: u32, height: u32) -> DevicePlane<'_> {
    DevicePlane::whole(buffer, width, height)
}

fn read_f32(build: &BuildContext, buffer: &GpuBuffer) -> Vec<f32> {
    build
        .client()
        .read::<f32>(buffer)
        .expect("the device should hand back the plane")
}

impl BuildTask for ChainRun {
    type Output = DeviceStages;

    fn run(self, build: &BuildContext) -> Self::Output {
        let client = build.client();
        let width = self.width;
        let height = self.height;
        let bytes = (width * height) as u64 * size_of::<f32>() as u64;
        let doubled_bytes = 4 * bytes;

        let luma_bytes: &[u8] = bytemuck::cast_slice(&self.luma);
        let luma = client.upload(luma_bytes).expect("luma should upload");
        let supersampled = client.alloc(doubled_bytes).expect("supersampled should allocate");
        let antialiased = client.alloc(doubled_bytes).expect("antialiased should allocate");
        let merged = client.alloc(bytes).expect("merged should allocate");
        let mask = client.alloc(bytes).expect("mask should allocate");
        let mclip = client.alloc(doubled_bytes).expect("mclip should allocate");

        let edges = self.edge_mask.then(|| EdgePlanes {
            mask: plane(&mask, width, height),
            mclip: plane(&mclip, 2 * width, 2 * height),
            bound: false,
        });
        let planes = BasedPlanes {
            luma: plane(&luma, width, height),
            supersampled: plane(&supersampled, 2 * width, 2 * height),
            antialiased: plane(&antialiased, 2 * width, 2 * height),
            merged: plane(&merged, width, height),
            edges,
        };

        based_stages(build, self.args, self.bits, planes).expect("the chain runs");

        let mask_values = if self.edge_mask {
            read_f32(build, &mask)
        } else {
            Vec::new()
        };
        let supersampled_values = read_f32(build, &supersampled);
        let antialiased_values = read_f32(build, &antialiased);
        let merged_values = read_f32(build, &merged);

        DeviceStages {
            mask: mask_values,
            supersampled: supersampled_values,
            antialiased: antialiased_values,
            merged: merged_values,
        }
    }
}

fn run_eedi3_chain(
    luma: &[u16],
    width: u32,
    height: u32,
    bits: u32,
    args: serde_json::Value,
    edge_mask: bool,
) -> DeviceStages {
    let task = ChainRun {
        luma: widened(luma),
        width,
        height,
        bits,
        edge_mask,
        args,
    };

    backend().build(task)
}

fn assert_eedi3_supersample_matches(luma: &[u16], width: u32, height: u32, bits: u32, label: &str) {
    let args = json!({
        "supersampler": { "kind": "eedi3" },
    });
    let found = run_eedi3_chain(luma, width, height, bits, args, true);
    let luma_f32 = widened(luma);
    let ss_params = Eedi3Parameters {
        bits,
        ..Eedi3Parameters::default()
    };
    let expected_ss = reference_eedi3_supersample(&luma_f32, width, height, &ss_params);

    let mut tally = CloseDecisionTally::new();
    let ss_label = format!("{label} supersampled");
    tally.compare(
        &ss_label,
        &found.supersampled,
        &expected_ss.output,
        &expected_ss.touched,
        2 * width,
    );
    tally.assert_touched_within(&ss_label, SUPERSAMPLE_TOUCHED_BOUND);

    let parameters = BasedParameters {
        bits,
        direction: Direction::Both,
        halving: HalvingGrid::FieldDoubled,
        ..BasedParameters::default()
    };
    let peak = peak_of(bits);
    let tolerance = code_tolerance(bits);
    let expected_mask = reference_based_mask(&luma_f32, width, height, &parameters);
    let mask_label = format!("{label} mask");
    assert_plane_within(&found.mask, &expected_mask, tolerance, width, &mask_label);

    let finish = BasedFinish {
        luma: &luma_f32,
        supersampled: &found.supersampled,
        antialiased: &found.antialiased,
        mask: Some((&found.mask, peak)),
    };
    let expected_merged = reference_based_finish(&finish, width, height, &parameters);
    let merged_label = format!("{label} merged");
    assert_plane_within(&found.merged, &expected_merged, tolerance, width, &merged_label);
}

#[test]
fn eedi3_supersample_stage_matches_cpu_reference() {
    let synthetic_even = noisy_diagonals(64, 48, 2, 40, 200, 12);
    assert_eedi3_supersample_matches(&synthetic_even, 64, 48, 8, "synthetic 64x48 8-bit");

    let synthetic_odd = noisy_diagonals(45, 37, 2, 160, 800, 40);
    assert_eedi3_supersample_matches(&synthetic_odd, 45, 37, 10, "synthetic 45x37 10-bit");

    let fence_8 = fixture_crop(64, 48, 8);
    assert_eedi3_supersample_matches(&fence_8, 64, 48, 8, "fence 64x48 8-bit");

    let fence_10 = fixture_crop(45, 37, 10);
    assert_eedi3_supersample_matches(&fence_10, 45, 37, 10, "fence 45x37 10-bit");
}

fn run_unmasked_eedi3_based(luma: &[u16], width: u32, height: u32) -> Vec<f32> {
    let format = grey(width, height, SampleFormat::U8);
    let planes = encoded(&format, &[luma.to_vec()]);
    let args = json!({
        "supersampler": { "kind": "eedi3" },
        "pscale": 1.0,
        "postfilter": false,
        "edge_mask": false,
    });
    let mut output = run_into_codes(STAGE, format, args, &planes, 8);

    output.remove(0)
}

#[test]
fn eedi3_supersample_keeps_horizontal_and_vertical_step_edges_centered() {
    let width = 64u32;
    let height = 48u32;
    let mid_x = width / 2;
    let mid_y = height / 2;

    let vertical_step: Vec<u16> = (0..width * height)
        .map(|index| if index % width >= mid_x { 200 } else { 40 })
        .collect();
    let out_vertical = run_unmasked_eedi3_based(&vertical_step, width, height);
    let mid_row = (mid_y * width) as usize;
    let left_of_edge = out_vertical[mid_row + mid_x as usize - 1];
    let right_of_edge = out_vertical[mid_row + mid_x as usize];
    assert!(
        (left_of_edge + right_of_edge - 240.0).abs() < 1e-3,
        "vertical step edge shifted: left={left_of_edge}, right={right_of_edge}"
    );
    for offset in 1..6usize {
        let left = out_vertical[mid_row + mid_x as usize - offset];
        let right = out_vertical[mid_row + mid_x as usize + offset - 1];
        assert!(
            (left + right - 240.0).abs() < 1e-3,
            "vertical step edge asymmetric at offset {offset}: left={left}, right={right}"
        );
    }

    let horizontal_step: Vec<u16> = (0..width * height)
        .map(|index| if index / width >= mid_y { 200 } else { 40 })
        .collect();
    let out_horizontal = run_unmasked_eedi3_based(&horizontal_step, width, height);
    for offset in 1..6usize {
        let above = out_horizontal[(mid_y as usize - offset) * width as usize + mid_x as usize];
        let below = out_horizontal[(mid_y as usize + offset - 1) * width as usize + mid_x as usize];
        assert!(
            (above + below - 240.0).abs() < 1e-3,
            "horizontal step edge asymmetric at offset {offset}: above={above}, below={below}"
        );
    }

    let vertical_line: Vec<u16> = (0..width * height)
        .map(|index| if index % width == mid_x { 200 } else { 40 })
        .collect();
    let out_line = run_unmasked_eedi3_based(&vertical_line, width, height);
    let mut weight_sum = 0.0f64;
    let mut weighted_position = 0.0f64;
    for column in (mid_x - 8)..=(mid_x + 8) {
        let excess = f64::from(out_line[mid_row + column as usize] - 40.0);
        weight_sum += excess;
        weighted_position += f64::from(column) * excess;
    }
    let center = weighted_position / weight_sum;
    assert!(
        (center - f64::from(mid_x)).abs() < 1e-3,
        "vertical line center drifted: expected {mid_x}, got {center}"
    );

    let horizontal_line: Vec<u16> = (0..width * height)
        .map(|index| if index / width == mid_y { 200 } else { 40 })
        .collect();
    let out_hline = run_unmasked_eedi3_based(&horizontal_line, width, height);
    let mut row_weight_sum = 0.0f64;
    let mut row_weighted_position = 0.0f64;
    for row in (mid_y - 8)..=(mid_y + 8) {
        let excess = f64::from(out_hline[(row * width + mid_x) as usize] - 40.0);
        row_weight_sum += excess;
        row_weighted_position += f64::from(row) * excess;
    }
    let row_center = row_weighted_position / row_weight_sum;
    assert!(
        (row_center - f64::from(mid_y)).abs() < 1e-3,
        "horizontal line center drifted: expected {mid_y}, got {row_center}"
    );
}

#[test]
fn eedi3_supersampler_zastin_style_end_to_end_on_8_bit_and_10_bit() {
    let width = 64u32;
    let height = 48u32;
    let args = json!({
        "mask_thr": 30,
        "pscale": 1.0,
        "postfilter": false,
        "supersampler": { "kind": "eedi3" },
        "eedi3": { "alpha": 0.2 },
    });

    for sample in [SampleFormat::U8, ten_bit()] {
        let bits = code_bits(sample);
        let shift = bits - 8;
        let luma_8 = one_sample_diagonal(width, height);
        let luma: Vec<u16> = luma_8.iter().map(|value| value << shift).collect();
        let chroma_len = ((width / 2) * (height / 2)) as usize;
        let u_plane = vec![100u16 << shift; chroma_len];
        let v_plane = vec![150u16 << shift; chroma_len];

        let format = yuv420(width, height, sample);
        let planes = encoded(&format, &[luma.clone(), u_plane.clone(), v_plane.clone()]);
        let output = run_into_codes(STAGE, format, args.clone(), &planes, bits);

        let expected_u = widened(&u_plane);
        let expected_v = widened(&v_plane);
        assert_same_plane(&output[1], &expected_u, width / 2, "chroma U unchanged");
        assert_same_plane(&output[2], &expected_v, width / 2, "chroma V unchanged");

        let input_step = largest_vertical_step(&luma, width);
        let rounded_luma: Vec<u16> = output[0].iter().map(|value| value.round() as u16).collect();
        let output_step = largest_vertical_step(&rounded_luma, width);
        assert!(
            output_step < input_step,
            "{bits}-bit diagonal step did not soften: input={input_step}, output={output_step}"
        );

        let stages = run_eedi3_chain(&luma, width, height, bits, args.clone(), true);
        let label = format!("{bits}-bit zastin-style end-to-end");
        assert_plane_within(&output[0], &stages.merged, code_tolerance(bits), width, &label);
    }
}

#[test]
fn explicit_artcnn_supersampler_matches_top_level_artcnn() {
    let width = 64u32;
    let height = 48u32;
    let format = grey(width, height, SampleFormat::U8);
    let luma = fixture_crop(width, height, 8);
    let planes = encoded(&format, &[luma]);

    let top_level_args = json!({
        "model": "r8f64",
        "precision": "f32",
    });
    let explicit_args = json!({
        "supersampler": {
            "kind": "artcnn",
            "model": "r8f64",
            "precision": "f32",
        },
    });

    let top_level = run_into_codes(STAGE, format, top_level_args, &planes, 8);
    let explicit = run_into_codes(STAGE, format, explicit_args, &planes, 8);

    assert_same_plane(
        &explicit[0],
        &top_level[0],
        width,
        "explicit artcnn supersampler matches top-level artcnn",
    );
}

fn installed_nnedi3_weights() -> Option<Vec<u8>> {
    let store = Store::from_environment();
    let found = store.find(NNEDI3_PACK, NNEDI3_WEIGHTS_FILE);

    match found {
        Ok(located) => {
            let bytes = located.read().expect("the NNEDI3 weights read");
            Some(bytes.into_owned())
        },
        Err(missing) => {
            println!(
                "{NNEDI3_WEIGHTS_FILE} is not installed, so the NNEDI3 based test is not run: {missing}"
            );
            None
        },
    }
}

fn assert_nnedi3_supersample_matches(
    weight_bytes: &[u8],
    luma: &[u16],
    width: u32,
    height: u32,
    bits: u32,
    label: &str,
) {
    let args = json!({
        "supersampler": { "kind": "nnedi3" },
    });
    let found = run_eedi3_chain(luma, width, height, bits, args, true);
    let luma_f32 = widened(luma);
    let nnedi3_args = Nnedi3Arguments::default();
    let prepared = PreparedNnedi3Weights::parse_and_prepare(weight_bytes, &nnedi3_args, bits)
        .expect("weights should parse");
    let expected_ss = reference_nnedi3_supersample(&luma_f32, width, height, &prepared);

    let differing = found
        .supersampled
        .iter()
        .zip(&expected_ss)
        .filter(|(device, reference)| device != reference)
        .count();
    let total = expected_ss.len();
    assert!(
        differing * 1000 <= total,
        "{label} supersampled: {differing} of {total} samples differed (> 0.1%)"
    );

    let parameters = BasedParameters {
        bits,
        direction: Direction::Both,
        halving: HalvingGrid::FieldDoubled,
        ..BasedParameters::default()
    };
    let peak = peak_of(bits);
    let tolerance = code_tolerance(bits);
    let expected_mask = reference_based_mask(&luma_f32, width, height, &parameters);
    let mask_label = format!("{label} mask");
    assert_plane_within(&found.mask, &expected_mask, tolerance, width, &mask_label);

    let finish = BasedFinish {
        luma: &luma_f32,
        supersampled: &found.supersampled,
        antialiased: &found.antialiased,
        mask: Some((&found.mask, peak)),
    };
    let expected_merged = reference_based_finish(&finish, width, height, &parameters);
    let merged_label = format!("{label} merged");
    assert_plane_within(&found.merged, &expected_merged, tolerance, width, &merged_label);
}

#[test]
fn nnedi3_supersample_stage_matches_cpu_reference() {
    let Some(weight_bytes) = installed_nnedi3_weights() else {
        return;
    };

    let synthetic_even = noisy_diagonals(64, 48, 2, 40, 200, 12);
    assert_nnedi3_supersample_matches(&weight_bytes, &synthetic_even, 64, 48, 8, "synthetic 64x48 8-bit");

    let synthetic_odd = noisy_diagonals(45, 37, 2, 160, 800, 40);
    assert_nnedi3_supersample_matches(
        &weight_bytes,
        &synthetic_odd,
        45,
        37,
        10,
        "synthetic 45x37 10-bit",
    );

    let fence_8 = fixture_crop(64, 48, 8);
    assert_nnedi3_supersample_matches(&weight_bytes, &fence_8, 64, 48, 8, "fence 64x48 8-bit");

    let fence_10 = fixture_crop(45, 37, 10);
    assert_nnedi3_supersample_matches(&weight_bytes, &fence_10, 45, 37, 10, "fence 45x37 10-bit");
}

fn run_unmasked_nnedi3_based(luma: &[u16], width: u32, height: u32) -> Vec<f32> {
    let format = grey(width, height, SampleFormat::U8);
    let planes = encoded(&format, &[luma.to_vec()]);
    let args = json!({
        "supersampler": { "kind": "nnedi3" },
        "pscale": 1.0,
        "postfilter": false,
        "edge_mask": false,
    });
    let mut output = run_into_codes(STAGE, format, args, &planes, 8);

    output.remove(0)
}

#[test]
fn nnedi3_supersample_keeps_horizontal_and_vertical_step_edges_centered() {
    let Some(_weight_bytes) = installed_nnedi3_weights() else {
        return;
    };

    let width = 64u32;
    let height = 48u32;
    let mid_x = width / 2;
    let mid_y = height / 2;
    let mid_row = (mid_y * width) as usize;

    let vertical_step: Vec<u16> = (0..width * height)
        .map(|index| if index % width >= mid_x { 200 } else { 40 })
        .collect();
    let out_vertical = run_unmasked_nnedi3_based(&vertical_step, width, height);
    let left_of_edge = f64::from(out_vertical[mid_row + mid_x as usize - 1]);
    let right_of_edge = f64::from(out_vertical[mid_row + mid_x as usize]);
    let v_cross = f64::from(mid_x - 1) + (120.0 - left_of_edge) / (right_of_edge - left_of_edge);
    let expected_v_cross = f64::from(mid_x) - 0.5;
    assert!(
        (v_cross - expected_v_cross).abs() < 0.02,
        "vertical step edge shifted: expected {expected_v_cross}, got {v_cross} (left={left_of_edge}, right={right_of_edge})"
    );

    let horizontal_step: Vec<u16> = (0..width * height)
        .map(|index| if index / width >= mid_y { 200 } else { 40 })
        .collect();
    let out_horizontal = run_unmasked_nnedi3_based(&horizontal_step, width, height);
    let above_edge = f64::from(out_horizontal[(mid_y as usize - 1) * width as usize + mid_x as usize]);
    let below_edge = f64::from(out_horizontal[mid_y as usize * width as usize + mid_x as usize]);
    let h_cross = f64::from(mid_y - 1) + (120.0 - above_edge) / (below_edge - above_edge);
    let expected_h_cross = f64::from(mid_y) - 0.5;
    assert!(
        (h_cross - expected_h_cross).abs() < 0.02,
        "horizontal step edge shifted: expected {expected_h_cross}, got {h_cross} (above={above_edge}, below={below_edge})"
    );

    let vertical_line: Vec<u16> = (0..width * height)
        .map(|index| if index % width == mid_x { 200 } else { 40 })
        .collect();
    let out_line = run_unmasked_nnedi3_based(&vertical_line, width, height);
    let mut weight_sum = 0.0f64;
    let mut weighted_position = 0.0f64;
    for column in (mid_x - 8)..=(mid_x + 8) {
        let excess = f64::from(out_line[mid_row + column as usize] - 40.0);
        weight_sum += excess;
        weighted_position += f64::from(column) * excess;
    }
    let center = weighted_position / weight_sum;
    assert!(
        (center - f64::from(mid_x)).abs() < 0.02,
        "vertical line center drifted: expected {mid_x}, got {center}"
    );

    let horizontal_line: Vec<u16> = (0..width * height)
        .map(|index| if index / width == mid_y { 200 } else { 40 })
        .collect();
    let out_hline = run_unmasked_nnedi3_based(&horizontal_line, width, height);
    let mut row_weight_sum = 0.0f64;
    let mut row_weighted_position = 0.0f64;
    for row in (mid_y - 8)..=(mid_y + 8) {
        let excess = f64::from(out_hline[(row * width + mid_x) as usize] - 40.0);
        row_weight_sum += excess;
        row_weighted_position += f64::from(row) * excess;
    }
    let row_center = row_weighted_position / row_weight_sum;
    assert!(
        (row_center - f64::from(mid_y)).abs() < 0.02,
        "horizontal line center drifted: expected {mid_y}, got {row_center}"
    );
}

#[test]
fn nnedi3_zastin_aa_end_to_end_on_8_bit_and_10_bit() {
    let Some(_weight_bytes) = installed_nnedi3_weights() else {
        return;
    };

    let width = 64u32;
    let height = 48u32;
    let args = json!({
        "mask_thr": 30,
        "pscale": 1.0,
        "postfilter": false,
        "supersampler": { "kind": "nnedi3" },
        "eedi3": { "alpha": 0.2 },
    });

    for sample in [SampleFormat::U8, ten_bit()] {
        let bits = code_bits(sample);
        let shift = bits - 8;
        let luma_8 = one_sample_diagonal(width, height);
        let luma: Vec<u16> = luma_8.iter().map(|value| value << shift).collect();
        let chroma_len = ((width / 2) * (height / 2)) as usize;
        let u_plane = vec![100u16 << shift; chroma_len];
        let v_plane = vec![150u16 << shift; chroma_len];

        let format = yuv420(width, height, sample);
        let planes = encoded(&format, &[luma.clone(), u_plane.clone(), v_plane.clone()]);
        let output = run_into_codes(STAGE, format, args.clone(), &planes, bits);

        let expected_u = widened(&u_plane);
        let expected_v = widened(&v_plane);
        assert_same_plane(&output[1], &expected_u, width / 2, "chroma U unchanged");
        assert_same_plane(&output[2], &expected_v, width / 2, "chroma V unchanged");

        let input_step = largest_vertical_step(&luma, width);
        let rounded_luma: Vec<u16> = output[0].iter().map(|value| value.round() as u16).collect();
        let output_step = largest_vertical_step(&rounded_luma, width);
        assert!(
            output_step < input_step,
            "{bits}-bit diagonal step did not soften: input={input_step}, output={output_step}"
        );

        let stages = run_eedi3_chain(&luma, width, height, bits, args.clone(), true);
        let luma_f32 = widened(&luma);
        let parameters = BasedParameters {
            bits,
            mask_thr: 30,
            pscale: 1.0,
            postfilter: false,
            direction: Direction::Both,
            halving: HalvingGrid::FieldDoubled,
            ..BasedParameters::default()
        };
        let finish = BasedFinish {
            luma: &luma_f32,
            supersampled: &stages.supersampled,
            antialiased: &stages.antialiased,
            mask: Some((&stages.mask, peak_of(bits))),
        };
        let expected_merged = reference_based_finish(&finish, width, height, &parameters);
        let tolerance = code_tolerance(bits);
        let stage_label = format!("{bits}-bit zastin-aa stage vs filter");
        let ref_label = format!("{bits}-bit zastin-aa vs reference finish");
        assert_plane_within(&output[0], &stages.merged, tolerance, width, &stage_label);
        assert_plane_within(&output[0], &expected_merged, tolerance, width, &ref_label);
    }
}
