use av_toolbox_cubek::DevicePlane;
use av_toolbox_cubek::deblock::h264::{
    DeblockPlanes,
    LayoutPlane,
    Thresholds,
    deblock,
    padded_frame,
    thresholds,
    upload_layout,
};
use av_toolbox_cubek::matrix::MatrixSamples;
use av_toolbox_cubek::testing::{
    H264_FIXTURES,
    H264Plane,
    assert_h264_plane,
    blocky_plane,
    decode_samples,
    encode_samples,
    reference_h264,
};
use av_toolbox_gpu::GpuBuffer;

use crate::support::{backend, empty, plane, read_u8, upload_u8};

/// The planes of one frame as code values, with each plane's size and padded size.
struct TestFrame {
    values: Vec<Vec<f64>>,
    sizes: Vec<(u32, u32)>,
    padded: Vec<(u32, u32)>,
    samples: MatrixSamples,
}

impl TestFrame {
    /// A blocky `width` by `height` frame, with chroma planes `chroma_shift` down from luma when given, each
    /// plane padded to its share of the padded frame.
    fn blocky(width: u32, height: u32, chroma_shift: Option<(u32, u32)>, samples: MatrixSamples) -> Self {
        let (padded_width, padded_height) = padded_frame(width, height);
        let mut sizes = vec![(width, height)];
        let mut padded = vec![(padded_width, padded_height)];

        if let Some((shift_x, shift_y)) = chroma_shift {
            let chroma = (width.div_ceil(1 << shift_x), height.div_ceil(1 << shift_y));
            let padded_chroma = (padded_width >> shift_x, padded_height >> shift_y);
            sizes.extend([chroma, chroma]);
            padded.extend([padded_chroma, padded_chroma]);
        }

        let values = sizes
            .iter()
            .zip(0u32..)
            .map(|((plane_width, plane_height), seed)| {
                blocky_plane(*plane_width, *plane_height, samples, seed)
            })
            .collect();

        Self {
            values,
            sizes,
            padded,
            samples,
        }
    }

    /// This frame's plane `index` on its own.
    fn only(&self, index: usize) -> Self {
        Self {
            values: vec![self.values[index].clone()],
            sizes: vec![self.sizes[index]],
            padded: vec![self.padded[index]],
            samples: self.samples,
        }
    }

    /// Every plane deblocked on the CPU.
    fn reference(&self, frame_thresholds: Thresholds) -> Vec<Vec<f64>> {
        let planes = self.values.iter().zip(&self.sizes).zip(&self.padded);

        planes
            .map(|((values, (width, height)), (padded_width, padded_height))| {
                let plane = H264Plane {
                    values,
                    width: *width,
                    height: *height,
                    padded_width: *padded_width,
                    padded_height: *padded_height,
                };

                reference_h264(plane, self.samples, &frame_thresholds)
            })
            .collect()
    }
}

/// Planes deblocked in one call on the device, given and returned as little-endian sample bytes.
struct Deblock {
    planes: Vec<Vec<u8>>,
    sizes: Vec<(u32, u32)>,
    padded: Vec<(u32, u32)>,
    samples: MatrixSamples,
    /// What each plane, in order, is filtered against.
    thresholds: Vec<Thresholds>,
    /// The scratch's size in bytes, or the layout's own when `None`.
    scratch_bytes: Option<usize>,
}

fn device_planes<'a>(buffers: &'a [GpuBuffer], sizes: &[(u32, u32)]) -> Vec<DevicePlane<'a>> {
    buffers
        .iter()
        .zip(sizes)
        .map(|(buffer, (width, height))| plane(buffer, *width, *height))
        .collect()
}

/// One layout plane for each padded size, each with its own thresholds.
fn layout_planes(padded: &[(u32, u32)], thresholds: &[Thresholds]) -> Vec<LayoutPlane> {
    padded
        .iter()
        .zip(thresholds)
        .map(|((width, height), plane_thresholds)| LayoutPlane {
            width: *width,
            height: *height,
            thresholds: *plane_thresholds,
        })
        .collect()
}

impl Deblock {
    fn run(self) -> Vec<Vec<u8>> {
        let backend = backend();
        let client = backend.client();
        let layout_planes = layout_planes(&self.padded, &self.thresholds);
        let layout = upload_layout(client, &layout_planes).expect("layout upload should succeed");
        let layout_bytes = layout.bytes();
        let scratch_bytes = self.scratch_bytes.unwrap_or(layout_bytes);
        let scratch = empty(client, scratch_bytes);

        let inputs: Vec<GpuBuffer> = self.planes.iter().map(|bytes| upload_u8(client, bytes)).collect();
        let outputs: Vec<GpuBuffer> = self
            .planes
            .iter()
            .map(|bytes| empty(client, bytes.len()))
            .collect();
        let input_planes = device_planes(&inputs, &self.sizes);
        let output_planes = device_planes(&outputs, &self.sizes);
        let planes = DeblockPlanes {
            inputs: &input_planes,
            outputs: &output_planes,
        };

        deblock(client, planes, &scratch, &layout, self.samples).expect("deblock should succeed");

        outputs
            .iter()
            .zip(&self.planes)
            .map(|(buffer, expected_bytes)| read_u8(client, buffer, expected_bytes.len()))
            .collect()
    }
}

fn task(frame: &TestFrame, frame_thresholds: Thresholds) -> Deblock {
    let planes = frame
        .values
        .iter()
        .map(|values| encode_samples(values, frame.samples))
        .collect();

    Deblock {
        planes,
        sizes: frame.sizes.clone(),
        padded: frame.padded.clone(),
        samples: frame.samples,
        thresholds: vec![frame_thresholds; frame.values.len()],
        scratch_bytes: None,
    }
}

/// `frame` deblocked on the device, as code values.
fn deblocked(frame: &TestFrame, frame_thresholds: Thresholds) -> Vec<Vec<f64>> {
    let run = task(frame, frame_thresholds);
    let written = run.run();

    written
        .iter()
        .map(|bytes| decode_samples(bytes, frame.samples))
        .collect()
}

#[test]
fn the_kernel_matches_every_plugin_fixture() {
    let mut largest = 0.0f32;

    for fixture in H264_FIXTURES {
        let case = fixture.case();
        let frame = TestFrame {
            values: fixture.input_planes(),
            sizes: case.plane_sizes(),
            padded: case.padded_sizes(),
            samples: case.samples,
        };
        let expected = fixture.output_planes();

        let found = deblocked(&frame, case.thresholds());

        for (index, found_plane) in found.iter().enumerate() {
            let (width, _) = frame.sizes[index];
            let label = format!("{} plane {index}", fixture.name);
            let difference = assert_h264_plane(found_plane, &expected[index], width, case.samples, &label);
            largest = largest.max(difference);
        }
    }

    println!("the largest float difference of the device from the plugin is {largest:e}");
}

#[test]
fn a_1080p_plane_matches_the_reference_exactly() {
    for samples in [
        MatrixSamples::U8,
        MatrixSamples::U16 { bits: 16 },
        MatrixSamples::F32,
    ] {
        let frame = TestFrame::blocky(1920, 1080, None, samples);
        let frame_thresholds = thresholds(51, 0, 0, samples);
        let expected = frame.reference(frame_thresholds);

        let found = deblocked(&frame, frame_thresholds);

        let label = format!("1080p {samples:?}");
        assert_h264_plane(&found[0], &expected[0], 1920, samples, &label);
        assert_ne!(found[0], frame.values[0], "{label} came back unchanged");
    }
}

#[test]
fn luma_and_two_420_chroma_planes_in_one_launch_match_each_plane_alone() {
    let frame = TestFrame::blocky(70, 46, Some((1, 1)), MatrixSamples::U8);
    let frame_thresholds = thresholds(51, 0, 0, MatrixSamples::U8);

    let together = deblocked(&frame, frame_thresholds);

    for (index, together_plane) in together.iter().enumerate() {
        let single = frame.only(index);
        let alone = deblocked(&single, frame_thresholds);

        assert_eq!(*together_plane, alone[0], "plane {index}");
    }

    let expected = frame.reference(frame_thresholds);
    assert_eq!(together, expected);
    assert_ne!(together, frame.values);
}

#[test]
fn a_ten_bit_420_frame_matches_the_reference() {
    let samples = MatrixSamples::U16 { bits: 10 };
    let frame = TestFrame::blocky(136, 72, Some((1, 1)), samples);
    let frame_thresholds = thresholds(40, 0, 0, samples);
    let expected = frame.reference(frame_thresholds);

    let found = deblocked(&frame, frame_thresholds);

    assert_eq!(found, expected, "136x72 10-bit 4:2:0");
}

#[test]
fn steps_wider_than_a_cube_match_the_reference_at_256_units() {
    let frame = TestFrame::blocky(1024, 1024, None, MatrixSamples::U8);
    let frame_thresholds = thresholds(51, 0, 0, MatrixSamples::U8);
    let expected = frame.reference(frame_thresholds);

    let found = deblocked(&frame, frame_thresholds);

    assert_h264_plane(
        &found[0],
        &expected[0],
        1024,
        MatrixSamples::U8,
        "1024x1024 at 256 units",
    );
    assert_ne!(
        found[0], frame.values[0],
        "1024x1024 at 256 units came back unchanged"
    );
}

#[test]
#[should_panic(expected = "the deblocking scratch holds 4 bytes, expected 1024")]
fn a_scratch_too_small_for_the_layout_is_refused() {
    let frame = TestFrame::blocky(16, 16, None, MatrixSamples::U8);
    let frame_thresholds = thresholds(25, 0, 0, MatrixSamples::U8);
    let mut run = task(&frame, frame_thresholds);
    run.scratch_bytes = Some(4);

    run.run();
}

#[test]
#[should_panic(expected = "thresholds peak at 255 but U16 { bits: 10 } samples peak at 1023")]
fn thresholds_made_for_other_samples_are_refused() {
    let samples = MatrixSamples::U16 { bits: 10 };
    let frame = TestFrame::blocky(16, 16, None, samples);
    let eight_bit_thresholds = thresholds(25, 0, 0, MatrixSamples::U8);
    let run = task(&frame, eight_bit_thresholds);

    run.run();
}

#[test]
#[should_panic(expected = "thresholds peak at 255 but U16 { bits: 10 } samples peak at 1023")]
fn a_later_region_with_thresholds_made_for_other_samples_is_refused() {
    let samples = MatrixSamples::U16 { bits: 10 };
    let single = TestFrame::blocky(16, 16, None, samples);
    let matching = thresholds(25, 0, 0, samples);
    let eight_bit_thresholds = thresholds(25, 0, 0, MatrixSamples::U8);
    let twice = TestFrame {
        values: vec![single.values[0].clone(); 2],
        sizes: vec![single.sizes[0]; 2],
        padded: vec![single.padded[0]; 2],
        samples,
    };
    let mut run = task(&twice, matching);
    run.thresholds = vec![matching, eight_bit_thresholds];

    run.run();
}

#[test]
fn two_regions_of_one_plane_take_their_own_thresholds() {
    let samples = MatrixSamples::U8;
    let single = TestFrame::blocky(70, 46, None, samples);
    let gentle = thresholds(24, 1, 2, samples);
    let strong = thresholds(40, 1, 2, samples);
    let twice = TestFrame {
        values: vec![single.values[0].clone(); 2],
        sizes: vec![single.sizes[0]; 2],
        padded: vec![single.padded[0]; 2],
        samples,
    };
    let mut run = task(&twice, gentle);
    run.thresholds = vec![gentle, strong];

    let written = run.run();

    let together: Vec<Vec<f64>> = written
        .iter()
        .map(|bytes| decode_samples(bytes, samples))
        .collect();
    let gentle_alone = deblocked(&single, gentle);
    let strong_alone = deblocked(&single, strong);
    let gentle_expected = single.reference(gentle);
    let strong_expected = single.reference(strong);

    assert_eq!(
        together[0], gentle_alone[0],
        "the gentle region against its own launch"
    );
    assert_eq!(
        together[1], strong_alone[0],
        "the strong region against its own launch"
    );
    assert_eq!(
        together[0], gentle_expected[0],
        "the gentle region against the CPU"
    );
    assert_eq!(
        together[1], strong_expected[0],
        "the strong region against the CPU"
    );
    assert_ne!(together[0], together[1], "both thresholds deblocked alike");
}

#[test]
fn multi_supertile_seams_match_the_reference_across_sample_kinds() {
    for samples in [
        MatrixSamples::U8,
        MatrixSamples::U16 { bits: 10 },
        MatrixSamples::F32,
    ] {
        let frame = TestFrame::blocky(136, 136, None, samples);
        let frame_thresholds = thresholds(51, 0, 0, samples);
        let expected = frame.reference(frame_thresholds);

        let found = deblocked(&frame, frame_thresholds);

        let label = format!("136x136 {samples:?}");
        assert_h264_plane(&found[0], &expected[0], 136, samples, &label);
        assert_ne!(found[0], frame.values[0], "{label} came back unchanged");
    }
}

#[test]
fn tiny_and_narrow_planes_match_the_reference() {
    for (width, height) in [(8, 8), (16, 16), (16, 200), (200, 16)] {
        let frame = TestFrame::blocky(width, height, None, MatrixSamples::U8);
        let frame_thresholds = thresholds(51, 0, 0, MatrixSamples::U8);
        let expected = frame.reference(frame_thresholds);

        let found = deblocked(&frame, frame_thresholds);

        let label = format!("{width}x{height} U8");
        assert_h264_plane(&found[0], &expected[0], width, MatrixSamples::U8, &label);
    }
}

#[test]
fn mixed_supertile_420_frame_with_narrow_chroma_matches_the_reference() {
    let frame = TestFrame::blocky(120, 120, Some((1, 1)), MatrixSamples::U8);
    let frame_thresholds = thresholds(45, 0, 0, MatrixSamples::U8);
    let expected = frame.reference(frame_thresholds);

    let found = deblocked(&frame, frame_thresholds);

    assert_eq!(found, expected, "120x120 4:2:0");
    assert_ne!(found, frame.values);
}

#[test]
fn unaligned_and_aligned_crop_widths_match_the_reference_across_sample_kinds() {
    let cases = [
        (854, 480, None, MatrixSamples::U8, 40, 2, -2),
        (854, 480, Some((1, 1)), MatrixSamples::U8, 35, 0, 0),
        (37, 29, None, MatrixSamples::U8, 51, 4, -4),
        (37, 29, Some((1, 1)), MatrixSamples::U16 { bits: 10 }, 45, 0, 0),
        (37, 29, None, MatrixSamples::F32, 60, 0, 0),
        (854, 480, None, MatrixSamples::U16 { bits: 10 }, 0, 0, 0),
    ];

    for (width, height, chroma, samples, quant, aoffset, boffset) in cases {
        let frame = TestFrame::blocky(width, height, chroma, samples);
        let frame_thresholds = thresholds(quant, aoffset, boffset, samples);
        let expected = frame.reference(frame_thresholds);

        let found = deblocked(&frame, frame_thresholds);

        for (plane_index, found_plane) in found.iter().enumerate() {
            let (plane_width, _) = frame.sizes[plane_index];
            let label = format!("{width}x{height} {samples:?} q={quant} plane {plane_index}");
            assert_h264_plane(found_plane, &expected[plane_index], plane_width, samples, &label);
        }
    }
}
