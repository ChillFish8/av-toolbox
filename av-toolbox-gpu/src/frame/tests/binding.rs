use av_gpu_client::{BufferRange, GpuClient};

use crate::frame::format::{ChromaLocation, ColourInfo, FrameFormat, MaskChroma, MaskFormat};
use crate::frame::gpu::FrameMeta;
use crate::frame::layout::{Channel, FrameLayout, Subsampling};
use crate::frame::sample::SampleFormat;
use crate::memory::{RingGeometry, RingSpec};
use crate::test_kernels::dispatch_write_index;
use crate::{Backend, BuildContext, BuildTask, test_device, workgroups_1d};

/// A base no index into these buffers can reach, so a sample above it was never written again.
const BASELINE: u32 = 1_000_000;

/// Workgroup size used by `test_kernels::dispatch_write_index`.
const WORKGROUP_X: u32 = 64;

fn format() -> FrameFormat {
    FrameFormat {
        width: 64,
        height: 64,
        layout: FrameLayout::Yuv {
            subsampling: Subsampling::Yuv420,
        },
        sample: SampleFormat::U8,
        colour: ColourInfo::default(),
        frame_rate: None,
        field_order: None,
    }
}

/// How many `u32` values `bytes` of a buffer hold.
pub(crate) const fn elements(bytes: usize) -> usize {
    bytes / size_of::<u32>()
}

fn read_back_range(client: &GpuClient, range: BufferRange<'_>) -> Vec<u32> {
    let pending = client.read_async_batch(&[range]).expect("readback should start");
    let slices = pending.finish_bytes().expect("readback should finish");

    bytemuck::pod_collect_to_vec(&slices[0])
}

/// Runs `dispatch_write_index` over `output`, sized from the context so the launch covers every element.
pub(crate) fn launch(context: &BuildContext, output: BufferRange<'_>, count: usize, base: u32) {
    let frames = context.frame_context();
    let groups = frames.workgroups_for(count, WORKGROUP_X);

    dispatch_write_index(context.client(), output, base, count as u32, groups)
        .expect("dispatch_write_index should succeed");
}

struct WriteLuma;

impl BuildTask for WriteLuma {
    type Output = Vec<u32>;

    fn run(self, context: &BuildContext) -> Self::Output {
        let frames = context.frame_context();
        let frame = frames.alloc_frame(&format(), FrameMeta::at(0));
        let luma = frame.plane(Channel::Y).expect("a yuv frame carries luma");

        let count = elements(luma.bytes());
        launch(context, luma.as_range(), count, 0);

        context
            .client()
            .read::<u32>(luma.gpu_buffer())
            .expect("readback should succeed")
    }
}

struct WriteSpreadPlane;

impl BuildTask for WriteSpreadPlane {
    type Output = (usize, Vec<u32>);

    fn run(self, context: &BuildContext) -> Self::Output {
        let frames = context.frame_context();
        let format = MaskFormat {
            frame_rate: None,
            width: 512,
            height: 64,
            sample: SampleFormat::U8,
            chroma: None,
        };
        let mask = frames.alloc_mask(&format, FrameMeta::at(0));
        let plane = mask.plane();
        let count = elements(plane.bytes());

        // Force multi-axis spreading with a tight synthetic cap so 2D dispatch runs on every GPU.
        let groups = workgroups_1d(count, WORKGROUP_X, [16, 16, 1]);
        assert!(groups[1] > 1, "expected 2D spread groups, got {groups:?}");

        dispatch_write_index(context.client(), plane.as_range(), 0, count as u32, groups)
            .expect("2D spread dispatch should succeed");

        let samples = context
            .client()
            .read::<u32>(plane.gpu_buffer())
            .expect("readback should succeed");

        (count, samples)
    }
}

struct WriteMiddleSlot;

impl BuildTask for WriteMiddleSlot {
    type Output = (RingGeometry, Vec<Vec<u32>>);

    fn run(self, context: &BuildContext) -> Self::Output {
        let frames = context.frame_context();
        let ring = frames.ring(RingSpec {
            slots: 3,
            format: format(),
        });

        let total = elements(ring.geometry().total_bytes());
        launch(context, ring.whole_range(), total, BASELINE);

        let middle = ring.slot_plane(1, Channel::Y).expect("the ring carries luma");
        let count = elements(middle.bytes());
        launch(context, middle.as_range(), count, 0);

        let mut slots = Vec::with_capacity(ring.slots());
        for slot in 0..ring.slots() {
            let luma = ring.slot_plane(slot, Channel::Y).expect("the ring carries luma");
            slots.push(read_back_range(context.client(), luma.as_read_range()));
        }

        (ring.geometry().clone(), slots)
    }
}

struct WriteOddSizedRingPlane;

impl BuildTask for WriteOddSizedRingPlane {
    type Output = (Vec<u8>, Vec<u8>);

    fn run(self, context: &BuildContext) -> Self::Output {
        let frames = context.frame_context();
        let odd_format = FrameFormat {
            width: 10,
            height: 10,
            layout: FrameLayout::Yuv {
                subsampling: Subsampling::Yuv420,
            },
            sample: SampleFormat::U8,
            colour: ColourInfo::default(),
            frame_rate: None,
            field_order: None,
        };
        let ring = frames.ring(RingSpec {
            slots: 2,
            format: odd_format,
        });

        let chroma = ring.slot_plane(1, Channel::U).expect("the ring carries U");
        assert_eq!(chroma.bytes(), 25, "10x10 YUV420 chroma plane is 25 bytes");

        // Binding rounds up to 4-byte words (28 bytes) inside the aligned slot.
        let range = chroma.as_range();
        assert_eq!(range.bytes, 28);
        let words = elements(range.bytes as usize);
        launch(context, range, words, 10);

        let exact = context
            .client()
            .read_async_batch(&[chroma.as_read_range()])
            .expect("exact odd-byte readback starts")
            .finish_bytes()
            .expect("exact odd-byte readback finishes");

        let mut expected_words = Vec::with_capacity(words);
        for index in 0..words as u32 {
            expected_words.push(10 + index);
        }
        let expected_bytes: Vec<u8> = bytemuck::cast_slice(&expected_words)[..25].to_vec();

        (exact[0].clone(), expected_bytes)
    }
}

struct WriteAddedChroma;

impl BuildTask for WriteAddedChroma {
    type Output = (Vec<u32>, Vec<u32>);

    fn run(self, context: &BuildContext) -> Self::Output {
        let frames = context.frame_context();
        let format = MaskFormat {
            frame_rate: None,
            width: 64,
            height: 64,
            sample: SampleFormat::U8,
            chroma: None,
        };
        let chroma = MaskChroma {
            subsampling: Subsampling::Yuv420,
            location: ChromaLocation::Left,
        };

        let meta = FrameMeta::at(0);
        let mask = frames.alloc_mask(&format, meta);
        let full_count = elements(mask.plane().bytes());
        launch(context, mask.plane().as_range(), full_count, BASELINE);

        let mask = frames.add_chroma(mask, chroma);
        let chroma_plane = mask.chroma_plane().expect("chroma was added");
        let chroma_count = elements(chroma_plane.bytes());
        launch(context, chroma_plane.as_range(), chroma_count, 0);

        let full = context
            .client()
            .read::<u32>(mask.plane().gpu_buffer())
            .expect("full readback should succeed");
        let chroma = context
            .client()
            .read::<u32>(chroma_plane.gpu_buffer())
            .expect("chroma readback should succeed");

        (full, chroma)
    }
}

fn backend() -> Backend {
    Backend::open_default(test_device()).expect("a backend should open")
}

#[test]
fn a_kernel_writes_every_sample_a_plane_binding_names() {
    let samples = backend().build(WriteLuma);
    assert_eq!(samples.len(), elements(64 * 64));

    let expected: Vec<u32> = (0..samples.len() as u32).collect();
    assert_eq!(samples, expected, "the launch did not cover the whole plane");
}

#[test]
fn a_kernel_covers_a_plane_with_2d_spread_workgroups() {
    let (count, samples) = backend().build(WriteSpreadPlane);

    let wrong = samples
        .iter()
        .enumerate()
        .find(|(index, sample)| **sample != *index as u32);

    assert_eq!(samples.len(), count);
    assert_eq!(wrong, None, "the 2D spread launch did not cover the whole plane");
}

#[test]
fn a_kernel_writing_one_ring_slot_leaves_the_others_alone() {
    let (geometry, slots) = backend().build(WriteMiddleSlot);

    let written: Vec<u32> = (0..slots[1].len() as u32).collect();
    assert_eq!(slots[1], written, "the slot's own samples were not written");

    for slot in [0, 2] {
        let offset = geometry.plane_offset(slot, 0).expect("the plane exists");
        let base = BASELINE + elements(offset) as u32;
        let untouched: Vec<u32> = (base..base + slots[slot].len() as u32).collect();

        assert_eq!(slots[slot], untouched, "slot {slot} was written through");
    }
}

#[test]
fn an_odd_sized_ring_slot_plane_binds_and_reads_back_cleanly() {
    let (actual, expected) = backend().build(WriteOddSizedRingPlane);

    assert_eq!(actual.len(), 25);
    assert_eq!(actual, expected);
}

#[test]
fn a_chroma_plane_added_to_a_mask_binds_apart_from_its_full_plane() {
    let (full, chroma) = backend().build(WriteAddedChroma);

    let untouched: Vec<u32> = (BASELINE..BASELINE + full.len() as u32).collect();
    let written: Vec<u32> = (0..chroma.len() as u32).collect();

    assert_eq!(full.len(), elements(64 * 64));
    assert_eq!(chroma.len(), elements(32 * 32));
    assert_eq!(full, untouched, "the full plane was written through");
    assert_eq!(chroma, written, "the chroma plane's samples were not written");
}
