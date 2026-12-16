use std::time::Duration;

use crate::frame::tests::binding::{elements, launch};
use crate::{
    Attachments,
    Backend,
    BuildContext,
    BuildTask,
    Channel,
    ChromaLocation,
    ColourInfo,
    FrameBudget,
    FrameContext,
    FrameFormat,
    FrameLayout,
    FrameMeta,
    HostItem,
    HostPlanes,
    HostStreamItem,
    LayerId,
    LoadItem,
    MaskChroma,
    MaskFormat,
    PendingBatch,
    Provided,
    SampleFormat,
    StreamFormat,
    StreamItem,
    Subsampling,
    TryWait,
    test_device,
};

fn layer_zero(chunk: u64) -> Provided {
    let mut provided = Provided::new();
    provided.set(LayerId(0), chunk);

    provided
}

fn backend() -> Backend {
    Backend::open_default(test_device()).expect("a backend should open")
}

fn frame_format() -> FrameFormat {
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

fn frames_format() -> StreamFormat {
    StreamFormat::Frames(frame_format())
}

fn mask_format(width: u32, height: u32) -> StreamFormat {
    StreamFormat::Mask(MaskFormat {
        frame_rate: None,
        width,
        height,
        sample: SampleFormat::U8,
        chroma: None,
    })
}

fn fill_pattern(plane: &mut [u8], seed: u8) {
    for (index, byte) in plane.iter_mut().enumerate() {
        *byte = seed.wrapping_add((index % 251) as u8);
    }
}

fn distinct_channels(format: &StreamFormat) -> &'static [Channel] {
    match format {
        StreamFormat::Frames(_) => &[Channel::Y, Channel::U, Channel::V],
        StreamFormat::Mask(_) => &[Channel::Y, Channel::U],
    }
}

fn filled(format: &StreamFormat, seed: u8) -> HostPlanes {
    let mut planes = HostPlanes::zeroed(format);
    let channels = distinct_channels(format);

    for (offset, channel) in channels.iter().enumerate() {
        let Some(plane) = planes.plane_mut(*channel) else {
            continue;
        };

        fill_pattern(plane, seed.wrapping_add(offset as u8 * 37));
    }

    planes
}

fn assert_plane_matches(actual: &[u8], expected: &[u8], what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what} came back the wrong length");

    let wrong = actual.iter().zip(expected).position(|(got, want)| got != want);
    assert_eq!(wrong, None, "{what} came back holding other bytes at that index");
}

fn assert_planes_match(actual: &HostItem, uploaded: &HostPlanes, what: &str) {
    assert_eq!(actual.len(), uploaded.len(), "{what} came back with other planes");

    for channel in [Channel::Y, Channel::U, Channel::V] {
        let Some(expected) = uploaded.plane(channel) else {
            continue;
        };
        let plane = actual.plane(channel).expect("both sets carry the same channels");

        assert_plane_matches(plane, expected, &format!("the {channel} plane of {what}"));
    }
}

fn start_read(frames: &FrameContext, format: &StreamFormat, seed: u8) -> PendingBatch {
    let planes = filled(format, seed);
    let item = LoadItem::new(&planes, FrameMeta::at(0));
    let loaded = frames.load_one(&item).expect("the planes match their format");

    frames.unload_one(loaded).expect("readback should start")
}

#[test]
fn a_frame_comes_back_from_the_device_byte_for_byte() {
    let frames = backend().frame_context();
    let format = frames_format();

    let items = start_read(&frames, &format, 1)
        .wait()
        .expect("the device should hand back what it was given");

    assert_eq!(items.len(), 1);
    assert_planes_match(&items[0], &filled(&format, 1), "the frame");
}

#[test]
fn a_frame_and_a_mask_in_one_batch_each_come_back_whole() {
    let frames = backend().frame_context();
    let frame_format = frames_format();
    let mask = mask_format(32, 32);

    let frame_planes = filled(&frame_format, 1);
    let mask_planes = filled(&mask, 200);
    let items = vec![
        LoadItem::new(&frame_planes, FrameMeta::at(0)),
        LoadItem::new(&mask_planes, FrameMeta::at(1)),
    ];
    let loaded = frames.load(&items).expect("the planes match their formats");
    let returned = frames
        .unload(loaded)
        .expect("readback should start")
        .wait()
        .expect("the device should hand back what it was given");

    assert_eq!(returned.len(), 2);
    assert_eq!(returned[0].len(), 3, "a yuv frame has three planes");
    assert_eq!(returned[1].len(), 1, "a mask has one");
    assert_planes_match(&returned[0], &filled(&frame_format, 1), "the frame");
    assert_planes_match(&returned[1], &filled(&mask, 200), "the mask");
}

#[test]
fn a_host_frame_keeps_its_bytes_and_place_through_an_upload_and_unload() {
    let frames = backend().frame_context();
    let format = frame_format();
    let meta = FrameMeta {
        index: 12,
        provided: layer_zero(3),
        timestamp: Some(Duration::from_millis(480)),
        attachments: Attachments::new(),
    };

    let mut host_frame = frames.alloc_host_frame(&format, meta.clone());
    for (offset, channel) in [Channel::Y, Channel::U, Channel::V].iter().enumerate() {
        let plane = host_frame
            .plane_mut(*channel)
            .expect("a yuv frame carries every channel");
        fill_pattern(plane, 1 + offset as u8 * 37);
    }

    let frozen = host_frame.freeze();
    let uploaded = HostStreamItem::from(frozen);

    let loaded = frames.load_host(&uploaded).expect("the frame should upload");
    let landed = frames.unload_host(loaded).expect("the frame should come back");

    assert_eq!(landed.meta(), &meta);

    let original = uploaded.into_frame().expect("a frame went up");
    let returned = landed.into_frame().expect("a frame came back");
    for channel in [Channel::Y, Channel::U, Channel::V] {
        let expected = original
            .plane(channel)
            .expect("a yuv frame carries every channel");
        let actual = returned
            .plane(channel)
            .expect("a yuv frame carries every channel");
        let what = format!("the {channel} plane");

        assert_plane_matches(actual.bytes(), expected.bytes(), &what);
    }
}

fn chroma_mask_format() -> MaskFormat {
    MaskFormat {
        frame_rate: None,
        width: 37,
        height: 23,
        sample: SampleFormat::U8,
        chroma: Some(MaskChroma {
            subsampling: Subsampling::Yuv420,
            location: ChromaLocation::Left,
        }),
    }
}

#[test]
fn a_batch_of_two_chroma_masks_comes_back_with_both_planes_of_each() {
    let frames = backend().frame_context();
    let mask_format = chroma_mask_format();
    let format = StreamFormat::Mask(mask_format);

    let first = filled(&format, 3);
    let second = filled(&format, 150);
    let first_meta = FrameMeta::at(0);
    let second_meta = FrameMeta::at(1);
    let items = vec![
        LoadItem::new(&first, first_meta),
        LoadItem::new(&second, second_meta),
    ];
    let loaded = frames.load(&items).expect("the planes match their formats");
    let returned = frames
        .unload(loaded)
        .expect("readback should start")
        .wait()
        .expect("the device should hand back what it was given");

    assert_eq!(returned.len(), 2);
    assert_eq!(returned[0].len(), 2, "a mask with chroma has two planes");
    assert_eq!(returned[1].len(), 2, "a mask with chroma has two planes");
    assert_planes_match(&returned[0], &first, "the first mask");
    assert_planes_match(&returned[1], &second, "the second mask");
}

#[test]
fn a_host_mask_with_chroma_keeps_both_planes_through_an_upload_and_unload() {
    let frames = backend().frame_context();
    let format = chroma_mask_format();
    let meta = FrameMeta::at(4);

    let mut host_mask = frames.alloc_host_mask(&format, meta);
    let full = host_mask.plane_mut();
    fill_pattern(full, 9);
    let chroma = host_mask.chroma_plane_mut().expect("the format carries chroma");
    fill_pattern(chroma, 120);

    let frozen = host_mask.freeze();
    let uploaded = HostStreamItem::from(frozen);

    let loaded = frames.load_host(&uploaded).expect("the mask should upload");
    let landed = frames.unload_host(loaded).expect("the mask should come back");

    assert_eq!(landed.meta().index, 4);

    let original = uploaded.into_mask().expect("a mask went up");
    let returned = landed.into_mask().expect("a mask came back");
    let original_full = original.plane().bytes();
    let returned_full = returned.plane().bytes();
    let original_chroma = original.chroma_plane().expect("the format carries chroma");
    let returned_chroma = returned.chroma_plane().expect("the format carries chroma");
    let original_chroma_bytes = original_chroma.bytes();
    let returned_chroma_bytes = returned_chroma.bytes();

    assert_eq!(returned.format(), &format);
    assert_plane_matches(returned_full, original_full, "the full plane");
    assert_plane_matches(returned_chroma_bytes, original_chroma_bytes, "the chroma plane");
}

struct WriteLumaOfALoadedFrame {
    planes: HostPlanes,
}

impl BuildTask for WriteLumaOfALoadedFrame {
    type Output = Vec<HostItem>;

    fn run(self, context: &BuildContext) -> Self::Output {
        let frames = context.frame_context();
        let item = LoadItem::new(&self.planes, FrameMeta::at(0));
        let loaded = frames.load_one(&item).expect("the planes match their format");

        {
            let frame = loaded.as_frame().expect("a frame went in");
            let luma = frame.plane(Channel::Y).expect("a yuv frame carries luma");
            let count = elements(luma.bytes());
            launch(context, luma.as_range(), count, 0);
        }

        frames
            .unload_one(loaded)
            .expect("readback should start")
            .wait()
            .expect("the device should hand back what the kernel wrote")
    }
}

#[test]
fn a_plane_a_kernel_wrote_comes_back_written_and_the_rest_come_back_as_uploaded() {
    let format = frames_format();
    let uploaded = filled(&format, 1);

    let items = backend().build(WriteLumaOfALoadedFrame {
        planes: uploaded.clone(),
    });

    let luma = items[0].plane(Channel::Y).expect("a yuv frame carries luma");
    let (samples, remainder) = luma.as_chunks::<{ size_of::<u32>() }>();
    let written: Vec<u32> = samples.iter().copied().map(u32::from_ne_bytes).collect();
    let expected: Vec<u32> = (0..written.len() as u32).collect();

    assert!(remainder.is_empty(), "the luma plane is whole u32 samples");
    assert_eq!(written.len(), elements(64 * 64));
    assert_eq!(written, expected, "the kernel's samples did not come back");

    for channel in [Channel::U, Channel::V] {
        let plane = items[0].plane(channel).expect("a yuv frame carries chroma");
        let uploaded = uploaded.plane(channel).expect("a yuv frame carries chroma");

        assert_plane_matches(plane, uploaded, &format!("the {channel} plane"));
    }
}

fn addresses(items: &[HostItem]) -> Vec<*const u8> {
    let mut found = Vec::new();
    for planes in items {
        for channel in [Channel::Y, Channel::U, Channel::V] {
            if let Some(plane) = planes.plane(channel) {
                found.push(plane.as_ptr());
            }
        }
    }

    found
}

fn seed_of(seed: u8, item: usize) -> u8 {
    seed.wrapping_add(item as u8 * 11)
}

fn round_trip_into(frames: &FrameContext, formats: &[StreamFormat], seed: u8, items: &mut Vec<HostItem>) {
    let uploaded: Vec<HostPlanes> = formats
        .iter()
        .enumerate()
        .map(|(index, format)| filled(format, seed_of(seed, index)))
        .collect();
    let to_load: Vec<LoadItem<'_>> = uploaded
        .iter()
        .enumerate()
        .map(|(index, planes)| LoadItem::new(planes, FrameMeta::at(index as u64)))
        .collect();

    let loaded = frames.load(&to_load).expect("the planes match their formats");
    frames
        .unload(loaded)
        .expect("readback should start")
        .wait_into(items)
        .expect("the device should hand back what it was given");
}

#[test]
fn waiting_into_the_same_planes_twice_keeps_their_allocations() {
    let frames = backend().frame_context();
    let formats = [frames_format(), frames_format(), mask_format(32, 32)];

    let mut items = Vec::new();
    round_trip_into(&frames, &formats, 1, &mut items);
    let before = addresses(&items);

    round_trip_into(&frames, &formats, 90, &mut items);
    let after = addresses(&items);

    assert_eq!(items.len(), 3);
    assert_eq!(before.len(), 7, "two yuv frames and a mask are seven planes");
    assert_eq!(before, after, "a plane's allocation was replaced");

    for (index, (planes, format)) in items.iter().zip(&formats).enumerate() {
        let uploaded = filled(format, seed_of(90, index));

        assert_planes_match(planes, &uploaded, &format!("item {index} of the second batch"));
    }
}

#[test]
fn try_wait_and_dropping_an_unfinished_batch_leave_the_device_usable() {
    let frames = backend().frame_context();
    let format = mask_format(2048, 2048);

    // Poll once and drop whether ready or not, then verify subsequent readbacks succeed.
    let batch = start_read(&frames, &format, 0);
    match batch.try_wait().expect("try_wait should succeed") {
        TryWait::Ready(_) => {},
        TryWait::NotReady(pending) => drop(pending),
    }

    // Drop an unpolled batch as well.
    drop(start_read(&frames, &format, 1));

    for round in 2..=4u8 {
        let items = start_read(&frames, &format, round)
            .wait()
            .expect("the device should still answer after a batch was dropped");

        assert_planes_match(&items[0], &filled(&format, round), &format!("read {round}"));
    }
}

fn stamp(index: u32) -> u32 {
    (index + 1) * 1_000_000
}

fn samples_of(plane: &[u8]) -> Vec<u32> {
    let (whole, remainder) = plane.as_chunks::<{ size_of::<u32>() }>();
    assert!(remainder.is_empty(), "the plane is whole u32 samples");

    whole.iter().copied().map(u32::from_ne_bytes).collect()
}

struct PipelinedStamps {
    frames: u32,
}

impl BuildTask for PipelinedStamps {
    type Output = Vec<Vec<HostItem>>;

    fn run(self, context: &BuildContext) -> Self::Output {
        let frames = context.frame_context();
        let format = frame_format();

        let mut landed = Vec::new();
        let mut in_flight: Option<PendingBatch> = None;

        for index in 0..self.frames {
            let frame = frames.alloc_frame(&format, FrameMeta::at(u64::from(index)));

            {
                let luma = frame.plane(Channel::Y).expect("a yuv frame carries luma");
                let count = elements(luma.bytes());
                launch(context, luma.as_range(), count, stamp(index));
            }

            let batch = frames
                .unload_one(StreamItem::Frame(frame))
                .expect("readback should start");

            if let Some(previous) = in_flight.replace(batch) {
                landed.push(previous.wait().expect("the device should hand the frame back"));
            }
        }

        if let Some(last) = in_flight {
            landed.push(last.wait().expect("the device should hand the frame back"));
        }

        landed
    }
}

#[test]
fn a_batch_in_flight_keeps_its_frame_while_the_next_frame_is_written() {
    let count = 4;
    let landed = backend().build(PipelinedStamps { frames: count });

    assert_eq!(landed.len(), count as usize);

    for (index, items) in landed.iter().enumerate() {
        let luma = items[0].plane(Channel::Y).expect("a yuv frame carries luma");
        let written = samples_of(luma);
        let base = stamp(index as u32);

        assert_eq!(
            written.first().copied(),
            Some(base),
            "frame {index} came back holding another frame's samples"
        );

        let wrong = written
            .iter()
            .enumerate()
            .position(|(at, sample)| *sample != base + at as u32);
        assert_eq!(wrong, None, "frame {index} came back holding other samples there");
    }
}

#[test]
fn wait_host_recycles_host_buffers_without_charging_the_budget() {
    let budget = FrameBudget::new(1 << 20);
    let context = backend().frame_context().with_budget(budget.clone());

    let frame_fmt = frames_format();
    let mut first_frame_ptrs = Vec::new();
    for round in 0..4u8 {
        let uploaded = filled(&frame_fmt, 10 + round);
        let load_item = LoadItem::new(&uploaded, FrameMeta::at(u64::from(round)));
        let loaded = context.load_one(&load_item).expect("frame should load");
        let landed = context
            .unload_one(loaded)
            .expect("readback should start")
            .wait_host()
            .expect("frame should land");

        assert_eq!(
            budget.outstanding(),
            0,
            "readback host buffers must not charge the budget"
        );
        assert_eq!(landed.meta().index, u64::from(round));

        let returned = landed.into_frame().expect("a frame came back");
        let mut ptrs = Vec::new();
        for channel in [Channel::Y, Channel::U, Channel::V] {
            let plane = returned.plane(channel).expect("yuv carries every channel");
            let expected = uploaded.plane(channel).expect("yuv carries every channel");
            assert_plane_matches(plane.bytes(), expected, &format!("frame {round} {channel}"));
            ptrs.push(plane.bytes().as_ptr());
        }

        ptrs.sort_unstable();
        if first_frame_ptrs.is_empty() {
            first_frame_ptrs = ptrs;
        } else {
            assert_eq!(
                ptrs, first_frame_ptrs,
                "frame planes should recycle from the host pool"
            );
        }

        drop(returned);
        assert_eq!(context.host_free_buffers(), 3);
    }

    let plain_mask = mask_format(32, 32);
    let mut first_mask_ptr = None;
    for round in 0..3u8 {
        let uploaded = filled(&plain_mask, 40 + round);
        let load_item = LoadItem::new(&uploaded, FrameMeta::at(10 + u64::from(round)));
        let loaded = context.load_one(&load_item).expect("mask should load");
        let landed = context
            .unload_one(loaded)
            .expect("readback should start")
            .wait_host()
            .expect("mask should land");

        assert_eq!(budget.outstanding(), 0);
        assert_eq!(landed.meta().index, 10 + u64::from(round));

        let returned = landed.into_mask().expect("a mask came back");
        assert!(returned.chroma_plane().is_none());
        let expected = uploaded.plane(Channel::Y).expect("mask carries full plane");
        assert_plane_matches(returned.plane().bytes(), expected, &format!("mask {round}"));

        let ptr = returned.plane().bytes().as_ptr();
        match first_mask_ptr {
            Some(expected_ptr) => assert_eq!(ptr, expected_ptr),
            None => first_mask_ptr = Some(ptr),
        }
    }

    let chroma_mask = StreamFormat::Mask(chroma_mask_format());
    let mut first_chroma_ptrs = None;
    for round in 0..3u8 {
        let uploaded = filled(&chroma_mask, 80 + round);
        let load_item = LoadItem::new(&uploaded, FrameMeta::at(20 + u64::from(round)));
        let loaded = context.load_one(&load_item).expect("chroma mask should load");
        let landed = context
            .unload_one(loaded)
            .expect("readback should start")
            .wait_host()
            .expect("chroma mask should land");

        assert_eq!(budget.outstanding(), 0);
        assert_eq!(landed.meta().index, 20 + u64::from(round));

        let returned = landed.into_mask().expect("a chroma mask came back");
        let full = returned.plane().bytes();
        let chroma = returned.chroma_plane().expect("mask carries chroma").bytes();
        let expected_full = uploaded.plane(Channel::Y).expect("full plane");
        let expected_chroma = uploaded.plane(Channel::U).expect("chroma plane");
        assert_plane_matches(full, expected_full, &format!("chroma mask {round} full"));
        assert_plane_matches(chroma, expected_chroma, &format!("chroma mask {round} chroma"));

        let ptrs = (full.as_ptr(), chroma.as_ptr());
        match first_chroma_ptrs {
            Some(expected_ptrs) => assert_eq!(ptrs, expected_ptrs),
            None => first_chroma_ptrs = Some(ptrs),
        }
    }
}
