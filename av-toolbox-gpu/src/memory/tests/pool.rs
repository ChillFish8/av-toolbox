use std::sync::Arc;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::thread;
use std::time::Duration;

use crate::memory::{BufferPool, FrameBudget, RuntimeError};
use crate::testing::CountingAllocator;
use crate::{
    Channel,
    ChromaLocation,
    ColourInfo,
    FrameFormat,
    FrameLayout,
    FrameMeta,
    FrameRate,
    HostPlanes,
    HostPool,
    MaskChroma,
    MaskFormat,
    SampleFormat,
    StreamFormat,
    Subsampling,
};

fn pool(allocator: Arc<CountingAllocator>) -> BufferPool {
    BufferPool::new(allocator)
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

#[test]
fn a_cold_pool_reserves_what_it_is_asked_for() {
    let allocator = Arc::new(CountingAllocator::new(64));
    let pool = pool(allocator.clone());

    let buffer = pool.reserve(128);

    assert_eq!(buffer.bytes(), 128);
    assert_eq!(allocator.requests(), vec![128]);
}

/// The whole point of the pool. A buffer that comes back is handed out again rather than
/// reserved a second time.
#[test]
fn a_dropped_buffer_is_handed_out_again() {
    let allocator = Arc::new(CountingAllocator::new(64));
    let pool = pool(allocator.clone());

    drop(pool.reserve(128));
    let second = pool.reserve(128);

    assert_eq!(second.bytes(), 128);
    assert_eq!(allocator.count(), 1, "the pool reserved twice for one size");
}

#[test]
fn buffers_of_different_sizes_do_not_satisfy_each_other() {
    let allocator = Arc::new(CountingAllocator::new(64));
    let pool = pool(allocator.clone());

    drop(pool.reserve(128));
    let _other = pool.reserve(256);

    assert_eq!(allocator.requests(), vec![128, 256]);
}

#[test]
fn two_buffers_of_one_size_held_at_once_are_both_reserved() {
    let allocator = Arc::new(CountingAllocator::new(64));
    let pool = pool(allocator.clone());

    let _first = pool.reserve(128);
    let _second = pool.reserve(128);

    assert_eq!(allocator.count(), 2);
}

#[test]
fn a_buffer_outliving_its_pool_does_not_panic() {
    let allocator = Arc::new(CountingAllocator::new(64));
    let buffer = pool(allocator).reserve(128);

    drop(buffer);
}

#[test]
fn scratch_comes_from_the_same_free_lists() {
    let allocator = Arc::new(CountingAllocator::new(64));
    let pool = pool(allocator.clone());

    drop(pool.scratch(512));
    let _reused = pool.reserve(512);

    assert_eq!(allocator.count(), 1);
}

#[test]
fn a_frame_gets_one_buffer_per_channel_at_the_right_size() {
    let allocator = Arc::new(CountingAllocator::new(64));
    let pool = pool(allocator.clone());

    let frame = pool.alloc_frame(&frame_format(), FrameMeta::at(0));

    assert_eq!(allocator.requests(), vec![64 * 64, 32 * 32, 32 * 32]);
    assert_eq!(
        frame.plane(Channel::Y).expect("carries luma").dimensions(),
        (64, 64)
    );
    assert_eq!(
        frame.plane(Channel::U).expect("carries chroma").dimensions(),
        (32, 32)
    );
}

/// A pipeline running frame after frame is the case the pool exists for. Once the first frame
/// is released, later frames cost no reservations at all.
#[test]
fn a_released_frame_pays_for_the_next_one() {
    let allocator = Arc::new(CountingAllocator::new(64));
    let pool = pool(allocator.clone());

    drop(pool.alloc_frame(&frame_format(), FrameMeta::at(0)));
    let _second = pool.alloc_frame(&frame_format(), FrameMeta::at(1));

    assert_eq!(
        allocator.count(),
        3,
        "the second frame reserved rather than reused"
    );
}

#[test]
fn allocating_like_a_frame_matches_its_format() {
    let allocator = Arc::new(CountingAllocator::new(64));
    let pool = pool(allocator);

    let first = pool.alloc_frame(&frame_format(), FrameMeta::at(0));
    let second = pool.alloc_like(&first, FrameMeta::at(9));

    assert_eq!(second.format(), first.format());
    assert_eq!(second.meta().index, 9);
}

#[test]
fn a_fresh_frame_is_writable_and_a_shared_one_is_not() {
    let allocator = Arc::new(CountingAllocator::new(64));
    let pool = pool(allocator);

    let frame = pool.alloc_frame(&frame_format(), FrameMeta::at(0));
    let shared = frame.clone();

    let returned = frame.try_into_mut().expect_err("a shared frame is not writable");
    drop(shared);

    assert!(returned.try_into_mut().is_ok());
}

#[test]
fn a_mask_gets_one_buffer() {
    let allocator = Arc::new(CountingAllocator::new(64));
    let pool = pool(allocator.clone());

    let format = MaskFormat {
        frame_rate: None,
        width: 64,
        height: 32,
        sample: SampleFormat::U8,
        chroma: None,
    };
    let mask = pool.alloc_mask(&format, FrameMeta::at(0));

    assert_eq!(allocator.requests(), vec![64 * 32]);
    assert_eq!(mask.plane().dimensions(), (64, 32));
    assert!(mask.chroma_plane().is_none());
}

#[test]
fn a_mask_keeps_its_frame_rate_across_host_and_device() {
    let allocator = Arc::new(CountingAllocator::new(64));
    let pool = pool(allocator);
    let host_pool = HostPool::new();
    let frame_rate = FrameRate::new(24000, 1001);
    let format = MaskFormat {
        frame_rate,
        ..plain_mask_format()
    };
    let allocated = pool.alloc_mask(&format, FrameMeta::at(0));
    assert_eq!(allocated.format().frame_rate, frame_rate);

    let host_mask = host_pool.alloc_mask(&format, FrameMeta::at(0)).freeze();
    assert_eq!(host_mask.format().frame_rate, frame_rate);

    let planes = HostPlanes::zeroed(&StreamFormat::Mask(format));
    let uploaded = pool
        .load_mask(0, &format, &planes, FrameMeta::at(0))
        .expect("the planes match the format");
    assert_eq!(uploaded.format().frame_rate, frame_rate);

    let with_chroma = pool.add_chroma(uploaded, chroma());
    assert_eq!(with_chroma.format().frame_rate, frame_rate);
}

fn chroma_mask_format() -> MaskFormat {
    MaskFormat {
        frame_rate: None,
        width: 7,
        height: 5,
        sample: SampleFormat::U8,
        chroma: Some(MaskChroma {
            subsampling: Subsampling::Yuv420,
            location: ChromaLocation::Left,
        }),
    }
}

fn plain_mask_format() -> MaskFormat {
    let base = chroma_mask_format();

    MaskFormat { chroma: None, ..base }
}

fn chroma() -> MaskChroma {
    MaskChroma {
        subsampling: Subsampling::Yuv420,
        location: ChromaLocation::Left,
    }
}

#[test]
fn a_mask_with_420_chroma_gets_a_second_buffer_at_half_size_rounded_up() {
    let allocator = Arc::new(CountingAllocator::new(64));
    let shared = allocator.clone();
    let pool = pool(shared);
    let format = chroma_mask_format();
    let meta = FrameMeta::at(0);

    let mask = pool.alloc_mask(&format, meta);
    let chroma_plane = mask.chroma_plane().expect("the format carries chroma");

    assert_eq!(allocator.requests(), vec![35, 12]);
    assert_eq!(mask.plane().dimensions(), (7, 5));
    assert_eq!(chroma_plane.dimensions(), (4, 3));
}

#[test]
fn a_mask_with_chroma_is_charged_for_both_planes() {
    let allocator = Arc::new(CountingAllocator::new(64));
    let budget = FrameBudget::new(1 << 20);
    let shared_budget = budget.clone();
    let pool = pool(allocator).with_budget(shared_budget);
    let format = chroma_mask_format();
    let meta = FrameMeta::at(0);

    let mask = pool.alloc_mask(&format, meta);
    assert_eq!(budget.outstanding(), 35 + 12);

    drop(mask);
    assert_eq!(budget.outstanding(), 0);
}

#[test]
fn adding_chroma_keeps_the_full_plane_and_reserves_only_the_chroma_plane() {
    let allocator = Arc::new(CountingAllocator::new(64));
    let shared = allocator.clone();
    let pool = pool(shared);
    let format = plain_mask_format();
    let meta = FrameMeta::at(4);

    let mask_chroma = chroma();

    let mask = pool.alloc_mask(&format, meta);
    let full = mask.plane().clone();
    let with_chroma = pool.add_chroma(mask, mask_chroma);
    let chroma_plane = with_chroma.chroma_plane().expect("chroma was added");

    let kept = with_chroma.plane().buffer();
    let original = full.buffer();
    let expected = chroma_mask_format();

    assert_eq!(allocator.requests(), vec![35, 12]);
    assert!(std::ptr::eq(kept, original), "the full plane was replaced");
    assert_eq!(chroma_plane.dimensions(), (4, 3));
    assert_eq!(with_chroma.format(), &expected);
    assert_eq!(with_chroma.meta().index, 4);
}

#[test]
fn adding_chroma_charges_the_chroma_plane_to_the_budget() {
    let allocator = Arc::new(CountingAllocator::new(64));
    let budget = FrameBudget::new(1 << 20);
    let shared_budget = budget.clone();
    let pool = pool(allocator).with_budget(shared_budget);
    let format = plain_mask_format();
    let meta = FrameMeta::at(0);

    let mask_chroma = chroma();

    let mask = pool.alloc_mask(&format, meta);
    let with_chroma = pool.add_chroma(mask, mask_chroma);
    assert_eq!(budget.outstanding(), 35 + 12);

    drop(with_chroma);
    assert_eq!(budget.outstanding(), 0);
}

#[test]
fn loading_a_mask_with_chroma_uploads_each_plane_of_its_own_bytes() {
    let allocator = Arc::new(CountingAllocator::new(64));
    let shared = allocator.clone();
    let pool = pool(shared);
    let format = chroma_mask_format();
    let stream = StreamFormat::Mask(format);
    let mut planes = HostPlanes::zeroed(&stream);
    planes
        .plane_mut(Channel::Y)
        .expect("carries the full plane")
        .fill(3);
    planes.plane_mut(Channel::U).expect("carries chroma").fill(8);
    let meta = FrameMeta::at(0);

    let mask = pool
        .load_mask(0, &format, &planes, meta)
        .expect("the planes match the format");
    let chroma_plane = mask.chroma_plane().expect("the format carries chroma");

    assert_eq!(allocator.uploads(), vec![vec![3; 35], vec![8; 12]]);
    assert_eq!(chroma_plane.dimensions(), (4, 3));
}

#[test]
fn loading_a_mask_with_chroma_from_planes_without_it_reports_the_missing_plane() {
    let allocator = Arc::new(CountingAllocator::new(64));
    let pool = pool(allocator);
    let format = chroma_mask_format();
    let plain_format = plain_mask_format();
    let plain = StreamFormat::Mask(plain_format);
    let planes = HostPlanes::zeroed(&plain);
    let meta = FrameMeta::at(0);

    let error = pool
        .load_mask(0, &format, &planes, meta)
        .expect_err("the planes carry no chroma");

    assert!(error.to_string().contains('U'), "{error}");
}

#[test]
fn loading_a_frame_uploads_one_plane_per_channel() {
    let allocator = Arc::new(CountingAllocator::new(64));
    let pool = pool(allocator.clone());
    let format = frame_format();
    let planes = HostPlanes::zeroed(&StreamFormat::Frames(format));

    let frame = pool
        .load_frame(0, &format, &planes, FrameMeta::at(3))
        .expect("the planes match the format");

    assert_eq!(allocator.count(), 3, "one upload per plane of a yuv frame");
    assert_eq!(frame.meta().index, 3);
}

/// `load_frame` and `load_mask` still take their format as a plain argument, independent of
/// what `planes` itself declares, unlike `LoadItem`, which takes its format from the planes
/// alone. Calling the pool directly like this is what keeps `HostPlaneMissing` reachable.
#[test]
fn loading_a_masks_planes_as_a_frame_reports_the_missing_chroma() {
    let allocator = Arc::new(CountingAllocator::new(64));
    let pool = pool(allocator);
    let mask_format = MaskFormat {
        frame_rate: None,
        width: 64,
        height: 64,
        sample: SampleFormat::U8,
        chroma: None,
    };
    let planes = HostPlanes::zeroed(&StreamFormat::Mask(mask_format));

    let error = pool
        .load_frame(0, &frame_format(), &planes, FrameMeta::at(0))
        .expect_err("a mask has no chroma planes to load as a frame");

    assert!(error.to_string().contains('U'), "{error}");
}

/// Calling the pool directly like this, rather than through `FrameContext::load`, is what
/// keeps `HostPlaneSize` reachable now that `LoadItem` can no longer pair a `HostPlanes` with
/// a format it disagrees with.
#[test]
fn loading_a_short_host_plane_reports_a_mismatch_instead_of_uploading_it() {
    let allocator = Arc::new(CountingAllocator::new(64));
    let pool = pool(allocator);
    let short = MaskFormat {
        frame_rate: None,
        width: 8,
        height: 8,
        sample: SampleFormat::U8,
        chroma: None,
    };
    let target = MaskFormat {
        frame_rate: None,
        width: 64,
        height: 64,
        sample: SampleFormat::U8,
        chroma: None,
    };
    let planes = HostPlanes::zeroed(&StreamFormat::Mask(short));

    let error = pool
        .load_mask(0, &target, &planes, FrameMeta::at(0))
        .expect_err("a short host plane should not load");

    assert!(error.to_string().contains("needs 4096 bytes"), "{error}");
}

#[test]
fn uploaded_planes_are_pooled_and_reused_across_frames() {
    let allocator = Arc::new(CountingAllocator::new(64));
    let pool = pool(allocator.clone());
    let format = frame_format();
    let frame_planes = HostPlanes::zeroed(&StreamFormat::Frames(format));
    let mask_format = chroma_mask_format();
    let mask_planes = HostPlanes::zeroed(&StreamFormat::Mask(mask_format));

    for index in 0..32 {
        let frame = pool
            .load_frame(0, &format, &frame_planes, FrameMeta::at(index))
            .expect("the planes match the format");
        let mask = pool
            .load_mask(0, &mask_format, &mask_planes, FrameMeta::at(index))
            .expect("the planes match the format");

        drop(frame);
        drop(mask);
    }

    assert_eq!(
        allocator.count(),
        5,
        "3 frame planes + 2 mask planes allocated once"
    );
    assert_eq!(pool.parked(), 5, "all 5 buffers return to the pool");
    assert_eq!(
        allocator.uploads().len(),
        32 * 5,
        "every plane uploaded its bytes"
    );
}

#[test]
fn a_failed_upload_into_does_not_charge_the_budget_or_park_the_buffer() {
    let allocator = Arc::new(CountingAllocator::new(64).failing_uploads());
    let budget = FrameBudget::new(1 << 20);
    let pool = pool(allocator).with_budget(budget.clone());
    let format = frame_format();
    let planes = HostPlanes::zeroed(&StreamFormat::Frames(format));

    let error = pool
        .load_frame(0, &format, &planes, FrameMeta::at(0))
        .expect_err("simulated upload failure propagates");

    assert!(matches!(error, RuntimeError::Upload(_)), "{error}");
    assert_eq!(budget.outstanding(), 0);
    assert_eq!(pool.parked(), 0);
}

#[test]
fn an_uploaded_frame_credits_its_budget_back_on_drop() {
    let allocator = Arc::new(CountingAllocator::new(64));
    let budget = FrameBudget::new(1 << 20);
    let pool = pool(allocator).with_budget(budget.clone());
    let format = frame_format();
    let planes = HostPlanes::zeroed(&StreamFormat::Frames(format));

    let frame = pool
        .load_frame(0, &format, &planes, FrameMeta::at(0))
        .expect("the planes match the format");
    assert_eq!(budget.outstanding(), format.total_bytes());

    drop(frame);
    assert_eq!(budget.outstanding(), 0);
}

#[test]
fn an_uploaded_mask_charged_without_waiting_credits_its_budget_back_on_drop() {
    let allocator = Arc::new(CountingAllocator::new(64));
    let budget = FrameBudget::new(1);
    let pool = pool(allocator).with_charged_budget(budget.clone());
    let format = chroma_mask_format();
    let planes = HostPlanes::zeroed(&StreamFormat::Mask(format));

    let mask = pool
        .load_mask(0, &format, &planes, FrameMeta::at(0))
        .expect("the planes match the format");
    assert_eq!(budget.outstanding(), 35 + 12);

    drop(mask);
    assert_eq!(budget.outstanding(), 0);
}

#[test]
fn clearing_releases_what_was_held_for_reuse() {
    let allocator = Arc::new(CountingAllocator::new(64));
    let pool = pool(allocator.clone());

    drop(pool.reserve(128));
    pool.clear();
    let _fresh = pool.reserve(128);

    assert_eq!(
        allocator.count(),
        2,
        "a cleared pool handed back a released buffer"
    );
}

#[test]
fn a_cloned_pool_shares_its_free_lists() {
    let allocator = Arc::new(CountingAllocator::new(64));
    let pool = pool(allocator.clone());
    let other = pool.clone();

    drop(pool.reserve(128));
    let _reused = other.reserve(128);

    assert_eq!(
        allocator.count(),
        1,
        "a cloned pool did not see the released buffer"
    );
}

/// The wait belongs immediately before the charge, not merely alongside it, so an
/// allocation that would take the budget past its limit genuinely blocks until something
/// credits room back, rather than charging past the limit and moving on.
#[test]
fn an_allocation_past_the_limit_waits_for_a_dropped_frame_to_credit_room() {
    let allocator = Arc::new(CountingAllocator::new(64));
    let format = MaskFormat {
        frame_rate: None,
        width: 64,
        height: 64,
        sample: SampleFormat::U8,
        chroma: None,
    };
    let budget = FrameBudget::new(format.bytes());
    let pool = pool(allocator).with_budget(budget);

    let first = pool.alloc_mask(&format, FrameMeta::at(0));

    let (result_sender, result_receiver) = mpsc::channel();
    let waiting_pool = pool.clone();
    thread::spawn(move || {
        let second = waiting_pool.alloc_mask(&format, FrameMeta::at(1));
        result_sender.send(second).ok();
    });

    assert!(
        matches!(
            result_receiver.recv_timeout(Duration::from_millis(200)),
            Err(RecvTimeoutError::Timeout)
        ),
        "the second allocation completed before the budget had room for it"
    );

    drop(first);

    result_receiver
        .recv_timeout(Duration::from_secs(5))
        .expect("the allocation should complete once the first frame is dropped");
}

/// A released budget is a run that is over, so the frame it just let through is not charged
/// to a total nothing is ever going to credit back.
#[test]
fn a_released_budget_stops_charging_what_it_let_through() {
    let allocator = Arc::new(CountingAllocator::new(64));
    let budget = FrameBudget::new(1 << 20);
    let pool = pool(allocator).with_budget(budget.clone());
    budget.release();

    let frame = pool.alloc_frame(&frame_format(), FrameMeta::at(0));

    assert_eq!(budget.outstanding(), 0);
    drop(frame);
}

#[test]
fn a_budget_smaller_than_one_frame_still_allocates_rather_than_hanging() {
    let allocator = Arc::new(CountingAllocator::new(64));
    let budget = FrameBudget::new(1);
    let pool = pool(allocator).with_budget(budget);

    let (result_sender, result_receiver) = mpsc::channel();
    thread::spawn(move || {
        let first = pool.alloc_frame(&frame_format(), FrameMeta::at(0));
        drop(first);
        let second = pool.alloc_frame(&frame_format(), FrameMeta::at(1));
        result_sender.send(second).ok();
    });

    result_receiver
        .recv_timeout(Duration::from_secs(5))
        .expect("a budget smaller than one frame should still allocate rather than hang");
}

/// The budget fits the mask with one chroma plane, so the replacement only fits once the old
/// chroma plane is credited back.
#[test]
fn replacing_a_chroma_plane_under_a_tight_budget_completes() {
    let allocator = Arc::new(CountingAllocator::new(64));
    let format = chroma_mask_format();
    let limit = format.bytes() + format.chroma_bytes();
    let budget = FrameBudget::new(limit);
    let shared_budget = budget.clone();
    let pool = pool(allocator).with_budget(shared_budget);
    let meta = FrameMeta::at(0);
    let mask_chroma = chroma();

    let mask = pool.alloc_mask(&format, meta);

    let (result_sender, result_receiver) = mpsc::channel();
    thread::spawn(move || {
        let replaced = pool.add_chroma(mask, mask_chroma);
        result_sender.send(replaced).ok();
    });

    let replaced = result_receiver
        .recv_timeout(Duration::from_secs(5))
        .expect("replacing the chroma plane should not wait on the plane it replaces");
    let chroma_plane = replaced.chroma_plane().expect("chroma was added");

    assert_eq!(chroma_plane.dimensions(), (4, 3));
    assert_eq!(budget.outstanding(), limit);

    drop(replaced);
    assert_eq!(budget.outstanding(), 0);
}
