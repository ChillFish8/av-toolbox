use std::sync::mpsc;
use std::thread;

use crate::frame::tests::binding::{elements, launch};
use crate::test_kernels::dispatch_copy_u32;
use crate::testing::TEST_ACCELERATOR;
use crate::{Backend, BuildContext, FrameMeta, Mask, MaskFormat, SampleFormat, test_device};

const HAND_OFFS: usize = 40;
const FIRST_WRITE: u32 = 0;
const SECOND_WRITE: u32 = 1_000_000;
const WORKGROUP_X: u32 = 64;

fn mask_format() -> MaskFormat {
    MaskFormat {
        frame_rate: None,
        width: 256,
        height: 64,
        sample: SampleFormat::U8,
        chroma: None,
    }
}

fn copy_format() -> MaskFormat {
    MaskFormat {
        frame_rate: None,
        width: 128,
        height: 64,
        sample: SampleFormat::U8,
        chroma: None,
    }
}

fn write_mask(context: &BuildContext, mask: &Mask, base: u32) {
    let plane = mask.plane();
    let count = elements(plane.bytes());
    launch(context, plane.as_range(), count, base);
}

fn read_mask(context: &BuildContext, mask: &Mask) -> Vec<u32> {
    context
        .client()
        .read::<u32>(mask.plane().gpu_buffer())
        .expect("the device should hand back what it was asked for")
}

fn write_and_release(context: &BuildContext) {
    let frames = context.frame_context();
    let format = mask_format();
    let mask = frames.alloc_mask(&format, FrameMeta::at(0));
    write_mask(context, &mask, FIRST_WRITE);

    let written = read_mask(context, &mask);
    assert_eq!(written[1], FIRST_WRITE + 1);
}

fn rewrite_recycled(context: &BuildContext) -> Mask {
    let frames = context.frame_context();
    let format = mask_format();
    let mask = frames.alloc_mask(&format, FrameMeta::at(1));
    write_mask(context, &mask, SECOND_WRITE);

    mask
}

fn write_fresh(context: &BuildContext) -> Mask {
    let frames = context.frame_context();
    let format = mask_format();
    let mask = frames.alloc_mask(&format, FrameMeta::at(0));
    write_mask(context, &mask, FIRST_WRITE);

    mask
}

fn copy_mask(context: &BuildContext, source: &Mask) -> Mask {
    let frames = context.frame_context();
    let format = copy_format();
    let copy = frames.alloc_mask(&format, FrameMeta::at(0));

    let count = elements(copy.plane().bytes());
    let groups = frames.workgroups_for(count, WORKGROUP_X);
    dispatch_copy_u32(
        context.client(),
        source.plane().as_range(),
        copy.plane().as_range(),
        count as u32,
        groups,
    )
    .expect("copy dispatch should succeed");

    copy
}

fn read_then_release(
    context: &BuildContext,
    shared: Mask,
    released: mpsc::Sender<()>,
    reused: mpsc::Receiver<()>,
) -> Vec<u32> {
    let copy = copy_mask(context, &shared);
    drop(shared);
    released.send(()).ok();

    reused
        .recv()
        .expect("the buffer should be written again before the copy is read");

    read_mask(context, &copy)
}

fn reader_copies_the_first_write(context: &BuildContext) -> bool {
    thread::scope(|scope| {
        let written = scope
            .spawn(|| write_fresh(context))
            .join()
            .expect("the writer should not panic");
        let held = written.clone();

        let (released_sender, released_receiver) = mpsc::channel();
        let (reused_sender, reused_receiver) = mpsc::channel();
        let reader =
            scope.spawn(move || read_then_release(context, written, released_sender, reused_receiver));

        released_receiver
            .recv()
            .expect("the reader should let go of its clone");

        scope
            .spawn(move || drop(held))
            .join()
            .expect("the holder should not panic");

        scope
            .spawn(|| rewrite_recycled(context))
            .join()
            .expect("the second writer should not panic");
        reused_sender.send(()).ok();

        let values = reader.join().expect("the reader should not panic");

        values
            .iter()
            .enumerate()
            .all(|(index, value)| *value == FIRST_WRITE + index as u32)
    })
}

fn reader_sees_the_second_write(context: &BuildContext) -> bool {
    thread::scope(|scope| {
        scope
            .spawn(|| write_and_release(context))
            .join()
            .expect("the first writer should not panic");

        let (mask_sender, mask_receiver) = mpsc::channel();
        scope.spawn(move || {
            let mask = rewrite_recycled(context);
            mask_sender.send(mask).ok();
        });

        let reader = scope.spawn(move || {
            let mask = mask_receiver
                .recv()
                .expect("the second writer should hand its mask on");

            read_mask(context, &mask)
        });

        let values = reader.join().expect("the reader should not panic");

        values
            .iter()
            .enumerate()
            .all(|(index, value)| *value == SECOND_WRITE + index as u32)
    })
}

#[test]
fn cross_thread_write_then_read_sees_the_second_write_without_flushes() {
    let backend = Backend::open(TEST_ACCELERATOR, test_device()).expect("should open");
    let context = backend.context();

    let stale = (0..HAND_OFFS)
        .filter(|_| !reader_sees_the_second_write(context))
        .count();

    assert_eq!(stale, 0, "{stale} of {HAND_OFFS} hand-offs read stale data");
}

#[test]
fn cross_thread_read_then_reuse_preserves_the_first_write_without_flushes() {
    let backend = Backend::open(TEST_ACCELERATOR, test_device()).expect("should open");
    let context = backend.context();

    let stale = (0..HAND_OFFS)
        .filter(|_| !reader_copies_the_first_write(context))
        .count();

    assert_eq!(stale, 0, "{stale} of {HAND_OFFS} copies read reused data");
}
