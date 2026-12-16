use std::fmt;

use crate::frame::{Channel, HostItem, HostPlanes, HostStreamItem, StreamFormat, StreamItem};
use crate::memory::{DeviceRead, HostPool, RuntimeError};

/// Where one plane of one item sits in a flattened batch.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) struct PlaneShape {
    pub(crate) item: usize,
    pub(crate) channel: Channel,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) bytes: usize,
}

/// Every plane of every item of a batch, in the order they are read back.
#[derive(Debug, Clone)]
pub(crate) struct PlaneMap {
    formats: Vec<StreamFormat>,
    shapes: Vec<PlaneShape>,
}

impl PlaneMap {
    pub(crate) fn for_items(items: &[StreamItem]) -> Self {
        let mut formats = Vec::with_capacity(items.len());
        let mut shapes = Vec::new();

        for (index, item) in items.iter().enumerate() {
            let format = item.format();
            push_shapes(index, &format, &mut shapes);

            formats.push(format);
        }

        Self { formats, shapes }
    }

    pub(crate) fn shapes(&self) -> &[PlaneShape] {
        &self.shapes
    }

    #[cfg(test)]
    pub(crate) fn cut(
        &self,
        buffers: &[&[u8]],
        source: &[StreamItem],
    ) -> Result<Vec<HostItem>, RuntimeError> {
        let mut items = Vec::new();
        self.cut_into(buffers, source, &mut items)?;

        Ok(items)
    }

    /// Cuts `buffers` into one item per set of planes, reusing what `items` already holds.
    ///
    /// The buffers are checked against the map before anything is written, so `items` is left
    /// untouched when a read comes back with the wrong shape.
    pub(crate) fn cut_into(
        &self,
        buffers: &[&[u8]],
        source: &[StreamItem],
        items: &mut Vec<HostItem>,
    ) -> Result<(), RuntimeError> {
        self.check(buffers)?;
        self.reshape(source, items);

        for (shape, buffer) in self.shapes.iter().zip(buffers) {
            let plane = items[shape.item]
                .plane_mut(shape.channel)
                .expect("the map only names channels the item's format carries");

            plane.copy_from_slice(buffer);
        }

        Ok(())
    }

    /// Checks `buffers` has one slice per plane, each matching the expected byte length.
    fn check(&self, buffers: &[&[u8]]) -> Result<(), RuntimeError> {
        if buffers.len() != self.shapes.len() {
            return Err(RuntimeError::ReadShape {
                expected: self.shapes.len(),
                returned: buffers.len(),
            });
        }

        for (shape, buffer) in self.shapes.iter().zip(buffers) {
            if buffer.len() != shape.bytes {
                return Err(RuntimeError::PlaneSize {
                    item: shape.item,
                    channel: shape.channel,
                    width: shape.width,
                    height: shape.height,
                    expected: shape.bytes,
                    returned: buffer.len(),
                });
            }
        }

        Ok(())
    }

    /// Sizes `items` to hold this batch, keeping the allocations that already fit.
    fn reshape(&self, source: &[StreamItem], items: &mut Vec<HostItem>) {
        assert_eq!(
            source.len(),
            self.formats.len(),
            "a map cuts a read of the items it was built for",
        );

        items.truncate(self.formats.len());

        let landing = self.formats.iter().zip(source);
        for (item, (format, device_item)) in items.iter_mut().zip(landing.clone()) {
            let meta = device_item.meta().clone();
            item.reshape(format, meta);
        }

        for (format, device_item) in landing.skip(items.len()) {
            let planes = HostPlanes::zeroed(format);
            let meta = device_item.meta().clone();
            items.push(HostItem::new(planes, meta));
        }
    }
}

fn push_shapes(item: usize, format: &StreamFormat, shapes: &mut Vec<PlaneShape>) {
    match format {
        StreamFormat::Frames(frame) => {
            for channel in frame.channels() {
                let (width, height) = frame
                    .channel_dimensions(*channel)
                    .expect("the layout carries every channel it lists");
                let bytes = frame
                    .channel_bytes(*channel)
                    .expect("the layout carries every channel it lists");

                shapes.push(PlaneShape {
                    item,
                    channel: *channel,
                    width,
                    height,
                    bytes,
                });
            }
        },
        StreamFormat::Mask(mask) => {
            let full_bytes = mask.bytes();

            shapes.push(PlaneShape {
                item,
                channel: Channel::Y,
                width: mask.width,
                height: mask.height,
                bytes: full_bytes,
            });

            if let Some((width, height)) = mask.chroma_dimensions() {
                let bytes = mask.chroma_bytes();

                shapes.push(PlaneShape {
                    item,
                    channel: Channel::U,
                    width,
                    height,
                    bytes,
                });
            }
        },
    }
}

/// A readback in flight, with the map that cuts it back into items.
///
/// The device items stay alive here until the read completes or drops, keeping their backing
/// buffers from being recycled while the transfer is in flight.
pub struct PendingBatch {
    read: Option<DeviceRead>,
    map: PlaneMap,
    items: Vec<StreamItem>,
    host: HostPool,
}

impl PendingBatch {
    /// A batch over `read`, which covers every plane `map` names in map order.
    pub(crate) fn new(
        read: Option<DeviceRead>,
        map: PlaneMap,
        items: Vec<StreamItem>,
        host: HostPool,
    ) -> Self {
        Self {
            read,
            map,
            items,
            host,
        }
    }

    /// Blocks until the read lands, then cuts it into one item per set of planes.
    pub fn wait(self) -> Result<Vec<HostItem>, RuntimeError> {
        let mut items = Vec::new();
        self.wait_into(&mut items)?;

        Ok(items)
    }

    /// Blocks until a single-item readback lands and returns it as a [HostStreamItem].
    pub fn wait_host(mut self) -> Result<HostStreamItem, RuntimeError> {
        assert_eq!(
            self.items.len(),
            1,
            "a batch of one item lands as exactly one item",
        );

        let format = self.items[0].format();
        let meta = self.items[0].meta().clone();

        let Some(read) = self.read.take() else {
            let empty: Vec<&[u8]> = vec![&[]; format.plane_sizes().len()];
            return Ok(self.host.copy_item(format, &empty, meta));
        };

        read.finish_with(|slices| {
            self.map.check(slices)?;
            let item = self.host.copy_item(format, slices, meta);

            Ok(item)
        })
    }

    /// Waits, reusing `dst`'s allocations rather than making new ones.
    pub fn wait_into(mut self, dst: &mut Vec<HostItem>) -> Result<(), RuntimeError> {
        let Some(read) = self.read.take() else {
            dst.clear();
            return Ok(());
        };

        read.finish_with(|slices| self.map.cut_into(slices, &self.items, dst))
    }

    /// Checks whether the read has landed without blocking.
    ///
    /// Returns [TryWait::NotReady] with the same batch when the GPU has not finished copying yet.
    pub fn try_wait(self) -> Result<TryWait, RuntimeError> {
        let Some(read) = self.read.as_ref() else {
            return Ok(TryWait::Ready(Vec::new()));
        };

        if !read.is_ready()? {
            return Ok(TryWait::NotReady(self));
        }

        let landed = self.wait()?;
        Ok(TryWait::Ready(landed))
    }
}

impl Drop for PendingBatch {
    fn drop(&mut self) {
        // Retire the readback first so staging slots are released before source buffers recycle.
        drop(self.read.take());
    }
}

impl fmt::Debug for PendingBatch {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PendingBatch")
            .field("items", &self.map.formats.len())
            .field("planes", &self.map.shapes.len())
            .field("in_flight", &self.read.is_some())
            .finish_non_exhaustive()
    }
}

/// What a single poll of a [PendingBatch] found.
#[derive(Debug)]
pub enum TryWait {
    Ready(Vec<HostItem>),
    NotReady(PendingBatch),
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use av_gpu_client::GpuError;

    use super::*;
    use crate::frame::{
        ColourInfo,
        FrameFormat,
        FrameLayout,
        FrameMeta,
        MaskFormat,
        SampleFormat,
        Subsampling,
    };
    use crate::memory::{BufferPool, FakeReadback};
    use crate::testing::CountingAllocator;

    struct ScriptedReadback {
        checks: Arc<AtomicUsize>,
        drops: Arc<AtomicUsize>,
        ready_after: usize,
        fail_is_ready: bool,
        fail_finish: bool,
        buffers: Vec<Vec<u8>>,
    }

    impl Drop for ScriptedReadback {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }

    impl FakeReadback for ScriptedReadback {
        fn is_ready(&self) -> Result<bool, RuntimeError> {
            let count = self.checks.fetch_add(1, Ordering::SeqCst) + 1;
            if self.fail_is_ready {
                return Err(RuntimeError::Readback(GpuError::Backend(
                    "simulated is_ready failure".to_string(),
                )));
            }

            Ok(count >= self.ready_after)
        }

        fn finish(mut self: Box<Self>) -> Result<Vec<Vec<u8>>, RuntimeError> {
            if self.fail_finish {
                return Err(RuntimeError::Readback(GpuError::Backend(
                    "simulated finish failure".to_string(),
                )));
            }

            Ok(std::mem::take(&mut self.buffers))
        }
    }

    fn frames(width: u32, height: u32) -> StreamFormat {
        StreamFormat::Frames(FrameFormat {
            width,
            height,
            layout: FrameLayout::Yuv {
                subsampling: Subsampling::Yuv420,
            },
            sample: SampleFormat::U8,
            colour: ColourInfo::default(),
            frame_rate: None,
            field_order: None,
        })
    }

    fn mask(width: u32, height: u32) -> StreamFormat {
        StreamFormat::Mask(MaskFormat {
            frame_rate: None,
            width,
            height,
            sample: SampleFormat::U8,
            chroma: None,
        })
    }

    fn marker_of(plane: &[u8]) -> u8 {
        let marker = plane[0];
        assert!(
            plane.iter().all(|byte| *byte == marker),
            "the plane holds bytes from more than one buffer"
        );

        marker
    }

    fn pool() -> BufferPool {
        let counting = CountingAllocator::new(64);
        let allocator = Arc::new(counting);

        BufferPool::new(allocator)
    }

    fn items_of(pool: &BufferPool, formats: &[StreamFormat]) -> Vec<StreamItem> {
        formats
            .iter()
            .enumerate()
            .map(|(index, format)| {
                let meta = FrameMeta::at(index as u64);

                match format {
                    StreamFormat::Frames(frame) => StreamItem::Frame(pool.alloc_frame(frame, meta)),
                    StreamFormat::Mask(mask) => StreamItem::Mask(pool.alloc_mask(mask, meta)),
                }
            })
            .collect()
    }

    fn map_of(formats: &[StreamFormat]) -> (PlaneMap, Vec<StreamItem>) {
        let items = items_of(&pool(), formats);
        let map = PlaneMap::for_items(&items);

        (map, items)
    }

    fn batch_over(formats: &[StreamFormat]) -> PendingBatch {
        let pool = pool();
        let items = items_of(&pool, formats);
        let map = PlaneMap::for_items(&items);

        if map.shapes().is_empty() {
            return PendingBatch::new(None, map, items, HostPool::new());
        }

        let ranges: Vec<_> = map
            .shapes()
            .iter()
            .map(|shape| {
                let plane = items[shape.item]
                    .plane(shape.channel)
                    .expect("the map only names channels the item's format carries");
                (
                    plane.buffer().device_buffer().clone(),
                    plane.offset(),
                    plane.bytes(),
                )
            })
            .collect();
        let read = pool.read(&ranges).expect("fake read starts");

        PendingBatch::new(Some(read), map, items, HostPool::new())
    }

    fn scripted_batch(
        checks: &Arc<AtomicUsize>,
        drops: &Arc<AtomicUsize>,
        ready_after: usize,
        fail_is_ready: bool,
        fail_finish: bool,
        formats: &[StreamFormat],
    ) -> PendingBatch {
        let items = items_of(&pool(), formats);
        let map = PlaneMap::for_items(&items);
        let buffers = map.shapes().iter().map(|shape| vec![0_u8; shape.bytes]).collect();

        let read = ScriptedReadback {
            checks: Arc::clone(checks),
            drops: Arc::clone(drops),
            ready_after,
            fail_is_ready,
            fail_finish,
            buffers,
        };

        PendingBatch::new(
            Some(DeviceRead::Fake(Box::new(read))),
            map,
            items,
            HostPool::new(),
        )
    }

    #[test]
    fn a_batch_cuts_its_bytes_back_into_one_set_of_planes_per_item() {
        let formats = vec![frames(64, 64), mask(64, 64)];
        let (map, read) = map_of(&formats);
        let owned: Vec<Vec<u8>> = map.shapes().iter().map(|shape| vec![0_u8; shape.bytes]).collect();
        let slices: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();

        let planes = map.cut(&slices, &read).expect("the shapes came from the map");

        assert_eq!(planes.len(), 2);
        assert_eq!(planes[0].len(), 3, "a yuv frame has three planes");
        assert_eq!(planes[1].len(), 1, "a mask has one");
    }

    #[test]
    fn a_batch_rejects_a_read_that_came_back_the_wrong_shape() {
        let (map, read) = map_of(&[frames(64, 64)]);
        let bad = vec![0_u8; 10];

        let cut = map.cut(&[bad.as_slice()], &read);

        assert!(cut.is_err(), "three planes cannot be cut from one buffer");
    }

    #[test]
    fn a_batch_rejects_a_buffer_that_came_back_the_wrong_size() {
        let (map, read) = map_of(&[mask(8, 8)]);
        let bad = vec![0_u8; 63];

        let cut = map.cut(&[bad.as_slice()], &read);

        assert!(cut.is_err(), "a 64 byte mask cannot be cut from 63 bytes");
    }

    #[test]
    fn a_read_that_came_back_wrong_leaves_the_planes_it_would_have_filled_alone() {
        let (map, read) = map_of(&[frames(64, 64)]);
        let held = HostPlanes::zeroed(&mask(8, 8));
        let mut items = vec![HostItem::new(held, FrameMeta::at(4))];
        items[0].plane_mut(Channel::Y).expect("a mask carries one plane")[0] = 7;

        let bad = vec![0_u8; 10];
        let cut = map.cut_into(&[bad.as_slice()], &read, &mut items);

        assert!(cut.is_err(), "three planes cannot be cut from one buffer");
        assert_eq!(items.len(), 1);

        let plane = items[0].plane(Channel::Y).expect("a mask carries one plane");
        assert_eq!(plane.len(), 64);
        assert_eq!(plane[0], 7);
    }

    #[test]
    fn a_rejected_read_names_the_plane_that_came_back_wrong() {
        let (map, read) = map_of(&[frames(64, 64)]);
        let y = vec![0_u8; 4096];
        let u = vec![0_u8; 1024];
        let v = vec![0_u8; 99];

        let error = map
            .cut(&[y.as_slice(), u.as_slice(), v.as_slice()], &read)
            .expect_err("the V plane is short");

        assert!(error.to_string().contains("the V plane of item 0"), "{error}");
    }

    #[test]
    fn the_map_flattens_every_plane_of_every_item_in_read_order() {
        let formats = vec![frames(64, 64), mask(32, 32)];
        let (map, _read) = map_of(&formats);
        let shapes = map.shapes();

        assert_eq!(shapes.len(), 4);
        assert_eq!(
            (shapes[0].item, shapes[0].channel, shapes[0].bytes),
            (0, Channel::Y, 4096)
        );
        assert_eq!(
            (shapes[1].item, shapes[1].channel, shapes[1].bytes),
            (0, Channel::U, 1024)
        );
        assert_eq!(
            (shapes[2].item, shapes[2].channel, shapes[2].bytes),
            (0, Channel::V, 1024)
        );
        assert_eq!(
            (shapes[3].item, shapes[3].channel, shapes[3].bytes),
            (1, Channel::Y, 1024)
        );
    }

    #[test]
    fn every_plane_holds_the_buffer_the_map_placed_at_its_position() {
        let formats = vec![frames(64, 64), mask(32, 32)];
        let (map, read) = map_of(&formats);

        let owned: Vec<Vec<u8>> = map
            .shapes()
            .iter()
            .enumerate()
            .map(|(position, shape)| vec![position as u8; shape.bytes])
            .collect();
        let slices: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
        let items = map.cut(&slices, &read).expect("the shapes came from the map");

        assert_eq!(marker_of(items[0].plane(Channel::Y).expect("Y")), 0);
        assert_eq!(marker_of(items[0].plane(Channel::U).expect("U")), 1);
        assert_eq!(marker_of(items[0].plane(Channel::V).expect("V")), 2);
        assert_eq!(marker_of(items[1].plane(Channel::Y).expect("mask")), 3);
    }

    #[test]
    fn waiting_on_a_batch_puts_every_buffer_the_device_returned_in_its_own_plane() {
        let batch = batch_over(&[frames(64, 64), mask(32, 32)]);
        let items = batch.wait().expect("the fake always lands");

        assert_eq!(items.len(), 2);
        assert_eq!(marker_of(items[0].plane(Channel::U).expect("U")), 1);
        assert_eq!(marker_of(items[0].plane(Channel::V).expect("V")), 2);
        assert_eq!(marker_of(items[1].plane(Channel::Y).expect("mask")), 3);
    }

    #[test]
    fn waiting_into_planes_of_the_same_shape_keeps_their_allocations() {
        let formats = [frames(64, 64), mask(32, 32)];
        let mut items = Vec::new();

        batch_over(&formats)
            .wait_into(&mut items)
            .expect("the fake always lands");
        let before = items[0].plane(Channel::Y).expect("Y").as_ptr();

        batch_over(&formats)
            .wait_into(&mut items)
            .expect("the fake always lands");
        let after = items[0].plane(Channel::Y).expect("Y").as_ptr();

        assert_eq!(items.len(), 2);
        assert_eq!(before, after, "the luma allocation was replaced");
    }

    #[test]
    fn waiting_into_planes_of_another_shape_resizes_them() {
        let mut items = Vec::new();
        batch_over(&[frames(64, 64), mask(32, 32)])
            .wait_into(&mut items)
            .expect("the fake always lands");

        batch_over(&[mask(8, 8)])
            .wait_into(&mut items)
            .expect("the fake always lands");

        assert_eq!(items.len(), 1);
        assert_eq!(items[0].plane(Channel::Y).expect("mask").len(), 64);
    }

    #[test]
    fn trying_to_wait_lands_a_read_that_has_already_resolved() {
        let batch = batch_over(&[frames(64, 64)]);
        let landed = batch.try_wait().expect("the fake always lands");

        let TryWait::Ready(items) = landed else {
            panic!("the fake resolves on its first check");
        };
        assert_eq!(items.len(), 1);
        assert_eq!(marker_of(items[0].plane(Channel::V).expect("V")), 2);
    }

    #[test]
    fn trying_to_wait_hands_back_the_same_batch_when_the_read_has_not_landed() {
        let checks = Arc::new(AtomicUsize::new(0));
        let drops = Arc::new(AtomicUsize::new(0));
        let batch = scripted_batch(&checks, &drops, 2, false, false, &[mask(8, 8)]);

        let polled = batch.try_wait().expect("a pending read is not a failure");
        let TryWait::NotReady(batch) = polled else {
            panic!("the read does not land until its second check");
        };
        assert_eq!(checks.load(Ordering::SeqCst), 1);

        let polled = batch.try_wait().expect("second check should land");
        let TryWait::Ready(items) = polled else {
            panic!("the read should be ready on its second check");
        };
        assert_eq!(items.len(), 1);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn is_ready_errors_propagate_from_try_wait() {
        let checks = Arc::new(AtomicUsize::new(0));
        let drops = Arc::new(AtomicUsize::new(0));
        let batch = scripted_batch(&checks, &drops, 1, true, false, &[mask(8, 8)]);

        let error = batch.try_wait().expect_err("is_ready failure must propagate");
        assert!(matches!(error, RuntimeError::Readback(_)), "{error}");
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn finish_errors_propagate_from_wait() {
        let checks = Arc::new(AtomicUsize::new(0));
        let drops = Arc::new(AtomicUsize::new(0));
        let batch = scripted_batch(&checks, &drops, 1, false, true, &[mask(8, 8)]);

        let error = batch.wait().expect_err("finish failure must propagate");
        assert!(matches!(error, RuntimeError::Readback(_)), "{error}");
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn dropping_an_unfinished_batch_retires_readback_and_releases_items() {
        let checks = Arc::new(AtomicUsize::new(0));
        let drops = Arc::new(AtomicUsize::new(0));
        let batch = scripted_batch(&checks, &drops, 10, false, false, &[mask(8, 8)]);

        let TryWait::NotReady(batch) = batch.try_wait().expect("not ready") else {
            panic!("expected NotReady");
        };
        drop(batch);

        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn empty_batch_resolves_immediately_as_empty() {
        let batch = batch_over(&[]);
        let TryWait::Ready(items) = batch.try_wait().expect("empty batch is ready") else {
            panic!("empty batch should be Ready");
        };
        assert!(items.is_empty());

        let mut dst = vec![HostItem::new(HostPlanes::zeroed(&mask(8, 8)), FrameMeta::at(0))];
        batch_over(&[])
            .wait_into(&mut dst)
            .expect("empty wait_into succeeds");
        assert!(dst.is_empty());
    }

    #[test]
    fn every_landed_item_carries_the_metadata_of_the_item_it_was_read_from() {
        let batch = batch_over(&[frames(64, 64), mask(32, 32)]);
        let items = batch.wait().expect("the fake always lands");

        assert_eq!(items[0].meta().index, 0);
        assert_eq!(items[1].meta().index, 1);
    }

    #[test]
    fn wait_host_lands_single_frame_and_preserves_metadata() {
        let batch = batch_over(&[frames(64, 64)]);
        let host = batch.wait_host().expect("the fake always lands");

        assert_eq!(host.meta().index, 0);
        assert_eq!(host.format(), frames(64, 64));
    }
}
