use std::sync::Arc;

#[cfg(test)]
use crate::DeviceAllocator;
use crate::batch::{PendingBatch, PlaneMap};
#[cfg(test)]
use crate::frame::Channel;
use crate::frame::{
    Frame,
    FrameFormat,
    FrameMeta,
    HostFrameMut,
    HostMaskMut,
    HostPlanes,
    HostStreamItem,
    Mask,
    MaskChroma,
    MaskFormat,
    PlaneBuffer,
    StreamFormat,
    StreamItem,
};
use crate::memory::{BufferPool, FrameBudget, HostPool, Ring, RingSpec, RuntimeError};
use crate::{Attachments, Capabilities, MetaRecord};

/// One item to put on the device.
///
/// The format it loads as is the one its planes already carry, so a caller cannot pair a
/// `HostPlanes` with a format it disagrees with. The planes are borrowed, so a source running
/// frame after frame can refill one set rather than handing over a new one each time.
pub struct LoadItem<'a> {
    pub planes: &'a HostPlanes,
    pub meta: FrameMeta,
}

impl<'a> LoadItem<'a> {
    pub fn new(planes: &'a HostPlanes, meta: FrameMeta) -> Self {
        Self { planes, meta }
    }
}

/// What a stage is given every time it does work.
///
/// It owns the pool a stage's frames come from and answers the work sizes a kernel launch needs.
/// It is not generic over the runtime, so a stage holds its own client from build time and takes
/// this per call.
pub struct FrameContext {
    pool: BufferPool,
    host: HostPool,
    capabilities: Capabilities,
    records: Vec<MetaRecord>,
}

impl FrameContext {
    pub(crate) fn new(pool: BufferPool, capabilities: Capabilities) -> Self {
        Self {
            pool,
            host: HostPool::new(),
            capabilities,
            records: Vec::new(),
        }
    }

    /// Starts a record of `kind`, placed in the stream after the frames this call returns.
    ///
    /// `kind` must be non-empty, use only lowercase letters, digits and underscores, and not be `frame`.
    ///
    /// Only a source's `next` and a stage's `process`, `select`, `consume` or `end_of_stream` may start one.
    /// A record started anywhere else, such as in `start_of_stream` or `consume_record`, fails the run.
    pub fn record(&mut self, kind: &str) -> &mut Attachments {
        debug_assert!(
            MetaRecord::check_kind(kind).is_ok(),
            "a record kind must be well formed"
        );

        let record = MetaRecord::new(kind);
        self.records.push(record);

        let started = self.records.last_mut().expect("a record was just pushed");

        started.attachments_mut()
    }

    /// Hands back every record started since the last call, in the order they were started.
    ///
    /// This is for the runtime, which places the records in the stream after the call that made them.
    pub fn take_records(&mut self) -> Vec<MetaRecord> {
        std::mem::take(&mut self.records)
    }

    /// Places `record` as if a stage had started it, without checking its kind.
    #[cfg(any(test, feature = "test-support"))]
    pub fn push_record_unchecked(&mut self, record: MetaRecord) {
        self.records.push(record);
    }

    /// A context over a fake allocator, for tests that need no device.
    #[cfg(test)]
    fn for_testing(allocator: Arc<dyn DeviceAllocator>, capabilities: Capabilities) -> Self {
        let pool = BufferPool::new(allocator);

        Self::new(pool, capabilities)
    }

    /// This context, charging every frame shaped allocation on either side to `budget`.
    ///
    /// An allocation waits until `budget` has room for it.
    pub fn with_budget(mut self, budget: Arc<FrameBudget>) -> Self {
        self.host = self.host.with_budget(budget.clone());
        self.pool = self.pool.with_budget(budget);
        self
    }

    /// This context, charging every frame shaped allocation on either side to `budget` without
    /// ever waiting for room.
    ///
    /// Another context waiting on the same `budget` is held back by what this one has charged.
    pub fn with_charged_budget(mut self, budget: Arc<FrameBudget>) -> Self {
        self.host = self.host.with_charged_budget(budget.clone());
        self.pool = self.pool.with_charged_budget(budget);
        self
    }

    /// The budget this context charges its allocations to, if it has one.
    pub fn budget(&self) -> Option<&Arc<FrameBudget>> {
        self.pool.budget()
    }

    #[cfg(test)]
    pub(crate) fn host_free_buffers(&self) -> usize {
        self.host.free_buffers()
    }

    /// A frame of `format`, carrying `meta`.
    ///
    /// Its planes are recycled memory holding an earlier frame's samples, so a stage that writes
    /// only some of them has to copy the rest from its input.
    pub fn alloc_frame(&self, format: &FrameFormat, meta: FrameMeta) -> Frame {
        self.pool.alloc_frame(format, meta)
    }

    /// A fresh frame in the same format as `frame`, carrying `meta`.
    ///
    /// The metadata is given rather than copied, because a stage that emits more or fewer frames
    /// than it consumes has no business inheriting its input's place in the stream. Its planes are
    /// recycled memory holding an earlier frame's samples, so a stage that writes only some of them
    /// has to copy the rest from its input.
    pub fn alloc_like(&self, frame: &Frame, meta: FrameMeta) -> Frame {
        self.pool.alloc_like(frame, meta)
    }

    /// A mask of `format`, carrying `meta`.
    ///
    /// Its buffer is recycled memory holding an earlier mask's samples, so a stage that writes only
    /// part of it has to fill the rest.
    pub fn alloc_mask(&self, format: &MaskFormat, meta: FrameMeta) -> Mask {
        self.pool.alloc_mask(format, meta)
    }

    /// `mask` carrying a chroma plane shaped by `chroma`, beside the full plane it already has.
    ///
    /// The chroma plane is recycled memory holding an earlier mask's samples, so the caller has to
    /// fill it.
    pub fn add_chroma(&self, mask: Mask, chroma: MaskChroma) -> Mask {
        self.pool.add_chroma(mask, chroma)
    }

    /// A writable host frame of `format`, carrying `meta`, charged to this context's budget.
    ///
    /// Its planes are recycled memory holding an earlier frame's samples, so a stage that writes
    /// only some of them has to fill the rest.
    pub fn alloc_host_frame(&self, format: &FrameFormat, meta: FrameMeta) -> HostFrameMut {
        self.host.alloc_frame(format, meta)
    }

    /// A writable host mask of `format`, carrying `meta`, charged to this context's budget.
    pub fn alloc_host_mask(&self, format: &MaskFormat, meta: FrameMeta) -> HostMaskMut {
        self.host.alloc_mask(format, meta)
    }

    /// Uploads every plane of every item and returns them as device items.
    ///
    /// A frame and a mask may sit in the same batch, because a mask is the same machinery with
    /// fewer planes.
    pub fn load(&self, items: &[LoadItem<'_>]) -> Result<Vec<StreamItem>, RuntimeError> {
        let mut loaded = Vec::with_capacity(items.len());
        for (item, entry) in items.iter().enumerate() {
            let stream_item = match entry.planes.format() {
                StreamFormat::Frames(format) => {
                    let frame = self
                        .pool
                        .load_frame(item, format, entry.planes, entry.meta.clone())?;

                    StreamItem::from(frame)
                },
                StreamFormat::Mask(format) => {
                    let mask = self
                        .pool
                        .load_mask(item, format, entry.planes, entry.meta.clone())?;

                    StreamItem::from(mask)
                },
            };

            loaded.push(stream_item);
        }

        Ok(loaded)
    }

    /// The batch of one: loads `item` and hands back the single result.
    ///
    /// This carries no upload logic of its own, so a fix to
    /// [FrameContext::load](crate::FrameContext::load) never has a second copy left behind here
    /// to drift from it.
    pub fn load_one(&self, item: &LoadItem<'_>) -> Result<StreamItem, RuntimeError> {
        let loaded = self.load(std::slice::from_ref(item))?;

        Ok(loaded
            .into_iter()
            .next()
            .expect("a batch of one item returns exactly one item"))
    }

    /// Starts reading every plane of every item back from the device.
    ///
    /// The items stay alive inside the returned [PendingBatch] until the read completes or drops,
    /// preventing their backing buffers from recycling while the transfer is in flight.
    pub fn unload(&self, items: Vec<StreamItem>) -> Result<PendingBatch, RuntimeError> {
        let map = PlaneMap::for_items(&items);
        if map.shapes().is_empty() {
            return Ok(PendingBatch::new(None, map, items, self.host.clone()));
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
        let read = self.pool.read(&ranges)?;

        Ok(PendingBatch::new(Some(read), map, items, self.host.clone()))
    }

    /// The batch of one: unloads `item` and hands back the single result.
    pub fn unload_one(&self, item: StreamItem) -> Result<PendingBatch, RuntimeError> {
        self.unload(vec![item])
    }

    /// Uploads a host item as a device item in the same place in the stream.
    pub fn load_host(&self, item: &HostStreamItem) -> Result<StreamItem, RuntimeError> {
        let meta = item.meta().clone();

        match item.format() {
            StreamFormat::Frames(format) => {
                let frame = self.pool.load_frame_from(0, &format, item, meta)?;

                Ok(StreamItem::Frame(frame))
            },
            StreamFormat::Mask(format) => {
                let mask = self.pool.load_mask_from(0, &format, item, meta)?;

                Ok(StreamItem::Mask(mask))
            },
        }
    }

    /// Reads a device item back as a host item in the same place in the stream, waiting for it to
    /// land.
    pub fn unload_host(&self, item: StreamItem) -> Result<HostStreamItem, RuntimeError> {
        self.unload_one(item)?.wait_host()
    }

    /// Memory for one step's working set, returned to the pool when it drops.
    ///
    /// It arrives holding whatever was last written there, so read nothing from it that this step
    /// has not written.
    pub fn scratch(&self, bytes: usize) -> PlaneBuffer {
        self.pool.scratch(bytes)
    }

    pub fn ring(&self, spec: RingSpec) -> Ring {
        self.pool.ring(spec)
    }

    pub const fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }

    /// Computes workgroup counts covering `elements` with `workgroup_x` threads per group,
    /// spreading across Y and Z when needed to stay within this device's limits.
    pub fn workgroups_for(&self, elements: usize, workgroup_x: u32) -> [u32; 3] {
        workgroups_1d(elements, workgroup_x, self.capabilities.max_workgroups)
    }

    /// Computes 2D workgroup counts covering `width` by `height` for a kernel with `workgroup`.
    pub fn workgroups_2d(&self, width: u32, height: u32, workgroup: [u32; 3]) -> [u32; 3] {
        workgroups_2d(width, height, workgroup)
    }

    /// Computes 3D workgroup counts covering `width`, `height`, and `depth` for `workgroup`.
    pub fn workgroups_3d(&self, width: u32, height: u32, depth: u32, workgroup: [u32; 3]) -> [u32; 3] {
        workgroups_3d(width, height, depth, workgroup)
    }
}

/// Spreads `groups` workgroups across `[x, y, z]` without exceeding `max_workgroups`.
///
/// Returns `[0, 0, 0]` when `groups` is zero.
pub fn spread_workgroups(groups: u64, max_workgroups: [u32; 3]) -> [u32; 3] {
    if groups == 0 {
        return [0, 0, 0];
    }

    let max_x = u64::from(max_workgroups[0].max(1));
    let max_y = u64::from(max_workgroups[1].max(1));
    let max_z = u64::from(max_workgroups[2].max(1));

    let x = groups.min(max_x);
    let rows = groups.div_ceil(x);
    let y = rows.min(max_y).max(1);
    let layers = groups.div_ceil(x.saturating_mul(y).max(1));
    let z = layers.min(max_z).max(1);

    [x as u32, y as u32, z as u32]
}

/// Computes workgroup counts covering `elements` with `workgroup_x` threads per workgroup.
///
/// Returns `[0, 0, 0]` when `elements` is zero.
pub fn workgroups_1d(elements: usize, workgroup_x: u32, max_workgroups: [u32; 3]) -> [u32; 3] {
    if elements == 0 {
        return [0, 0, 0];
    }

    debug_assert!(workgroup_x > 0, "workgroup_x must be positive");
    let groups = (elements as u64).div_ceil(u64::from(workgroup_x));
    spread_workgroups(groups, max_workgroups)
}

/// Computes 2D workgroup counts covering `width` by `height` for `workgroup`.
pub fn workgroups_2d(width: u32, height: u32, workgroup: [u32; 3]) -> [u32; 3] {
    if width == 0 || height == 0 {
        return [0, 0, 0];
    }

    debug_assert!(
        workgroup[0] > 0 && workgroup[1] > 0,
        "2D workgroup dimensions must be positive"
    );
    [width.div_ceil(workgroup[0]), height.div_ceil(workgroup[1]), 1]
}

/// Computes 3D workgroup counts covering `width`, `height`, and `depth` for `workgroup`.
pub fn workgroups_3d(width: u32, height: u32, depth: u32, workgroup: [u32; 3]) -> [u32; 3] {
    if width == 0 || height == 0 || depth == 0 {
        return [0, 0, 0];
    }

    debug_assert!(
        workgroup[0] > 0 && workgroup[1] > 0 && workgroup[2] > 0,
        "3D workgroup dimensions must be positive"
    );
    [
        width.div_ceil(workgroup[0]),
        height.div_ceil(workgroup[1]),
        depth.div_ceil(workgroup[2]),
    ]
}

/// A context has to move into whichever worker thread runs its stage.
const _: () = {
    const fn assert_send<T: Send>() {}
    assert_send::<FrameContext>();
};

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::testing::CountingAllocator;
    use crate::{
        Accelerator,
        Attachments,
        ChromaLocation,
        ColourInfo,
        FrameBudget,
        FrameLayout,
        FrameRate,
        HostStreamItem,
        LayerId,
        MetaRecord,
        MetaValue,
        Provided,
        SampleFormat,
        Subsampling,
        default_accelerators,
    };

    /// A provided store holding `chunk` for layer 0.
    fn layer_zero(chunk: u64) -> Provided {
        let mut provided = Provided::new();
        provided.set(LayerId(0), chunk);

        provided
    }

    fn any_accelerator() -> Accelerator {
        default_accelerators()[0]
    }

    fn capabilities() -> Capabilities {
        Capabilities::builder(any_accelerator())
            .subgroup_size(16)
            .max_workgroup_invocations(1024)
            .max_workgroups([65535, 65535, 65535])
            .build()
    }

    fn tight_capabilities() -> Capabilities {
        Capabilities::builder(any_accelerator())
            .subgroup_size(16)
            .max_workgroup_invocations(1024)
            .max_workgroups([4, 4, 4])
            .build()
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

    fn mask_format() -> MaskFormat {
        MaskFormat {
            frame_rate: None,
            width: 64,
            height: 64,
            sample: SampleFormat::U8,
            chroma: None,
        }
    }

    fn masks_format() -> StreamFormat {
        StreamFormat::Mask(mask_format())
    }

    #[test]
    fn a_context_hands_out_frames_from_its_pool() {
        let allocator = Arc::new(CountingAllocator::new(64));
        let context = FrameContext::for_testing(allocator.clone(), capabilities());

        let frame = context.alloc_frame(&frame_format(), FrameMeta::at(7));

        assert_eq!(frame.meta().index, 7);
        assert_eq!(allocator.count(), 3, "one per plane of a yuv frame");
    }

    /// The carried-forward defect: a stage that is not one frame in, one frame out must not
    /// inherit the index of the frame it was given.
    #[test]
    fn alloc_like_takes_the_metadata_it_is_given() {
        let allocator = Arc::new(CountingAllocator::new(64));
        let context = FrameContext::for_testing(allocator, capabilities());
        let source = context.alloc_frame(&frame_format(), FrameMeta::at(3));

        let derived = context.alloc_like(&source, FrameMeta::at(100));

        assert_eq!(derived.format(), source.format());
        assert_eq!(derived.meta().index, 100);
    }

    #[test]
    fn loading_a_batch_uploads_every_plane_of_every_item() {
        let allocator = Arc::new(CountingAllocator::new(64));
        let context = FrameContext::for_testing(allocator.clone(), capabilities());
        let frame_planes = HostPlanes::zeroed(&frames_format());
        let mask_planes = HostPlanes::zeroed(&masks_format());
        let items = vec![
            LoadItem::new(&frame_planes, FrameMeta::at(0)),
            LoadItem::new(&mask_planes, FrameMeta::at(1)),
        ];

        let loaded = context.load(&items).expect("should load");

        assert_eq!(loaded.len(), 2);
        assert_eq!(
            allocator.count(),
            4,
            "three planes for the frame, one for the mask"
        );
    }

    #[test]
    fn load_one_is_the_batch_of_one() {
        let allocator = Arc::new(CountingAllocator::new(64));
        let context = FrameContext::for_testing(allocator.clone(), capabilities());
        let planes = HostPlanes::zeroed(&frames_format());
        let item = LoadItem {
            planes: &planes,
            meta: FrameMeta::at(4),
        };

        let one = context.load_one(&item).expect("should load");

        assert_eq!(
            allocator.count(),
            3,
            "one reservation per plane, the same as the batch"
        );
        assert_eq!(one.as_frame().expect("a frame went in").meta().index, 4);
    }

    /// The chroma planes are the same size at 4:2:0, so only which bytes went where tells a
    /// correct load from one that swapped U and V.
    #[test]
    fn loading_a_frame_uploads_each_plane_of_its_own_bytes() {
        let allocator = Arc::new(CountingAllocator::new(64));
        let context = FrameContext::for_testing(allocator.clone(), capabilities());
        let mut planes = HostPlanes::zeroed(&frames_format());
        planes.plane_mut(Channel::U).expect("carries chroma").fill(11);
        planes.plane_mut(Channel::V).expect("carries chroma").fill(22);
        let item = LoadItem::new(&planes, FrameMeta::at(0));

        context.load_one(&item).expect("should load");

        let uploads = allocator.uploads();
        assert!(
            uploads[1].iter().all(|&byte| byte == 11),
            "the U plane did not carry the bytes given for U"
        );
        assert!(
            uploads[2].iter().all(|&byte| byte == 22),
            "the V plane did not carry the bytes given for V"
        );
    }

    /// Which read position a plane came from, given every buffer is filled with its own position.
    fn marker_of(plane: &[u8]) -> u8 {
        let marker = plane[0];
        assert!(
            plane.iter().all(|byte| *byte == marker),
            "the plane holds bytes from more than one buffer"
        );

        marker
    }

    #[test]
    fn unloading_a_batch_returns_one_set_of_planes_per_item() {
        let allocator = Arc::new(CountingAllocator::new(64));
        let context = FrameContext::for_testing(allocator, capabilities());
        let items = vec![
            StreamItem::Frame(context.alloc_frame(&frame_format(), FrameMeta::at(0))),
            StreamItem::Mask(context.alloc_mask(&mask_format(), FrameMeta::at(1))),
        ];

        let landed = context
            .unload(items)
            .expect("the fake starts")
            .wait()
            .expect("the fake lands");

        assert_eq!(landed.len(), 2);
        assert_eq!(landed[0].len(), 3);
        assert_eq!(landed[1].len(), 1);
    }

    #[test]
    fn unload_one_is_the_batch_of_one() {
        let allocator = Arc::new(CountingAllocator::new(64));
        let context = FrameContext::for_testing(allocator, capabilities());
        let mask = context.alloc_mask(&mask_format(), FrameMeta::at(2));

        let landed = context
            .unload_one(StreamItem::Mask(mask))
            .expect("the fake starts")
            .wait()
            .expect("the fake lands");

        assert_eq!(landed.len(), 1);
        assert_eq!(landed[0].len(), 1);
    }

    /// The mask is sized to match the frame's chroma planes, so three of the four buffers this
    /// reads back are the same size. Only which bytes came back for which plane can tell a read
    /// built from the map's own order from one that flattened items by a second, independent walk
    /// and lost track of it.
    #[test]
    fn unloading_pulls_each_planes_handle_from_the_map_that_will_cut_it_apart() {
        let allocator = Arc::new(CountingAllocator::new(64));
        let context = FrameContext::for_testing(allocator, capabilities());
        let smaller_mask = MaskFormat {
            frame_rate: None,
            width: 32,
            height: 32,
            sample: SampleFormat::U8,
            chroma: None,
        };
        let items = vec![
            StreamItem::Frame(context.alloc_frame(&frame_format(), FrameMeta::at(0))),
            StreamItem::Mask(context.alloc_mask(&smaller_mask, FrameMeta::at(1))),
        ];

        let landed = context
            .unload(items)
            .expect("the fake starts")
            .wait()
            .expect("the fake lands");

        let luma = landed[0].plane(Channel::Y).expect("a yuv frame carries luma");
        let blue = landed[0].plane(Channel::U).expect("a yuv frame carries U");
        let red = landed[0].plane(Channel::V).expect("a yuv frame carries V");
        let mask_plane = landed[1].plane(Channel::Y).expect("a mask carries one plane");

        assert_eq!(marker_of(luma), 0);
        assert_eq!(marker_of(blue), 1);
        assert_eq!(marker_of(red), 2, "V holds the buffer read for U");
        assert_eq!(
            marker_of(mask_plane),
            3,
            "the mask holds a buffer read for the frame"
        );
    }

    /// The pool hands a released buffer straight to the next caller wanting that size, so a batch
    /// that let go of its items would have the next frame reading over the memory it is about to
    /// copy from.
    #[test]
    fn a_batch_in_flight_holds_on_to_the_memory_it_is_going_to_read() {
        let allocator = Arc::new(CountingAllocator::new(64));
        let context = FrameContext::for_testing(allocator.clone(), capabilities());
        let frame = context.alloc_frame(&frame_format(), FrameMeta::at(0));

        let batch = context
            .unload_one(StreamItem::Frame(frame))
            .expect("the fake starts");
        let _next = context.alloc_frame(&frame_format(), FrameMeta::at(1));

        assert_eq!(
            allocator.count(),
            6,
            "the frame being read back was recycled into the next frame"
        );
        drop(batch);
    }

    /// A sink needs each frame's place in the stream to hand a muxer a timestamp, so the batch
    /// carries it rather than leaving the caller a list to keep in step.
    #[test]
    fn a_landed_batch_carries_the_metadata_of_every_item_it_read() {
        let allocator = Arc::new(CountingAllocator::new(64));
        let context = FrameContext::for_testing(allocator, capabilities());
        let stamped = FrameMeta {
            index: 12,
            timestamp: Some(Duration::from_millis(500)),
            provided: Default::default(),
            attachments: Attachments::new(),
        };
        let items = vec![
            StreamItem::Frame(context.alloc_frame(&frame_format(), stamped.clone())),
            StreamItem::Mask(context.alloc_mask(&mask_format(), FrameMeta::at(13))),
        ];

        let landed = context
            .unload(items)
            .expect("the fake starts")
            .wait()
            .expect("the fake lands");

        assert_eq!(landed[0].meta(), &stamped);
        assert_eq!(landed[1].meta().index, 13);
    }

    #[test]
    fn a_landed_batch_carries_the_attachments_of_every_item_it_read() {
        let allocator = Arc::new(CountingAllocator::new(64));
        let context = FrameContext::for_testing(allocator, capabilities());
        let mut stamped = FrameMeta::at(12);
        stamped.attach("score", MetaValue::Float(0.5));
        stamped.attachments.stamp("filter.measure");
        let items = vec![StreamItem::Frame(
            context.alloc_frame(&frame_format(), stamped.clone()),
        )];

        let landed = context
            .unload(items)
            .expect("the fake starts")
            .wait()
            .expect("the fake lands");

        assert_eq!(landed[0].meta(), &stamped);
    }

    #[test]
    fn workgroups_for_returns_zero_for_empty_input() {
        let context = FrameContext::for_testing(Arc::new(CountingAllocator::new(64)), tight_capabilities());

        assert_eq!(context.workgroups_for(0, 256), [0, 0, 0]);
        assert_eq!(workgroups_2d(0, 10, [16, 16, 1]), [0, 0, 0]);
        assert_eq!(workgroups_3d(10, 0, 2, [8, 8, 1]), [0, 0, 0]);
    }

    #[test]
    fn workgroups_for_covers_every_sample_within_limits() {
        let allocator = Arc::new(CountingAllocator::new(64));
        let context = FrameContext::for_testing(allocator, tight_capabilities());

        for samples in [1, 1000, 256 * 5, 256 * 17, 256 * 64] {
            let [x, y, z] = context.workgroups_for(samples, 256);

            assert!(x <= 4 && y <= 4 && z <= 4, "{samples} samples ran past a limit");
            assert!(
                (x * y * z) as usize * 256 >= samples,
                "{samples} samples were not covered by {x}x{y}x{z}",
            );
        }
    }

    #[test]
    fn workgroups_for_spreads_across_axes_when_limits_are_exceeded() {
        let allocator = Arc::new(CountingAllocator::new(64));
        let context = FrameContext::for_testing(allocator, tight_capabilities());

        assert_eq!(context.workgroups_for(1000, 256), [4, 1, 1]);
        assert_eq!(context.workgroups_for(256 * 6, 256), [4, 2, 1]);
        assert_eq!(context.workgroups_for(256 * 20, 256), [4, 4, 2]);
    }

    #[test]
    fn workgroups_2d_and_3d_round_up_per_axis() {
        let context = FrameContext::for_testing(Arc::new(CountingAllocator::new(64)), capabilities());

        assert_eq!(context.workgroups_2d(32, 32, [16, 16, 1]), [2, 2, 1]);
        assert_eq!(context.workgroups_2d(33, 17, [16, 16, 1]), [3, 2, 1]);
        assert_eq!(context.workgroups_3d(33, 17, 5, [16, 8, 2]), [3, 3, 3]);
    }

    #[test]
    fn a_host_frame_from_a_budgeted_context_is_charged() {
        let budget = FrameBudget::new(1 << 20);
        let allocator = Arc::new(CountingAllocator::new(64));
        let context = FrameContext::for_testing(allocator, capabilities()).with_budget(budget.clone());

        let frame = context.alloc_host_frame(&frame_format(), FrameMeta::at(0));

        assert_eq!(budget.outstanding(), frame_format().total_bytes());
        drop(frame);
        assert_eq!(budget.outstanding(), 0);
    }

    #[test]
    fn a_host_frame_uploads_each_plane_in_channel_order_and_keeps_its_place() {
        let allocator = Arc::new(CountingAllocator::new(64));
        let context = FrameContext::for_testing(allocator.clone(), capabilities());
        let stamped = FrameMeta {
            index: 12,
            provided: layer_zero(3),
            timestamp: Some(Duration::from_millis(40)),
            attachments: Attachments::new(),
        };

        let mut frame = context.alloc_host_frame(&frame_format(), stamped.clone());
        for (value, channel) in [Channel::Y, Channel::U, Channel::V].into_iter().enumerate() {
            frame.plane_mut(channel).expect("carried").fill(value as u8 + 1);
        }

        let loaded = context
            .load_host(&HostStreamItem::Frame(frame.freeze()))
            .expect("the fake uploads");

        assert_eq!(loaded.meta(), &stamped);
        assert_eq!(loaded.format(), StreamFormat::Frames(frame_format()));
        let uploads = allocator.uploads();
        assert_eq!(uploads.len(), 3);
        assert!(uploads[0].iter().all(|&byte| byte == 1));
        assert!(uploads[1].iter().all(|&byte| byte == 2));
        assert!(uploads[2].iter().all(|&byte| byte == 3));
    }

    #[test]
    fn a_host_frame_with_attachments_keeps_them_once_loaded() {
        let allocator = Arc::new(CountingAllocator::new(64));
        let context = FrameContext::for_testing(allocator, capabilities());
        let mut attachments = Attachments::new();
        attachments.attach("scene", MetaValue::Bool(true));
        attachments.stamp("filter.scenes");
        let stamped = FrameMeta {
            index: 6,
            provided: layer_zero(1),
            timestamp: None,
            attachments,
        };

        let frame = context.alloc_host_frame(&frame_format(), stamped.clone());
        let loaded = context
            .load_host(&HostStreamItem::Frame(frame.freeze()))
            .expect("the fake uploads");

        assert_eq!(loaded.meta(), &stamped);
    }

    #[test]
    fn a_host_mask_uploads_as_a_device_mask() {
        let allocator = Arc::new(CountingAllocator::new(64));
        let context = FrameContext::for_testing(allocator, capabilities());
        let mask = context.alloc_host_mask(&mask_format(), FrameMeta::at(5)).freeze();

        let loaded = context
            .load_host(&HostStreamItem::Mask(mask))
            .expect("the fake uploads");

        assert!(loaded.is_mask());
        assert_eq!(loaded.meta().index, 5);
    }

    #[test]
    fn an_unloaded_frame_lands_as_a_host_frame_in_the_same_place() {
        let allocator = Arc::new(CountingAllocator::new(64));
        let context = FrameContext::for_testing(allocator, capabilities());
        let stamped = FrameMeta::at(8).with_provided(LayerId(0), 2_u64);
        let frame = context.alloc_frame(&frame_format(), stamped.clone());

        let landed = context
            .unload_host(StreamItem::Frame(frame))
            .expect("the fake lands");

        assert_eq!(landed.meta(), &stamped);
        assert_eq!(landed.format(), StreamFormat::Frames(frame_format()));
        let frame = landed.into_frame().expect("a frame");
        assert!(
            frame
                .plane(Channel::Y)
                .expect("luma")
                .bytes()
                .iter()
                .all(|&byte| byte == 0)
        );
        assert!(
            frame
                .plane(Channel::U)
                .expect("chroma")
                .bytes()
                .iter()
                .all(|&byte| byte == 1)
        );
        assert!(
            frame
                .plane(Channel::V)
                .expect("chroma")
                .bytes()
                .iter()
                .all(|&byte| byte == 2)
        );
    }

    #[test]
    fn unloaded_frames_recycle_their_buffers_through_the_host_pool() {
        let allocator = Arc::new(CountingAllocator::new(64));
        let context = FrameContext::for_testing(allocator, capabilities());
        let mut first_luma_ptr = None;

        for index in 0..100 {
            let frame = context.alloc_frame(&frame_format(), FrameMeta::at(index));
            let landed = context
                .unload_host(StreamItem::Frame(frame))
                .expect("the fake lands");
            let host_frame = landed.into_frame().expect("a frame came back");
            let luma_ptr = host_frame.plane(Channel::Y).expect("luma").bytes().as_ptr();

            match first_luma_ptr {
                Some(expected) => assert_eq!(luma_ptr, expected),
                None => first_luma_ptr = Some(luma_ptr),
            }

            drop(host_frame);
        }

        assert_eq!(context.host.free_buffers(), 3);
    }

    #[test]
    fn a_reserved_host_frame_is_still_recycled_after_unloads() {
        let allocator = Arc::new(CountingAllocator::new(64));
        let context = FrameContext::for_testing(allocator, capabilities());
        let frame = context.alloc_frame(&frame_format(), FrameMeta::at(0));
        let landed = context
            .unload_host(StreamItem::Frame(frame))
            .expect("the fake lands");
        drop(landed);

        let reserved = context.alloc_host_frame(&frame_format(), FrameMeta::at(1));
        let address = reserved.plane(Channel::Y).expect("luma").bytes().as_ptr();
        drop(reserved);

        let recycled = context.alloc_host_frame(&frame_format(), FrameMeta::at(2));
        let recycled_address = recycled.plane(Channel::Y).expect("luma").bytes().as_ptr();
        assert_eq!(recycled_address, address);
        assert_eq!(context.host.free_buffers(), 0);
    }

    #[test]
    fn an_unloaded_mask_lands_as_a_host_mask() {
        let allocator = Arc::new(CountingAllocator::new(64));
        let context = FrameContext::for_testing(allocator, capabilities());
        let mask = context.alloc_mask(&mask_format(), FrameMeta::at(1));

        let landed = context
            .unload_host(StreamItem::Mask(mask))
            .expect("the fake lands");

        assert!(landed.is_mask());
        assert_eq!(landed.meta().index, 1);
    }

    fn chroma() -> MaskChroma {
        MaskChroma {
            subsampling: Subsampling::Yuv420,
            location: ChromaLocation::Left,
        }
    }

    fn chroma_mask_format() -> MaskFormat {
        let mask_chroma = chroma();

        MaskFormat {
            frame_rate: None,
            width: 7,
            height: 5,
            sample: SampleFormat::U8,
            chroma: Some(mask_chroma),
        }
    }

    fn counting_context() -> (Arc<CountingAllocator>, FrameContext) {
        let allocator = Arc::new(CountingAllocator::new(64));
        let shared = allocator.clone();
        let table = capabilities();
        let context = FrameContext::for_testing(shared, table);

        (allocator, context)
    }

    #[test]
    fn adding_chroma_to_a_mask_keeps_its_full_plane_and_adds_a_chroma_plane() {
        let (allocator, context) = counting_context();
        let base = chroma_mask_format();
        let plain = MaskFormat { chroma: None, ..base };
        let meta = FrameMeta::at(2);
        let mask_chroma = chroma();

        let mask = context.alloc_mask(&plain, meta);
        let full = mask.plane().clone();
        let with_chroma = context.add_chroma(mask, mask_chroma);
        let chroma_plane = with_chroma.chroma_plane().expect("chroma was added");

        let kept = with_chroma.plane().buffer();
        let original = full.buffer();

        assert_eq!(allocator.requests(), vec![35, 12]);
        assert!(std::ptr::eq(kept, original), "the full plane was replaced");
        assert_eq!(chroma_plane.dimensions(), (4, 3));
        assert_eq!(with_chroma.format().chroma, Some(mask_chroma));
        assert_eq!(with_chroma.meta().index, 2);
    }

    #[test]
    fn a_mask_given_chroma_keeps_its_rate() {
        let (_allocator, context) = counting_context();
        let rate = FrameRate::new(24000, 1001);
        let plain = MaskFormat {
            frame_rate: rate,
            chroma: None,
            ..chroma_mask_format()
        };

        let mask = context.alloc_mask(&plain, FrameMeta::at(0));
        let with_chroma = context.add_chroma(mask, chroma());

        assert_eq!(with_chroma.format().frame_rate, rate);
    }

    #[test]
    fn loading_a_batch_of_chroma_masks_uploads_both_planes_of_each() {
        let (allocator, context) = counting_context();
        let mask_format = chroma_mask_format();
        let format = StreamFormat::Mask(mask_format);
        let first = HostPlanes::zeroed(&format);
        let second = HostPlanes::zeroed(&format);
        let first_meta = FrameMeta::at(0);
        let second_meta = FrameMeta::at(1);
        let items = vec![
            LoadItem::new(&first, first_meta),
            LoadItem::new(&second, second_meta),
        ];

        let loaded = context.load(&items).expect("should load");

        assert_eq!(allocator.requests(), vec![35, 12, 35, 12]);
        for item in &loaded {
            let mask = item.as_mask().expect("a mask went in");
            let chroma_plane = mask.chroma_plane().expect("the format carries chroma");

            assert_eq!(chroma_plane.dimensions(), (4, 3));
        }
    }

    #[test]
    fn unloading_a_chroma_mask_reads_back_both_planes() {
        let (_, context) = counting_context();
        let format = chroma_mask_format();
        let first_meta = FrameMeta::at(0);
        let second_meta = FrameMeta::at(1);
        let first = context.alloc_mask(&format, first_meta);
        let second = context.alloc_mask(&format, second_meta);
        let items = vec![StreamItem::Mask(first), StreamItem::Mask(second)];

        let landed = context
            .unload(items)
            .expect("the fake starts")
            .wait()
            .expect("the fake lands");

        for (index, item) in landed.iter().enumerate() {
            let full = item.plane(Channel::Y).expect("a mask carries its full plane");
            let chroma_plane = item.plane(Channel::U).expect("the format carries chroma");
            let full_marker = index as u8 * 2;

            assert_eq!(item.len(), 2);
            assert_eq!(chroma_plane.len(), 12);
            assert_eq!(marker_of(full), full_marker);
            assert_eq!(marker_of(chroma_plane), full_marker + 1);
        }
    }

    #[test]
    fn an_unloaded_chroma_mask_lands_as_a_host_mask_carrying_both_planes() {
        let (_, context) = counting_context();
        let format = chroma_mask_format();
        let meta = FrameMeta::at(1);
        let mask = context.alloc_mask(&format, meta);

        let landed = context
            .unload_host(StreamItem::Mask(mask))
            .expect("the fake lands");
        let host_mask = landed.into_mask().expect("a mask");
        let full = host_mask.plane().bytes();
        let chroma_plane = host_mask.chroma_plane().expect("the format carries chroma");

        assert_eq!(host_mask.format(), &format);
        assert_eq!((chroma_plane.width(), chroma_plane.height()), (4, 3));
        assert!(full.iter().all(|&byte| byte == 0));
        assert!(chroma_plane.bytes().iter().all(|&byte| byte == 1));
    }

    #[test]
    fn a_host_mask_with_chroma_uploads_both_planes() {
        let (allocator, context) = counting_context();
        let format = chroma_mask_format();
        let meta = FrameMeta::at(5);
        let mut mask = context.alloc_host_mask(&format, meta);
        mask.plane_mut().fill(3);
        mask.chroma_plane_mut()
            .expect("the format carries chroma")
            .fill(8);
        let frozen = mask.freeze();
        let item = HostStreamItem::Mask(frozen);

        let loaded = context.load_host(&item).expect("the fake uploads");

        assert_eq!(allocator.uploads(), vec![vec![3; 35], vec![8; 12]]);
        assert_eq!(loaded.format(), StreamFormat::Mask(format));
    }

    #[test]
    fn a_context_hands_back_its_records_once_in_order() {
        let mut context = FrameContext::for_testing(Arc::new(CountingAllocator::new(64)), capabilities());
        context.record("first").attach("value", MetaValue::Int(1));
        context.record("second");

        let records = context.take_records();
        let kinds: Vec<&str> = records.iter().map(MetaRecord::kind).collect();
        let again = context.take_records();

        assert_eq!(kinds, vec!["first", "second"]);
        assert!(again.is_empty());
    }
}
