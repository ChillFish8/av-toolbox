use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::frame::gpu::Recycle;
use crate::frame::{
    Channel,
    Frame,
    FrameFormat,
    FrameMeta,
    HostPlanes,
    HostStreamItem,
    Mask,
    MaskChroma,
    MaskFormat,
    Plane,
    PlaneBuffer,
};
use crate::memory::allocator::{DeviceAllocator, DeviceBuffer, DeviceRead, RuntimeError};
use crate::memory::budget::{FrameBudget, Room};
use crate::memory::ring::{Ring, RingGeometry, RingSpec};

/// Device buffers kept for reuse, keyed by size.
///
/// Every thread working on a device shares one pool, so a buffer released on one thread can be
/// reserved on another.
#[derive(Debug, Clone)]
pub struct BufferPool {
    inner: Arc<PoolInner>,
    /// Charged by every frame shaped allocation: `alloc_frame`, `alloc_like`, `alloc_mask`,
    /// `add_chroma`, `load_frame` and `load_mask`. Rings and scratch never touch it.
    budget: Option<Arc<FrameBudget>>,
    /// Whether an allocation waits for room on `budget` before it is charged.
    waits: bool,
}

/// Anything host side a plane can be uploaded from.
pub(crate) trait HostPlaneSource {
    fn plane_bytes(&self, channel: Channel) -> Option<&[u8]>;
}

impl HostPlaneSource for HostPlanes {
    fn plane_bytes(&self, channel: Channel) -> Option<&[u8]> {
        self.plane(channel)
    }
}

impl HostPlaneSource for HostStreamItem {
    fn plane_bytes(&self, channel: Channel) -> Option<&[u8]> {
        HostStreamItem::plane_bytes(self, channel)
    }
}

/// One plane of one item on its way to the device.
struct PlaneUpload {
    item: usize,
    channel: Channel,
    width: u32,
    height: u32,
    expected: usize,
    /// Whether this plane's bytes are charged to the pool's budget.
    counted: bool,
}

#[derive(Debug)]
struct PoolInner {
    allocator: Arc<dyn DeviceAllocator>,
    free: Mutex<HashMap<usize, Vec<DeviceBuffer>>>,
}

impl BufferPool {
    /// A pool over `allocator`.
    pub fn new(allocator: Arc<dyn DeviceAllocator>) -> Self {
        Self {
            inner: Arc::new(PoolInner {
                allocator,
                free: Mutex::new(HashMap::new()),
            }),
            budget: None,
            waits: false,
        }
    }

    /// This pool, charging every frame shaped allocation to `budget` once it has room.
    pub(crate) fn with_budget(mut self, budget: Arc<FrameBudget>) -> Self {
        self.budget = Some(budget);
        self.waits = true;
        self
    }

    /// This pool, charging every frame shaped allocation to `budget` without waiting for room.
    pub(crate) fn with_charged_budget(mut self, budget: Arc<FrameBudget>) -> Self {
        self.budget = Some(budget);
        self.waits = false;
        self
    }

    /// This pool, sharing whatever budget and wait policy `other` carries.
    pub(crate) fn with_same_budget_as(&self, other: &BufferPool) -> Self {
        let mut pool = self.clone();
        pool.budget = other.budget.clone();
        pool.waits = other.waits;
        pool
    }

    /// The budget this pool charges, if it has one.
    pub(crate) fn budget(&self) -> Option<&Arc<FrameBudget>> {
        self.budget.as_ref()
    }

    /// A buffer of exactly `bytes`, reused if one is free and reserved otherwise.
    ///
    /// A reused buffer still holds whatever was last written into it, so a caller that does not
    /// write every byte has to fill the rest itself.
    pub fn reserve(&self, bytes: usize) -> PlaneBuffer {
        self.reserve_impl(bytes, false)
    }

    /// Reserves `bytes`, charging it to the budget when `counted` is set.
    ///
    /// Every allocation in the pool passes through here, but only a frame, mask or like-frame
    /// allocation counts. A ring or scratch buffer is held for as long as the stage that owns it
    /// lives rather than returning between frames, so charging it here would never be credited
    /// back.
    ///
    /// This never waits on its own. A frame is several planes charged one call each, and a wait
    /// per plane would block the second plane on room only the first plane's own caller could
    /// ever free, since nothing else is holding it yet. Waiting once for a whole item's bytes,
    /// before any of its planes are reserved, is the caller's job: see [BufferPool::alloc_frame],
    /// [BufferPool::alloc_mask], [BufferPool::load_frame] and [BufferPool::load_mask].
    /// Reserves a buffer of `bytes` from the free lists or from the allocator.
    fn take_buffer(&self, bytes: usize) -> DeviceBuffer {
        let recycled = self
            .inner
            .free
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .get_mut(&bytes)
            .and_then(Vec::pop);

        match recycled {
            Some(buffer) => buffer,
            None => self.inner.allocator.empty(bytes),
        }
    }

    fn reserve_impl(&self, bytes: usize, counted: bool) -> PlaneBuffer {
        let buffer = self.take_buffer(bytes);

        let budget = if counted { self.budget.clone() } else { None };
        if let Some(budget) = &budget {
            budget.charge(bytes);
        }

        self.recycle_buffer(buffer, bytes, budget)
    }

    /// Waits until `bytes` fits under this pool's budget, or returns immediately when it has
    /// none.
    ///
    /// Answers whether what follows should be charged. A released budget is one whose run is
    /// over, and one that gave up waiting is a run about to fail, so either way the allocation it
    /// just stopped waiting for goes through uncounted rather than charging a total nothing will
    /// ever credit back. A pool that does not wait always charges.
    fn wait_for_room(&self, bytes: usize) -> bool {
        let Some(budget) = &self.budget else {
            return false;
        };

        if !self.waits {
            return true;
        }

        matches!(budget.wait_for_room(bytes), Room::Available)
    }

    /// Wraps `buffer` so it goes back to this pool's free lists when its last holder drops it,
    /// crediting `budget` back at the same time when there is one.
    fn recycle_buffer(
        &self,
        buffer: DeviceBuffer,
        bytes: usize,
        budget: Option<Arc<FrameBudget>>,
    ) -> PlaneBuffer {
        let recyclable: Arc<dyn Recycle> = self.inner.clone();
        let recycle = Arc::downgrade(&recyclable);
        let budget = budget.as_ref().map(Arc::downgrade);

        PlaneBuffer::pooled(buffer, bytes, recycle, budget)
    }

    /// Transient memory for one stage's working set.
    ///
    /// It comes from the same free lists as everything else, so scratch released by one stage is
    /// what the next stage's output is built from. It arrives holding whatever that stage left in
    /// it, so read nothing from it that this stage has not written.
    pub fn scratch(&self, bytes: usize) -> PlaneBuffer {
        self.reserve(bytes)
    }

    /// The byte alignment every buffer view has to start on.
    pub fn alignment(&self) -> usize {
        self.inner.allocator.alignment()
    }

    /// Starts reading `(buffer, offset, bytes)` windows back from the device, in the order given.
    pub(crate) fn read(&self, ranges: &[(DeviceBuffer, u64, usize)]) -> Result<DeviceRead, RuntimeError> {
        self.inner.allocator.read(ranges)
    }

    /// A ring of `spec.slots` frames in one allocation.
    pub fn ring(&self, spec: RingSpec) -> Ring {
        let geometry = RingGeometry::new(&spec, self.alignment());
        let buffer = self.reserve(geometry.total_bytes());

        Ring::new(buffer, geometry, spec.format)
    }

    /// A frame of `format`, one buffer per channel.
    ///
    /// Its planes are recycled memory holding an earlier frame's samples, so a stage that writes
    /// only some of them has to copy the rest from its input. Waits once for the whole frame's
    /// bytes before reserving any of its planes, rather than once per plane, so a budget smaller
    /// than one plane's share of a frame cannot leave an earlier plane of this same frame the
    /// only thing that could ever free the room a later one is waiting for.
    pub fn alloc_frame(&self, format: &FrameFormat, meta: FrameMeta) -> Frame {
        let counted = self.wait_for_room(format.total_bytes());

        let planes = format
            .channels()
            .iter()
            .zip(format.plane_sizes())
            .map(|(channel, bytes)| {
                let (width, height) = format
                    .channel_dimensions(*channel)
                    .expect("the layout carries every channel it lists");
                let buffer = self.reserve_impl(bytes, counted);

                Plane::new(buffer, width, height)
            })
            .collect();

        Frame::new(*format, planes, meta)
    }

    /// A frame shaped like `frame`, carrying `meta`.
    ///
    /// Its planes are recycled memory holding an earlier frame's samples, so a stage that writes
    /// only some of them has to copy the rest from its input.
    pub fn alloc_like(&self, frame: &Frame, meta: FrameMeta) -> Frame {
        self.alloc_frame(frame.format(), meta)
    }

    /// A mask of `format`, which is one buffer for the full plane and one for the chroma plane
    /// when the format has one.
    ///
    /// Those buffers are recycled memory holding an earlier mask's samples, so a stage that writes
    /// only part of them has to fill the rest. Waits once for both planes' bytes before reserving
    /// either, so a tight budget cannot leave the full plane the only thing that could free the
    /// room the chroma plane is waiting for.
    pub fn alloc_mask(&self, format: &MaskFormat, meta: FrameMeta) -> Mask {
        let full_bytes = format.bytes();
        let chroma_bytes = format.chroma_bytes();
        let counted = self.wait_for_room(full_bytes + chroma_bytes);

        let buffer = self.reserve_impl(full_bytes, counted);
        let plane = Plane::new(buffer, format.width, format.height);

        let chroma = format.chroma_dimensions().map(|(width, height)| {
            let chroma_buffer = self.reserve_impl(chroma_bytes, counted);

            Plane::new(chroma_buffer, width, height)
        });

        Mask::new(*format, plane, meta, chroma)
    }

    /// `mask` carrying a chroma plane shaped by `chroma`, beside the full plane it already has.
    ///
    /// The chroma plane is recycled memory holding an earlier mask's samples, so the caller has to
    /// fill it. A chroma plane `mask` already carries is released before the new one is reserved,
    /// so a tight budget is not left waiting on memory only this call holds.
    pub fn add_chroma(&self, mut mask: Mask, chroma: MaskChroma) -> Mask {
        let replaced = mask.take_chroma();
        drop(replaced);

        let current = *mask.format();
        let format = MaskFormat {
            chroma: Some(chroma),
            ..current
        };
        let (width, height) = format
            .chroma_dimensions()
            .expect("the format was just given its chroma");
        let bytes = format.chroma_bytes();

        let counted = self.wait_for_room(bytes);
        let buffer = self.reserve_impl(bytes, counted);
        let plane = Plane::new(buffer, width, height);

        mask.with_chroma(chroma, plane)
    }

    /// Uploads `planes` as a frame of `format`, carrying `meta`.
    pub fn load_frame(
        &self,
        item: usize,
        format: &FrameFormat,
        planes: &HostPlanes,
        meta: FrameMeta,
    ) -> Result<Frame, RuntimeError> {
        self.load_frame_from(item, format, planes, meta)
    }

    /// Uploads `planes` as a frame of `format`, carrying `meta`, from any host side source of
    /// plane bytes.
    ///
    /// Channels are walked in the format's own order, the one
    /// [FrameFormat::plane_sizes](crate::FrameFormat::plane_sizes) uses, so a plane lands against
    /// the channel it belongs to rather than wherever `planes` happened to carry it. Waits once
    /// for the whole frame's bytes first, for the same reason [BufferPool::alloc_frame] does.
    pub(crate) fn load_frame_from(
        &self,
        item: usize,
        format: &FrameFormat,
        planes: &dyn HostPlaneSource,
        meta: FrameMeta,
    ) -> Result<Frame, RuntimeError> {
        let counted = self.wait_for_room(format.total_bytes());

        let mut loaded = Vec::with_capacity(format.channels().len());
        for channel in format.channels() {
            let (width, height) = format
                .channel_dimensions(*channel)
                .expect("the layout carries every channel it lists");
            let expected = format
                .channel_bytes(*channel)
                .expect("the layout carries every channel it lists");

            let upload = PlaneUpload {
                item,
                channel: *channel,
                width,
                height,
                expected,
                counted,
            };

            let plane = self.load_plane(upload, planes)?;
            loaded.push(plane);
        }

        Ok(Frame::new(*format, loaded, meta))
    }

    /// Uploads `planes` as a mask of `format`, carrying `meta`.
    pub fn load_mask(
        &self,
        item: usize,
        format: &MaskFormat,
        planes: &HostPlanes,
        meta: FrameMeta,
    ) -> Result<Mask, RuntimeError> {
        self.load_mask_from(item, format, planes, meta)
    }

    /// Uploads `planes` as a mask of `format`, carrying `meta`, from any host side source of plane
    /// bytes.
    ///
    /// The full plane is read from [Channel::Y](crate::Channel::Y) and a chroma plane from
    /// [Channel::U](crate::Channel::U). Waits once for both planes' bytes before reserving either,
    /// so a tight budget cannot leave the full plane the only thing that could free the room the
    /// chroma plane is waiting for.
    pub(crate) fn load_mask_from(
        &self,
        item: usize,
        format: &MaskFormat,
        planes: &dyn HostPlaneSource,
        meta: FrameMeta,
    ) -> Result<Mask, RuntimeError> {
        let full_bytes = format.bytes();
        let chroma_bytes = format.chroma_bytes();
        let counted = self.wait_for_room(full_bytes + chroma_bytes);

        let upload = PlaneUpload {
            item,
            channel: Channel::Y,
            width: format.width,
            height: format.height,
            expected: full_bytes,
            counted,
        };
        let plane = self.load_plane(upload, planes)?;

        let Some((width, height)) = format.chroma_dimensions() else {
            return Ok(Mask::new(*format, plane, meta, None));
        };

        let chroma_upload = PlaneUpload {
            item,
            channel: Channel::U,
            width,
            height,
            expected: chroma_bytes,
            counted,
        };
        let chroma = self.load_plane(chroma_upload, planes)?;

        Ok(Mask::new(*format, plane, meta, Some(chroma)))
    }

    /// The plane `upload` names, uploaded from `planes`.
    ///
    /// `planes` is caller data, so a missing channel or a byte count that does not match the one
    /// expected is reported here rather than left to upload a short buffer, which would leave
    /// the plane holding whatever memory the device handed back.
    fn load_plane(&self, upload: PlaneUpload, planes: &dyn HostPlaneSource) -> Result<Plane, RuntimeError> {
        let PlaneUpload {
            item,
            channel,
            width,
            height,
            expected,
            counted,
        } = upload;

        let bytes = planes
            .plane_bytes(channel)
            .ok_or(RuntimeError::HostPlaneMissing {
                item,
                channel,
                width,
                height,
                expected,
            })?;

        if bytes.len() != expected {
            return Err(RuntimeError::HostPlaneSize {
                item,
                channel,
                width,
                height,
                expected,
                given: bytes.len(),
            });
        }

        let buffer = self.take_buffer(expected);
        self.inner.allocator.upload_into(&buffer, bytes)?;

        let budget = if counted { self.budget.clone() } else { None };
        if let Some(budget) = &budget {
            budget.charge(expected);
        }

        let plane_buffer = self.recycle_buffer(buffer, expected, budget);
        Ok(Plane::new(plane_buffer, width, height))
    }

    /// How many buffers are held for reuse.
    #[cfg(test)]
    pub(crate) fn parked(&self) -> usize {
        self.inner
            .free
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .values()
            .map(Vec::len)
            .sum()
    }

    /// Releases every buffer being held for reuse.
    ///
    /// A pipeline that changes format stops asking for the old sizes, and nothing else would ever
    /// let go of them.
    pub fn clear(&self) {
        self.inner
            .free
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .clear();
    }
}

impl Recycle for PoolInner {
    fn recycle(&self, bytes: usize, buffer: DeviceBuffer) {
        self.free
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .entry(bytes)
            .or_default()
            .push(buffer);
    }
}
