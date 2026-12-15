use std::fmt;

use av_gpu_client::{BufferRange, GpuBuffer, GpuClient, GpuError, PendingBatchRead};

use crate::frame::Channel;

/// A device buffer, either backed by a real [GpuBuffer] or a fake handle in device-free tests.
#[derive(Debug, Clone)]
pub struct DeviceBuffer {
    inner: DeviceBufferInner,
}

#[derive(Debug, Clone)]
enum DeviceBufferInner {
    Gpu(GpuBuffer),
    #[cfg(any(test, feature = "test-support"))]
    Fake {
        id: u64,
        bytes: usize,
    },
}

impl DeviceBuffer {
    pub fn from_gpu(buffer: GpuBuffer) -> Self {
        Self {
            inner: DeviceBufferInner::Gpu(buffer),
        }
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn fake(id: u64, bytes: usize) -> Self {
        Self {
            inner: DeviceBufferInner::Fake { id, bytes },
        }
    }

    /// Borrows the underlying [GpuBuffer].
    ///
    /// Panics if called on a device-free fake buffer.
    pub fn gpu_buffer(&self) -> &GpuBuffer {
        match &self.inner {
            DeviceBufferInner::Gpu(buffer) => buffer,
            #[cfg(any(test, feature = "test-support"))]
            DeviceBufferInner::Fake { .. } => {
                panic!("cannot borrow a GpuBuffer from a device-free fake DeviceBuffer")
            },
        }
    }

    /// Total allocation size in bytes.
    pub fn bytes(&self) -> usize {
        match &self.inner {
            DeviceBufferInner::Gpu(buffer) => buffer.bytes() as usize,
            #[cfg(any(test, feature = "test-support"))]
            DeviceBufferInner::Fake { bytes, .. } => *bytes,
        }
    }

    /// Unique identifier for this allocation.
    pub fn id(&self) -> u64 {
        match &self.inner {
            DeviceBufferInner::Gpu(buffer) => buffer.id(),
            #[cfg(any(test, feature = "test-support"))]
            DeviceBufferInner::Fake { id, .. } => *id,
        }
    }
}

/// Test-only fake batched readback used when running without a real GPU.
#[cfg(any(test, feature = "test-support"))]
pub trait FakeReadback: Send {
    fn is_ready(&self) -> Result<bool, RuntimeError>;
    fn finish(self: Box<Self>) -> Result<Vec<Vec<u8>>, RuntimeError>;
}

/// A batched readback in flight.
pub enum DeviceRead {
    Real(Box<PendingBatchRead>),
    #[cfg(any(test, feature = "test-support"))]
    Fake(Box<dyn FakeReadback>),
}

impl fmt::Debug for DeviceRead {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Real(_) => formatter.write_str("DeviceRead::Real(..)"),
            #[cfg(any(test, feature = "test-support"))]
            Self::Fake(_) => formatter.write_str("DeviceRead::Fake(..)"),
        }
    }
}

impl DeviceRead {
    /// Whether the readback has completed without blocking.
    pub fn is_ready(&self) -> Result<bool, RuntimeError> {
        match self {
            Self::Real(batch) => batch.is_ready().map_err(RuntimeError::Readback),
            #[cfg(any(test, feature = "test-support"))]
            Self::Fake(fake) => fake.is_ready(),
        }
    }

    /// Blocks until the readback finishes and passes each slice to `reader` in order.
    pub fn finish_with<R>(
        self,
        reader: impl FnOnce(&[&[u8]]) -> Result<R, RuntimeError>,
    ) -> Result<R, RuntimeError> {
        match self {
            Self::Real(batch) => batch.finish_with(reader).map_err(RuntimeError::Readback)?,
            #[cfg(any(test, feature = "test-support"))]
            Self::Fake(fake) => {
                let buffers = fake.finish()?;
                let slices: Vec<&[u8]> = buffers.iter().map(Vec::as_slice).collect();
                reader(&slices)
            },
        }
    }
}

/// A device operation that could not complete.
#[derive(Debug, thiserror::Error)]
pub enum RuntimeError {
    #[error("uploading data to the device failed: {0}")]
    Upload(GpuError),
    #[error(
        "reading data back from the device failed: {0}, the device is probably already broken \
         and the client that produced it should be replaced rather than retried"
    )]
    Readback(GpuError),
    #[error("waiting for the device to finish its work failed: {0}")]
    Sync(GpuError),
    #[error("the device returned {returned} buffers for a read of {expected} planes")]
    ReadShape { expected: usize, returned: usize },
    #[error(
        "the {channel} plane of item {item} is {width}x{height} and needs {expected} bytes, \
         but {returned} came back"
    )]
    PlaneSize {
        item: usize,
        channel: Channel,
        width: u32,
        height: u32,
        expected: usize,
        returned: usize,
    },
    #[error("item {item} has no {channel} plane, give it one of {width}x{height} at {expected} bytes")]
    HostPlaneMissing {
        item: usize,
        channel: Channel,
        width: u32,
        height: u32,
        expected: usize,
    },
    #[error(
        "the {channel} plane of item {item} is {width}x{height} and needs {expected} bytes, \
         but the host planes gave {given}"
    )]
    HostPlaneSize {
        item: usize,
        channel: Channel,
        width: u32,
        height: u32,
        expected: usize,
        given: usize,
    },
}

/// Reserves device memory.
///
/// This is the single seam the rest of the memory handling sits above, so tests can stand a fake in
/// for a device.
pub trait DeviceAllocator: Send + Sync + fmt::Debug {
    /// Reserves `bytes` of uninitialised memory.
    fn empty(&self, bytes: usize) -> DeviceBuffer;

    /// Reserves read-only device memory for `bytes` and copies them in.
    fn upload(&self, bytes: &[u8]) -> Result<DeviceBuffer, RuntimeError>;

    /// Reserves kernel-writable device memory for `bytes` and copies them in.
    fn upload_writable(&self, bytes: &[u8]) -> Result<DeviceBuffer, RuntimeError>;

    /// The byte alignment every ranged buffer view has to start on.
    fn alignment(&self) -> usize;

    /// Starts reading `(buffer, offset, bytes)` windows back from the device, in the order given.
    fn read(&self, ranges: &[(DeviceBuffer, u64, usize)]) -> Result<DeviceRead, RuntimeError>;
}

/// A [DeviceAllocator] backed by a [GpuClient].
pub struct ClientAllocator {
    client: GpuClient,
    alignment: usize,
}

impl ClientAllocator {
    pub fn new(client: GpuClient) -> Self {
        let alignment = client.properties().storage_offset_alignment as usize;

        Self { client, alignment }
    }
}

impl fmt::Debug for ClientAllocator {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ClientAllocator")
            .field("alignment", &self.alignment)
            .finish_non_exhaustive()
    }
}

impl DeviceAllocator for ClientAllocator {
    fn empty(&self, bytes: usize) -> DeviceBuffer {
        let alloc_bytes = bytes.max(4) as u64;
        let buffer = self
            .client
            .alloc(alloc_bytes)
            .expect("device buffer allocation failed");
        DeviceBuffer::from_gpu(buffer)
    }

    fn upload(&self, bytes: &[u8]) -> Result<DeviceBuffer, RuntimeError> {
        let buffer = self
            .client
            .upload_read_only(bytes)
            .map_err(RuntimeError::Upload)?;
        Ok(DeviceBuffer::from_gpu(buffer))
    }

    fn upload_writable(&self, bytes: &[u8]) -> Result<DeviceBuffer, RuntimeError> {
        let buffer = self.client.upload(bytes).map_err(RuntimeError::Upload)?;
        Ok(DeviceBuffer::from_gpu(buffer))
    }

    fn alignment(&self) -> usize {
        self.alignment
    }

    fn read(&self, ranges: &[(DeviceBuffer, u64, usize)]) -> Result<DeviceRead, RuntimeError> {
        let mut buffer_ranges = Vec::with_capacity(ranges.len());
        for (buffer, offset, bytes) in ranges {
            buffer_ranges.push(BufferRange {
                buffer: buffer.gpu_buffer(),
                offset: *offset,
                bytes: *bytes as u64,
            });
        }

        let pending = self
            .client
            .read_async_batch(&buffer_ranges)
            .map_err(RuntimeError::Readback)?;
        Ok(DeviceRead::Real(Box::new(pending)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::CountingAllocator;

    #[test]
    fn a_fake_allocator_reports_what_it_was_asked_for() {
        let allocator = CountingAllocator::new(64);

        let first = allocator.empty(100);
        let second = allocator.empty(200);

        assert_eq!(allocator.requests(), vec![100, 200]);
        assert_eq!(allocator.count(), 2);
        assert_eq!(first.bytes(), 100);
        assert_eq!(second.bytes(), 200);
    }

    #[test]
    fn a_fake_allocator_reports_its_alignment() {
        assert_eq!(CountingAllocator::new(256).alignment(), 256);
    }

    #[test]
    fn uploading_reserves_room_for_the_bytes_given() {
        let allocator = CountingAllocator::new(64);
        let uploaded = allocator.upload(&[1, 2, 3, 4]).expect("fake upload succeeds");

        assert_eq!(uploaded.bytes(), 4);
        assert_eq!(allocator.requests(), vec![4]);
    }

    #[test]
    fn a_read_returns_one_buffer_per_range_in_order() {
        let allocator = CountingAllocator::new(64);
        let first = allocator.empty(8);
        let second = allocator.empty(16);

        let read = allocator
            .read(&[(first, 0, 8), (second, 0, 16)])
            .expect("fake read starts");
        let buffers = read
            .finish_with(|slices| Ok(slices.iter().map(|slice| slice.to_vec()).collect::<Vec<_>>()))
            .expect("the fake always lands");

        assert_eq!(buffers.len(), 2);
        assert_eq!(buffers[0].len(), 8);
        assert_eq!(buffers[1].len(), 16);
    }

    #[test]
    fn a_read_records_the_sizes_it_was_asked_for_in_order() {
        let allocator = CountingAllocator::new(64);
        let first = allocator.empty(8);
        let second = allocator.empty(16);

        let read = allocator
            .read(&[(first, 0, 8), (second, 0, 16)])
            .expect("fake read starts");
        read.finish_with(|_| Ok(())).expect("the fake always lands");

        assert_eq!(allocator.reads(), vec![8, 16]);
    }

    #[test]
    fn same_sized_buffers_still_come_back_as_distinguishable_buffers() {
        let allocator = CountingAllocator::new(64);
        let first = allocator.empty(4);
        let second = allocator.empty(4);

        let read = allocator
            .read(&[(first, 0, 4), (second, 0, 4)])
            .expect("fake read starts");
        let buffers = read
            .finish_with(|slices| Ok(slices.iter().map(|slice| slice.to_vec()).collect::<Vec<_>>()))
            .expect("the fake always lands");

        assert!(buffers[0].iter().all(|&byte| byte == 0));
        assert!(buffers[1].iter().all(|&byte| byte == 1));
    }

    #[cfg(all(feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]
    #[test]
    fn a_real_client_reports_a_power_of_two_alignment() {
        use crate::probe::probe_client;
        use crate::test_device;
        use crate::testing::TEST_ACCELERATOR;

        let client = probe_client(TEST_ACCELERATOR, test_device()).expect("the backend should open");
        let alignment = ClientAllocator::new(client).alignment();

        assert!(alignment.is_power_of_two(), "{alignment}");
    }
}
