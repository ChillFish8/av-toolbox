#[cfg(test)]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use av_gpu_client::GpuError;

use crate::memory::{DeviceBuffer, DeviceRead, FakeReadback, RuntimeError};
use crate::{
    Accelerator,
    BufferPool,
    Capabilities,
    Device,
    DeviceAllocator,
    FrameContext,
    default_accelerators,
};

/// The accelerator this build tests against.
#[cfg(all(test, feature = "vulkan", not(feature = "metal")))]
pub(crate) const TEST_ACCELERATOR: Accelerator = Accelerator::Vulkan;

#[cfg(all(test, feature = "metal"))]
pub(crate) const TEST_ACCELERATOR: Accelerator = Accelerator::Metal;

static NEXT_FAKE_ID: AtomicU64 = AtomicU64::new(1);

struct ImmediateReadback {
    buffers: Vec<Vec<u8>>,
}

impl FakeReadback for ImmediateReadback {
    fn is_ready(&self) -> Result<bool, RuntimeError> {
        Ok(true)
    }

    fn finish(self: Box<Self>) -> Result<Vec<Vec<u8>>, RuntimeError> {
        Ok(self.buffers)
    }
}

/// A [DeviceAllocator] that reserves nothing and remembers what it was asked for.
#[derive(Debug)]
pub(crate) struct CountingAllocator {
    alignment: usize,
    requests: Mutex<Vec<usize>>,
    reads: Mutex<Vec<usize>>,
    uploads: Mutex<Vec<Vec<u8>>>,
    #[cfg(test)]
    fail_uploads: AtomicBool,
}

impl CountingAllocator {
    pub(crate) fn new(alignment: usize) -> Self {
        Self {
            alignment,
            requests: Mutex::new(Vec::new()),
            reads: Mutex::new(Vec::new()),
            uploads: Mutex::new(Vec::new()),
            #[cfg(test)]
            fail_uploads: AtomicBool::new(false),
        }
    }

    #[cfg(test)]
    pub(crate) fn failing_uploads(self) -> Self {
        self.fail_uploads.store(true, Ordering::Relaxed);
        self
    }

    #[cfg(test)]
    pub(crate) fn requests(&self) -> Vec<usize> {
        self.requests
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .clone()
    }

    #[cfg(test)]
    pub(crate) fn count(&self) -> usize {
        self.requests
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .len()
    }

    #[cfg(test)]
    pub(crate) fn reads(&self) -> Vec<usize> {
        self.reads
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .clone()
    }

    #[cfg(test)]
    pub(crate) fn uploads(&self) -> Vec<Vec<u8>> {
        self.uploads
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .clone()
    }
}

impl DeviceAllocator for CountingAllocator {
    fn empty(&self, bytes: usize) -> DeviceBuffer {
        self.requests
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .push(bytes);

        detached_buffer(bytes)
    }

    fn upload(&self, bytes: &[u8]) -> Result<DeviceBuffer, RuntimeError> {
        self.uploads
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .push(bytes.to_vec());

        Ok(self.empty(bytes.len()))
    }

    fn upload_writable(&self, bytes: &[u8]) -> Result<DeviceBuffer, RuntimeError> {
        self.upload(bytes)
    }

    fn upload_into(&self, target: &DeviceBuffer, bytes: &[u8]) -> Result<(), RuntimeError> {
        #[cfg(test)]
        if self.fail_uploads.load(Ordering::Relaxed) {
            let error = GpuError::Backend("simulated upload failure".to_string());
            return Err(RuntimeError::Upload(error));
        }

        if bytes.len() > target.bytes() {
            let error = GpuError::BindingRange {
                offset: 0,
                bytes: bytes.len() as u64,
                size: target.bytes() as u64,
            };
            return Err(RuntimeError::Upload(error));
        }

        self.uploads
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .push(bytes.to_vec());

        Ok(())
    }

    fn alignment(&self) -> usize {
        self.alignment
    }

    fn read(&self, ranges: &[(DeviceBuffer, u64, usize)]) -> Result<DeviceRead, RuntimeError> {
        let sizes: Vec<usize> = ranges.iter().map(|(_, _, bytes)| *bytes).collect();

        self.reads
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .extend(sizes.iter().copied());

        let buffers = sizes
            .into_iter()
            .enumerate()
            .map(|(position, size)| vec![position as u8; size])
            .collect();

        Ok(DeviceRead::Fake(Box::new(ImmediateReadback { buffers })))
    }
}

/// A fake [DeviceBuffer] of `bytes` with no device behind it.
pub(crate) fn detached_buffer(bytes: usize) -> DeviceBuffer {
    let id = NEXT_FAKE_ID.fetch_add(1, Ordering::Relaxed);
    DeviceBuffer::fake(id, bytes)
}

/// Builds a synthetic [Capabilities] table for device-free tests.
pub fn testing_capabilities(accelerator: Accelerator) -> Capabilities {
    Capabilities::builder(accelerator)
        .subgroup_size(16)
        .max_workgroup_invocations(1024)
        .max_workgroup_size([1024, 1024, 64])
        .max_workgroups([65535, 65535, 65535])
        .alignment(64)
        .build()
}

/// A [FrameContext] over a fake allocator, for tests with no device.
pub fn testing_context() -> FrameContext {
    let allocator = Arc::new(CountingAllocator::new(64));

    testing_context_with(allocator)
}

/// A [FrameContext] over `allocator`, for device-free tests needing custom readback behaviour.
pub fn testing_context_with(allocator: Arc<dyn DeviceAllocator>) -> FrameContext {
    let accelerator = default_accelerators()[0];
    let capabilities = testing_capabilities(accelerator);
    let pool = BufferPool::new(allocator);

    FrameContext::new(pool, capabilities)
}

/// The device GPU tests open, named by the `AVTB_DEVICE` environment variable.
///
/// Falls back to [Device::Default] when the variable is unset or empty. Panics when it is set to
/// something that is not a device selector.
pub fn test_device() -> Device {
    let value = std::env::var("AVTB_DEVICE").ok();
    device_from_value(value.as_deref())
}

fn device_from_value(value: Option<&str>) -> Device {
    let Some(text) = value.filter(|text| !text.is_empty()) else {
        return Device::Default;
    };

    match text.parse() {
        Ok(device) => device,
        Err(error) => panic!("AVTB_DEVICE is set to {text:?}, which is not a device selector: {error}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_from_value_falls_back_to_default_when_unset_or_empty() {
        assert_eq!(device_from_value(None), Device::Default);
        assert_eq!(device_from_value(Some("")), Device::Default);
    }

    #[test]
    fn device_from_value_parses_a_selector() {
        assert_eq!(
            device_from_value(Some("discrete:1")),
            Device::Discrete { index: 1 }
        );
        assert_eq!(device_from_value(Some("cpu")), Device::Cpu);
    }

    #[test]
    #[should_panic(expected = "AVTB_DEVICE is set to \"nonsense\"")]
    fn device_from_value_panics_on_a_bad_selector() {
        device_from_value(Some("nonsense"));
    }
}
