use std::sync::Arc;

use av_gpu_client::GpuClient;

use crate::memory::{BufferPool, ClientAllocator};
use crate::probe::open_client_with_queues;
use crate::{Accelerator, Capabilities, Device, FrameContext, Retune, RuntimeError, Tuning, resolve};

/// What a stage is built against.
///
/// It carries the client the stage will launch kernels on, what that device can do, and the pool its
/// frames come from.
#[derive(Clone)]
pub struct BuildContext {
    client: GpuClient,
    capabilities: Capabilities,
    pool: BufferPool,
    device: Device,
    tuning: Tuning,
    retune: Retune,
}

impl BuildContext {
    fn new(accelerator: Accelerator, device: Device, client: GpuClient) -> Self {
        let capabilities = Capabilities::from_properties(accelerator, client.properties());
        let allocator = ClientAllocator::new(client.clone());
        let shared_allocator = Arc::new(allocator);
        let pool = BufferPool::new(shared_allocator);

        Self {
            client,
            capabilities,
            pool,
            device,
            tuning: Tuning::default(),
            retune: Retune::default(),
        }
    }

    pub fn client(&self) -> &GpuClient {
        &self.client
    }

    pub const fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }

    pub const fn pool(&self) -> &BufferPool {
        &self.pool
    }

    /// The device the pipeline runs on, with [Device::Default] resolved where the backend can.
    pub const fn device(&self) -> Device {
        self.device
    }

    /// How stages built against this context pick between their kernels' candidate versions.
    pub const fn tuning(&self) -> Tuning {
        self.tuning
    }

    /// Whether stages built against this context run a fresh tuning pass, ignoring stored results.
    pub const fn retune(&self) -> Retune {
        self.retune
    }

    /// The context this stage's work runs against.
    pub fn frame_context(&self) -> FrameContext {
        FrameContext::new(self.pool.clone(), self.capabilities.clone())
    }

    /// How many independent compute queues the underlying device opened.
    pub fn queue_count(&self) -> usize {
        self.client.queue_count()
    }

    /// A context pinned to `worker`'s queue lane with its own lane-local buffer pool.
    pub fn for_worker(&self, worker: usize) -> BuildContext {
        let client = self.client.for_worker(worker);
        let allocator = ClientAllocator::new(client.clone());
        let shared_allocator = Arc::new(allocator);
        let pool = BufferPool::new(shared_allocator).with_same_budget_as(&self.pool);

        BuildContext {
            client,
            capabilities: self.capabilities.clone(),
            pool,
            device: self.device,
            tuning: self.tuning,
            retune: self.retune,
        }
    }

    /// Runs `task` against this build context.
    pub fn build<T: BuildTask>(&self, task: T) -> T::Output {
        task.run(self)
    }
}

/// Work to run against the context a backend opened.
pub trait BuildTask {
    type Output;

    fn run(self, context: &BuildContext) -> Self::Output;
}

/// Blocks until the work queued on the device has finished.
pub type DeviceSync = Arc<dyn Fn() -> Result<(), RuntimeError> + Send + Sync>;

/// An opened accelerator, ready to build stages against.
pub struct Backend {
    accelerator: Accelerator,
    context: BuildContext,
}

impl Backend {
    /// Opens `accelerator` on `device`, or returns `None` when it cannot run here.
    pub fn open(accelerator: Accelerator, device: Device) -> Option<Self> {
        Self::open_with_queues(accelerator, device, 0)
    }

    /// Opens `accelerator` on `device`, asking for up to `requested_queues` compute queues.
    pub fn open_with_queues(accelerator: Accelerator, device: Device, requested_queues: u32) -> Option<Self> {
        let client = open_client_with_queues(accelerator, device, requested_queues)?;
        let resolved = resolve::resolved_selector(accelerator, device, client.properties());
        let context = BuildContext::new(accelerator, resolved, client);

        Some(Self { accelerator, context })
    }

    /// Opens the first accelerator this build enables that starts on `device`.
    pub fn open_default(device: Device) -> Option<Self> {
        Self::open_default_with_queues(device, 0)
    }

    /// Opens the first accelerator this build enables on `device`, asking for `requested_queues`.
    pub fn open_default_with_queues(device: Device, requested_queues: u32) -> Option<Self> {
        crate::default_accelerators()
            .into_iter()
            .find_map(|accelerator| Self::open_with_queues(accelerator, device, requested_queues))
    }

    /// Has stages built against this backend pick their kernels by `tuning`.
    pub fn with_tuning(mut self, tuning: Tuning) -> Self {
        self.context.tuning = tuning;
        self
    }

    /// Has stages built against this backend that can tune run a fresh pass by `retune`.
    pub fn with_retune(mut self, retune: Retune) -> Self {
        self.context.retune = retune;
        self
    }

    pub const fn accelerator(&self) -> Accelerator {
        self.accelerator
    }

    pub fn client(&self) -> &GpuClient {
        self.context.client()
    }

    /// The context every stage built against this backend shares.
    pub const fn context(&self) -> &BuildContext {
        &self.context
    }

    /// The device this backend runs on, with [Device::Default] resolved to the one the backend picked.
    pub const fn device(&self) -> Device {
        self.context.device()
    }

    /// What this backend's device can do.
    pub const fn capabilities(&self) -> &Capabilities {
        self.context.capabilities()
    }

    /// The context stages built against this backend do their work through.
    pub fn frame_context(&self) -> FrameContext {
        self.context.frame_context()
    }

    /// How many independent compute queues this backend opened.
    pub fn queue_count(&self) -> usize {
        self.context.queue_count()
    }

    /// A build context pinned to `worker`'s queue lane with its own lane-local buffer pool.
    pub fn for_worker(&self, worker: usize) -> BuildContext {
        self.context.for_worker(worker)
    }

    /// A hook blocking until the work queued on every lane of this device has finished.
    pub fn device_sync(&self) -> DeviceSync {
        let client = self.context.client().clone();

        Arc::new(move || {
            for lane in 0..client.queue_count() {
                client.for_worker(lane).sync().map_err(RuntimeError::Sync)?;
            }

            Ok(())
        })
    }

    /// Runs `task` against this backend's context.
    pub fn build<T: BuildTask>(&self, task: T) -> T::Output {
        self.context.build(task)
    }
}

#[cfg(test)]
mod tests {
    #[cfg(all(feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]
    use super::*;
    #[cfg(all(feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]
    use crate::test_device;
    #[cfg(all(feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]
    use crate::testing::TEST_ACCELERATOR;

    #[cfg(all(feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]
    #[test]
    fn a_device_sync_returns_on_an_idle_backend() {
        let backend = Backend::open(TEST_ACCELERATOR, test_device()).expect("should open");
        let sync = backend.device_sync();

        sync().expect("an idle device syncs");
    }

    #[cfg(all(feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]
    #[test]
    fn a_backend_opens_and_runs_work_against_its_client() {
        let backend = Backend::open(TEST_ACCELERATOR, test_device()).expect("should open");

        assert_eq!(backend.accelerator(), TEST_ACCELERATOR);
        assert!(backend.capabilities().can_compute(crate::ElementType::F32));

        struct ReportAlignment;

        impl BuildTask for ReportAlignment {
            type Output = usize;

            fn run(self, context: &BuildContext) -> Self::Output {
                assert_eq!(
                    context.pool().alignment(),
                    context.capabilities().alignment as usize
                );

                context.pool().alignment()
            }
        }

        let alignment = backend.build(ReportAlignment);
        assert!(alignment.is_power_of_two(), "{alignment}");
    }

    #[cfg(all(feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]
    #[test]
    fn a_device_the_backend_does_not_have_does_not_open() {
        assert!(Backend::open(TEST_ACCELERATOR, Device::Discrete { index: 99 }).is_none());
    }

    #[cfg(all(feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]
    #[test]
    fn the_default_device_resolves_to_one_the_backend_lists() {
        if test_device() != Device::Default {
            return;
        }

        let backend = Backend::open(TEST_ACCELERATOR, Device::Default).expect("should open");
        let reported = crate::enumerate_devices(&[TEST_ACCELERATOR]);

        let resolved = backend.device();

        assert_ne!(resolved, Device::Default);
        assert!(
            reported[0].devices.contains(&resolved),
            "{resolved} is not listed"
        );

        struct ReportDevice;

        impl BuildTask for ReportDevice {
            type Output = Device;

            fn run(self, context: &BuildContext) -> Self::Output {
                context.device()
            }
        }

        let context_device = backend.build(ReportDevice);

        assert_ne!(context_device, Device::Default);
        assert!(
            reported[0].devices.contains(&context_device),
            "{context_device} is not listed"
        );
    }

    #[cfg(all(feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]
    #[test]
    fn a_backend_hands_its_tuning_to_the_context() {
        let backend = Backend::open(TEST_ACCELERATOR, test_device()).expect("should open");
        assert_eq!(backend.context().tuning(), Tuning::Cached);

        let tuned = backend.with_tuning(Tuning::Off);
        assert_eq!(tuned.context().tuning(), Tuning::Off);
    }

    #[cfg(all(feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]
    #[test]
    fn a_backend_hands_its_retune_to_the_context() {
        let backend = Backend::open(TEST_ACCELERATOR, test_device()).expect("should open");
        assert_eq!(backend.context().retune(), Retune::No);

        let retuned = backend.with_retune(Retune::Exhaustive);
        assert_eq!(retuned.context().retune(), Retune::Exhaustive);
    }

    #[cfg(all(feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]
    #[test]
    fn one_backend_hands_out_one_pool() {
        let backend = Backend::open(TEST_ACCELERATOR, test_device()).expect("should open");

        struct ReserveTwice;

        impl BuildTask for ReserveTwice {
            type Output = usize;

            fn run(self, context: &BuildContext) -> Self::Output {
                drop(context.pool().reserve(1024));
                let reused = context.pool().reserve(1024);

                reused.bytes()
            }
        }

        assert_eq!(backend.build(ReserveTwice), 1024);
    }

    #[cfg(all(feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]
    #[test]
    fn for_worker_gives_each_lane_its_own_pool_and_propagates_options() {
        use crate::{FrameMeta, HostPlanes, LoadItem, MaskFormat, SampleFormat, StreamFormat};

        let backend = Backend::open_with_queues(TEST_ACCELERATOR, test_device(), 4)
            .expect("should open")
            .with_tuning(Tuning::Off)
            .with_retune(Retune::Families);

        assert!(backend.queue_count() >= 1);

        let lane_zero = backend.for_worker(0);
        let lane_one = backend.for_worker(1);

        assert_eq!(lane_zero.tuning(), Tuning::Off);
        assert_eq!(lane_one.retune(), Retune::Families);
        assert_eq!(lane_zero.device(), backend.device());

        let ctx_zero = lane_zero.frame_context();
        let ctx_one = lane_one.frame_context();
        let format = MaskFormat {
            frame_rate: None,
            width: 16,
            height: 16,
            sample: SampleFormat::U8,
            chroma: None,
        };
        let planes = HostPlanes::zeroed(&StreamFormat::Mask(format));
        let item = LoadItem::new(&planes, FrameMeta::at(0));

        let loaded_zero = ctx_zero.load_one(&item).expect("lane 0 loads");
        let loaded_one = ctx_one.load_one(&item).expect("lane 1 loads");
        ctx_zero.unload_host(loaded_zero).expect("lane 0 unloads");
        ctx_one.unload_host(loaded_one).expect("lane 1 unloads");

        let sync = backend.device_sync();
        sync().expect("syncs every lane");
    }

    #[cfg(all(feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]
    #[test]
    fn for_worker_isolates_free_lists_across_lanes_while_sharing_budget() {
        use crate::{FrameBudget, FrameMeta, MaskFormat, SampleFormat};

        let backend = Backend::open_with_queues(TEST_ACCELERATOR, test_device(), 2).expect("should open");
        let budget = FrameBudget::new(1 << 20);
        let ctx_zero = backend.for_worker(0).frame_context().with_budget(budget.clone());
        let ctx_one = backend.for_worker(1).frame_context().with_budget(budget.clone());

        let format = MaskFormat {
            frame_rate: None,
            width: 32,
            height: 32,
            sample: SampleFormat::U8,
            chroma: None,
        };
        let mask_zero = ctx_zero.alloc_mask(&format, FrameMeta::at(0));
        let mask_zero_id = mask_zero.plane().gpu_buffer().id();
        assert_eq!(budget.outstanding(), format.bytes());
        drop(mask_zero);
        assert_eq!(budget.outstanding(), 0);

        let mask_one = ctx_one.alloc_mask(&format, FrameMeta::at(1));
        assert_ne!(mask_one.plane().gpu_buffer().id(), mask_zero_id);
        assert_eq!(budget.outstanding(), format.bytes());
        drop(mask_one);
        assert_eq!(budget.outstanding(), 0);
    }
}
