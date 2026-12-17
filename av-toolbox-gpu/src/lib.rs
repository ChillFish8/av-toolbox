#![cfg_attr(docsrs, feature(doc_cfg))]
#![cfg_attr(docsrs, doc(auto_cfg))]

//! Accelerator and device management for av-toolbox.
//!
//! An [Accelerator] names a backend, such as Vulkan or Metal. A [Device] names the hardware
//! inside that backend. The two are chosen separately because a backend may expose more than
//! one device.

#[cfg(not(any(feature = "vulkan", feature = "metal")))]
compile_error!("av-toolbox-gpu needs at least one accelerator backend: enable `vulkan` or `metal`");

#[cfg(all(feature = "metal", not(target_vendor = "apple")))]
compile_error!("the `metal` feature needs an Apple target, such as `aarch64-apple-darwin`");

mod accelerator;
mod backend;
mod batch;
mod cache;
mod capabilities;
mod context;
mod device;
mod enumerate;
mod frame;
mod memory;
mod meta;
mod negotiate;
mod probe;
mod resolve;
mod side;
mod sniff;
#[cfg(any(test, feature = "test-support"))]
pub mod test_kernels;
#[cfg(any(test, feature = "test-support"))]
mod testing;
#[cfg(test)]
mod tests;
mod tuning;

#[cfg(feature = "metal")]
pub use av_gpu_client::msl_source;
#[cfg(feature = "vulkan")]
pub use av_gpu_client::spirv_words;
pub use av_gpu_client::{
    BufferRange,
    CooperativeMatrixProperties,
    CooperativeMatrixScope,
    CooperativeMatrixType,
    GpuBuffer,
    GpuClient,
    GpuError,
    IndirectLaunch,
    KernelEntry,
    Launch,
    SubgroupSizes,
    tune,
};

pub use self::accelerator::{Accelerator, default_accelerators};
pub use self::backend::{Backend, BuildContext, BuildTask, DeviceSync};
pub use self::batch::{PendingBatch, TryWait};
pub use self::cache::{
    CACHE_ENV,
    CachePaths,
    av_denoise_fallback_tune_dir,
    av_denoise_tune_dir,
    cache_disabled,
    cache_root,
    cnn_tune_dir,
    pipelines_cache_dir,
};
pub use self::capabilities::{Capabilities, CapabilitiesBuilder, ElementType, capabilities_for};
pub use self::context::{
    FrameContext,
    LoadItem,
    spread_workgroups,
    workgroups_1d,
    workgroups_2d,
    workgroups_3d,
};
pub use self::device::{Device, DeviceError, ParseDeviceError};
pub use self::enumerate::{BackendDevices, enumerate_devices};
pub use self::frame::{
    Channel,
    ChromaLocation,
    ChunkKeyFn,
    ChunkRoute,
    ColourInfo,
    ColourRange,
    Depth,
    DepthError,
    FieldOrder,
    Frame,
    FrameError,
    FrameFormat,
    FrameLayout,
    FrameMeta,
    FrameMut,
    FrameRate,
    HostFrame,
    HostFrameMut,
    HostItem,
    HostMask,
    HostMaskMut,
    HostPlane,
    HostPlanes,
    HostStreamItem,
    LayerId,
    Mask,
    MaskChroma,
    MaskFormat,
    Matrix,
    Plane,
    PlaneBuffer,
    Primaries,
    Provided,
    ProvidedValue,
    SampleFormat,
    StreamFormat,
    StreamItem,
    Subsampling,
    Transfer,
};
#[cfg(any(test, feature = "test-support"))]
pub use self::memory::FakeReadback;
pub use self::memory::{
    BudgetWaits,
    BufferPool,
    ClientAllocator,
    DeviceAllocator,
    DeviceBuffer,
    DeviceRead,
    FrameBudget,
    HostBuffer,
    HostPool,
    Ring,
    RingGeometry,
    RingSpec,
    Room,
    RuntimeError,
};
pub use self::meta::{Attachments, MetaRecord, MetaValue, RecordId};
pub use self::negotiate::{FormatSet, Offered, OutputFormats, ResolvedFormats, StreamTemplate};
pub use self::side::{AnyItem, DeviceSide, HostSide, Side};
pub use self::sniff::{auto_select_accelerator, sniff_best_accelerator};
#[cfg(any(test, feature = "test-support"))]
pub use self::testing::{test_device, testing_capabilities, testing_context, testing_context_with};
pub use self::tuning::{Retune, Tuning};
