//! Device memory for frames.
//!
//! A [DeviceAllocator] is the one place memory is reserved, so everything above it is plain code
//! rather than code generic over a runtime.

mod allocator;
mod budget;
mod host_pool;
mod pool;
mod ring;
#[cfg(test)]
mod tests;

#[cfg(any(test, feature = "test-support"))]
pub use self::allocator::FakeReadback;
pub use self::allocator::{ClientAllocator, DeviceAllocator, DeviceBuffer, DeviceRead, RuntimeError};
pub use self::budget::{BudgetWaits, FrameBudget, Room};
pub use self::host_pool::{HostBuffer, HostPool};
pub use self::pool::BufferPool;
pub use self::ring::{Ring, RingGeometry, RingSpec};
