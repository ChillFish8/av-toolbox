use crate::probe::probe_client;
use crate::{Accelerator, Device, default_accelerators};

/// Returns the first accelerator in `accelerators` that opens on `device`.
///
/// The probe runs on `device` rather than on the backend's default one, so only the requested
/// hardware is initialised.
pub fn sniff_best_accelerator(accelerators: &[Accelerator], device: Device) -> Option<Accelerator> {
    accelerators
        .iter()
        .copied()
        .find(|accelerator| probe_client(*accelerator, device).is_some())
}

/// Picks the best backend this build enables that opens on `device`.
pub fn auto_select_accelerator(device: Device) -> Option<Accelerator> {
    let accelerators = default_accelerators();

    sniff_best_accelerator(&accelerators, device)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asking_no_backends_finds_nothing() {
        assert_eq!(sniff_best_accelerator(&[], Device::Default), None);
    }

    #[cfg(all(feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]
    #[test]
    fn the_built_backend_is_found_when_it_is_the_only_one_offered() {
        use crate::testing::TEST_ACCELERATOR;

        let found = sniff_best_accelerator(&[TEST_ACCELERATOR], Device::Default);
        assert_eq!(found, Some(TEST_ACCELERATOR));
    }

    #[cfg(all(feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]
    #[test]
    fn a_device_the_backend_does_not_have_is_not_chosen() {
        use crate::testing::TEST_ACCELERATOR;

        let found = sniff_best_accelerator(&[TEST_ACCELERATOR], Device::Discrete { index: 99 });
        assert_eq!(found, None);
    }

    #[cfg(all(feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]
    #[test]
    fn auto_selection_finds_a_backend_on_this_machine() {
        assert!(auto_select_accelerator(Device::Default).is_some());
    }
}
