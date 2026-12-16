use av_gpu_client::{EnumeratedDevice, GpuClient};

use crate::{Accelerator, Device};

/// What one backend reports about this machine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendDevices {
    /// The backend that was asked.
    pub accelerator: Accelerator,
    /// Whether the backend started at all.
    ///
    /// A build can enable a backend the machine has no driver for, and that backend reports no
    /// devices because it never ran rather than because the machine has no hardware.
    pub available: bool,
    /// The devices the backend can see, in the order it lists them.
    ///
    /// Always empty when `available` is false.
    pub devices: Vec<Device>,
}

/// Asks each backend in `accelerators` which devices it can see.
///
/// Backends are reported in the order given, including the ones that could not start, so a
/// caller can tell "no such hardware" apart from "no such driver".
pub fn enumerate_devices(accelerators: &[Accelerator]) -> Vec<BackendDevices> {
    accelerators
        .iter()
        .map(|accelerator| enumerate_one(*accelerator))
        .collect()
}

fn enumerate_one(accelerator: Accelerator) -> BackendDevices {
    let api = accelerator.to_gpu_api();
    match GpuClient::enumerate(api) {
        Ok(listed) => {
            let devices = collect_devices(&listed);
            BackendDevices {
                accelerator,
                available: true,
                devices,
            }
        },
        Err(error) => {
            tracing::debug!(
                accelerator = %accelerator,
                error = %error,
                "could not enumerate backend devices"
            );
            BackendDevices {
                accelerator,
                available: false,
                devices: Vec::new(),
            }
        },
    }
}

fn collect_devices(listed: &[EnumeratedDevice]) -> Vec<Device> {
    let mut devices = Vec::with_capacity(listed.len());

    for entry in listed {
        let device = Device::from_gpu_device(entry.selector);
        if !devices.contains(&device) {
            devices.push(device);
        }
    }

    devices
}

#[cfg(test)]
mod tests {
    use super::*;

    fn enumerated(selector: av_gpu_client::Device, name: &str) -> EnumeratedDevice {
        EnumeratedDevice {
            selector,
            name: name.to_string(),
            vendor_id: 0x1002,
            device_id: 0x1234,
            is_discrete: matches!(selector, av_gpu_client::Device::Discrete { .. }),
            device_memory_bytes: 0,
        }
    }

    #[test]
    fn repeated_selectors_are_deduplicated_in_order() {
        let listed = [
            enumerated(av_gpu_client::Device::Discrete { index: 0 }, "GPU 0"),
            enumerated(av_gpu_client::Device::Integrated { index: 0 }, "iGPU 0"),
            enumerated(av_gpu_client::Device::Discrete { index: 0 }, "GPU 0 dup"),
            enumerated(av_gpu_client::Device::Cpu, "CPU"),
        ];

        let devices = collect_devices(&listed);
        assert_eq!(
            devices,
            vec![
                Device::Discrete { index: 0 },
                Device::Integrated { index: 0 },
                Device::Cpu,
            ]
        );
    }

    #[test]
    fn asking_no_backends_lists_nothing() {
        assert!(enumerate_devices(&[]).is_empty());
    }

    #[cfg(all(feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]
    #[test]
    fn the_built_backend_lists_at_least_one_device_without_repeating_any() {
        use crate::testing::TEST_ACCELERATOR;

        let reported = enumerate_devices(&[TEST_ACCELERATOR]);
        assert_eq!(reported.len(), 1);

        let backend = &reported[0];
        assert_eq!(backend.accelerator, TEST_ACCELERATOR);
        assert!(backend.available, "the {TEST_ACCELERATOR} backend did not start");
        assert!(
            !backend.devices.is_empty(),
            "the {TEST_ACCELERATOR} backend listed no devices"
        );

        let mut unique = backend.devices.clone();
        unique.sort_by_key(|device| device.to_string());
        unique.dedup();
        assert_eq!(
            unique.len(),
            backend.devices.len(),
            "a device was listed more than once: {:?}",
            backend.devices,
        );
    }
}
