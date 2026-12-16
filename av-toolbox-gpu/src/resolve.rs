use av_gpu_client::{DeviceProperties, EnumeratedDevice, GpuClient};

use crate::{Accelerator, Device};

/// Resolves [Device::Default] to the concrete enumerated selector matching `properties`.
///
/// Non-default selectors are returned unchanged. When `properties` does not match any enumerated
/// device, [Device::Default] is preserved.
pub(crate) fn resolved_selector(
    accelerator: Accelerator,
    selector: Device,
    properties: &DeviceProperties,
) -> Device {
    if selector != Device::Default {
        return selector;
    }

    let Ok(listed) = GpuClient::enumerate(accelerator.to_gpu_api()) else {
        return Device::Default;
    };

    match_enumerated(&listed, properties)
}

/// Finds the enumerated device selector matching `properties` by vendor, device ID and name.
pub(crate) fn match_enumerated(listed: &[EnumeratedDevice], properties: &DeviceProperties) -> Device {
    let matched = listed.iter().find(|entry| {
        entry.vendor_id == properties.vendor_id
            && entry.device_id == properties.device_id
            && entry.name == properties.name
    });

    match matched {
        Some(entry) => Device::from_gpu_device(entry.selector),
        None => Device::Default,
    }
}
