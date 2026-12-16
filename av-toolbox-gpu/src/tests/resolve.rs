use av_gpu_client::{DeviceProperties, EnumeratedDevice, GpuFeatures};

use crate::Device;
use crate::resolve::match_enumerated;

fn properties(vendor_id: u32, device_id: u32, name: &str) -> DeviceProperties {
    DeviceProperties {
        name: name.to_string(),
        vendor_id,
        device_id,
        driver_version: 1,
        subgroup_size: 32,
        pinnable_subgroup_sizes: None,
        supports_f16: false,
        enabled_features: GpuFeatures::none(),
        cooperative_matrices: Vec::new(),
        max_workgroups: [65535, 65535, 65535],
        max_shared_bytes: 32768,
        max_workgroup_invocations: 1024,
        max_workgroup_size: [1024, 1024, 64],
        host_mapped_device_memory: false,
        device_memory_bytes: 0,
        storage_offset_alignment: 16,
    }
}

fn enumerated(
    selector: av_gpu_client::Device,
    vendor_id: u32,
    device_id: u32,
    name: &str,
) -> EnumeratedDevice {
    EnumeratedDevice {
        selector,
        name: name.to_string(),
        vendor_id,
        device_id,
        is_discrete: matches!(selector, av_gpu_client::Device::Discrete { .. }),
        device_memory_bytes: 0,
    }
}

#[test]
fn matching_vendor_device_and_name_resolves_to_enumerated_selector() {
    let listed = [
        enumerated(
            av_gpu_client::Device::Integrated { index: 0 },
            0x8086,
            0x1111,
            "iGPU",
        ),
        enumerated(
            av_gpu_client::Device::Discrete { index: 0 },
            0x1002,
            0x2222,
            "dGPU",
        ),
    ];
    let props = properties(0x1002, 0x2222, "dGPU");

    assert_eq!(match_enumerated(&listed, &props), Device::Discrete { index: 0 });
}

#[test]
fn unmatched_properties_stay_default() {
    let listed = [enumerated(
        av_gpu_client::Device::Discrete { index: 0 },
        0x1002,
        0x2222,
        "dGPU",
    )];
    let props = properties(0x10de, 0x9999, "Other GPU");

    assert_eq!(match_enumerated(&listed, &props), Device::Default);
}

#[test]
fn empty_enumerated_list_stays_default() {
    let props = properties(0x1002, 0x2222, "dGPU");

    assert_eq!(match_enumerated(&[], &props), Device::Default);
}
