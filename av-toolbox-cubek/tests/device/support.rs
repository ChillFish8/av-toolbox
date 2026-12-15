use av_toolbox_cubek::DevicePlane;
#[cfg(any())]
use av_toolbox_cubek::depth::Element;
use av_toolbox_gpu::{Backend, GpuBuffer, GpuClient, test_device};

pub fn backend() -> Backend {
    Backend::open_default(test_device()).expect("a backend should open")
}

pub fn upload_f32(client: &GpuClient, values: &[f32]) -> GpuBuffer {
    if values.is_empty() {
        return empty(client, 0);
    }

    client
        .upload(values)
        .expect("the device should upload f32 values")
}

pub fn upload_f16(client: &GpuClient, values: &[f32]) -> GpuBuffer {
    if values.is_empty() {
        return empty(client, 0);
    }

    let mut bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| half::f16::from_f32(*value).to_le_bytes())
        .collect();
    let aligned = bytes.len().div_ceil(4) * 4;
    bytes.resize(aligned, 0);

    client
        .upload(&bytes)
        .expect("the device should upload f16 values")
}

pub fn upload_u32(client: &GpuClient, values: &[u32]) -> GpuBuffer {
    if values.is_empty() {
        return empty(client, 0);
    }

    client
        .upload(values)
        .expect("the device should upload u32 values")
}

pub fn upload_u8(client: &GpuClient, values: &[u8]) -> GpuBuffer {
    let aligned = values.len().max(1).div_ceil(4) * 4;
    if aligned == values.len() {
        return client.upload(values).expect("the device should upload u8 values");
    }

    let mut padded = Vec::with_capacity(aligned);
    padded.extend_from_slice(values);
    padded.resize(aligned, 0);

    client
        .upload(&padded)
        .expect("the device should upload padded u8 values")
}

pub fn empty(client: &GpuClient, bytes: usize) -> GpuBuffer {
    let alloc_bytes = bytes.max(1).div_ceil(4) as u64 * 4;

    client
        .alloc(alloc_bytes)
        .expect("the device should allocate a buffer")
}

pub fn read_f32(client: &GpuClient, buffer: &GpuBuffer) -> Vec<f32> {
    client
        .read::<f32>(buffer)
        .expect("the device should hand back the f32 buffer")
}

pub fn read_f16(client: &GpuClient, buffer: &GpuBuffer, samples: usize) -> Vec<f32> {
    let bytes = client
        .read::<u8>(buffer)
        .expect("the device should hand back the f16 buffer");
    let exact = &bytes[..samples * 2];
    let (pairs, _) = exact.as_chunks::<2>();

    pairs
        .iter()
        .map(|pair| half::f16::from_le_bytes(*pair).to_f32())
        .collect()
}

pub fn read_u32(client: &GpuClient, buffer: &GpuBuffer) -> Vec<u32> {
    client
        .read::<u32>(buffer)
        .expect("the device should hand back the u32 buffer")
}

pub fn read_u8(client: &GpuClient, buffer: &GpuBuffer, exact_bytes: usize) -> Vec<u8> {
    let bytes = client
        .read::<u8>(buffer)
        .expect("the device should hand back the u8 buffer");

    bytes[..exact_bytes].to_vec()
}

/// A plane over `buffer`, which the caller made large enough.
pub fn plane(buffer: &GpuBuffer, width: u32, height: u32) -> DevicePlane<'_> {
    DevicePlane::whole(buffer, width, height)
}

// Slice 1A: core-ops

#[cfg(any())]
pub fn to_bytes(values: &[u16], element: Element) -> Vec<u8> {
    match element {
        Element::U8 => values.iter().map(|value| *value as u8).collect(),
        Element::U16 => values.iter().flat_map(|value| value.to_le_bytes()).collect(),
    }
}

#[cfg(any())]
pub fn from_bytes(bytes: &[u8], element: Element) -> Vec<u16> {
    match element {
        Element::U8 => bytes.iter().map(|value| u16::from(*value)).collect(),
        Element::U16 => {
            let (pairs, _) = bytes.as_chunks::<2>();
            pairs.iter().map(|pair| u16::from_le_bytes(*pair)).collect()
        },
    }
}

pub fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());

    for (index, (got, want)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (got - want).abs() <= tolerance,
            "sample {index} was {got}, expected {want} within {tolerance}",
        );
    }
}

/// A plane of seeded pseudo-random samples between 0 and 1.
pub fn seeded_plane(width: u32, height: u32) -> Vec<f32> {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;

    (0..width * height)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1u64 << 24) as f32
        })
        .collect()
}
