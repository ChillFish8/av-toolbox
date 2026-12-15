use av_toolbox_cubek::DevicePlane;
use av_toolbox_gpu::{GpuClient, GpuError};

/// Writes `round(clamp(v, 0, peak) * 255 / peak)` from `input` into `output` as u8.
pub fn store_mask(
    client: &GpuClient,
    input: DevicePlane<'_>,
    output: DevicePlane<'_>,
    peak: f32,
) -> Result<(), GpuError> {
    crate::luma::store_mask(client, input, output, peak)
}
