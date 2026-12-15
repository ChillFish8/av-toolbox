mod body;
mod ends;
mod tiling;
mod tune;
mod winograd;

use av_toolbox_cubek::artcnn::Precision;
use av_toolbox_gpu::{GpuBuffer, GpuClient};

use crate::support::{read_f16, read_f32, upload_f16, upload_f32};

pub fn upload_maps(client: &GpuClient, values: &[f32], precision: Precision) -> GpuBuffer {
    match precision {
        Precision::F16 => upload_f16(client, values),
        Precision::F32 => upload_f32(client, values),
    }
}

pub fn read_maps(client: &GpuClient, buffer: &GpuBuffer, count: usize, precision: Precision) -> Vec<f32> {
    match precision {
        Precision::F16 => read_f16(client, buffer, count),
        Precision::F32 => read_f32(client, buffer)[..count].to_vec(),
    }
}

/// A plane of `width` by `height` with texture, edges and flat areas, in `0..=1`.
pub fn textured(width: u32, height: u32) -> Vec<f32> {
    let mut plane = Vec::new();

    for row in 0..height {
        for column in 0..width {
            let wave = ((column as f32 * 0.7).sin() * (row as f32 * 0.45).cos() + 1.0) * 0.4;
            let edge = if column + row / 2 > width / 2 { 0.15 } else { 0.0 };
            plane.push((wave + edge).clamp(0.0, 1.0));
        }
    }

    plane
}
