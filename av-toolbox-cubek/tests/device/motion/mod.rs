mod buffers;
mod compensate;
mod mask;
mod normalise;
mod quality;
mod scene;
mod search;

use av_toolbox_cubek::motion::{FieldBuffers, PlaneScale, Pyramid, level_dims};
use av_toolbox_cubek::testing::{ReferenceField, assert_same_plane};
use av_toolbox_gpu::{GpuBuffer, GpuClient, Subsampling};

use crate::support::{empty, plane, read_f32, upload_f32};

/// The scale of the chroma planes of a 4:2:0 frame.
pub(crate) const CHROMA: PlaneScale = PlaneScale::from_factors(Subsampling::Yuv420.factors());

/// One frame's pyramid on the device, level 0 uploaded and the rest left for the pyramid build.
pub(crate) struct DevicePyramid {
    levels: Vec<(GpuBuffer, u32, u32)>,
}

impl DevicePyramid {
    pub(crate) fn upload(client: &GpuClient, luma: &[f32], width: u32, height: u32, levels: u32) -> Self {
        let mut buffers = vec![(upload_f32(client, luma), width, height)];
        for level in 1..levels {
            let (level_width, level_height) = level_dims(width, height, level);
            let bytes = (level_width * level_height) as usize * size_of::<f32>();
            buffers.push((empty(client, bytes), level_width, level_height));
        }

        Self { levels: buffers }
    }

    pub(crate) fn pyramid(&self) -> Pyramid<'_> {
        let levels = self
            .levels
            .iter()
            .map(|(buffer, width, height)| plane(buffer, *width, *height))
            .collect();

        Pyramid { levels }
    }

    pub(crate) fn read(&self, client: &GpuClient) -> Vec<Vec<f32>> {
        self.levels
            .iter()
            .map(|(buffer, _, _)| read_f32(client, buffer))
            .collect()
    }
}

/// The field in `buffers` as the CPU reference lays it out, its confidence empty unless `scored`.
pub(crate) fn read_field(client: &GpuClient, buffers: &FieldBuffers, scored: bool) -> ReferenceField {
    let planes = buffers.field(1, scored).planes;
    let vectors = client
        .read::<i32>(planes.vectors.range().buffer)
        .expect("the device should hand back the vectors");
    let confidence = match planes.confidence {
        Some(confidence) => read_f32(client, confidence.range().buffer),
        None => Vec::new(),
    };

    ReferenceField {
        vectors,
        sads: read_f32(client, planes.sads.range().buffer),
        confidence,
    }
}

/// Panics where the vectors or SADs of `found` differ from `expected`, a field `across` blocks wide.
fn assert_same_field(found: &ReferenceField, expected: &ReferenceField, across: u32, label: &str) {
    let vectors_label = format!("{label} vectors");
    let sads_label = format!("{label} sads");

    assert_same_plane(&found.vectors, &expected.vectors, 2 * across, &vectors_label);
    assert_same_plane(&found.sads, &expected.sads, across, &sads_label);
}
