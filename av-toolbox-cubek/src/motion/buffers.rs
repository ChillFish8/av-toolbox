use av_toolbox_gpu::{GpuBuffer, GpuClient, GpuError};

use super::{BlockGrid, FieldPlanes, MotionField, SceneFlag};
use crate::DevicePlane;

/// One field's vector, SAD and confidence buffers on the device.
pub struct FieldBuffers {
    vectors: GpuBuffer,
    sads: GpuBuffer,
    confidence: GpuBuffer,
    grid: BlockGrid,
}

impl FieldBuffers {
    pub fn new(client: &GpuClient, grid: &BlockGrid) -> Result<Self, GpuError> {
        let bytes = (grid.blocks() * size_of::<f32>()).max(4) as u64;
        let vectors = client.alloc(2 * bytes)?;
        let sads = client.alloc(bytes)?;
        let confidence = client.alloc(bytes)?;

        Ok(Self {
            vectors,
            sads,
            confidence,
            grid: *grid,
        })
    }

    /// The buffers as a field in units of `1 / pel` pixel, with its confidence plane only if `scored`.
    pub fn field(&self, pel: u32, scored: bool) -> MotionField<'_> {
        let (vector_width, vector_height) = self.grid.vector_dims();
        let (sad_width, sad_height) = self.grid.sad_dims();

        let planes = FieldPlanes {
            vectors: DevicePlane::whole(&self.vectors, vector_width, vector_height),
            sads: DevicePlane::whole(&self.sads, sad_width, sad_height),
            confidence: scored.then(|| DevicePlane::whole(&self.confidence, sad_width, sad_height)),
        };

        MotionField {
            planes,
            grid: self.grid,
            pel,
        }
    }
}

/// A device plane of scene-change flags, one per field.
pub struct SceneFlags {
    buffer: GpuBuffer,
    count: u32,
}

impl SceneFlags {
    pub fn new(client: &GpuClient, count: u32) -> Result<Self, GpuError> {
        let bytes = (count as usize * size_of::<u32>()).max(4) as u64;
        let buffer = client.alloc(bytes)?;

        Ok(Self { buffer, count })
    }

    /// The flags as a plane `count` wide and 1 high.
    pub fn plane(&self) -> DevicePlane<'_> {
        DevicePlane::whole(&self.buffer, self.count, 1)
    }

    /// The flag of the field at `index`.
    pub fn flag(&self, index: u32) -> SceneFlag<'_> {
        assert!(
            index < self.count,
            "the flag index is {index}, but there are {} flags",
            self.count
        );

        SceneFlag {
            flags: self.plane(),
            index,
        }
    }
}
