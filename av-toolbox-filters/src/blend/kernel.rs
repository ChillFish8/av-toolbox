use av_toolbox_core::{Filter, Inputs, StageError, StageInstance};
use av_toolbox_gpu::{Frame, FrameContext, FrameFormat, GpuClient, Plane, SampleFormat};
use bytemuck::{Pod, Zeroable};

use crate::dispatch::{gpu_error, launch_groups, row_stride_1d};
use crate::shaders::basic;

const STAGE: &str = "blend/masked";

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct BlendPush {
    samples: u32,
    row_stride: u32,
}

fn missing_base() -> StageError {
    StageError::msg("blend/masked expected base in slot 0")
}

fn missing_overlay() -> StageError {
    StageError::msg("blend/masked expected overlay in slot 1")
}

fn missing_mask() -> StageError {
    StageError::msg("blend/masked expected a mask in slot 2")
}

fn missing_channel() -> StageError {
    StageError::msg("blend/masked was handed a frame missing a channel")
}

fn missing_chroma() -> StageError {
    StageError::msg("blend/masked was handed a mask without the chroma plane this frame needs")
}

pub(super) struct MaskedBlend {
    client: GpuClient,
    format: FrameFormat,
    planes: Vec<u8>,
}

impl MaskedBlend {
    pub(super) fn new(client: GpuClient, format: FrameFormat, planes: Vec<u8>) -> Self {
        Self {
            client,
            format,
            planes,
        }
    }

    fn blend(&self, planes: PlaneSet<'_>) -> Result<(), StageError> {
        let samples = planes.output.samples();
        let (kernel, elements) = match self.format.sample {
            SampleFormat::U8 => (&basic::BLEND_U8, samples.div_ceil(4)),
            SampleFormat::F32 => (&basic::BLEND_F32, samples),
            SampleFormat::U16 { .. } => (&basic::BLEND_U16, samples.div_ceil(2)),
        };

        let max_workgroups = self.client.properties().max_workgroups;
        let (groups, row_stride) = row_stride_1d(elements, kernel.workgroup[0], max_workgroups);
        let push = BlendPush {
            samples: samples as u32,
            row_stride,
        };
        let bindings = [
            planes.base.as_range(),
            planes.overlay.as_range(),
            planes.mask.as_range(),
            planes.output.as_range(),
        ];

        launch_groups(&self.client, kernel, &[], &push, &bindings, groups)
            .map_err(|error| gpu_error(STAGE, error))
    }

    fn copy(&self, base: &Plane, output: &Plane) -> Result<(), StageError> {
        self.client
            .copy_range(base.as_range(), output.as_range())
            .map_err(|error| gpu_error(STAGE, error))
    }
}

/// The planes of one channel, plus the mask.
struct PlaneSet<'a> {
    base: &'a Plane,
    overlay: &'a Plane,
    mask: &'a Plane,
    output: &'a Plane,
}

impl StageInstance for MaskedBlend {}

impl Filter for MaskedBlend {
    fn process(&mut self, context: &mut FrameContext, mut inputs: Inputs) -> Result<Vec<Frame>, StageError> {
        let base = inputs.take_frame(0).ok_or_else(missing_base)?;
        let overlay = inputs.take_frame(1).ok_or_else(missing_overlay)?;
        let mask = inputs.take_mask(2).ok_or_else(missing_mask)?;

        let meta = base.meta().clone();
        let output = context.alloc_frame(&self.format, meta);

        for (index, channel) in self.format.channels().iter().enumerate() {
            let base_plane = base.plane(*channel).ok_or_else(missing_channel)?;
            let output_plane = output.plane(*channel).ok_or_else(missing_channel)?;
            let plane_index = index as u8;

            if self.planes.contains(&plane_index) {
                let overlay_plane = overlay.plane(*channel).ok_or_else(missing_channel)?;
                let mask_plane = mask
                    .plane_for(*channel, &self.format)
                    .ok_or_else(missing_chroma)?;
                let planes = PlaneSet {
                    base: base_plane,
                    overlay: overlay_plane,
                    mask: mask_plane,
                    output: output_plane,
                };

                self.blend(planes)?;
            } else {
                self.copy(base_plane, output_plane)?;
            }
        }

        Ok(vec![output])
    }
}
