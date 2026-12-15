use av_toolbox_core::{Filter, Inputs, StageError, StageInstance};
use av_toolbox_gpu::{
    Channel,
    Frame,
    FrameContext,
    FrameFormat,
    FrameLayout,
    GpuClient,
    Plane,
    SampleFormat,
};
use bytemuck::{Pod, Zeroable};

use super::{Edges, cropped};
use crate::dispatch::{gpu_error, launch_groups, row_stride_1d};
use crate::shaders::basic;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct CropPush {
    samples: u32,
    row_stride: u32,
    input_width: u32,
    output_width: u32,
    left: u32,
    top: u32,
}

/// Where one plane's window starts, in that plane's own samples.
fn plane_offset(layout: FrameLayout, channel: Channel, edges: &Edges) -> (u32, u32) {
    let FrameLayout::Yuv { subsampling } = layout else {
        return (edges.left, edges.top);
    };

    if channel == Channel::Y {
        return (edges.left, edges.top);
    }

    let (factor_x, factor_y) = subsampling.factors();
    (edges.left / factor_x, edges.top / factor_y)
}

fn missing_input(stage: &str) -> StageError {
    let message = format!("{stage} expected a frame in slot 0");

    StageError::msg(message)
}

fn missing_channel(stage: &str) -> StageError {
    let message = format!("{stage} was handed a frame missing a channel");

    StageError::msg(message)
}

/// Copies one window out of every plane of a frame.
pub(crate) struct Cropper {
    client: GpuClient,
    stage: &'static str,
    input: FrameFormat,
    output: FrameFormat,
    edges: Edges,
}

impl Cropper {
    pub(crate) fn new(
        client: GpuClient,
        stage: &'static str,
        input: FrameFormat,
        edges: Edges,
    ) -> Result<Self, StageError> {
        let output = cropped(&input, &edges, stage)?;

        Ok(Self {
            client,
            stage,
            input,
            output,
            edges,
        })
    }

    fn crop_plane(&self, channel: Channel, input: &Plane, output: &Plane) -> Result<(), StageError> {
        let (input_width, _) = input.dimensions();
        let (output_width, _) = output.dimensions();
        let (left, top) = plane_offset(self.input.layout, channel, &self.edges);
        let samples = output.samples();

        let (kernel, elements) = match self.input.sample {
            SampleFormat::U8 => (&basic::CROP_U8, samples.div_ceil(4)),
            SampleFormat::U16 { .. } => (&basic::CROP_U16, samples.div_ceil(2)),
            SampleFormat::F32 => (&basic::CROP_U32, samples),
        };

        let max_workgroups = self.client.properties().max_workgroups;
        let (groups, row_stride) = row_stride_1d(elements, kernel.workgroup[0], max_workgroups);
        let push = CropPush {
            samples: samples as u32,
            row_stride,
            input_width,
            output_width,
            left,
            top,
        };
        let bindings = [input.as_range(), output.as_range()];

        launch_groups(&self.client, kernel, &[], &push, &bindings, groups)
            .map_err(|error| gpu_error(self.stage, error))
    }
}

impl StageInstance for Cropper {}

impl Filter for Cropper {
    fn process(&mut self, context: &mut FrameContext, mut inputs: Inputs) -> Result<Vec<Frame>, StageError> {
        let Some(input) = inputs.take_frame(0) else {
            return Err(missing_input(self.stage));
        };

        if self.edges.is_zero() {
            return Ok(vec![input]);
        }

        let meta = input.meta().clone();
        let output = context.alloc_frame(&self.output, meta);

        for channel in self.output.channels() {
            let Some(input_plane) = input.plane(*channel) else {
                return Err(missing_channel(self.stage));
            };

            let Some(output_plane) = output.plane(*channel) else {
                return Err(missing_channel(self.stage));
            };

            self.crop_plane(*channel, input_plane, output_plane)?;
        }

        Ok(vec![output])
    }
}
