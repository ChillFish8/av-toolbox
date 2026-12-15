use av_toolbox_core::{
    BoundInputs,
    InputParam,
    InputSignature,
    Inputs,
    Mask,
    MaskDefinition,
    Parallelism,
    StageDefinition,
    StageError,
    StageInstance,
    StreamType,
};
use av_toolbox_gpu::{
    BuildContext,
    Capabilities,
    DeviceSide,
    FormatSet,
    FrameContext,
    GpuClient,
    Mask as GpuMask,
    MaskFormat,
    Offered,
    OutputFormats,
    ResolvedFormats,
    StreamFormat,
};
use bytemuck::{Pod, Zeroable};
use schemars::JsonSchema;
use serde::Deserialize;

use super::{accepts_mask, produces_mask};
use crate::dispatch::{gpu_error, launch_groups, row_stride_1d};
use crate::shaders::combine as combine_shaders;

const NAME: &str = "mask/threshold";

fn missing_mask() -> StageError {
    StageError::msg("mask/threshold expected a mask in slot 0")
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct ThresholdArgs {
    /// Samples at or above this become 255, and the rest 0.
    #[serde(default = "default_cutoff")]
    pub(crate) cutoff: u8,
}

fn default_cutoff() -> u8 {
    128
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct HardenPush {
    samples: u32,
    row_stride: u32,
    cutoff: u32,
}

struct ThresholdMask {
    client: GpuClient,
    cutoff: u8,
}

impl StageInstance for ThresholdMask {}

impl Mask for ThresholdMask {
    fn select(&mut self, context: &mut FrameContext, mut inputs: Inputs) -> Result<GpuMask, StageError> {
        let input = inputs.take_mask(0).ok_or_else(missing_mask)?;

        let meta = input.meta().clone();
        let format = MaskFormat {
            chroma: None,
            ..*input.format()
        };

        let output = context.alloc_mask(&format, meta);
        let samples = output.plane().samples();
        let words = samples.div_ceil(4);
        let kernel = &combine_shaders::HARDEN;
        let max_workgroups = self.client.properties().max_workgroups;
        let (groups, row_stride) = row_stride_1d(words, kernel.workgroup[0], max_workgroups);
        let push = HardenPush {
            samples: samples as u32,
            row_stride,
            cutoff: u32::from(self.cutoff),
        };
        let bindings = [input.plane().as_range(), output.plane().as_range()];
        launch_groups(&self.client, kernel, &[], &push, &bindings, groups)
            .map_err(|error| gpu_error(NAME, error))?;

        Ok(output)
    }
}

/// Hardens a mask to 0 or 255 at a cutoff.
pub(crate) struct Threshold;

impl StageDefinition for Threshold {
    type Args = ThresholdArgs;

    fn package() -> &'static str {
        "mask"
    }

    fn identifier() -> &'static str {
        "threshold"
    }

    fn description() -> &'static str {
        "Hardens a mask so every pixel is either fully selected or background."
    }

    fn parallelism(_args: &Self::Args) -> Parallelism {
        Parallelism::Frame
    }

    fn inputs() -> &'static InputSignature {
        const SIGNATURE: &InputSignature =
            &InputSignature::new(&[InputParam::required("input").accepting(StreamType::Mask)]);
        SIGNATURE
    }
}

impl MaskDefinition for Threshold {
    type Side = DeviceSide;

    fn accepts_input(
        _capabilities: &Capabilities,
        _args: &Self::Args,
        _index: usize,
        offered: StreamFormat,
        _inputs: &[Offered],
    ) -> Result<FormatSet, StageError> {
        accepts_mask(NAME, offered)
    }

    fn produces(
        _capabilities: &Capabilities,
        _args: &Self::Args,
        chosen: &[Option<StreamFormat>],
    ) -> Result<OutputFormats, StageError> {
        produces_mask(NAME, chosen)
    }

    fn build(
        context: &BuildContext,
        args: Self::Args,
        _inputs: BoundInputs,
        _formats: &ResolvedFormats,
    ) -> Result<Box<dyn Mask>, StageError> {
        let client = context.client().clone();

        Ok(Box::new(ThresholdMask {
            client,
            cutoff: args.cutoff,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cutoff_defaults_to_128() {
        let args: ThresholdArgs = serde_json::from_value(serde_json::json!({})).expect("the defaults apply");

        assert_eq!(args.cutoff, 128);
    }

    #[test]
    fn an_unknown_argument_is_refused() {
        let parsed = serde_json::from_value::<ThresholdArgs>(serde_json::json!({ "cut": 3 }));

        assert!(parsed.is_err());
    }
}
