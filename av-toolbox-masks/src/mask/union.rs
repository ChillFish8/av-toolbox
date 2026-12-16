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

const NAME: &str = "mask/union";

fn missing_first_mask() -> StageError {
    StageError::msg("mask/union expected a mask in slot 0")
}

fn missing_mask() -> StageError {
    StageError::msg("mask/union expected a mask in every slot")
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct UnionArgs {}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct MaskWordsPush {
    words: u32,
    row_stride: u32,
}

struct UnionMask {
    client: GpuClient,
}

impl StageInstance for UnionMask {}

impl Mask for UnionMask {
    fn select(&mut self, context: &mut FrameContext, mut inputs: Inputs) -> Result<GpuMask, StageError> {
        let first = inputs.take_mask(0).ok_or_else(missing_first_mask)?;

        let meta = first.meta().clone();
        let format = MaskFormat {
            chroma: None,
            ..*first.format()
        };

        let output = context.alloc_mask(&format, meta);
        let samples = output.plane().samples();
        let words = samples.div_ceil(4);
        let max_workgroups = self.client.properties().max_workgroups;

        let copy_kernel = &combine_shaders::COPY_MASK;
        let (copy_groups, copy_stride) = row_stride_1d(words, copy_kernel.workgroup[0], max_workgroups);
        let copy_push = MaskWordsPush {
            words: words as u32,
            row_stride: copy_stride,
        };
        let copy_bindings = [first.plane().as_range(), output.plane().as_range()];
        launch_groups(
            &self.client,
            copy_kernel,
            &[],
            &copy_push,
            &copy_bindings,
            copy_groups,
        )
        .map_err(|error| gpu_error(NAME, error))?;

        let largest_kernel = &combine_shaders::KEEP_LARGEST;
        let (largest_groups, largest_stride) =
            row_stride_1d(words, largest_kernel.workgroup[0], max_workgroups);
        let largest_push = MaskWordsPush {
            words: words as u32,
            row_stride: largest_stride,
        };

        for index in 1..inputs.len() {
            let input = inputs.take_mask(index).ok_or_else(missing_mask)?;
            let bindings = [input.plane().as_range(), output.plane().as_range()];
            launch_groups(
                &self.client,
                largest_kernel,
                &[],
                &largest_push,
                &bindings,
                largest_groups,
            )
            .map_err(|error| gpu_error(NAME, error))?;
        }

        Ok(output)
    }
}

/// Selects every pixel any of its masks selects, keeping the largest sample.
pub(crate) struct Union;

impl StageDefinition for Union {
    type Args = UnionArgs;

    fn package() -> &'static str {
        "mask"
    }

    fn identifier() -> &'static str {
        "union"
    }

    fn description() -> &'static str {
        "Joins masks, selecting every pixel any of them selects."
    }

    fn parallelism(_args: &Self::Args) -> Parallelism {
        Parallelism::Frame
    }

    fn inputs() -> &'static InputSignature {
        const SIGNATURE: &InputSignature = &InputSignature::with_variadic_of(
            &[InputParam::required("input").accepting(StreamType::Mask)],
            StreamType::Mask,
        );
        SIGNATURE
    }
}

impl MaskDefinition for Union {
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
        _args: Self::Args,
        _inputs: BoundInputs,
        _formats: &ResolvedFormats,
    ) -> Result<Box<dyn Mask>, StageError> {
        let client = context.client().clone();

        Ok(Box::new(UnionMask { client }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unknown_argument_is_refused() {
        let parsed = serde_json::from_value::<UnionArgs>(serde_json::json!({ "cut": 3 }));

        assert!(parsed.is_err());
    }
}
