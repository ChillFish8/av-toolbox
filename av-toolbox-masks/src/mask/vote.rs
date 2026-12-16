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
    GpuError,
    Mask as GpuMask,
    MaskFormat,
    Offered,
    OutputFormats,
    PlaneBuffer,
    ResolvedFormats,
    StreamFormat,
};
use bytemuck::{Pod, Zeroable};
use schemars::JsonSchema;
use serde::Deserialize;

use super::{accepts_mask, produces_mask};
use crate::dispatch::{gpu_error, launch_groups, row_stride_1d};
use crate::shaders::combine as combine_shaders;

const NAME: &str = "mask/vote";

fn missing_first_mask() -> StageError {
    StageError::msg("mask/vote expected a mask in slot 0")
}

fn missing_mask() -> StageError {
    StageError::msg("mask/vote expected a mask in every slot")
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct VoteArgs {
    /// How many inputs have to agree before a pixel is selected.
    #[serde(default = "default_votes")]
    pub(crate) votes: u32,
    /// A pixel votes when its sample is at or above this.
    #[serde(default = "default_threshold")]
    pub(crate) threshold: u8,
}

fn default_votes() -> u32 {
    2
}

fn default_threshold() -> u8 {
    56
}

impl VoteArgs {
    fn validate(&self, inputs: usize) -> Result<(), StageError> {
        let votes = self.votes as usize;
        if votes == 0 || votes > inputs {
            let message = format!(
                "{NAME} needs votes between 1 and its {inputs} inputs, got {}",
                self.votes,
            );
            return Err(StageError::msg(message));
        }

        Ok(())
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ClearVotesPush {
    samples: u32,
    row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct CastVotePush {
    samples: u32,
    row_stride: u32,
    threshold: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct TallyVotesPush {
    samples: u32,
    row_stride: u32,
    votes: u32,
}

struct VoteMask {
    client: GpuClient,
    votes: u32,
    threshold: u32,
}

impl StageInstance for VoteMask {}

impl Mask for VoteMask {
    fn select(&mut self, context: &mut FrameContext, mut inputs: Inputs) -> Result<GpuMask, StageError> {
        let first = inputs.take_mask(0).ok_or_else(missing_first_mask)?;

        let meta = first.meta().clone();
        let format = MaskFormat {
            chroma: None,
            ..*first.format()
        };

        let output = context.alloc_mask(&format, meta);
        let samples = output.plane().samples();
        let max_workgroups = self.client.properties().max_workgroups;

        let tally = context.scratch((samples * size_of::<u32>()).max(4));
        let clear_kernel = &combine_shaders::CLEAR_VOTES;
        let (clear_groups, clear_stride) = row_stride_1d(samples, clear_kernel.workgroup[0], max_workgroups);
        let clear_push = ClearVotesPush {
            samples: samples as u32,
            row_stride: clear_stride,
        };
        let clear_bindings = [tally.as_range()];
        launch_groups(
            &self.client,
            clear_kernel,
            &[],
            &clear_push,
            &clear_bindings,
            clear_groups,
        )
        .map_err(|error| gpu_error(NAME, error))?;

        self.cast(&first, &tally, samples)
            .map_err(|error| gpu_error(NAME, error))?;

        for index in 1..inputs.len() {
            let input = inputs.take_mask(index).ok_or_else(missing_mask)?;

            self.cast(&input, &tally, samples)
                .map_err(|error| gpu_error(NAME, error))?;
        }

        let words = samples.div_ceil(4);
        let tally_kernel = &combine_shaders::TALLY_VOTES;
        let (tally_groups, tally_stride) = row_stride_1d(words, tally_kernel.workgroup[0], max_workgroups);
        let tally_push = TallyVotesPush {
            samples: samples as u32,
            row_stride: tally_stride,
            votes: self.votes,
        };
        let tally_bindings = [tally.as_range(), output.plane().as_range()];
        launch_groups(
            &self.client,
            tally_kernel,
            &[],
            &tally_push,
            &tally_bindings,
            tally_groups,
        )
        .map_err(|error| gpu_error(NAME, error))?;

        Ok(output)
    }
}

impl VoteMask {
    fn cast(&self, input: &GpuMask, tally: &PlaneBuffer, samples: usize) -> Result<(), GpuError> {
        let kernel = &combine_shaders::CAST_VOTE;
        let max_workgroups = self.client.properties().max_workgroups;
        let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
        let push = CastVotePush {
            samples: samples as u32,
            row_stride,
            threshold: self.threshold,
        };
        let bindings = [input.plane().as_range(), tally.as_range()];

        launch_groups(&self.client, kernel, &[], &push, &bindings, groups)
    }
}

/// Selects the pixels at least `votes` of its masks select.
pub(crate) struct Vote;

impl StageDefinition for Vote {
    type Args = VoteArgs;

    fn package() -> &'static str {
        "mask"
    }

    fn identifier() -> &'static str {
        "vote"
    }

    fn description() -> &'static str {
        "Selects the pixels that enough of its input masks agree on."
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

impl MaskDefinition for Vote {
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
        args: &Self::Args,
        chosen: &[Option<StreamFormat>],
    ) -> Result<OutputFormats, StageError> {
        args.validate(chosen.len())?;

        produces_mask(NAME, chosen)
    }

    fn build(
        context: &BuildContext,
        args: Self::Args,
        _inputs: BoundInputs,
        formats: &ResolvedFormats,
    ) -> Result<Box<dyn Mask>, StageError> {
        args.validate(formats.inputs().len())?;

        let client = context.client().clone();

        Ok(Box::new(VoteMask {
            client,
            votes: args.votes,
            threshold: u32::from(args.threshold),
        }))
    }
}

#[cfg(test)]
mod tests {
    use av_toolbox_gpu::SampleFormat;

    use super::*;

    fn capabilities() -> Capabilities {
        av_toolbox_gpu::testing_context().capabilities().clone()
    }

    fn masks(count: usize) -> Vec<Option<StreamFormat>> {
        let format = StreamFormat::Mask(MaskFormat {
            frame_rate: None,
            width: 4,
            height: 4,
            sample: SampleFormat::U8,
            chroma: None,
        });

        vec![Some(format); count]
    }

    #[test]
    fn the_defaults_are_two_votes_at_56() {
        let args: VoteArgs = serde_json::from_value(serde_json::json!({})).expect("the defaults apply");

        assert_eq!(args.votes, 2);
        assert_eq!(args.threshold, 56);
    }

    #[test]
    fn more_votes_than_inputs_is_refused() {
        let args = VoteArgs {
            votes: 4,
            threshold: 56,
        };

        let capabilities = capabilities();
        let inputs = masks(3);
        let error = Vote::produces(&capabilities, &args, &inputs).expect_err("4 of 3 cannot agree");

        assert!(error.to_string().contains("between 1 and its 3 inputs, got 4"));
    }

    #[test]
    fn zero_votes_is_refused() {
        let args = VoteArgs {
            votes: 0,
            threshold: 56,
        };

        let capabilities = capabilities();
        let inputs = masks(3);
        let refused = Vote::produces(&capabilities, &args, &inputs);

        assert!(refused.is_err());
    }
}
