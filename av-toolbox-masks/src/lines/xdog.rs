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
use av_toolbox_cubek::DevicePlane;
use av_toolbox_cubek::blur::{BlurPlanes, Gaussian};
use av_toolbox_cubek::histogram::{BINS, PercentilePlanes, percentile};
use av_toolbox_gpu::{
    BuildContext,
    Capabilities,
    DeviceSide,
    FormatSet,
    FrameContext,
    GpuClient,
    GpuError,
    Mask as GpuMask,
    Offered,
    OutputFormats,
    ResolvedFormats,
    StreamFormat,
};
use bytemuck::{Pod, Zeroable};
use schemars::JsonSchema;
use serde::Deserialize;

use super::arguments::{finite_positive, reachable_sigma};
use crate::dispatch::{gpu_error, launch_groups, row_stride_1d};
use crate::luma::{Luma, accepts_luma, load_luma, produces_luma_mask};
use crate::shaders::lines as lines_shaders;
use crate::sizing::{Scratch, mask_plane};

const NAME: &str = "lines/xdog";

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct XdogArgs {
    /// The deviation of the first, narrower blur.
    #[serde(default = "default_sigma")]
    sigma: f32,
    /// How much wider the second blur is than the first.
    #[serde(default = "default_k")]
    k: f32,
    /// How strongly the wider blur is taken away from the narrower one.
    #[serde(default = "default_tau")]
    tau: f32,
    /// The response at which a sample stops being a line. Found per frame when unset.
    eps: Option<f32>,
    /// How sharply samples fall from line to background. Found per frame when unset.
    phi: Option<f32>,
    /// The percentile of the response that `eps` is taken from when unset.
    #[serde(default = "default_eps_percentile")]
    eps_percentile: f32,
}

fn default_sigma() -> f32 {
    1.0
}

fn default_k() -> f32 {
    1.6
}

fn default_tau() -> f32 {
    0.95
}

fn default_eps_percentile() -> f32 {
    8.0
}

impl XdogArgs {
    fn validate(&self) -> Result<(), StageError> {
        reachable_sigma(NAME, "sigma", self.sigma)?;

        if !self.k.is_finite() {
            let message = format!("{NAME} needs a finite k, got {}", self.k);
            return Err(StageError::msg(message));
        }

        if self.k <= 1.0 {
            let message = format!("{NAME} needs k above 1, got {}", self.k);
            return Err(StageError::msg(message));
        }

        let far_sigma = self.sigma * self.k;
        reachable_sigma(NAME, "sigma * k", far_sigma)?;

        if let Some(phi) = self.phi {
            finite_positive(NAME, "phi", phi)?;
        }

        if !(0.0..=100.0).contains(&self.eps_percentile) {
            let message = format!(
                "{NAME} needs eps_percentile between 0 and 100, got {}",
                self.eps_percentile
            );
            return Err(StageError::msg(message));
        }

        Ok(())
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct DogReducePush {
    samples: u32,
    row_stride: u32,
    wg_row_stride: u32,
    tau: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct FinalizeReducePush {
    wg_count: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ResolveParametersPush {
    fixed_eps: f32,
    fixed_phi: f32,
    automatic_eps: u32,
    automatic_phi: u32,
    samples: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct SoftThresholdReducePush {
    samples: u32,
    row_stride: u32,
    wg_row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct StretchIntoMaskPush {
    samples: u32,
    row_stride: u32,
}

fn no_frame() -> StageError {
    StageError::msg("lines/xdog expected a frame in slot 0")
}

struct XdogMask {
    client: GpuClient,
    luma: Luma,
    near: Gaussian,
    far: Gaussian,
    tau: f32,
    eps: Option<f32>,
    phi: Option<f32>,
    eps_percentile: f32,
}

impl XdogMask {
    /// Finds `eps` and `phi` for this frame's response, leaving them on the device.
    fn parameters(
        &self,
        context: &FrameContext,
        difference: DevicePlane<'_>,
        partials: DevicePlane<'_>,
        wg_count: u32,
    ) -> Result<Scratch, GpuError> {
        let samples = difference.samples();
        let found_eps = Scratch::line::<f32>(context, 1);
        let range = Scratch::line::<f32>(context, 2);
        let totals = Scratch::line::<f32>(context, 2);

        if self.eps.is_none() || self.phi.is_none() {
            let finalize_push = FinalizeReducePush { wg_count };
            let finalize_bindings = [partials.range(), range.plane().range(), totals.plane().range()];
            launch_groups(
                &self.client,
                &lines_shaders::FINALIZE_DOG_STATS,
                &[],
                &finalize_push,
                &finalize_bindings,
                [1, 1, 1],
            )?;
        }

        if self.eps.is_none() {
            let bins = Scratch::line::<u32>(context, BINS as usize);
            let percentile_planes = PercentilePlanes {
                input: difference,
                range: range.plane(),
                bins: bins.plane(),
                result: found_eps.plane(),
            };
            percentile(&self.client, percentile_planes, self.eps_percentile)?;
        }

        let parameters = Scratch::line::<f32>(context, 2);
        let push = ResolveParametersPush {
            fixed_eps: self.eps.unwrap_or(0.0),
            fixed_phi: self.phi.unwrap_or(0.0),
            automatic_eps: u32::from(self.eps.is_none()),
            automatic_phi: u32::from(self.phi.is_none()),
            samples: samples as f32,
        };
        let bindings = [
            found_eps.plane().range(),
            totals.plane().range(),
            parameters.plane().range(),
        ];
        launch_groups(
            &self.client,
            &lines_shaders::RESOLVE_PARAMETERS,
            &[],
            &push,
            &bindings,
            [1, 1, 1],
        )?;

        Ok(parameters)
    }
}

impl StageInstance for XdogMask {}

impl Mask for XdogMask {
    fn select(&mut self, context: &mut FrameContext, mut inputs: Inputs) -> Result<GpuMask, StageError> {
        let frame = inputs.take_frame(0).ok_or_else(no_frame)?;

        let context = &*context;
        let width = self.luma.width;
        let height = self.luma.height;
        let samples = self.luma.samples();
        let max_workgroups = self.client.properties().max_workgroups;

        let luma = Scratch::new::<f32>(context, width, height);
        let luma_plane = luma.plane();
        load_luma(&self.client, NAME, &frame, &self.luma, luma_plane)?;

        let temporary = Scratch::new::<f32>(context, width, height);
        let near = Scratch::new::<f32>(context, width, height);
        let far = Scratch::new::<f32>(context, width, height);

        let near_planes = BlurPlanes {
            input: luma_plane,
            scratch: temporary.plane(),
            output: near.plane(),
        };
        self.near
            .apply(&self.client, near_planes)
            .map_err(|error| gpu_error(NAME, error))?;

        let far_planes = BlurPlanes {
            output: far.plane(),
            ..near_planes
        };
        self.far
            .apply(&self.client, far_planes)
            .map_err(|error| gpu_error(NAME, error))?;

        let difference = Scratch::new::<f32>(context, width, height);
        let dog_kernel = &lines_shaders::DOG_AND_REDUCE;
        let (dog_groups, dog_stride) = row_stride_1d(samples, dog_kernel.workgroup[0], max_workgroups);
        let dog_wg_count = dog_groups[0] * dog_groups[1];
        let dog_partials = Scratch::line::<f32>(context, dog_wg_count as usize * 4);
        let dog_push = DogReducePush {
            samples: samples as u32,
            row_stride: dog_stride,
            wg_row_stride: dog_groups[0],
            tau: self.tau,
        };
        let dog_bindings = [
            near.plane().range(),
            far.plane().range(),
            difference.plane().range(),
            dog_partials.plane().range(),
        ];
        launch_groups(
            &self.client,
            dog_kernel,
            &[],
            &dog_push,
            &dog_bindings,
            dog_groups,
        )
        .map_err(|error| gpu_error(NAME, error))?;

        let difference_plane = difference.plane();
        let parameters = self
            .parameters(context, difference_plane, dog_partials.plane(), dog_wg_count)
            .map_err(|error| gpu_error(NAME, error))?;

        let edges = Scratch::new::<f32>(context, width, height);
        let soft_kernel = &lines_shaders::SOFT_THRESHOLD_AND_REDUCE;
        let (soft_groups, soft_stride) = row_stride_1d(samples, soft_kernel.workgroup[0], max_workgroups);
        let soft_wg_count = soft_groups[0] * soft_groups[1];
        let edge_partials = Scratch::line::<f32>(context, soft_wg_count as usize * 2);
        let soft_push = SoftThresholdReducePush {
            samples: samples as u32,
            row_stride: soft_stride,
            wg_row_stride: soft_groups[0],
        };
        let soft_bindings = [
            difference.plane().range(),
            parameters.plane().range(),
            edges.plane().range(),
            edge_partials.plane().range(),
        ];
        launch_groups(
            &self.client,
            soft_kernel,
            &[],
            &soft_push,
            &soft_bindings,
            soft_groups,
        )
        .map_err(|error| gpu_error(NAME, error))?;

        let range = Scratch::line::<f32>(context, 2);
        let finalize_extremes_push = FinalizeReducePush {
            wg_count: soft_wg_count,
        };
        let finalize_extremes_bindings = [edge_partials.plane().range(), range.plane().range()];
        launch_groups(
            &self.client,
            &lines_shaders::FINALIZE_EXTREMES,
            &[],
            &finalize_extremes_push,
            &finalize_extremes_bindings,
            [1, 1, 1],
        )
        .map_err(|error| gpu_error(NAME, error))?;

        let meta = frame.meta().clone();
        let format = self.luma.mask_format();
        let output = context.alloc_mask(&format, meta);
        let words = samples.div_ceil(4);
        let stretch_kernel = &lines_shaders::STRETCH_INTO_MASK;
        let (stretch_groups, stretch_stride) =
            row_stride_1d(words, stretch_kernel.workgroup[0], max_workgroups);
        let stretch_push = StretchIntoMaskPush {
            samples: samples as u32,
            row_stride: stretch_stride,
        };
        let stretch_bindings = [
            edges.plane().range(),
            range.plane().range(),
            mask_plane(&output).range(),
        ];
        launch_groups(
            &self.client,
            stretch_kernel,
            &[],
            &stretch_push,
            &stretch_bindings,
            stretch_groups,
        )
        .map_err(|error| gpu_error(NAME, error))?;

        Ok(output)
    }
}

/// Finds line art with an extended difference of gaussians.
pub(crate) struct Xdog;

impl StageDefinition for Xdog {
    type Args = XdogArgs;

    fn package() -> &'static str {
        "lines"
    }

    fn identifier() -> &'static str {
        "xdog"
    }

    fn description() -> &'static str {
        "Finds line art by taking a wide blur of the luma away from a narrow one."
    }

    fn parallelism(_args: &Self::Args) -> Parallelism {
        Parallelism::Frame
    }

    fn inputs() -> &'static InputSignature {
        const SIGNATURE: &InputSignature =
            &InputSignature::new(&[InputParam::required("input").accepting(StreamType::Frames)]);
        SIGNATURE
    }
}

impl MaskDefinition for Xdog {
    type Side = DeviceSide;

    fn accepts_input(
        _capabilities: &Capabilities,
        _args: &Self::Args,
        _index: usize,
        offered: StreamFormat,
        _inputs: &[Offered],
    ) -> Result<FormatSet, StageError> {
        accepts_luma(NAME, offered)
    }

    fn produces(
        _capabilities: &Capabilities,
        args: &Self::Args,
        chosen: &[Option<StreamFormat>],
    ) -> Result<OutputFormats, StageError> {
        args.validate()?;

        produces_luma_mask(NAME, chosen)
    }

    fn build(
        context: &BuildContext,
        args: Self::Args,
        _inputs: BoundInputs,
        formats: &ResolvedFormats,
    ) -> Result<Box<dyn Mask>, StageError> {
        args.validate()?;

        let luma = Luma::from_formats(NAME, formats)?;
        let client = context.client().clone();
        let near = Gaussian::new(&client, args.sigma).map_err(|error| gpu_error(NAME, error))?;
        let far_sigma = args.sigma * args.k;
        let far = Gaussian::new(&client, far_sigma).map_err(|error| gpu_error(NAME, error))?;

        Ok(Box::new(XdogMask {
            client,
            luma,
            near,
            far,
            tau: args.tau,
            eps: args.eps,
            phi: args.phi,
            eps_percentile: args.eps_percentile,
        }))
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn args(value: serde_json::Value) -> XdogArgs {
        serde_json::from_value(value).expect("the args parse")
    }

    #[test]
    fn the_defaults_are_sigma_1_k_1_6_tau_0_95() {
        let defaults = args(json!({}));

        assert_eq!(defaults.sigma, 1.0);
        assert_eq!(defaults.k, 1.6);
        assert_eq!(defaults.tau, 0.95);
        assert_eq!(defaults.eps, None);
        assert_eq!(defaults.phi, None);
        assert_eq!(defaults.eps_percentile, 8.0);
        assert!(defaults.validate().is_ok());
    }

    #[test]
    fn a_zero_sigma_is_refused() {
        let error = args(json!({ "sigma": 0.0 }))
            .validate()
            .expect_err("sigma must be positive");

        assert!(error.to_string().contains("lines/xdog needs sigma above 0"));
    }

    #[test]
    fn a_k_of_one_is_refused() {
        assert!(args(json!({ "k": 1.0 })).validate().is_err());
    }

    #[test]
    fn a_zero_phi_is_refused() {
        assert!(args(json!({ "phi": 0.0 })).validate().is_err());
    }

    fn refusal(args: XdogArgs) -> String {
        let error = args.validate().expect_err("the args should be refused");

        error.to_string()
    }

    #[test]
    fn a_nan_sigma_is_refused() {
        let defaults = args(json!({}));
        let message = refusal(XdogArgs {
            sigma: f32::NAN,
            ..defaults
        });

        assert!(
            message.contains("lines/xdog needs a finite sigma, got NaN"),
            "{message}"
        );
    }

    #[test]
    fn an_infinite_sigma_is_refused() {
        let defaults = args(json!({}));
        let message = refusal(XdogArgs {
            sigma: f32::INFINITY,
            ..defaults
        });

        assert!(
            message.contains("lines/xdog needs a finite sigma, got inf"),
            "{message}"
        );
    }

    #[test]
    fn a_sigma_too_wide_to_blur_is_refused() {
        let wide = args(json!({ "sigma": 1.0e9 }));
        let message = refusal(wide);

        assert!(
            message.contains("lines/xdog needs sigma of at most 1024"),
            "{message}"
        );
    }

    #[test]
    fn a_nan_k_is_refused() {
        let defaults = args(json!({}));
        let message = refusal(XdogArgs {
            k: f32::NAN,
            ..defaults
        });

        assert!(
            message.contains("lines/xdog needs a finite k, got NaN"),
            "{message}"
        );
    }

    #[test]
    fn an_infinite_k_is_refused() {
        let defaults = args(json!({}));
        let message = refusal(XdogArgs {
            k: f32::INFINITY,
            ..defaults
        });

        assert!(
            message.contains("lines/xdog needs a finite k, got inf"),
            "{message}"
        );
    }

    #[test]
    fn a_k_widening_the_blur_too_far_is_refused() {
        let widened = args(json!({ "sigma": 1000.0, "k": 1.6 }));
        let message = refusal(widened);

        assert!(
            message.contains("lines/xdog needs sigma * k of at most 1024"),
            "{message}"
        );
    }

    #[test]
    fn a_nan_phi_is_refused() {
        let defaults = args(json!({}));
        let message = refusal(XdogArgs {
            phi: Some(f32::NAN),
            ..defaults
        });

        assert!(
            message.contains("lines/xdog needs a finite phi, got NaN"),
            "{message}"
        );
    }

    #[test]
    fn an_infinite_phi_is_refused() {
        let defaults = args(json!({}));
        let message = refusal(XdogArgs {
            phi: Some(f32::INFINITY),
            ..defaults
        });

        assert!(
            message.contains("lines/xdog needs a finite phi, got inf"),
            "{message}"
        );
    }

    #[test]
    fn a_percentile_past_100_is_refused() {
        assert!(args(json!({ "eps_percentile": 101.0 })).validate().is_err());
    }
}
