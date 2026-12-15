use av_toolbox_cubek::DevicePlane;
use av_toolbox_cubek::blur::{BlurPlanes, Gaussian};
use av_toolbox_cubek::labels::{CountPlanes, KeepPlanes, LabelPlanes, count, keep, label};
use av_toolbox_gpu::{FrameContext, GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::Shadows;
use super::clahe::{EqualisePlanes, equalise};
use crate::dispatch::{launch_2d, launch_groups, row_stride_1d};
use crate::shaders::lines as lines_shaders;
use crate::sizing::Scratch;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ShadowBilateralPush {
    width: u32,
    height: u32,
    colour_sigma: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct DivideOutLightPush {
    samples: u32,
    row_stride: u32,
}

/// Evens out the lighting of a luma plane.
pub(super) struct ShadowRecovery {
    light: Gaussian,
    colour_sigma: f32,
    clip: f32,
}

impl ShadowRecovery {
    pub(super) fn new(client: &GpuClient, shadows: &Shadows) -> Result<Self, GpuError> {
        let light = Gaussian::new(client, shadows.blur_sigma)?;

        Ok(Self {
            light,
            colour_sigma: shadows.denoise / 255.0,
            clip: shadows.clahe_clip,
        })
    }

    /// Writes `luma` denoised, divided by its own lighting and equalised into `output`.
    pub(super) fn flatten(
        &self,
        client: &GpuClient,
        context: &FrameContext,
        luma: DevicePlane<'_>,
        output: DevicePlane<'_>,
    ) -> Result<(), GpuError> {
        let width = luma.width();
        let height = luma.height();
        let samples = luma.samples();

        let denoised = Scratch::new::<f32>(context, width, height);
        let bilateral_push = ShadowBilateralPush {
            width,
            height,
            colour_sigma: self.colour_sigma,
        };
        let bilateral_bindings = [luma.range(), denoised.plane().range()];
        launch_2d(
            client,
            &lines_shaders::BILATERAL,
            &[],
            &bilateral_push,
            &bilateral_bindings,
            width,
            height,
        )?;

        let temporary = Scratch::new::<f32>(context, width, height);
        let blurred = Scratch::new::<f32>(context, width, height);
        let light_planes = BlurPlanes {
            input: denoised.plane(),
            scratch: temporary.plane(),
            output: blurred.plane(),
        };
        self.light.apply(client, light_planes)?;

        let evened = Scratch::new::<f32>(context, width, height);
        let divide_kernel = &lines_shaders::DIVIDE_OUT_LIGHT;
        let max_workgroups = client.properties().max_workgroups;
        let (divide_groups, divide_stride) =
            row_stride_1d(samples, divide_kernel.workgroup[0], max_workgroups);
        let divide_push = DivideOutLightPush {
            samples: samples as u32,
            row_stride: divide_stride,
        };
        let divide_bindings = [
            denoised.plane().range(),
            blurred.plane().range(),
            evened.plane().range(),
        ];
        launch_groups(
            client,
            divide_kernel,
            &[],
            &divide_push,
            &divide_bindings,
            divide_groups,
        )?;

        let equalise_planes = EqualisePlanes {
            input: evened.plane(),
            output,
        };
        equalise(client, context, equalise_planes, self.clip)
    }
}

/// Copies `lines` into `output`, leaving out groups of fewer than `min_speck` line samples.
pub(super) fn remove_specks(
    client: &GpuClient,
    context: &FrameContext,
    lines: DevicePlane<'_>,
    output: DevicePlane<'_>,
    min_speck: u32,
) -> Result<(), GpuError> {
    let width = lines.width();
    let height = lines.height();

    let labels = Scratch::new::<u32>(context, width, height);
    let label_planes = LabelPlanes {
        marks: lines,
        labels: labels.plane(),
    };
    label(client, label_planes)?;

    let counts = Scratch::new::<u32>(context, width, height);
    let count_planes = CountPlanes {
        labels: labels.plane(),
        marks: lines,
        counts: counts.plane(),
    };
    count(client, count_planes)?;

    let keep_planes = KeepPlanes {
        labels: labels.plane(),
        counts: counts.plane(),
        output,
    };
    keep(client, keep_planes, min_speck)
}
