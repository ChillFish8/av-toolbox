use av_toolbox_cubek::DevicePlane;
use av_toolbox_cubek::resize::{Kernel, ResizePlanes, Samples, Weights, apply, taps, upload};
use av_toolbox_gpu::{
    BuildContext,
    FrameContext,
    GpuClient,
    Mask as DeviceMask,
    MaskChroma,
    MaskFormat,
    ResolvedFormats,
    SampleFormat,
    StreamFormat,
};

use crate::{BuiltMask, Inputs, Mask, Sided, StageError, StageInstance};

/// A device mask whose output also carries a chroma plane, downscaled from its full plane.
pub(crate) struct ChromaMask {
    inner: Box<dyn Mask>,
    client: GpuClient,
    width: u32,
    height: u32,
    chroma: MaskChroma,
    across: Weights,
    down: Weights,
}

impl ChromaMask {
    /// Wraps `inner`, building the bilinear weight tables for masks of `format` once.
    ///
    /// Each axis is scaled by its subsampling factor and offset to where the chroma location places
    /// a chroma sample.
    pub(crate) fn new(
        inner: Box<dyn Mask>,
        client: GpuClient,
        format: &MaskFormat,
        chroma: MaskChroma,
    ) -> Result<Self, StageError> {
        let (factor_x, factor_y) = chroma.factors();
        let (offset_x, offset_y) = chroma.location.offsets(factor_x, factor_y);
        let (chroma_width, chroma_height) = chroma.subsampling.chroma_dimensions(format.width, format.height);

        let across_taps = taps(chroma_width, factor_x as f32, offset_x, &Kernel::Bilinear);
        let down_taps = taps(chroma_height, factor_y as f32, offset_y, &Kernel::Bilinear);
        let across = upload(&client, &across_taps).map_err(|error| StageError::msg(error.to_string()))?;
        let down = upload(&client, &down_taps).map_err(|error| StageError::msg(error.to_string()))?;

        Ok(Self {
            inner,
            client,
            width: format.width,
            height: format.height,
            chroma,
            across,
            down,
        })
    }
}

impl StageInstance for ChromaMask {
    fn start_of_stream(&mut self, context: &mut FrameContext) -> Result<(), StageError> {
        self.inner.start_of_stream(context)
    }
}

impl Mask for ChromaMask {
    fn select(&mut self, context: &mut FrameContext, inputs: Inputs) -> Result<DeviceMask, StageError> {
        let selected = self.inner.select(context, inputs)?;

        let produced = selected.format();
        let resolved = (self.width, self.height, SampleFormat::U8);
        if (produced.width, produced.height, produced.sample) != resolved {
            let message = format!(
                "the mask stage produced a {produced} where a {}x{} U8 mask was resolved",
                self.width, self.height,
            );
            return Err(StageError::msg(message));
        }

        let mask = context.add_chroma(selected, self.chroma);
        let chroma_plane = mask
            .chroma_plane()
            .expect("the mask was just given a chroma plane");
        let (chroma_width, _chroma_height) = chroma_plane.dimensions();
        let scratch_bytes = chroma_width as usize * self.height as usize * size_of::<f32>();
        let scratch = context.scratch(scratch_bytes);

        let input = DevicePlane::from_plane(mask.plane());
        let scratch_plane = DevicePlane::new(scratch.as_range(), chroma_width, self.height);
        let output = DevicePlane::from_plane(chroma_plane);
        let planes = ResizePlanes {
            input,
            scratch: scratch_plane,
            output,
        };
        apply(&self.client, planes, &self.across, &self.down, Samples::U8)
            .map_err(|error| StageError::msg(error.to_string()))?;

        Ok(mask)
    }
}

/// Wraps a built mask in a [ChromaMask] when its resolved output carries a chroma plane.
pub(crate) fn add_chroma_plane(
    context: &BuildContext,
    formats: &ResolvedFormats,
    built: BuiltMask,
) -> Result<BuiltMask, StageError> {
    let Some(StreamFormat::Mask(format)) = formats.output() else {
        return Ok(built);
    };

    let Some(chroma) = format.chroma else {
        return Ok(built);
    };

    let inner = match built {
        Sided::Device(inner) => inner,
        Sided::Host(_) => {
            return Err(StageError::msg("host masks cannot carry chroma planes"));
        },
    };

    if format.sample != SampleFormat::U8 {
        let message = format!("only U8 masks can carry chroma planes, not {}", format.sample);
        return Err(StageError::msg(message));
    }

    let client = context.client().clone();
    let wrapper = ChromaMask::new(inner, client, &format, chroma)?;
    let wrapped: Box<dyn Mask> = Box::new(wrapper);

    Ok(Sided::Device(wrapped))
}
