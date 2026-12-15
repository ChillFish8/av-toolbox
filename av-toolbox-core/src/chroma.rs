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
    _client: GpuClient,
    width: u32,
    height: u32,
    _chroma: MaskChroma,
}

impl ChromaMask {
    /// Wraps `inner` to downscale its full plane into a chroma plane matching `format` and `chroma`.
    pub(crate) fn new(
        inner: Box<dyn Mask>,
        client: GpuClient,
        format: &MaskFormat,
        chroma: MaskChroma,
    ) -> Self {
        Self {
            inner,
            _client: client,
            width: format.width,
            height: format.height,
            _chroma: chroma,
        }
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

        Err(StageError::msg(
            "mask chroma downscaling requires the migrated resize stage",
        ))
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
    let wrapper = ChromaMask::new(inner, client, &format, chroma);
    let wrapped: Box<dyn Mask> = Box::new(wrapper);

    Ok(Sided::Device(wrapped))
}
