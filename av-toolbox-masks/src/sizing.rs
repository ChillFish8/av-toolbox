use av_toolbox_cubek::DevicePlane;
use av_toolbox_cubek::reduce::{ReducePlanes, scratch_len};
use av_toolbox_gpu::{FrameContext, Mask as GpuMask, PlaneBuffer};

/// Working memory for one frame, returned to the pool when it drops.
///
/// It is sized for one element type and only ever read as that type.
pub(crate) struct Scratch {
    buffer: PlaneBuffer,
    width: u32,
    height: u32,
}

impl Scratch {
    pub(crate) fn new<E>(context: &FrameContext, width: u32, height: u32) -> Self {
        let samples = width as usize * height as usize;
        let logical_bytes = samples * size_of::<E>();
        let bytes = logical_bytes.max(1).div_ceil(4) * 4;
        let buffer = context.scratch(bytes);

        Self {
            buffer,
            width,
            height,
        }
    }

    pub(crate) fn line<E>(context: &FrameContext, len: usize) -> Self {
        Self::new::<E>(context, len as u32, 1)
    }

    pub(crate) fn plane(&self) -> DevicePlane<'_> {
        DevicePlane::new(self.buffer.as_range(), self.width, self.height)
    }
}

/// The two scratch planes a reduction passes through.
pub(crate) struct Reduction {
    first: Scratch,
    second: Scratch,
}

impl Reduction {
    pub(crate) fn new(context: &FrameContext, samples: usize) -> Self {
        let len = scratch_len(samples);
        let first = Scratch::line::<f32>(context, len);
        let second = Scratch::line::<f32>(context, len);

        Self { first, second }
    }

    pub(crate) fn planes<'a>(&'a self, input: DevicePlane<'a>, result: &'a Scratch) -> ReducePlanes<'a> {
        ReducePlanes {
            input,
            first: self.first.plane(),
            second: self.second.plane(),
            result: result.plane(),
        }
    }
}

pub(crate) fn mask_plane(mask: &GpuMask) -> DevicePlane<'_> {
    DevicePlane::from_plane(mask.plane())
}
