use av_toolbox_cubek::DevicePlane;
use av_toolbox_cubek::depth::Element;
use av_toolbox_gpu::{FrameContext, Plane, PlaneBuffer};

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

    pub(crate) fn plane(&self) -> DevicePlane<'_> {
        DevicePlane::new(self.buffer.as_range(), self.width, self.height)
    }
}

/// A scratch plane sized for `u8` or `u16` samples, according to `element`.
pub(crate) fn samples(context: &FrameContext, width: u32, height: u32, element: Element) -> Scratch {
    match element {
        Element::U8 => Scratch::new::<u8>(context, width, height),
        Element::U16 => Scratch::new::<u16>(context, width, height),
    }
}

/// A frame's plane as a device plane of its own size.
pub(crate) fn device_plane(plane: &Plane) -> DevicePlane<'_> {
    DevicePlane::from_plane(plane)
}
