use std::fmt;

use av_toolbox_gpu::{BufferRange, GpuBuffer, Plane};

/// A plane on the device, `width` samples across and `height` down, in row order.
#[derive(Clone, Copy)]
pub struct DevicePlane<'a> {
    range: BufferRange<'a>,
    width: u32,
    height: u32,
}

impl fmt::Debug for DevicePlane<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DevicePlane")
            .field("buffer_id", &self.range.buffer.id())
            .field("offset", &self.range.offset)
            .field("bytes", &self.range.bytes)
            .field("width", &self.width)
            .field("height", &self.height)
            .finish()
    }
}

impl<'a> DevicePlane<'a> {
    pub const fn new(range: BufferRange<'a>, width: u32, height: u32) -> Self {
        Self { range, width, height }
    }

    pub fn whole(buffer: &'a GpuBuffer, width: u32, height: u32) -> Self {
        Self::new(buffer.whole(), width, height)
    }

    pub fn from_plane(plane: &'a Plane) -> Self {
        let (width, height) = plane.dimensions();
        Self::new(plane.as_range(), width, height)
    }

    pub const fn width(&self) -> u32 {
        self.width
    }

    pub const fn height(&self) -> u32 {
        self.height
    }

    pub const fn samples(&self) -> usize {
        self.width as usize * self.height as usize
    }

    pub const fn range(&self) -> BufferRange<'a> {
        self.range
    }

    pub const fn bytes(&self) -> u64 {
        self.range.bytes
    }
}

/// Asserts that `range` holds at least `bytes`, naming the buffer `name`.
pub(crate) fn assert_holds(range: BufferRange<'_>, bytes: usize, name: &str) {
    let held = range.bytes;

    assert!(
        held >= bytes as u64,
        "the {name} holds {held} bytes, expected {bytes}"
    );
}

fn ranges_overlap(first: BufferRange<'_>, second: BufferRange<'_>) -> bool {
    if first.buffer.id() != second.buffer.id() {
        return false;
    }

    let first_end = first.offset.saturating_add(first.bytes);
    let second_end = second.offset.saturating_add(second.bytes);
    first.offset < second_end && second.offset < first_end
}

/// Whether no pair of ranges in `ranges` overlaps within the same backing buffer.
pub fn are_distinct(ranges: &[BufferRange<'_>]) -> bool {
    for (index, range) in ranges.iter().enumerate() {
        let later = &ranges[index + 1..];

        if later.iter().any(|other| ranges_overlap(*range, *other)) {
            return false;
        }
    }

    true
}

/// Asserts that `plane` is `width` by `height` and its buffer holds it as f32, naming it `name`.
pub fn assert_plane(plane: &DevicePlane<'_>, width: u32, height: u32, name: &str) {
    assert_plane_sized(plane, width, height, size_of::<f32>(), name);
}

/// Asserts that `plane` is `width` by `height` and its buffer holds the 4-byte word-backed storage
/// for `bytes_per_sample`, naming it `name`.
pub fn assert_plane_sized(
    plane: &DevicePlane<'_>,
    width: u32,
    height: u32,
    bytes_per_sample: usize,
    name: &str,
) {
    assert!(
        plane.width() == width && plane.height() == height,
        "the {name} plane is {}x{}, expected {width}x{height}",
        plane.width(),
        plane.height(),
    );

    let logical_bytes = plane.samples() * bytes_per_sample;
    let required_bytes = logical_bytes.div_ceil(4) * 4;
    let label = format!("{name} plane");
    assert_holds(plane.range(), required_bytes, &label);
}
