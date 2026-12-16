use av_toolbox_gpu::{GpuBuffer, GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use crate::blur::{BlurPlanes, Gaussian, Storage};
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::matrix::{Coefficients, MatrixSamples, SampleRange, scaling};
use crate::shaders::analysis as analysis_shaders;
use crate::{DevicePlane, Edge, assert_plane, assert_plane_sized};

/// The default share of the scale that paints nothing.
pub const FLOOR: f32 = 0.25;

/// The share of the picture's brightness the heat style keeps under its colour.
const HEAT_LIFT: f32 = 0.25;

/// The share of the picture the overlay style's colour covers at full strength.
const OVERLAY_OPACITY: f32 = 0.85;

/// The colouring a heatmap is painted with.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum Style {
    /// A greyscale picture shaded from white to deep blue.
    Blue,
    /// A lifted greyscale picture shaded from cyan through yellow to red.
    Heat,
    /// A greyscale picture with blue mixed over it, so dark pixels take the colour too.
    Overlay,
}

/// How a style turns a pixel's brightness and strength into a colour.
#[derive(Debug, Copy, Clone, PartialEq)]
pub enum Shading {
    /// The picture's brightness `base + gain * grey` times a ramp through `stops`.
    ///
    /// The stops are the colours at strength 0, 0.5 and 1, as red, green and blue between 0 and 1.
    Multiply {
        /// The ramp's colours at strength 0, 0.5 and 1.
        stops: [[f32; 3]; 3],
        /// The brightness of a black pixel.
        base: f32,
        /// How much brighter a white pixel is than a black one.
        gain: f32,
    },
    /// The picture's grey mixed with `colour`, which covers `opacity * strength` of it.
    Overlay {
        /// The colour laid over the picture, as red, green and blue between 0 and 1.
        colour: [f32; 3],
        /// How much of the picture the colour covers at full strength.
        opacity: f32,
    },
}

/// How the planes of a clip hold the picture being painted.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum PaintLayout {
    /// Red, green and blue planes.
    Rgb,
    /// Luma and two chroma planes, each chroma plane shrunk by the shifts.
    Yuv { width_shift: u32, height_shift: u32 },
}

/// Everything a painting depends on besides the planes themselves.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct Painting {
    pub style: Style,
    /// The map value that paints at full strength.
    pub scale: f32,
    /// The share of `scale` that paints nothing, between 0 and 1.
    pub floor: f32,
    /// Whether the map is smoothed with a gaussian before it is painted.
    pub smooth: bool,
    pub layout: PaintLayout,
    pub samples: MatrixSamples,
    pub range: SampleRange,
    pub coefficients: Coefficients,
}

/// The standard deviation of the smoothing applied to a map of `height` rows.
pub fn sigma_for(height: u32) -> f32 {
    height as f32 / 90.0
}

/// How `style` turns a pixel's brightness and strength into a colour.
pub fn shading(style: Style) -> Shading {
    match style {
        Style::Blue => {
            let stops = [[255.0, 255.0, 255.0], [110.0, 160.0, 255.0], [20.0, 40.0, 200.0]];

            Shading::Multiply {
                stops: stops.map(as_fractions),
                base: 0.0,
                gain: 1.0,
            }
        },
        Style::Heat => {
            let stops = [[60.0, 220.0, 230.0], [240.0, 220.0, 40.0], [230.0, 30.0, 30.0]];

            Shading::Multiply {
                stops: stops.map(as_fractions),
                base: HEAT_LIFT,
                gain: 1.0 - HEAT_LIFT,
            }
        },
        Style::Overlay => Shading::Overlay {
            colour: as_fractions([30.0, 80.0, 255.0]),
            opacity: OVERLAY_OPACITY,
        },
    }
}

fn as_fractions(colour: [f32; 3]) -> [f32; 3] {
    colour.map(|channel| channel / 255.0)
}

/// The palette buffer holds a [Shading](crate::heatmap::Shading) as the kernels read it.
///
/// A multiply shading is its three stops, then its base and gain. An overlay shading is its colour,
/// then its opacity, with the rest left at zero.
const PALETTE_VALUES: usize = 11;

fn palette_values(shading: Shading) -> Vec<f32> {
    let mut values = match shading {
        Shading::Multiply { stops, base, gain } => {
            let mut values: Vec<f32> = stops.iter().flatten().copied().collect();
            values.push(base);
            values.push(gain);
            values
        },
        Shading::Overlay { colour, opacity } => {
            let mut values = colour.to_vec();
            values.push(opacity);
            values
        },
    };

    values.resize(PALETTE_VALUES, 0.0);
    values
}

/// The planes one painting reads, works in and writes.
///
/// `map`, `scratch` and `smoothed` are f32 at the luma size. The picture and output planes hold
/// [Painting::samples](crate::heatmap::Painting::samples), with chroma at its subsampled size.
/// `scratch` and `smoothed` are only needed, and only touched, when the painting smooths.
#[derive(Debug, Clone, Copy)]
pub struct HeatmapPlanes<'a> {
    pub picture: [DevicePlane<'a>; 3],
    pub map: DevicePlane<'a>,
    pub scratch: Option<DevicePlane<'a>>,
    pub smoothed: Option<DevicePlane<'a>>,
    pub output: [DevicePlane<'a>; 3],
}

/// Paints a distortion map over a greyscale copy of a clip.
#[derive(Debug)]
pub struct Heatmap {
    painting: Painting,
    gaussian: Option<Gaussian>,
    palette: GpuBuffer,
    height: u32,
}

/// The scalars every painting kernel shares.
#[derive(Debug, Copy, Clone)]
struct Encoding {
    luma_offset: f32,
    luma_scale: f32,
    chroma_offset: f32,
    chroma_scale: f32,
    largest: f32,
}

impl Encoding {
    fn new(painting: &Painting) -> Self {
        let (luma_offset, luma_scale) = scaling(painting.samples, painting.range, false);
        let (chroma_offset, chroma_scale) = scaling(painting.samples, painting.range, true);
        let largest = match painting.samples {
            MatrixSamples::U8 => 255.0,
            MatrixSamples::U16 { bits } => ((1u32 << bits) - 1) as f32,
            MatrixSamples::F32 => 0.0,
        };

        Self {
            luma_offset: luma_offset as f32,
            luma_scale: luma_scale as f32,
            chroma_offset: chroma_offset as f32,
            chroma_scale: chroma_scale as f32,
            largest,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PaintRgbPush {
    samples: u32,
    words: u32,
    row_stride: u32,
    scale: f32,
    floor: f32,
    offset: f32,
    span: f32,
    largest: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PaintLumaPush {
    samples: u32,
    words: u32,
    row_stride: u32,
    scale: f32,
    floor: f32,
    luma_offset: f32,
    luma_scale: f32,
    weight_red: f32,
    weight_blue: f32,
    largest: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PaintChromaPush {
    samples: u32,
    words: u32,
    row_stride: u32,
    width: u32,
    height: u32,
    chroma_width: u32,
    width_shift: u32,
    height_shift: u32,
    scale: f32,
    floor: f32,
    luma_offset: f32,
    luma_scale: f32,
    chroma_offset: f32,
    chroma_scale: f32,
    weight_red: f32,
    weight_blue: f32,
    largest: f32,
}

fn dispatch_count(samples: usize, format: MatrixSamples) -> usize {
    match format {
        MatrixSamples::U8 => samples.div_ceil(4),
        MatrixSamples::U16 { .. } => samples.div_ceil(2),
        MatrixSamples::F32 => samples,
    }
}

impl Heatmap {
    /// A painting of clips `height` rows tall, with its palette already on the device.
    ///
    /// When the painting smooths, its gaussian is put on the device too.
    pub fn new(client: &GpuClient, painting: Painting, height: u32) -> Result<Self, GpuError> {
        let gaussian = if painting.smooth {
            let sigma = sigma_for(height);
            Some(Gaussian::new(client, sigma)?)
        } else {
            None
        };

        let style_shading = shading(painting.style);
        let values = palette_values(style_shading);
        let palette = client.upload_read_only(&values)?;

        Ok(Self {
            painting,
            gaussian,
            palette,
            height,
        })
    }

    fn overlays(&self) -> u32 {
        let style_shading = shading(self.painting.style);
        u32::from(matches!(style_shading, Shading::Overlay { .. }))
    }

    /// Paints `planes.map` over `planes.picture` into `planes.output`.
    ///
    /// When the painting smooths, the map is blurred into `planes.smoothed` first and painted from
    /// there. Otherwise the map is painted as it is. Integer outputs are rounded to nearest and
    /// clamped to their depth.
    pub fn apply(&self, client: &GpuClient, planes: HeatmapPlanes<'_>) -> Result<(), GpuError> {
        let width = planes.map.width();
        let height = planes.map.height();
        assert_eq!(
            height, self.height,
            "heatmap map height differs from the height given to new"
        );
        assert_plane(&planes.map, width, height, "heatmap map");
        if let Some(scratch) = &planes.scratch {
            assert_plane(scratch, width, height, "heatmap scratch");
        }

        if let Some(smoothed) = &planes.smoothed {
            assert_plane(smoothed, width, height, "heatmap smoothed");
        }

        self.assert_picture_planes(&planes, width, height);

        let values = self.map_values(client, &planes)?;
        let encoding = Encoding::new(&self.painting);

        match self.painting.layout {
            PaintLayout::Rgb => self.launch_rgb(client, planes, values, encoding),
            PaintLayout::Yuv {
                width_shift,
                height_shift,
            } => {
                self.launch_luma(client, planes, values, encoding)?;
                self.launch_chroma(client, planes, values, encoding, (width_shift, height_shift))
            },
        }
    }

    /// The plane the painting reads its map values from, blurring the map into it when smoothing.
    fn map_values<'a>(
        &self,
        client: &GpuClient,
        planes: &HeatmapPlanes<'a>,
    ) -> Result<DevicePlane<'a>, GpuError> {
        let Some(gaussian) = &self.gaussian else {
            return Ok(planes.map);
        };

        let scratch = planes.scratch.expect("a smoothing heatmap needs a scratch plane");
        let smoothed = planes
            .smoothed
            .expect("a smoothing heatmap needs a smoothed plane");

        let blur_planes = BlurPlanes {
            input: planes.map,
            scratch,
            output: smoothed,
        };
        gaussian.apply_with_edge(client, blur_planes, Edge::Clamp, Storage::F32)?;

        Ok(smoothed)
    }

    fn assert_picture_planes(&self, planes: &HeatmapPlanes<'_>, width: u32, height: u32) {
        let bytes = match self.painting.samples {
            MatrixSamples::U8 => 1,
            MatrixSamples::U16 { .. } => 2,
            MatrixSamples::F32 => 4,
        };
        let (chroma_width, chroma_height) = match self.painting.layout {
            PaintLayout::Rgb => (width, height),
            PaintLayout::Yuv {
                width_shift,
                height_shift,
            } => (
                width.div_ceil(1 << width_shift),
                height.div_ceil(1 << height_shift),
            ),
        };
        let names = ["first", "second", "third"];

        for (index, name) in names.iter().enumerate() {
            let (plane_width, plane_height) = match index {
                0 => (width, height),
                _ => (chroma_width, chroma_height),
            };
            let picture_name = format!("heatmap {name} picture");
            let output_name = format!("heatmap {name} output");

            assert_plane_sized(
                &planes.picture[index],
                plane_width,
                plane_height,
                bytes,
                &picture_name,
            );
            assert_plane_sized(
                &planes.output[index],
                plane_width,
                plane_height,
                bytes,
                &output_name,
            );
        }
    }

    fn launch_rgb(
        &self,
        client: &GpuClient,
        planes: HeatmapPlanes<'_>,
        values: DevicePlane<'_>,
        encoding: Encoding,
    ) -> Result<(), GpuError> {
        let samples = values.samples();
        let words = dispatch_count(samples, self.painting.samples);
        let kernel = match self.painting.samples {
            MatrixSamples::U8 => &analysis_shaders::PAINT_RGB_U8,
            MatrixSamples::U16 { .. } => &analysis_shaders::PAINT_RGB_U16,
            MatrixSamples::F32 => &analysis_shaders::PAINT_RGB_F32,
        };
        let max_workgroups = client.properties().max_workgroups;
        let (groups, row_stride) = row_stride_1d(words, kernel.workgroup[0], max_workgroups);
        let push = PaintRgbPush {
            samples: samples as u32,
            words: words as u32,
            row_stride,
            scale: self.painting.scale,
            floor: self.painting.floor,
            offset: encoding.luma_offset,
            span: encoding.luma_scale,
            largest: encoding.largest,
        };
        let spec = [self.overlays()];
        let bindings = [
            planes.picture[0].range(),
            planes.picture[1].range(),
            planes.picture[2].range(),
            values.range(),
            self.palette.whole(),
            planes.output[0].range(),
            planes.output[1].range(),
            planes.output[2].range(),
        ];

        launch_groups(client, kernel, &spec, &push, &bindings, groups)
    }

    fn launch_luma(
        &self,
        client: &GpuClient,
        planes: HeatmapPlanes<'_>,
        values: DevicePlane<'_>,
        encoding: Encoding,
    ) -> Result<(), GpuError> {
        let (weight_red, weight_blue) = self.painting.coefficients.weights();
        let samples = values.samples();
        let words = dispatch_count(samples, self.painting.samples);
        let kernel = match self.painting.samples {
            MatrixSamples::U8 => &analysis_shaders::PAINT_LUMA_U8,
            MatrixSamples::U16 { .. } => &analysis_shaders::PAINT_LUMA_U16,
            MatrixSamples::F32 => &analysis_shaders::PAINT_LUMA_F32,
        };
        let max_workgroups = client.properties().max_workgroups;
        let (groups, row_stride) = row_stride_1d(words, kernel.workgroup[0], max_workgroups);
        let push = PaintLumaPush {
            samples: samples as u32,
            words: words as u32,
            row_stride,
            scale: self.painting.scale,
            floor: self.painting.floor,
            luma_offset: encoding.luma_offset,
            luma_scale: encoding.luma_scale,
            weight_red: weight_red as f32,
            weight_blue: weight_blue as f32,
            largest: encoding.largest,
        };
        let spec = [self.overlays()];
        let bindings = [
            planes.picture[0].range(),
            values.range(),
            self.palette.whole(),
            planes.output[0].range(),
        ];

        launch_groups(client, kernel, &spec, &push, &bindings, groups)
    }

    fn launch_chroma(
        &self,
        client: &GpuClient,
        planes: HeatmapPlanes<'_>,
        values: DevicePlane<'_>,
        encoding: Encoding,
        shifts: (u32, u32),
    ) -> Result<(), GpuError> {
        let (width_shift, height_shift) = shifts;
        let (weight_red, weight_blue) = self.painting.coefficients.weights();
        let samples = planes.output[1].samples();
        let words = dispatch_count(samples, self.painting.samples);
        let kernel = match self.painting.samples {
            MatrixSamples::U8 => &analysis_shaders::PAINT_CHROMA_U8,
            MatrixSamples::U16 { .. } => &analysis_shaders::PAINT_CHROMA_U16,
            MatrixSamples::F32 => &analysis_shaders::PAINT_CHROMA_F32,
        };
        let max_workgroups = client.properties().max_workgroups;
        let (groups, row_stride) = row_stride_1d(words, kernel.workgroup[0], max_workgroups);
        let push = PaintChromaPush {
            samples: samples as u32,
            words: words as u32,
            row_stride,
            width: values.width(),
            height: values.height(),
            chroma_width: planes.output[1].width(),
            width_shift,
            height_shift,
            scale: self.painting.scale,
            floor: self.painting.floor,
            luma_offset: encoding.luma_offset,
            luma_scale: encoding.luma_scale,
            chroma_offset: encoding.chroma_offset,
            chroma_scale: encoding.chroma_scale,
            weight_red: weight_red as f32,
            weight_blue: weight_blue as f32,
            largest: encoding.largest,
        };
        let spec = [self.overlays()];
        let bindings = [
            planes.picture[0].range(),
            values.range(),
            self.palette.whole(),
            planes.output[1].range(),
            planes.output[2].range(),
        ];

        launch_groups(client, kernel, &spec, &push, &bindings, groups)
    }
}
