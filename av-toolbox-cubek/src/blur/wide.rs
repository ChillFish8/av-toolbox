use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::lines::both_pass_workgroups;
use super::{BlurPlanes, MAX_SHARED_BYTES, MAX_WORKGROUPS_PER_AXIS, Storage};
use crate::Edge;
use crate::dispatch::launch_groups;
use crate::shaders::blur as blur_shaders;

const LANES: u32 = 64;
const SEGMENT: u32 = 32;
const BATCH: u32 = 16;
const STRIDE: u32 = LANES + 1;

const _: () = assert!(SEGMENT.is_multiple_of(BATCH));
const _: () = assert!(2 * SEGMENT * STRIDE * size_of::<f32>() as u32 <= MAX_SHARED_BYTES);

/// Deriche's fit of a gaussian as two damped waves, each `(cosine, sine, decay, frequency)`.
const WAVES: [(f64, f64, f64, f64); 2] = [(1.680, 3.735, 1.783, 0.6318), (-0.6803, -0.2598, 1.723, 1.997)];

/// The standard deviations a recursion runs over the extended line before its first output.
const WARM_UP_SIGMAS: f32 = 6.0;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct WidePush {
    width: u32,
    height: u32,
    warm_up: u32,
    first_pole_re: f32,
    first_pole_im: f32,
    second_pole_re: f32,
    second_pole_im: f32,
    first_ahead_re: f32,
    first_ahead_im: f32,
    second_ahead_re: f32,
    second_ahead_im: f32,
    first_behind_re: f32,
    first_behind_im: f32,
    second_behind_re: f32,
    second_behind_im: f32,
}

#[derive(Debug, Clone, Copy)]
struct HostComplex {
    real: f64,
    imaginary: f64,
}

impl HostComplex {
    fn multiply(self, other: Self) -> Self {
        Self {
            real: self.real * other.real - self.imaginary * other.imaginary,
            imaginary: self.real * other.imaginary + self.imaginary * other.real,
        }
    }

    fn divide(self, other: Self) -> Self {
        let scale = other.real * other.real + other.imaginary * other.imaginary;

        Self {
            real: (self.real * other.real + self.imaginary * other.imaginary) / scale,
            imaginary: (self.imaginary * other.real - self.real * other.imaginary) / scale,
        }
    }

    fn rounded(self) -> Self {
        let real = self.real as f32;
        let imaginary = self.imaginary as f32;

        Self {
            real: f64::from(real),
            imaginary: f64::from(imaginary),
        }
    }
}

fn build_push(width: u32, height: u32, warm_up: u32, sigma: f32) -> WidePush {
    let sigma = f64::from(sigma);
    let one = HostComplex {
        real: 1.0,
        imaginary: 0.0,
    };

    let mut poles = [one; 2];
    let mut weights = [one; 2];
    let mut total = 0.0;
    for (wave, (cosine, sine, decay, frequency)) in WAVES.into_iter().enumerate() {
        let magnitude = (-decay / sigma).exp();
        let angle = frequency / sigma;
        let exact_pole = HostComplex {
            real: magnitude * angle.cos(),
            imaginary: magnitude * angle.sin(),
        };
        let pole = exact_pole.rounded();
        let weight = HostComplex {
            real: cosine,
            imaginary: -sine,
        };

        let both_sides = HostComplex {
            real: 1.0 + pole.real,
            imaginary: pole.imaginary,
        };
        let one_side = HostComplex {
            real: 1.0 - pole.real,
            imaginary: -pole.imaginary,
        };
        let geometric = both_sides.divide(one_side);
        total += weight.multiply(geometric).real;

        poles[wave] = pole;
        weights[wave] = weight;
    }

    let ahead = weights.map(|weight| HostComplex {
        real: weight.real / total,
        imaginary: weight.imaginary / total,
    });
    let first_behind = ahead[0].multiply(poles[0]);
    let second_behind = ahead[1].multiply(poles[1]);

    WidePush {
        width,
        height,
        warm_up,
        first_pole_re: poles[0].real as f32,
        first_pole_im: poles[0].imaginary as f32,
        second_pole_re: poles[1].real as f32,
        second_pole_im: poles[1].imaginary as f32,
        first_ahead_re: ahead[0].real as f32,
        first_ahead_im: ahead[0].imaginary as f32,
        second_ahead_re: ahead[1].real as f32,
        second_ahead_im: ahead[1].imaginary as f32,
        first_behind_re: first_behind.real as f32,
        first_behind_im: first_behind.imaginary as f32,
        second_behind_re: second_behind.real as f32,
        second_behind_im: second_behind.imaginary as f32,
    }
}

fn pass_workgroups(line_length: u32, line_count: u32) -> Option<[u32; 3]> {
    let blocks = line_count.div_ceil(LANES);
    let segments = line_length.div_ceil(SEGMENT);
    if blocks > MAX_WORKGROUPS_PER_AXIS || segments > MAX_WORKGROUPS_PER_AXIS {
        return None;
    }

    Some([blocks, segments, 1])
}

/// The workgroups both passes over a `width` by `height` plane take.
///
/// It is `None` when either pass needs more workgroups along an axis than every device allows.
pub(super) fn wide_workgroups(width: u32, height: u32) -> Option<([u32; 3], [u32; 3])> {
    both_pass_workgroups(width, height, pass_workgroups)
}

/// Blurs `planes.input` across into `planes.scratch`, then down into `planes.output`.
///
/// Each pass runs Deriche's recursive gaussian along every line, extended past its ends as `edge`
/// says. Its cost grows with `sigma` through each segment's warm-up. It panics when the plane needs
/// more workgroups than [wide_workgroups](crate::blur::wide::wide_workgroups) allows.
pub(super) fn blur_wide(
    client: &GpuClient,
    planes: BlurPlanes<'_>,
    sigma: f32,
    edge: Edge,
    storage: Storage,
) -> Result<(), GpuError> {
    let width = planes.output.width();
    let height = planes.output.height();
    let groups = wide_workgroups(width, height);
    let (row_groups, column_groups) = groups.expect("the plane should fit the wide blur's workgroup count");
    let reach = (WARM_UP_SIGMAS * sigma).ceil() as u32;
    let warm_up = reach.div_ceil(BATCH) * BATCH;
    let push = build_push(width, height, warm_up, sigma);
    let clamp = edge.as_spec();
    let kernel = match storage {
        Storage::F32 => &blur_shaders::BLUR_WIDE_F32,
        Storage::F16 => &blur_shaders::BLUR_WIDE_F16,
    };

    let row_spec = [1, clamp];
    let row_bindings = [planes.input.range(), planes.scratch.range()];
    launch_groups(client, kernel, &row_spec, &push, &row_bindings, row_groups)?;

    let column_spec = [0, clamp];
    let column_bindings = [planes.scratch.range(), planes.output.range()];
    launch_groups(
        client,
        kernel,
        &column_spec,
        &push,
        &column_bindings,
        column_groups,
    )
}
