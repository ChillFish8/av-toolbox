use av_toolbox_gpu::{BufferRange, GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::{BlurPlanes, Gaussian, MAX_WORKGROUPS_PER_AXIS, Storage};
use crate::Edge;
use crate::dispatch::launch_groups;
use crate::shaders::blur as blur_shaders;

const BLOCK_ROWS: u32 = 64;
const TRANSPOSE_TILE: u32 = 16;

/// Deriche's fit of a gaussian as two damped waves, each `(cosine, sine, decay, frequency)`.
const WAVES: [(f64, f64, f64, f64); 2] = [(1.680, 3.735, 1.783, 0.6318), (-0.6803, -0.2598, 1.723, 1.997)];

/// The standard deviations a recursion runs over the extended line before its first output.
const WARM_UP_SIGMAS: f32 = 6.0;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct TransposePush {
    width: u32,
    height: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct WideBlockPush {
    width: u32,
    height: u32,
    num_blocks: u32,
    warm_up: u32,
    first_pole_re: f32,
    first_pole_im: f32,
    second_pole_re: f32,
    second_pole_im: f32,
    first_pow_b_re: f32,
    first_pow_b_im: f32,
    second_pow_b_re: f32,
    second_pow_b_im: f32,
    first_pow_tail_re: f32,
    first_pow_tail_im: f32,
    second_pow_tail_re: f32,
    second_pow_tail_im: f32,
    first_ahead_re: f32,
    first_ahead_im: f32,
    second_ahead_re: f32,
    second_ahead_im: f32,
    first_behind_re: f32,
    first_behind_im: f32,
    second_behind_re: f32,
    second_behind_im: f32,
    clamp_gain_1_re: f32,
    clamp_gain_1_im: f32,
    clamp_gain_2_re: f32,
    clamp_gain_2_im: f32,
}

#[derive(Debug, Clone, Copy)]
struct HostComplex {
    real: f64,
    imaginary: f64,
}

impl HostComplex {
    fn one() -> Self {
        Self {
            real: 1.0,
            imaginary: 0.0,
        }
    }

    fn subtract(self, other: Self) -> Self {
        Self {
            real: self.real - other.real,
            imaginary: self.imaginary - other.imaginary,
        }
    }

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

    fn pow_u32(self, mut exponent: u32) -> Self {
        let mut result = Self::one();
        let mut base = self;

        while exponent > 0 {
            if (exponent & 1) != 0 {
                result = result.multiply(base);
            }

            exponent >>= 1;
            if exponent > 0 {
                base = base.multiply(base);
            }
        }

        result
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

fn build_push(width: u32, height: u32, warm_up: u32, sigma: f32) -> WideBlockPush {
    let sigma = f64::from(sigma);
    let one = HostComplex::one();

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

    let num_blocks = height.div_ceil(BLOCK_ROWS);
    let len_tail = height - (num_blocks - 1) * BLOCK_ROWS;
    let first_pow_b = poles[0].pow_u32(BLOCK_ROWS);
    let second_pow_b = poles[1].pow_u32(BLOCK_ROWS);
    let first_pow_tail = poles[0].pow_u32(len_tail);
    let second_pow_tail = poles[1].pow_u32(len_tail);

    let clamp_gain_1 = one
        .subtract(poles[0].pow_u32(warm_up))
        .divide(one.subtract(poles[0]));
    let clamp_gain_2 = one
        .subtract(poles[1].pow_u32(warm_up))
        .divide(one.subtract(poles[1]));

    WideBlockPush {
        width,
        height,
        num_blocks,
        warm_up,
        first_pole_re: poles[0].real as f32,
        first_pole_im: poles[0].imaginary as f32,
        second_pole_re: poles[1].real as f32,
        second_pole_im: poles[1].imaginary as f32,
        first_pow_b_re: first_pow_b.real as f32,
        first_pow_b_im: first_pow_b.imaginary as f32,
        second_pow_b_re: second_pow_b.real as f32,
        second_pow_b_im: second_pow_b.imaginary as f32,
        first_pow_tail_re: first_pow_tail.real as f32,
        first_pow_tail_im: first_pow_tail.imaginary as f32,
        second_pow_tail_re: second_pow_tail.real as f32,
        second_pow_tail_im: second_pow_tail.imaginary as f32,
        first_ahead_re: ahead[0].real as f32,
        first_ahead_im: ahead[0].imaginary as f32,
        second_ahead_re: ahead[1].real as f32,
        second_ahead_im: ahead[1].imaginary as f32,
        first_behind_re: first_behind.real as f32,
        first_behind_im: first_behind.imaginary as f32,
        second_behind_re: second_behind.real as f32,
        second_behind_im: second_behind.imaginary as f32,
        clamp_gain_1_re: clamp_gain_1.real as f32,
        clamp_gain_1_im: clamp_gain_1.imaginary as f32,
        clamp_gain_2_re: clamp_gain_2.real as f32,
        clamp_gain_2_im: clamp_gain_2.imaginary as f32,
    }
}

/// Whether a `width` by `height` plane fits the wide blur's transpose and block grids.
pub(super) fn wide_fits(width: u32, height: u32) -> bool {
    let groups_x = width.div_ceil(TRANSPOSE_TILE);
    let groups_y = height.div_ceil(TRANSPOSE_TILE);

    groups_x <= MAX_WORKGROUPS_PER_AXIS && groups_y <= MAX_WORKGROUPS_PER_AXIS
}

fn launch_transpose(
    client: &GpuClient,
    input: BufferRange<'_>,
    output: BufferRange<'_>,
    width: u32,
    height: u32,
    storage: Storage,
) -> Result<(), GpuError> {
    let kernel = match storage {
        Storage::F32 => &blur_shaders::BLUR_WIDE_TRANSPOSE_F32,
        Storage::F16 => &blur_shaders::BLUR_WIDE_TRANSPOSE_F16,
    };
    let push = TransposePush { width, height };
    let groups = [width.div_ceil(TRANSPOSE_TILE), height.div_ceil(TRANSPOSE_TILE), 1];
    let bindings = [input, output];

    launch_groups(client, kernel, &[], &push, &bindings, groups)
}

#[expect(clippy::too_many_arguments, reason = "internal wide blur pass dispatcher")]
fn launch_column_axis(
    client: &GpuClient,
    input: BufferRange<'_>,
    output: BufferRange<'_>,
    block_states: BufferRange<'_>,
    width: u32,
    height: u32,
    sigma: f32,
    edge: Edge,
    storage: Storage,
) -> Result<(), GpuError> {
    let warm_up = ((WARM_UP_SIGMAS * sigma).ceil() as u32).max(1);
    let push = build_push(width, height, warm_up, sigma);
    let col_groups = width.div_ceil(BLOCK_ROWS);
    let block_groups = [col_groups, push.num_blocks, 1];
    let scan_groups = [col_groups, 1, 1];
    let clamp = [edge.as_spec()];

    let (summary_kernel, scan_kernel, apply_kernel) = match storage {
        Storage::F32 => (
            &blur_shaders::BLUR_WIDE_SUMMARY_F32,
            &blur_shaders::BLUR_WIDE_SCAN_F32,
            &blur_shaders::BLUR_WIDE_APPLY_F32,
        ),
        Storage::F16 => (
            &blur_shaders::BLUR_WIDE_SUMMARY_F16,
            &blur_shaders::BLUR_WIDE_SCAN_F16,
            &blur_shaders::BLUR_WIDE_APPLY_F16,
        ),
    };

    let summary_bindings = [input, block_states];
    launch_groups(
        client,
        summary_kernel,
        &[],
        &push,
        &summary_bindings,
        block_groups,
    )?;

    let scan_bindings = [input, block_states];
    launch_groups(client, scan_kernel, &clamp, &push, &scan_bindings, scan_groups)?;

    let apply_bindings = [input, block_states, output];
    launch_groups(client, apply_kernel, &[], &push, &apply_bindings, block_groups)
}

/// Blurs `planes.input` into `planes.output` using coalesced transposes and a 3-pass
/// block-parallel Deriche scan along columns.
pub(super) fn blur_wide(
    client: &GpuClient,
    gaussian: &Gaussian,
    planes: BlurPlanes<'_>,
    edge: Edge,
    storage: Storage,
) -> Result<(), GpuError> {
    let width = planes.output.width();
    let height = planes.output.height();
    assert!(
        wide_fits(width, height),
        "the plane should fit the wide blur's workgroup count"
    );

    let row_pass_entries = width.div_ceil(BLOCK_ROWS) as u64 * height as u64;
    let col_pass_entries = height.div_ceil(BLOCK_ROWS) as u64 * width as u64;
    let max_entries = row_pass_entries.max(col_pass_entries);
    let required_bytes = max_entries * 2 * size_of::<[f32; 4]>() as u64;

    let mut state_slot = gaussian
        .block_states
        .lock()
        .expect("wide blur state lock should not be poisoned");
    let needs_alloc = match state_slot.as_ref() {
        Some(existing) => existing.bytes() < required_bytes,
        None => true,
    };
    if needs_alloc {
        let allocated = client.alloc(required_bytes)?;
        *state_slot = Some(allocated);
    }

    let block_states = state_slot
        .as_ref()
        .expect("wide blur state buffer was just ensured")
        .whole();

    let input = planes.input.range();
    let scratch = planes.scratch.range();
    let output = planes.output.range();

    launch_transpose(client, input, scratch, width, height, storage)?;
    launch_column_axis(
        client,
        scratch,
        output,
        block_states,
        height,
        width,
        gaussian.sigma,
        edge,
        storage,
    )?;

    launch_transpose(client, output, scratch, height, width, storage)?;
    launch_column_axis(
        client,
        scratch,
        output,
        block_states,
        width,
        height,
        gaussian.sigma,
        edge,
        storage,
    )
}
