use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::lines::{line_shape, sample_index};
use crate::{Sample, fold};

const LANES: u32 = 64;
const SEGMENT: u32 = 32;
const BATCH: u32 = 16;
const STRIDE: u32 = LANES + 1;
const TOTALS_LEN: usize = (SEGMENT * STRIDE) as usize;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct WidePush {
    pub width: u32,
    pub height: u32,
    pub warm_up: u32,
    pub first_pole_re: f32,
    pub first_pole_im: f32,
    pub second_pole_re: f32,
    pub second_pole_im: f32,
    pub first_ahead_re: f32,
    pub first_ahead_im: f32,
    pub second_ahead_re: f32,
    pub second_ahead_im: f32,
    pub first_behind_re: f32,
    pub first_behind_im: f32,
    pub second_behind_re: f32,
    pub second_behind_im: f32,
}

#[derive(Copy, Clone)]
struct Complex {
    real: f32,
    imaginary: f32,
}

#[inline(always)]
fn advance(state: &mut Complex, pole: Complex, sample: f32) {
    let real = pole.real * state.real - pole.imaginary * state.imaginary + sample;
    let imaginary = pole.real * state.imaginary + pole.imaginary * state.real;

    state.real = real;
    state.imaginary = imaginary;
}

#[inline(always)]
fn weigh(state: Complex, weight: Complex) -> f32 {
    weight.real * state.real - weight.imaginary * state.imaginary
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "internal shader helper")]
fn load_batch<T: Sample>(
    input: &[T],
    samples: &mut [f32; BATCH as usize],
    line: u32,
    first_position: i32,
    line_length: u32,
    width: u32,
    along_rows: u32,
    clamp: u32,
) {
    let inside = first_position >= 0 && first_position + BATCH as i32 <= line_length as i32;

    if inside {
        for slot in 0..BATCH {
            let position = first_position as u32 + slot;
            let index = sample_index(line, position, width, along_rows);
            samples[slot as usize] = unsafe { *input.index_unchecked(index as usize) }.to_f32();
        }
    } else {
        for slot in 0..BATCH {
            let position = fold(first_position + slot as i32, line_length, clamp);
            let index = sample_index(line, position, width, along_rows);
            samples[slot as usize] = unsafe { *input.index_unchecked(index as usize) }.to_f32();
        }
    }
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "internal shader helper")]
fn run_ahead<T: Sample>(
    lid_x: u32,
    input: &[T],
    totals: &mut [f32; TOTALS_LEN],
    push: &WidePush,
    line: u32,
    start: u32,
    batches: u32,
    line_length: u32,
    along_rows: u32,
    clamp: u32,
) {
    let first_pole = Complex {
        real: push.first_pole_re,
        imaginary: push.first_pole_im,
    };
    let second_pole = Complex {
        real: push.second_pole_re,
        imaginary: push.second_pole_im,
    };
    let first_ahead = Complex {
        real: push.first_ahead_re,
        imaginary: push.first_ahead_im,
    };
    let second_ahead = Complex {
        real: push.second_ahead_re,
        imaginary: push.second_ahead_im,
    };

    let mut samples = [0.0f32; BATCH as usize];
    let mut first = Complex {
        real: 0.0,
        imaginary: 0.0,
    };
    let mut second = Complex {
        real: 0.0,
        imaginary: 0.0,
    };

    let warm_batches = push.warm_up / BATCH;
    for batch in 0..warm_batches {
        let first_position = (start + batch * BATCH) as i32 - push.warm_up as i32;
        load_batch(
            input,
            &mut samples,
            line,
            first_position,
            line_length,
            push.width,
            along_rows,
            clamp,
        );

        for slot in 0..BATCH {
            let sample = samples[slot as usize];
            advance(&mut first, first_pole, sample);
            advance(&mut second, second_pole, sample);
        }
    }

    for batch in 0..batches {
        let first_position = start + batch * BATCH;
        load_batch(
            input,
            &mut samples,
            line,
            first_position as i32,
            line_length,
            push.width,
            along_rows,
            clamp,
        );

        for slot in 0..BATCH {
            let sample = samples[slot as usize];
            advance(&mut first, first_pole, sample);
            advance(&mut second, second_pole, sample);

            let ahead = weigh(first, first_ahead) + weigh(second, second_ahead);
            let local_position = batch * BATCH + slot;
            unsafe {
                *totals.index_unchecked_mut((local_position * STRIDE + lid_x) as usize) = ahead;
            }
        }
    }
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "internal shader helper")]
fn run_behind<T: Sample>(
    lid_x: u32,
    input: &[T],
    totals: &mut [f32; TOTALS_LEN],
    push: &WidePush,
    line: u32,
    start: u32,
    batches: u32,
    line_length: u32,
    along_rows: u32,
    clamp: u32,
) {
    let first_pole = Complex {
        real: push.first_pole_re,
        imaginary: push.first_pole_im,
    };
    let second_pole = Complex {
        real: push.second_pole_re,
        imaginary: push.second_pole_im,
    };
    let first_behind = Complex {
        real: push.first_behind_re,
        imaginary: push.first_behind_im,
    };
    let second_behind = Complex {
        real: push.second_behind_re,
        imaginary: push.second_behind_im,
    };

    let mut samples = [0.0f32; BATCH as usize];
    let mut first = Complex {
        real: 0.0,
        imaginary: 0.0,
    };
    let mut second = Complex {
        real: 0.0,
        imaginary: 0.0,
    };

    let past_end = start + batches * BATCH;
    let warm_batches = push.warm_up / BATCH;
    for batch in 0..warm_batches {
        let first_position = past_end + push.warm_up - (batch + 1) * BATCH;
        load_batch(
            input,
            &mut samples,
            line,
            first_position as i32,
            line_length,
            push.width,
            along_rows,
            clamp,
        );

        for step in 0..BATCH {
            let sample = samples[(BATCH - 1 - step) as usize];
            advance(&mut first, first_pole, sample);
            advance(&mut second, second_pole, sample);
        }
    }

    for batch in 0..batches {
        let first_local = (batches - 1 - batch) * BATCH;
        let first_position = start + first_local;
        load_batch(
            input,
            &mut samples,
            line,
            first_position as i32,
            line_length,
            push.width,
            along_rows,
            clamp,
        );

        for step in 0..BATCH {
            let slot = BATCH - 1 - step;
            let behind = weigh(first, first_behind) + weigh(second, second_behind);
            let local_position = first_local + slot;
            unsafe {
                *totals.index_unchecked_mut((local_position * STRIDE + lid_x) as usize) = behind;
            }

            let sample = samples[slot as usize];
            advance(&mut first, first_pole, sample);
            advance(&mut second, second_pole, sample);
        }
    }
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "internal shader helper")]
fn run_wide<T: Sample>(
    wg_id: UVec3,
    lid: UVec3,
    input: &[T],
    output: &mut [T],
    ahead: &mut [f32; TOTALS_LEN],
    behind: &mut [f32; TOTALS_LEN],
    push: &WidePush,
    along_rows: u32,
    clamp: u32,
) {
    let (line_length, line_count) = line_shape(push.width, push.height, along_rows);
    let first_line = wg_id.x * LANES;
    let candidate = first_line + lid.x;
    let last_line = line_count - 1;
    let line = if candidate < last_line {
        candidate
    } else {
        last_line
    };
    let start = wg_id.y * SEGMENT;
    let remaining = line_length - start;
    let output_count = if remaining < SEGMENT { remaining } else { SEGMENT };
    let batches = output_count.div_ceil(BATCH);

    if lid.y == 0 {
        run_ahead(
            lid.x,
            input,
            ahead,
            push,
            line,
            start,
            batches,
            line_length,
            along_rows,
            clamp,
        );
    } else {
        run_behind(
            lid.x,
            input,
            behind,
            push,
            line,
            start,
            batches,
            line_length,
            along_rows,
            clamp,
        );
    }

    workgroup_memory_barrier_with_group_sync();

    let unit = lid.y * LANES + lid.x;
    for step in 0..(SEGMENT / 2) {
        let flat = step * 2 * LANES + unit;
        let (local_line, local_position) = if along_rows != 0 {
            (flat / SEGMENT, flat % SEGMENT)
        } else {
            (flat % LANES, flat / LANES)
        };

        let out_line = first_line + local_line;
        let out_position = start + local_position;
        if out_line < line_count && out_position < line_length {
            let slot = (local_position * STRIDE + local_line) as usize;
            let total = unsafe { *ahead.index_unchecked(slot) + *behind.index_unchecked(slot) };
            let index = sample_index(out_line, out_position, push.width, along_rows);
            unsafe {
                *output.index_unchecked_mut(index as usize) = T::from_f32(total);
            }
        }
    }
}

#[spirv(compute(threads(64, 2, 1)))]
#[expect(clippy::too_many_arguments, reason = "spirv entry point signature")]
pub fn blur_wide_f32(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(workgroup)] ahead: &mut [f32; TOTALS_LEN],
    #[spirv(workgroup)] behind: &mut [f32; TOTALS_LEN],
    #[spirv(push_constant)] push: &WidePush,
    #[spirv(spec_constant(id = 0, default = 0))] along_rows: u32,
    #[spirv(spec_constant(id = 1, default = 0))] clamp: u32,
) {
    run_wide(wg_id, lid, input, output, ahead, behind, push, along_rows, clamp);
}

#[spirv(compute(threads(64, 2, 1)))]
#[expect(clippy::too_many_arguments, reason = "spirv entry point signature")]
pub fn blur_wide_f16(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f16],
    #[spirv(workgroup)] ahead: &mut [f32; TOTALS_LEN],
    #[spirv(workgroup)] behind: &mut [f32; TOTALS_LEN],
    #[spirv(push_constant)] push: &WidePush,
    #[spirv(spec_constant(id = 0, default = 0))] along_rows: u32,
    #[spirv(spec_constant(id = 1, default = 0))] clamp: u32,
) {
    run_wide(wg_id, lid, input, output, ahead, behind, push, along_rows, clamp);
}
