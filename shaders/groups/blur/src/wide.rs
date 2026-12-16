use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::{UVec3, Vec4};
use spirv_std::spirv;

use crate::Sample;

const BLOCK_ROWS: u32 = 64;
const TRANSPOSE_TILE: u32 = 16;
const TRANSPOSE_STRIDE: u32 = TRANSPOSE_TILE + 1;
const TRANSPOSE_LEN: usize = (TRANSPOSE_TILE * TRANSPOSE_STRIDE) as usize;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct TransposePush {
    pub width: u32,
    pub height: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct WideBlockPush {
    pub width: u32,
    pub height: u32,
    pub num_blocks: u32,
    pub warm_up: u32,
    pub first_pole_re: f32,
    pub first_pole_im: f32,
    pub second_pole_re: f32,
    pub second_pole_im: f32,
    pub first_pow_b_re: f32,
    pub first_pow_b_im: f32,
    pub second_pow_b_re: f32,
    pub second_pow_b_im: f32,
    pub first_pow_tail_re: f32,
    pub first_pow_tail_im: f32,
    pub second_pow_tail_re: f32,
    pub second_pow_tail_im: f32,
    pub first_ahead_re: f32,
    pub first_ahead_im: f32,
    pub second_ahead_re: f32,
    pub second_ahead_im: f32,
    pub first_behind_re: f32,
    pub first_behind_im: f32,
    pub second_behind_re: f32,
    pub second_behind_im: f32,
    pub clamp_gain_1_re: f32,
    pub clamp_gain_1_im: f32,
    pub clamp_gain_2_re: f32,
    pub clamp_gain_2_im: f32,
}

#[derive(Copy, Clone)]
struct Complex {
    real: f32,
    imaginary: f32,
}

impl Complex {
    #[inline(always)]
    fn zero() -> Self {
        Self {
            real: 0.0,
            imaginary: 0.0,
        }
    }

    #[inline(always)]
    fn one() -> Self {
        Self {
            real: 1.0,
            imaginary: 0.0,
        }
    }

    #[inline(always)]
    fn add(self, other: Self) -> Self {
        Self {
            real: self.real + other.real,
            imaginary: self.imaginary + other.imaginary,
        }
    }

    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        Self {
            real: self.real - other.real,
            imaginary: self.imaginary - other.imaginary,
        }
    }

    #[inline(always)]
    fn mul(self, other: Self) -> Self {
        Self {
            real: self.real * other.real - self.imaginary * other.imaginary,
            imaginary: self.real * other.imaginary + self.imaginary * other.real,
        }
    }

    #[inline(always)]
    fn div(self, other: Self) -> Self {
        let scale = other.real * other.real + other.imaginary * other.imaginary;

        Self {
            real: (self.real * other.real + self.imaginary * other.imaginary) / scale,
            imaginary: (self.imaginary * other.real - self.real * other.imaginary) / scale,
        }
    }

    #[inline(always)]
    fn scale(self, factor: f32) -> Self {
        Self {
            real: self.real * factor,
            imaginary: self.imaginary * factor,
        }
    }

    #[inline(always)]
    fn pow_u32(self, mut exponent: u32) -> Self {
        let mut result = Self::one();
        let mut base = self;

        while exponent > 0 {
            if (exponent & 1) != 0 {
                result = result.mul(base);
            }

            exponent >>= 1;
            if exponent > 0 {
                base = base.mul(base);
            }
        }

        result
    }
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
fn pack_pair(first: Complex, second: Complex) -> Vec4 {
    Vec4::new(first.real, first.imaginary, second.real, second.imaginary)
}

#[inline(always)]
fn unpack_pair(packed: Vec4) -> (Complex, Complex) {
    let first = Complex {
        real: packed.x,
        imaginary: packed.y,
    };
    let second = Complex {
        real: packed.z,
        imaginary: packed.w,
    };

    (first, second)
}

#[inline(always)]
fn run_transpose<T: Sample>(
    wg_id: UVec3,
    lid: UVec3,
    input: &[T],
    output: &mut [T],
    tile: &mut [f32; TRANSPOSE_LEN],
    push: &TransposePush,
) {
    let in_col = wg_id.x * TRANSPOSE_TILE + lid.x;
    let in_row = wg_id.y * TRANSPOSE_TILE + lid.y;
    if in_col < push.width && in_row < push.height {
        let in_index = (in_row * push.width + in_col) as usize;
        let sample = unsafe { *input.index_unchecked(in_index) }.to_f32();
        let slot = (lid.y * TRANSPOSE_STRIDE + lid.x) as usize;
        unsafe {
            *tile.index_unchecked_mut(slot) = sample;
        }
    }

    workgroup_memory_barrier_with_group_sync();

    let out_col = wg_id.y * TRANSPOSE_TILE + lid.x;
    let out_row = wg_id.x * TRANSPOSE_TILE + lid.y;
    if out_col < push.height && out_row < push.width {
        let slot = (lid.x * TRANSPOSE_STRIDE + lid.y) as usize;
        let sample = unsafe { *tile.index_unchecked(slot) };
        let out_index = (out_row * push.height + out_col) as usize;
        unsafe {
            *output.index_unchecked_mut(out_index) = T::from_f32(sample);
        }
    }
}

#[inline(always)]
fn run_summary<T: Sample>(
    wg_id: UVec3,
    lid: UVec3,
    input: &[T],
    block_states: &mut [Vec4],
    push: &WideBlockPush,
) {
    let col = wg_id.x * BLOCK_ROWS + lid.x;
    let block = wg_id.y;
    if col >= push.width || block >= push.num_blocks {
        return;
    }

    let first_pole = Complex {
        real: push.first_pole_re,
        imaginary: push.first_pole_im,
    };
    let second_pole = Complex {
        real: push.second_pole_re,
        imaginary: push.second_pole_im,
    };

    let start_row = block * BLOCK_ROWS;
    let remaining = push.height - start_row;
    let count = if remaining < BLOCK_ROWS {
        remaining
    } else {
        BLOCK_ROWS
    };

    let mut ahead_1 = Complex::zero();
    let mut ahead_2 = Complex::zero();
    let mut row_offset = 0u32;
    while row_offset < count {
        let row = start_row + row_offset;
        let index = (row * push.width + col) as usize;
        let sample = unsafe { *input.index_unchecked(index) }.to_f32();
        advance(&mut ahead_1, first_pole, sample);
        advance(&mut ahead_2, second_pole, sample);
        row_offset += 1;
    }

    let mut behind_1 = Complex::zero();
    let mut behind_2 = Complex::zero();
    let mut step = 0u32;
    while step < count {
        let row = start_row + (count - 1 - step);
        let index = (row * push.width + col) as usize;
        let sample = unsafe { *input.index_unchecked(index) }.to_f32();
        advance(&mut behind_1, first_pole, sample);
        advance(&mut behind_2, second_pole, sample);
        step += 1;
    }

    let ahead_slot = (block * push.width + col) as usize;
    let behind_slot = ((push.num_blocks + block) * push.width + col) as usize;
    unsafe {
        *block_states.index_unchecked_mut(ahead_slot) = pack_pair(ahead_1, ahead_2);
        *block_states.index_unchecked_mut(behind_slot) = pack_pair(behind_1, behind_2);
    }
}

#[derive(Copy, Clone)]
struct ScanPowers {
    first_pole: Complex,
    second_pole: Complex,
    first_pow_b: Complex,
    second_pow_b: Complex,
    first_pow_tail: Complex,
    second_pow_tail: Complex,
}

#[expect(clippy::too_many_arguments, reason = "internal shader helper")]
fn advance_range<T: Sample>(
    first: &mut Complex,
    second: &mut Complex,
    input: &[T],
    block_states: &[Vec4],
    push: &WideBlockPush,
    col: u32,
    start_row: u32,
    end_row: u32,
    ascending: bool,
    powers: &ScanPowers,
) {
    let start_block = start_row / BLOCK_ROWS;
    let end_block = end_row / BLOCK_ROWS;

    if start_block == end_block {
        let count = end_row - start_row + 1;
        let mut step = 0u32;
        while step < count {
            let row = if ascending {
                start_row + step
            } else {
                end_row - step
            };
            let index = (row * push.width + col) as usize;
            let sample = unsafe { *input.index_unchecked(index) }.to_f32();
            advance(first, powers.first_pole, sample);
            advance(second, powers.second_pole, sample);
            step += 1;
        }

        return;
    }

    let state_base = if ascending { 0u32 } else { push.num_blocks };
    let first_block = if ascending { start_block } else { end_block };
    let last_block = if ascending { end_block } else { start_block };

    // First (possibly partial) block in traversal order.
    let first_block_lo = first_block * BLOCK_ROWS;
    let first_is_tail = first_block + 1 == push.num_blocks;
    let first_block_hi = if first_is_tail {
        push.height - 1
    } else {
        first_block_lo + BLOCK_ROWS - 1
    };
    let first_full = if ascending {
        start_row == first_block_lo
    } else {
        end_row == first_block_hi
    };

    if first_full {
        let slot = ((state_base + first_block) * push.width + col) as usize;
        let packed = unsafe { *block_states.index_unchecked(slot) };
        let (local_1, local_2) = unpack_pair(packed);
        let (pow_1, pow_2) = if first_is_tail {
            (powers.first_pow_tail, powers.second_pow_tail)
        } else {
            (powers.first_pow_b, powers.second_pow_b)
        };
        *first = pow_1.mul(*first).add(local_1);
        *second = pow_2.mul(*second).add(local_2);
    } else {
        let count = if ascending {
            first_block_hi - start_row + 1
        } else {
            end_row - first_block_lo + 1
        };
        let mut step = 0u32;
        while step < count {
            let row = if ascending {
                start_row + step
            } else {
                end_row - step
            };
            let index = (row * push.width + col) as usize;
            let sample = unsafe { *input.index_unchecked(index) }.to_f32();
            advance(first, powers.first_pole, sample);
            advance(second, powers.second_pole, sample);
            step += 1;
        }
    }

    // Full interior blocks in O(1) each.
    let interior_count = end_block - start_block - 1;
    let mut interior = 0u32;
    while interior < interior_count {
        let block = if ascending {
            start_block + 1 + interior
        } else {
            end_block - 1 - interior
        };
        let slot = ((state_base + block) * push.width + col) as usize;
        let packed = unsafe { *block_states.index_unchecked(slot) };
        let (local_1, local_2) = unpack_pair(packed);
        *first = powers.first_pow_b.mul(*first).add(local_1);
        *second = powers.second_pow_b.mul(*second).add(local_2);
        interior += 1;
    }

    // Last (possibly partial) block in traversal order.
    let last_block_lo = last_block * BLOCK_ROWS;
    let last_is_tail = last_block + 1 == push.num_blocks;
    let last_block_hi = if last_is_tail {
        push.height - 1
    } else {
        last_block_lo + BLOCK_ROWS - 1
    };
    let last_full = if ascending {
        end_row == last_block_hi
    } else {
        start_row == last_block_lo
    };

    if last_full {
        let slot = ((state_base + last_block) * push.width + col) as usize;
        let packed = unsafe { *block_states.index_unchecked(slot) };
        let (local_1, local_2) = unpack_pair(packed);
        let (pow_1, pow_2) = if last_is_tail {
            (powers.first_pow_tail, powers.second_pow_tail)
        } else {
            (powers.first_pow_b, powers.second_pow_b)
        };
        *first = pow_1.mul(*first).add(local_1);
        *second = pow_2.mul(*second).add(local_2);
    } else {
        let count = if ascending {
            end_row - last_block_lo + 1
        } else {
            last_block_hi - start_row + 1
        };
        let mut step = 0u32;
        while step < count {
            let row = if ascending {
                last_block_lo + step
            } else {
                last_block_hi - step
            };
            let index = (row * push.width + col) as usize;
            let sample = unsafe { *input.index_unchecked(index) }.to_f32();
            advance(first, powers.first_pole, sample);
            advance(second, powers.second_pole, sample);
            step += 1;
        }
    }
}

fn reflect_tail<T: Sample>(
    input: &[T],
    block_states: &[Vec4],
    push: &WideBlockPush,
    col: u32,
    count: u32,
    from_top: bool,
    powers: &ScanPowers,
) -> (Complex, Complex) {
    let mut first = Complex::zero();
    let mut second = Complex::zero();
    let inner = push.height - 2;

    let (seg_count, lo0, hi0, asc0, lo1, hi1, asc1) = if from_top {
        if count <= inner {
            (1u32, 1u32, count, false, 0u32, 0u32, false)
        } else {
            let asc_start = push.height - (count - inner);
            let segs = if inner > 0 { 2u32 } else { 1u32 };
            (segs, asc_start, push.height - 1, true, 1u32, inner, false)
        }
    } else if count <= inner {
        let asc_start = push.height - 1 - count;
        (1u32, asc_start, inner, true, 0u32, 0u32, true)
    } else {
        let desc_end = count - inner - 1;
        let segs = if inner > 0 { 2u32 } else { 1u32 };
        (segs, 0u32, desc_end, false, 1u32, inner, true)
    };

    let mut seg = 0u32;
    while seg < seg_count {
        let (lo, hi, asc) = if seg == 0 {
            (lo0, hi0, asc0)
        } else {
            (lo1, hi1, asc1)
        };
        advance_range(
            &mut first,
            &mut second,
            input,
            block_states,
            push,
            col,
            lo,
            hi,
            asc,
            powers,
        );
        seg += 1;
    }

    (first, second)
}

fn reflect_warmup_pair<T: Sample>(
    input: &[T],
    block_states: &[Vec4],
    push: &WideBlockPush,
    col: u32,
    from_top: bool,
    powers: &ScanPowers,
) -> (Complex, Complex) {
    let period = 2 * (push.height - 1);
    let full_periods = push.warm_up / period;
    let remainder = push.warm_up - full_periods * period;

    let mut period_1 = Complex::zero();
    let mut period_2 = Complex::zero();
    let mut rem_1 = Complex::zero();
    let mut rem_2 = Complex::zero();

    let sub_count = if full_periods == 0 || remainder == 0 {
        1u32
    } else {
        2u32
    };
    let mut sub = 0u32;
    while sub < sub_count {
        let tail_len = if sub == 0 {
            if full_periods == 0 { push.warm_up } else { period }
        } else {
            remainder
        };
        let (s1, s2) = reflect_tail(input, block_states, push, col, tail_len, from_top, powers);
        if sub == 0 {
            period_1 = s1;
            period_2 = s2;
        } else {
            rem_1 = s1;
            rem_2 = s2;
        }

        sub += 1;
    }

    if full_periods == 0 {
        return (period_1, period_2);
    }

    let one = Complex::one();
    let p1_period = powers.first_pole.pow_u32(period);
    let p2_period = powers.second_pole.pow_u32(period);
    let p1_full = p1_period.pow_u32(full_periods);
    let p2_full = p2_period.pow_u32(full_periods);

    let gain_1 = one.sub(p1_full).div(one.sub(p1_period));
    let gain_2 = one.sub(p2_full).div(one.sub(p2_period));

    let total_1 = p1_full.mul(rem_1).add(period_1.mul(gain_1));
    let total_2 = p2_full.mul(rem_2).add(period_2.mul(gain_2));

    (total_1, total_2)
}

#[inline(always)]
fn run_scan<T: Sample>(
    wg_id: UVec3,
    lid: UVec3,
    input: &[T],
    block_states: &mut [Vec4],
    push: &WideBlockPush,
    clamp: u32,
) {
    let col = wg_id.x * BLOCK_ROWS + lid.x;
    if col >= push.width {
        return;
    }

    let powers = ScanPowers {
        first_pole: Complex {
            real: push.first_pole_re,
            imaginary: push.first_pole_im,
        },
        second_pole: Complex {
            real: push.second_pole_re,
            imaginary: push.second_pole_im,
        },
        first_pow_b: Complex {
            real: push.first_pow_b_re,
            imaginary: push.first_pow_b_im,
        },
        second_pow_b: Complex {
            real: push.second_pow_b_re,
            imaginary: push.second_pow_b_im,
        },
        first_pow_tail: Complex {
            real: push.first_pow_tail_re,
            imaginary: push.first_pow_tail_im,
        },
        second_pow_tail: Complex {
            real: push.second_pow_tail_re,
            imaginary: push.second_pow_tail_im,
        },
    };
    let clamp_gain_1 = Complex {
        real: push.clamp_gain_1_re,
        imaginary: push.clamp_gain_1_im,
    };
    let clamp_gain_2 = Complex {
        real: push.clamp_gain_2_re,
        imaginary: push.clamp_gain_2_im,
    };

    // Compute both warmups before mutating `block_states` so reflected traversals see unmodified block summaries.
    let mut ahead_1 = Complex::zero();
    let mut ahead_2 = Complex::zero();
    let mut behind_1 = Complex::zero();
    let mut behind_2 = Complex::zero();

    if clamp != 0 || push.height <= 1 {
        let first_sample = unsafe { *input.index_unchecked(col as usize) }.to_f32();
        ahead_1 = clamp_gain_1.scale(first_sample);
        ahead_2 = clamp_gain_2.scale(first_sample);

        let last_index = ((push.height - 1) * push.width + col) as usize;
        let last_sample = unsafe { *input.index_unchecked(last_index) }.to_f32();
        behind_1 = clamp_gain_1.scale(last_sample);
        behind_2 = clamp_gain_2.scale(last_sample);
    } else {
        let mut end = 0u32;
        while end < 2 {
            let (s1, s2) = reflect_warmup_pair(input, block_states, push, col, end == 0, &powers);
            if end == 0 {
                ahead_1 = s1;
                ahead_2 = s2;
            } else {
                behind_1 = s1;
                behind_2 = s2;
            }

            end += 1;
        }
    }

    let mut block = 0u32;
    while block < push.num_blocks {
        let slot = (block * push.width + col) as usize;
        let local = unsafe { *block_states.index_unchecked(slot) };
        unsafe {
            *block_states.index_unchecked_mut(slot) = pack_pair(ahead_1, ahead_2);
        }

        if block + 1 < push.num_blocks {
            let (local_1, local_2) = unpack_pair(local);
            ahead_1 = powers.first_pow_b.mul(ahead_1).add(local_1);
            ahead_2 = powers.second_pow_b.mul(ahead_2).add(local_2);
        }

        block += 1;
    }

    let mut rev = 0u32;
    while rev < push.num_blocks {
        let current = push.num_blocks - 1 - rev;
        let slot = ((push.num_blocks + current) * push.width + col) as usize;
        let local = unsafe { *block_states.index_unchecked(slot) };
        unsafe {
            *block_states.index_unchecked_mut(slot) = pack_pair(behind_1, behind_2);
        }

        if current > 0 {
            let (local_1, local_2) = unpack_pair(local);
            let (pow_1, pow_2) = if rev == 0 {
                (powers.first_pow_tail, powers.second_pow_tail)
            } else {
                (powers.first_pow_b, powers.second_pow_b)
            };
            behind_1 = pow_1.mul(behind_1).add(local_1);
            behind_2 = pow_2.mul(behind_2).add(local_2);
        }

        rev += 1;
    }
}

#[inline(always)]
fn run_apply<T: Sample>(
    wg_id: UVec3,
    lid: UVec3,
    input: &[T],
    block_states: &[Vec4],
    output: &mut [T],
    push: &WideBlockPush,
) {
    let col = wg_id.x * BLOCK_ROWS + lid.x;
    let block = wg_id.y;
    if col >= push.width || block >= push.num_blocks {
        return;
    }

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
    let first_behind = Complex {
        real: push.first_behind_re,
        imaginary: push.first_behind_im,
    };
    let second_behind = Complex {
        real: push.second_behind_re,
        imaginary: push.second_behind_im,
    };

    let start_row = block * BLOCK_ROWS;
    let remaining = push.height - start_row;
    let count = if remaining < BLOCK_ROWS {
        remaining
    } else {
        BLOCK_ROWS
    };

    let ahead_slot = (block * push.width + col) as usize;
    let ahead_packed = unsafe { *block_states.index_unchecked(ahead_slot) };
    let (mut ahead_1, mut ahead_2) = unpack_pair(ahead_packed);

    let mut row_offset = 0u32;
    while row_offset < count {
        let row = start_row + row_offset;
        let index = (row * push.width + col) as usize;
        let sample = unsafe { *input.index_unchecked(index) }.to_f32();
        advance(&mut ahead_1, first_pole, sample);
        advance(&mut ahead_2, second_pole, sample);

        let ahead = weigh(ahead_1, first_ahead) + weigh(ahead_2, second_ahead);
        unsafe {
            *output.index_unchecked_mut(index) = T::from_f32(ahead);
        }

        row_offset += 1;
    }

    let behind_slot = ((push.num_blocks + block) * push.width + col) as usize;
    let behind_packed = unsafe { *block_states.index_unchecked(behind_slot) };
    let (mut behind_1, mut behind_2) = unpack_pair(behind_packed);

    let mut step = 0u32;
    while step < count {
        let row = start_row + (count - 1 - step);
        let index = (row * push.width + col) as usize;
        let behind = weigh(behind_1, first_behind) + weigh(behind_2, second_behind);
        let ahead = unsafe { *output.index_unchecked(index) }.to_f32();
        unsafe {
            *output.index_unchecked_mut(index) = T::from_f32(ahead + behind);
        }

        let sample = unsafe { *input.index_unchecked(index) }.to_f32();
        advance(&mut behind_1, first_pole, sample);
        advance(&mut behind_2, second_pole, sample);
        step += 1;
    }
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn blur_wide_transpose_f32(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(workgroup)] tile: &mut [f32; TRANSPOSE_LEN],
    #[spirv(push_constant)] push: &TransposePush,
) {
    run_transpose(wg_id, lid, input, output, tile, push);
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn blur_wide_transpose_f16(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f16],
    #[spirv(workgroup)] tile: &mut [f32; TRANSPOSE_LEN],
    #[spirv(push_constant)] push: &TransposePush,
) {
    run_transpose(wg_id, lid, input, output, tile, push);
}

#[spirv(compute(threads(64, 1, 1)))]
pub fn blur_wide_summary_f32(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] block_states: &mut [Vec4],
    #[spirv(push_constant)] push: &WideBlockPush,
) {
    run_summary(wg_id, lid, input, block_states, push);
}

#[spirv(compute(threads(64, 1, 1)))]
pub fn blur_wide_summary_f16(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] block_states: &mut [Vec4],
    #[spirv(push_constant)] push: &WideBlockPush,
) {
    run_summary(wg_id, lid, input, block_states, push);
}

#[spirv(compute(threads(64, 1, 1)))]
pub fn blur_wide_scan_f32(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] block_states: &mut [Vec4],
    #[spirv(push_constant)] push: &WideBlockPush,
    #[spirv(spec_constant(id = 0, default = 0))] clamp: u32,
) {
    run_scan(wg_id, lid, input, block_states, push, clamp);
}

#[spirv(compute(threads(64, 1, 1)))]
pub fn blur_wide_scan_f16(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] block_states: &mut [Vec4],
    #[spirv(push_constant)] push: &WideBlockPush,
    #[spirv(spec_constant(id = 0, default = 0))] clamp: u32,
) {
    run_scan(wg_id, lid, input, block_states, push, clamp);
}

#[spirv(compute(threads(64, 1, 1)))]
pub fn blur_wide_apply_f32(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] block_states: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
    #[spirv(push_constant)] push: &WideBlockPush,
) {
    run_apply(wg_id, lid, input, block_states, output, push);
}

#[spirv(compute(threads(64, 1, 1)))]
pub fn blur_wide_apply_f16(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] block_states: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f16],
    #[spirv(push_constant)] push: &WideBlockPush,
) {
    run_apply(wg_id, lid, input, block_states, output, push);
}
