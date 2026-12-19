use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::{UVec3, Vec4};
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;
use spirv_std::spirv;

use super::stats::{U64, WindowStats, window_stats_u32};
use super::{
    OUTPUT_DH,
    OUTPUT_FIELD,
    OutputBounds,
    clamp_col,
    clamp_compact_row,
    clamp_kept_row,
    copy_paired_kept,
    elliott,
    write_rebuilt_sample,
};

#[repr(C)]
#[derive(Copy, Clone)]
pub struct Nnedi3PredictPush {
    pub width: u32,
    pub height: u32,
    pub n_blocks: u32,
    pub group_stride: u32,
    pub first_rebuilt: u32,
    pub row_step: u32,
    pub total_items: u32,
    pub clamp_limit: f32,
    pub peak: f32,
}

#[inline(always)]
#[expect(clippy::too_many_arguments)]
fn store_predicted_sample(
    use_queue: u32,
    output_mode: u32,
    sample_pos: u32,
    value: f32,
    push: &Nnedi3PredictPush,
    input: &[f32],
    rebuilt: &mut [f32],
    output: &mut [f32],
) {
    let row = sample_pos / push.width;
    let col = sample_pos % push.width;
    let bounds = OutputBounds {
        clamp_limit: push.clamp_limit,
        peak: push.peak,
    };
    write_rebuilt_sample(
        output_mode,
        row,
        col,
        push.width,
        value,
        bounds,
        input,
        rebuilt,
        output,
    );

    if use_queue == 0 {
        if output_mode == OUTPUT_FIELD {
            copy_paired_kept(input, output, row, col, push.width);
        } else if output_mode == OUTPUT_DH {
            let kept = unsafe { *input.index_unchecked(sample_pos as usize) };
            let kept_out = ((2 * row) * push.width + col) as usize;
            unsafe {
                *output.index_unchecked_mut(kept_out) = kept;
            }
        }
    }
}

#[inline(always)]
fn total_predicted_count(use_queue: u32, push: &Nnedi3PredictPush, counter: &[u32]) -> u32 {
    if use_queue != 0 {
        unsafe { *counter.index_unchecked(0) }
    } else {
        push.total_items
    }
}

#[inline(always)]
fn resolve_sample_pos(idx: u32, use_queue: u32, push: &Nnedi3PredictPush, queue: &[u32]) -> u32 {
    if use_queue != 0 {
        unsafe { *queue.index_unchecked(idx as usize) }
    } else {
        let field_row = idx / push.width;
        let col = idx % push.width;
        let row = push.first_rebuilt + push.row_step * field_row;
        row * push.width + col
    }
}

#[derive(Copy, Clone)]
struct WindowOrigin {
    x0: i32,
    width: u32,
    height: u32,
    parity: u32,
    interior: bool,
}

#[derive(Copy, Clone)]
struct WindowSum {
    sum: u32,
    sum_sq: U64,
}

#[derive(Copy, Clone)]
struct PairAcc {
    soft_a: Vec4,
    ell_a: Vec4,
    soft_b: Vec4,
    ell_b: Vec4,
}

impl PairAcc {
    const ZERO: Self = Self {
        soft_a: Vec4::ZERO,
        ell_a: Vec4::ZERO,
        soft_b: Vec4::ZERO,
        ell_b: Vec4::ZERO,
    };
}

#[derive(Copy, Clone)]
struct SingleAcc {
    soft: Vec4,
    ell: Vec4,
}

impl SingleAcc {
    const ZERO: Self = Self {
        soft: Vec4::ZERO,
        ell: Vec4::ZERO,
    };
}

#[derive(Copy, Clone)]
struct K8Acc {
    soft0: Vec4,
    ell0: Vec4,
    soft1: Vec4,
    ell1: Vec4,
}

impl K8Acc {
    const ZERO: Self = Self {
        soft0: Vec4::ZERO,
        ell0: Vec4::ZERO,
        soft1: Vec4::ZERO,
        ell1: Vec4::ZERO,
    };
}

#[inline(always)]
#[expect(clippy::manual_clamp)]
fn accumulate_neurons_4(
    soft_acc: Vec4,
    ell_acc: Vec4,
    soft_bias: Vec4,
    ell_bias: Vec4,
    rho: f32,
    v_sum: &mut f32,
    z_sum: &mut f32,
) {
    let soft_in = soft_acc * rho + soft_bias;
    let ell_in = ell_acc * rho + ell_bias;

    let w0 = soft_in.x.max(-80.0).min(80.0).exp();
    let e0 = elliott(ell_in.x);
    *v_sum += w0 * e0;
    *z_sum += w0;

    let w1 = soft_in.y.max(-80.0).min(80.0).exp();
    let e1 = elliott(ell_in.y);
    *v_sum += w1 * e1;
    *z_sum += w1;

    let w2 = soft_in.z.max(-80.0).min(80.0).exp();
    let e2 = elliott(ell_in.z);
    *v_sum += w2 * e2;
    *z_sum += w2;

    let w3 = soft_in.w.max(-80.0).min(80.0).exp();
    let e3 = elliott(ell_in.w);
    *v_sum += w3 * e3;
    *z_sum += w3;
}

#[inline(always)]
fn finalize_qual(v_sum: f32, z_sum: f32, stats: WindowStats) -> f32 {
    if z_sum > 1e-10 {
        let scaled = (5.0 * v_sum) / z_sum;
        scaled * stats.sigma + stats.mean
    } else {
        stats.mean
    }
}

#[inline(always)]
fn combine_quals(stats: WindowStats, qual_spec: u32, pred_q0: f32, pred_q1: f32) -> f32 {
    if stats.flat {
        stats.mean
    } else if qual_spec == 1 {
        pred_q0
    } else {
        (pred_q0 + pred_q1) * 0.5
    }
}

#[inline(always)]
fn load_sample(input: &[f32], row_base: u32, origin: WindowOrigin, jx: u32) -> f32 {
    if origin.interior {
        let col = (origin.x0 as u32) + jx;
        unsafe { *input.index_unchecked((row_base + col) as usize) }
    } else {
        let col = clamp_col(origin.x0 + jx as i32, origin.width);
        unsafe { *input.index_unchecked((row_base + col) as usize) }
    }
}

#[inline(always)]
fn load_sample_pair(input: &[f32], row_base: u32, origin: WindowOrigin, jx: u32, acc: &mut WindowSum) -> u32 {
    let s0 = load_sample(input, row_base, origin, jx);
    let s1 = load_sample(input, row_base, origin, jx + 1);

    let u0 = s0 as u32;
    let u1 = s1 as u32;
    acc.sum += u0 + u1;
    acc.sum_sq = acc.sum_sq.add_u32(u0 * u0);
    acc.sum_sq = acc.sum_sq.add_u32(u1 * u1);
    u0 | (u1 << 16)
}

#[inline(always)]
fn load_row_4_pairs<const HALF_TAPS: usize>(
    input: &[f32],
    row_base: u32,
    origin: WindowOrigin,
    jx_base: u32,
    win: &mut [u32; HALF_TAPS],
    dst_off: usize,
    acc: &mut WindowSum,
) {
    win[dst_off] = load_sample_pair(input, row_base, origin, jx_base, acc);
    win[dst_off + 1] = load_sample_pair(input, row_base, origin, jx_base + 2, acc);
    win[dst_off + 2] = load_sample_pair(input, row_base, origin, jx_base + 4, acc);
    win[dst_off + 3] = load_sample_pair(input, row_base, origin, jx_base + 6, acc);
}

#[inline(always)]
fn kept_row_base(output_mode: u32, y_start: i32, ry: i32, parity: u32, width: u32, height: u32) -> u32 {
    let clamped_row = if output_mode == OUTPUT_DH {
        clamp_compact_row(y_start + ry, height)
    } else {
        clamp_kept_row(y_start + ry * 2, parity, height)
    };
    clamped_row * width
}

#[inline(always)]
fn load_row_packed<const XDIM: usize, const HALF_TAPS: usize>(
    input: &[f32],
    output_mode: u32,
    y_start: i32,
    ry: usize,
    origin: WindowOrigin,
    win: &mut [u32; HALF_TAPS],
    acc: &mut WindowSum,
) {
    let row_base = kept_row_base(
        output_mode,
        y_start,
        ry as i32,
        origin.parity,
        origin.width,
        origin.height,
    );
    let off = ry * (XDIM / 2);

    load_row_4_pairs(input, row_base, origin, 0, win, off, acc);
    if XDIM >= 16 {
        load_row_4_pairs(input, row_base, origin, 8, win, off + 4, acc);
    }
    if XDIM >= 32 {
        load_row_4_pairs(input, row_base, origin, 16, win, off + 8, acc);
        load_row_4_pairs(input, row_base, origin, 24, win, off + 12, acc);
    }
}

#[inline(always)]
fn load_window_packed<const XDIM: usize, const YDIM: usize, const HALF_TAPS: usize, const TAPS: u32>(
    input: &[f32],
    output_mode: u32,
    sample_pos: u32,
    width: u32,
    height: u32,
    win: &mut [u32; HALF_TAPS],
) -> WindowStats {
    let row = sample_pos / width;
    let col = sample_pos % width;
    let x0 = col as i32 - ((XDIM / 2) as i32 - 1);
    let y_start = if output_mode == OUTPUT_DH {
        row as i32 - ((YDIM / 2) as i32 - 1)
    } else {
        row as i32 - (YDIM as i32 - 1)
    };
    let origin = WindowOrigin {
        x0,
        width,
        height,
        parity: 1 - (row & 1),
        interior: x0 >= 0 && (x0 as u32) + (XDIM as u32) <= width,
    };

    let mut acc = WindowSum {
        sum: 0,
        sum_sq: U64::ZERO,
    };

    load_row_packed::<XDIM, HALF_TAPS>(input, output_mode, y_start, 0, origin, win, &mut acc);
    load_row_packed::<XDIM, HALF_TAPS>(input, output_mode, y_start, 1, origin, win, &mut acc);
    load_row_packed::<XDIM, HALF_TAPS>(input, output_mode, y_start, 2, origin, win, &mut acc);
    load_row_packed::<XDIM, HALF_TAPS>(input, output_mode, y_start, 3, origin, win, &mut acc);
    if YDIM >= 6 {
        load_row_packed::<XDIM, HALF_TAPS>(input, output_mode, y_start, 4, origin, win, &mut acc);
        load_row_packed::<XDIM, HALF_TAPS>(input, output_mode, y_start, 5, origin, win, &mut acc);
    }

    window_stats_u32::<TAPS>(acc.sum, acc.sum_sq)
}

#[inline(always)]
fn fma_one_pair_m2(packed_a: u32, packed_b: u32, filters: &[Vec4], tap_base: usize, acc: &mut PairAcc) {
    let sa0 = (packed_a & 0xFFFF) as f32;
    let sa1 = (packed_a >> 16) as f32;
    let sb0 = (packed_b & 0xFFFF) as f32;
    let sb1 = (packed_b >> 16) as f32;

    let sw0 = unsafe { *filters.index_unchecked(tap_base) };
    let ew0 = unsafe { *filters.index_unchecked(tap_base + 1) };
    let sw1 = unsafe { *filters.index_unchecked(tap_base + 2) };
    let ew1 = unsafe { *filters.index_unchecked(tap_base + 3) };

    acc.soft_a += sw0 * sa0;
    acc.soft_b += sw0 * sb0;
    acc.ell_a += ew0 * sa0;
    acc.ell_b += ew0 * sb0;

    acc.soft_a += sw1 * sa1;
    acc.soft_b += sw1 * sb1;
    acc.ell_a += ew1 * sa1;
    acc.ell_b += ew1 * sb1;
}

#[inline(always)]
fn fma_4_pairs_m2<const HALF_TAPS: usize>(
    win_a: &[u32; HALF_TAPS],
    win_b: &[u32; HALF_TAPS],
    pair_off: usize,
    filters: &[Vec4],
    filter_base: usize,
    acc: &mut PairAcc,
) {
    let base = filter_base + pair_off * 4;
    fma_one_pair_m2(win_a[pair_off], win_b[pair_off], filters, base, acc);
    fma_one_pair_m2(win_a[pair_off + 1], win_b[pair_off + 1], filters, base + 4, acc);
    fma_one_pair_m2(win_a[pair_off + 2], win_b[pair_off + 2], filters, base + 8, acc);
    fma_one_pair_m2(win_a[pair_off + 3], win_b[pair_off + 3], filters, base + 12, acc);
}

#[inline(always)]
fn fma_all_pairs_m2<const HALF_TAPS: usize>(
    win_a: &[u32; HALF_TAPS],
    win_b: &[u32; HALF_TAPS],
    filters: &[Vec4],
    filter_base: usize,
    acc: &mut PairAcc,
) {
    fma_4_pairs_m2(win_a, win_b, 0, filters, filter_base, acc);
    fma_4_pairs_m2(win_a, win_b, 4, filters, filter_base, acc);
    fma_4_pairs_m2(win_a, win_b, 8, filters, filter_base, acc);
    fma_4_pairs_m2(win_a, win_b, 12, filters, filter_base, acc);
    if HALF_TAPS >= 24 {
        fma_4_pairs_m2(win_a, win_b, 16, filters, filter_base, acc);
        fma_4_pairs_m2(win_a, win_b, 20, filters, filter_base, acc);
    }
    if HALF_TAPS >= 32 {
        fma_4_pairs_m2(win_a, win_b, 24, filters, filter_base, acc);
        fma_4_pairs_m2(win_a, win_b, 28, filters, filter_base, acc);
    }
}

#[inline(always)]
fn fma_one_pair_m1(packed: u32, filters: &[Vec4], tap_base: usize, acc: &mut SingleAcc) {
    let s0 = (packed & 0xFFFF) as f32;
    let s1 = (packed >> 16) as f32;

    let sw0 = unsafe { *filters.index_unchecked(tap_base) };
    let ew0 = unsafe { *filters.index_unchecked(tap_base + 1) };
    let sw1 = unsafe { *filters.index_unchecked(tap_base + 2) };
    let ew1 = unsafe { *filters.index_unchecked(tap_base + 3) };

    acc.soft += sw0 * s0;
    acc.ell += ew0 * s0;

    acc.soft += sw1 * s1;
    acc.ell += ew1 * s1;
}

#[inline(always)]
fn fma_4_pairs_m1<const HALF_TAPS: usize>(
    win: &[u32; HALF_TAPS],
    pair_off: usize,
    filters: &[Vec4],
    filter_base: usize,
    acc: &mut SingleAcc,
) {
    let base = filter_base + pair_off * 4;
    fma_one_pair_m1(win[pair_off], filters, base, acc);
    fma_one_pair_m1(win[pair_off + 1], filters, base + 4, acc);
    fma_one_pair_m1(win[pair_off + 2], filters, base + 8, acc);
    fma_one_pair_m1(win[pair_off + 3], filters, base + 12, acc);
}

#[inline(always)]
fn fma_all_pairs_m1<const HALF_TAPS: usize>(
    win: &[u32; HALF_TAPS],
    filters: &[Vec4],
    filter_base: usize,
    acc: &mut SingleAcc,
) {
    fma_4_pairs_m1(win, 0, filters, filter_base, acc);
    fma_4_pairs_m1(win, 4, filters, filter_base, acc);
    fma_4_pairs_m1(win, 8, filters, filter_base, acc);
    fma_4_pairs_m1(win, 12, filters, filter_base, acc);
    if HALF_TAPS >= 24 {
        fma_4_pairs_m1(win, 16, filters, filter_base, acc);
        fma_4_pairs_m1(win, 20, filters, filter_base, acc);
    }
    if HALF_TAPS >= 32 {
        fma_4_pairs_m1(win, 24, filters, filter_base, acc);
        fma_4_pairs_m1(win, 28, filters, filter_base, acc);
    }
    if HALF_TAPS >= 48 {
        fma_4_pairs_m1(win, 32, filters, filter_base, acc);
        fma_4_pairs_m1(win, 36, filters, filter_base, acc);
        fma_4_pairs_m1(win, 40, filters, filter_base, acc);
        fma_4_pairs_m1(win, 44, filters, filter_base, acc);
    }
    if HALF_TAPS >= 64 {
        fma_4_pairs_m1(win, 48, filters, filter_base, acc);
        fma_4_pairs_m1(win, 52, filters, filter_base, acc);
        fma_4_pairs_m1(win, 56, filters, filter_base, acc);
        fma_4_pairs_m1(win, 60, filters, filter_base, acc);
    }
}

#[inline(always)]
#[expect(clippy::too_many_arguments)]
fn predict_cached_pair_impl<const XDIM: usize, const YDIM: usize, const HALF_TAPS: usize, const TAPS: u32>(
    wg_id: UVec3,
    lid: UVec3,
    push: &Nnedi3PredictPush,
    qual_spec: u32,
    use_queue: u32,
    output_mode: u32,
    input: &[f32],
    filters: &[Vec4],
    biases: &[Vec4],
    queue: &[u32],
    counter: &[u32],
    rebuilt: &mut [f32],
    output: &mut [f32],
) {
    let count = total_predicted_count(use_queue, push, counter);
    if count == 0 {
        return;
    }

    let active_groups = (count - 1) / 128 + 1;
    let group_index = wg_id.y * push.group_stride + wg_id.x;
    if group_index >= active_groups {
        return;
    }

    let group_base = group_index * 128;
    let idx_a = group_base + lid.x;
    let idx_b = group_base + 64 + lid.x;
    let active_a = idx_a < count;
    let active_b = idx_b < count;

    let mut win_a = [0u32; HALF_TAPS];
    let mut win_b = [0u32; HALF_TAPS];
    let mut sample_pos_a = 0u32;
    let mut sample_pos_b = 0u32;
    let mut stats_a = WindowStats::ZERO;
    let mut stats_b = WindowStats::ZERO;

    if active_a {
        sample_pos_a = resolve_sample_pos(idx_a, use_queue, push, queue);
        stats_a = load_window_packed::<XDIM, YDIM, HALF_TAPS, TAPS>(
            input,
            output_mode,
            sample_pos_a,
            push.width,
            push.height,
            &mut win_a,
        );
    }

    if active_b {
        sample_pos_b = resolve_sample_pos(idx_b, use_queue, push, queue);
        stats_b = load_window_packed::<XDIM, YDIM, HALF_TAPS, TAPS>(
            input,
            output_mode,
            sample_pos_b,
            push.width,
            push.height,
            &mut win_b,
        );
    }

    let run_net_a = active_a && !stats_a.flat;
    let run_net_b = active_b && !stats_b.flat;

    let mut pred_a_q0 = stats_a.mean;
    let mut pred_a_q1 = stats_a.mean;
    let mut pred_b_q0 = stats_b.mean;
    let mut pred_b_q1 = stats_b.mean;

    if run_net_a || run_net_b {
        let block_vec4_stride = (TAPS as usize) * 2;
        let mut qual_index = 0u32;
        while qual_index < qual_spec {
            let mut v_sum_a = 0.0f32;
            let mut z_sum_a = 0.0f32;
            let mut v_sum_b = 0.0f32;
            let mut z_sum_b = 0.0f32;
            let qual_block_base = (qual_index * push.n_blocks) as usize;

            let mut nb = 0u32;
            while nb < push.n_blocks {
                let block_idx = qual_block_base + (nb as usize);
                let filter_base = block_idx * block_vec4_stride;
                let mut acc = PairAcc::ZERO;

                fma_all_pairs_m2::<HALF_TAPS>(&win_a, &win_b, filters, filter_base, &mut acc);

                let bias_base = block_idx * 2;
                let soft_bias = unsafe { *biases.index_unchecked(bias_base) };
                let ell_bias = unsafe { *biases.index_unchecked(bias_base + 1) };

                accumulate_neurons_4(
                    acc.soft_a,
                    acc.ell_a,
                    soft_bias,
                    ell_bias,
                    stats_a.rho,
                    &mut v_sum_a,
                    &mut z_sum_a,
                );
                accumulate_neurons_4(
                    acc.soft_b,
                    acc.ell_b,
                    soft_bias,
                    ell_bias,
                    stats_b.rho,
                    &mut v_sum_b,
                    &mut z_sum_b,
                );

                nb += 1;
            }

            let pred_a = finalize_qual(v_sum_a, z_sum_a, stats_a);
            let pred_b = finalize_qual(v_sum_b, z_sum_b, stats_b);
            if qual_index == 0 {
                pred_a_q0 = pred_a;
                pred_b_q0 = pred_b;
            } else {
                pred_a_q1 = pred_a;
                pred_b_q1 = pred_b;
            }

            qual_index += 1;
        }
    }

    if active_a {
        let value = combine_quals(stats_a, qual_spec, pred_a_q0, pred_a_q1);
        store_predicted_sample(
            use_queue,
            output_mode,
            sample_pos_a,
            value,
            push,
            input,
            rebuilt,
            output,
        );
    }

    if active_b {
        let value = combine_quals(stats_b, qual_spec, pred_b_q0, pred_b_q1);
        store_predicted_sample(
            use_queue,
            output_mode,
            sample_pos_b,
            value,
            push,
            input,
            rebuilt,
            output,
        );
    }
}

#[inline(always)]
#[expect(clippy::too_many_arguments)]
fn predict_cached_single_impl<
    const XDIM: usize,
    const YDIM: usize,
    const HALF_TAPS: usize,
    const TAPS: u32,
>(
    wg_id: UVec3,
    lid: UVec3,
    push: &Nnedi3PredictPush,
    qual_spec: u32,
    use_queue: u32,
    output_mode: u32,
    input: &[f32],
    filters: &[Vec4],
    biases: &[Vec4],
    queue: &[u32],
    counter: &[u32],
    rebuilt: &mut [f32],
    output: &mut [f32],
) {
    let count = total_predicted_count(use_queue, push, counter);
    if count == 0 {
        return;
    }

    let active_groups = (count - 1) / 64 + 1;
    let group_index = wg_id.y * push.group_stride + wg_id.x;
    if group_index >= active_groups {
        return;
    }

    let group_base = group_index * 64;
    let idx = group_base + lid.x;
    if idx >= count {
        return;
    }

    let sample_pos = resolve_sample_pos(idx, use_queue, push, queue);
    let mut win = [0u32; HALF_TAPS];
    let stats = load_window_packed::<XDIM, YDIM, HALF_TAPS, TAPS>(
        input,
        output_mode,
        sample_pos,
        push.width,
        push.height,
        &mut win,
    );

    let mut pred_q0 = stats.mean;
    let mut pred_q1 = stats.mean;

    if !stats.flat {
        let block_vec4_stride = (TAPS as usize) * 2;
        let mut qual_index = 0u32;
        while qual_index < qual_spec {
            let mut v_sum = 0.0f32;
            let mut z_sum = 0.0f32;
            let qual_block_base = (qual_index * push.n_blocks) as usize;

            let mut nb = 0u32;
            while nb < push.n_blocks {
                let block_idx = qual_block_base + (nb as usize);
                let filter_base = block_idx * block_vec4_stride;
                let mut acc = SingleAcc::ZERO;

                fma_all_pairs_m1::<HALF_TAPS>(&win, filters, filter_base, &mut acc);

                let bias_base = block_idx * 2;
                let soft_bias = unsafe { *biases.index_unchecked(bias_base) };
                let ell_bias = unsafe { *biases.index_unchecked(bias_base + 1) };

                accumulate_neurons_4(
                    acc.soft, acc.ell, soft_bias, ell_bias, stats.rho, &mut v_sum, &mut z_sum,
                );

                nb += 1;
            }

            let prediction = finalize_qual(v_sum, z_sum, stats);
            if qual_index == 0 {
                pred_q0 = prediction;
            } else {
                pred_q1 = prediction;
            }

            qual_index += 1;
        }
    }

    let value = combine_quals(stats, qual_spec, pred_q0, pred_q1);
    store_predicted_sample(
        use_queue,
        output_mode,
        sample_pos,
        value,
        push,
        input,
        rebuilt,
        output,
    );
}

#[inline(always)]
fn accum_stats_row<const XDIM: u32>(input: &[f32], row_base: u32, origin: WindowOrigin, acc: &mut WindowSum) {
    let mut jx = 0u32;
    while jx < XDIM {
        let sample = load_sample(input, row_base, origin, jx);
        let sample_u32 = sample as u32;
        acc.sum += sample_u32;
        acc.sum_sq = acc.sum_sq.add_u32(sample_u32 * sample_u32);
        jx += 1;
    }
}

#[inline(always)]
fn fma_one_tap_k8(sample: f32, filters: &[Vec4], f0_off: usize, f1_off: usize, acc: &mut K8Acc) {
    let sw0 = unsafe { *filters.index_unchecked(f0_off) };
    let ew0 = unsafe { *filters.index_unchecked(f0_off + 1) };
    let sw1 = unsafe { *filters.index_unchecked(f1_off) };
    let ew1 = unsafe { *filters.index_unchecked(f1_off + 1) };

    acc.soft0 += sw0 * sample;
    acc.ell0 += ew0 * sample;
    acc.soft1 += sw1 * sample;
    acc.ell1 += ew1 * sample;
}

#[inline(always)]
fn stream_row_k8<const XDIM: u32>(
    input: &[f32],
    filters: &[Vec4],
    row_base: u32,
    origin: WindowOrigin,
    f0_row_base: usize,
    f1_row_base: usize,
    acc: &mut K8Acc,
) {
    let mut jx = 0u32;
    while jx < XDIM {
        let s0 = load_sample(input, row_base, origin, jx);
        let s1 = load_sample(input, row_base, origin, jx + 1);
        let s2 = load_sample(input, row_base, origin, jx + 2);
        let s3 = load_sample(input, row_base, origin, jx + 3);

        let off = (jx as usize) * 2;
        fma_one_tap_k8(s0, filters, f0_row_base + off, f1_row_base + off, acc);
        fma_one_tap_k8(s1, filters, f0_row_base + off + 2, f1_row_base + off + 2, acc);
        fma_one_tap_k8(s2, filters, f0_row_base + off + 4, f1_row_base + off + 4, acc);
        fma_one_tap_k8(s3, filters, f0_row_base + off + 6, f1_row_base + off + 6, acc);

        jx += 4;
    }
}

#[inline(always)]
#[expect(clippy::too_many_arguments)]
fn predict_streamed_impl<const XDIM: u32, const YDIM: u32, const TAPS: u32>(
    wg_id: UVec3,
    lid: UVec3,
    push: &Nnedi3PredictPush,
    qual_spec: u32,
    use_queue: u32,
    output_mode: u32,
    input: &[f32],
    filters: &[Vec4],
    biases: &[Vec4],
    queue: &[u32],
    counter: &[u32],
    rebuilt: &mut [f32],
    output: &mut [f32],
) {
    let count = total_predicted_count(use_queue, push, counter);
    if count == 0 {
        return;
    }

    let active_groups = (count - 1) / 64 + 1;
    let group_index = wg_id.y * push.group_stride + wg_id.x;
    if group_index >= active_groups {
        return;
    }

    let group_base = group_index * 64;
    let idx = group_base + lid.x;
    if idx >= count {
        return;
    }

    let sample_pos = resolve_sample_pos(idx, use_queue, push, queue);
    let row = sample_pos / push.width;
    let col = sample_pos % push.width;
    let parity = 1 - (row & 1);
    let x0 = col as i32 - ((XDIM / 2) as i32 - 1);
    let y_start = if output_mode == OUTPUT_DH {
        row as i32 - ((YDIM / 2) as i32 - 1)
    } else {
        row as i32 - (YDIM as i32 - 1)
    };
    let origin = WindowOrigin {
        x0,
        width: push.width,
        height: push.height,
        parity,
        interior: x0 >= 0 && (x0 as u32) + XDIM <= push.width,
    };

    let rb0 = kept_row_base(output_mode, y_start, 0, parity, push.width, push.height);
    let rb1 = kept_row_base(output_mode, y_start, 1, parity, push.width, push.height);
    let rb2 = kept_row_base(output_mode, y_start, 2, parity, push.width, push.height);
    let rb3 = kept_row_base(output_mode, y_start, 3, parity, push.width, push.height);
    let rb4 = kept_row_base(output_mode, y_start, 4, parity, push.width, push.height);
    let rb5 = kept_row_base(output_mode, y_start, 5, parity, push.width, push.height);

    let mut sum_acc = WindowSum {
        sum: 0,
        sum_sq: U64::ZERO,
    };
    accum_stats_row::<XDIM>(input, rb0, origin, &mut sum_acc);
    accum_stats_row::<XDIM>(input, rb1, origin, &mut sum_acc);
    accum_stats_row::<XDIM>(input, rb2, origin, &mut sum_acc);
    accum_stats_row::<XDIM>(input, rb3, origin, &mut sum_acc);
    if YDIM >= 6 {
        accum_stats_row::<XDIM>(input, rb4, origin, &mut sum_acc);
        accum_stats_row::<XDIM>(input, rb5, origin, &mut sum_acc);
    }

    let stats = window_stats_u32::<TAPS>(sum_acc.sum, sum_acc.sum_sq);
    let mut pred_q0 = stats.mean;
    let mut pred_q1 = stats.mean;

    if !stats.flat {
        let block_vec4_stride = (TAPS as usize) * 2;
        let row_stride = (XDIM as usize) * 2;
        let nb_pairs = push.n_blocks / 2;

        let mut qual_index = 0u32;
        while qual_index < qual_spec {
            let mut v_sum = 0.0f32;
            let mut z_sum = 0.0f32;
            let qual_block_base = (qual_index * push.n_blocks) as usize;

            let mut pair = 0u32;
            while pair < nb_pairs {
                let block0 = qual_block_base + (pair as usize) * 2;
                let block1 = block0 + 1;
                let f0 = block0 * block_vec4_stride;
                let f1 = block1 * block_vec4_stride;
                let mut acc = K8Acc::ZERO;

                stream_row_k8::<XDIM>(input, filters, rb0, origin, f0, f1, &mut acc);
                stream_row_k8::<XDIM>(
                    input,
                    filters,
                    rb1,
                    origin,
                    f0 + row_stride,
                    f1 + row_stride,
                    &mut acc,
                );
                stream_row_k8::<XDIM>(
                    input,
                    filters,
                    rb2,
                    origin,
                    f0 + 2 * row_stride,
                    f1 + 2 * row_stride,
                    &mut acc,
                );
                stream_row_k8::<XDIM>(
                    input,
                    filters,
                    rb3,
                    origin,
                    f0 + 3 * row_stride,
                    f1 + 3 * row_stride,
                    &mut acc,
                );
                if YDIM >= 6 {
                    stream_row_k8::<XDIM>(
                        input,
                        filters,
                        rb4,
                        origin,
                        f0 + 4 * row_stride,
                        f1 + 4 * row_stride,
                        &mut acc,
                    );
                    stream_row_k8::<XDIM>(
                        input,
                        filters,
                        rb5,
                        origin,
                        f0 + 5 * row_stride,
                        f1 + 5 * row_stride,
                        &mut acc,
                    );
                }

                let bias0 = block0 * 2;
                let sb0 = unsafe { *biases.index_unchecked(bias0) };
                let eb0 = unsafe { *biases.index_unchecked(bias0 + 1) };
                accumulate_neurons_4(acc.soft0, acc.ell0, sb0, eb0, stats.rho, &mut v_sum, &mut z_sum);

                let bias1 = block1 * 2;
                let sb1 = unsafe { *biases.index_unchecked(bias1) };
                let eb1 = unsafe { *biases.index_unchecked(bias1 + 1) };
                accumulate_neurons_4(acc.soft1, acc.ell1, sb1, eb1, stats.rho, &mut v_sum, &mut z_sum);

                pair += 1;
            }

            let prediction = finalize_qual(v_sum, z_sum, stats);
            if qual_index == 0 {
                pred_q0 = prediction;
            } else {
                pred_q1 = prediction;
            }

            qual_index += 1;
        }
    }

    let value = combine_quals(stats, qual_spec, pred_q0, pred_q1);
    store_predicted_sample(
        use_queue,
        output_mode,
        sample_pos,
        value,
        push,
        input,
        rebuilt,
        output,
    );
}

#[expect(clippy::too_many_arguments)]
#[spirv(compute(threads(64)))]
pub fn nnedi3_predict_8x6_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &Nnedi3PredictPush,
    #[spirv(spec_constant(id = 0, default = 1))] qual_spec: u32,
    #[spirv(spec_constant(id = 1, default = 1))] use_queue: u32,
    #[spirv(spec_constant(id = 2, default = 0))] output_mode: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] filters: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] biases: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] queue: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] counter: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] rebuilt: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] output: &mut [f32],
) {
    predict_cached_pair_impl::<8, 6, 24, 48>(
        wg_id,
        lid,
        push,
        qual_spec,
        use_queue,
        output_mode,
        input,
        filters,
        biases,
        queue,
        counter,
        rebuilt,
        output,
    );
}

#[expect(clippy::too_many_arguments)]
#[spirv(compute(threads(64)))]
pub fn nnedi3_predict_16x6_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &Nnedi3PredictPush,
    #[spirv(spec_constant(id = 0, default = 1))] qual_spec: u32,
    #[spirv(spec_constant(id = 1, default = 1))] use_queue: u32,
    #[spirv(spec_constant(id = 2, default = 0))] output_mode: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] filters: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] biases: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] queue: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] counter: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] rebuilt: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] output: &mut [f32],
) {
    predict_cached_single_impl::<16, 6, 48, 96>(
        wg_id,
        lid,
        push,
        qual_spec,
        use_queue,
        output_mode,
        input,
        filters,
        biases,
        queue,
        counter,
        rebuilt,
        output,
    );
}

#[expect(clippy::too_many_arguments)]
#[spirv(compute(threads(64)))]
pub fn nnedi3_predict_32x6_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &Nnedi3PredictPush,
    #[spirv(spec_constant(id = 0, default = 1))] qual_spec: u32,
    #[spirv(spec_constant(id = 1, default = 1))] use_queue: u32,
    #[spirv(spec_constant(id = 2, default = 0))] output_mode: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] filters: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] biases: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] queue: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] counter: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] rebuilt: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] output: &mut [f32],
) {
    predict_streamed_impl::<32, 6, 192>(
        wg_id,
        lid,
        push,
        qual_spec,
        use_queue,
        output_mode,
        input,
        filters,
        biases,
        queue,
        counter,
        rebuilt,
        output,
    );
}

#[expect(clippy::too_many_arguments)]
#[spirv(compute(threads(64)))]
pub fn nnedi3_predict_48x6_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &Nnedi3PredictPush,
    #[spirv(spec_constant(id = 0, default = 1))] qual_spec: u32,
    #[spirv(spec_constant(id = 1, default = 1))] use_queue: u32,
    #[spirv(spec_constant(id = 2, default = 0))] output_mode: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] filters: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] biases: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] queue: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] counter: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] rebuilt: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] output: &mut [f32],
) {
    predict_streamed_impl::<48, 6, 288>(
        wg_id,
        lid,
        push,
        qual_spec,
        use_queue,
        output_mode,
        input,
        filters,
        biases,
        queue,
        counter,
        rebuilt,
        output,
    );
}

#[expect(clippy::too_many_arguments)]
#[spirv(compute(threads(64)))]
pub fn nnedi3_predict_8x4_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &Nnedi3PredictPush,
    #[spirv(spec_constant(id = 0, default = 1))] qual_spec: u32,
    #[spirv(spec_constant(id = 1, default = 1))] use_queue: u32,
    #[spirv(spec_constant(id = 2, default = 0))] output_mode: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] filters: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] biases: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] queue: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] counter: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] rebuilt: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] output: &mut [f32],
) {
    predict_cached_pair_impl::<8, 4, 16, 32>(
        wg_id,
        lid,
        push,
        qual_spec,
        use_queue,
        output_mode,
        input,
        filters,
        biases,
        queue,
        counter,
        rebuilt,
        output,
    );
}

#[expect(clippy::too_many_arguments)]
#[spirv(compute(threads(64)))]
pub fn nnedi3_predict_16x4_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &Nnedi3PredictPush,
    #[spirv(spec_constant(id = 0, default = 1))] qual_spec: u32,
    #[spirv(spec_constant(id = 1, default = 1))] use_queue: u32,
    #[spirv(spec_constant(id = 2, default = 0))] output_mode: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] filters: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] biases: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] queue: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] counter: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] rebuilt: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] output: &mut [f32],
) {
    predict_cached_pair_impl::<16, 4, 32, 64>(
        wg_id,
        lid,
        push,
        qual_spec,
        use_queue,
        output_mode,
        input,
        filters,
        biases,
        queue,
        counter,
        rebuilt,
        output,
    );
}

#[expect(clippy::too_many_arguments)]
#[spirv(compute(threads(64)))]
pub fn nnedi3_predict_32x4_kernel(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] push: &Nnedi3PredictPush,
    #[spirv(spec_constant(id = 0, default = 1))] qual_spec: u32,
    #[spirv(spec_constant(id = 1, default = 1))] use_queue: u32,
    #[spirv(spec_constant(id = 2, default = 0))] output_mode: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] filters: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] biases: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] queue: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] counter: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] rebuilt: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] output: &mut [f32],
) {
    predict_cached_single_impl::<32, 4, 64, 128>(
        wg_id,
        lid,
        push,
        qual_spec,
        use_queue,
        output_mode,
        input,
        filters,
        biases,
        queue,
        counter,
        rebuilt,
        output,
    );
}
