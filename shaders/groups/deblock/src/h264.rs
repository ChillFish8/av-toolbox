use av_toolbox_shader_common::border::reflect_index;
use av_toolbox_shader_common::coords::linear_id_2d;
use av_toolbox_shader_common::packed::{pack_u8x4, pack_u16x2};
use spirv_std::arch::{
    IndexUnchecked,
    atomic_i_add,
    atomic_load,
    atomic_store,
    subgroup_memory_barrier,
    workgroup_memory_barrier_with_group_sync,
};
use spirv_std::glam::UVec3;
use spirv_std::memory::{Scope, Semantics};
use spirv_std::spirv;

use crate::{load_u8, load_u16};

const REGION_VALUES: usize = 7;
const SUPER_W_BLOCKS: i32 = 16;
const SUPER_H_BLOCKS: i32 = 8;
const HALO_BEFORE: i32 = 3;
const X_SHIFT: i32 = (SUPER_H_BLOCKS - 1) * 4 + HALO_BEFORE;
const LDS_WIDTH: usize = (SUPER_W_BLOCKS * 4 + X_SHIFT) as usize;
const LDS_STRIDE: usize = LDS_WIDTH + 2;
const LDS_HEIGHT: usize = (SUPER_H_BLOCKS * 4 + HALO_BEFORE) as usize;
const LDS_LEN: usize = LDS_HEIGHT * LDS_STRIDE;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct H264PadPush {
    pub input_width: u32,
    pub input_height: u32,
    pub offset: u32,
    pub padded_width: u32,
    pub padded_height: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct H264SuperTilePush {
    pub peak: f32,
    pub ticket_base: u32,
    pub total_tiles: u32,
    pub epoch: u32,
    pub num_planes: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct H264CropPush {
    pub output_samples: u32,
    pub row_stride: u32,
    pub offset: u32,
    pub padded_width: u32,
    pub output_width: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct H264Crop2dPush {
    pub offset: u32,
    pub padded_width: u32,
    pub output_width: u32,
    pub output_height: u32,
}

struct IntegerLimits {
    alpha: i32,
    beta: i32,
    c0: i32,
    c1: i32,
    peak: i32,
}

struct FloatLimits {
    alpha: f32,
    beta: f32,
    c0: f32,
    c1: f32,
}

#[inline(always)]
fn load_coherent(samples: &mut [u32], index: usize) -> u32 {
    unsafe {
        let slot = samples.index_unchecked_mut(index);
        atomic_load::<u32, { Scope::Device as u32 }, { Semantics::NONE.bits() }>(slot)
    }
}

#[inline(always)]
fn store_coherent(samples: &mut [u32], index: usize, word: u32) {
    unsafe {
        let slot = samples.index_unchecked_mut(index);
        atomic_store::<u32, { Scope::Device as u32 }, { Semantics::NONE.bits() }>(slot, word);
    }
}

#[inline(always)]
fn wait_tile_ready(state: &mut [u32], index: usize, epoch: u32) {
    loop {
        let seen = unsafe {
            let slot = state.index_unchecked_mut(index);
            atomic_load::<u32, { Scope::Device as u32 }, { Semantics::NONE.bits() }>(slot)
        };
        if seen == epoch {
            break;
        }
    }
}

#[inline(always)]
fn filter_integer_lds(tile: &mut [u32; LDS_LEN], first_after: u32, stride: u32, limits: &IntegerLimits) {
    let p0_index = (first_after - stride) as usize;
    let p1_index = (first_after - 2 * stride) as usize;
    let p2_index = (first_after - 3 * stride) as usize;
    let q0_index = first_after as usize;
    let q1_index = (first_after + stride) as usize;
    let q2_index = (first_after + 2 * stride) as usize;

    let p0 = unsafe { *tile.index_unchecked(p0_index) } as i32;
    let p1 = unsafe { *tile.index_unchecked(p1_index) } as i32;
    let p2 = unsafe { *tile.index_unchecked(p2_index) } as i32;
    let q0 = unsafe { *tile.index_unchecked(q0_index) } as i32;
    let q1 = unsafe { *tile.index_unchecked(q1_index) } as i32;
    let q2 = unsafe { *tile.index_unchecked(q2_index) } as i32;

    let edge_passes = (p0 - q0).abs() < limits.alpha;
    let sides_pass = (p1 - p0).abs() < limits.beta && (q1 - q0).abs() < limits.beta;
    if edge_passes && sides_pass {
        let p_flat = (p2 - p0).abs() < limits.beta;
        let q_flat = (q2 - q0).abs() < limits.beta;
        let mut limit = limits.c0;
        if p_flat {
            limit += limits.c1;
        }

        if q_flat {
            limit += limits.c1;
        }

        let average = (p0 + q0 + 1) >> 1;
        let raw_delta = (((q0 - p0) << 2) + p1 - q1 + 4) >> 3;
        let delta = raw_delta.clamp(-limit, limit);
        let new_p0 = (p0 + delta).clamp(0, limits.peak);
        let new_q0 = (q0 - delta).clamp(0, limits.peak);
        unsafe {
            *tile.index_unchecked_mut(p0_index) = new_p0 as u32;
            *tile.index_unchecked_mut(q0_index) = new_q0 as u32;
        }

        if p_flat {
            let raw_p1 = (p2 + average - (p1 << 1)) >> 1;
            let delta_p1 = raw_p1.clamp(-limits.c0, limits.c0);
            let new_p1 = (p1 + delta_p1).clamp(0, limits.peak);
            unsafe {
                *tile.index_unchecked_mut(p1_index) = new_p1 as u32;
            }
        }

        if q_flat {
            let raw_q1 = (q2 + average - (q1 << 1)) >> 1;
            let delta_q1 = raw_q1.clamp(-limits.c0, limits.c0);
            let new_q1 = (q1 + delta_q1).clamp(0, limits.peak);
            unsafe {
                *tile.index_unchecked_mut(q1_index) = new_q1 as u32;
            }
        }
    }
}

#[inline(always)]
fn filter_float_lds(tile: &mut [u32; LDS_LEN], first_after: u32, stride: u32, limits: &FloatLimits) {
    let p0_index = (first_after - stride) as usize;
    let p1_index = (first_after - 2 * stride) as usize;
    let p2_index = (first_after - 3 * stride) as usize;
    let q0_index = first_after as usize;
    let q1_index = (first_after + stride) as usize;
    let q2_index = (first_after + 2 * stride) as usize;

    let p0 = f32::from_bits(unsafe { *tile.index_unchecked(p0_index) });
    let p1 = f32::from_bits(unsafe { *tile.index_unchecked(p1_index) });
    let p2 = f32::from_bits(unsafe { *tile.index_unchecked(p2_index) });
    let q0 = f32::from_bits(unsafe { *tile.index_unchecked(q0_index) });
    let q1 = f32::from_bits(unsafe { *tile.index_unchecked(q1_index) });
    let q2 = f32::from_bits(unsafe { *tile.index_unchecked(q2_index) });

    let edge_passes = (p0 - q0).abs() < limits.alpha;
    let sides_pass = (p1 - p0).abs() < limits.beta && (q1 - q0).abs() < limits.beta;
    if edge_passes && sides_pass {
        let p_flat = (p2 - p0).abs() < limits.beta;
        let q_flat = (q2 - q0).abs() < limits.beta;
        let mut limit = limits.c0;
        if p_flat {
            limit += limits.c1;
        }

        if q_flat {
            limit += limits.c1;
        }

        let average = (p0 + q0) * 0.5;
        let raw_delta = ((q0 - p0) * 4.0 + p1 - q1) * 0.125;
        let delta = raw_delta.clamp(-limit, limit);
        unsafe {
            *tile.index_unchecked_mut(p0_index) = (p0 + delta).to_bits();
            *tile.index_unchecked_mut(q0_index) = (q0 - delta).to_bits();
        }

        if p_flat {
            let raw_p1 = (p2 + average - p1 * 2.0) * 0.5;
            let delta_p1 = raw_p1.clamp(-limits.c0, limits.c0);
            unsafe {
                *tile.index_unchecked_mut(p1_index) = (p1 + delta_p1).to_bits();
            }
        }

        if q_flat {
            let raw_q1 = (q2 + average - q1 * 2.0) * 0.5;
            let delta_q1 = raw_q1.clamp(-limits.c0, limits.c0);
            unsafe {
                *tile.index_unchecked_mut(q1_index) = (q1 + delta_q1).to_bits();
            }
        }
    }
}

#[inline(always)]
fn row_writeback_range(local_y: usize, tile_row: i32, tile_col: i32, across: i32, down: i32) -> (i32, i32) {
    if local_y < HALO_BEFORE as usize {
        if tile_row > 0 && tile_row * SUPER_H_BLOCKS < down {
            let block_start = (tile_col * SUPER_W_BLOCKS).max(0);
            let block_end = (tile_col * SUPER_W_BLOCKS + SUPER_W_BLOCKS).min(across);
            if block_start < block_end {
                return (block_start * 4, block_end * 4);
            }
        }

        return (0, 0);
    }

    let offset_y = local_y as i32 - HALO_BEFORE;
    let local_row = offset_y >> 2;
    let sub_y = offset_y & 3;
    let block_row = tile_row * SUPER_H_BLOCKS + local_row;

    let mut gx_start = i32::MAX;
    let mut gx_end = 0;

    if block_row < down {
        let block_start = (tile_col * SUPER_W_BLOCKS - local_row).max(0);
        let block_end = (tile_col * SUPER_W_BLOCKS - local_row + SUPER_W_BLOCKS).min(across);
        if block_start < block_end {
            gx_start = if block_start > 0 { block_start * 4 - 2 } else { 0 };
            gx_end = block_end * 4;
        }
    }

    if sub_y >= 2 && local_row + 1 < SUPER_H_BLOCKS && block_row + 1 < down {
        let next_start = (tile_col * SUPER_W_BLOCKS - local_row - 1).max(0);
        let next_end = (tile_col * SUPER_W_BLOCKS - local_row - 1 + SUPER_W_BLOCKS).min(across);
        if next_start < next_end {
            let apron_start = next_start * 4;
            let apron_end = next_end * 4;
            gx_start = gx_start.min(apron_start);
            gx_end = gx_end.max(apron_end);
        }
    }

    if gx_start < gx_end {
        (gx_start, gx_end)
    } else {
        (0, 0)
    }
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn h264_pad(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &H264PadPush,
    #[spirv(spec_constant(id = 0, default = 0))] sample_kind: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] samples: &mut [u32],
) {
    let column = global_id.x;
    let row = global_id.y;
    if column >= push.padded_width || row >= push.padded_height {
        return;
    }

    let source_column = reflect_index(column as i32, push.input_width);
    let source_row = reflect_index(row as i32, push.input_height);
    let source = source_row * push.input_width + source_column;

    let word = if sample_kind == 0 {
        load_u8(input, source)
    } else if sample_kind == 1 {
        load_u16(input, source)
    } else {
        unsafe { *input.index_unchecked(source as usize) }
    };

    let destination = push.offset + row * push.padded_width + column;
    unsafe {
        *samples.index_unchecked_mut(destination as usize) = word;
    }
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "internal shader helper")]
fn run_supertile_wavefront<const IS_WAVE32: bool>(
    local_id: UVec3,
    push: &H264SuperTilePush,
    is_float: u32,
    samples: &mut [u32],
    layout: &[u32],
    schedule: &[u32],
    state: &mut [u32],
    shared_tile: &mut [u32; LDS_LEN],
    shared_ticket: &mut u32,
) {
    let thread_id = local_id.x;
    let line = thread_id as i32;
    let local_steps = SUPER_W_BLOCKS + SUPER_H_BLOCKS - 1;
    let row_sub = (thread_id >> 6) as i32;
    let col_sub = (thread_id & 63) as i32;

    loop {
        if thread_id == 0 {
            let raw_ticket = unsafe {
                let counter = state.index_unchecked_mut(0);
                atomic_i_add::<u32, { Scope::Device as u32 }, { Semantics::NONE.bits() }>(counter, 1)
            };
            *shared_ticket = raw_ticket.wrapping_sub(push.ticket_base);
        }

        workgroup_memory_barrier_with_group_sync();

        let ticket = *shared_ticket;
        if ticket >= push.total_tiles {
            break;
        }

        let packed = unsafe { *schedule.index_unchecked((push.num_planes + ticket) as usize) };
        let plane_idx = (packed >> 24) as usize;
        let tile_row = ((packed >> 12) & 0xfff) as i32;
        let tile_col = (packed & 0xfff) as i32;

        let entry = plane_idx * REGION_VALUES;
        let offset = unsafe { *layout.index_unchecked(entry) };
        let width = unsafe { *layout.index_unchecked(entry + 1) };
        let height = unsafe { *layout.index_unchecked(entry + 2) };
        let alpha = f32::from_bits(unsafe { *layout.index_unchecked(entry + 3) });
        let beta = f32::from_bits(unsafe { *layout.index_unchecked(entry + 4) });
        let c0 = f32::from_bits(unsafe { *layout.index_unchecked(entry + 5) });
        let c1 = f32::from_bits(unsafe { *layout.index_unchecked(entry + 6) });
        let ready_base = unsafe { *schedule.index_unchecked(plane_idx) } as usize;

        let across = (width / 4) as i32;
        let down = (height / 4) as i32;
        let max_skew = (down - 1).min(SUPER_H_BLOCKS - 1);
        let tiles_x = (across + max_skew + SUPER_W_BLOCKS - 1) / SUPER_W_BLOCKS;

        if thread_id == 0 {
            if tile_col > 0 {
                let left_idx = ready_base + (tile_row * tiles_x + tile_col - 1) as usize;
                wait_tile_ready(state, left_idx, push.epoch);
            }

            if tile_row > 0 {
                let top_idx = ready_base + ((tile_row - 1) * tiles_x + tile_col) as usize;
                wait_tile_ready(state, top_idx, push.epoch);

                if tile_col + 1 < tiles_x {
                    let top_right_idx = ready_base + ((tile_row - 1) * tiles_x + tile_col + 1) as usize;
                    wait_tile_ready(state, top_right_idx, push.epoch);
                }
            }
        }

        workgroup_memory_barrier_with_group_sync();

        let origin_x = tile_col * (SUPER_W_BLOCKS * 4) - X_SHIFT;
        let origin_y = tile_row * (SUPER_H_BLOCKS * 4) - HALO_BEFORE;
        let width_i32 = width as i32;
        let height_i32 = height as i32;

        // Top 3 halo rows (192 px): 1 L2-coherent load per thread.
        if thread_id < 192 {
            let halo_y = (thread_id >> 6) as usize;
            let halo_x = (thread_id & 63) as i32;
            let global_y = origin_y + halo_y as i32;
            let global_x = tile_col * (SUPER_W_BLOCKS * 4) + halo_x;
            if global_y >= 0 && global_y < height_i32 && global_x >= 0 && global_x < width_i32 {
                let src = offset + global_y as u32 * width + global_x as u32;
                let word = load_coherent(samples, src as usize);
                let lds_idx = halo_y * LDS_STRIDE + X_SHIFT as usize + halo_x as usize;
                unsafe {
                    *shared_tile.index_unchecked_mut(lds_idx) = word;
                }
            }
        }

        // Left 4 seam columns of all 32 body rows (128 px): 1 L2-coherent load per thread.
        if thread_id < 128 {
            let offset_y = (thread_id >> 2) as i32;
            let col_k = (thread_id & 3) as i32;
            let local_row = offset_y >> 2;
            let local_x = X_SHIFT - local_row * 4 - 4 + col_k;
            let global_y = origin_y + HALO_BEFORE + offset_y;
            let global_x = origin_x + local_x;
            if local_x >= 0 && global_y >= 0 && global_y < height_i32 && global_x >= 0 && global_x < width_i32
            {
                let src = offset + global_y as u32 * width + global_x as u32;
                let word = load_coherent(samples, src as usize);
                let lds_idx = (HALO_BEFORE as usize + offset_y as usize) * LDS_STRIDE + local_x as usize;
                unsafe {
                    *shared_tile.index_unchecked_mut(lds_idx) = word;
                }
            }
        }

        // Body 32x64 parallelogram (2048 px = 8 pipelined non-atomic loads per thread).
        let mut group_y = 0i32;
        while group_y < 32 {
            let offset_y = group_y + row_sub;
            let global_y = origin_y + HALO_BEFORE + offset_y;
            if global_y < height_i32 {
                let local_row = offset_y >> 2;
                let local_x = X_SHIFT - local_row * 4 + col_sub;
                let global_x = origin_x + local_x;
                if global_x >= 0 && global_x < width_i32 {
                    let src = offset + global_y as u32 * width + global_x as u32;
                    let word = unsafe { *samples.index_unchecked(src as usize) };
                    let lds_idx = (HALO_BEFORE as usize + offset_y as usize) * LDS_STRIDE + local_x as usize;
                    unsafe {
                        *shared_tile.index_unchecked_mut(lds_idx) = word;
                    }
                }
            }

            group_y += 4;
        }

        workgroup_memory_barrier_with_group_sync();

        let integer_limits = IntegerLimits {
            alpha: alpha as i32,
            beta: beta as i32,
            c0: c0 as i32,
            c1: c1 as i32,
            peak: push.peak as i32,
        };
        let float_limits = FloatLimits { alpha, beta, c0, c1 };

        if IS_WAVE32 {
            // Only subgroup 0 participates in the 23-step wavefront (<= 32 active lines),
            // eliminating all 46 workgroup barriers inside the diagonal loop.
            if thread_id < 32 {
                let mut local_step = 0i32;
                while local_step < local_steps {
                    let first_row = (local_step - (SUPER_W_BLOCKS - 1)).max(0);
                    let last_row = local_step.min(SUPER_H_BLOCKS - 1);
                    let lines = (last_row - first_row + 1) * 4;

                    if line < lines {
                        let local_row = first_row + (line >> 2);
                        let local_col = local_step - local_row;
                        let block_row = tile_row * SUPER_H_BLOCKS + local_row;
                        let block_col = tile_col * SUPER_W_BLOCKS - local_row + local_col;

                        if block_row > 0 && block_row < down && block_col >= 0 && block_col < across {
                            let lane = line & 3;
                            let lx = (local_col * 4 - local_row * 4 + X_SHIFT + lane) as u32;
                            let ly = (local_row * 4 + HALO_BEFORE) as u32;
                            let first_after = ly * LDS_STRIDE as u32 + lx;
                            if is_float != 0 {
                                filter_float_lds(shared_tile, first_after, LDS_STRIDE as u32, &float_limits);
                            } else {
                                filter_integer_lds(
                                    shared_tile,
                                    first_after,
                                    LDS_STRIDE as u32,
                                    &integer_limits,
                                );
                            }
                        }
                    }

                    subgroup_memory_barrier();

                    if line < lines {
                        let local_row = first_row + (line >> 2);
                        let local_col = local_step - local_row;
                        let block_row = tile_row * SUPER_H_BLOCKS + local_row;
                        let block_col = tile_col * SUPER_W_BLOCKS - local_row + local_col;

                        if block_row >= 0 && block_row < down && block_col > 0 && block_col < across {
                            let lane = line & 3;
                            let lx = (local_col * 4 - local_row * 4 + X_SHIFT) as u32;
                            let ly = (local_row * 4 + HALO_BEFORE + lane) as u32;
                            let first_after = ly * LDS_STRIDE as u32 + lx;
                            if is_float != 0 {
                                filter_float_lds(shared_tile, first_after, 1, &float_limits);
                            } else {
                                filter_integer_lds(shared_tile, first_after, 1, &integer_limits);
                            }
                        }
                    }

                    subgroup_memory_barrier();
                    local_step += 1;
                }
            }

            workgroup_memory_barrier_with_group_sync();
        } else {
            let mut local_step = 0i32;
            while local_step < local_steps {
                let first_row = (local_step - (SUPER_W_BLOCKS - 1)).max(0);
                let last_row = local_step.min(SUPER_H_BLOCKS - 1);
                let lines = (last_row - first_row + 1) * 4;

                if line < lines {
                    let local_row = first_row + (line >> 2);
                    let local_col = local_step - local_row;
                    let block_row = tile_row * SUPER_H_BLOCKS + local_row;
                    let block_col = tile_col * SUPER_W_BLOCKS - local_row + local_col;

                    if block_row > 0 && block_row < down && block_col >= 0 && block_col < across {
                        let lane = line & 3;
                        let lx = (local_col * 4 - local_row * 4 + X_SHIFT + lane) as u32;
                        let ly = (local_row * 4 + HALO_BEFORE) as u32;
                        let first_after = ly * LDS_STRIDE as u32 + lx;
                        if is_float != 0 {
                            filter_float_lds(shared_tile, first_after, LDS_STRIDE as u32, &float_limits);
                        } else {
                            filter_integer_lds(shared_tile, first_after, LDS_STRIDE as u32, &integer_limits);
                        }
                    }
                }

                workgroup_memory_barrier_with_group_sync();

                if line < lines {
                    let local_row = first_row + (line >> 2);
                    let local_col = local_step - local_row;
                    let block_row = tile_row * SUPER_H_BLOCKS + local_row;
                    let block_col = tile_col * SUPER_W_BLOCKS - local_row + local_col;

                    if block_row >= 0 && block_row < down && block_col > 0 && block_col < across {
                        let lane = line & 3;
                        let lx = (local_col * 4 - local_row * 4 + X_SHIFT) as u32;
                        let ly = (local_row * 4 + HALO_BEFORE + lane) as u32;
                        let first_after = ly * LDS_STRIDE as u32 + lx;
                        if is_float != 0 {
                            filter_float_lds(shared_tile, first_after, 1, &float_limits);
                        } else {
                            filter_integer_lds(shared_tile, first_after, 1, &integer_limits);
                        }
                    }
                }

                workgroup_memory_barrier_with_group_sync();
                local_step += 1;
            }
        }

        // Interior rows 1..32 excluding rightmost 4 seam cols: 8 pipelined non-atomic stores per thread.
        let bottom_seam_start = LDS_HEIGHT - HALO_BEFORE as usize;
        let mut store_group = 1usize;
        while store_group < bottom_seam_start {
            let store_y = store_group + row_sub as usize;
            if store_y < bottom_seam_start {
                let global_y = origin_y + store_y as i32;
                if global_y >= 0 && global_y < height_i32 {
                    let (gx_start, gx_end) = row_writeback_range(store_y, tile_row, tile_col, across, down);
                    let plain_end = if store_y >= HALO_BEFORE as usize {
                        (gx_end - 4).max(gx_start)
                    } else {
                        gx_end
                    };
                    if gx_start < plain_end {
                        let count = (plain_end - gx_start) as u32;
                        if (col_sub as u32) < count {
                            let base_lx = (gx_start - origin_x) as usize;
                            let lds_idx = store_y * LDS_STRIDE + base_lx + col_sub as usize;
                            let dst = offset + global_y as u32 * width + gx_start as u32 + col_sub as u32;
                            let word = unsafe { *shared_tile.index_unchecked(lds_idx) };
                            unsafe {
                                *samples.index_unchecked_mut(dst as usize) = word;
                            }
                        }
                    }
                }
            }

            store_group += 4;
        }

        // Rightmost 4 seam columns of body rows 3..32 (116 px): 1 L2-coherent store per thread.
        let right_seam_rows = (bottom_seam_start - HALO_BEFORE as usize) as u32;
        if thread_id < right_seam_rows * 4 {
            let row_offset = thread_id >> 2;
            let col_k = (thread_id & 3) as i32;
            let ly = HALO_BEFORE as usize + row_offset as usize;
            let global_y = origin_y + ly as i32;
            if global_y >= 0 && global_y < height_i32 {
                let (gx_start, gx_end) = row_writeback_range(ly, tile_row, tile_col, across, down);
                if gx_start < gx_end {
                    let gx = gx_end - 4 + col_k;
                    if gx >= gx_start {
                        let lx = (gx - origin_x) as usize;
                        let word = unsafe { *shared_tile.index_unchecked(ly * LDS_STRIDE + lx) };
                        let dst = offset + global_y as u32 * width + gx as u32;
                        store_coherent(samples, dst as usize, word);
                    }
                }
            }
        }

        // Bottom 3 rows (<= 3 * 68 = 204 px): 1 L2-coherent store per thread (stride 72 per row).
        if thread_id < 216 {
            let (bot_row, bot_col) = if thread_id < 72 {
                (0usize, thread_id)
            } else if thread_id < 144 {
                (1usize, thread_id - 72)
            } else {
                (2usize, thread_id - 144)
            };
            let bot_y = bottom_seam_start + bot_row;
            let global_y = origin_y + bot_y as i32;
            if global_y >= 0 && global_y < height_i32 {
                let (gx_start, gx_end) = row_writeback_range(bot_y, tile_row, tile_col, across, down);
                if gx_start < gx_end {
                    let count = (gx_end - gx_start) as u32;
                    if bot_col < count {
                        let base_lx = (gx_start - origin_x) as usize;
                        let lds_idx = bot_y * LDS_STRIDE + base_lx + bot_col as usize;
                        let dst = offset + global_y as u32 * width + gx_start as u32 + bot_col;
                        let word = unsafe { *shared_tile.index_unchecked(lds_idx) };
                        store_coherent(samples, dst as usize, word);
                    }
                }
            }
        }

        workgroup_memory_barrier_with_group_sync();

        if thread_id == 0 {
            let my_idx = ready_base + (tile_row * tiles_x + tile_col) as usize;
            unsafe {
                let slot = state.index_unchecked_mut(my_idx);
                atomic_store::<u32, { Scope::Device as u32 }, { Semantics::RELEASE.bits() }>(
                    slot, push.epoch,
                );
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry points receive each binding and workgroup variable as a parameter"
)]
#[spirv(compute(threads(256, 1, 1)))]
pub fn h264_supertile_wavefront(
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(push_constant)] push: &H264SuperTilePush,
    #[spirv(spec_constant(id = 0, default = 0))] is_float: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] samples: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] layout: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] schedule: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] state: &mut [u32],
    #[spirv(workgroup)] shared_tile: &mut [u32; LDS_LEN],
    #[spirv(workgroup)] shared_ticket: &mut u32,
) {
    run_supertile_wavefront::<false>(
        local_id,
        push,
        is_float,
        samples,
        layout,
        schedule,
        state,
        shared_tile,
        shared_ticket,
    );
}

#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V entry points receive each binding and workgroup variable as a parameter"
)]
#[spirv(compute(threads(256, 1, 1)))]
pub fn h264_supertile_wavefront_w32(
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(push_constant)] push: &H264SuperTilePush,
    #[spirv(spec_constant(id = 0, default = 0))] is_float: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] samples: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] layout: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] schedule: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] state: &mut [u32],
    #[spirv(workgroup)] shared_tile: &mut [u32; LDS_LEN],
    #[spirv(workgroup)] shared_ticket: &mut u32,
) {
    run_supertile_wavefront::<true>(
        local_id,
        push,
        is_float,
        samples,
        layout,
        schedule,
        state,
        shared_tile,
        shared_ticket,
    );
}

#[inline(always)]
fn crop_sample(samples: &[u32], position: u32, push: &H264CropPush) -> u32 {
    if position >= push.output_samples {
        return 0;
    }

    let column = position % push.output_width;
    let row = position / push.output_width;
    let source = push.offset + row * push.padded_width + column;
    unsafe { *samples.index_unchecked(source as usize) }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn h264_crop(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &H264CropPush,
    #[spirv(spec_constant(id = 0, default = 0))] sample_kind: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] samples: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [u32],
) {
    let word_index = linear_id_2d(global_id.x, global_id.y, push.row_stride);

    if sample_kind == 0 {
        let base = word_index * 4;
        if base >= push.output_samples {
            return;
        }

        let first = crop_sample(samples, base, push);
        let second = crop_sample(samples, base + 1, push);
        let third = crop_sample(samples, base + 2, push);
        let fourth = crop_sample(samples, base + 3, push);
        let packed = pack_u8x4(first, second, third, fourth);
        unsafe {
            *output.index_unchecked_mut(word_index as usize) = packed;
        }
    } else if sample_kind == 1 {
        let base = word_index * 2;
        if base >= push.output_samples {
            return;
        }

        let low = crop_sample(samples, base, push);
        let high = crop_sample(samples, base + 1, push);
        let packed = pack_u16x2(low, high);
        unsafe {
            *output.index_unchecked_mut(word_index as usize) = packed;
        }
    } else {
        if word_index >= push.output_samples {
            return;
        }

        let word = crop_sample(samples, word_index, push);
        unsafe {
            *output.index_unchecked_mut(word_index as usize) = word;
        }
    }
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn h264_crop_2d(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &H264Crop2dPush,
    #[spirv(spec_constant(id = 0, default = 0))] sample_kind: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] samples: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [u32],
) {
    let word_x = global_id.x;
    let row = global_id.y;
    if row >= push.output_height {
        return;
    }

    if sample_kind == 0 {
        let words_per_row = push.output_width >> 2;
        if word_x >= words_per_row {
            return;
        }

        let col = word_x << 2;
        let source = (push.offset + row * push.padded_width + col) as usize;
        let first = unsafe { *samples.index_unchecked(source) };
        let second = unsafe { *samples.index_unchecked(source + 1) };
        let third = unsafe { *samples.index_unchecked(source + 2) };
        let fourth = unsafe { *samples.index_unchecked(source + 3) };
        let packed = pack_u8x4(first, second, third, fourth);
        let destination = (row * words_per_row + word_x) as usize;
        unsafe {
            *output.index_unchecked_mut(destination) = packed;
        }
    } else if sample_kind == 1 {
        let words_per_row = push.output_width >> 1;
        if word_x >= words_per_row {
            return;
        }

        let col = word_x << 1;
        let source = (push.offset + row * push.padded_width + col) as usize;
        let low = unsafe { *samples.index_unchecked(source) };
        let high = unsafe { *samples.index_unchecked(source + 1) };
        let packed = pack_u16x2(low, high);
        let destination = (row * words_per_row + word_x) as usize;
        unsafe {
            *output.index_unchecked_mut(destination) = packed;
        }
    } else {
        if word_x >= push.output_width {
            return;
        }

        let source = (push.offset + row * push.padded_width + word_x) as usize;
        let word = unsafe { *samples.index_unchecked(source) };
        let destination = (row * push.output_width + word_x) as usize;
        unsafe {
            *output.index_unchecked_mut(destination) = word;
        }
    }
}
