use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::{PlanePush, load_tile};

const TILE_3X3_DIM: u32 = 18;
const TILE_3X3_STRIDE: u32 = 19;
const TILE_3X3_LEN: usize = (TILE_3X3_DIM * TILE_3X3_STRIDE) as usize;

const TILE_5X5_DIM: u32 = 20;
const TILE_5X5_STRIDE: u32 = 21;
const TILE_5X5_LEN: usize = (TILE_5X5_DIM * TILE_5X5_STRIDE) as usize;

const TILE_7X7_DIM: u32 = 22;
const TILE_7X7_STRIDE: u32 = 23;
const TILE_7X7_LEN: usize = (TILE_7X7_DIM * TILE_7X7_STRIDE) as usize;

macro_rules! cswap {
    ($first:ident, $second:ident) => {
        let low = $first.min($second);
        let high = $first.max($second);
        $first = low;
        $second = high;
    };
}

pub(crate) use cswap;

macro_rules! drop_min_max {
    ($first:ident; $($mid:ident),+; $last:ident) => {
        $(cswap!($first, $mid);)+
        cswap!($first, $last);
        $(cswap!($mid, $last);)+
    };
}

#[inline(always)]
fn tile_sample<const STRIDE: u32, const LEN: usize>(
    tile: &[f32; LEN],
    local_x: u32,
    local_y: u32,
    offset_x: u32,
    offset_y: u32,
) -> f32 {
    let index = ((local_y + offset_y) * STRIDE + (local_x + offset_x)) as usize;
    unsafe { *tile.index_unchecked(index) }
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "scalar sorting network operates on nine registers directly"
)]
#[expect(
    unused_assignments,
    reason = "sorting network discards non-median lanes after final swaps"
)]
pub(crate) fn median_of_9(
    mut v0: f32,
    mut v1: f32,
    mut v2: f32,
    mut v3: f32,
    mut v4: f32,
    mut v5: f32,
    mut v6: f32,
    mut v7: f32,
    mut v8: f32,
) -> f32 {
    cswap!(v1, v2);
    cswap!(v4, v5);
    cswap!(v7, v8);
    cswap!(v0, v1);
    cswap!(v3, v4);
    cswap!(v6, v7);
    cswap!(v1, v2);
    cswap!(v4, v5);
    cswap!(v7, v8);
    cswap!(v0, v3);
    cswap!(v5, v8);
    cswap!(v4, v7);
    cswap!(v3, v6);
    cswap!(v1, v4);
    cswap!(v2, v5);
    cswap!(v4, v7);
    cswap!(v4, v2);
    cswap!(v6, v4);
    cswap!(v4, v2);

    v4
}

#[inline(always)]
#[expect(
    unused_assignments,
    reason = "sorting network discards non-median lanes after final swaps"
)]
pub(crate) fn median_of_25_from_tile(tile: &[f32; TILE_5X5_LEN], local_x: u32, local_y: u32) -> f32 {
    let mut v0 = tile_sample::<TILE_5X5_STRIDE, TILE_5X5_LEN>(tile, local_x, local_y, 0, 0);
    let mut v1 = tile_sample::<TILE_5X5_STRIDE, TILE_5X5_LEN>(tile, local_x, local_y, 1, 0);
    let mut v2 = tile_sample::<TILE_5X5_STRIDE, TILE_5X5_LEN>(tile, local_x, local_y, 2, 0);
    let mut v3 = tile_sample::<TILE_5X5_STRIDE, TILE_5X5_LEN>(tile, local_x, local_y, 3, 0);
    let mut v4 = tile_sample::<TILE_5X5_STRIDE, TILE_5X5_LEN>(tile, local_x, local_y, 4, 0);
    let mut v5 = tile_sample::<TILE_5X5_STRIDE, TILE_5X5_LEN>(tile, local_x, local_y, 0, 1);
    let mut v6 = tile_sample::<TILE_5X5_STRIDE, TILE_5X5_LEN>(tile, local_x, local_y, 1, 1);
    let mut v7 = tile_sample::<TILE_5X5_STRIDE, TILE_5X5_LEN>(tile, local_x, local_y, 2, 1);
    let mut v8 = tile_sample::<TILE_5X5_STRIDE, TILE_5X5_LEN>(tile, local_x, local_y, 3, 1);
    let mut v9 = tile_sample::<TILE_5X5_STRIDE, TILE_5X5_LEN>(tile, local_x, local_y, 4, 1);
    let mut v10 = tile_sample::<TILE_5X5_STRIDE, TILE_5X5_LEN>(tile, local_x, local_y, 0, 2);
    let mut v11 = tile_sample::<TILE_5X5_STRIDE, TILE_5X5_LEN>(tile, local_x, local_y, 1, 2);
    let mut v12 = tile_sample::<TILE_5X5_STRIDE, TILE_5X5_LEN>(tile, local_x, local_y, 2, 2);
    let mut v13 = tile_sample::<TILE_5X5_STRIDE, TILE_5X5_LEN>(tile, local_x, local_y, 3, 2);
    let mut v14 = tile_sample::<TILE_5X5_STRIDE, TILE_5X5_LEN>(tile, local_x, local_y, 4, 2);
    let mut v15 = tile_sample::<TILE_5X5_STRIDE, TILE_5X5_LEN>(tile, local_x, local_y, 0, 3);
    let mut v16 = tile_sample::<TILE_5X5_STRIDE, TILE_5X5_LEN>(tile, local_x, local_y, 1, 3);
    let mut v17 = tile_sample::<TILE_5X5_STRIDE, TILE_5X5_LEN>(tile, local_x, local_y, 2, 3);
    let mut v18 = tile_sample::<TILE_5X5_STRIDE, TILE_5X5_LEN>(tile, local_x, local_y, 3, 3);
    let mut v19 = tile_sample::<TILE_5X5_STRIDE, TILE_5X5_LEN>(tile, local_x, local_y, 4, 3);
    let mut v20 = tile_sample::<TILE_5X5_STRIDE, TILE_5X5_LEN>(tile, local_x, local_y, 0, 4);
    let mut v21 = tile_sample::<TILE_5X5_STRIDE, TILE_5X5_LEN>(tile, local_x, local_y, 1, 4);
    let mut v22 = tile_sample::<TILE_5X5_STRIDE, TILE_5X5_LEN>(tile, local_x, local_y, 2, 4);
    let mut v23 = tile_sample::<TILE_5X5_STRIDE, TILE_5X5_LEN>(tile, local_x, local_y, 3, 4);
    let mut v24 = tile_sample::<TILE_5X5_STRIDE, TILE_5X5_LEN>(tile, local_x, local_y, 4, 4);

    cswap!(v0, v1);
    cswap!(v3, v4);
    cswap!(v2, v4);
    cswap!(v2, v3);
    cswap!(v6, v7);
    cswap!(v5, v7);
    cswap!(v5, v6);
    cswap!(v9, v10);
    cswap!(v8, v10);
    cswap!(v8, v9);
    cswap!(v12, v13);
    cswap!(v11, v13);
    cswap!(v11, v12);
    cswap!(v15, v16);
    cswap!(v14, v16);
    cswap!(v14, v15);
    cswap!(v18, v19);
    cswap!(v17, v19);
    cswap!(v17, v18);
    cswap!(v21, v22);
    cswap!(v20, v22);
    cswap!(v20, v21);
    cswap!(v23, v24);
    cswap!(v2, v5);
    cswap!(v3, v6);
    cswap!(v0, v6);
    cswap!(v0, v3);
    cswap!(v4, v7);
    cswap!(v1, v7);
    cswap!(v1, v4);
    cswap!(v11, v14);
    cswap!(v8, v14);
    cswap!(v8, v11);
    cswap!(v12, v15);
    cswap!(v9, v15);
    cswap!(v9, v12);
    cswap!(v13, v16);
    cswap!(v10, v16);
    cswap!(v10, v13);
    cswap!(v20, v23);
    cswap!(v17, v23);
    cswap!(v17, v20);
    cswap!(v21, v24);
    cswap!(v18, v24);
    cswap!(v18, v21);
    cswap!(v19, v22);
    cswap!(v8, v17);
    cswap!(v9, v18);
    cswap!(v0, v18);
    cswap!(v0, v9);
    cswap!(v10, v19);
    cswap!(v1, v19);
    cswap!(v1, v10);
    cswap!(v11, v20);
    cswap!(v2, v20);
    cswap!(v2, v11);
    cswap!(v12, v21);
    cswap!(v3, v21);
    cswap!(v3, v12);
    cswap!(v13, v22);
    cswap!(v4, v22);
    cswap!(v4, v13);
    cswap!(v14, v23);
    cswap!(v5, v23);
    cswap!(v5, v14);
    cswap!(v15, v24);
    cswap!(v6, v24);
    cswap!(v6, v15);
    cswap!(v7, v16);
    cswap!(v7, v19);
    cswap!(v13, v21);
    cswap!(v15, v23);
    cswap!(v7, v13);
    cswap!(v7, v15);
    cswap!(v1, v9);
    cswap!(v3, v11);
    cswap!(v5, v17);
    cswap!(v11, v17);
    cswap!(v9, v17);
    cswap!(v4, v10);
    cswap!(v6, v12);
    cswap!(v7, v14);
    cswap!(v4, v6);
    cswap!(v4, v7);
    cswap!(v12, v14);
    cswap!(v10, v14);
    cswap!(v6, v7);
    cswap!(v10, v12);
    cswap!(v6, v10);
    cswap!(v6, v17);
    cswap!(v12, v17);
    cswap!(v7, v17);
    cswap!(v7, v10);
    cswap!(v12, v18);
    cswap!(v7, v12);
    cswap!(v10, v18);
    cswap!(v12, v20);
    cswap!(v10, v20);
    cswap!(v10, v12);

    v12
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn median_3x3(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(workgroup)] tile: &mut [f32; TILE_3X3_LEN],
    #[spirv(push_constant)] push: &PlanePush,
) {
    load_tile::<1, TILE_3X3_DIM, TILE_3X3_STRIDE, TILE_3X3_LEN>(
        input,
        tile,
        wg_id,
        lid,
        push.width,
        push.height,
        0,
    );
    workgroup_memory_barrier_with_group_sync();

    let gx = wg_id.x * 16 + lid.x;
    let gy = wg_id.y * 16 + lid.y;
    if gx >= push.width || gy >= push.height {
        return;
    }

    let local_x = lid.x;
    let local_y = lid.y;
    let v0 = tile_sample::<TILE_3X3_STRIDE, TILE_3X3_LEN>(tile, local_x, local_y, 0, 0);
    let v1 = tile_sample::<TILE_3X3_STRIDE, TILE_3X3_LEN>(tile, local_x, local_y, 1, 0);
    let v2 = tile_sample::<TILE_3X3_STRIDE, TILE_3X3_LEN>(tile, local_x, local_y, 2, 0);
    let v3 = tile_sample::<TILE_3X3_STRIDE, TILE_3X3_LEN>(tile, local_x, local_y, 0, 1);
    let v4 = tile_sample::<TILE_3X3_STRIDE, TILE_3X3_LEN>(tile, local_x, local_y, 1, 1);
    let v5 = tile_sample::<TILE_3X3_STRIDE, TILE_3X3_LEN>(tile, local_x, local_y, 2, 1);
    let v6 = tile_sample::<TILE_3X3_STRIDE, TILE_3X3_LEN>(tile, local_x, local_y, 0, 2);
    let v7 = tile_sample::<TILE_3X3_STRIDE, TILE_3X3_LEN>(tile, local_x, local_y, 1, 2);
    let v8 = tile_sample::<TILE_3X3_STRIDE, TILE_3X3_LEN>(tile, local_x, local_y, 2, 2);

    let out_index = (gy * push.width + gx) as usize;
    let result = median_of_9(v0, v1, v2, v3, v4, v5, v6, v7, v8);
    unsafe {
        *output.index_unchecked_mut(out_index) = result;
    }
}

#[spirv(compute(threads(16, 16, 1)))]
pub fn median_5x5(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(workgroup)] tile: &mut [f32; TILE_5X5_LEN],
    #[spirv(push_constant)] push: &PlanePush,
) {
    load_tile::<2, TILE_5X5_DIM, TILE_5X5_STRIDE, TILE_5X5_LEN>(
        input,
        tile,
        wg_id,
        lid,
        push.width,
        push.height,
        0,
    );
    workgroup_memory_barrier_with_group_sync();

    let gx = wg_id.x * 16 + lid.x;
    let gy = wg_id.y * 16 + lid.y;
    if gx >= push.width || gy >= push.height {
        return;
    }

    let out_index = (gy * push.width + gx) as usize;
    let result = median_of_25_from_tile(tile, lid.x, lid.y);
    unsafe {
        *output.index_unchecked_mut(out_index) = result;
    }
}

#[spirv(compute(threads(16, 16, 1)))]
#[expect(
    unused_assignments,
    reason = "forgetful selection discards min and max lanes after each round"
)]
pub fn median_7x7(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(workgroup)] tile: &mut [f32; TILE_7X7_LEN],
    #[spirv(push_constant)] push: &PlanePush,
) {
    load_tile::<3, TILE_7X7_DIM, TILE_7X7_STRIDE, TILE_7X7_LEN>(
        input,
        tile,
        wg_id,
        lid,
        push.width,
        push.height,
        0,
    );
    workgroup_memory_barrier_with_group_sync();

    let gx = wg_id.x * 16 + lid.x;
    let gy = wg_id.y * 16 + lid.y;
    if gx >= push.width || gy >= push.height {
        return;
    }

    let local_x = lid.x;
    let local_y = lid.y;
    let mut w0 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 0, 0);
    let mut w1 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 1, 0);
    let mut w2 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 2, 0);
    let mut w3 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 3, 0);
    let mut w4 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 4, 0);
    let mut w5 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 5, 0);
    let mut w6 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 6, 0);
    let mut w7 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 0, 1);
    let mut w8 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 1, 1);
    let mut w9 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 2, 1);
    let mut w10 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 3, 1);
    let mut w11 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 4, 1);
    let mut w12 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 5, 1);
    let mut w13 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 6, 1);
    let mut w14 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 0, 2);
    let mut w15 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 1, 2);
    let mut w16 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 2, 2);
    let mut w17 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 3, 2);
    let mut w18 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 4, 2);
    let mut w19 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 5, 2);
    let mut w20 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 6, 2);
    let mut w21 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 0, 3);
    let mut w22 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 1, 3);
    let mut w23 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 2, 3);
    let mut w24 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 3, 3);
    let mut w25 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 4, 3);

    drop_min_max!(
        w0; w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15, w16, w17, w18, w19, w20, w21, w22, w23,
        w24; w25
    );
    w0 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 5, 3);
    drop_min_max!(
        w0; w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15, w16, w17, w18, w19, w20, w21, w22, w23;
        w24
    );
    w0 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 6, 3);
    drop_min_max!(
        w0; w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15, w16, w17, w18, w19, w20, w21, w22; w23
    );
    w0 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 0, 4);
    drop_min_max!(
        w0; w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15, w16, w17, w18, w19, w20, w21; w22
    );
    w0 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 1, 4);
    drop_min_max!(
        w0; w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15, w16, w17, w18, w19, w20; w21
    );
    w0 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 2, 4);
    drop_min_max!(
        w0; w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15, w16, w17, w18, w19; w20
    );
    w0 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 3, 4);
    drop_min_max!(
        w0; w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15, w16, w17, w18; w19
    );
    w0 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 4, 4);
    drop_min_max!(
        w0; w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15, w16, w17; w18
    );
    w0 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 5, 4);
    drop_min_max!(
        w0; w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15, w16; w17
    );
    w0 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 6, 4);
    drop_min_max!(
        w0; w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15; w16
    );
    w0 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 0, 5);
    drop_min_max!(
        w0; w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14; w15
    );
    w0 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 1, 5);
    drop_min_max!(
        w0; w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13; w14
    );
    w0 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 2, 5);
    drop_min_max!(w0; w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12; w13);
    w0 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 3, 5);
    drop_min_max!(w0; w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11; w12);
    w0 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 4, 5);
    drop_min_max!(w0; w1, w2, w3, w4, w5, w6, w7, w8, w9, w10; w11);
    w0 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 5, 5);
    drop_min_max!(w0; w1, w2, w3, w4, w5, w6, w7, w8, w9; w10);
    w0 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 6, 5);
    drop_min_max!(w0; w1, w2, w3, w4, w5, w6, w7, w8; w9);
    w0 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 0, 6);
    drop_min_max!(w0; w1, w2, w3, w4, w5, w6, w7; w8);
    w0 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 1, 6);
    drop_min_max!(w0; w1, w2, w3, w4, w5, w6; w7);
    w0 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 2, 6);
    drop_min_max!(w0; w1, w2, w3, w4, w5; w6);
    w0 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 3, 6);
    drop_min_max!(w0; w1, w2, w3, w4; w5);
    w0 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 4, 6);
    drop_min_max!(w0; w1, w2, w3; w4);
    w0 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 5, 6);
    drop_min_max!(w0; w1, w2; w3);
    w0 = tile_sample::<TILE_7X7_STRIDE, TILE_7X7_LEN>(tile, local_x, local_y, 6, 6);

    cswap!(w0, w1);
    cswap!(w1, w2);
    cswap!(w0, w1);

    let out_index = (gy * push.width + gx) as usize;
    unsafe {
        *output.index_unchecked_mut(out_index) = w1;
    }
}
