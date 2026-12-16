use av_toolbox_gpu::{GpuBuffer, GpuClient};
use bytemuck::{Pod, Zeroable};

use crate::cnn::{CnnError, Precision};
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::shaders::cnn as shaders;

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct AddPush {
    count: u32,
    row_stride: u32,
}

/// Adds the first `count` values of `addend` to `values` in place, summing in f32.
pub fn add_in_place(
    client: &GpuClient,
    values: &GpuBuffer,
    addend: &GpuBuffer,
    count: usize,
    precision: Precision,
) -> Result<(), CnnError> {
    if count == 0 {
        return Ok(());
    }

    let bytes = (count * precision.bytes()) as u64;
    assert!(
        values.bytes() >= bytes,
        "the values are smaller than {count} values"
    );
    assert!(
        addend.bytes() >= bytes,
        "the addend is smaller than {count} values"
    );

    let kernel = match precision {
        Precision::F16 => &shaders::CNN_ADD_IN_PLACE_F16,
        Precision::F32 => &shaders::CNN_ADD_IN_PLACE_F32,
    };

    let (groups, row_stride) = row_stride_1d(count, kernel.workgroup[0], client.properties().max_workgroups);
    let push = AddPush {
        count: u32::try_from(count).expect("add_in_place count fits in u32"),
        row_stride,
    };

    launch_groups(
        client,
        kernel,
        &[],
        &push,
        &[values.whole(), addend.whole()],
        groups,
    )
    .map_err(CnnError::from)
}
