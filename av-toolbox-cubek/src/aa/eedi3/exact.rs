#[cfg(any(test, feature = "test-support"))]
use av_toolbox_gpu::{GpuClient, GpuError};
#[cfg(any(test, feature = "test-support"))]
use bytemuck::{Pod, Zeroable};

#[cfg(any(test, feature = "test-support"))]
use crate::dispatch::{launch_groups, row_stride_1d};
#[cfg(any(test, feature = "test-support"))]
use crate::shaders::aa::EEDI3_MUL_EXACT_KERNEL;

#[cfg(any(test, feature = "test-support"))]
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct MulExactPush {
    cases: u32,
    row_stride: u32,
}

/// The products `fl(a * b)` of each `a` in `left` and `b` in `right` on the device, through the exact
/// multiply EEDI3's reliability check blends with.
///
/// Every value must be finite.
#[cfg(any(test, feature = "test-support"))]
pub fn eedi3_mul_exact(client: &GpuClient, left: &[f32], right: &[f32]) -> Result<Vec<f32>, GpuError> {
    let cases = left.len();
    assert_eq!(right.len(), cases, "every left value needs a right value");

    let operands = left.iter().chain(right);
    for value in operands {
        assert!(
            value.is_finite(),
            "the exact multiply takes finite values, not {value}"
        );
    }

    if cases == 0 {
        return Ok(Vec::new());
    }

    let left_buffer = client.upload(left)?;
    let right_buffer = client.upload(right)?;
    let products = client.alloc(size_of_val(left) as u64)?;

    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(cases, EEDI3_MUL_EXACT_KERNEL.workgroup[0], max_workgroups);
    let push = MulExactPush {
        cases: cases as u32,
        row_stride,
    };
    let bindings = [left_buffer.whole(), right_buffer.whole(), products.whole()];

    launch_groups(client, &EEDI3_MUL_EXACT_KERNEL, &[], &push, &bindings, groups)?;

    client.read::<f32>(&products)
}
