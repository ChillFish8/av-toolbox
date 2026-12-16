#[cfg(any(test, feature = "test-support"))]
use av_toolbox_gpu::GpuBuffer;
use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::{Eedi2Settings, FieldBuffer, FieldPass, GapBuffer};
#[cfg(any(test, feature = "test-support"))]
use crate::dispatch::row_stride_1d;
use crate::dispatch::{launch_2d, launch_groups};
#[cfg(any(test, feature = "test-support"))]
use crate::shaders::aa::EEDI2_FILL_ROUND_KERNEL;
use crate::shaders::aa::{EEDI2_FILL_GAPS_BOTH_KERNEL, EEDI2_FILL_GAPS_KERNEL};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct FillGapsPush {
    width: u32,
    gap_rows: u32,
    peak: f32,
    neutral: f32,
    eight: f32,
    reduce_quarter: f32,
}

#[cfg(any(test, feature = "test-support"))]
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct FillRoundPush {
    cases: u32,
    row_stride: u32,
}

pub(super) fn fill_gaps(
    client: &GpuClient,
    pass: &FieldPass<'_>,
    settings: &Eedi2Settings,
    source: GapBuffer,
    destination: GapBuffer,
) -> Result<(), GpuError> {
    assert_ne!(source, destination, "a fill cannot fill a gap map in place");

    let gap_rows = pass.rows - 1;
    let push = FillGapsPush {
        width: pass.width,
        gap_rows,
        peak: settings.peak,
        neutral: settings.neutral,
        eight: settings.eight,
        reduce_quarter: settings.reduce_quarter,
    };
    let bindings = [
        pass.gap_range(source),
        pass.field_range(FieldBuffer::Edges),
        pass.gap_range(destination),
    ];

    launch_2d(
        client,
        &EEDI2_FILL_GAPS_KERNEL,
        &[],
        &push,
        &bindings,
        pass.width,
        gap_rows,
    )
}

pub(super) fn fill_gaps_both(
    client: &GpuClient,
    even: &FieldPass<'_>,
    odd: &FieldPass<'_>,
    settings: &Eedi2Settings,
    source: GapBuffer,
    destination: GapBuffer,
) -> Result<(), GpuError> {
    assert_ne!(source, destination, "a fill cannot fill a gap map in place");

    let gap_rows = even.rows - 1;
    let push = FillGapsPush {
        width: even.width,
        gap_rows,
        peak: settings.peak,
        neutral: settings.neutral,
        eight: settings.eight,
        reduce_quarter: settings.reduce_quarter,
    };
    let bindings = [
        even.gap_range(source),
        even.field_range(FieldBuffer::Edges),
        even.gap_range(destination),
        odd.gap_range(source),
        odd.field_range(FieldBuffer::Edges),
        odd.gap_range(destination),
    ];
    let groups = [even.width.div_ceil(16), gap_rows.div_ceil(16), 2];

    launch_groups(
        client,
        &EEDI2_FILL_GAPS_BOTH_KERNEL,
        &[],
        &push,
        &bindings,
        groups,
    )
}

/// Evaluates the fills' `FILLROUND(difference, length, step)` on the device for each case, handing back a
/// buffer of one f32 result per case.
///
/// Every `|difference|` must be below `2^16`, every `length` between 2 and 65535, and every `step` below its
/// `length`.
#[cfg(any(test, feature = "test-support"))]
pub fn eedi2_fill_round(
    client: &GpuClient,
    differences: &[i32],
    lengths: &[u32],
    steps: &[u32],
) -> Result<GpuBuffer, GpuError> {
    let cases = differences.len();

    assert!(
        lengths.len() == cases && steps.len() == cases,
        "every case needs a difference, a length and a step"
    );

    let mut difference_values = Vec::with_capacity(cases);
    let mut length_values = Vec::with_capacity(cases);
    let mut step_values = Vec::with_capacity(cases);
    for ((difference, length), step) in differences.iter().zip(lengths).zip(steps) {
        assert!(
            difference.unsigned_abs() < 1 << 16,
            "a fill difference is below 2^16, not {difference}"
        );
        assert!(
            (2..=65535).contains(length) && step < length,
            "a fill needs a length between 2 and 65535 and a step below it, not {length} and {step}"
        );

        difference_values.push(*difference as f32);
        length_values.push(*length as f32);
        step_values.push(*step as f32);
    }

    let difference_buffer = client.upload(&difference_values)?;
    let length_buffer = client.upload(&length_values)?;
    let step_buffer = client.upload(&step_values)?;
    let bytes = (cases * size_of::<f32>()).max(4) as u64;
    let results = client.alloc(bytes)?;

    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(cases, EEDI2_FILL_ROUND_KERNEL.workgroup[0], max_workgroups);
    let push = FillRoundPush {
        cases: cases as u32,
        row_stride,
    };
    let bindings = [
        difference_buffer.whole(),
        length_buffer.whole(),
        step_buffer.whole(),
        results.whole(),
    ];

    launch_groups(client, &EEDI2_FILL_ROUND_KERNEL, &[], &push, &bindings, groups)?;

    Ok(results)
}
