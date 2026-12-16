use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::FieldPass;
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::shaders::aa::{
    EEDI3_BACKTRACK_BOTH_KERNEL,
    EEDI3_BACKTRACK_KERNEL,
    EEDI3_INTERPOLATE_BOTH_KERNEL,
    EEDI3_INTERPOLATE_KERNEL,
};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct BacktrackPush {
    rows: u32,
    row_stride: u32,
    width: u32,
    groups: u32,
    active_words: u32,
    mdis: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct InterpolatePush {
    samples: u32,
    row_stride: u32,
    width: u32,
    height: u32,
    first_rebuilt: u32,
    peak: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct InterpolateBothPush {
    samples: u32,
    row_stride: u32,
    width: u32,
    height: u32,
    first_rebuilt: u32,
    peak: u32,
    other_first_rebuilt: u32,
}

pub(super) fn backtrack(client: &GpuClient, pass: &FieldPass<'_>) -> Result<(), GpuError> {
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(
        pass.rows as usize,
        EEDI3_BACKTRACK_KERNEL.workgroup[0],
        max_workgroups,
    );
    let masked = u32::from(pass.mclip.is_some());
    let push = BacktrackPush {
        rows: pass.rows,
        row_stride,
        width: pass.width,
        groups: pass.groups(),
        active_words: pass.active_words(),
        mdis: pass.settings.mdis,
    };
    let bindings = [
        pass.scratch.backpointers.whole(),
        pass.scratch.lenders.whole(),
        pass.scratch.directions.whole(),
    ];

    launch_groups(
        client,
        &EEDI3_BACKTRACK_KERNEL,
        &[masked],
        &push,
        &bindings,
        groups,
    )
}

pub(super) fn backtrack_both(
    client: &GpuClient,
    pass: &FieldPass<'_>,
    other: &FieldPass<'_>,
) -> Result<(), GpuError> {
    let max_workgroups = client.properties().max_workgroups;
    let total_rows = 2 * pass.rows as usize;
    let (groups, row_stride) = row_stride_1d(
        total_rows,
        EEDI3_BACKTRACK_BOTH_KERNEL.workgroup[0],
        max_workgroups,
    );
    let masked = u32::from(pass.mclip.is_some());
    let push = BacktrackPush {
        rows: pass.rows,
        row_stride,
        width: pass.width,
        groups: pass.groups(),
        active_words: pass.active_words(),
        mdis: pass.settings.mdis,
    };
    let bindings = [
        pass.scratch.backpointers.whole(),
        pass.scratch.lenders.whole(),
        pass.scratch.directions.whole(),
        other.scratch.backpointers.whole(),
        other.scratch.lenders.whole(),
        other.scratch.directions.whole(),
    ];

    launch_groups(
        client,
        &EEDI3_BACKTRACK_BOTH_KERNEL,
        &[masked],
        &push,
        &bindings,
        groups,
    )
}

pub(super) fn interpolate(client: &GpuClient, pass: &FieldPass<'_>) -> Result<(), GpuError> {
    let samples = pass.rebuilt_samples();
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, EEDI3_INTERPOLATE_KERNEL.workgroup[0], max_workgroups);
    let push = InterpolatePush {
        samples: samples as u32,
        row_stride,
        width: pass.width,
        height: pass.height,
        first_rebuilt: pass.first_rebuilt,
        peak: pass.settings.peak,
    };
    let bindings = [
        pass.input.range(),
        pass.scratch.directions.whole(),
        pass.scratch.rebuilt.whole(),
    ];

    launch_groups(client, &EEDI3_INTERPOLATE_KERNEL, &[], &push, &bindings, groups)
}

pub(super) fn interpolate_both(
    client: &GpuClient,
    pass: &FieldPass<'_>,
    other: &FieldPass<'_>,
) -> Result<(), GpuError> {
    let samples = pass.rebuilt_samples();
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(
        2 * samples,
        EEDI3_INTERPOLATE_BOTH_KERNEL.workgroup[0],
        max_workgroups,
    );
    let push = InterpolateBothPush {
        samples: samples as u32,
        row_stride,
        width: pass.width,
        height: pass.height,
        first_rebuilt: pass.first_rebuilt,
        peak: pass.settings.peak,
        other_first_rebuilt: other.first_rebuilt,
    };
    let bindings = [
        pass.input.range(),
        pass.scratch.directions.whole(),
        pass.scratch.rebuilt.whole(),
        other.scratch.directions.whole(),
        other.scratch.rebuilt.whole(),
    ];

    launch_groups(
        client,
        &EEDI3_INTERPOLATE_BOTH_KERNEL,
        &[],
        &push,
        &bindings,
        groups,
    )
}
