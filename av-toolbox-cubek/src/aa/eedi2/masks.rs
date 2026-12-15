use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::{Eedi2Settings, FieldBuffer, FieldPass};
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::shaders::aa::{
    EEDI2_DILATE_KERNEL,
    EEDI2_EDGE_MASK_KERNEL,
    EEDI2_ERODE_KERNEL,
    EEDI2_REMOVE_SMALL_GAPS_KERNEL,
};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct EdgeMaskPush {
    samples: u32,
    row_stride: u32,
    width: u32,
    rows: u32,
    offset: u32,
    reduce: f32,
    ten: f32,
    mthresh_squared: f32,
    lthresh: f32,
    vthresh_81: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct MorphPush {
    samples: u32,
    row_stride: u32,
    width: u32,
    rows: u32,
    strength: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct RemoveSmallGapsPush {
    samples: u32,
    row_stride: u32,
    width: u32,
    rows: u32,
}

pub(super) fn edge_mask(
    client: &GpuClient,
    pass: &FieldPass<'_>,
    settings: &Eedi2Settings,
) -> Result<(), GpuError> {
    let samples = pass.field_samples();
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, EEDI2_EDGE_MASK_KERNEL.workgroup[0], max_workgroups);
    let push = EdgeMaskPush {
        samples: samples as u32,
        row_stride,
        width: pass.width,
        rows: pass.rows,
        offset: pass.offset,
        reduce: settings.reduce,
        ten: settings.ten,
        mthresh_squared: settings.mthresh_squared,
        lthresh: settings.lthresh,
        vthresh_81: settings.vthresh_81,
    };
    let bindings = [pass.input.range(), pass.field_range(FieldBuffer::Edges)];

    launch_groups(client, &EEDI2_EDGE_MASK_KERNEL, &[], &push, &bindings, groups)
}

pub(super) fn erode(
    client: &GpuClient,
    pass: &FieldPass<'_>,
    settings: &Eedi2Settings,
) -> Result<(), GpuError> {
    let samples = pass.field_samples();
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, EEDI2_ERODE_KERNEL.workgroup[0], max_workgroups);
    let push = MorphPush {
        samples: samples as u32,
        row_stride,
        width: pass.width,
        rows: pass.rows,
        strength: settings.estr,
    };
    let bindings = [
        pass.field_range(FieldBuffer::Edges),
        pass.field_range(FieldBuffer::Working),
    ];

    launch_groups(client, &EEDI2_ERODE_KERNEL, &[], &push, &bindings, groups)
}

pub(super) fn dilate(
    client: &GpuClient,
    pass: &FieldPass<'_>,
    settings: &Eedi2Settings,
) -> Result<(), GpuError> {
    let samples = pass.field_samples();
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, EEDI2_DILATE_KERNEL.workgroup[0], max_workgroups);
    let push = MorphPush {
        samples: samples as u32,
        row_stride,
        width: pass.width,
        rows: pass.rows,
        strength: settings.dstr,
    };
    let bindings = [
        pass.field_range(FieldBuffer::Working),
        pass.field_range(FieldBuffer::Edges),
    ];

    launch_groups(client, &EEDI2_DILATE_KERNEL, &[], &push, &bindings, groups)
}

pub(super) fn remove_small_gaps(client: &GpuClient, pass: &FieldPass<'_>) -> Result<(), GpuError> {
    let samples = pass.field_samples();
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(
        samples,
        EEDI2_REMOVE_SMALL_GAPS_KERNEL.workgroup[0],
        max_workgroups,
    );
    let push = RemoveSmallGapsPush {
        samples: samples as u32,
        row_stride,
        width: pass.width,
        rows: pass.rows,
    };
    let bindings = [
        pass.field_range(FieldBuffer::Working),
        pass.field_range(FieldBuffer::Edges),
    ];

    launch_groups(
        client,
        &EEDI2_REMOVE_SMALL_GAPS_KERNEL,
        &[],
        &push,
        &bindings,
        groups,
    )
}
