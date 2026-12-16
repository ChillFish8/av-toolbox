use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::{Eedi2Settings, FieldBuffer, FieldPass};
use crate::dispatch::{launch_2d, launch_groups};
use crate::shaders::aa::{
    EEDI2_EDGE_MASK_BOTH_KERNEL,
    EEDI2_EDGE_MASK_KERNEL,
    EEDI2_REFINE_EDGES_BOTH_KERNEL,
    EEDI2_REFINE_EDGES_KERNEL,
};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct EdgeMaskPush {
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
struct RefineEdgesPush {
    width: u32,
    rows: u32,
    estr: f32,
    dstr: f32,
}

pub(super) fn edge_mask(
    client: &GpuClient,
    pass: &FieldPass<'_>,
    settings: &Eedi2Settings,
    destination: FieldBuffer,
) -> Result<(), GpuError> {
    let push = EdgeMaskPush {
        width: pass.width,
        rows: pass.rows,
        offset: pass.offset,
        reduce: settings.reduce,
        ten: settings.ten,
        mthresh_squared: settings.mthresh_squared,
        lthresh: settings.lthresh,
        vthresh_81: settings.vthresh_81,
    };
    let bindings = [pass.input.range(), pass.field_range(destination)];

    launch_2d(
        client,
        &EEDI2_EDGE_MASK_KERNEL,
        &[],
        &push,
        &bindings,
        pass.width,
        pass.rows,
    )
}

pub(super) fn refine_edges(
    client: &GpuClient,
    pass: &FieldPass<'_>,
    settings: &Eedi2Settings,
) -> Result<(), GpuError> {
    let push = RefineEdgesPush {
        width: pass.width,
        rows: pass.rows,
        estr: settings.estr,
        dstr: settings.dstr,
    };
    let bindings = [
        pass.field_range(FieldBuffer::Working),
        pass.field_range(FieldBuffer::Edges),
    ];

    launch_2d(
        client,
        &EEDI2_REFINE_EDGES_KERNEL,
        &[],
        &push,
        &bindings,
        pass.width,
        pass.rows,
    )
}

pub(super) fn edge_mask_both(
    client: &GpuClient,
    even: &FieldPass<'_>,
    odd: &FieldPass<'_>,
    settings: &Eedi2Settings,
    destination: FieldBuffer,
) -> Result<(), GpuError> {
    let push = EdgeMaskPush {
        width: even.width,
        rows: even.rows,
        offset: 0,
        reduce: settings.reduce,
        ten: settings.ten,
        mthresh_squared: settings.mthresh_squared,
        lthresh: settings.lthresh,
        vthresh_81: settings.vthresh_81,
    };
    let bindings = [
        even.input.range(),
        even.field_range(destination),
        odd.field_range(destination),
    ];
    let groups = [even.width.div_ceil(16), even.rows.div_ceil(16), 2];

    launch_groups(
        client,
        &EEDI2_EDGE_MASK_BOTH_KERNEL,
        &[],
        &push,
        &bindings,
        groups,
    )
}

pub(super) fn refine_edges_both(
    client: &GpuClient,
    even: &FieldPass<'_>,
    odd: &FieldPass<'_>,
    settings: &Eedi2Settings,
) -> Result<(), GpuError> {
    let push = RefineEdgesPush {
        width: even.width,
        rows: even.rows,
        estr: settings.estr,
        dstr: settings.dstr,
    };
    let bindings = [
        even.field_range(FieldBuffer::Working),
        even.field_range(FieldBuffer::Edges),
        odd.field_range(FieldBuffer::Working),
        odd.field_range(FieldBuffer::Edges),
    ];
    let groups = [even.width.div_ceil(16), even.rows.div_ceil(16), 2];

    launch_groups(
        client,
        &EEDI2_REFINE_EDGES_BOTH_KERNEL,
        &[],
        &push,
        &bindings,
        groups,
    )
}
