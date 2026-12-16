use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::FieldPass;
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::shaders::aa::{EEDI3_EDGE_FLAGS_KERNEL, EEDI3_LENDERS_KERNEL};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct EdgeFlagsPush {
    rows: u32,
    row_stride: u32,
    width: u32,
    first_rebuilt: u32,
    mdis: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct LendersPush {
    rows: u32,
    row_stride: u32,
}

pub(super) fn mark_active_edges(client: &GpuClient, pass: &FieldPass<'_>) -> Result<(), GpuError> {
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(
        pass.rows as usize,
        EEDI3_EDGE_FLAGS_KERNEL.workgroup[0],
        max_workgroups,
    );
    let mask = pass.mask_plane();
    let push = EdgeFlagsPush {
        rows: pass.rows,
        row_stride,
        width: pass.width,
        first_rebuilt: pass.first_rebuilt,
        mdis: pass.settings.mdis,
    };
    let bindings = [mask.range(), pass.scratch.lenders.whole()];

    launch_groups(client, &EEDI3_EDGE_FLAGS_KERNEL, &[], &push, &bindings, groups)
}

pub(super) fn find_lenders(client: &GpuClient, pass: &FieldPass<'_>) -> Result<(), GpuError> {
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(
        pass.rows as usize,
        EEDI3_LENDERS_KERNEL.workgroup[0],
        max_workgroups,
    );
    let push = LendersPush {
        rows: pass.rows,
        row_stride,
    };
    let bindings = [pass.scratch.lenders.whole()];

    launch_groups(client, &EEDI3_LENDERS_KERNEL, &[], &push, &bindings, groups)
}
