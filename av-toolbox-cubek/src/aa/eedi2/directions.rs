use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::{Eedi2Settings, FieldBuffer, FieldPass, GapBuffer};
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::shaders::aa::{
    EEDI2_CLEAN_DIRECTIONS_KERNEL,
    EEDI2_EXPAND_DIRECTIONS_KERNEL,
    EEDI2_EXPAND_GAPS_KERNEL,
    EEDI2_FILTER_DIRECTIONS_KERNEL,
    EEDI2_FILTER_GAPS_KERNEL,
    EEDI2_GAP_DIRECTIONS_KERNEL,
    EEDI2_RAW_DIRECTIONS_KERNEL,
};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct RawDirectionsPush {
    samples: u32,
    row_stride: u32,
    width: u32,
    rows: u32,
    offset: u32,
    maxd: u32,
    nt13: f32,
    nt19: f32,
    peak: f32,
    neutral: f32,
    four_unit: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct DirectionMapPush {
    samples: u32,
    row_stride: u32,
    width: u32,
    rows: u32,
    peak: f32,
    neutral: f32,
    unit: f32,
    reduce_quarter: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct CleanDirectionsPush {
    samples: u32,
    row_stride: u32,
    width: u32,
    rows: u32,
    peak: f32,
    neutral: f32,
    twelve: f32,
    reduce: f32,
}

pub(super) fn raw_directions(
    client: &GpuClient,
    pass: &FieldPass<'_>,
    settings: &Eedi2Settings,
) -> Result<(), GpuError> {
    let samples = pass.field_samples();
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) =
        row_stride_1d(samples, EEDI2_RAW_DIRECTIONS_KERNEL.workgroup[0], max_workgroups);
    let push = RawDirectionsPush {
        samples: samples as u32,
        row_stride,
        width: pass.width,
        rows: pass.rows,
        offset: pass.offset,
        maxd: settings.maxd,
        nt13: settings.nt13,
        nt19: settings.nt19,
        peak: settings.peak,
        neutral: settings.neutral,
        four_unit: 4.0 * settings.unit,
    };
    let bindings = [
        pass.input.range(),
        pass.field_range(FieldBuffer::Edges),
        pass.field_range(FieldBuffer::Working),
    ];

    launch_groups(
        client,
        &EEDI2_RAW_DIRECTIONS_KERNEL,
        &[],
        &push,
        &bindings,
        groups,
    )
}

pub(super) fn filter_directions(
    client: &GpuClient,
    pass: &FieldPass<'_>,
    settings: &Eedi2Settings,
) -> Result<(), GpuError> {
    let samples = pass.field_samples();
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(
        samples,
        EEDI2_FILTER_DIRECTIONS_KERNEL.workgroup[0],
        max_workgroups,
    );
    let push = DirectionMapPush {
        samples: samples as u32,
        row_stride,
        width: pass.width,
        rows: pass.rows,
        peak: settings.peak,
        neutral: settings.neutral,
        unit: settings.unit,
        reduce_quarter: settings.reduce_quarter,
    };
    let bindings = [
        pass.field_range(FieldBuffer::Working),
        pass.field_range(FieldBuffer::Edges),
        pass.field_range(FieldBuffer::Directions),
    ];

    launch_groups(
        client,
        &EEDI2_FILTER_DIRECTIONS_KERNEL,
        &[],
        &push,
        &bindings,
        groups,
    )
}

pub(super) fn expand_directions(
    client: &GpuClient,
    pass: &FieldPass<'_>,
    settings: &Eedi2Settings,
) -> Result<(), GpuError> {
    let samples = pass.field_samples();
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(
        samples,
        EEDI2_EXPAND_DIRECTIONS_KERNEL.workgroup[0],
        max_workgroups,
    );
    let push = DirectionMapPush {
        samples: samples as u32,
        row_stride,
        width: pass.width,
        rows: pass.rows,
        peak: settings.peak,
        neutral: settings.neutral,
        unit: settings.unit,
        reduce_quarter: settings.reduce_quarter,
    };
    let bindings = [
        pass.field_range(FieldBuffer::Directions),
        pass.field_range(FieldBuffer::Edges),
        pass.field_range(FieldBuffer::Working),
    ];

    launch_groups(
        client,
        &EEDI2_EXPAND_DIRECTIONS_KERNEL,
        &[],
        &push,
        &bindings,
        groups,
    )
}

pub(super) fn clean_directions(
    client: &GpuClient,
    pass: &FieldPass<'_>,
    settings: &Eedi2Settings,
) -> Result<(), GpuError> {
    let samples = pass.field_samples();
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(
        samples,
        EEDI2_CLEAN_DIRECTIONS_KERNEL.workgroup[0],
        max_workgroups,
    );
    let push = CleanDirectionsPush {
        samples: samples as u32,
        row_stride,
        width: pass.width,
        rows: pass.rows,
        peak: settings.peak,
        neutral: settings.neutral,
        twelve: settings.twelve,
        reduce: settings.reduce,
    };
    let bindings = [
        pass.field_range(FieldBuffer::Working),
        pass.field_range(FieldBuffer::Edges),
        pass.field_range(FieldBuffer::Directions),
    ];

    launch_groups(
        client,
        &EEDI2_CLEAN_DIRECTIONS_KERNEL,
        &[],
        &push,
        &bindings,
        groups,
    )
}

pub(super) fn gap_directions(
    client: &GpuClient,
    pass: &FieldPass<'_>,
    settings: &Eedi2Settings,
) -> Result<(), GpuError> {
    let samples = pass.gap_samples();
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) =
        row_stride_1d(samples, EEDI2_GAP_DIRECTIONS_KERNEL.workgroup[0], max_workgroups);
    let push = DirectionMapPush {
        samples: samples as u32,
        row_stride,
        width: pass.width,
        rows: pass.rows - 1,
        peak: settings.peak,
        neutral: settings.neutral,
        unit: settings.unit,
        reduce_quarter: settings.reduce_quarter,
    };
    let bindings = [
        pass.field_range(FieldBuffer::Directions),
        pass.field_range(FieldBuffer::Edges),
        pass.gap_range(GapBuffer::Working),
    ];

    launch_groups(
        client,
        &EEDI2_GAP_DIRECTIONS_KERNEL,
        &[],
        &push,
        &bindings,
        groups,
    )
}

pub(super) fn filter_gaps(
    client: &GpuClient,
    pass: &FieldPass<'_>,
    settings: &Eedi2Settings,
    source: GapBuffer,
    destination: GapBuffer,
) -> Result<(), GpuError> {
    assert_ne!(source, destination, "filter2x cannot filter a gap map in place");

    let samples = pass.gap_samples();
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, EEDI2_FILTER_GAPS_KERNEL.workgroup[0], max_workgroups);
    let push = DirectionMapPush {
        samples: samples as u32,
        row_stride,
        width: pass.width,
        rows: pass.rows - 1,
        peak: settings.peak,
        neutral: settings.neutral,
        unit: settings.unit,
        reduce_quarter: settings.reduce_quarter,
    };
    let bindings = [
        pass.gap_range(source),
        pass.field_range(FieldBuffer::Edges),
        pass.gap_range(destination),
    ];

    launch_groups(client, &EEDI2_FILTER_GAPS_KERNEL, &[], &push, &bindings, groups)
}

pub(super) fn expand_gaps(
    client: &GpuClient,
    pass: &FieldPass<'_>,
    settings: &Eedi2Settings,
    source: GapBuffer,
    destination: GapBuffer,
) -> Result<(), GpuError> {
    assert_ne!(source, destination, "expand2x cannot expand a gap map in place");

    let samples = pass.gap_samples();
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, EEDI2_EXPAND_GAPS_KERNEL.workgroup[0], max_workgroups);
    let push = DirectionMapPush {
        samples: samples as u32,
        row_stride,
        width: pass.width,
        rows: pass.rows - 1,
        peak: settings.peak,
        neutral: settings.neutral,
        unit: settings.unit,
        reduce_quarter: settings.reduce_quarter,
    };
    let bindings = [
        pass.gap_range(source),
        pass.field_range(FieldBuffer::Edges),
        pass.gap_range(destination),
    ];

    launch_groups(client, &EEDI2_EXPAND_GAPS_KERNEL, &[], &push, &bindings, groups)
}
