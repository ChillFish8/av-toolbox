use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::{Eedi2Settings, FieldBuffer, FieldPass, GapBuffer};
use crate::dispatch::{launch_2d, launch_groups};
use crate::shaders::aa::{
    EEDI2_CLEAN_DIRECTIONS_BOTH_KERNEL,
    EEDI2_CLEAN_DIRECTIONS_KERNEL,
    EEDI2_EXPAND_DIRECTIONS_BOTH_KERNEL,
    EEDI2_EXPAND_DIRECTIONS_KERNEL,
    EEDI2_EXPAND_GAPS_BOTH_KERNEL,
    EEDI2_EXPAND_GAPS_KERNEL,
    EEDI2_FILTER_DIRECTIONS_BOTH_KERNEL,
    EEDI2_FILTER_DIRECTIONS_KERNEL,
    EEDI2_FILTER_GAPS_BOTH_KERNEL,
    EEDI2_FILTER_GAPS_KERNEL,
    EEDI2_GAP_DIRECTIONS_BOTH_KERNEL,
    EEDI2_GAP_DIRECTIONS_KERNEL,
    EEDI2_RAW_DIRECTIONS_BOTH_KERNEL,
    EEDI2_RAW_DIRECTIONS_KERNEL,
};

const RAW_TILE_W: u32 = 128;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct RawDirectionsPush {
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
    let groups = [pass.width.div_ceil(RAW_TILE_W), pass.rows, 1];
    let push = RawDirectionsPush {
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
    let push = DirectionMapPush {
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

    launch_2d(
        client,
        &EEDI2_FILTER_DIRECTIONS_KERNEL,
        &[],
        &push,
        &bindings,
        pass.width,
        pass.rows,
    )
}

pub(super) fn expand_directions(
    client: &GpuClient,
    pass: &FieldPass<'_>,
    settings: &Eedi2Settings,
) -> Result<(), GpuError> {
    let push = DirectionMapPush {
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

    launch_2d(
        client,
        &EEDI2_EXPAND_DIRECTIONS_KERNEL,
        &[],
        &push,
        &bindings,
        pass.width,
        pass.rows,
    )
}

pub(super) fn clean_directions(
    client: &GpuClient,
    pass: &FieldPass<'_>,
    settings: &Eedi2Settings,
) -> Result<(), GpuError> {
    let push = CleanDirectionsPush {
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

    launch_2d(
        client,
        &EEDI2_CLEAN_DIRECTIONS_KERNEL,
        &[],
        &push,
        &bindings,
        pass.width,
        pass.rows,
    )
}

pub(super) fn gap_directions(
    client: &GpuClient,
    pass: &FieldPass<'_>,
    settings: &Eedi2Settings,
) -> Result<(), GpuError> {
    let gap_rows = pass.rows - 1;
    let push = DirectionMapPush {
        width: pass.width,
        rows: gap_rows,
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

    launch_2d(
        client,
        &EEDI2_GAP_DIRECTIONS_KERNEL,
        &[],
        &push,
        &bindings,
        pass.width,
        gap_rows,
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

    let gap_rows = pass.rows - 1;
    let push = DirectionMapPush {
        width: pass.width,
        rows: gap_rows,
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

    launch_2d(
        client,
        &EEDI2_FILTER_GAPS_KERNEL,
        &[],
        &push,
        &bindings,
        pass.width,
        gap_rows,
    )
}

pub(super) fn expand_gaps(
    client: &GpuClient,
    pass: &FieldPass<'_>,
    settings: &Eedi2Settings,
    source: GapBuffer,
    destination: GapBuffer,
) -> Result<(), GpuError> {
    assert_ne!(source, destination, "expand2x cannot expand a gap map in place");

    let gap_rows = pass.rows - 1;
    let push = DirectionMapPush {
        width: pass.width,
        rows: gap_rows,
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

    launch_2d(
        client,
        &EEDI2_EXPAND_GAPS_KERNEL,
        &[],
        &push,
        &bindings,
        pass.width,
        gap_rows,
    )
}

pub(super) fn raw_directions_both(
    client: &GpuClient,
    even: &FieldPass<'_>,
    odd: &FieldPass<'_>,
    settings: &Eedi2Settings,
) -> Result<(), GpuError> {
    let groups = [even.width.div_ceil(RAW_TILE_W), even.rows, 2];
    let push = RawDirectionsPush {
        width: even.width,
        rows: even.rows,
        offset: 0,
        maxd: settings.maxd,
        nt13: settings.nt13,
        nt19: settings.nt19,
        peak: settings.peak,
        neutral: settings.neutral,
        four_unit: 4.0 * settings.unit,
    };
    let bindings = [
        even.input.range(),
        even.field_range(FieldBuffer::Edges),
        even.field_range(FieldBuffer::Working),
        odd.field_range(FieldBuffer::Edges),
        odd.field_range(FieldBuffer::Working),
    ];

    launch_groups(
        client,
        &EEDI2_RAW_DIRECTIONS_BOTH_KERNEL,
        &[],
        &push,
        &bindings,
        groups,
    )
}

pub(super) fn filter_directions_both(
    client: &GpuClient,
    even: &FieldPass<'_>,
    odd: &FieldPass<'_>,
    settings: &Eedi2Settings,
) -> Result<(), GpuError> {
    let push = DirectionMapPush {
        width: even.width,
        rows: even.rows,
        peak: settings.peak,
        neutral: settings.neutral,
        unit: settings.unit,
        reduce_quarter: settings.reduce_quarter,
    };
    let bindings = [
        even.field_range(FieldBuffer::Working),
        even.field_range(FieldBuffer::Edges),
        even.field_range(FieldBuffer::Directions),
        odd.field_range(FieldBuffer::Working),
        odd.field_range(FieldBuffer::Edges),
        odd.field_range(FieldBuffer::Directions),
    ];
    let groups = [even.width.div_ceil(16), even.rows.div_ceil(16), 2];

    launch_groups(
        client,
        &EEDI2_FILTER_DIRECTIONS_BOTH_KERNEL,
        &[],
        &push,
        &bindings,
        groups,
    )
}

pub(super) fn expand_directions_both(
    client: &GpuClient,
    even: &FieldPass<'_>,
    odd: &FieldPass<'_>,
    settings: &Eedi2Settings,
) -> Result<(), GpuError> {
    let push = DirectionMapPush {
        width: even.width,
        rows: even.rows,
        peak: settings.peak,
        neutral: settings.neutral,
        unit: settings.unit,
        reduce_quarter: settings.reduce_quarter,
    };
    let bindings = [
        even.field_range(FieldBuffer::Directions),
        even.field_range(FieldBuffer::Edges),
        even.field_range(FieldBuffer::Working),
        odd.field_range(FieldBuffer::Directions),
        odd.field_range(FieldBuffer::Edges),
        odd.field_range(FieldBuffer::Working),
    ];
    let groups = [even.width.div_ceil(16), even.rows.div_ceil(16), 2];

    launch_groups(
        client,
        &EEDI2_EXPAND_DIRECTIONS_BOTH_KERNEL,
        &[],
        &push,
        &bindings,
        groups,
    )
}

pub(super) fn clean_directions_both(
    client: &GpuClient,
    even: &FieldPass<'_>,
    odd: &FieldPass<'_>,
    settings: &Eedi2Settings,
) -> Result<(), GpuError> {
    let push = CleanDirectionsPush {
        width: even.width,
        rows: even.rows,
        peak: settings.peak,
        neutral: settings.neutral,
        twelve: settings.twelve,
        reduce: settings.reduce,
    };
    let bindings = [
        even.field_range(FieldBuffer::Working),
        even.field_range(FieldBuffer::Edges),
        even.field_range(FieldBuffer::Directions),
        odd.field_range(FieldBuffer::Working),
        odd.field_range(FieldBuffer::Edges),
        odd.field_range(FieldBuffer::Directions),
    ];
    let groups = [even.width.div_ceil(16), even.rows.div_ceil(16), 2];

    launch_groups(
        client,
        &EEDI2_CLEAN_DIRECTIONS_BOTH_KERNEL,
        &[],
        &push,
        &bindings,
        groups,
    )
}

pub(super) fn gap_directions_both(
    client: &GpuClient,
    even: &FieldPass<'_>,
    odd: &FieldPass<'_>,
    settings: &Eedi2Settings,
) -> Result<(), GpuError> {
    let gap_rows = even.rows - 1;
    let push = DirectionMapPush {
        width: even.width,
        rows: gap_rows,
        peak: settings.peak,
        neutral: settings.neutral,
        unit: settings.unit,
        reduce_quarter: settings.reduce_quarter,
    };
    let bindings = [
        even.field_range(FieldBuffer::Directions),
        even.field_range(FieldBuffer::Edges),
        even.gap_range(GapBuffer::Working),
        odd.field_range(FieldBuffer::Directions),
        odd.field_range(FieldBuffer::Edges),
        odd.gap_range(GapBuffer::Working),
    ];
    let groups = [even.width.div_ceil(16), gap_rows.div_ceil(16), 2];

    launch_groups(
        client,
        &EEDI2_GAP_DIRECTIONS_BOTH_KERNEL,
        &[],
        &push,
        &bindings,
        groups,
    )
}

pub(super) fn filter_gaps_both(
    client: &GpuClient,
    even: &FieldPass<'_>,
    odd: &FieldPass<'_>,
    settings: &Eedi2Settings,
    source: GapBuffer,
    destination: GapBuffer,
) -> Result<(), GpuError> {
    assert_ne!(source, destination, "filter2x cannot filter a gap map in place");

    let gap_rows = even.rows - 1;
    let push = DirectionMapPush {
        width: even.width,
        rows: gap_rows,
        peak: settings.peak,
        neutral: settings.neutral,
        unit: settings.unit,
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
        &EEDI2_FILTER_GAPS_BOTH_KERNEL,
        &[],
        &push,
        &bindings,
        groups,
    )
}

pub(super) fn expand_gaps_both(
    client: &GpuClient,
    even: &FieldPass<'_>,
    odd: &FieldPass<'_>,
    settings: &Eedi2Settings,
    source: GapBuffer,
    destination: GapBuffer,
) -> Result<(), GpuError> {
    assert_ne!(source, destination, "expand2x cannot expand a gap map in place");

    let gap_rows = even.rows - 1;
    let push = DirectionMapPush {
        width: even.width,
        rows: gap_rows,
        peak: settings.peak,
        neutral: settings.neutral,
        unit: settings.unit,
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
        &EEDI2_EXPAND_GAPS_BOTH_KERNEL,
        &[],
        &push,
        &bindings,
        groups,
    )
}
