use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::{Eedi2Settings, FieldBuffer, FieldPass, GapBuffer};
use crate::DevicePlane;
use crate::dispatch::{launch_2d, launch_groups, row_stride_1d};
use crate::shaders::aa::{
    EEDI2_ASSEMBLE_BOTH_KERNEL,
    EEDI2_ASSEMBLE_KERNEL,
    EEDI2_LATTICE_CANDIDATES_BOTH_KERNEL,
    EEDI2_LATTICE_CANDIDATES_KERNEL,
    EEDI2_LATTICE_RESOLVE_BOTH_KERNEL,
    EEDI2_LATTICE_RESOLVE_KERNEL,
};

const LATTICE_TILE_W: u32 = 128;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct LatticeCandidatesPush {
    width: u32,
    rows: u32,
    offset: u32,
    peak: f32,
    neutral: f32,
    unit: f32,
    reduce: f32,
    reduce_quarter: f32,
    three: f32,
    nine: f32,
    nt4: f32,
    nt7: f32,
    nt8: f32,
    dt: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct LatticeResolvePush {
    width: u32,
    gap_rows: u32,
    offset: u32,
    peak: f32,
    neutral: f32,
    unit: f32,
    reduce_quarter: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Eedi2AssemblePush {
    samples: u32,
    row_stride: u32,
    width: u32,
    height: u32,
    offset: u32,
    pp: u32,
    peak: f32,
    neutral: f32,
    unit: f32,
    reduce_quarter: f32,
}

pub(super) fn lattice_candidates(
    client: &GpuClient,
    pass: &FieldPass<'_>,
    settings: &Eedi2Settings,
) -> Result<(), GpuError> {
    let gap_rows = pass.rows - 1;
    let push = LatticeCandidatesPush {
        width: pass.width,
        rows: gap_rows,
        offset: pass.offset,
        peak: settings.peak,
        neutral: settings.neutral,
        unit: settings.unit,
        reduce: settings.reduce,
        reduce_quarter: settings.reduce_quarter,
        three: settings.three,
        nine: settings.nine,
        nt4: settings.nt4,
        nt7: settings.nt7,
        nt8: settings.nt8,
        dt: settings.dt,
    };
    let bindings = [
        pass.input.range(),
        pass.field_range(FieldBuffer::Directions),
        pass.gap_range(GapBuffer::Working),
        pass.gap_range(GapBuffer::Candidates),
        pass.gap_range(GapBuffer::Spare),
    ];

    let groups = [pass.width.div_ceil(LATTICE_TILE_W), gap_rows, 1];

    launch_groups(
        client,
        &EEDI2_LATTICE_CANDIDATES_KERNEL,
        &[],
        &push,
        &bindings,
        groups,
    )
}

pub(super) fn lattice_candidates_both(
    client: &GpuClient,
    even: &FieldPass<'_>,
    odd: &FieldPass<'_>,
    settings: &Eedi2Settings,
) -> Result<(), GpuError> {
    let gap_rows = even.rows - 1;
    let push = LatticeCandidatesPush {
        width: even.width,
        rows: gap_rows,
        offset: 0,
        peak: settings.peak,
        neutral: settings.neutral,
        unit: settings.unit,
        reduce: settings.reduce,
        reduce_quarter: settings.reduce_quarter,
        three: settings.three,
        nine: settings.nine,
        nt4: settings.nt4,
        nt7: settings.nt7,
        nt8: settings.nt8,
        dt: settings.dt,
    };
    let bindings = [
        even.input.range(),
        even.field_range(FieldBuffer::Directions),
        even.gap_range(GapBuffer::Working),
        even.gap_range(GapBuffer::Candidates),
        even.gap_range(GapBuffer::Spare),
        odd.field_range(FieldBuffer::Directions),
        odd.gap_range(GapBuffer::Working),
        odd.gap_range(GapBuffer::Candidates),
        odd.gap_range(GapBuffer::Spare),
    ];
    let groups = [even.width.div_ceil(LATTICE_TILE_W), gap_rows, 2];

    launch_groups(
        client,
        &EEDI2_LATTICE_CANDIDATES_BOTH_KERNEL,
        &[],
        &push,
        &bindings,
        groups,
    )
}

pub(super) fn lattice_resolve(
    client: &GpuClient,
    pass: &FieldPass<'_>,
    settings: &Eedi2Settings,
) -> Result<(), GpuError> {
    let gap_rows = pass.rows - 1;
    let push = LatticeResolvePush {
        width: pass.width,
        gap_rows,
        offset: pass.offset,
        peak: settings.peak,
        neutral: settings.neutral,
        unit: settings.unit,
        reduce_quarter: settings.reduce_quarter,
    };
    let bindings = [
        pass.input.range(),
        pass.gap_range(GapBuffer::Working),
        pass.gap_range(GapBuffer::Candidates),
        pass.gap_range(GapBuffer::Spare),
        pass.gap_range(GapBuffer::Directions),
        pass.gap_range(GapBuffer::Rebuilt),
    ];

    launch_2d(
        client,
        &EEDI2_LATTICE_RESOLVE_KERNEL,
        &[],
        &push,
        &bindings,
        pass.width,
        gap_rows,
    )
}

pub(super) fn assemble(
    client: &GpuClient,
    pass: &FieldPass<'_>,
    output: DevicePlane<'_>,
    settings: &Eedi2Settings,
) -> Result<(), GpuError> {
    let samples = pass.input.samples();
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, EEDI2_ASSEMBLE_KERNEL.workgroup[0], max_workgroups);
    let height = 2 * pass.rows;
    let push = Eedi2AssemblePush {
        samples: samples as u32,
        row_stride,
        width: pass.width,
        height,
        offset: pass.offset,
        pp: settings.pp,
        peak: settings.peak,
        neutral: settings.neutral,
        unit: settings.unit,
        reduce_quarter: settings.reduce_quarter,
    };
    let bindings = [
        pass.input.range(),
        pass.gap_range(GapBuffer::Directions),
        pass.gap_range(GapBuffer::Working),
        pass.gap_range(GapBuffer::Rebuilt),
        output.range(),
    ];

    launch_groups(client, &EEDI2_ASSEMBLE_KERNEL, &[], &push, &bindings, groups)
}

pub(super) fn lattice_resolve_both(
    client: &GpuClient,
    even: &FieldPass<'_>,
    odd: &FieldPass<'_>,
    settings: &Eedi2Settings,
) -> Result<(), GpuError> {
    let gap_rows = even.rows - 1;
    let push = LatticeResolvePush {
        width: even.width,
        gap_rows,
        offset: 0,
        peak: settings.peak,
        neutral: settings.neutral,
        unit: settings.unit,
        reduce_quarter: settings.reduce_quarter,
    };
    let bindings = [
        even.input.range(),
        even.gap_range(GapBuffer::Working),
        even.gap_range(GapBuffer::Candidates),
        even.gap_range(GapBuffer::Spare),
        even.gap_range(GapBuffer::Directions),
        even.gap_range(GapBuffer::Rebuilt),
        odd.gap_range(GapBuffer::Working),
        odd.gap_range(GapBuffer::Candidates),
        odd.gap_range(GapBuffer::Spare),
        odd.gap_range(GapBuffer::Directions),
        odd.gap_range(GapBuffer::Rebuilt),
    ];
    let groups = [even.width.div_ceil(16), gap_rows.div_ceil(16), 2];

    launch_groups(
        client,
        &EEDI2_LATTICE_RESOLVE_BOTH_KERNEL,
        &[],
        &push,
        &bindings,
        groups,
    )
}

pub(super) fn assemble_both(
    client: &GpuClient,
    even: &FieldPass<'_>,
    odd: &FieldPass<'_>,
    even_output: DevicePlane<'_>,
    odd_output: DevicePlane<'_>,
    settings: &Eedi2Settings,
) -> Result<(), GpuError> {
    let samples = even.input.samples();
    let max_workgroups = client.properties().max_workgroups;
    let (mut groups, row_stride) =
        row_stride_1d(samples, EEDI2_ASSEMBLE_BOTH_KERNEL.workgroup[0], max_workgroups);
    groups[2] = 2;
    let height = 2 * even.rows;
    let push = Eedi2AssemblePush {
        samples: samples as u32,
        row_stride,
        width: even.width,
        height,
        offset: 0,
        pp: settings.pp,
        peak: settings.peak,
        neutral: settings.neutral,
        unit: settings.unit,
        reduce_quarter: settings.reduce_quarter,
    };
    let bindings = [
        even.input.range(),
        even.gap_range(GapBuffer::Directions),
        even.gap_range(GapBuffer::Working),
        even.gap_range(GapBuffer::Rebuilt),
        even_output.range(),
        odd.gap_range(GapBuffer::Directions),
        odd.gap_range(GapBuffer::Working),
        odd.gap_range(GapBuffer::Rebuilt),
        odd_output.range(),
    ];

    launch_groups(client, &EEDI2_ASSEMBLE_BOTH_KERNEL, &[], &push, &bindings, groups)
}
