use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::{Eedi2Settings, FieldBuffer, FieldPass, GapBuffer};
use crate::DevicePlane;
use crate::aa::row_groups;
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::shaders::aa::{
    EEDI2_ASSEMBLE_KERNEL,
    EEDI2_LATTICE_CANDIDATES_KERNEL,
    EEDI2_LATTICE_RESOLVE_KERNEL,
};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct LatticeCandidatesPush {
    samples: u32,
    row_stride: u32,
    width: u32,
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
    gap_rows: u32,
    row_stride: u32,
    width: u32,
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
    let samples = pass.gap_samples();
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(
        samples,
        EEDI2_LATTICE_CANDIDATES_KERNEL.workgroup[0],
        max_workgroups,
    );
    let push = LatticeCandidatesPush {
        samples: samples as u32,
        row_stride,
        width: pass.width,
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

    launch_groups(
        client,
        &EEDI2_LATTICE_CANDIDATES_KERNEL,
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
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_groups(gap_rows, max_workgroups);
    let push = LatticeResolvePush {
        gap_rows,
        row_stride,
        width: pass.width,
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

    launch_groups(
        client,
        &EEDI2_LATTICE_RESOLVE_KERNEL,
        &[],
        &push,
        &bindings,
        groups,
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
