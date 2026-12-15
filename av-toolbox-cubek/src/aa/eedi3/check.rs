use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::{FieldPass, PERSISTENT_CAPACITY};
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::shaders::aa::{
    EEDI3_ASSEMBLE_KERNEL,
    EEDI3_CHECK_ROW_KERNEL,
    EEDI3_PERSISTENT_CHECK_KERNEL,
    EEDI3_PERSISTENT_CHECKS_KERNEL,
};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Eedi3AssemblePush {
    samples: u32,
    row_stride: u32,
    width: u32,
    offset: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct CheckRowPush {
    width: u32,
    row_stride: u32,
    height: u32,
    field_row: u32,
    first_rebuilt: u32,
    peak: u32,
    vcheck: u32,
    reciprocal0: f32,
    reciprocal1: f32,
    reciprocal2: f32,
    vthresh2: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PersistentCheckPush {
    width: u32,
    height: u32,
    rows: u32,
    offset: u32,
    first_rebuilt: u32,
    other_offset: u32,
    other_first_rebuilt: u32,
    peak: u32,
    vcheck: u32,
    reciprocal0: f32,
    reciprocal1: f32,
    reciprocal2: f32,
    vthresh2: f32,
}

pub(super) fn assemble(client: &GpuClient, pass: &FieldPass<'_>) -> Result<(), GpuError> {
    let samples = pass.output.samples();
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, EEDI3_ASSEMBLE_KERNEL.workgroup[0], max_workgroups);
    let push = Eedi3AssemblePush {
        samples: samples as u32,
        row_stride,
        width: pass.width,
        offset: pass.offset,
    };
    let bindings = [
        pass.input.range(),
        pass.scratch.rebuilt.whole(),
        pass.output.range(),
    ];

    launch_groups(client, &EEDI3_ASSEMBLE_KERNEL, &[], &push, &bindings, groups)
}

fn share_sources(pass: &FieldPass<'_>, other: &FieldPass<'_>) -> bool {
    let same_input = pass.input.range().buffer.id() == other.input.range().buffer.id();
    let pass_sclip = pass.sclip.map(|sclip| sclip.range().buffer.id());
    let other_sclip = other.sclip.map(|sclip| sclip.range().buffer.id());

    same_input && pass_sclip == other_sclip && pass.settings == other.settings
}

pub(super) fn persistent_check(
    client: &GpuClient,
    passes: &[FieldPass<'_>],
    capacity: u32,
) -> Result<(), GpuError> {
    let width = passes[0].width;
    let limit = capacity.min(PERSISTENT_CAPACITY);
    assert!(
        width <= limit,
        "the persistent check holds rows of up to {limit} samples, not {width}"
    );

    match passes {
        [pass] => persistent_check_one(client, pass),
        [pass, other] => persistent_check_two(client, pass, other),
        _ => panic!(
            "the persistent check runs one or two passes, not {}",
            passes.len()
        ),
    }
}

fn persistent_check_one(client: &GpuClient, pass: &FieldPass<'_>) -> Result<(), GpuError> {
    let weights = pass.settings.weights;
    let has_sclip = u32::from(pass.sclip.is_some());
    let sclip = pass.sclip.unwrap_or(pass.input);
    let push = PersistentCheckPush {
        width: pass.width,
        height: pass.height,
        rows: pass.rows,
        offset: pass.offset,
        first_rebuilt: pass.first_rebuilt,
        other_offset: 0,
        other_first_rebuilt: 0,
        peak: pass.settings.peak,
        vcheck: pass.settings.vcheck,
        reciprocal0: weights.reciprocal0,
        reciprocal1: weights.reciprocal1,
        reciprocal2: weights.reciprocal2,
        vthresh2: weights.vthresh2,
    };
    let bindings = [
        pass.input.range(),
        pass.scratch.rebuilt.whole(),
        pass.scratch.directions.whole(),
        sclip.range(),
        pass.output.range(),
    ];

    launch_groups(
        client,
        &EEDI3_PERSISTENT_CHECK_KERNEL,
        &[has_sclip],
        &push,
        &bindings,
        [1, 1, 1],
    )
}

fn persistent_check_two(
    client: &GpuClient,
    pass: &FieldPass<'_>,
    other: &FieldPass<'_>,
) -> Result<(), GpuError> {
    assert!(
        share_sources(pass, other),
        "the two passes of one persistent check read different sources"
    );

    let weights = pass.settings.weights;
    let has_sclip = u32::from(pass.sclip.is_some());
    let sclip = pass.sclip.unwrap_or(pass.input);
    let push = PersistentCheckPush {
        width: pass.width,
        height: pass.height,
        rows: pass.rows,
        offset: pass.offset,
        first_rebuilt: pass.first_rebuilt,
        other_offset: other.offset,
        other_first_rebuilt: other.first_rebuilt,
        peak: pass.settings.peak,
        vcheck: pass.settings.vcheck,
        reciprocal0: weights.reciprocal0,
        reciprocal1: weights.reciprocal1,
        reciprocal2: weights.reciprocal2,
        vthresh2: weights.vthresh2,
    };
    let bindings = [
        pass.input.range(),
        sclip.range(),
        pass.scratch.rebuilt.whole(),
        pass.scratch.directions.whole(),
        pass.output.range(),
        other.scratch.rebuilt.whole(),
        other.scratch.directions.whole(),
        other.output.range(),
    ];

    launch_groups(
        client,
        &EEDI3_PERSISTENT_CHECKS_KERNEL,
        &[has_sclip],
        &push,
        &bindings,
        [2, 1, 1],
    )
}

pub(super) fn reliability_check(client: &GpuClient, pass: &FieldPass<'_>) -> Result<(), GpuError> {
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(
        pass.width as usize,
        EEDI3_CHECK_ROW_KERNEL.workgroup[0],
        max_workgroups,
    );
    let weights = pass.settings.weights;
    let has_sclip = u32::from(pass.sclip.is_some());
    let sclip = pass.sclip.unwrap_or(pass.input);
    let bindings = [
        pass.input.range(),
        pass.scratch.rebuilt.whole(),
        pass.scratch.directions.whole(),
        sclip.range(),
        pass.output.range(),
    ];

    for field_row in 0..pass.rows {
        let row = 2 * field_row + pass.first_rebuilt;
        if row < 2 || row + 3 > pass.height {
            continue;
        }

        let push = CheckRowPush {
            width: pass.width,
            row_stride,
            height: pass.height,
            field_row,
            first_rebuilt: pass.first_rebuilt,
            peak: pass.settings.peak,
            vcheck: pass.settings.vcheck,
            reciprocal0: weights.reciprocal0,
            reciprocal1: weights.reciprocal1,
            reciprocal2: weights.reciprocal2,
            vthresh2: weights.vthresh2,
        };
        launch_groups(
            client,
            &EEDI3_CHECK_ROW_KERNEL,
            &[has_sclip],
            &push,
            &bindings,
            groups,
        )?;
    }

    Ok(())
}
