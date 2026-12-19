use av_toolbox_gpu::{GpuBuffer, GpuClient, GpuError, KernelEntry, workgroups_1d};
use bytemuck::{Pod, Zeroable};

use super::weights::Nnedi3Weights;
use crate::DevicePlane;
use crate::dispatch::{launch_groups, launch_raw, row_stride_1d};
use crate::plane::{assert_holds, assert_plane};
use crate::shaders::aa::{
    NNEDI3_ASSEMBLE_KERNEL,
    NNEDI3_CLEAR_COUNTER_KERNEL,
    NNEDI3_MERGE_KERNEL,
    NNEDI3_PREDICT_8X4_KERNEL,
    NNEDI3_PREDICT_8X6_KERNEL,
    NNEDI3_PREDICT_16X4_KERNEL,
    NNEDI3_PREDICT_16X6_KERNEL,
    NNEDI3_PREDICT_32X4_KERNEL,
    NNEDI3_PREDICT_32X6_KERNEL,
    NNEDI3_PREDICT_48X6_KERNEL,
    NNEDI3_PRESCREEN_NEW_KERNEL,
    NNEDI3_PRESCREEN_NONE_KERNEL,
    NNEDI3_PRESCREEN_OLD_KERNEL,
};

/// Upper clamp bound applied to rebuilt samples in a single-parity NNEDI3 field pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Nnedi3Clamp {
    /// Clamps rebuilt samples to the format's peak code value (`(1 << bits) - 1`).
    Peak,
    /// Clamps rebuilt samples to the storage-type limit (`255` at 8 bits, `65535` at 9..=16 bits).
    StoreLimit,
}

/// Scratch buffers required to execute an NNEDI3 field or dual-parity pass.
pub struct Nnedi3Scratch<'a> {
    pub rebuilt: &'a GpuBuffer,
    pub queue: &'a GpuBuffer,
    pub counter: &'a GpuBuffer,
}

/// Byte sizes of the scratch buffers for [nnedi3_field] or [nnedi3_fields].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Nnedi3ScratchSizes {
    pub rebuilt: usize,
    pub queue: usize,
    pub counter: usize,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Nnedi3PrescreenPush {
    width: u32,
    height: u32,
    first_rebuilt: u32,
    row_step: u32,
    total_units: u32,
    row_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Nnedi3PredictPush {
    width: u32,
    height: u32,
    n_blocks: u32,
    group_stride: u32,
}

fn predict_kernel_for_nsize(nsize: u32) -> (&'static KernelEntry, u32) {
    match nsize {
        0 => (&NNEDI3_PREDICT_8X6_KERNEL, 128),
        1 => (&NNEDI3_PREDICT_16X6_KERNEL, 64),
        2 => (&NNEDI3_PREDICT_32X6_KERNEL, 64),
        3 => (&NNEDI3_PREDICT_48X6_KERNEL, 64),
        4 => (&NNEDI3_PREDICT_8X4_KERNEL, 128),
        5 => (&NNEDI3_PREDICT_16X4_KERNEL, 128),
        6 => (&NNEDI3_PREDICT_32X4_KERNEL, 64),
        _ => panic!("NNEDI3's nsize must be between 0 and 6, not {nsize}"),
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Nnedi3AssemblePush {
    samples: u32,
    row_stride: u32,
    width: u32,
    offset: u32,
    clamp_limit: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Nnedi3MergePush {
    samples: u32,
    row_stride: u32,
    store_limit: f32,
    peak: f32,
}

/// Computes the scratch buffer sizes needed for an NNEDI3 pass on a `width` by `height` plane.
pub fn nnedi3_scratch(width: u32, height: u32, both_parities: bool) -> Nnedi3ScratchSizes {
    let samples = (width as usize) * (height as usize);
    let max_items = if both_parities {
        samples
    } else {
        (width as usize) * ((height / 2) as usize)
    };

    Nnedi3ScratchSizes {
        rebuilt: samples.max(1) * size_of::<f32>(),
        queue: max_items.max(1) * size_of::<u32>(),
        counter: size_of::<u32>(),
    }
}

fn check_planes_and_scratch(
    input: &DevicePlane<'_>,
    output: &DevicePlane<'_>,
    scratch: &Nnedi3Scratch<'_>,
    both_parities: bool,
) -> (u32, u32) {
    let width = input.width();
    let height = input.height();

    assert!(width >= 1, "NNEDI3 requires width >= 1, not {width}");
    assert!(
        height >= 2 && height.is_multiple_of(2),
        "NNEDI3 requires an even height >= 2, not {height}"
    );
    assert!(
        input.samples() <= u32::MAX as usize,
        "NNEDI3 plane sample count {} exceeds u32::MAX",
        input.samples()
    );

    assert_plane(input, width, height, "input");
    assert_plane(output, width, height, "output");

    let sizes = nnedi3_scratch(width, height, both_parities);
    assert_holds(scratch.rebuilt.whole(), sizes.rebuilt, "rebuilt scratch");
    assert_holds(scratch.queue.whole(), sizes.queue, "queue scratch");
    assert_holds(scratch.counter.whole(), sizes.counter, "counter scratch");

    (width, height)
}

fn run_prescreen_and_predict(
    client: &GpuClient,
    input: DevicePlane<'_>,
    scratch: &Nnedi3Scratch<'_>,
    weights: &Nnedi3Weights,
    first_rebuilt: u32,
    row_step: u32,
) -> Result<(), GpuError> {
    let width = input.width();
    let height = input.height();
    let rebuilt_rows = if row_step == 1 { height } else { height / 2 };
    let max_items = (width as usize) * (rebuilt_rows as usize);
    let max_workgroups = client.properties().max_workgroups;
    let pscrn = weights.arguments().pscrn;

    if pscrn == 0 {
        let workgroup_x = NNEDI3_PRESCREEN_NONE_KERNEL.workgroup[0];
        let (groups, row_stride) = row_stride_1d(max_items, workgroup_x, max_workgroups);
        let push = Nnedi3PrescreenPush {
            width,
            height,
            first_rebuilt,
            row_step,
            total_units: max_items as u32,
            row_stride,
        };
        let bindings = [scratch.queue.whole(), scratch.counter.whole()];
        launch_groups(
            client,
            &NNEDI3_PRESCREEN_NONE_KERNEL,
            &[],
            &push,
            &bindings,
            groups,
        )?;
    } else {
        let counter_bindings = [scratch.counter.whole()];
        launch_raw(
            client,
            &NNEDI3_CLEAR_COUNTER_KERNEL,
            &[],
            &[],
            &counter_bindings,
            [1, 1, 1],
        )?;

        let prescreener = weights
            .prescreener()
            .expect("prescreener buffer must be uploaded when pscrn != 0");
        let bindings = [
            input.range(),
            prescreener.whole(),
            scratch.rebuilt.whole(),
            scratch.queue.whole(),
            scratch.counter.whole(),
        ];

        if pscrn == 1 {
            let workgroup_x = NNEDI3_PRESCREEN_OLD_KERNEL.workgroup[0];
            let (groups, row_stride) = row_stride_1d(max_items, workgroup_x, max_workgroups);
            let push = Nnedi3PrescreenPush {
                width,
                height,
                first_rebuilt,
                row_step,
                total_units: max_items as u32,
                row_stride,
            };
            launch_groups(
                client,
                &NNEDI3_PRESCREEN_OLD_KERNEL,
                &[],
                &push,
                &bindings,
                groups,
            )?;
        } else {
            let groups_per_row = width.div_ceil(4) as usize;
            let total_units = (rebuilt_rows as usize) * groups_per_row;
            let workgroup_x = NNEDI3_PRESCREEN_NEW_KERNEL.workgroup[0];
            let (groups, row_stride) = row_stride_1d(total_units, workgroup_x, max_workgroups);
            let push = Nnedi3PrescreenPush {
                width,
                height,
                first_rebuilt,
                row_step,
                total_units: total_units as u32,
                row_stride,
            };
            launch_groups(
                client,
                &NNEDI3_PRESCREEN_NEW_KERNEL,
                &[],
                &push,
                &bindings,
                groups,
            )?;
        }
    }

    let (predict_kernel, pixels_per_wg) = predict_kernel_for_nsize(weights.arguments().nsize);
    let predict_groups = workgroups_1d(max_items, pixels_per_wg, max_workgroups);
    assert_eq!(
        predict_groups[2], 1,
        "nnedi3 predict kernel requires a 2D workgroup dispatch"
    );

    let predict_push = Nnedi3PredictPush {
        width,
        height,
        n_blocks: weights.neurons() / 4,
        group_stride: predict_groups[0],
    };
    let predict_spec = [weights.arguments().qual];
    let predict_bindings = [
        input.range(),
        weights.filters().whole(),
        weights.biases().whole(),
        scratch.queue.whole(),
        scratch.counter.whole(),
        scratch.rebuilt.whole(),
    ];

    launch_groups(
        client,
        predict_kernel,
        &predict_spec,
        &predict_push,
        &predict_bindings,
        predict_groups,
    )
}

/// Runs one single-parity NNEDI3 field pass, keeping rows with `row % 2 == offset`.
///
/// The unrounded rebuilt samples remain in `scratch.rebuilt` after return.
pub fn nnedi3_field(
    client: &GpuClient,
    input: DevicePlane<'_>,
    output: DevicePlane<'_>,
    scratch: Nnedi3Scratch<'_>,
    offset: u32,
    weights: &Nnedi3Weights,
    clamp: Nnedi3Clamp,
) -> Result<(), GpuError> {
    assert!(offset <= 1, "NNEDI3 field offset must be 0 or 1, not {offset}");

    let (width, _) = check_planes_and_scratch(&input, &output, &scratch, false);
    run_prescreen_and_predict(client, input, &scratch, weights, 1 - offset, 2)?;

    let samples = input.samples();
    let max_workgroups = client.properties().max_workgroups;
    let workgroup_x = NNEDI3_ASSEMBLE_KERNEL.workgroup[0];
    let (groups, row_stride) = row_stride_1d(samples, workgroup_x, max_workgroups);
    let clamp_limit = match clamp {
        Nnedi3Clamp::Peak => weights.peak(),
        Nnedi3Clamp::StoreLimit => weights.store_limit(),
    };
    let push = Nnedi3AssemblePush {
        samples: samples as u32,
        row_stride,
        width,
        offset,
        clamp_limit,
    };
    let bindings = [input.range(), scratch.rebuilt.whole(), output.range()];

    launch_groups(client, &NNEDI3_ASSEMBLE_KERNEL, &[], &push, &bindings, groups)
}

/// Runs both NNEDI3 parities in one pass and merges kept and rebuilt rows with `0..=peak` clamping.
pub fn nnedi3_fields(
    client: &GpuClient,
    input: DevicePlane<'_>,
    output: DevicePlane<'_>,
    scratch: Nnedi3Scratch<'_>,
    weights: &Nnedi3Weights,
) -> Result<(), GpuError> {
    check_planes_and_scratch(&input, &output, &scratch, true);
    run_prescreen_and_predict(client, input, &scratch, weights, 0, 1)?;

    let samples = input.samples();
    let max_workgroups = client.properties().max_workgroups;
    let workgroup_x = NNEDI3_MERGE_KERNEL.workgroup[0];
    let (groups, row_stride) = row_stride_1d(samples, workgroup_x, max_workgroups);
    let push = Nnedi3MergePush {
        samples: samples as u32,
        row_stride,
        store_limit: weights.store_limit(),
        peak: weights.peak(),
    };
    let bindings = [input.range(), scratch.rebuilt.whole(), output.range()];

    launch_groups(client, &NNEDI3_MERGE_KERNEL, &[], &push, &bindings, groups)
}
