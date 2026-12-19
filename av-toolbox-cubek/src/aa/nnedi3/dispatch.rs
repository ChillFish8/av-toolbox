use av_toolbox_gpu::{GpuBuffer, GpuClient, GpuError, KernelEntry, workgroups_1d};
use bytemuck::{Pod, Zeroable};

use super::weights::Nnedi3Weights;
use crate::DevicePlane;
use crate::dispatch::{launch_groups, launch_indirect};
use crate::plane::{are_distinct, assert_holds, assert_plane};
use crate::shaders::aa::{
    NNEDI3_PREDICT_8X4_KERNEL,
    NNEDI3_PREDICT_8X6_KERNEL,
    NNEDI3_PREDICT_16X4_KERNEL,
    NNEDI3_PREDICT_16X6_KERNEL,
    NNEDI3_PREDICT_32X4_KERNEL,
    NNEDI3_PREDICT_32X6_KERNEL,
    NNEDI3_PREDICT_48X6_KERNEL,
    NNEDI3_PREPARE_INDIRECT_KERNEL,
    NNEDI3_PRESCREEN_NEW_KERNEL,
    NNEDI3_PRESCREEN_OLD_KERNEL,
};

const OUTPUT_FIELD: u32 = 0;
const OUTPUT_MERGE: u32 = 1;
const OUTPUT_DH: u32 = 2;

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
    pixels_per_wg: u32,
    clamp_limit: f32,
    peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Nnedi3PrepareIndirectPush {
    pixels_per_wg: u32,
    group_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Nnedi3PredictPush {
    width: u32,
    height: u32,
    n_blocks: u32,
    group_stride: u32,
    first_rebuilt: u32,
    row_step: u32,
    total_items: u32,
    clamp_limit: f32,
    peak: f32,
}

#[derive(Copy, Clone)]
struct FusedOutput {
    mode: u32,
    clamp_limit: f32,
    peak: f32,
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

/// Computes the scratch buffer sizes needed for an NNEDI3 pass on a `width` by `height` plane.
pub fn nnedi3_scratch(width: u32, height: u32, both_parities: bool) -> Nnedi3ScratchSizes {
    let samples = (width as usize) * (height as usize);
    let max_items = if both_parities {
        samples
    } else {
        (width as usize) * ((height / 2) as usize)
    };
    let rebuilt = if both_parities {
        size_of::<f32>()
    } else {
        samples.max(1) * size_of::<f32>()
    };

    Nnedi3ScratchSizes {
        rebuilt,
        queue: max_items.max(1) * size_of::<u32>(),
        counter: 4 * size_of::<u32>(),
    }
}

/// Computes the scratch buffer sizes needed for [nnedi3_double_height] on a `width` by `height` plane.
pub fn nnedi3_double_height_scratch(width: u32, height: u32) -> Nnedi3ScratchSizes {
    let max_items = (width as usize) * (height as usize);

    Nnedi3ScratchSizes {
        rebuilt: size_of::<f32>(),
        queue: max_items.max(1) * size_of::<u32>(),
        counter: 4 * size_of::<u32>(),
    }
}

fn indirect_dispatch_plan(max_items: usize, pixels_per_wg: u32, max_workgroups: [u32; 3]) -> (bool, u32) {
    let max_groups = max_items.div_ceil(pixels_per_wg as usize);
    let max_2d = (max_workgroups[0] as u128) * (max_workgroups[1] as u128);
    assert!(
        (max_groups as u128) <= max_2d,
        "nnedi3 predict kernel requires a 2D workgroup dispatch"
    );

    let needs_prepare = max_groups > max_workgroups[0] as usize;
    (needs_prepare, max_workgroups[0])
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
    assert!(
        are_distinct(&[input.range(), output.range()]),
        "NNEDI3 input and output planes must be distinct"
    );

    let sizes = nnedi3_scratch(width, height, both_parities);
    assert_holds(scratch.rebuilt.whole(), sizes.rebuilt, "rebuilt scratch");
    assert_holds(scratch.queue.whole(), sizes.queue, "queue scratch");
    assert_holds(scratch.counter.whole(), sizes.counter, "counter scratch");

    (width, height)
}

#[expect(clippy::too_many_arguments)]
fn run_prescreen_and_predict(
    client: &GpuClient,
    input: DevicePlane<'_>,
    output: DevicePlane<'_>,
    scratch: &Nnedi3Scratch<'_>,
    weights: &Nnedi3Weights,
    first_rebuilt: u32,
    row_step: u32,
    fused: FusedOutput,
) -> Result<(), GpuError> {
    let width = input.width();
    let height = input.height();
    let rebuilt_rows = if row_step == 1 { height } else { height / 2 };
    let max_items = (width as usize) * (rebuilt_rows as usize);
    let max_workgroups = client.properties().max_workgroups;
    let pscrn = weights.arguments().pscrn;
    let (predict_kernel, pixels_per_wg) = predict_kernel_for_nsize(weights.arguments().nsize);

    if pscrn == 0 {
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
            first_rebuilt,
            row_step,
            total_items: max_items as u32,
            clamp_limit: fused.clamp_limit,
            peak: fused.peak,
        };
        let predict_spec = [weights.arguments().qual, 0, fused.mode];
        let dummy = client.dummy_buffer().whole();
        let predict_bindings = [
            input.range(),
            weights.filters().whole(),
            weights.biases().whole(),
            dummy,
            dummy,
            scratch.rebuilt.whole(),
            output.range(),
        ];

        return launch_groups(
            client,
            predict_kernel,
            &predict_spec,
            &predict_push,
            &predict_bindings,
            predict_groups,
        );
    }

    client.write_small(scratch.counter, &[0u32, 0u32, 1u32, 1u32])?;

    let (needs_prepare, group_stride) = indirect_dispatch_plan(max_items, pixels_per_wg, max_workgroups);
    let prescreen_pixels_per_wg = if needs_prepare { 0 } else { pixels_per_wg };
    let prescreener = weights
        .prescreener()
        .expect("prescreener buffer must be uploaded when pscrn != 0");
    let prescreen_spec = [fused.mode];
    let bindings = [
        input.range(),
        prescreener.whole(),
        scratch.rebuilt.whole(),
        scratch.queue.whole(),
        scratch.counter.whole(),
        output.range(),
    ];

    let (groups_y, groups_z) = if fused.mode == OUTPUT_DH {
        (height.div_ceil(4), 1)
    } else if row_step == 1 {
        ((height / 2).div_ceil(4), 2)
    } else {
        ((height / 2).div_ceil(4), 1)
    };
    let (prescreen_kernel, groups_x) = if pscrn == 1 {
        (&NNEDI3_PRESCREEN_OLD_KERNEL, width.div_ceil(64))
    } else {
        (&NNEDI3_PRESCREEN_NEW_KERNEL, width.div_ceil(128))
    };
    let prescreen_groups = [groups_x, groups_y, groups_z];
    assert!(
        prescreen_groups[0] <= max_workgroups[0]
            && prescreen_groups[1] <= max_workgroups[1]
            && prescreen_groups[2] <= max_workgroups[2],
        "nnedi3 prescreen workgroups {:?} exceed device limit {:?}",
        prescreen_groups,
        max_workgroups
    );

    let push = Nnedi3PrescreenPush {
        width,
        height,
        first_rebuilt,
        row_step,
        pixels_per_wg: prescreen_pixels_per_wg,
        clamp_limit: fused.clamp_limit,
        peak: fused.peak,
    };
    launch_groups(
        client,
        prescreen_kernel,
        &prescreen_spec,
        &push,
        &bindings,
        prescreen_groups,
    )?;

    if needs_prepare {
        let prepare_push = Nnedi3PrepareIndirectPush {
            pixels_per_wg,
            group_stride,
        };
        let counter_bindings = [scratch.counter.whole()];
        launch_groups(
            client,
            &NNEDI3_PREPARE_INDIRECT_KERNEL,
            &[],
            &prepare_push,
            &counter_bindings,
            [1, 1, 1],
        )?;
    }

    let predict_push = Nnedi3PredictPush {
        width,
        height,
        n_blocks: weights.neurons() / 4,
        group_stride,
        first_rebuilt,
        row_step,
        total_items: max_items as u32,
        clamp_limit: fused.clamp_limit,
        peak: fused.peak,
    };
    let predict_spec = [weights.arguments().qual, 1, fused.mode];
    let predict_bindings = [
        input.range(),
        weights.filters().whole(),
        weights.biases().whole(),
        scratch.queue.whole(),
        scratch.counter.whole(),
        scratch.rebuilt.whole(),
        output.range(),
    ];

    launch_indirect(
        client,
        predict_kernel,
        &predict_spec,
        &predict_push,
        &predict_bindings,
        scratch.counter,
        size_of::<u32>() as u64,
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

    check_planes_and_scratch(&input, &output, &scratch, false);
    let clamp_limit = match clamp {
        Nnedi3Clamp::Peak => weights.peak(),
        Nnedi3Clamp::StoreLimit => weights.store_limit(),
    };
    let fused = FusedOutput {
        mode: OUTPUT_FIELD,
        clamp_limit,
        peak: weights.peak(),
    };

    run_prescreen_and_predict(client, input, output, &scratch, weights, 1 - offset, 2, fused)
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
    let fused = FusedOutput {
        mode: OUTPUT_MERGE,
        clamp_limit: weights.store_limit(),
        peak: weights.peak(),
    };

    run_prescreen_and_predict(client, input, output, &scratch, weights, 0, 1, fused)
}

/// Doubles `input`'s height (`W x H -> W x 2H`) by copying kept rows to even indices and
/// rebuilding odd rows with NNEDI3, clamped to `0..=peak`.
pub fn nnedi3_double_height(
    client: &GpuClient,
    input: DevicePlane<'_>,
    output: DevicePlane<'_>,
    scratch: Nnedi3Scratch<'_>,
    weights: &Nnedi3Weights,
) -> Result<(), GpuError> {
    let width = input.width();
    let height = input.height();

    assert!(width >= 1, "NNEDI3 requires width >= 1, not {width}");
    assert!(
        height >= 1,
        "NNEDI3 double height requires height >= 1, not {height}"
    );
    let doubled_height = height
        .checked_mul(2)
        .expect("NNEDI3 doubled height exceeds u32::MAX");
    assert_plane(&input, width, height, "input");
    assert_plane(&output, width, doubled_height, "output");
    assert!(
        output.samples() <= u32::MAX as usize,
        "NNEDI3 doubled plane sample count {} exceeds u32::MAX",
        output.samples()
    );
    assert!(
        are_distinct(&[input.range(), output.range()]),
        "NNEDI3 input and output planes must be distinct"
    );

    let sizes = nnedi3_double_height_scratch(width, height);
    assert_holds(scratch.rebuilt.whole(), sizes.rebuilt, "rebuilt scratch");
    assert_holds(scratch.queue.whole(), sizes.queue, "queue scratch");
    assert_holds(scratch.counter.whole(), sizes.counter, "counter scratch");

    let fused = FusedOutput {
        mode: OUTPUT_DH,
        clamp_limit: weights.peak(),
        peak: weights.peak(),
    };

    run_prescreen_and_predict(client, input, output, &scratch, weights, 0, 1, fused)
}

#[cfg(test)]
mod tests {
    use super::{indirect_dispatch_plan, nnedi3_double_height_scratch, nnedi3_scratch};

    #[test]
    fn nnedi3_scratch_sizes_match_single_and_dual_parity_contracts() {
        let single = nnedi3_scratch(64, 32, false);
        assert_eq!(single.rebuilt, 64 * 32 * size_of::<f32>());
        assert_eq!(single.queue, 64 * 16 * size_of::<u32>());
        assert_eq!(single.counter, 4 * size_of::<u32>());

        let dual = nnedi3_scratch(64, 32, true);
        assert_eq!(dual.rebuilt, size_of::<f32>());
        assert_eq!(dual.queue, 64 * 32 * size_of::<u32>());
        assert_eq!(dual.counter, 4 * size_of::<u32>());

        let dh = nnedi3_double_height_scratch(45, 37);
        assert_eq!(dh.rebuilt, size_of::<f32>());
        assert_eq!(dh.queue, 45 * 37 * size_of::<u32>());
        assert_eq!(dh.counter, 4 * size_of::<u32>());
    }

    #[test]
    fn indirect_dispatch_plan_selects_1d_or_2d_fallback() {
        let (needs_1d, stride_1d) = indirect_dispatch_plan(128 * 65535, 128, [65535, 65535, 65535]);
        assert!(!needs_1d);
        assert_eq!(stride_1d, 65535);

        let (needs_2d, stride_2d) = indirect_dispatch_plan(128 * 65535 + 1, 128, [65535, 65535, 65535]);
        assert!(needs_2d);
        assert_eq!(stride_2d, 65535);
    }

    #[cfg(all(feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]
    #[test]
    fn prepare_indirect_kernel_computes_1d_and_2d_counts() {
        use av_toolbox_gpu::{Backend, test_device};

        use super::{NNEDI3_PREPARE_INDIRECT_KERNEL, Nnedi3PrepareIndirectPush, launch_groups};

        let backend = Backend::open_default(test_device()).expect("a backend should open");
        let client = backend.client();
        let counter = client
            .alloc(4 * size_of::<u32>() as u64)
            .expect("counter buffer should allocate");

        let cases = [
            (0u32, [0u32, 1, 1]),
            (1u32, [1u32, 1, 1]),
            (128u32, [1u32, 1, 1]),
            (129u32, [2u32, 1, 1]),
            (256u32, [2u32, 1, 1]),
            (257u32, [2u32, 2, 1]),
            (640u32, [2u32, 3, 1]),
        ];

        let push = Nnedi3PrepareIndirectPush {
            pixels_per_wg: 128,
            group_stride: 2,
        };
        let bindings = [counter.whole()];

        for (count, expected) in cases {
            client
                .write_small(&counter, &[count, 99u32, 99u32, 99u32])
                .expect("write_small should succeed");
            launch_groups(
                client,
                &NNEDI3_PREPARE_INDIRECT_KERNEL,
                &[],
                &push,
                &bindings,
                [1, 1, 1],
            )
            .expect("prepare_indirect kernel should launch");

            let words: Vec<u32> = client.read(&counter).expect("counter should read back");
            assert_eq!(
                &words[1..4],
                &expected,
                "prepare_indirect mismatch for count={count}"
            );
        }
    }
}
