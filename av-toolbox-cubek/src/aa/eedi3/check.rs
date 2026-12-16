use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::{FieldPass, PERSISTENT_CAPACITY, same_optional_plane, same_plane};
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::shaders::aa::{
    EEDI3_ASSEMBLE_KERNEL,
    EEDI3_CHECK_PREP_BOTH_KERNEL,
    EEDI3_CHECK_PREP_KERNEL,
    EEDI3_CHECK_PREP_SPARSE_BOTH_KERNEL,
    EEDI3_CHECK_PREP_SPARSE_KERNEL,
    EEDI3_CHECK_ROW_KERNEL,
    EEDI3_COPY_KEPT_BOTH_KERNEL,
    EEDI3_COPY_KEPT_KERNEL,
    EEDI3_PERSISTENT_CHECK_KERNEL,
    EEDI3_PERSISTENT_CHECK_PREP_SPARSE_W256_KERNEL,
    EEDI3_PERSISTENT_CHECK_PREP_SPARSE_W512_KERNEL,
    EEDI3_PERSISTENT_CHECK_PREP_W256_KERNEL,
    EEDI3_PERSISTENT_CHECK_PREP_W512_KERNEL,
    EEDI3_PERSISTENT_CHECK_W512_KERNEL,
    EEDI3_PERSISTENT_CHECKS_KERNEL,
    EEDI3_PERSISTENT_CHECKS_PREP_SPARSE_W256_KERNEL,
    EEDI3_PERSISTENT_CHECKS_PREP_SPARSE_W512_KERNEL,
    EEDI3_PERSISTENT_CHECKS_PREP_W256_KERNEL,
    EEDI3_PERSISTENT_CHECKS_PREP_W512_KERNEL,
    EEDI3_PERSISTENT_CHECKS_W512_KERNEL,
};
#[cfg(feature = "vulkan")]
use crate::shaders::aa::{
    EEDI3_PERSISTENT_CHECK_PREP_SPARSE_W1024_KERNEL,
    EEDI3_PERSISTENT_CHECK_PREP_W1024_KERNEL,
    EEDI3_PERSISTENT_CHECK_W1024_KERNEL,
    EEDI3_PERSISTENT_CHECKS_PREP_SPARSE_W1024_KERNEL,
    EEDI3_PERSISTENT_CHECKS_PREP_W1024_KERNEL,
    EEDI3_PERSISTENT_CHECKS_W1024_KERNEL,
};

const COMPACT_PREP_MAX_PEAK: u32 = 1023;
const COMPACT_PREP_STRIDE_BYTES: usize = 16;
const SPARSE_PREP_MIN_SAMPLES: usize = 1_500_000;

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
struct CopyKeptPush {
    samples: u32,
    row_stride: u32,
    width: u32,
    offset: u32,
    other_offset: u32,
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
    first_rebuilt: u32,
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

fn copy_kept(client: &GpuClient, pass: &FieldPass<'_>) -> Result<(), GpuError> {
    let samples = pass.rebuilt_samples();
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, EEDI3_COPY_KEPT_KERNEL.workgroup[0], max_workgroups);
    let push = CopyKeptPush {
        samples: samples as u32,
        row_stride,
        width: pass.width,
        offset: pass.offset,
        other_offset: 0,
    };
    let bindings = [pass.input.range(), pass.output.range()];

    launch_groups(client, &EEDI3_COPY_KEPT_KERNEL, &[], &push, &bindings, groups)
}

fn copy_kept_both(client: &GpuClient, pass: &FieldPass<'_>, other: &FieldPass<'_>) -> Result<(), GpuError> {
    let samples = pass.rebuilt_samples();
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) =
        row_stride_1d(samples, EEDI3_COPY_KEPT_BOTH_KERNEL.workgroup[0], max_workgroups);
    let push = CopyKeptPush {
        samples: samples as u32,
        row_stride,
        width: pass.width,
        offset: pass.offset,
        other_offset: other.offset,
    };
    let bindings = [pass.input.range(), pass.output.range(), other.output.range()];

    launch_groups(
        client,
        &EEDI3_COPY_KEPT_BOTH_KERNEL,
        &[],
        &push,
        &bindings,
        groups,
    )
}

fn share_sources(pass: &FieldPass<'_>, other: &FieldPass<'_>) -> bool {
    let same_input = same_plane(pass.input, other.input);
    let same_sclip = same_optional_plane(pass.sclip, other.sclip);
    let same_shape = pass.width == other.width && pass.height == other.height && pass.rows == other.rows;

    same_input && same_sclip && same_shape && pass.settings == other.settings
}

fn supports_workgroup_width(client: &GpuClient, width: u32) -> bool {
    let properties = client.properties();
    properties.max_workgroup_invocations >= width && properties.max_workgroup_size[0] >= width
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
        first_rebuilt: pass.first_rebuilt,
        other_first_rebuilt: 0,
        peak: pass.settings.peak,
        vcheck: pass.settings.vcheck,
        reciprocal0: weights.reciprocal0,
        reciprocal1: weights.reciprocal1,
        reciprocal2: weights.reciprocal2,
        vthresh2: weights.vthresh2,
    };

    if pass.settings.peak <= COMPACT_PREP_MAX_PEAK {
        let prep_bytes = (pass.rebuilt_samples() * COMPACT_PREP_STRIDE_BYTES) as u64;
        let prep = client.alloc(prep_bytes)?;
        let prep_groups = [pass.width.div_ceil(16), pass.rows.div_ceil(16), 1];

        if pass.rebuilt_samples() > SPARSE_PREP_MIN_SAMPLES {
            let status_bytes = (pass.rebuilt_samples() * 4) as u64;
            let status = client.alloc(status_bytes)?;
            let prep_bindings = [
                pass.input.range(),
                pass.scratch.rebuilt.whole(),
                pass.scratch.directions.whole(),
                sclip.range(),
                pass.output.range(),
                status.whole(),
                prep.whole(),
            ];
            launch_groups(
                client,
                &EEDI3_CHECK_PREP_SPARSE_KERNEL,
                &[has_sclip],
                &push,
                &prep_bindings,
                prep_groups,
            )?;

            let kernel = {
                #[cfg(feature = "vulkan")]
                {
                    if supports_workgroup_width(client, 1024) {
                        &EEDI3_PERSISTENT_CHECK_PREP_SPARSE_W1024_KERNEL
                    } else if supports_workgroup_width(client, 512) {
                        &EEDI3_PERSISTENT_CHECK_PREP_SPARSE_W512_KERNEL
                    } else {
                        &EEDI3_PERSISTENT_CHECK_PREP_SPARSE_W256_KERNEL
                    }
                }

                #[cfg(not(feature = "vulkan"))]
                {
                    if supports_workgroup_width(client, 512) {
                        &EEDI3_PERSISTENT_CHECK_PREP_SPARSE_W512_KERNEL
                    } else {
                        &EEDI3_PERSISTENT_CHECK_PREP_SPARSE_W256_KERNEL
                    }
                }
            };
            let bindings = [status.whole(), prep.whole(), pass.output.range()];

            return launch_groups(client, kernel, &[], &push, &bindings, [1, 1, 1]);
        }

        let prep_bindings = [
            pass.input.range(),
            pass.scratch.rebuilt.whole(),
            pass.scratch.directions.whole(),
            sclip.range(),
            pass.output.range(),
            prep.whole(),
        ];
        launch_groups(
            client,
            &EEDI3_CHECK_PREP_KERNEL,
            &[has_sclip],
            &push,
            &prep_bindings,
            prep_groups,
        )?;

        let kernel = {
            #[cfg(feature = "vulkan")]
            {
                if supports_workgroup_width(client, 1024) {
                    &EEDI3_PERSISTENT_CHECK_PREP_W1024_KERNEL
                } else if supports_workgroup_width(client, 512) {
                    &EEDI3_PERSISTENT_CHECK_PREP_W512_KERNEL
                } else {
                    &EEDI3_PERSISTENT_CHECK_PREP_W256_KERNEL
                }
            }

            #[cfg(not(feature = "vulkan"))]
            {
                if supports_workgroup_width(client, 512) {
                    &EEDI3_PERSISTENT_CHECK_PREP_W512_KERNEL
                } else {
                    &EEDI3_PERSISTENT_CHECK_PREP_W256_KERNEL
                }
            }
        };
        let bindings = [prep.whole(), pass.output.range()];

        return launch_groups(client, kernel, &[], &push, &bindings, [1, 1, 1]);
    }

    copy_kept(client, pass)?;

    let bindings = [
        pass.input.range(),
        pass.scratch.rebuilt.whole(),
        pass.scratch.directions.whole(),
        sclip.range(),
        pass.output.range(),
    ];

    let kernel = {
        #[cfg(feature = "vulkan")]
        {
            if supports_workgroup_width(client, 1024) {
                &EEDI3_PERSISTENT_CHECK_W1024_KERNEL
            } else if supports_workgroup_width(client, 512) {
                &EEDI3_PERSISTENT_CHECK_W512_KERNEL
            } else {
                &EEDI3_PERSISTENT_CHECK_KERNEL
            }
        }

        #[cfg(not(feature = "vulkan"))]
        {
            if supports_workgroup_width(client, 512) {
                &EEDI3_PERSISTENT_CHECK_W512_KERNEL
            } else {
                &EEDI3_PERSISTENT_CHECK_KERNEL
            }
        }
    };

    launch_groups(client, kernel, &[has_sclip], &push, &bindings, [1, 1, 1])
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
        first_rebuilt: pass.first_rebuilt,
        other_first_rebuilt: other.first_rebuilt,
        peak: pass.settings.peak,
        vcheck: pass.settings.vcheck,
        reciprocal0: weights.reciprocal0,
        reciprocal1: weights.reciprocal1,
        reciprocal2: weights.reciprocal2,
        vthresh2: weights.vthresh2,
    };

    if pass.settings.peak <= COMPACT_PREP_MAX_PEAK {
        let prep_bytes = (pass.rebuilt_samples() * COMPACT_PREP_STRIDE_BYTES) as u64;
        let prep = client.alloc(prep_bytes)?;
        let other_prep = client.alloc(prep_bytes)?;
        let prep_groups = [pass.width.div_ceil(16), pass.rows.div_ceil(16), 2];

        if pass.rebuilt_samples() > SPARSE_PREP_MIN_SAMPLES {
            let status_bytes = (pass.rebuilt_samples() * 4) as u64;
            let status = client.alloc(status_bytes)?;
            let other_status = client.alloc(status_bytes)?;
            let prep_bindings = [
                pass.input.range(),
                sclip.range(),
                pass.scratch.rebuilt.whole(),
                pass.scratch.directions.whole(),
                pass.output.range(),
                status.whole(),
                prep.whole(),
                other.scratch.rebuilt.whole(),
                other.scratch.directions.whole(),
                other.output.range(),
                other_status.whole(),
                other_prep.whole(),
            ];
            launch_groups(
                client,
                &EEDI3_CHECK_PREP_SPARSE_BOTH_KERNEL,
                &[has_sclip],
                &push,
                &prep_bindings,
                prep_groups,
            )?;

            let kernel = {
                #[cfg(feature = "vulkan")]
                {
                    if supports_workgroup_width(client, 1024) {
                        &EEDI3_PERSISTENT_CHECKS_PREP_SPARSE_W1024_KERNEL
                    } else if supports_workgroup_width(client, 512) {
                        &EEDI3_PERSISTENT_CHECKS_PREP_SPARSE_W512_KERNEL
                    } else {
                        &EEDI3_PERSISTENT_CHECKS_PREP_SPARSE_W256_KERNEL
                    }
                }

                #[cfg(not(feature = "vulkan"))]
                {
                    if supports_workgroup_width(client, 512) {
                        &EEDI3_PERSISTENT_CHECKS_PREP_SPARSE_W512_KERNEL
                    } else {
                        &EEDI3_PERSISTENT_CHECKS_PREP_SPARSE_W256_KERNEL
                    }
                }
            };
            let bindings = [
                status.whole(),
                prep.whole(),
                pass.output.range(),
                other_status.whole(),
                other_prep.whole(),
                other.output.range(),
            ];

            return launch_groups(client, kernel, &[], &push, &bindings, [2, 1, 1]);
        }

        let prep_bindings = [
            pass.input.range(),
            sclip.range(),
            pass.scratch.rebuilt.whole(),
            pass.scratch.directions.whole(),
            pass.output.range(),
            prep.whole(),
            other.scratch.rebuilt.whole(),
            other.scratch.directions.whole(),
            other.output.range(),
            other_prep.whole(),
        ];
        launch_groups(
            client,
            &EEDI3_CHECK_PREP_BOTH_KERNEL,
            &[has_sclip],
            &push,
            &prep_bindings,
            prep_groups,
        )?;

        let kernel = {
            #[cfg(feature = "vulkan")]
            {
                if supports_workgroup_width(client, 1024) {
                    &EEDI3_PERSISTENT_CHECKS_PREP_W1024_KERNEL
                } else if supports_workgroup_width(client, 512) {
                    &EEDI3_PERSISTENT_CHECKS_PREP_W512_KERNEL
                } else {
                    &EEDI3_PERSISTENT_CHECKS_PREP_W256_KERNEL
                }
            }

            #[cfg(not(feature = "vulkan"))]
            {
                if supports_workgroup_width(client, 512) {
                    &EEDI3_PERSISTENT_CHECKS_PREP_W512_KERNEL
                } else {
                    &EEDI3_PERSISTENT_CHECKS_PREP_W256_KERNEL
                }
            }
        };
        let bindings = [
            prep.whole(),
            pass.output.range(),
            other_prep.whole(),
            other.output.range(),
        ];

        return launch_groups(client, kernel, &[], &push, &bindings, [2, 1, 1]);
    }

    copy_kept_both(client, pass, other)?;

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

    let kernel = {
        #[cfg(feature = "vulkan")]
        {
            if supports_workgroup_width(client, 1024) {
                &EEDI3_PERSISTENT_CHECKS_W1024_KERNEL
            } else if supports_workgroup_width(client, 512) {
                &EEDI3_PERSISTENT_CHECKS_W512_KERNEL
            } else {
                &EEDI3_PERSISTENT_CHECKS_KERNEL
            }
        }

        #[cfg(not(feature = "vulkan"))]
        {
            if supports_workgroup_width(client, 512) {
                &EEDI3_PERSISTENT_CHECKS_W512_KERNEL
            } else {
                &EEDI3_PERSISTENT_CHECKS_KERNEL
            }
        }
    };

    launch_groups(client, kernel, &[has_sclip], &push, &bindings, [2, 1, 1])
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
