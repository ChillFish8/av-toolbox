use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::lines::both_pass_workgroups;
use super::{BlurPlanes, Gaussian, MAX_SHARED_BYTES, MAX_WORKGROUPS_PER_AXIS, Storage};
use crate::Edge;
use crate::dispatch::launch_groups;
use crate::shaders::blur as blur_shaders;

const LANES: u32 = 16;
const GROUPS: u32 = 16;
const RUN: u32 = 16;
const SEGMENT: u32 = GROUPS * RUN;
const SPAN: u32 = 224;
const CHUNK: u32 = SEGMENT + SPAN - 1;
const STRIDE: u32 = LANES + 1;

const _: () = assert!(SPAN.is_multiple_of(RUN));
const _: () = assert!(LANES == GROUPS);
const _: () = assert!(CHUNK * STRIDE * size_of::<f32>() as u32 <= MAX_SHARED_BYTES);

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct StagedPush {
    width: u32,
    height: u32,
    radius: u32,
}

/// The taps of a blur reaching `radius`, rounded up to a whole count of runs.
pub(super) fn padded_tap_count(radius: u32) -> u32 {
    let tap_count = 2 * radius + 1;

    tap_count.div_ceil(RUN) * RUN
}

fn pass_workgroups(line_length: u32, line_count: u32) -> Option<[u32; 3]> {
    let segments = line_length.div_ceil(SEGMENT);
    let blocks = line_count.div_ceil(LANES);
    if segments > MAX_WORKGROUPS_PER_AXIS || blocks > MAX_WORKGROUPS_PER_AXIS {
        return None;
    }

    Some([segments, blocks, 1])
}

/// The workgroups both passes over a `width` by `height` plane take.
///
/// It is `None` when either pass needs more workgroups along an axis than every device allows.
pub(super) fn staged_workgroups(width: u32, height: u32) -> Option<([u32; 3], [u32; 3])> {
    both_pass_workgroups(width, height, pass_workgroups)
}

/// Blurs `planes.input` across into `planes.scratch`, then down into `planes.output`.
///
/// Each pass stages its lines through shared memory, reading past the edge as `edge` says. It panics
/// when the plane needs more workgroups than [staged_workgroups](crate::blur::staged::staged_workgroups) allows.
pub(super) fn blur_staged(
    client: &GpuClient,
    gaussian: &Gaussian,
    planes: BlurPlanes<'_>,
    edge: Edge,
    storage: Storage,
) -> Result<(), GpuError> {
    let width = planes.output.width();
    let height = planes.output.height();
    let groups = staged_workgroups(width, height);
    let (row_groups, column_groups) = groups.expect("the plane should fit the staged blur's workgroup count");
    let push = StagedPush {
        width,
        height,
        radius: gaussian.radius(),
    };
    let clamp = edge.as_spec();
    let kernel = match storage {
        Storage::F32 => &blur_shaders::BLUR_STAGED_F32,
        Storage::F16 => &blur_shaders::BLUR_STAGED_F16,
    };
    let weights = gaussian.weights_range();

    let row_spec = [1, clamp];
    let row_bindings = [planes.input.range(), weights, planes.scratch.range()];
    launch_groups(client, kernel, &row_spec, &push, &row_bindings, row_groups)?;

    let column_spec = [0, clamp];
    let column_bindings = [planes.scratch.range(), weights, planes.output.range()];
    launch_groups(
        client,
        kernel,
        &column_spec,
        &push,
        &column_bindings,
        column_groups,
    )
}
