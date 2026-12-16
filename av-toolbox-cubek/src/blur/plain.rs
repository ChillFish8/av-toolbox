use av_toolbox_gpu::{BufferRange, GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::{BlurPlanes, FilterPlanes, Gaussian, Storage};
use crate::Edge;
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::shaders::blur as blur_shaders;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PlainPush {
    width: u32,
    height: u32,
    radius: u32,
    samples: u32,
    row_stride: u32,
}

/// Blurs rows then columns with one thread a sample, reading the taps straight from memory.
///
/// It reads past the edge as `edge` says.
pub(super) fn apply(
    client: &GpuClient,
    gaussian: &Gaussian,
    planes: BlurPlanes<'_>,
    edge: Edge,
    storage: Storage,
) -> Result<(), GpuError> {
    let samples = planes.output.samples();
    let width = planes.output.width();
    let height = planes.output.height();
    let radius = gaussian.radius();
    let spec = [edge.as_spec()];
    let max_workgroups = client.properties().max_workgroups;

    let row_kernel = match storage {
        Storage::F32 => &blur_shaders::BLUR_ROWS_F32,
        Storage::F16 => &blur_shaders::BLUR_ROWS_F16,
    };
    let (groups, row_stride) = row_stride_1d(samples, row_kernel.workgroup[0], max_workgroups);
    let push = PlainPush {
        width,
        height,
        radius,
        samples: samples as u32,
        row_stride,
    };
    let weights = gaussian.weights_range();
    let row_bindings = [planes.input.range(), weights, planes.scratch.range()];
    launch_groups(client, row_kernel, &spec, &push, &row_bindings, groups)?;

    let column_kernel = match storage {
        Storage::F32 => &blur_shaders::BLUR_COLUMNS_F32,
        Storage::F16 => &blur_shaders::BLUR_COLUMNS_F16,
    };
    let column_bindings = [planes.scratch.range(), weights, planes.output.range()];
    launch_groups(client, column_kernel, &spec, &push, &column_bindings, groups)
}

/// Blurs across then down in one dispatch, one thread a sample, reading past the edge as `edge` says.
///
/// Every read goes straight to memory, so it suits only short kernels.
pub(super) fn apply_in_one_pass(
    client: &GpuClient,
    weights: BufferRange<'_>,
    radius: u32,
    planes: FilterPlanes<'_>,
    edge: Edge,
    storage: Storage,
) -> Result<(), GpuError> {
    let samples = planes.output.samples();
    let width = planes.output.width();
    let height = planes.output.height();
    let spec = [edge.as_spec()];
    let max_workgroups = client.properties().max_workgroups;
    let kernel = match storage {
        Storage::F32 => &blur_shaders::BLUR_BOTH_AXES_F32,
        Storage::F16 => &blur_shaders::BLUR_BOTH_AXES_F16,
    };
    let (groups, row_stride) = row_stride_1d(samples, kernel.workgroup[0], max_workgroups);
    let push = PlainPush {
        width,
        height,
        radius,
        samples: samples as u32,
        row_stride,
    };
    let bindings = [planes.input.range(), weights, planes.output.range()];

    launch_groups(client, kernel, &spec, &push, &bindings, groups)
}
