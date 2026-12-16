use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use crate::DevicePlane;
use crate::dispatch::launch_2d;
use crate::shaders::core_ops;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PadPush {
    input_width: u32,
    input_height: u32,
    output_width: u32,
    output_height: u32,
    amount: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct CropPush {
    input_width: u32,
    output_width: u32,
    output_height: u32,
    amount: u32,
}

/// Grows `input` by `amount` on every side, each new sample repeating the nearest edge sample.
pub fn pad(
    client: &GpuClient,
    input: DevicePlane<'_>,
    output: DevicePlane<'_>,
    amount: u32,
) -> Result<(), GpuError> {
    let input_width = input.width();
    let input_height = input.height();
    let output_width = output.width();
    let output_height = output.height();

    debug_assert!(output_width == input_width + 2 * amount);
    debug_assert!(output_height == input_height + 2 * amount);

    let push = PadPush {
        input_width,
        input_height,
        output_width,
        output_height,
        amount,
    };
    let bindings = [input.range(), output.range()];

    launch_2d(
        client,
        &core_ops::PAD,
        &[],
        &push,
        &bindings,
        output_width,
        output_height,
    )
}

/// Removes `amount` from every side of `input`.
pub fn crop(
    client: &GpuClient,
    input: DevicePlane<'_>,
    output: DevicePlane<'_>,
    amount: u32,
) -> Result<(), GpuError> {
    let input_width = input.width();
    let input_height = input.height();
    let output_width = output.width();
    let output_height = output.height();

    debug_assert!(input_width == output_width + 2 * amount);
    debug_assert!(input_height == output_height + 2 * amount);

    let push = CropPush {
        input_width,
        output_width,
        output_height,
        amount,
    };
    let bindings = [input.range(), output.range()];

    launch_2d(
        client,
        &core_ops::CROP,
        &[],
        &push,
        &bindings,
        output_width,
        output_height,
    )
}
