use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::transpose::{tile_groups, transpose};
use crate::DevicePlane;
use crate::dispatch::{launch_groups, row_stride_1d};
use crate::plane::assert_plane;
use crate::shaders::aa::{
    BINARIZE_PREWITT_KERNEL,
    DOUBLE_MCLIP_KERNEL,
    DOUBLE_MCLIP_TURNED_KERNEL,
    PSCALE_BLEND_KERNEL,
    SCATTER_EVEN_ROWS_KERNEL,
};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct BinarizePrewittPush {
    samples: u32,
    row_stride: u32,
    width: u32,
    height: u32,
    threshold: u32,
    peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct DoubleMclipPush {
    samples: u32,
    row_stride: u32,
    width: u32,
    height: u32,
    mask_peak: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PscaleBlendPush {
    samples: u32,
    row_stride: u32,
    keep: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ScatterEvenRowsPush {
    samples: u32,
    row_stride: u32,
    width: u32,
}

/// The squared threshold [binarize_prewitt](crate::aa::binarize_prewitt) compares against at `bits` per
/// sample.
///
/// `mask_thr` is on the 8-bit scale and scales by `2^(bits - 8)`.
pub fn prewitt_threshold(mask_thr: u32, bits: u32) -> u32 {
    let scaled = mask_thr << (bits - 8);

    scaled * scaled
}

/// Writes `peak` where the Prewitt gradients of `input` satisfy `gx^2 + gy^2 >= threshold`, and 0
/// elsewhere.
///
/// `input` holds integer code values. The compare is exact in integers, and the window reflects at the
/// plane's edge as [edges](crate::edges::edges) does.
pub fn binarize_prewitt(
    client: &GpuClient,
    input: DevicePlane<'_>,
    output: DevicePlane<'_>,
    threshold: u32,
    peak: f32,
) -> Result<(), GpuError> {
    let width = input.width();
    let height = input.height();

    assert_plane(&input, width, height, "input");
    assert_plane(&output, width, height, "output");

    let samples = output.samples();
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, BINARIZE_PREWITT_KERNEL.workgroup[0], max_workgroups);
    let push = BinarizePrewittPush {
        samples: samples as u32,
        row_stride,
        width,
        height,
        threshold,
        peak,
    };
    let bindings = [input.range(), output.range()];

    launch_groups(client, &BINARIZE_PREWITT_KERNEL, &[], &push, &bindings, groups)
}

/// Doubles `mask` into the 8-bit clip EEDI3 searches within, holding 255 where a sample is set and 0
/// elsewhere.
///
/// Each doubled sample is the bilinear mix of its two nearest mask samples on each axis, weighted 3/4
/// and 1/4, repeating the edge sample past the plane's side. It is set when `510 * value > mask_peak`,
/// so a value of exactly half an 8-bit code is not set. `output` is twice the mask's size.
pub fn double_mclip(
    client: &GpuClient,
    mask: DevicePlane<'_>,
    output: DevicePlane<'_>,
    mask_peak: f32,
) -> Result<(), GpuError> {
    let width = mask.width();
    let height = mask.height();

    assert_plane(&mask, width, height, "mask");
    assert_plane(&output, 2 * width, 2 * height, "output");

    let samples = output.samples();
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, DOUBLE_MCLIP_KERNEL.workgroup[0], max_workgroups);
    let push = DoubleMclipPush {
        samples: samples as u32,
        row_stride,
        width,
        height,
        mask_peak,
    };
    let bindings = [mask.range(), output.range()];

    launch_groups(client, &DOUBLE_MCLIP_KERNEL, &[], &push, &bindings, groups)
}

/// The same as [double_mclip](crate::aa::double_mclip), also writing the clip transposed into `turned`.
///
/// `turned` is twice the mask's height wide and twice its width tall.
pub fn double_mclip_turned(
    client: &GpuClient,
    mask: DevicePlane<'_>,
    output: DevicePlane<'_>,
    turned: DevicePlane<'_>,
    mask_peak: f32,
) -> Result<(), GpuError> {
    let width = mask.width();
    let height = mask.height();

    assert_plane(&mask, width, height, "mask");
    assert_plane(&output, 2 * width, 2 * height, "output");
    assert_plane(&turned, 2 * height, 2 * width, "turned");

    let max_workgroups = client.properties().max_workgroups;
    let Some(groups) = tile_groups(2 * width, 2 * height, max_workgroups) else {
        double_mclip(client, mask, output, mask_peak)?;
        return transpose(client, output, turned);
    };

    let push = DoubleMclipPush {
        samples: output.samples() as u32,
        row_stride: 0,
        width,
        height,
        mask_peak,
    };
    let bindings = [mask.range(), output.range(), turned.range()];

    launch_groups(client, &DOUBLE_MCLIP_TURNED_KERNEL, &[], &push, &bindings, groups)
}

/// Writes `aa + keep * (luma - down)`, where `keep` is `1 - pscale`.
pub fn pscale_blend(
    client: &GpuClient,
    aa: DevicePlane<'_>,
    luma: DevicePlane<'_>,
    down: DevicePlane<'_>,
    output: DevicePlane<'_>,
    keep: f32,
) -> Result<(), GpuError> {
    let width = output.width();
    let height = output.height();

    assert_plane(&aa, width, height, "aa");
    assert_plane(&luma, width, height, "luma");
    assert_plane(&down, width, height, "down");
    assert_plane(&output, width, height, "output");

    let samples = output.samples();
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, PSCALE_BLEND_KERNEL.workgroup[0], max_workgroups);
    let push = PscaleBlendPush {
        samples: samples as u32,
        row_stride,
        keep,
    };
    let bindings = [aa.range(), luma.range(), down.range(), output.range()];

    launch_groups(client, &PSCALE_BLEND_KERNEL, &[], &push, &bindings, groups)
}

/// Scatters each row of `input` onto even rows of `output` and zeroes odd rows.
///
/// `output` is the same width as `input` and twice its height.
pub fn scatter_even_rows(
    client: &GpuClient,
    input: DevicePlane<'_>,
    output: DevicePlane<'_>,
) -> Result<(), GpuError> {
    let width = input.width();
    let height = input.height();
    let doubled_height = 2 * height;

    assert_plane(&input, width, height, "input");
    assert_plane(&output, width, doubled_height, "output");

    let samples = output.samples();
    assert!(
        samples <= u32::MAX as usize,
        "scattered plane {width}x{doubled_height} has too many samples to index",
    );

    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_stride_1d(samples, SCATTER_EVEN_ROWS_KERNEL.workgroup[0], max_workgroups);
    let push = ScatterEvenRowsPush {
        samples: samples as u32,
        row_stride,
        width,
    };
    let bindings = [input.range(), output.range()];

    launch_groups(client, &SCATTER_EVEN_ROWS_KERNEL, &[], &push, &bindings, groups)
}
