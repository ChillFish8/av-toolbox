use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use crate::DevicePlane;
use crate::dispatch::launch_2d;
use crate::shaders::blur as blur_shaders;

/// The number of sample offsets `sigma_s` calls for, and the gap between them, following vszip's
/// truncated bilateral.
fn sampling(sigma_s: f32) -> (u32, u32) {
    let scaled = 2.0 * sigma_s + 0.5;
    let truncated = scaled.trunc() as i64;
    let reach = i64::max(truncated, 1);
    let step: i64 = if reach < 4 {
        1
    } else if reach < 8 {
        2
    } else {
        3
    };

    let mut count: i64 = 1;
    let mut radius: i64 = 1;
    while reach * 2 > radius * 3 {
        count += 1;
        radius = 1 + (count - 1) * step;
    }

    if radius >= reach && count > 2 {
        count -= 1;
    }

    (count as u32, step as u32)
}

/// The sample offsets vszip's truncated bilateral reads for `sigma_s`, from 1 outward.
pub fn positions(sigma_s: f32) -> Vec<u32> {
    let (count, step) = sampling(sigma_s);

    (0..count).map(|index| 1 + index * step).collect()
}

/// The difference past which the range weight stops falling, from `sigma_r` and `peak`.
fn range_cutoff(sigma_r: f32, peak: f32) -> f32 {
    let scaled = sigma_r * 8.0 * peak + 0.5;
    let truncated = scaled.trunc();

    truncated.min(peak)
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct BilateralPush {
    width: u32,
    height: u32,
    count: u32,
    step: u32,
    sigma_s: f32,
    sigma_r: f32,
    cutoff: f32,
    peak: f32,
}

/// The planes one bilateral pass reads and writes, all f32 and one size.
#[derive(Debug, Clone, Copy)]
pub struct BilateralPlanes<'a> {
    pub input: DevicePlane<'a>,
    pub reference: DevicePlane<'a>,
    pub output: DevicePlane<'a>,
}

/// The spatial and range spread of one bilateral pass, and the code value scale it runs at.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BilateralSettings {
    pub sigma_s: f32,
    pub sigma_r: f32,
    pub peak: f32,
}

/// Averages `planes.input`, weighing each sample by its distance and by how far `planes.reference`
/// differs from the centre's, following vszip's truncated bilateral.
pub fn bilateral(
    client: &GpuClient,
    planes: BilateralPlanes<'_>,
    settings: BilateralSettings,
) -> Result<(), GpuError> {
    let (count, step) = sampling(settings.sigma_s);
    let cutoff = range_cutoff(settings.sigma_r, settings.peak);
    let width = planes.output.width();
    let height = planes.output.height();
    let push = BilateralPush {
        width,
        height,
        count,
        step,
        sigma_s: settings.sigma_s,
        sigma_r: settings.sigma_r,
        cutoff,
        peak: settings.peak,
    };
    let input_range = planes.input.range();
    let reference_range = planes.reference.range();
    let self_guided = u32::from(
        input_range.buffer.id() == reference_range.buffer.id()
            && input_range.offset == reference_range.offset
            && input_range.bytes == reference_range.bytes,
    );
    let spec = [self_guided];
    let bindings = [input_range, reference_range, planes.output.range()];

    launch_2d(
        client,
        &blur_shaders::BILATERAL,
        &spec,
        &push,
        &bindings,
        width,
        height,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{reference_bilateral, reference_range_weight};

    #[test]
    fn positions_follow_vszips_sampling() {
        assert_eq!(positions(1.0), vec![1, 2]);
        assert_eq!(positions(2.0), vec![1, 3]);
        assert_eq!(positions(5.0), vec![1, 4, 7]);
        assert_eq!(positions(10.0), vec![1, 4, 7, 10, 13, 16]);
        assert_eq!(positions(16.0), vec![1, 4, 7, 10, 13, 16, 19, 22]);
    }

    #[test]
    fn a_flat_plane_is_unchanged() {
        let width = 9;
        let height = 9;
        let plane = vec![100.0; (width * height) as usize];
        let reference = plane.clone();
        let settings = BilateralSettings {
            sigma_s: 2.0,
            sigma_r: 0.02,
            peak: 255.0,
        };

        let output = reference_bilateral(&plane, &reference, width, height, settings);

        for value in output {
            assert!((value - 100.0).abs() < 1e-4, "{value} was not 100");
        }
    }

    #[test]
    fn the_centre_row_and_column_are_not_sampled() {
        let width = 15;
        let height = 15;
        let mut plane = vec![0.0f32; (width * height) as usize];
        let bright_index = 8 * width + 7;
        plane[bright_index as usize] = 100.0;
        let reference = vec![0.0f32; (width * height) as usize];
        let settings = BilateralSettings {
            sigma_s: 1.0,
            sigma_r: 0.02,
            peak: 255.0,
        };

        let output = reference_bilateral(&plane, &reference, width, height, settings);
        let centre_index = 7 * width + 7;

        assert_eq!(output[centre_index as usize], 0.0);
    }

    #[test]
    fn the_spatial_weight_reaches_a_diagonal_neighbour() {
        let width = 15;
        let height = 15;
        let mut plane = vec![0.0f32; (width * height) as usize];
        let bright_index = 8 * width + 8;
        plane[bright_index as usize] = 100.0;
        let reference = vec![0.0f32; (width * height) as usize];
        let settings = BilateralSettings {
            sigma_s: 1.0,
            sigma_r: 0.02,
            peak: 255.0,
        };

        let output = reference_bilateral(&plane, &reference, width, height, settings);
        let centre_index = 7 * width + 7;

        let one_one = (-1.0f64).exp();
        let one_two_or_two_one = (-2.5f64).exp();
        let two_two = (-4.0f64).exp();
        let weight_sum = 1.0 + 4.0 * (one_one + 2.0 * one_two_or_two_one + two_two);
        let expected = 100.0 * one_one / weight_sum;

        let actual = f64::from(output[centre_index as usize]);
        assert!((actual - expected).abs() < 1e-4, "{actual} was not {expected}");
    }

    #[test]
    fn the_range_weight_holds_past_its_cutoff() {
        let peak = 255.0;
        let sigma_r = 0.02;
        let cutoff = range_cutoff(sigma_r, peak);

        assert_eq!(cutoff, 41.0);

        let full = reference_range_weight(peak as f64, cutoff as f64, sigma_r as f64, peak as f64);
        let half = reference_range_weight(0.5 * peak as f64, cutoff as f64, sigma_r as f64, peak as f64);

        assert_eq!(full, half);
    }

    #[test]
    fn an_edge_in_the_reference_is_kept() {
        let width = 16;
        let height = 16;
        let mut reference = vec![0.0f32; (width * height) as usize];
        for row in 0..height {
            for column in 8..width {
                reference[(row * width + column) as usize] = 255.0;
            }
        }

        let input = reference.clone();
        let settings = BilateralSettings {
            sigma_s: 2.0,
            sigma_r: 0.02,
            peak: 255.0,
        };

        let output = reference_bilateral(&input, &reference, width, height, settings);
        let row = 8;
        let before_index = row * width + 7;
        let after_index = row * width + 8;

        assert!(output[before_index as usize] < 0.01 * 255.0);
        assert!((output[after_index as usize] - 255.0).abs() < 0.01 * 255.0);
    }
}
