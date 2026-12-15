use av_toolbox_cubek::blur::Gaussian;
use av_toolbox_gpu::{GpuClient, GpuError};

/// The blur radius for `sigma`, `ceil(6 * sigma + 1) / 2`, as vs-jetpack rounds it.
pub(crate) fn jetpack_radius(sigma: f32) -> u32 {
    let reach = (6.0 * sigma + 1.0).ceil();

    reach as u32 / 2
}

/// The Gaussian blur vs-jetpack builds for `sigma`.
pub(crate) fn gaussian_for(client: &GpuClient, sigma: f32) -> Result<Gaussian, GpuError> {
    let radius = jetpack_radius(sigma);

    Gaussian::with_radius(client, sigma, radius)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_blur_radius_is_vs_jetpacks() {
        assert_eq!(jetpack_radius(1.0), 3);
        assert_eq!(jetpack_radius(5.0), 15);
    }
}
