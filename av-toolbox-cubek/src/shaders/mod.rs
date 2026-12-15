#[cfg_attr(
    not(test),
    expect(dead_code, reason = "generated ALL slice is exercised by shader decode tests")
)]
pub(crate) mod aa;
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "generated ALL slice is exercised by shader decode tests")
)]
pub(crate) mod analysis;
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "generated ALL slice is exercised by shader decode tests")
)]
pub(crate) mod blur;
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "generated ALL slice is exercised by shader decode tests")
)]
pub(crate) mod cnn;
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "generated ALL slice is exercised by shader decode tests")
)]
pub(crate) mod core_ops;
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "generated ALL slice is exercised by shader decode tests")
)]
pub(crate) mod deband;
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "generated ALL slice is exercised by shader decode tests")
)]
pub(crate) mod deblock;
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "generated ALL slice is exercised by shader decode tests")
)]
pub(crate) mod degrain;
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "generated ALL slice is exercised by shader decode tests")
)]
pub(crate) mod dehalo;
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "generated ALL slice is exercised by shader decode tests")
)]
pub(crate) mod deinterlace;
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "generated ALL slice is exercised by shader decode tests")
)]
pub(crate) mod ivtc;
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "generated ALL slice is exercised by shader decode tests")
)]
pub(crate) mod motion;
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "generated ALL slice is exercised by shader decode tests")
)]
pub(crate) mod neighbourhood;
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "generated ALL slice is exercised by shader decode tests")
)]
pub(crate) mod resize;
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "generated ALL slice is exercised by shader decode tests")
)]
pub(crate) mod retinex;
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "generated ALL slice is exercised by shader decode tests")
)]
pub(crate) mod warp;

#[cfg(test)]
mod tests {
    use av_toolbox_gpu::KernelEntry;

    fn verify_group(entries: &[&KernelEntry]) {
        for entry in entries {
            #[cfg(feature = "vulkan")]
            {
                let words = av_toolbox_gpu::spirv_words(entry)
                    .unwrap_or_else(|error| panic!("failed to decode SPIR-V for {}: {error}", entry.name));
                assert!(!words.is_empty(), "empty SPIR-V for {}", entry.name);
            }

            #[cfg(feature = "metal")]
            if !entry.msl.is_empty() {
                let zeros = vec![0u32; entry.spec_ids.len()];
                let source = av_toolbox_gpu::msl_source(entry, &zeros)
                    .unwrap_or_else(|error| panic!("failed to decode MSL for {}: {error}", entry.name));
                assert!(!source.is_empty(), "empty MSL for {}", entry.name);
            }
        }
    }

    #[test]
    fn all_packed_shaders_decode() {
        let groups: &[&[&KernelEntry]] = &[
            super::aa::ALL,
            super::analysis::ALL,
            super::blur::ALL,
            super::cnn::ALL,
            super::core_ops::ALL,
            super::deband::ALL,
            super::deblock::ALL,
            super::degrain::ALL,
            super::dehalo::ALL,
            super::deinterlace::ALL,
            super::ivtc::ALL,
            super::motion::ALL,
            super::neighbourhood::ALL,
            super::resize::ALL,
            super::retinex::ALL,
            super::warp::ALL,
        ];

        for group in groups {
            verify_group(group);
        }
    }
}
