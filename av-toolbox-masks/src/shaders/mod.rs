#[cfg_attr(
    not(test),
    expect(dead_code, reason = "generated ALL slice is exercised by shader decode tests")
)]
pub(crate) mod combine;
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "generated ALL slice is exercised by shader decode tests")
)]
pub(crate) mod detail;
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "generated ALL slice is exercised by shader decode tests")
)]
pub(crate) mod lines;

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
            {
                let zeros = vec![0u32; entry.spec_ids.len()];
                let source = av_toolbox_gpu::msl_source(entry, &zeros)
                    .unwrap_or_else(|error| panic!("failed to decode MSL for {}: {error}", entry.name));
                assert!(!source.is_empty(), "empty MSL for {}", entry.name);
            }
        }
    }

    #[test]
    fn all_packed_shaders_decode() {
        let groups: &[&[&KernelEntry]] = &[super::combine::ALL, super::detail::ALL, super::lines::ALL];

        for group in groups {
            verify_group(group);
        }
    }
}
