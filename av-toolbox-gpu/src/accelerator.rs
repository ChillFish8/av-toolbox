use av_gpu_client::GpuApi;
use strum_macros::{Display, EnumIter, EnumString};

/// A hardware backend that kernels can run on.
///
/// Only the backends whose crate feature is enabled exist at compile time.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, EnumString, EnumIter, Display)]
#[strum(serialize_all = "snake_case")]
pub enum Accelerator {
    /// Runs kernels through the native Metal backend.
    ///
    /// Apple GPUs only, and needs Metal 3.
    #[cfg(any(feature = "metal", docsrs))]
    #[cfg_attr(docsrs, doc(cfg(feature = "metal")))]
    Metal,
    /// Runs kernels through the Vulkan backend.
    ///
    /// Works on any platform and GPU with Vulkan compute support.
    #[cfg(any(feature = "vulkan", docsrs))]
    #[cfg_attr(docsrs, doc(cfg(feature = "vulkan")))]
    Vulkan,
}

impl Accelerator {
    /// Maps this accelerator onto the [GpuApi] used by `av-gpu-client`.
    pub fn to_gpu_api(self) -> GpuApi {
        match self {
            #[cfg(feature = "metal")]
            Self::Metal => GpuApi::Metal,
            #[cfg(feature = "vulkan")]
            Self::Vulkan => GpuApi::Vulkan,
            #[cfg(docsrs)]
            _ => unreachable!(),
        }
    }
}

/// Every accelerator this build enables, in the order to try them.
///
/// Metal is preferred first on Apple targets when enabled, followed by Vulkan.
pub fn default_accelerators() -> Vec<Accelerator> {
    vec![
        #[cfg(feature = "metal")]
        Accelerator::Metal,
        #[cfg(feature = "vulkan")]
        Accelerator::Vulkan,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(any(feature = "vulkan", feature = "metal"))]
    use crate::testing::TEST_ACCELERATOR;

    #[test]
    fn every_accelerator_renders_in_lower_case_and_parses_back() {
        for accelerator in default_accelerators() {
            let printed = accelerator.to_string();
            assert_eq!(printed, printed.to_lowercase(), "{printed}");

            let parsed = printed.parse::<Accelerator>().expect("should parse");
            assert_eq!(parsed, accelerator, "{printed}");
        }
    }

    #[cfg(any(feature = "vulkan", feature = "metal"))]
    #[test]
    fn the_default_list_holds_the_backend_this_build_enables() {
        assert!(default_accelerators().contains(&TEST_ACCELERATOR));
    }

    #[test]
    fn parsing_rejects_an_unknown_backend() {
        assert!("unicorn".parse::<Accelerator>().is_err());
    }
}
