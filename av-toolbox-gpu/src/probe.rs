use av_gpu_client::{GpuClient, GpuFeatures, OpenOptions};

use crate::cache::CachePaths;
use crate::{Accelerator, Device};

/// Builds the [OpenOptions] used to open a [GpuClient] on `accelerator`.
pub(crate) fn open_options(accelerator: Accelerator, requested_queues: u32) -> OpenOptions {
    let cache_paths = CachePaths::from_env();
    let pipeline_cache_dir = cache_paths.as_ref().map(CachePaths::pipelines);
    let mut optional_features = GpuFeatures::default_optional();
    optional_features.cooperative_matrix = true;

    OpenOptions {
        api: Some(accelerator.to_gpu_api()),
        requested_queues,
        required_features: GpuFeatures::none(),
        optional_features,
        pipeline_cache_dir,
        disable_pipeline_cache: cache_paths.is_none(),
        app_name: Some("av-toolbox".to_string()),
        ..OpenOptions::default()
    }
}

/// Opens a client for `accelerator` on `selector` asking for `requested_queues` compute queues.
pub(crate) fn open_client_with_queues(
    accelerator: Accelerator,
    selector: Device,
    requested_queues: u32,
) -> Option<GpuClient> {
    let options = open_options(accelerator, requested_queues);
    let gpu_device = selector.to_gpu_device();

    match GpuClient::open_with(gpu_device, options) {
        Ok(client) => Some(client),
        Err(error) => {
            tracing::debug!(
                accelerator = %accelerator,
                device = %selector,
                requested_queues,
                error = %error,
                "could not open GPU client"
            );
            None
        },
    }
}

/// Opens a client for `accelerator` on `selector`, returning `None` if unavailable.
pub(crate) fn open_client(accelerator: Accelerator, selector: Device) -> Option<GpuClient> {
    open_client_with_queues(accelerator, selector, 0)
}

/// Opens a client for `accelerator` on `selector` to verify it is usable.
pub(crate) fn probe_client(accelerator: Accelerator, selector: Device) -> Option<GpuClient> {
    open_client(accelerator, selector)
}
