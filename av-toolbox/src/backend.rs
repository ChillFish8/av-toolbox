use av_toolbox_gpu::{
    Accelerator,
    Backend,
    CACHE_ENV,
    Device,
    Retune,
    Tuning,
    cache_disabled,
    default_accelerators,
};
use av_toolbox_pipeline::OpenBackendError;

use crate::SessionError;

/// Which backend to open and how its stages pick their kernels.
#[derive(Debug, Clone)]
pub struct BackendOptions {
    /// The backends to try, in order of preference.
    pub accelerators: Vec<Accelerator>,
    pub device: Device,
    pub tuning: Tuning,
    pub retune: Retune,
    /// Compute queues to request when opening the device, or `0` for the single-queue default.
    pub requested_queues: u32,
}

impl Default for BackendOptions {
    fn default() -> Self {
        Self {
            accelerators: default_accelerators(),
            device: Device::Default,
            tuning: Tuning::default(),
            retune: Retune::No,
            requested_queues: 0,
        }
    }
}

/// Opens the first of the accelerators that starts on the chosen device.
pub fn open_backend(options: &BackendOptions) -> Result<Backend, SessionError> {
    if cache_disabled() {
        tracing::info!("{CACHE_ENV} disables on-disk pipeline and tuning caches");
    }

    let opened = av_toolbox_pipeline::open_backend_with_queues(
        &options.accelerators,
        options.device,
        options.tuning,
        options.requested_queues,
    );
    let opened = opened.map_err(backend_error)?;
    let backend = opened.with_retune(options.retune);

    let accelerator = backend.accelerator();
    let queues = backend.queue_count();
    tracing::info!(
        accelerator = %accelerator,
        device = %options.device,
        queues,
        tuning = %options.tuning,
        retune = %options.retune,
        "opened the backend"
    );

    Ok(backend)
}

fn backend_error(error: OpenBackendError) -> SessionError {
    let message = error.to_string();
    SessionError::message(message)
}
