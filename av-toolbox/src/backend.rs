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
}

impl Default for BackendOptions {
    fn default() -> Self {
        Self {
            accelerators: default_accelerators(),
            device: Device::Default,
            tuning: Tuning::Cached,
            retune: Retune::No,
        }
    }
}

/// Opens the first of the accelerators that starts on the chosen device.
pub fn open_backend(options: &BackendOptions) -> Result<Backend, SessionError> {
    if cache_disabled() {
        tracing::info!("{CACHE_ENV} disables on-disk pipeline and tuning caches");
    }

    let opened = av_toolbox_pipeline::open_backend(&options.accelerators, options.device, options.tuning);
    let opened = opened.map_err(backend_error)?;
    let backend = opened.with_retune(options.retune);

    let accelerator = backend.accelerator();
    tracing::info!(
        accelerator = %accelerator,
        device = %options.device,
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
