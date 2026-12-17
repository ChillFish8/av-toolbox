use std::any::Any;
use std::panic::{self, AssertUnwindSafe};
use std::path::PathBuf;
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use av_denoise_core::tune::{
    TuneOutcome,
    TuneReport,
    TuneRequest,
    TuningFrame,
    is_tuned,
    tune_frames,
    tuning_frame_count,
};
use av_denoise_core::{EngineSpec, SearchMode, TuningConfig, TuningMode};
use av_toolbox_gpu::tune::DeviceIdentity;
use av_toolbox_gpu::{GpuClient, Retune, Tuning, av_denoise_fallback_tune_dir, av_denoise_tune_dir};

/// Every device, store and spec this process has run a tuning pass for.
///
/// Holding it while tuning keeps passes one at a time, so they never time each other's kernels.
static TUNED: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Every `(device, spec)` cache miss already warned about under `--tune cached`.
static WARNED_MISSES: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// The av-denoise tuning settings for `tuning`, keeping results in `store` when given.
///
/// A retune always tunes, so it takes av-denoise's auto mode whatever `tuning` is.
pub(crate) fn tuning_config(tuning: Tuning, retune: Retune, store: Option<PathBuf>) -> TuningConfig {
    let mode = match (retune, tuning) {
        (Retune::Families | Retune::Exhaustive, _) => TuningMode::Auto,
        (Retune::No, Tuning::Auto) => TuningMode::Auto,
        (Retune::No, Tuning::Cached) => TuningMode::Cached,
        (Retune::No, Tuning::Off) => TuningMode::Off,
    };

    TuningConfig {
        mode,
        store,
        ..TuningConfig::default()
    }
}

/// Where tuning results are stored, or `None` to keep them for this process only.
pub(crate) fn tuning_store() -> Option<PathBuf> {
    av_denoise_tune_dir()
}

/// Resolves the tuning configuration for `spec`, falling back to the legacy cache and warning once on misses.
pub(crate) fn resolve_tuning(
    stage: &str,
    client: &GpuClient,
    spec: EngineSpec,
    mode: Tuning,
    retune: Retune,
) -> TuningConfig {
    let primary = tuning_store();
    if mode != Tuning::Cached || retune != Retune::No {
        return tuning_config(mode, retune, primary);
    }

    let fallback = av_denoise_fallback_tune_dir();
    let identity = DeviceIdentity::from_gpu_client(client);
    let miss_key = format!("{identity:?} {spec:?}");
    let specs = [spec];

    let probe = |store: &Option<PathBuf>| {
        let probe_config = TuningConfig {
            mode: TuningMode::Auto,
            store: store.clone(),
            ..TuningConfig::default()
        };
        is_tuned(client, &specs, &probe_config)
    };

    let (resolved, _) = resolve_cached_tuning(stage, &miss_key, primary, fallback, probe);
    resolved
}

pub(crate) fn resolve_cached_tuning(
    stage: &str,
    miss_key: &str,
    primary: Option<PathBuf>,
    fallback: Option<PathBuf>,
    is_store_tuned: impl Fn(&Option<PathBuf>) -> bool,
) -> (TuningConfig, bool) {
    if is_store_tuned(&primary) {
        return (tuning_config(Tuning::Cached, Retune::No, primary), false);
    }

    if let Some(fallback_dir) = fallback {
        let fallback_store = Some(fallback_dir.clone());
        if is_store_tuned(&fallback_store) {
            tracing::info!(
                stage,
                directory = %fallback_dir.display(),
                "using fallback av-denoise tuning cache directory"
            );
            return (tuning_config(Tuning::Cached, Retune::No, fallback_store), false);
        }
    }

    let warned = record_cache_miss(miss_key);
    if warned {
        tracing::warn!(
            stage,
            "cached av-denoise tuning results were not found under --tune cached, running untuned baseline \
             kernels (run with --tune auto or `av-toolbox profile --retune` to populate cache)"
        );
    }

    (tuning_config(Tuning::Cached, Retune::No, primary), warned)
}

fn record_cache_miss(miss_key: &str) -> bool {
    let mut warned = WARNED_MISSES.lock().unwrap_or_else(PoisonError::into_inner);
    if warned.iter().any(|existing| existing == miss_key) {
        return false;
    }

    warned.push(miss_key.to_owned());
    true
}

/// Whether a stage must tune on its first frames before it builds its engine.
///
/// A retune always does. Otherwise only [Tuning::Auto] tunes, so `is_tuned` is asked for nothing else.
pub(crate) fn needs_tuning_pass(tuning: Tuning, retune: Retune, is_tuned: impl FnOnce() -> bool) -> bool {
    if retune != Retune::No {
        return true;
    }

    if tuning != Tuning::Auto {
        return false;
    }

    !is_tuned()
}

/// What a tuning pass asks av-denoise for under `retune`.
///
/// A retune tunes every key again, including those the store already holds.
pub(crate) fn tune_request(retune: Retune) -> TuneRequest {
    match retune {
        Retune::No => TuneRequest {
            force: false,
            mode: SearchMode::Families,
            ..TuneRequest::default()
        },
        Retune::Families => TuneRequest {
            force: true,
            mode: SearchMode::Families,
            ..TuneRequest::default()
        },
        Retune::Exhaustive => TuneRequest {
            force: true,
            mode: SearchMode::Exhaustive,
            ..TuneRequest::default()
        },
    }
}

/// How many frames a stage on `spec` holds for its tuning pass before its engine sees any.
///
/// It is what av-denoise asks for, but never more than the engine itself holds, so the stage stays
/// within the frames it declares. The pass cycles through fewer frames when it gets fewer.
pub(crate) fn tuning_prefix(spec: EngineSpec) -> usize {
    let specs = [spec];
    let wanted = tuning_frame_count(&specs);
    let held = spec.max_held_frames();

    wanted.min(held).max(1)
}

/// Tunes `spec` on `frames` unless this process already has, or the store holds its result.
///
/// A retune ignores the store, but still tunes a spec only once per process. A key is recorded
/// before its pass runs, so a pass that panics is never tried again. The lock it leaves poisoned
/// is still taken by later passes.
pub(crate) fn tune_once(
    client: &GpuClient,
    spec: EngineSpec,
    frames: &[TuningFrame],
    config: &TuningConfig,
    retune: Retune,
) -> TuneReport {
    let identity = DeviceIdentity::from_gpu_client(client);
    let key = format!("{identity:?} {:?} {spec:?}", config.store);
    let mut tuned = TUNED.lock().unwrap_or_else(PoisonError::into_inner);

    if tuned.contains(&key) {
        return already_tuned();
    }

    let specs = [spec];
    if retune == Retune::No && is_tuned(client, &specs, config) {
        return already_tuned();
    }

    tuned.push(key);

    let request = tune_request(retune);
    tune_frames(client, &specs, frames, config, &request)
}

/// How many tuning passes this process has started.
#[cfg(feature = "test-support")]
pub fn tuning_passes() -> usize {
    let tuned = TUNED.lock().unwrap_or_else(PoisonError::into_inner);

    tuned.len()
}

/// Forgets every tuning pass this process started, as a fresh process would.
#[cfg(feature = "test-support")]
pub fn forget_tuning_passes() {
    let mut tuned = TUNED.lock().unwrap_or_else(PoisonError::into_inner);

    tuned.clear();
}

/// Runs a tuning pass through `work` and logs what it did, turning a panic inside it into a skipped pass.
///
/// Tuning only ever speeds a run up, so a pass that fails or panics never fails the run.
pub(crate) fn guarded_tuning(stage: &str, work: impl FnOnce() -> TuneReport) -> TuneReport {
    let result = panic::catch_unwind(AssertUnwindSafe(work));

    let report = match result {
        Ok(report) => report,
        Err(payload) => {
            let message = panic_message(payload.as_ref());
            tracing::warn!(stage, %message, "the av-denoise tuning pass panicked, running without it");

            let reason = format!("the tuning pass panicked: {message}");
            TuneReport::skipped(reason)
        },
    };

    log_report(&report);
    report
}

/// The text a panic was raised with, when it carried any.
fn panic_message(payload: &(dyn Any + Send)) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        return (*message).to_string();
    }

    if let Some(message) = payload.downcast_ref::<String>() {
        return message.clone();
    }

    "a panic without a message".to_string()
}

/// A report for a spec the store or this process already tuned.
fn already_tuned() -> TuneReport {
    TuneReport {
        outcome: TuneOutcome::AlreadyTuned,
        tuned_keys: 0,
        partial_keys: 0,
        compile: Duration::ZERO,
        elapsed: Duration::ZERO,
        saved: false,
        summary: None,
    }
}

fn log_report(report: &TuneReport) {
    match &report.outcome {
        TuneOutcome::Tuned => tracing::info!(
            keys = report.tuned_keys,
            partial_keys = report.partial_keys,
            seconds = report.elapsed.as_secs_f64(),
            compile_seconds = report.compile.as_secs_f64(),
            saved = report.saved,
            "tuned the av-denoise kernels for this device"
        ),
        TuneOutcome::AlreadyTuned => tracing::info!("using the stored av-denoise tuning results"),
        TuneOutcome::Skipped(reason) => tracing::debug!(%reason, "av-denoise kernel tuning skipped"),
    }

    if let Some(summary) = &report.summary {
        tracing::info!(
            "how the families search and the device table compare with the exhaustive pass\n{summary}"
        );
    }
}
