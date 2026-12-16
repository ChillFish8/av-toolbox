use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use av_toolbox_gpu::{Retune, Tuning};

use crate::cnn::{CnnPlan, CnnTuneConfig};

/// A unique temporary tuning directory path for `test`, so autotuning runs cleanly without colliding.
pub fn fresh_tune_dir(test: &str) -> PathBuf {
    let since_epoch = SystemTime::now().duration_since(UNIX_EPOCH);
    let nanos = since_epoch.expect("the clock is past the epoch").as_nanos();
    let process = std::process::id();

    std::env::temp_dir().join(format!("avtb-cnn-tune-{test}-{process}-{nanos}"))
}

/// A [CnnTuneConfig] pointing at an isolated temporary directory in `Tuning::Auto` mode.
pub fn fresh_tune_config(test: &str) -> CnnTuneConfig {
    CnnTuneConfig {
        mode: Tuning::Auto,
        retune: Retune::No,
        store: Some(fresh_tune_dir(test)),
    }
}

/// A baseline [CnnPlan] with tuning disabled.
pub fn baseline_plan() -> CnnPlan {
    CnnPlan::baseline()
}
