use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use etcetera::base_strategy::{BaseStrategy, choose_base_strategy};

/// The environment variable that overrides the cache root directory, or turns caching off.
///
/// `off`, `0`, `false` and `none` turn caching off, in any case. An empty value means the default.
pub const CACHE_ENV: &str = "AVTB_CACHE";

/// The directory under the platform cache that holds av-toolbox caches.
const CACHE_DIR_NAME: &str = "av-toolbox";

/// Subdirectory names under the cache root.
const PIPELINES_SUBDIR: &str = "pipelines";
const AV_DENOISE_TUNE_SUBDIR: &str = "av-denoise-tune";
const CNN_TUNE_SUBDIR: &str = "cnn-tune";

/// Legacy standalone av-denoise cache path components under the platform cache root.
const AV_DENOISE_FALLBACK_DIR_NAME: &str = "av-denoise";
const AV_DENOISE_FALLBACK_TUNE_SUBDIR: &str = "tune";

/// The values of [CACHE_ENV] that turn caching off, compared without regard to case.
const DISABLE_WORDS: [&str; 4] = ["off", "0", "false", "none"];

/// Resolved on-disk cache directories for GPU pipelines and tuning ledgers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CachePaths {
    root: PathBuf,
}

impl CachePaths {
    /// Resolves cache paths from the environment and platform cache directory.
    ///
    /// Returns `None` when [CACHE_ENV] disables caching or when no platform cache directory is
    /// available and [CACHE_ENV] is unset.
    pub fn from_env() -> Option<Self> {
        let env_override = std::env::var_os(CACHE_ENV);
        let platform_cache = platform_cache_dir();
        Self::resolve(env_override.as_deref(), platform_cache)
    }

    /// Resolves cache paths from an explicit environment value and optional platform cache root.
    ///
    /// An empty or blank override reads as unset. Any of the disable words, in any case and with
    /// whitespace trimmed, turns caching off.
    pub fn resolve(env: Option<&OsStr>, platform_default: Option<PathBuf>) -> Option<Self> {
        let root = resolve_root(env, platform_default)?;
        Some(Self { root })
    }

    /// Resolves the legacy standalone av-denoise tune directory when [CACHE_ENV] is unset or blank.
    pub fn fallback_av_denoise_tune(
        env: Option<&OsStr>,
        platform_default: Option<PathBuf>,
    ) -> Option<PathBuf> {
        if let Some(raw) = env {
            let text = raw.to_string_lossy();
            if !text.trim().is_empty() {
                return None;
            }
        }

        let base = platform_default?;
        let dir = base
            .join(AV_DENOISE_FALLBACK_DIR_NAME)
            .join(AV_DENOISE_FALLBACK_TUNE_SUBDIR);
        Some(dir)
    }

    /// The root cache directory.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Directory for GPU driver pipeline caches.
    pub fn pipelines(&self) -> PathBuf {
        self.root.join(PIPELINES_SUBDIR)
    }

    /// Directory for av-denoise tuning ledgers.
    pub fn av_denoise_tune(&self) -> PathBuf {
        self.root.join(AV_DENOISE_TUNE_SUBDIR)
    }

    /// Directory for CNN tuning ledgers.
    pub fn cnn_tune(&self) -> PathBuf {
        self.root.join(CNN_TUNE_SUBDIR)
    }
}

/// Whether [CACHE_ENV] holds one of the words that turn caching off.
pub fn cache_disabled() -> bool {
    let env_override = std::env::var_os(CACHE_ENV);
    is_disabled_value(env_override.as_deref())
}

/// The resolved cache root directory, or `None` when caching is disabled or unavailable.
pub fn cache_root() -> Option<PathBuf> {
    let paths = CachePaths::from_env()?;
    Some(paths.root)
}

/// The resolved GPU pipeline cache directory, or `None` when caching is disabled or unavailable.
pub fn pipelines_cache_dir() -> Option<PathBuf> {
    let paths = CachePaths::from_env()?;
    Some(paths.pipelines())
}

/// The resolved av-denoise tune cache directory, or `None` when caching is disabled or unavailable.
pub fn av_denoise_tune_dir() -> Option<PathBuf> {
    let paths = CachePaths::from_env()?;
    Some(paths.av_denoise_tune())
}

/// The legacy standalone av-denoise tune cache directory, or `None` when [CACHE_ENV] is set or no
/// platform cache directory is available.
pub fn av_denoise_fallback_tune_dir() -> Option<PathBuf> {
    let env_override = std::env::var_os(CACHE_ENV);
    let platform_cache = platform_cache_dir();
    CachePaths::fallback_av_denoise_tune(env_override.as_deref(), platform_cache)
}

/// The resolved CNN tune cache directory, or `None` when caching is disabled or unavailable.
pub fn cnn_tune_dir() -> Option<PathBuf> {
    let paths = CachePaths::from_env()?;
    Some(paths.cnn_tune())
}

pub(crate) fn is_disabled_value(env: Option<&OsStr>) -> bool {
    let Some(raw) = env else {
        return false;
    };

    let text = raw.to_string_lossy();
    let trimmed = text.trim();
    DISABLE_WORDS
        .iter()
        .any(|word| trimmed.eq_ignore_ascii_case(word))
}

fn platform_cache_dir() -> Option<PathBuf> {
    let strategy = choose_base_strategy().ok();
    if strategy.is_none() {
        tracing::warn!("no platform cache directory available, continuing without a cache");
    }

    strategy.map(|base| base.cache_dir())
}

fn resolve_root(env: Option<&OsStr>, platform_default: Option<PathBuf>) -> Option<PathBuf> {
    let Some(raw) = env else {
        let base = platform_default?;
        return Some(base.join(CACHE_DIR_NAME));
    };

    let text = raw.to_string_lossy();
    let trimmed = text.trim();
    if trimmed.is_empty() {
        let base = platform_default?;
        return Some(base.join(CACHE_DIR_NAME));
    }

    let disabled = DISABLE_WORDS
        .iter()
        .any(|word| trimmed.eq_ignore_ascii_case(word));
    if disabled {
        return None;
    }

    // A value that is not UTF-8 cannot be trimmed portably, so it is used unchanged.
    let dir = match raw.to_str() {
        Some(utf8) => PathBuf::from(utf8.trim()),
        None => PathBuf::from(raw),
    };
    Some(dir)
}
