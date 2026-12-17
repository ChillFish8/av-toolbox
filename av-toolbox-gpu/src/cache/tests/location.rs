use std::ffi::OsString;
use std::path::{Path, PathBuf};

use crate::cache::CachePaths;
use crate::cache::location::is_disabled_value;

const PLATFORM_CACHE: &str = "/home/u/.cache";

fn resolve(env: Option<&str>) -> Option<CachePaths> {
    let env = env.map(OsString::from);
    let default = Some(PathBuf::from(PLATFORM_CACHE));
    CachePaths::resolve(env.as_deref(), default)
}

#[test]
fn with_nothing_set_the_platform_default_wins() {
    let paths = resolve(None).expect("platform default should resolve");

    assert_eq!(paths.root(), Path::new("/home/u/.cache/av-toolbox"));
    assert_eq!(
        paths.pipelines(),
        PathBuf::from("/home/u/.cache/av-toolbox/pipelines")
    );
    assert_eq!(
        paths.av_denoise_tune(),
        PathBuf::from("/home/u/.cache/av-toolbox/av-denoise-tune")
    );
    assert_eq!(
        paths.cnn_tune(),
        PathBuf::from("/home/u/.cache/av-toolbox/cnn-tune")
    );
}

#[test]
fn an_explicit_path_overrides_the_default() {
    let paths = resolve(Some("/mnt/cache")).expect("explicit override should resolve");

    assert_eq!(paths.root(), Path::new("/mnt/cache"));
    assert_eq!(paths.pipelines(), PathBuf::from("/mnt/cache/pipelines"));
    assert_eq!(
        paths.av_denoise_tune(),
        PathBuf::from("/mnt/cache/av-denoise-tune")
    );
    assert_eq!(paths.cnn_tune(), PathBuf::from("/mnt/cache/cnn-tune"));
}

#[test]
fn the_disable_words_turn_caching_off() {
    for word in ["off", "0", "false", "none"] {
        let upper = word.to_ascii_uppercase();
        let padded = format!("  {upper} ");

        for spelling in [word, upper.as_str(), padded.as_str()] {
            let paths = resolve(Some(spelling));
            assert!(paths.is_none(), "{spelling:?} should disable caching");

            let env = OsString::from(spelling);
            assert!(
                is_disabled_value(Some(env.as_os_str())),
                "{spelling:?} should report disabled"
            );
        }
    }
}

#[test]
fn a_path_containing_a_disable_word_is_still_a_path() {
    let paths = resolve(Some("/tmp/offsite")).expect("path containing disable word should resolve");

    assert_eq!(paths.root(), Path::new("/tmp/offsite"));
}

#[test]
fn an_empty_or_blank_variable_takes_the_default() {
    let empty = resolve(Some("")).expect("empty override should fall back");
    let blank = resolve(Some("   ")).expect("blank override should fall back");

    assert_eq!(empty.root(), Path::new("/home/u/.cache/av-toolbox"));
    assert_eq!(blank.root(), Path::new("/home/u/.cache/av-toolbox"));
}

#[test]
fn a_padded_explicit_path_is_trimmed() {
    let paths = resolve(Some(" /mnt/cache ")).expect("padded override should resolve");

    assert_eq!(paths.root(), Path::new("/mnt/cache"));
}

#[test]
fn missing_platform_default_without_override_returns_none() {
    let paths = CachePaths::resolve(None, None);

    assert!(paths.is_none());
}

#[test]
fn missing_platform_default_still_honours_explicit_override() {
    let env = OsString::from("/mnt/cache");
    let paths = CachePaths::resolve(Some(env.as_os_str()), None)
        .expect("explicit override should work without platform default");

    assert_eq!(paths.root(), Path::new("/mnt/cache"));
}

#[cfg(unix)]
#[test]
fn a_non_utf8_override_is_carried_through_untrimmed() {
    use std::os::unix::ffi::OsStringExt;

    // `0xFF` is not valid UTF-8 in any position, so `bytes` never decodes to a `&str`.
    let bytes = vec![b'/', b'm', b'n', b't', b'/', 0xFF, b'x'];
    let env = OsString::from_vec(bytes.clone());
    let expected_os = OsString::from_vec(bytes);
    let expected = PathBuf::from(expected_os);

    let default = Some(PathBuf::from(PLATFORM_CACHE));
    let paths = CachePaths::resolve(Some(&env), default).expect("non-UTF8 path should resolve");

    assert_eq!(paths.root(), expected.as_path());
}

fn resolve_fallback(env: Option<&str>) -> Option<PathBuf> {
    let env = env.map(OsString::from);
    let default = Some(PathBuf::from(PLATFORM_CACHE));
    CachePaths::fallback_av_denoise_tune(env.as_deref(), default)
}

#[test]
fn fallback_av_denoise_tune_uses_platform_default_when_env_is_unset_or_blank() {
    let expected = PathBuf::from("/home/u/.cache/av-denoise/tune");

    assert_eq!(resolve_fallback(None), Some(expected.clone()));
    assert_eq!(resolve_fallback(Some("")), Some(expected.clone()));
    assert_eq!(resolve_fallback(Some("   ")), Some(expected));
}

#[test]
fn fallback_av_denoise_tune_is_suppressed_by_explicit_override_or_disable_words() {
    assert!(resolve_fallback(Some("/mnt/cache")).is_none());

    for word in ["off", "0", "false", "none", " OFF "] {
        assert!(
            resolve_fallback(Some(word)).is_none(),
            "{word:?} should suppress fallback tune dir"
        );
    }
}

#[test]
fn fallback_av_denoise_tune_returns_none_without_platform_default() {
    assert!(CachePaths::fallback_av_denoise_tune(None, None).is_none());
}
