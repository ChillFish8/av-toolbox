use std::path::PathBuf;

use av_denoise_core::tune::{TuneOutcome, tuning_frame_count};
use av_denoise_core::{
    ChromaLayout,
    ChromaSiting,
    DenoisingMode,
    EngineSpec,
    Geometry,
    Nl4dOptions,
    NlmeansAlgorithm,
    NlmeansOptions,
    SampleFormat,
    SearchMode,
    TuningConfig,
    TuningMode,
};
use av_toolbox_gpu::{Retune, Tuning};

use crate::denoise::avd::tuning::{
    guarded_tuning,
    needs_tuning_pass,
    resolve_cached_tuning,
    tune_request,
    tuning_config,
    tuning_prefix,
};

#[test]
fn each_tuning_maps_onto_its_av_denoise_mode() {
    let modes = [
        (Tuning::Auto, TuningMode::Auto),
        (Tuning::Cached, TuningMode::Cached),
        (Tuning::Off, TuningMode::Off),
    ];

    for (tuning, mode) in modes {
        let config = tuning_config(tuning, Retune::No, None);

        assert_eq!(config.mode, mode, "{tuning}");
    }
}

#[test]
fn the_store_and_determinism_are_carried_or_defaulted() {
    let store = PathBuf::from("/tmp/avd-tuning");
    let defaults = TuningConfig::default();

    let config = tuning_config(Tuning::Cached, Retune::No, Some(store.clone()));

    assert_eq!(config.store, Some(store));
    assert_eq!(config.deterministic, defaults.deterministic);
}

#[test]
fn tuning_without_a_cache_keeps_results_in_memory() {
    let config = tuning_config(Tuning::Auto, Retune::No, None);

    assert_eq!(config.mode, TuningMode::Auto);
    assert_eq!(config.store, None);
}

#[test]
fn only_auto_tuning_asks_whether_the_spec_is_tuned() {
    for tuning in [Tuning::Cached, Tuning::Off] {
        let needed = needs_tuning_pass(tuning, Retune::No, || {
            panic!("{tuning} asked whether the spec is tuned")
        });

        assert!(!needed, "{tuning}");
    }
}

#[test]
fn auto_tuning_runs_a_pass_only_for_an_untuned_spec() {
    assert!(needs_tuning_pass(Tuning::Auto, Retune::No, || false));
    assert!(!needs_tuning_pass(Tuning::Auto, Retune::No, || true));
}

#[test]
fn a_retune_runs_a_pass_even_for_a_tuned_spec() {
    for tuning in [Tuning::Auto, Tuning::Cached] {
        for retune in [Retune::Families, Retune::Exhaustive] {
            let needed = needs_tuning_pass(tuning, retune, || true);

            assert!(needed, "{tuning} {retune}");
        }
    }
}

#[test]
fn a_retune_lets_the_tuner_tune_whatever_the_tuning() {
    for tuning in [Tuning::Auto, Tuning::Cached] {
        for retune in [Retune::Families, Retune::Exhaustive] {
            let config = tuning_config(tuning, retune, None);

            assert_eq!(config.mode, TuningMode::Auto, "{tuning} {retune}");
        }
    }
}

#[test]
fn each_retune_builds_its_request() {
    let requests = [
        (Retune::No, false, SearchMode::Families),
        (Retune::Families, true, SearchMode::Families),
        (Retune::Exhaustive, true, SearchMode::Exhaustive),
    ];

    for (retune, force, mode) in requests {
        let request = tune_request(retune);

        assert_eq!(request.force, force, "{retune}");
        assert_eq!(request.mode, mode, "{retune}");
        assert!(request.progress.is_none(), "{retune}");
    }
}

fn geometry() -> Geometry {
    Geometry {
        width: 64,
        height: 32,
        chroma: ChromaLayout::Yuv420,
        input: SampleFormat::U8,
        output: SampleFormat::F32,
        chroma_siting: ChromaSiting::Unknown,
        full_range: false,
    }
}

#[test]
fn the_tuning_prefix_never_outgrows_the_engines_window() {
    let spec = EngineSpec::Nl4d {
        luma: Some(Nl4dOptions::default()),
        chroma: Some(Nl4dOptions::default()),
        geometry: geometry(),
    };

    assert!(tuning_frame_count(&[spec]) > spec.max_held_frames());
    assert_eq!(tuning_prefix(spec), spec.max_held_frames());
}

#[test]
fn a_spatial_engine_still_tunes_on_one_frame() {
    let options = NlmeansOptions {
        mode: DenoisingMode::Spacial,
        ..NlmeansOptions::default()
    };
    let algorithm = NlmeansAlgorithm::Fast(options);
    let spec = EngineSpec::Nlmeans {
        luma: Some(algorithm),
        chroma: Some(algorithm),
        geometry: geometry(),
    };

    assert_eq!(spec.max_held_frames(), 0);
    assert_eq!(tuning_prefix(spec), 1);
}

#[test]
fn a_panicking_tuning_pass_is_reported_as_skipped() {
    let report = guarded_tuning("av-denoise/nl4d", || panic!("the device went away"));

    let TuneOutcome::Skipped(reason) = report.outcome else {
        panic!("expected a skipped pass, got {:?}", report.outcome);
    };
    assert!(reason.contains("the device went away"), "{reason}");
}

#[test]
fn cached_tuning_prefers_primary_store_when_tuned() {
    let primary = tempfile::tempdir().expect("primary dir");
    let fallback = tempfile::tempdir().expect("fallback dir");
    let primary_path = primary.path().to_path_buf();
    let fallback_path = fallback.path().to_path_buf();

    let (config, warned) = resolve_cached_tuning(
        "av-denoise/nl4d",
        "primary-hit-test-key",
        Some(primary_path.clone()),
        Some(fallback_path),
        |store| store.as_deref() == Some(primary_path.as_path()),
    );

    assert_eq!(config.mode, TuningMode::Cached);
    assert_eq!(config.store, Some(primary_path));
    assert!(!warned);
}

#[test]
fn cached_tuning_falls_back_to_legacy_dir_on_primary_miss() {
    let primary = tempfile::tempdir().expect("primary dir");
    let fallback = tempfile::tempdir().expect("fallback dir");
    let primary_path = primary.path().to_path_buf();
    let fallback_path = fallback.path().to_path_buf();

    let (config, warned) = resolve_cached_tuning(
        "av-denoise/nl4d",
        "fallback-hit-test-key",
        Some(primary_path),
        Some(fallback_path.clone()),
        |store| store.as_deref() == Some(fallback_path.as_path()),
    );

    assert_eq!(config.mode, TuningMode::Cached);
    assert_eq!(config.store, Some(fallback_path));
    assert!(!warned);
}

#[test]
fn cached_tuning_deduplicates_miss_warnings_per_key() {
    let primary = tempfile::tempdir().expect("primary dir");
    let primary_path = primary.path().to_path_buf();

    let (first_config, first_warned) = resolve_cached_tuning(
        "av-denoise/nl4d",
        "dedup-miss-test-key",
        Some(primary_path.clone()),
        None,
        |_| false,
    );
    let (second_config, second_warned) = resolve_cached_tuning(
        "av-denoise/nl4d",
        "dedup-miss-test-key",
        Some(primary_path.clone()),
        None,
        |_| false,
    );

    assert_eq!(first_config.store, Some(primary_path.clone()));
    assert_eq!(second_config.store, Some(primary_path));
    assert!(first_warned);
    assert!(!second_warned);
}
