#[cfg(all(feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]
mod device {
    use std::fs::File;
    use std::path::Path;
    use std::process::Command;

    use av_denoise_core::avds::read_avds;

    fn run_execute(directory: &Path, tmp_dir: &Path, args: &[&str]) -> std::process::Output {
        Command::new(env!("CARGO_BIN_EXE_av-toolbox"))
            .current_dir(directory)
            .env("TMPDIR", tmp_dir)
            .env_remove("RUST_LOG")
            .args(["--color", "never", "execute"])
            .args(args)
            .output()
            .expect("the binary runs")
    }

    #[test]
    fn streaming_avds_writes_valid_parquet_and_cleans_up_temp_files() {
        let work_dir = tempfile::tempdir().expect("work dir");
        let tmp_dir = tempfile::tempdir().expect("tmp dir");
        let out_dir = work_dir.path().join("artefacts");

        let pipeline = format!(
            r##"[source.fill]
type = "solid/fill"
args.width = 64
args.height = 32
args.frames = 36
args.frame_rate = [25, 1]
args.colour = "#808080"

[filter.denoise]
type = "av-denoise/nl4d"
inputs = ["fill"]

[sink.discard]
type = "null/discard"
inputs = ["denoise"]

[sink.grain]
type = "artefacts/files"
inputs = ["denoise"]
args.directory = "{}"
"##,
            out_dir.display()
        );

        let pipeline_path = work_dir.path().join("grain.toml");
        std::fs::write(&pipeline_path, pipeline).expect("writes pipeline");

        let output = run_execute(work_dir.path(), tmp_dir.path(), &["grain.toml", "--tune", "off"]);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "execute failed: {stderr}");

        let avds_path = out_dir.join("filter.denoise.grain_data.avds");
        assert!(
            avds_path.exists(),
            "expected avds file at {}",
            avds_path.display()
        );

        let file = File::open(&avds_path).expect("opens avds");
        let (meta, rows) = read_avds(file).expect("reads avds");
        assert!(meta.writer.starts_with("av-toolbox "), "{}", meta.writer);
        assert_eq!(meta.frames, 36);
        assert_eq!(rows.len(), 36);

        let leaked: Vec<_> = std::fs::read_dir(tmp_dir.path())
            .expect("reads tmp_dir")
            .filter_map(Result::ok)
            .filter(|entry| entry.file_name().to_string_lossy().starts_with("avtb-grain-"))
            .collect();
        assert!(leaked.is_empty(), "leaked temp files: {leaked:?}");
    }
}
