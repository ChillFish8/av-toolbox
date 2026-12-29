use av_toolbox::{PipelineInput, PipelineSource};
use av_toolbox_graph::QueueEstimate;

#[test]
fn resample_chroma_before_nl4d_estimates_one_dedicated_gpu_head() {
    let text = r#"
[source.input]
type = "y4m/stdin"

[filter.chroma]
type = "resample/chroma"
inputs = ["input"]
args.subsampling = "4:4:4"

[filter.denoise]
type = "av-denoise/nl4d"
inputs = ["chroma"]
workers = 3

[sink.output]
type = "y4m/stdout"
inputs = ["denoise"]
"#;
    let input = PipelineInput::Text {
        name: "denoise-chroma.toml".to_owned(),
        text: text.to_owned(),
    };
    let source = PipelineSource::read(input, &[]).expect("loads pipeline");
    let pipeline = source.build().expect("builds pipeline");

    assert_eq!(
        pipeline.queue_estimate(),
        QueueEstimate {
            requested_queues: 3,
            widenable_gpu_heads: 1,
        }
    );
}

#[test]
fn explicit_single_worker_on_resample_chroma_stays_separate_in_queue_estimate() {
    let text = r#"
[source.input]
type = "y4m/stdin"

[filter.chroma]
type = "resample/chroma"
inputs = ["input"]
args.subsampling = "4:4:4"
workers = 1

[filter.denoise]
type = "av-denoise/nl4d"
inputs = ["chroma"]
workers = 3

[sink.output]
type = "y4m/stdout"
inputs = ["denoise"]
"#;
    let input = PipelineInput::Text {
        name: "denoise-chroma-pinned.toml".to_owned(),
        text: text.to_owned(),
    };
    let source = PipelineSource::read(input, &[]).expect("loads pipeline");
    let pipeline = source.build().expect("builds pipeline");

    assert_eq!(
        pipeline.queue_estimate(),
        QueueEstimate {
            requested_queues: 4,
            widenable_gpu_heads: 2,
        }
    );
}

#[cfg(all(unix, feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]
mod device {
    use std::collections::BTreeMap;
    use std::process::Command;

    use serde::Deserialize;

    #[derive(Deserialize)]
    struct ProfileWorkers {
        workers: BTreeMap<String, usize>,
    }

    fn text(bytes: &[u8]) -> String {
        String::from_utf8_lossy(bytes).into_owned()
    }

    fn y4m_420_stream(width: usize, height: usize, frames: usize) -> Vec<u8> {
        let mut bytes = Vec::new();
        let mut encoder = y4m::encode(width, height, y4m::Ratio::new(24, 1))
            .with_colorspace(y4m::Colorspace::C420)
            .write_header(&mut bytes)
            .expect("writes y4m header");

        let luma = vec![128u8; width * height];
        let chroma = vec![128u8; (width / 2) * (height / 2)];
        for _ in 0..frames {
            let frame = y4m::Frame::new([&luma, &chroma, &chroma], None);
            encoder.write_frame(&frame).expect("writes frame");
        }

        bytes
    }

    #[test]
    fn explain_with_profile_promotes_resample_chroma_into_widened_region() {
        let directory = tempfile::tempdir().expect("a temp dir");
        let input_path = directory.path().join("input.y4m");
        let output_path = directory.path().join("output.y4m");
        let pipeline_path = directory.path().join("pipeline.toml");
        let profile_path = directory.path().join("pipeline.profile.toml");

        let stream = y4m_420_stream(16, 16, 4);
        std::fs::write(&input_path, stream).expect("writes input");

        let input_str = input_path.to_str().expect("utf-8 path");
        let output_str = output_path.to_str().expect("utf-8 path");
        let pipeline = format!(
            r#"
[source.input]
type = "y4m/pipe"
args.path = "{input_str}"

[filter.chroma]
type = "resample/chroma"
inputs = ["input"]
args.subsampling = "4:4:4"

[filter.denoise]
type = "av-denoise/nl4d"
inputs = ["chroma"]

[sink.output]
type = "y4m/pipe"
inputs = ["denoise"]
args.path = "{output_str}"
"#
        );
        let profile = r#"
pipeline = "pipeline.toml"
device = "vulkan discrete:1"
frames = 4

[workers]
"filter.denoise" = 3
"#;
        std::fs::write(&pipeline_path, pipeline).expect("writes pipeline");
        std::fs::write(&profile_path, profile).expect("writes profile");

        let pipeline_str = pipeline_path.to_str().expect("utf-8 path");
        let profile_str = profile_path.to_str().expect("utf-8 path");
        let output = Command::new(env!("CARGO_BIN_EXE_av-toolbox"))
            .args([
                "--color",
                "never",
                "explain",
                pipeline_str,
                "--profile",
                profile_str,
            ])
            .output()
            .expect("the binary runs");
        let stderr = text(&output.stderr);
        let stdout = text(&output.stdout);

        assert!(output.status.success(), "{stderr}");
        let chroma_line = stdout
            .lines()
            .find(|line| line.contains("chroma"))
            .expect("chroma appears in explain output");
        let denoise_line = stdout
            .lines()
            .find(|line| line.contains("denoise"))
            .expect("denoise appears in explain output");

        assert!(chroma_line.contains("×3"), "{stdout}");
        assert!(denoise_line.contains("×3"), "{stdout}");
    }

    #[test]
    fn profile_persists_promoted_width_for_fast_chroma_filter() {
        let directory = tempfile::tempdir().expect("a temp dir");
        let input_path = directory.path().join("input.y4m");
        let pipeline_path = directory.path().join("pipeline.toml");
        let profile_path = directory.path().join("pipeline.profile.toml");

        let stream = y4m_420_stream(32, 32, 12);
        std::fs::write(&input_path, stream).expect("writes input");

        let input_str = input_path.to_str().expect("utf-8 path");
        let pipeline = format!(
            r#"
[source.input]
type = "y4m/pipe"
args.path = "{input_str}"

[filter.chroma]
type = "resample/chroma"
inputs = ["input"]
args.subsampling = "4:4:4"

[filter.denoise]
type = "av-denoise/nl4d"
inputs = ["chroma"]

[sink.output]
type = "y4m/stdout"
inputs = ["denoise"]
"#
        );
        std::fs::write(&pipeline_path, pipeline).expect("writes pipeline");

        let pipeline_str = pipeline_path.to_str().expect("utf-8 path");
        let profile_str = profile_path.to_str().expect("utf-8 path");
        let output = Command::new(env!("CARGO_BIN_EXE_av-toolbox"))
            .args([
                "--color",
                "never",
                "--tune",
                "off",
                "profile",
                pipeline_str,
                "--frames",
                "4",
                "--warmup",
                "2",
                "--max-workers",
                "3",
                "--output",
                profile_str,
            ])
            .output()
            .expect("the binary runs");
        let stderr = text(&output.stderr);

        assert!(output.status.success(), "{stderr}");

        let written = std::fs::read_to_string(&profile_path).expect("reads written profile");
        let parsed: ProfileWorkers = toml::from_str(&written).expect("parses written profile");

        assert_eq!(
            parsed.workers.get("filter.chroma"),
            parsed.workers.get("filter.denoise"),
            "{written}"
        );
    }
}
