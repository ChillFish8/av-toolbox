use av_toolbox_cubek::artcnn::{CnnPlan, Maps, Model, Network, Precision, scratch_sizes, warm_up};
use av_toolbox_cubek::testing::fresh_tune_config;
use av_toolbox_gpu::{BuildContext, BuildTask};

use super::body::r8f64;
use crate::support::{backend, empty};

#[test]
fn artcnn_warm_up_with_autotuning_populates_store() {
    struct Task;

    impl BuildTask for Task {
        type Output = ();

        fn run(self, build: &BuildContext) {
            let client = build.client();
            let config = fresh_tune_config("artcnn-warmup");
            let store_dir = config.store.clone().expect("temp store path");
            let plan = CnnPlan::from_config(client, config);
            let weights = r8f64();
            let network = Network::upload_model(client, Model::R8F64, &weights, Precision::F16)
                .expect("R8F64 uploads")
                .with_plan(plan);

            let sizes = scratch_sizes(&network, 16, 16, 16);
            let conv0 = empty(client, sizes.conv0_bytes);
            let first = empty(client, sizes.map_bytes);
            let second = empty(client, sizes.map_bytes);
            let third = empty(client, sizes.map_bytes);
            let maps = Maps {
                conv0: &conv0,
                first: &first,
                second: &second,
                third: &third,
            };

            let runs = warm_up(client, &network, 16, 16, true, 16, maps).expect("tuned warm_up succeeds");
            assert!(!runs.is_empty());
            assert!(store_dir.exists(), "tuning store directory was created");

            let _ = std::fs::remove_dir_all(store_dir);
        }
    }

    backend().build(Task);
}
