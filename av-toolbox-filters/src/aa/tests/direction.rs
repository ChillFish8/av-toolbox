#[cfg(all(feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]
use std::cell::RefCell;

#[cfg(all(feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]
use av_toolbox_cubek::DevicePlane;
#[cfg(all(feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]
use av_toolbox_gpu::{Backend, BuildContext, BuildTask, FrameContext, GpuError, test_device};

#[cfg(all(feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]
use crate::aa::direction::FieldPass;
#[cfg(all(feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]
use crate::scratch::Scratch;

/// A field pass that only records the offset and output buffer ID of each run.
#[cfg(all(feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]
#[derive(Default)]
struct RecordingPass {
    runs: RefCell<Vec<(u32, u64)>>,
}

#[cfg(all(feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]
impl FieldPass for RecordingPass {
    fn run(
        &self,
        _context: &FrameContext,
        _input: DevicePlane<'_>,
        output: DevicePlane<'_>,
        offset: u32,
    ) -> Result<(), GpuError> {
        let buffer_id = output.range().buffer.id();

        let mut runs = self.runs.borrow_mut();
        runs.push((offset, buffer_id));
        Ok(())
    }
}

#[cfg(all(feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]
struct RunBothCheck;

#[cfg(all(feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]
impl BuildTask for RunBothCheck {
    type Output = (Vec<(u32, u64)>, u64, u64);

    fn run(self, build: &BuildContext) -> Self::Output {
        let context = build.frame_context();
        let input = Scratch::new::<f32>(&context, 8, 8);
        let even = Scratch::new::<f32>(&context, 8, 8);
        let odd = Scratch::new::<f32>(&context, 8, 8);
        let input_plane = input.plane();
        let even_plane = even.plane();
        let odd_plane = odd.plane();

        let pass = RecordingPass::default();
        pass.run_both(&context, input_plane, even_plane, odd_plane)
            .expect("recording pass succeeds");

        let even_id = even_plane.range().buffer.id();
        let odd_id = odd_plane.range().buffer.id();
        (pass.runs.into_inner(), even_id, odd_id)
    }
}

#[cfg(all(feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]
#[test]
fn the_default_run_both_runs_each_parity_in_turn() {
    let backend = Backend::open_default(test_device()).expect("a backend should open");
    let (runs, even_id, odd_id) = backend.build(RunBothCheck);

    assert_eq!(runs, [(0, even_id), (1, odd_id)]);
}
