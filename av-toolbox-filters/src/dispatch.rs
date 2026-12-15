use av_toolbox_core::StageError;
use av_toolbox_gpu::{BufferRange, GpuClient, GpuError, KernelEntry, Launch, workgroups_1d};
use bytemuck::Pod;

const MAX_BINDINGS: usize = 16;

/// Wraps a GPU dispatch failure as a stage error naming `stage`.
pub(crate) fn gpu_error(stage: &str, error: GpuError) -> StageError {
    let message = format!("{stage} GPU execution failed");
    StageError::with_source(message, error)
}

/// Reads `range` from `client` into a vector of `T` values.
pub(crate) fn read_range<T: Pod>(client: &GpuClient, range: BufferRange<'_>) -> Result<Vec<T>, GpuError> {
    let pending = client.read_async_batch(&[range])?;
    let slices = pending.finish_bytes()?;

    Ok(bytemuck::pod_collect_to_vec(&slices[0]))
}

/// Dispatches `kernel` with raw push-constant bytes and explicit workgroup counts.
///
/// Returns cleanly without dispatching if any axis of `groups` is zero.
pub(crate) fn launch_raw(
    client: &GpuClient,
    kernel: &'static KernelEntry,
    spec: &[u32],
    push: &[u8],
    bindings: &[BufferRange<'_>],
    groups: [u32; 3],
) -> Result<(), GpuError> {
    if groups.contains(&0) {
        return Ok(());
    }

    debug_assert_eq!(
        push.len(),
        kernel.push_bytes as usize,
        "push constant size mismatch for {}",
        kernel.name,
    );
    debug_assert!(
        bindings.len() <= MAX_BINDINGS,
        "too many bindings ({}) for {}",
        bindings.len(),
        kernel.name,
    );

    let required = kernel.binding_slots() as usize;
    if bindings.len() >= required {
        let launch = Launch {
            kernel,
            spec,
            push,
            bindings: &bindings[..required],
            groups,
        };
        return client.dispatch(&launch);
    }

    let dummy = client.dummy_buffer().whole();
    let mut padded = [dummy; MAX_BINDINGS];
    padded[..bindings.len()].copy_from_slice(bindings);

    let launch = Launch {
        kernel,
        spec,
        push,
        bindings: &padded[..required],
        groups,
    };
    client.dispatch(&launch)
}

/// Computes 1D workgroup counts and the corresponding `row_stride` (`groups[0] * workgroup_x`).
pub(crate) fn row_stride_1d(elements: usize, workgroup_x: u32, max_workgroups: [u32; 3]) -> ([u32; 3], u32) {
    let groups = workgroups_1d(elements, workgroup_x, max_workgroups);
    let row_stride = groups[0].saturating_mul(workgroup_x);
    (groups, row_stride)
}

/// Dispatches `kernel` with typed push constants and explicit workgroup counts.
pub(crate) fn launch_groups<P: Pod>(
    client: &GpuClient,
    kernel: &'static KernelEntry,
    spec: &[u32],
    push: &P,
    bindings: &[BufferRange<'_>],
    groups: [u32; 3],
) -> Result<(), GpuError> {
    let bytes = bytemuck::bytes_of(push);
    launch_raw(client, kernel, spec, bytes, bindings, groups)
}
