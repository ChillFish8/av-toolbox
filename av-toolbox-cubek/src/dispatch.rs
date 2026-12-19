use av_toolbox_gpu::{
    BufferRange,
    GpuBuffer,
    GpuClient,
    GpuError,
    IndirectLaunch,
    KernelEntry,
    Launch,
    workgroups_1d,
    workgroups_2d,
    workgroups_3d,
};
use bytemuck::Pod;

const MAX_BINDINGS: usize = 16;

/// Dispatches `kernel` with raw push-constant bytes and explicit workgroup counts.
///
/// Returns cleanly without dispatching if any axis of `groups` is zero.
pub fn launch_raw(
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
pub fn row_stride_1d(elements: usize, workgroup_x: u32, max_workgroups: [u32; 3]) -> ([u32; 3], u32) {
    let groups = workgroups_1d(elements, workgroup_x, max_workgroups);
    let row_stride = groups[0].saturating_mul(workgroup_x);
    (groups, row_stride)
}

/// Dispatches a 1D kernel over `elements` work items.
pub fn launch_1d<P: Pod>(
    client: &GpuClient,
    kernel: &'static KernelEntry,
    spec: &[u32],
    push: &P,
    bindings: &[BufferRange<'_>],
    elements: usize,
) -> Result<(), GpuError> {
    let max_workgroups = client.properties().max_workgroups;
    let groups = workgroups_1d(elements, kernel.workgroup[0], max_workgroups);
    launch_groups(client, kernel, spec, push, bindings, groups)
}

/// Dispatches a 2D kernel over `width` by `height` work items.
pub fn launch_2d<P: Pod>(
    client: &GpuClient,
    kernel: &'static KernelEntry,
    spec: &[u32],
    push: &P,
    bindings: &[BufferRange<'_>],
    width: u32,
    height: u32,
) -> Result<(), GpuError> {
    let groups = workgroups_2d(width, height, kernel.workgroup);
    launch_groups(client, kernel, spec, push, bindings, groups)
}

/// Dispatches a 3D kernel over `width`, `height`, and `depth` work items.
#[expect(
    clippy::too_many_arguments,
    reason = "3D dispatch takes explicit width, height, and depth"
)]
pub fn launch_3d<P: Pod>(
    client: &GpuClient,
    kernel: &'static KernelEntry,
    spec: &[u32],
    push: &P,
    bindings: &[BufferRange<'_>],
    width: u32,
    height: u32,
    depth: u32,
) -> Result<(), GpuError> {
    let groups = workgroups_3d(width, height, depth, kernel.workgroup);
    launch_groups(client, kernel, spec, push, bindings, groups)
}

/// Dispatches `kernel` with typed push constants and explicit workgroup counts.
pub fn launch_groups<P: Pod>(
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

/// Dispatches `kernel` with raw push-constant bytes and workgroup counts from `indirect`.
pub fn launch_indirect_raw(
    client: &GpuClient,
    kernel: &'static KernelEntry,
    spec: &[u32],
    push: &[u8],
    bindings: &[BufferRange<'_>],
    indirect: &GpuBuffer,
    indirect_offset: u64,
) -> Result<(), GpuError> {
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
        let launch = IndirectLaunch {
            kernel,
            spec,
            push,
            bindings: &bindings[..required],
            indirect,
            indirect_offset,
        };
        return client.dispatch_indirect(&launch);
    }

    let dummy = client.dummy_buffer().whole();
    let mut padded = [dummy; MAX_BINDINGS];
    padded[..bindings.len()].copy_from_slice(bindings);

    let launch = IndirectLaunch {
        kernel,
        spec,
        push,
        bindings: &padded[..required],
        indirect,
        indirect_offset,
    };
    client.dispatch_indirect(&launch)
}

/// Dispatches `kernel` with typed push constants and workgroup counts from `indirect`.
pub fn launch_indirect<P: Pod>(
    client: &GpuClient,
    kernel: &'static KernelEntry,
    spec: &[u32],
    push: &P,
    bindings: &[BufferRange<'_>],
    indirect: &GpuBuffer,
    indirect_offset: u64,
) -> Result<(), GpuError> {
    let bytes = bytemuck::bytes_of(push);
    launch_indirect_raw(client, kernel, spec, bytes, bindings, indirect, indirect_offset)
}

#[cfg(test)]
mod tests {
    use super::row_stride_1d;

    #[test]
    fn row_stride_1d_matches_groups_x_times_workgroup() {
        let (empty_groups, empty_stride) = row_stride_1d(0, 256, [65535, 65535, 65535]);
        assert_eq!(empty_groups, [0, 0, 0]);
        assert_eq!(empty_stride, 0);

        let (small_groups, small_stride) = row_stride_1d(1000, 256, [65535, 65535, 65535]);
        assert_eq!(small_groups, [4, 1, 1]);
        assert_eq!(small_stride, 1024);

        let (spread_groups, spread_stride) = row_stride_1d(256 * 10, 256, [4, 4, 4]);
        assert_eq!(spread_groups, [4, 3, 1]);
        assert_eq!(spread_stride, 1024);
    }
}
