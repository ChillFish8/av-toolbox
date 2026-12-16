use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::FieldPass;
use crate::aa::row_groups;
use crate::dispatch::launch_groups;
use crate::shaders::aa::{EEDI3_PATH_BOTH_TILED_KERNEL, EEDI3_PATH_KERNEL, EEDI3_PATH_TILED_KERNEL};
#[cfg(feature = "vulkan")]
use crate::shaders::aa::{
    EEDI3_PATH_BOTH_W64_KERNEL,
    EEDI3_PATH_BOTH_W64_U8_KERNEL,
    EEDI3_PATH_W64_KERNEL,
    EEDI3_PATH_W64_U8_KERNEL,
};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PathPush {
    rows: u32,
    row_stride: u32,
    width: u32,
    groups: u32,
    active_words: u32,
    height: u32,
    first_rebuilt: u32,
    mdis: u32,
    nrad: u32,
    alpha3: f32,
    beta: f32,
    vertical: f32,
    gamma: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PathBothPush {
    rows: u32,
    row_stride: u32,
    width: u32,
    groups: u32,
    active_words: u32,
    height: u32,
    first_rebuilt: u32,
    mdis: u32,
    nrad: u32,
    alpha3: f32,
    beta: f32,
    vertical: f32,
    gamma: f32,
    other_first_rebuilt: u32,
}

#[cfg(feature = "vulkan")]
fn supports_subgroup_size_64(client: &GpuClient) -> bool {
    let properties = client.properties();
    if let Some(sizes) = properties.pinnable_subgroup_sizes {
        return sizes.min <= 64 && sizes.max >= 64;
    }

    properties.subgroup_size == 64
}

pub(super) fn search_paths(client: &GpuClient, pass: &FieldPass<'_>) -> Result<(), GpuError> {
    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_groups(pass.rows, max_workgroups);
    let weights = pass.settings.weights;
    let mask = pass.mask_plane();
    let masked = u32::from(pass.mclip.is_some());

    let push = PathPush {
        rows: pass.rows,
        row_stride,
        width: pass.width,
        groups: pass.groups(),
        active_words: pass.active_words(),
        height: pass.height,
        first_rebuilt: pass.first_rebuilt,
        mdis: pass.settings.mdis,
        nrad: pass.settings.nrad,
        alpha3: weights.alpha3,
        beta: weights.beta,
        vertical: weights.vertical,
        gamma: weights.gamma,
    };
    let bindings = [
        pass.input.range(),
        mask.range(),
        pass.scratch.lenders.whole(),
        pass.scratch.backpointers.whole(),
    ];

    let span = 2 * pass.settings.mdis + 1;
    let kernel = if span <= 64 {
        #[cfg(feature = "vulkan")]
        {
            if supports_subgroup_size_64(client) {
                if pass.settings.peak <= 255 {
                    &EEDI3_PATH_W64_U8_KERNEL
                } else {
                    &EEDI3_PATH_W64_KERNEL
                }
            } else {
                &EEDI3_PATH_TILED_KERNEL
            }
        }

        #[cfg(not(feature = "vulkan"))]
        {
            &EEDI3_PATH_TILED_KERNEL
        }
    } else {
        &EEDI3_PATH_KERNEL
    };

    launch_groups(client, kernel, &[masked], &push, &bindings, groups)
}

pub(super) fn search_paths_both(
    client: &GpuClient,
    pass: &FieldPass<'_>,
    other: &FieldPass<'_>,
) -> Result<(), GpuError> {
    let span = 2 * pass.settings.mdis + 1;
    if span > 64 {
        search_paths(client, pass)?;
        return search_paths(client, other);
    }

    let max_workgroups = client.properties().max_workgroups;
    let (groups, row_stride) = row_groups(2 * pass.rows, max_workgroups);
    let weights = pass.settings.weights;
    let mask = pass.mask_plane();
    let masked = u32::from(pass.mclip.is_some());

    let push = PathBothPush {
        rows: pass.rows,
        row_stride,
        width: pass.width,
        groups: pass.groups(),
        active_words: pass.active_words(),
        height: pass.height,
        first_rebuilt: pass.first_rebuilt,
        mdis: pass.settings.mdis,
        nrad: pass.settings.nrad,
        alpha3: weights.alpha3,
        beta: weights.beta,
        vertical: weights.vertical,
        gamma: weights.gamma,
        other_first_rebuilt: other.first_rebuilt,
    };
    let bindings = [
        pass.input.range(),
        mask.range(),
        pass.scratch.lenders.whole(),
        pass.scratch.backpointers.whole(),
        other.scratch.lenders.whole(),
        other.scratch.backpointers.whole(),
    ];

    let kernel = {
        #[cfg(feature = "vulkan")]
        {
            if supports_subgroup_size_64(client) {
                if pass.settings.peak <= 255 {
                    &EEDI3_PATH_BOTH_W64_U8_KERNEL
                } else {
                    &EEDI3_PATH_BOTH_W64_KERNEL
                }
            } else {
                &EEDI3_PATH_BOTH_TILED_KERNEL
            }
        }

        #[cfg(not(feature = "vulkan"))]
        {
            &EEDI3_PATH_BOTH_TILED_KERNEL
        }
    };

    launch_groups(client, kernel, &[masked], &push, &bindings, groups)
}
