use av_toolbox_gpu::{GpuClient, GpuError};
use bytemuck::{Pod, Zeroable};

use super::FieldPass;
use crate::aa::row_groups;
use crate::dispatch::launch_groups;
use crate::shaders::aa::EEDI3_PATH_KERNEL;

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

    launch_groups(client, &EEDI3_PATH_KERNEL, &[masked], &push, &bindings, groups)
}
