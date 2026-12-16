use spirv_std::arch::{IndexUnchecked, workgroup_memory_barrier_with_group_sync};
use spirv_std::glam::UVec3;
use spirv_std::spirv;

const REDUCE_UNITS: u32 = 64;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct SceneFlagPush {
    pub flag_index: u32,
    pub blocks: u32,
    pub thscd2: u32,
    pub threshold: f32,
}

#[spirv(compute(threads(64, 1, 1)))]
pub fn scene_flag(
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup)] partial: &mut [u32; 64],
    #[spirv(push_constant)] push: &SceneFlagPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] sads: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] flags: &mut [u32],
) {
    let unit = local_id.x;
    let mut changed = 0u32;
    let mut block = unit;
    while block < push.blocks {
        let sad = unsafe { *sads.index_unchecked(block as usize) };
        if sad > push.threshold {
            changed += 1;
        }
        block += REDUCE_UNITS;
    }

    unsafe {
        *partial.index_unchecked_mut(unit as usize) = changed;
    }
    workgroup_memory_barrier_with_group_sync();

    let mut stride = REDUCE_UNITS >> 1;
    while stride > 0 {
        if unit < stride {
            let current = unsafe { *partial.index_unchecked(unit as usize) };
            let other = unsafe { *partial.index_unchecked((unit + stride) as usize) };
            unsafe {
                *partial.index_unchecked_mut(unit as usize) = current + other;
            }
        }

        workgroup_memory_barrier_with_group_sync();
        stride >>= 1;
    }

    if unit == 0 {
        let total = unsafe { *partial.index_unchecked(0) };
        let flag = u32::from(total * 255 > push.thscd2 * push.blocks);
        unsafe {
            *flags.index_unchecked_mut(push.flag_index as usize) = flag;
        }
    }
}
