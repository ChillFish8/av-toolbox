#[cfg(target_arch = "spirv")]
use spirv_std::arch::{
    subgroup_ballot as spirv_subgroup_ballot,
    subgroup_f_add,
    subgroup_f_max,
    subgroup_f_min,
    subgroup_shuffle,
    subgroup_shuffle_xor,
};
use spirv_std::glam::UVec4;

/// Sums `value` across all active lanes of the subgroup.
#[inline(always)]
pub fn subgroup_sum_f32(value: f32) -> f32 {
    #[cfg(target_arch = "spirv")]
    {
        subgroup_f_add(value)
    }

    #[cfg(not(target_arch = "spirv"))]
    {
        value
    }
}

/// Returns the minimum `value` across all active lanes of the subgroup.
#[inline(always)]
pub fn subgroup_min_f32(value: f32) -> f32 {
    #[cfg(target_arch = "spirv")]
    {
        subgroup_f_min(value)
    }

    #[cfg(not(target_arch = "spirv"))]
    {
        value
    }
}

/// Returns the maximum `value` across all active lanes of the subgroup.
#[inline(always)]
pub fn subgroup_max_f32(value: f32) -> f32 {
    #[cfg(target_arch = "spirv")]
    {
        subgroup_f_max(value)
    }

    #[cfg(not(target_arch = "spirv"))]
    {
        value
    }
}

/// Reads `value` from the lane obtained by XORing the current lane with `mask`.
#[inline(always)]
pub fn subgroup_shuffle_xor_f32(value: f32, mask: u32) -> f32 {
    #[cfg(target_arch = "spirv")]
    {
        subgroup_shuffle_xor(value, mask)
    }

    #[cfg(not(target_arch = "spirv"))]
    {
        let _ = mask;
        value
    }
}

/// Reads `value` from `lane` in the current subgroup.
#[inline(always)]
pub fn subgroup_shuffle_f32(value: f32, lane: u32) -> f32 {
    #[cfg(target_arch = "spirv")]
    {
        subgroup_shuffle(value, lane)
    }

    #[cfg(not(target_arch = "spirv"))]
    {
        let _ = lane;
        value
    }
}

/// Collects `predicate` across active lanes of the subgroup into a 128-bit lane mask.
#[inline(always)]
pub fn subgroup_ballot(predicate: bool) -> UVec4 {
    #[cfg(target_arch = "spirv")]
    {
        spirv_subgroup_ballot(predicate)
    }

    #[cfg(not(target_arch = "spirv"))]
    {
        UVec4::new(u32::from(predicate), 0, 0, 0)
    }
}
