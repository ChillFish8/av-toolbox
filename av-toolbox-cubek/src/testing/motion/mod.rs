mod metrics;
mod reference;
mod synthetic;

pub use self::metrics::{Interlace, psnr, psnr_within, vector_accuracy, write_luma_y4m, write_y4m};
pub use self::reference::{
    ReferenceField,
    half_pel_sample,
    reference_chain_seed,
    reference_clip_pyramids,
    reference_compensate,
    reference_confidence,
    reference_covering_blocks,
    reference_downscale,
    reference_nlm_mc_warp,
    reference_pyramid,
    reference_refine_half_pel,
    reference_refine_seed,
    reference_search,
};
pub(crate) use self::reference::{covering_windows, scaled_vector};
#[expect(unused_imports, reason = "used by qtgmc testing module once ungated")]
pub(crate) use self::synthetic::render_at;
pub use self::synthetic::{MotionClip, motion_clips, normalised, object_mask, write_motion_inputs};
use crate::motion::{
    BlockGrid,
    ConfidenceScores,
    MotionEstimation,
    MotionSettings,
    WEIGHT_HALF,
    WEIGHT_MAX,
    WEIGHT_SHIFT,
    covered_area,
    sad_byte,
    simple_resize_tables,
};

/// The fields av-denoise wrote for one clip at one setting, each as little-endian bytes.
///
/// Each `.i32` file holds one field after another, two `i32` per block. Each `.f32` file holds one
/// confidence per block. The fixtures' README gives every file's frames.
pub struct SettingFixture {
    pub label: &'static str,
    pub settings: MotionSettings,
    pub refine_radius: u32,
    pub scores: ConfidenceScores,
    pub direct_1: &'static [u8],
    pub direct_2: &'static [u8],
    pub chained_2: &'static [u8],
    pub chained_back_2: &'static [u8],
    pub confidence_1: &'static [u8],
    pub confidence_chained_2: &'static [u8],
}

/// Everything av-denoise wrote for one of the [motion_clips], at commit `dcb9ad9`.
///
/// `pyramid_1` and `pyramid_2` hold levels 1 and 2 of every frame's pyramid, frame after frame.
pub struct MotionFixture {
    pub clip: &'static str,
    pub pyramid_1: &'static [u8],
    pub pyramid_2: &'static [u8],
    pub settings: [SettingFixture; 2],
}

/// The refine radius every chained fixture was written with.
const FIXTURE_REFINE_RADIUS: u32 = 2;

const BLK16: MotionSettings = MotionSettings {
    blksize: 16,
    overlap: 8,
    search_radius: 4,
    pyramid_levels: 2,
    pel: 1,
    estimation: MotionEstimation::Chained {
        refine_radius: FIXTURE_REFINE_RADIUS,
    },
};

const BLK8: MotionSettings = MotionSettings {
    blksize: 8,
    overlap: 4,
    search_radius: 2,
    pyramid_levels: 3,
    pel: 1,
    estimation: MotionEstimation::Chained {
        refine_radius: FIXTURE_REFINE_RADIUS,
    },
};

/// `sad_noise_floor(16, 3 / 255)` and `thsad(16, 1)` as av-denoise worked them out.
const BLK16_SCORES: ConfidenceScores = ConfidenceScores {
    noise_floor: f32::from_bits(0x40597f97),
    thsad: f32::from_bits(0x40a3d70a),
};

/// `sad_noise_floor(8, 3 / 255)` and `thsad(8, 1)` as av-denoise worked them out.
const BLK8_SCORES: ConfidenceScores = ConfidenceScores {
    noise_floor: f32::from_bits(0x3f597f97),
    thsad: f32::from_bits(0x3fa3d70a),
};

macro_rules! setting_fixture {
    ($clip:literal, $label:literal, $settings:expr, $scores:expr) => {
        SettingFixture {
            label: $label,
            settings: $settings,
            refine_radius: FIXTURE_REFINE_RADIUS,
            scores: $scores,
            direct_1: include_bytes!(concat!(
                "../fixtures/motion/outputs/",
                $clip,
                "/",
                $label,
                "/direct_1.i32"
            )),
            direct_2: include_bytes!(concat!(
                "../fixtures/motion/outputs/",
                $clip,
                "/",
                $label,
                "/direct_2.i32"
            )),
            chained_2: include_bytes!(concat!(
                "../fixtures/motion/outputs/",
                $clip,
                "/",
                $label,
                "/chained_2.i32"
            )),
            chained_back_2: include_bytes!(concat!(
                "../fixtures/motion/outputs/",
                $clip,
                "/",
                $label,
                "/chained_back_2.i32"
            )),
            confidence_1: include_bytes!(concat!(
                "../fixtures/motion/outputs/",
                $clip,
                "/",
                $label,
                "/confidence_1.f32"
            )),
            confidence_chained_2: include_bytes!(concat!(
                "../fixtures/motion/outputs/",
                $clip,
                "/",
                $label,
                "/confidence_chained_2.f32"
            )),
        }
    };
}

macro_rules! motion_fixture {
    ($clip:literal) => {
        MotionFixture {
            clip: $clip,
            pyramid_1: include_bytes!(concat!("../fixtures/motion/outputs/", $clip, "/pyramid_1.f32")),
            pyramid_2: include_bytes!(concat!("../fixtures/motion/outputs/", $clip, "/pyramid_2.f32")),
            settings: [
                setting_fixture!($clip, "blk16", BLK16, BLK16_SCORES),
                setting_fixture!($clip, "blk8", BLK8, BLK8_SCORES),
            ],
        }
    };
}

/// The fixtures of every one of the [motion_clips], in the same order.
pub const MOTION_FIXTURES: [MotionFixture; 6] = [
    motion_fixture!("pan_8"),
    motion_fixture!("pan_10"),
    motion_fixture!("objects_8"),
    motion_fixture!("noisy_8"),
    motion_fixture!("noisy_10"),
    motion_fixture!("cut_8"),
];

/// The little-endian `i32` values in `bytes`.
pub fn fixture_i32s(bytes: &[u8]) -> Vec<i32> {
    let (words, remainder) = bytes.as_chunks::<4>();
    assert!(
        remainder.is_empty(),
        "a fixture of i32 values has {} stray bytes",
        remainder.len()
    );

    words.iter().map(|word| i32::from_le_bytes(*word)).collect()
}

/// The little-endian `f32` values in `bytes`.
pub fn fixture_f32s(bytes: &[u8]) -> Vec<f32> {
    let (words, remainder) = bytes.as_chunks::<4>();
    assert!(
        remainder.is_empty(),
        "a fixture of f32 values has {} stray bytes",
        remainder.len()
    );

    words.iter().map(|word| f32::from_le_bytes(*word)).collect()
}

/// `(first × (max − weight) + second × weight + half) >> shift`, one of `SimpleResize`'s blends.
fn simple_blend(first: u32, second: u32, weight: u32) -> u32 {
    let first_weight = WEIGHT_MAX - weight;

    (first * first_weight + second * weight + WEIGHT_HALF) >> WEIGHT_SHIFT
}

/// MVTools' `Mask(kind=1)` of a field's `sads` on the CPU, mirroring [sad_mask](crate::motion::sad_mask).
///
/// The lines cited are vapoursynth-mvtools' `src/` at master.
///
/// - A `flagged` field is not usable, so every sample is `ysc = 0` (`MVMask.cpp` 193 to 200).
/// - Each block's SAD becomes a byte through `ByteNorm` with `dSADNormFactor = 4 × (1 / ml) / blksize²`
///   (`MVMask.cpp` 143 and 304, `MaskFun.cpp` 128 to 132). At `time = 100`, `MakeSADMaskTime` reads every
///   block's own SAD (`MaskFun.cpp` 135 to 159).
/// - The bytes are resized to the covered area, `nWidthB` by `nHeightB` (`MVMask.cpp` 309, 310 and 331),
///   through `InitTables` (`SimpleResize.cpp` 26 to 55). Each row blends two block rows into a byte, then
///   each sample blends two of those, both in fixed point with 14 bits of weight (`SimpleResize.cpp` 76 to
///   117, `SimpleResize.h` 27 to 31).
/// - Columns and rows past the covered area repeat its last column and row (`MVMask.cpp` 164 to 170).
///
/// A byte is stored as its value times `1 / 255`.
pub fn reference_sad_mask(
    sads: &[f32],
    grid: &BlockGrid,
    flagged: bool,
    ml: f32,
    (width, height): (usize, usize),
) -> Vec<f32> {
    if flagged {
        return vec![0.0; width * height];
    }

    let across = grid.across as usize;
    let down = grid.down as usize;
    let small_mask: Vec<u32> = sads.iter().map(|sad| sad_byte(*sad, ml, grid.blksize)).collect();

    let (covered_width, covered_height) = covered_area(grid);
    let (horizontal_offsets, horizontal_weights) = simple_resize_tables(covered_width, grid.across);
    let (vertical_offsets, vertical_weights) = simple_resize_tables(covered_height, grid.down);
    let (covered_width, covered_height) = (covered_width as usize, covered_height as usize);

    // A read clamped into the grid only moves one that weighs 0.
    let block_row = |offset: i32| offset.clamp(0, down as i32 - 1) as usize;
    let block_column = |offset: i32| offset.clamp(0, across as i32 - 1) as usize;

    let mut covered = vec![0u32; covered_width * covered_height];
    for y in 0..covered_height {
        let weight_bottom = vertical_weights[y];
        let first_row = block_row(vertical_offsets[y]);
        let second_row = block_row(vertical_offsets[y] + 1);

        let work: Vec<u32> = (0..across)
            .map(|x| {
                let top = small_mask[first_row * across + x];
                let bottom = small_mask[second_row * across + x];
                simple_blend(top, bottom, weight_bottom)
            })
            .collect();

        for x in 0..covered_width {
            let weight_right = horizontal_weights[x];
            let left = work[block_column(horizontal_offsets[x])];
            let right = work[block_column(horizontal_offsets[x] + 1)];

            covered[y * covered_width + x] = simple_blend(left, right, weight_right);
        }
    }

    let inverse_peak = 1.0f32 / 255.0;
    let mut output = Vec::with_capacity(width * height);
    for y in 0..height {
        let source_row = y.min(covered_height - 1);

        for x in 0..width {
            let source_column = x.min(covered_width - 1);
            let byte = covered[source_row * covered_width + source_column];

            output.push(byte as f32 * inverse_peak);
        }
    }

    output
}
