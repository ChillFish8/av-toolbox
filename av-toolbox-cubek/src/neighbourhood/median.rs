use av_toolbox_gpu::{GpuClient, GpuError};

use super::{NeighbourPlanes, PlanePush};
use crate::dispatch::launch_2d;
use crate::shaders::neighbourhood as nbhd_shaders;

/// Paeth's median network for 9 values, as pairs whose smaller value goes to the first index.
///
/// The median ends at [MEDIAN_OF_9_AT].
#[cfg(test)]
pub(super) const MEDIAN_OF_9: [(usize, usize); 19] = [
    (1, 2),
    (4, 5),
    (7, 8),
    (0, 1),
    (3, 4),
    (6, 7),
    (1, 2),
    (4, 5),
    (7, 8),
    (0, 3),
    (5, 8),
    (4, 7),
    (3, 6),
    (1, 4),
    (2, 5),
    (4, 7),
    (4, 2),
    (6, 4),
    (4, 2),
];

#[cfg(test)]
pub(super) const MEDIAN_OF_9_AT: usize = 4;

/// Devillard's `opt_med25` median network for 25 values, as pairs whose smaller value goes to the first index.
///
/// The median ends at [MEDIAN_OF_25_AT].
#[cfg(test)]
pub(super) const MEDIAN_OF_25: [(usize, usize); 99] = [
    (0, 1),
    (3, 4),
    (2, 4),
    (2, 3),
    (6, 7),
    (5, 7),
    (5, 6),
    (9, 10),
    (8, 10),
    (8, 9),
    (12, 13),
    (11, 13),
    (11, 12),
    (15, 16),
    (14, 16),
    (14, 15),
    (18, 19),
    (17, 19),
    (17, 18),
    (21, 22),
    (20, 22),
    (20, 21),
    (23, 24),
    (2, 5),
    (3, 6),
    (0, 6),
    (0, 3),
    (4, 7),
    (1, 7),
    (1, 4),
    (11, 14),
    (8, 14),
    (8, 11),
    (12, 15),
    (9, 15),
    (9, 12),
    (13, 16),
    (10, 16),
    (10, 13),
    (20, 23),
    (17, 23),
    (17, 20),
    (21, 24),
    (18, 24),
    (18, 21),
    (19, 22),
    (8, 17),
    (9, 18),
    (0, 18),
    (0, 9),
    (10, 19),
    (1, 19),
    (1, 10),
    (11, 20),
    (2, 20),
    (2, 11),
    (12, 21),
    (3, 21),
    (3, 12),
    (13, 22),
    (4, 22),
    (4, 13),
    (14, 23),
    (5, 23),
    (5, 14),
    (15, 24),
    (6, 24),
    (6, 15),
    (7, 16),
    (7, 19),
    (13, 21),
    (15, 23),
    (7, 13),
    (7, 15),
    (1, 9),
    (3, 11),
    (5, 17),
    (11, 17),
    (9, 17),
    (4, 10),
    (6, 12),
    (7, 14),
    (4, 6),
    (4, 7),
    (12, 14),
    (10, 14),
    (6, 7),
    (10, 12),
    (6, 10),
    (6, 17),
    (12, 17),
    (7, 17),
    (7, 10),
    (12, 18),
    (7, 12),
    (10, 18),
    (12, 20),
    (10, 20),
    (10, 12),
];

#[cfg(test)]
pub(super) const MEDIAN_OF_25_AT: usize = 12;

/// Forgetful selection over 49 values, as pairs whose smaller value goes to the first index.
///
/// The median ends at [MEDIAN_OF_49_AT].
#[cfg(test)]
pub(super) const MEDIAN_OF_49: [(usize, usize); 624] = forgetful_selection_of_49();

#[cfg(test)]
pub(super) const MEDIAN_OF_49_AT: usize = 48;

#[cfg(test)]
const fn forgetful_selection_of_49() -> [(usize, usize); 624] {
    let mut pairs = [(0usize, 0usize); 624];
    let mut written = 0;
    let mut start = 0;
    let mut end = 26;
    let mut finished = false;

    while !finished {
        let mut index = start + 1;
        while index < end {
            pairs[written] = (start, index);
            written += 1;
            index += 1;
        }

        let mut index = start + 2;
        while index < end {
            pairs[written] = (index, start + 1);
            written += 1;
            index += 1;
        }

        start += 2;
        if end == 49 {
            finished = true;
        } else {
            end += 1;
        }
    }

    assert!(written == 624 && start == MEDIAN_OF_49_AT);

    pairs
}

/// Writes the median of each sample's square window reaching `radius` samples each side.
///
/// `radius` is 1, 2 or 3, for a 3x3, 5x5 or 7x7 window.
pub fn median(client: &GpuClient, planes: NeighbourPlanes<'_>, radius: u32) -> Result<(), GpuError> {
    let kernel = match radius {
        1 => &nbhd_shaders::MEDIAN_3X3,
        2 => &nbhd_shaders::MEDIAN_5X5,
        3 => &nbhd_shaders::MEDIAN_7X7,
        _ => panic!("radius is 1, 2 or 3"),
    };

    let width = planes.input.width();
    let height = planes.input.height();
    let push = PlanePush { width, height };
    let bindings = [planes.input.range(), planes.output.range()];

    launch_2d(client, kernel, &[], &push, &bindings, width, height)
}
