use av_toolbox_gpu::GpuClient;

use super::network::ALIGNMENT;
use crate::DevicePlane;
use crate::cnn::{CnnError, LayerRun, Precision, tiles};
use crate::dpir::{Dpir, DpirMaps, DpirPlanes, Placement, level_bytes, run_region};
use crate::plane::{are_distinct, assert_plane};

/// How many bytes of scratch one region's pass may use.
pub const DPIR_BUDGET: usize = 4 << 30;

/// How far each tile's region reaches past its core on every side.
pub const OVERLAP: u32 = 16;

/// The strength [warm_up](crate::dpir::warm_up) runs at.
const WARM_UP_STRENGTH: f32 = 10.0;

/// How a plane of `width` by `height` is padded to multiples of 8: the padded size and the padding before it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Padded {
    pub width: u32,
    pub height: u32,
    pub left: u32,
    pub top: u32,
}

impl Padded {
    /// Grows each side by the samples it lacks of a multiple of 8, half of them (rounded down) before it.
    pub fn of(width: u32, height: u32) -> Padded {
        let (padded_width, left) = padded_side(width);
        let (padded_height, top) = padded_side(height);

        Padded {
            width: padded_width,
            height: padded_height,
            left,
            top,
        }
    }
}

fn padded_side(length: u32) -> (u32, u32) {
    let padding = (ALIGNMENT - length % ALIGNMENT) % ALIGNMENT;
    (length + padding, padding / 2)
}

/// The scratch one region's pass needs, in bytes, and the tile the frame is split into.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScratchSizes {
    /// The size of each of the four maps of each level.
    pub level_bytes: [usize; 4],
    /// The side of each tile's core.
    pub tile: u32,
}

impl ScratchSizes {
    fn total_bytes(&self) -> usize {
        let maps: usize = self.level_bytes.iter().sum();
        4 * maps
    }

    fn largest_bytes(&self) -> usize {
        self.level_bytes[0]
    }

    fn fits(&self, allocation_limit: usize) -> bool {
        self.total_bytes() <= DPIR_BUDGET && self.largest_bytes() <= allocation_limit
    }
}

/// The scratch a `width` by `height` frame needs, and the tile it runs in.
pub fn scratch_sizes(precision: Precision, width: u32, height: u32, max_allocation: usize) -> ScratchSizes {
    let padded = Padded::of(width, height);
    let longer = padded.width.max(padded.height);
    let allocation_limit = match max_allocation {
        0 => usize::MAX,
        limit => limit,
    };

    let whole = tile_sizes(precision, width, height, longer);
    if whole.fits(allocation_limit) {
        return whole;
    }

    let mut tile = longer.saturating_sub(ALIGNMENT);
    while tile > ALIGNMENT {
        let sizes = tile_sizes(precision, width, height, tile);
        if sizes.fits(allocation_limit) {
            return sizes;
        }
        tile -= ALIGNMENT;
    }

    tile_sizes(precision, width, height, ALIGNMENT)
}

/// The scratch the largest region of a `width` by `height` frame needs, split into tiles of `tile`.
pub fn tile_sizes(precision: Precision, width: u32, height: u32, tile: u32) -> ScratchSizes {
    let padded = Padded::of(width, height);
    let region = tile + 2 * OVERLAP;
    let region_width = region.min(padded.width);
    let region_height = region.min(padded.height);
    let level_bytes = level_bytes(precision, region_width, region_height);

    ScratchSizes { level_bytes, tile }
}

/// Deblocks every input plane into its output plane, one tile at a time.
pub fn deblock(
    client: &GpuClient,
    dpir: &Dpir,
    planes: DpirPlanes<'_>,
    strength: f32,
    peak: f32,
    tile: u32,
    maps: DpirMaps<'_>,
) -> Result<Vec<LayerRun>, CnnError> {
    let (width, height) = check_planes(dpir, &planes);
    debug_assert!(
        outputs_are_apart(&planes),
        "an output plane shares a buffer with an input plane, which later tiles read past their core"
    );

    assert!(
        (0.0..=255.0).contains(&strength),
        "the strength {strength} is not between 0 and 255"
    );
    assert!(
        peak.is_finite() && peak > 0.0,
        "the peak {peak} is not a finite value above 0"
    );
    assert!(
        tile >= ALIGNMENT && tile.is_multiple_of(ALIGNMENT),
        "the tile {tile} is not a multiple of 8"
    );

    let padded = Padded::of(width, height);
    let list = tiles(padded.width, padded.height, tile, OVERLAP);
    let mut runs = Vec::new();

    for (region, core) in list {
        let placement = Placement {
            region,
            left: padded.left,
            top: padded.top,
        };
        let region_runs = run_region(client, dpir, &planes, strength, peak, placement, core, maps)?;
        runs.extend(region_runs);
    }

    Ok(runs)
}

fn check_planes(dpir: &Dpir, planes: &DpirPlanes<'_>) -> (u32, u32) {
    let channels = dpir.variant().image_channels() as usize;
    assert!(
        planes.inputs.len() == channels && planes.outputs.len() == channels,
        "the network takes {channels} input and output planes"
    );

    let width = planes.inputs[0].width();
    let height = planes.inputs[0].height();

    for input in planes.inputs {
        assert_plane(input, width, height, "input");
    }

    for output in planes.outputs {
        assert_plane(output, width, height, "output");
    }

    (width, height)
}

fn outputs_are_apart(planes: &DpirPlanes<'_>) -> bool {
    for output in planes.outputs {
        for input in planes.inputs {
            let pair = [output.range(), input.range()];
            if !are_distinct(&pair) {
                return false;
            }
        }
    }

    true
}

/// Deblocks one frame of zeros at the stage's size and waits for the device, compiling and tuning every kernel.
pub fn warm_up(
    client: &GpuClient,
    dpir: &Dpir,
    width: u32,
    height: u32,
    tile: u32,
    maps: DpirMaps<'_>,
) -> Result<Vec<LayerRun>, CnnError> {
    let channels = dpir.variant().image_channels() as usize;
    let samples = width as usize * height as usize;
    let zeros = vec![0.0f32; samples];
    let output_bytes = (samples * size_of::<f32>()) as u64;

    let input = client.upload(&zeros)?;
    let mut outputs = Vec::with_capacity(channels);
    for _ in 0..channels {
        outputs.push(client.alloc(output_bytes.max(4))?);
    }

    let input_plane = DevicePlane::whole(&input, width, height);
    let inputs = vec![input_plane; channels];
    let output_planes: Vec<_> = outputs
        .iter()
        .map(|output| DevicePlane::whole(output, width, height))
        .collect();
    let planes = DpirPlanes {
        inputs: &inputs,
        outputs: &output_planes,
    };

    let runs = deblock(client, dpir, planes, WARM_UP_STRENGTH, 1.0, tile, maps)?;
    client.sync()?;

    Ok(runs)
}
