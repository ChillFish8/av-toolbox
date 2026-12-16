use av_toolbox_gpu::GpuClient;

use super::network::conv0_sample_bytes;
use crate::DevicePlane;
use crate::artcnn::{Maps, Network, run_region};
use crate::cnn::{CnnError, LayerRun, Precision, tiles};

/// How many bytes of scratch a tile may use.
pub const TILE_BUDGET: usize = 1 << 30;

/// The scratch buffers one tile needs, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScratchSizes {
    /// The size of the `first`, `second` and `third` feature maps.
    pub map_bytes: usize,
    /// The size of `conv0`, which the padded last layer also writes into.
    pub conv0_bytes: usize,
}

fn bytes_per_sample(features: u32, precision: Precision) -> usize {
    let value_bytes = precision.bytes();
    let map_bytes = 3 * features as usize * value_bytes;
    let conv0_bytes = conv0_sample_bytes(features, precision);
    map_bytes + conv0_bytes
}

fn largest_buffer_bytes_per_sample(features: u32, precision: Precision) -> usize {
    conv0_sample_bytes(features, precision)
}

/// The largest tile centre side whose haloed square fits `budget` bytes of scratch.
pub fn tile_side(
    features: u32,
    halo: u32,
    precision: Precision,
    budget: usize,
    max_allocation: usize,
) -> u32 {
    let per_sample = bytes_per_sample(features, precision);
    let largest_per_sample = largest_buffer_bytes_per_sample(features, precision);
    let budget_samples = budget / per_sample;
    let allocation_samples = max_allocation / largest_per_sample;
    let samples = budget_samples.min(allocation_samples);
    let haloed = samples.isqrt() as u32;
    let centre = haloed.saturating_sub(2 * halo);

    centre.max(1)
}

/// Whether a `width` by `height` frame runs as one tile within `budget` bytes of scratch.
pub fn fits_whole(
    features: u32,
    precision: Precision,
    width: u32,
    height: u32,
    budget: usize,
    max_allocation: usize,
) -> bool {
    let samples = width as usize * height as usize;
    let per_sample = bytes_per_sample(features, precision);
    let largest_per_sample = largest_buffer_bytes_per_sample(features, precision);
    let scratch_bytes = samples.checked_mul(per_sample);
    let largest_bytes = samples.checked_mul(largest_per_sample);

    match (scratch_bytes, largest_bytes) {
        (Some(scratch), Some(largest)) => scratch <= budget && largest <= max_allocation,
        _ => false,
    }
}

/// The scratch the largest region of a `width` by `height` frame needs, split into tiles of `tile`.
pub fn scratch_sizes(network: &Network, tile: u32, width: u32, height: u32) -> ScratchSizes {
    haloed_scratch(
        network.features(),
        network.halo(),
        network.precision(),
        tile,
        width,
        height,
    )
}

pub(crate) fn haloed_scratch(
    features: u32,
    halo: u32,
    precision: Precision,
    tile: u32,
    width: u32,
    height: u32,
) -> ScratchSizes {
    let haloed = tile + 2 * halo;
    let region_width = haloed.min(width) as usize;
    let region_height = haloed.min(height) as usize;
    let samples = region_width * region_height;
    let map_bytes = samples * features as usize * precision.bytes();
    let conv0_bytes = samples * conv0_sample_bytes(features, precision);

    ScratchSizes {
        map_bytes,
        conv0_bytes,
    }
}

/// Runs the network over the whole of `input`, divided by `peak`, one tile at a time.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a distinct input of the tiled pass"
)]
pub fn artcnn(
    client: &GpuClient,
    network: &Network,
    input: DevicePlane<'_>,
    peak: f32,
    rounded: bool,
    tile: u32,
    maps: Maps<'_>,
    output: DevicePlane<'_>,
) -> Result<(), CnnError> {
    run_tiles(client, network, input, peak, rounded, tile, maps, output)?;
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a distinct input of the tiled pass"
)]
fn run_tiles(
    client: &GpuClient,
    network: &Network,
    input: DevicePlane<'_>,
    peak: f32,
    rounded: bool,
    tile: u32,
    maps: Maps<'_>,
    output: DevicePlane<'_>,
) -> Result<Vec<LayerRun>, CnnError> {
    let width = input.width();
    let height = input.height();
    assert!(
        output.width() == width * 2 && output.height() == height * 2,
        "the output is not twice the input on each side"
    );

    let sizes = scratch_sizes(network, tile, width, height);
    let map_bytes = sizes.map_bytes as u64;
    let conv0_bytes = sizes.conv0_bytes as u64;
    for map in [maps.first, maps.second, maps.third] {
        assert!(
            map.bytes() >= map_bytes,
            "a map is smaller than the tile's scratch"
        );
    }

    assert!(
        maps.conv0.bytes() >= conv0_bytes,
        "conv0 is smaller than the tile's scratch"
    );

    let halo = network.halo();
    let list = tiles(width, height, tile, halo);
    let mut runs = Vec::new();

    for (region, core) in list {
        let tile_maps = Maps {
            conv0: maps.conv0,
            first: maps.first,
            second: maps.second,
            third: maps.third,
        };
        let region_runs = run_region(
            client, network, input, peak, rounded, region, core, tile_maps, output,
        )?;
        runs.extend(region_runs);
    }

    Ok(runs)
}

/// Runs one frame of zeros at the stage's size and waits for the device, compiling and tuning every kernel.
pub fn warm_up(
    client: &GpuClient,
    network: &Network,
    width: u32,
    height: u32,
    rounded: bool,
    tile: u32,
    maps: Maps<'_>,
) -> Result<Vec<LayerRun>, CnnError> {
    let samples = width as usize * height as usize;
    let zeros = vec![0.0f32; samples];
    let output_bytes = (samples * 4 * size_of::<f32>()) as u64;

    let input = client.upload(&zeros)?;
    let output = client.alloc(output_bytes.max(4))?;

    let input_plane = DevicePlane::whole(&input, width, height);
    let output_plane = DevicePlane::whole(&output, width * 2, height * 2);

    let runs = run_tiles(
        client,
        network,
        input_plane,
        1.0,
        rounded,
        tile,
        maps,
        output_plane,
    )?;
    client.sync()?;

    Ok(runs)
}
