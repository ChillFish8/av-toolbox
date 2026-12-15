use av_toolbox_gpu::{GpuBuffer, GpuClient};

use crate::DevicePlane;
use crate::cnn::{
    Activation,
    CnnError,
    CnnPlan,
    ConvLayer,
    Epilogue,
    Finish,
    LayerMaps,
    LayerRun,
    PaddedLastLayer,
    Precision,
    Region,
    Stride,
    StridedLayer,
    run_layer,
    run_strided,
    upload_encoded,
};
use crate::dpir::{HeadLayer, LayerKind, Placement, Variant, WIDTHS, Weights, head, tail, write_out};
use crate::plane::are_distinct;

/// How many ResBlocks run in a row at each level.
const BLOCKS: usize = 4;

/// The deepest of the four levels.
const DEEPEST: usize = 3;

/// The multiple of 8 a region's sides must be, so each of the three halvings is exact.
pub(super) const ALIGNMENT: u32 = 8;

/// A DRUNet deblocking network's weights on the device and its body-convolution autotune plan.
pub struct Dpir {
    variant: Variant,
    precision: Precision,
    head: HeadLayer,
    convolutions: Vec<ConvLayer>,
    downs: Vec<GpuBuffer>,
    ups: Vec<GpuBuffer>,
    tail: PaddedLastLayer,
    plan: CnnPlan,
}

impl Dpir {
    /// Uploads `weights` in `precision`'s type.
    pub fn upload(client: &GpuClient, weights: &Weights, precision: Precision) -> Self {
        let layers = weights.layers();
        let last = layers.len() - 1;
        let head = HeadLayer::upload(client, &layers[0], precision).expect("GPU head upload succeeds");
        let mut convolutions = Vec::new();
        let mut downs = Vec::new();
        let mut ups = Vec::new();

        for layer in &layers[1..last] {
            match layer.kind {
                LayerKind::Conv => {
                    let uploaded =
                        ConvLayer::upload(client, &layer.values, None, layer.in_channels, precision, false)
                            .expect("GPU conv upload succeeds");
                    convolutions.push(uploaded);
                },
                LayerKind::Down => {
                    let matrix = upload_encoded(client, &layer.values, precision)
                        .expect("GPU down matrix upload succeeds");
                    downs.push(matrix);
                },
                LayerKind::Up => {
                    let matrix = upload_encoded(client, &layer.values, precision)
                        .expect("GPU up matrix upload succeeds");
                    ups.push(matrix);
                },
            }
        }

        let variant = weights.variant();
        let image_channels = variant.image_channels();
        let tail = PaddedLastLayer::upload(
            client,
            &layers[last].values,
            None,
            WIDTHS[0],
            image_channels,
            precision,
        )
        .expect("GPU tail upload succeeds");

        Self {
            variant,
            precision,
            head,
            convolutions,
            downs,
            ups,
            tail,
            plan: CnnPlan::baseline(),
        }
    }

    /// Returns this network using `plan` to select body-convolution candidates.
    pub fn with_plan(self, plan: CnnPlan) -> Self {
        Self { plan, ..self }
    }

    pub fn variant(&self) -> Variant {
        self.variant
    }

    pub fn precision(&self) -> Precision {
        self.precision
    }

    pub fn plan(&self) -> &CnnPlan {
        &self.plan
    }
}

/// The planes a forward pass reads and writes, one of each per image channel, all the same size.
#[derive(Clone, Copy)]
pub struct DpirPlanes<'a> {
    pub inputs: &'a [DevicePlane<'a>],
    pub outputs: &'a [DevicePlane<'a>],
}

/// The feature maps one region's forward pass works in, four of each level's size.
#[derive(Clone, Copy)]
pub struct DpirMaps<'a> {
    pub levels: [[&'a GpuBuffer; 4]; 4],
}

/// The bytes one map of each level takes for a `width` by `height` region.
pub fn level_bytes(precision: Precision, width: u32, height: u32) -> [usize; 4] {
    std::array::from_fn(|level| {
        let samples = (width as usize >> level) * (height as usize >> level);
        samples * WIDTHS[level] as usize * precision.bytes()
    })
}

/// Runs the network over the placement's region of `planes`, and writes `core` of its output.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a distinct input of the forward pass"
)]
pub fn run_region(
    client: &GpuClient,
    dpir: &Dpir,
    planes: &DpirPlanes<'_>,
    strength: f32,
    peak: f32,
    placement: Placement,
    core: Region,
    maps: DpirMaps<'_>,
) -> Result<Vec<LayerRun>, CnnError> {
    let region = placement.region;
    check_maps(dpir.precision, region, maps);

    let [first_skip, first_spare, ..] = maps.levels[0];
    head(
        client,
        &dpir.head,
        planes.inputs,
        peak,
        strength,
        placement,
        first_skip,
    )?;

    let mut pass = Pass {
        client,
        dpir,
        levels: maps.levels,
        region,
        runs: Vec::new(),
    };
    let mut state = first_skip;

    for level in 0..DEEPEST {
        state = pass.blocks(level, state, None)?;
        state = pass.down(level, state)?;
    }

    let [deepest_skip, ..] = maps.levels[DEEPEST];
    state = pass.blocks(DEEPEST, state, Some(deepest_skip))?;

    for level in (0..DEEPEST).rev() {
        state = pass.up(level, state)?;

        let [level_skip, ..] = maps.levels[level];
        state = pass.blocks(level, state, Some(level_skip))?;
    }

    tail(client, &dpir.tail, state, region, first_spare)?;

    let channels = dpir.variant.image_channels();
    write_out(
        client,
        first_spare,
        placement,
        core,
        channels,
        peak,
        planes.outputs,
    )?;

    Ok(pass.runs)
}

fn check_maps(precision: Precision, region: Region, maps: DpirMaps<'_>) {
    let aligned = region.width.is_multiple_of(ALIGNMENT) && region.height.is_multiple_of(ALIGNMENT);
    assert!(
        aligned && region.samples() > 0,
        "the region's sides are not multiples of 8"
    );

    let every_range: Vec<_> = maps.levels.iter().flatten().map(|buf| buf.whole()).collect();
    debug_assert!(are_distinct(&every_range), "two of the maps are the same buffer");

    let bytes = level_bytes(precision, region.width, region.height);
    for (level, level_maps) in maps.levels.iter().enumerate() {
        for map in level_maps {
            assert!(
                map.bytes() >= bytes[level] as u64,
                "level {level} map is smaller than {} bytes",
                bytes[level]
            );
        }
    }
}

struct Pass<'a> {
    client: &'a GpuClient,
    dpir: &'a Dpir,
    levels: [[&'a GpuBuffer; 4]; 4],
    region: Region,
    runs: Vec<LayerRun>,
}

impl<'a> Pass<'a> {
    fn level_region(&self, level: usize) -> Region {
        Region {
            x: self.region.x >> level,
            y: self.region.y >> level,
            width: self.region.width >> level,
            height: self.region.height >> level,
        }
    }

    fn blocks(
        &mut self,
        level: usize,
        state: &'a GpuBuffer,
        skip: Option<&'a GpuBuffer>,
    ) -> Result<&'a GpuBuffer, CnnError> {
        let mut state = state;

        for block in 0..BLOCKS {
            let last = block + 1 == BLOCKS;
            let block_skip = skip.filter(|_| last);
            state = self.block(level, state, block_skip)?;
        }

        Ok(state)
    }

    fn block(
        &mut self,
        level: usize,
        state: &'a GpuBuffer,
        skip: Option<&'a GpuBuffer>,
    ) -> Result<&'a GpuBuffer, CnnError> {
        let [_, spare, first_choice, second_choice] = self.levels[level];
        let output = if std::ptr::eq(state, first_choice) {
            second_choice
        } else {
            first_choice
        };
        let activated = Finish {
            activation: Activation::Relu,
            residual: None,
            skip: None,
        };
        let joined = Finish {
            activation: Activation::None,
            residual: Some(state),
            skip,
        };
        let joined_epilogue = match skip {
            Some(_) => Epilogue::ResidualSkip,
            None => Epilogue::Residual,
        };

        self.convolve(level, state, spare, activated, Epilogue::Relu)?;
        self.convolve(level, spare, output, joined, joined_epilogue)?;

        Ok(output)
    }

    fn convolve(
        &mut self,
        level: usize,
        input: &GpuBuffer,
        output: &GpuBuffer,
        finish: Finish<'_>,
        epilogue: Epilogue,
    ) -> Result<(), CnnError> {
        let layer = &self.dpir.convolutions[self.runs.len()];
        let region = self.level_region(level);
        let maps = LayerMaps { input, output };

        let run = run_layer(
            self.client,
            self.dpir.plan(),
            layer,
            maps,
            region,
            finish,
            epilogue,
        )?;
        self.runs.push(run);

        Ok(())
    }

    fn down(&mut self, level: usize, state: &'a GpuBuffer) -> Result<&'a GpuBuffer, CnnError> {
        let [next_skip, ..] = self.levels[level + 1];
        let region = self.level_region(level);
        let layer = StridedLayer {
            input: state,
            weights: &self.dpir.downs[level],
            output: next_skip,
            width: region.width,
            height: region.height,
            channels: WIDTHS[level],
            precision: self.dpir.precision,
            stride: Stride::Down,
        };
        run_strided(self.client, &layer)?;

        Ok(next_skip)
    }

    fn up(&mut self, level: usize, state: &'a GpuBuffer) -> Result<&'a GpuBuffer, CnnError> {
        let deeper = level + 1;
        let [_, _, output, _] = self.levels[level];
        let deeper_region = self.level_region(deeper);
        let layer = StridedLayer {
            input: state,
            weights: &self.dpir.ups[DEEPEST - deeper],
            output,
            width: deeper_region.width,
            height: deeper_region.height,
            channels: WIDTHS[deeper],
            precision: self.dpir.precision,
            stride: Stride::Up,
        };
        run_strided(self.client, &layer)?;

        Ok(output)
    }
}
