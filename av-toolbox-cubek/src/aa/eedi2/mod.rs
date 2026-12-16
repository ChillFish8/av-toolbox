mod directions;
mod fill;
mod lattice;
mod masks;

use av_toolbox_gpu::{BufferRange, GpuBuffer, GpuClient, GpuError};

#[cfg(any(test, feature = "test-support"))]
pub use self::fill::eedi2_fill_round;
use crate::DevicePlane;
use crate::plane::{assert_holds, assert_plane};

/// The widest row an EEDI2 field pass rebuilds, the widest its gap fill rounds exactly.
pub const EEDI2_MAX_WIDTH: u32 = 65535;

/// The arguments of the EEDI2 stage, before they are scaled to a plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Eedi2Arguments {
    pub mthresh: u32,
    pub lthresh: u32,
    pub vthresh: u32,
    pub estr: u32,
    pub dstr: u32,
    pub maxd: u32,
    pub nt: u32,
    pub pp: u32,
}

impl Default for Eedi2Arguments {
    fn default() -> Self {
        Self {
            mthresh: 10,
            lthresh: 20,
            vthresh: 20,
            estr: 2,
            dstr: 4,
            maxd: 24,
            nt: 50,
            pp: 1,
        }
    }
}

/// The thresholds of one EEDI2 field pass, scaled to the plane's bit depth and subsampling.
///
/// Every threshold is an integer code value held in f32. The reduce factors are powers of two.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Eedi2Settings {
    reduce: f32,
    reduce_quarter: f32,
    unit: f32,
    peak: f32,
    neutral: f32,
    ten: f32,
    twelve: f32,
    eight: f32,
    three: f32,
    nine: f32,
    mthresh_squared: f32,
    lthresh: f32,
    vthresh_81: f32,
    estr: f32,
    dstr: f32,
    maxd: u32,
    dt: u32,
    nt4: f32,
    nt7: f32,
    nt8: f32,
    nt13: f32,
    nt19: f32,
    pp: u32,
}

impl Eedi2Settings {
    /// Scales `arguments` to a plane of `bits` per sample.
    ///
    /// `ssw` is the log2 horizontal subsampling of the plane in the direction the pass runs, and shifts
    /// `maxd` and the lattice fallback's reach right.
    pub fn new(arguments: &Eedi2Arguments, bits: u32, ssw: u32) -> Self {
        assert!(
            (8..=16).contains(&bits),
            "EEDI2 takes 8 to 16 bits per sample, not {bits}"
        );
        assert!(ssw <= 2, "EEDI2's subsampling shift is at most 2, not {ssw}");
        assert!(arguments.pp <= 1, "EEDI2's pp is 0 or 1, not {}", arguments.pp);
        assert!(
            (1..=29).contains(&arguments.maxd),
            "EEDI2's maxd is between 1 and 29, not {}",
            arguments.maxd
        );

        let shift = bits - 8;
        let unit = (1u32 << shift) as f32;
        let nt = arguments.nt as f32 * unit;
        let mthresh = arguments.mthresh as f32;
        let reduce = 1.0 / unit;

        Self {
            reduce,
            reduce_quarter: reduce * 0.25,
            unit,
            peak: ((1u32 << bits) - 1) as f32,
            neutral: (1u32 << (bits - 1)) as f32,
            ten: 10.0 * unit,
            twelve: 12.0 * unit,
            eight: 8.0 * unit,
            three: 3.0 * unit,
            nine: 9.0 * unit,
            mthresh_squared: mthresh * mthresh,
            lthresh: arguments.lthresh as f32,
            vthresh_81: arguments.vthresh as f32 * 81.0,
            estr: arguments.estr as f32,
            dstr: arguments.dstr as f32,
            maxd: arguments.maxd >> ssw,
            dt: 4 >> ssw,
            nt4: 4.0 * nt,
            nt7: 7.0 * nt,
            nt8: 8.0 * nt,
            nt13: 13.0 * nt,
            nt19: 19.0 * nt,
            pp: arguments.pp,
        }
    }
}

/// The scratch buffers of one EEDI2 field pass, each holding f32 values.
///
/// The six buffers must be distinct, so that no pass reads the buffer it writes.
/// [eedi2_scratch](crate::aa::eedi2_scratch) gives the size of each.
#[derive(Debug, Clone, Copy)]
pub struct Eedi2Scratch<'a> {
    pub edges: &'a GpuBuffer,
    pub working: &'a GpuBuffer,
    pub directions: &'a GpuBuffer,
    pub spare: &'a GpuBuffer,
    pub candidates: &'a GpuBuffer,
    pub rebuilt: &'a GpuBuffer,
}

/// The byte size of each buffer of an [Eedi2Scratch](crate::aa::Eedi2Scratch).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Eedi2ScratchSizes {
    pub edges: usize,
    pub working: usize,
    pub directions: usize,
    pub spare: usize,
    pub candidates: usize,
    pub rebuilt: usize,
}

/// The scratch sizes a `width` by `height` field pass needs.
///
/// A field buffer holds one row per kept row, `height / 2` rows in all. `spare`, `candidates` and `rebuilt`
/// hold one row fewer.
pub fn eedi2_scratch(width: u32, height: u32) -> Eedi2ScratchSizes {
    let field_rows = height as usize / 2;
    let gap_rows = field_rows.saturating_sub(1);
    let field_bytes = field_rows * width as usize * size_of::<f32>();
    let gap_bytes = gap_rows * width as usize * size_of::<f32>();

    Eedi2ScratchSizes {
        edges: field_bytes,
        working: field_bytes,
        directions: field_bytes,
        spare: gap_bytes,
        candidates: gap_bytes,
        rebuilt: gap_bytes,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FieldBuffer {
    Edges,
    Working,
    Directions,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GapBuffer {
    Working,
    Directions,
    Spare,
    Candidates,
    Rebuilt,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct FieldPass<'a> {
    input: DevicePlane<'a>,
    scratch: Eedi2Scratch<'a>,
    offset: u32,
    width: u32,
    rows: u32,
}

impl<'a> FieldPass<'a> {
    pub(crate) fn new(input: DevicePlane<'a>, scratch: Eedi2Scratch<'a>, offset: u32) -> Self {
        let width = input.width();
        let height = input.height();

        assert!(offset <= 1, "an EEDI2 field offset is 0 or 1, not {offset}");
        assert!(
            (1..=EEDI2_MAX_WIDTH).contains(&width) && height >= 4 && height.is_multiple_of(2),
            "an EEDI2 plane needs an even height of at least 4 and a width of at most {EEDI2_MAX_WIDTH}, \
             not {width}x{height}"
        );

        assert_plane(&input, width, height, "input");

        let sizes = eedi2_scratch(width, height);
        assert_holds(scratch.edges.whole(), sizes.edges, "edges scratch");
        assert_holds(scratch.working.whole(), sizes.working, "working scratch");
        assert_holds(scratch.directions.whole(), sizes.directions, "directions scratch");
        assert_holds(scratch.spare.whole(), sizes.spare, "spare scratch");
        assert_holds(scratch.candidates.whole(), sizes.candidates, "candidates scratch");
        assert_holds(scratch.rebuilt.whole(), sizes.rebuilt, "rebuilt scratch");

        Self {
            input,
            scratch,
            offset,
            width,
            rows: height / 2,
        }
    }

    fn field_range(&self, buffer: FieldBuffer) -> BufferRange<'a> {
        let gpu_buffer = match buffer {
            FieldBuffer::Edges => self.scratch.edges,
            FieldBuffer::Working => self.scratch.working,
            FieldBuffer::Directions => self.scratch.directions,
        };
        gpu_buffer.whole()
    }

    fn gap_range(&self, buffer: GapBuffer) -> BufferRange<'a> {
        let gpu_buffer = match buffer {
            GapBuffer::Working => self.scratch.working,
            GapBuffer::Directions => self.scratch.directions,
            GapBuffer::Spare => self.scratch.spare,
            GapBuffer::Candidates => self.scratch.candidates,
            GapBuffer::Rebuilt => self.scratch.rebuilt,
        };
        gpu_buffer.whole()
    }
}

fn run_pass(
    client: &GpuClient,
    pass: &FieldPass<'_>,
    settings: &Eedi2Settings,
    number: u32,
) -> Result<(), GpuError> {
    match number {
        6 => directions::raw_directions(client, pass, settings),
        7 => directions::filter_directions(client, pass, settings),
        8 => directions::expand_directions(client, pass, settings),
        9 => directions::clean_directions(client, pass, settings),
        10 => directions::gap_directions(client, pass, settings),
        11 => directions::filter_gaps(client, pass, settings, GapBuffer::Working, GapBuffer::Spare),
        12 => directions::expand_gaps(client, pass, settings, GapBuffer::Spare, GapBuffer::Working),
        13 => fill::fill_gaps(client, pass, settings, GapBuffer::Working, GapBuffer::Spare),
        14 => fill::fill_gaps(client, pass, settings, GapBuffer::Spare, GapBuffer::Working),
        15 => lattice::lattice_candidates(client, pass, settings),
        16 => lattice::lattice_resolve(client, pass, settings),
        17 => directions::filter_gaps(client, pass, settings, GapBuffer::Directions, GapBuffer::Spare),
        18 => directions::expand_gaps(client, pass, settings, GapBuffer::Spare, GapBuffer::Working),
        _ => panic!("EEDI2's scratch passes are 6 to 18, not {number}"),
    }
}

pub(crate) fn run_passes(
    client: &GpuClient,
    pass: &FieldPass<'_>,
    settings: &Eedi2Settings,
    last_pass: u32,
) -> Result<(), GpuError> {
    if last_pass == 1 {
        masks::edge_mask(client, pass, settings, FieldBuffer::Edges)?;
    } else {
        masks::edge_mask(client, pass, settings, FieldBuffer::Working)?;
        masks::refine_edges(client, pass, settings)?;
        for number in 6..=last_pass {
            run_pass(client, pass, settings, number)?;
        }
    }
    Ok(())
}

/// One EEDI2 field pass, keeping the rows of parity `offset` and rebuilding the others into `output`.
///
/// The planes hold integer code values and must be distinct buffers of the same size. The row with no kept
/// row on one side copies its kept neighbour.
pub fn eedi2_field(
    client: &GpuClient,
    input: DevicePlane<'_>,
    output: DevicePlane<'_>,
    scratch: Eedi2Scratch<'_>,
    offset: u32,
    settings: &Eedi2Settings,
) -> Result<(), GpuError> {
    let pass = FieldPass::new(input, scratch, offset);
    assert_plane(&output, input.width(), input.height(), "output");

    let last_pass = if settings.pp == 1 { 18 } else { 16 };
    run_passes(client, &pass, settings, last_pass)?;

    lattice::assemble(client, &pass, output, settings)
}

/// Runs both the even (offset 0) and odd (offset 1) EEDI2 field passes over `input` in paired dispatches.
///
/// The planes hold integer code values and must be distinct buffers of the same size.
pub fn eedi2_fields(
    client: &GpuClient,
    input: DevicePlane<'_>,
    even_output: DevicePlane<'_>,
    odd_output: DevicePlane<'_>,
    even_scratch: Eedi2Scratch<'_>,
    odd_scratch: Eedi2Scratch<'_>,
    settings: &Eedi2Settings,
) -> Result<(), GpuError> {
    let even = FieldPass::new(input, even_scratch, 0);
    let odd = FieldPass::new(input, odd_scratch, 1);
    assert_plane(&even_output, input.width(), input.height(), "even_output");
    assert_plane(&odd_output, input.width(), input.height(), "odd_output");

    masks::edge_mask_both(client, &even, &odd, settings, FieldBuffer::Working)?;
    masks::refine_edges_both(client, &even, &odd, settings)?;
    directions::raw_directions_both(client, &even, &odd, settings)?;
    directions::filter_directions_both(client, &even, &odd, settings)?;
    directions::expand_directions_both(client, &even, &odd, settings)?;
    directions::clean_directions_both(client, &even, &odd, settings)?;
    directions::gap_directions_both(client, &even, &odd, settings)?;
    directions::filter_gaps_both(
        client,
        &even,
        &odd,
        settings,
        GapBuffer::Working,
        GapBuffer::Spare,
    )?;
    directions::expand_gaps_both(
        client,
        &even,
        &odd,
        settings,
        GapBuffer::Spare,
        GapBuffer::Working,
    )?;
    fill::fill_gaps_both(
        client,
        &even,
        &odd,
        settings,
        GapBuffer::Working,
        GapBuffer::Spare,
    )?;
    fill::fill_gaps_both(
        client,
        &even,
        &odd,
        settings,
        GapBuffer::Spare,
        GapBuffer::Working,
    )?;
    lattice::lattice_candidates_both(client, &even, &odd, settings)?;
    lattice::lattice_resolve_both(client, &even, &odd, settings)?;

    if settings.pp == 1 {
        directions::filter_gaps_both(
            client,
            &even,
            &odd,
            settings,
            GapBuffer::Directions,
            GapBuffer::Spare,
        )?;
        directions::expand_gaps_both(
            client,
            &even,
            &odd,
            settings,
            GapBuffer::Spare,
            GapBuffer::Working,
        )?;
    }

    lattice::assemble_both(client, &even, &odd, even_output, odd_output, settings)
}

/// An intermediate of EEDI2's scratch passes that a test can read.
#[cfg(any(test, feature = "test-support"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Eedi2Stage {
    RawEdges,
    Edges,
    RawDirections,
    Directions,
    GapDirections,
    ExpandedGaps,
    FilledGaps,
    Lattice,
    Rebuilt,
    Refiltered,
}

/// Runs EEDI2's passes up to the one writing `stage`, and gives back the scratch buffer holding it.
///
/// The field keeps the rows of parity `offset`. A field stage fills `height / 2` rows of the buffer and a
/// gap stage one row fewer, each `width` values wide.
#[cfg(any(test, feature = "test-support"))]
pub fn eedi2_passes_through<'a>(
    client: &GpuClient,
    input: DevicePlane<'a>,
    scratch: Eedi2Scratch<'a>,
    offset: u32,
    settings: &Eedi2Settings,
    stage: Eedi2Stage,
) -> Result<&'a GpuBuffer, GpuError> {
    let pass = FieldPass::new(input, scratch, offset);
    let (last_pass, buffer) = match stage {
        Eedi2Stage::RawEdges => (1, scratch.edges),
        Eedi2Stage::Edges => (5, scratch.edges),
        Eedi2Stage::RawDirections => (6, scratch.working),
        Eedi2Stage::Directions => (9, scratch.directions),
        Eedi2Stage::GapDirections => (10, scratch.working),
        Eedi2Stage::ExpandedGaps => (12, scratch.working),
        Eedi2Stage::FilledGaps => (14, scratch.working),
        Eedi2Stage::Lattice => (16, scratch.directions),
        Eedi2Stage::Rebuilt => (16, scratch.rebuilt),
        Eedi2Stage::Refiltered => (18, scratch.working),
    };

    run_passes(client, &pass, settings, last_pass)?;

    Ok(buffer)
}
