use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use av_toolbox_core::{Granularity, StageKind};
use av_toolbox_gpu::FrameBudget;
use av_toolbox_graph::{
    CompiledGraph,
    Diagnostic,
    DiagnosticCode,
    Diagnostics,
    ExecutionPlan,
    NodeId,
    NodeRole,
    Region,
    RegionId,
    Routing,
    SolvedFormats,
};

use crate::worker::{Feed, RegionEdges};

/// Builds one region's internal wiring from the graph it came from.
///
/// Every node after the head reads only from producers already inside the region, so each of its
/// edges names a producer in [Region::nodes] and the slot it fills.
pub(super) fn build_region_edges(graph: &CompiledGraph, region: &Region) -> RegionEdges {
    let nodes = region.nodes();
    let feeds = nodes[1..]
        .iter()
        .map(|node_id| {
            graph
                .node(*node_id)
                .inputs()
                .iter()
                .map(|edge| Feed {
                    producer: edge.source(),
                    slot: edge.slot(),
                })
                .collect()
        })
        .collect();

    let paths = nodes
        .iter()
        .map(|node_id| graph.node(*node_id))
        .filter(|node| !matches!(node.role(), NodeRole::Crossing(_)))
        .map(|node| {
            let path = node.path();
            (node.id(), Arc::from(path))
        })
        .collect();

    let plan = graph
        .execution_plan()
        .expect("a graph must be planned before its regions are wired");
    let chunked = nodes
        .iter()
        .copied()
        .filter(|node_id| plan.node(*node_id).granularity() == Granularity::Chunk)
        .collect();

    let routes = nodes
        .iter()
        .filter_map(|node_id| {
            let route = plan.node(*node_id).route()?;
            Some((*node_id, route))
        })
        .collect();

    let authorities = nodes
        .iter()
        .filter_map(|node_id| {
            let authority = plan.node(*node_id).chunk_authority()?;
            Some((*node_id, authority))
        })
        .collect();

    let edges = RegionEdges::new(feeds, region.exits().to_vec())
        .with_paths(paths)
        .with_chunked(chunked)
        .with_routes(routes)
        .with_authorities(authorities);

    if region.routing() == Routing::ByFrame {
        return edges.frame_routed();
    }

    edges
}

/// Which of a head's input slots are bound, sized to the widest slot any edge names.
pub(super) fn bound_slots(graph: &CompiledGraph, head: NodeId) -> Vec<bool> {
    let edges = graph.node(head).inputs();
    let width = edges.iter().map(|edge| edge.slot() + 1).max().unwrap_or(0);
    let mut bound = vec![false; width];

    for edge in edges {
        bound[edge.slot()] = true;
    }

    bound
}

/// Reports every node of a frame routed region that declares it holds frames back.
///
/// A frame routed worker hands back each frame's output on its own, so a frame emitted on a
/// later call than its input would be returned with the wrong one.
pub(super) fn holds_nothing_in_frame_region(
    graph: &CompiledGraph,
    region: &Region,
    held: &[usize],
    diagnostics: &mut Diagnostics,
) -> bool {
    if region.routing() != Routing::ByFrame {
        return true;
    }

    let mut accepted = true;

    for id in region.nodes() {
        let frames = held[id.index()];
        if frames == 0 {
            continue;
        }

        let node = graph.node(*id);
        let message = format!(
            "{} may hold back {frames} frames, so it must use chunk or stream parallelism rather than frame",
            node.name(),
        );

        diagnostics.push(Diagnostic::error(
            DiagnosticCode::HeldInFrameRegion,
            format!("{}.{}", node.kind(), node.name()),
            node.span(),
            message,
        ));
        accepted = false;
    }

    accepted
}

pub(super) fn is_source_region(graph: &CompiledGraph, region: &Region) -> bool {
    graph.node(region.head()).kind() == StageKind::Source
}

/// Rejects the region shapes this engine cannot run, reporting each against the node that named
/// it rather than silently doing something other than what was asked.
///
/// A widened source has nothing to route its own output through, so nothing here can shard it
/// across workers without inventing an unspecified policy, and quietly running it at width one
/// would look exactly like the parallelism doing nothing. A region with more than one exit
/// needs one aggregate per exit to keep each of its output streams in order on its own, which
/// this engine does not build, so broadcasting every exit's output to every consumer would
/// silently duplicate frames instead. The last two shapes are ones the wiring below cannot make
/// sense of at all: a region that reads nothing and produces nothing, and a chunk routed disperse
/// whose authority names a slot no input was bound to. A frame routed disperse reads no chunk id,
/// so an authority it never looks at is left alone.
pub(super) fn region_is_supported(
    graph: &CompiledGraph,
    region: &Region,
    diagnostics: &mut Diagnostics,
) -> bool {
    let mut supported = true;

    if !region.has_disperse()
        && !is_source_region(graph, region)
        && graph.node(region.head()).inputs().is_empty()
    {
        let head = graph.node(region.head());
        let message = format!(
            "the region headed by {} is not a source and reads no input, so nothing would ever run it",
            head.name(),
        );

        diagnostics.push(Diagnostic::error(
            DiagnosticCode::InvalidInputs,
            format!("{}.{}", head.kind(), head.name()),
            head.span(),
            message,
        ));
        supported = false;
    }

    let routes_by_chunk = region.routing() == Routing::ByChunk;
    if routes_by_chunk && region.has_disperse() && !authority_is_bound(graph, region) {
        let head = graph.node(region.head());
        let message = format!(
            "{} routes its chunks by an input slot nothing was bound to",
            head.name(),
        );

        diagnostics.push(Diagnostic::error(
            DiagnosticCode::InvalidInputs,
            format!("{}.{}", head.kind(), head.name()),
            head.span(),
            message,
        ));
        supported = false;
    }

    if is_source_region(graph, region) && region.width() > 1 {
        let node = graph.node(region.head());
        let message = format!(
            "{} asked for {} workers, but a source cannot yet be split across more than one",
            node.name(),
            region.width(),
        );

        diagnostics.push(Diagnostic::error(
            DiagnosticCode::InvalidWorkers,
            format!("{}.{}", node.kind(), node.name()),
            node.span(),
            message,
        ));
        supported = false;
    }

    if region.exits().len() > 1 {
        let head = graph.node(region.head());
        let message = format!(
            "the region headed by {} has {} exits, and only one is supported per region",
            head.name(),
            region.exits().len(),
        );

        diagnostics.push(Diagnostic::error(
            DiagnosticCode::InvalidWorkers,
            format!("{}.{}", head.kind(), head.name()),
            head.span(),
            message,
        ));
        supported = false;
    }

    supported
}

/// Whether a region's chunk authority names one of the head's bound input slots.
///
/// [Disperse](crate::Disperse) routes every bundle by the item in that slot, so a slot outside
/// the head's own inputs, or one no edge fills, leaves it with nothing to read a chunk id from.
fn authority_is_bound(graph: &CompiledGraph, region: &Region) -> bool {
    let Some(authority) = region.chunk_authority() else {
        return false;
    };

    bound_slots(graph, region.head())
        .get(authority)
        .copied()
        .unwrap_or(false)
}

/// The largest stream item the solver resolved anywhere in the plan, in bytes.
///
/// Masks count as well as frames, because a stage allocating one charges it to the same budget a
/// frame is charged to, and a mask is not always the smaller of the two.
fn largest_item_bytes(formats: &SolvedFormats) -> usize {
    let mut largest = 0;

    for index in 0..formats.len() {
        let resolved = formats.get(NodeId::new(index));

        for input in resolved.inputs().iter().flatten() {
            largest = largest.max(input.total_bytes());
        }

        if let Some(output) = resolved.output() {
            largest = largest.max(output.total_bytes());
        }
    }

    largest
}

/// How many items a source may hold outstanding on top of the ones its own region holds.
pub(crate) const HEADROOM_ITEMS_PER_WORKER: usize = 4;

/// Extra lookahead items per worker in multi-worker chunk-routed regions.
pub(crate) const CHUNK_HEADROOM_ITEMS_PER_WORKER: usize = 96;

/// Upper bound on the extra chunk-parallel lookahead allowance, in bytes.
const MAX_CHUNK_LOOKAHEAD_BYTES: usize = 1536 * 1024 * 1024;

/// How many units a frame routed worker may hold that its aggregate has not drained.
///
/// Matched to the budget's per worker headroom, so a frame routed region at full stretch holds
/// what the budget was sized for rather than something it never counted.
pub(crate) const FRAME_UNITS_IN_FLIGHT: usize = HEADROOM_ITEMS_PER_WORKER;

/// How many results a chunk routed worker may hold that its aggregate has not drained.
///
/// The aggregate drains chunks in order, so a worker on a later chunk keeps what it produces
/// until every chunk before it has drained. This is how far it may get before it has to wait.
pub(crate) const CHUNK_RESULTS_IN_FLIGHT: usize = 64;

/// How many nodes the longest source region runs.
///
/// Each node's output from one step is held until the step returns, so the source's share of the
/// budget must fit one item per node.
fn longest_source_region(graph: &CompiledGraph, regions: &[Region]) -> usize {
    regions
        .iter()
        .filter(|region| is_source_region(graph, region))
        .map(|region| region.nodes().len())
        .max()
        .unwrap_or(0)
}

/// How many frames every node in the plan may hold back at once, counting one window per worker.
fn held_by_stages(regions: &[Region], held: &[usize]) -> usize {
    let mut total = 0;

    for region in regions {
        for node in region.nodes() {
            total += held[node.index()] * region.width();
        }
    }

    total
}

#[cfg(target_os = "linux")]
fn parse_meminfo_bytes(contents: &str) -> Option<usize> {
    let mut available_kib = None;
    let mut total_kib = None;

    for line in contents.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            available_kib = rest
                .split_whitespace()
                .next()
                .and_then(|val| val.parse::<u64>().ok());
        } else if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kib = rest
                .split_whitespace()
                .next()
                .and_then(|val| val.parse::<u64>().ok());
        }
    }

    let kib = available_kib.or(total_kib)?;
    let bytes = kib.saturating_mul(1024);
    let capped = usize::try_from(bytes).unwrap_or(usize::MAX);
    Some(capped)
}

/// Byte ceiling for extra chunk-parallel lookahead, bounded by host memory and [MAX_CHUNK_LOOKAHEAD_BYTES].
fn chunk_lookahead_cap_bytes() -> usize {
    #[cfg(target_os = "linux")]
    {
        if let Ok(contents) = std::fs::read_to_string("/proc/meminfo")
            && let Some(host_bytes) = parse_meminfo_bytes(&contents)
        {
            return (host_bytes / 4).min(MAX_CHUNK_LOOKAHEAD_BYTES);
        }
    }

    MAX_CHUNK_LOOKAHEAD_BYTES
}

/// The frame memory one source may hold outstanding at once, derived from the plan.
///
/// It covers the longest source region, every frame a stage may hold back per worker, baseline
/// per-worker headroom, and bounded extra lookahead for multi-worker chunk-routed regions.
pub(super) fn default_source_share(
    graph: &CompiledGraph,
    formats: &SolvedFormats,
    regions: &[Region],
    held: &[usize],
) -> usize {
    let cap_bytes = chunk_lookahead_cap_bytes();
    default_source_share_with_cap(graph, formats, regions, held, cap_bytes)
}

pub(super) fn default_source_share_with_cap(
    graph: &CompiledGraph,
    formats: &SolvedFormats,
    regions: &[Region],
    held: &[usize],
    chunk_cap_bytes: usize,
) -> usize {
    let total_workers: usize = regions.iter().map(Region::width).sum();
    let region_holds = longest_source_region(graph, regions);
    let stages_hold = held_by_stages(regions, held);
    let item_bytes = largest_item_bytes(formats);
    let held_bytes = (region_holds + stages_hold).saturating_mul(item_bytes);
    let base_headroom_bytes = (HEADROOM_ITEMS_PER_WORKER * total_workers).saturating_mul(item_bytes);
    let chunk_workers: usize = regions
        .iter()
        .filter(|region| region.routing() == Routing::ByChunk && region.width() > 1)
        .map(Region::width)
        .sum();
    let raw_chunk_bytes = (CHUNK_HEADROOM_ITEMS_PER_WORKER * chunk_workers).saturating_mul(item_bytes);
    let chunk_bytes = if chunk_workers > 0 {
        raw_chunk_bytes.min(chunk_cap_bytes)
    } else {
        0
    };

    held_bytes
        .saturating_add(base_headroom_bytes)
        .saturating_add(chunk_bytes)
}

/// The bytes one step of `region` may hold across every node it runs.
pub(super) fn source_step_headroom(formats: &SolvedFormats, region: &Region) -> usize {
    region
        .nodes()
        .iter()
        .filter_map(|node| formats.get(*node).output())
        .map(|format| format.total_bytes())
        .sum()
}

/// One source's budget, holding `share` bytes and giving up on a wait that lasts `deadline`.
pub(super) fn source_budget(share: usize, deadline: Option<Duration>) -> Arc<FrameBudget> {
    match deadline {
        Some(deadline) => FrameBudget::with_stall_deadline(share, deadline),
        None => FrameBudget::new(share),
    }
}

/// Maps every region that allocates against a source's budget to that source's region.
///
/// A region without a disperse inherits when every input reaches it from one source region,
/// directly or through other inheriting regions. A region with a disperse, or one fed by more than
/// one source, allocates freely. `regions` must be in topological order, as a plan lists them.
pub(super) fn inherited_budgets(graph: &CompiledGraph, regions: &[Region]) -> HashMap<RegionId, RegionId> {
    let plan = graph
        .execution_plan()
        .expect("a graph must be planned before its budgets are shared out");
    let mut owners = HashMap::new();

    for region in regions {
        if is_source_region(graph, region) {
            owners.insert(region.id(), region.id());
            continue;
        }

        if region.has_disperse() {
            continue;
        }

        if let Some(owner) = single_budget_owner(graph, plan, region, &owners) {
            owners.insert(region.id(), owner);
        }
    }

    owners.retain(|region, owner| region != owner);
    owners
}

/// The one source region every input of `region` draws its budget from, if there is exactly one.
fn single_budget_owner(
    graph: &CompiledGraph,
    plan: &ExecutionPlan,
    region: &Region,
    owners: &HashMap<RegionId, RegionId>,
) -> Option<RegionId> {
    let mut owner = None;

    for edge in graph.node(region.head()).inputs() {
        let producer = plan.node(edge.source()).region();
        let producer_owner = owners.get(&producer).copied()?;

        if owner.is_some_and(|known| known != producer_owner) {
            return None;
        }

        owner = Some(producer_owner);
    }

    owner
}
