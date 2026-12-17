use av_toolbox_core::{
    AnyDemand,
    Crossing,
    Granularity,
    PipelineRegistry,
    PreparedStage,
    Residency,
    StageKind,
};
use av_toolbox_gpu::ChunkRoute;

use crate::diagnostic::stage_path;
use crate::graph::{CompiledGraph, Node, NodeId, NodeRole};
use crate::{Diagnostic, DiagnosticCode, Diagnostics};

const MAX_REQUESTED_QUEUES: usize = 16;

/// Pre-open estimate of how many compute queues a graph can use.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct QueueEstimate {
    /// Queues to request when opening the backend, or `0` for the single-queue default.
    pub requested_queues: u32,
    /// Independent GPU region heads whose stages can widen past one worker.
    pub widenable_gpu_heads: usize,
}

/// A region's position in the plan.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, PartialOrd, Ord)]
pub struct RegionId(usize);

impl RegionId {
    pub const fn new(index: usize) -> Self {
        Self(index)
    }

    pub const fn index(&self) -> usize {
        self.0
    }
}

/// Why a node ended up running one worker wide.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum Narrowed {
    /// Its granularity is the whole stream.
    Granularity,
    /// The pipeline asked for one.
    Declared,
    /// Its stage suggested one.
    Suggested,
    /// Its inputs come from regions of differing widths.
    MixedInputs,
    /// Nothing asked for more.
    NotAsked,
}

/// How a region's disperse picks a worker for each bundle.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum Routing {
    /// By the authority input's chunk id, so one worker holds a whole chunk.
    ByChunk,
    /// By whichever worker has room, one bundle at a time.
    ByFrame,
}

/// How one node will be run.
#[derive(Debug, Clone, PartialEq)]
pub struct NodePlan {
    granularity: Granularity,
    demand: Option<AnyDemand>,
    width: usize,
    region: RegionId,
    narrowed: Option<Narrowed>,
    routing: Routing,
    chunk_authority: Option<usize>,
    route: Option<ChunkRoute>,
}

impl NodePlan {
    /// A node whose stage never prepared, since `prepare_stages` already reported why.
    fn fallback() -> Self {
        Self {
            granularity: Granularity::Stream,
            demand: None,
            width: 1,
            region: RegionId::new(0),
            narrowed: Some(Narrowed::NotAsked),
            routing: Routing::ByChunk,
            chunk_authority: None,
            route: None,
        }
    }

    pub fn granularity(&self) -> Granularity {
        self.granularity
    }

    /// The demand a chunk node is chunked by.
    pub fn demand(&self) -> Option<&AnyDemand> {
        self.demand.as_ref()
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn region(&self) -> RegionId {
        self.region
    }

    pub fn narrowed(&self) -> Option<Narrowed> {
        self.narrowed
    }

    pub fn routing(&self) -> Routing {
        self.routing
    }

    /// The input slot this node reads its chunk from, if its stage names one.
    pub fn chunk_authority(&self) -> Option<usize> {
        self.chunk_authority
    }

    /// The layer this node routes and restarts its chunks on.
    pub fn route(&self) -> Option<ChunkRoute> {
        self.route
    }
}

/// A set of nodes one worker runs a private copy of.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct Region {
    id: RegionId,
    width: usize,
    head: NodeId,
    nodes: Vec<NodeId>,
    chunk_authority: Option<usize>,
    route: Option<ChunkRoute>,
    routing: Routing,
    disperse: bool,
    aggregate: bool,
    exits: Vec<NodeId>,
}

impl Region {
    pub fn id(&self) -> RegionId {
        self.id
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn head(&self) -> NodeId {
        self.head
    }

    /// The region's nodes in the order they joined, which is topological, so the head is first.
    pub fn nodes(&self) -> &[NodeId] {
        &self.nodes
    }

    /// The `Inputs` slot the disperse routes the head node's chunks by.
    ///
    /// [Edge::slot](crate::graph::Edge::slot) is the matching space, so the edge feeding this
    /// authority is the one whose slot equals this index.
    pub fn chunk_authority(&self) -> Option<usize> {
        self.chunk_authority
    }

    /// The layer the region routes its chunks on, taken from the first of its nodes that has one.
    pub fn route(&self) -> Option<ChunkRoute> {
        self.route
    }

    pub fn routing(&self) -> Routing {
        self.routing
    }

    pub fn has_disperse(&self) -> bool {
        self.disperse
    }

    pub fn has_aggregate(&self) -> bool {
        self.aggregate
    }

    /// The nodes in this region an edge outside it reads from, in the order they were placed.
    pub fn exits(&self) -> &[NodeId] {
        &self.exits
    }
}

/// How wide every node of a graph runs.
#[derive(Debug, Clone)]
pub struct ExecutionPlan {
    nodes: Vec<NodePlan>,
    regions: Vec<Region>,
}

impl ExecutionPlan {
    pub fn node(&self, id: NodeId) -> &NodePlan {
        &self.nodes[id.index()]
    }

    pub fn regions(&self) -> &[Region] {
        &self.regions
    }

    pub fn region(&self, id: RegionId) -> &Region {
        &self.regions[id.index()]
    }
}

/// Works out how many instances of each node run, and groups them into regions.
///
/// A node whose granularity is the whole stream always runs one wide, and asking it to widen is
/// an error rather than something to ignore. Otherwise a node runs as wide as the pipeline
/// declared, or as wide as its inputs agree on when it declared nothing, or one wide otherwise.
///
/// Once every width is settled, nodes are grouped into regions in the same topological order. A
/// node joins its producer's region when every input comes from that one region and the width
/// matches, and heads a region of its own otherwise. A node with a chunk route also needs the
/// region to route on that same route, or on none yet. A crossing only joins when it is its
/// producer's only consumer.
///
/// A provider on the host or the device heads a region of its own, so its detection runs on its
/// own thread. The only node that may join it is a provider running on metadata alone that is its
/// only consumer, when both run one wide. Otherwise a provider running on metadata alone is placed
/// like any other node.
///
/// A region may have at most one exit. When one has more, a node at its branch is sealed, so
/// nothing reading it may join its region, and the regions are placed again.
pub fn plan(graph: &CompiledGraph, registry: &PipelineRegistry) -> Result<ExecutionPlan, Diagnostics> {
    let mut diagnostics = Diagnostics::new();
    let prepared = graph.prepare_stages(registry, &mut diagnostics);

    let sealed = graph
        .nodes()
        .iter()
        .map(|node| runs_alone(node, &prepared))
        .collect();

    let mut planner = Planner {
        graph,
        prepared,
        nodes: (0..graph.len()).map(|_| None).collect(),
        regions: Vec::new(),
        sealed,
        diagnostics,
    };

    for id in graph.order() {
        planner.check_side_settled(*id);
        planner.decide(*id);
    }

    planner.promote_uploads();

    // A region with more than one exit always yields a node not sealed before, so the loop ends.
    loop {
        planner.place_regions();
        planner.compute_exits();

        let sealed_any = planner.seal_regions_with_many_exits();
        if !sealed_any {
            break;
        }
    }

    debug_assert!(
        planner.regions.iter().all(|region| region.exits.len() <= 1),
        "every region has at most one exit once sealing ends",
    );

    planner.compute_routing();

    planner.finish()
}

/// Whether `node` is a provider on the host or the device, which heads a region of its own.
fn runs_alone(node: &Node, prepared: &[Option<PreparedStage>]) -> bool {
    if !matches!(node.role(), NodeRole::Provider(_)) {
        return false;
    }

    let stage = prepared[node.id().index()].as_ref();

    stage.is_none_or(|stage| stage.residency() != Residency::Either)
}

/// The state one planning pass carries from node to node.
struct Planner<'a> {
    graph: &'a CompiledGraph,
    prepared: Vec<Option<PreparedStage>>,
    nodes: Vec<Option<NodePlan>>,
    regions: Vec<Region>,
    sealed: Vec<bool>,
    diagnostics: Diagnostics,
}

impl Planner<'_> {
    /// Settles the width of one node.
    ///
    /// A node whose stage never prepared has no granularity to read, so it is left at width one
    /// without a second diagnostic, since `prepare_stages` already reported why it failed.
    fn decide(&mut self, id: NodeId) {
        let Some(stage) = self.prepared[id.index()].as_ref() else {
            self.nodes[id.index()] = Some(NodePlan::fallback());
            return;
        };

        let node = self.graph.node(id);

        if node.workers() == Some(0) {
            self.report_zero_workers(id);
            self.nodes[id.index()] = Some(NodePlan::fallback());
            return;
        }

        let parallelism = stage.parallelism();
        let granularity = parallelism.granularity();

        if granularity == Granularity::Stream && node.workers().is_some_and(|workers| workers > 1) {
            self.report_whole_stream(id);
            self.nodes[id.index()] = Some(NodePlan::fallback());
            return;
        }

        let suggested = stage.suggested_workers().filter(|workers| *workers > 0);
        let (candidate, reason) = match (node.workers(), suggested) {
            (Some(workers), _) => asked_width(workers, Narrowed::Declared),
            (None, Some(workers)) => asked_width(workers, Narrowed::Suggested),
            (None, None) => self.candidate_width(id),
        };
        let (width, narrowed) = clamp_to_granularity(granularity, candidate, reason);

        self.nodes[id.index()] = Some(NodePlan {
            granularity,
            demand: parallelism.demand().cloned(),
            width,
            region: RegionId::new(0),
            narrowed,
            routing: Routing::ByChunk,
            chunk_authority: stage.chunk_authority(),
            route: node.route(),
        });
    }

    /// The width a node would run at before its own granularity can narrow it back down.
    ///
    /// Every input's already-decided width is compared, and the node takes that width when they
    /// all agree, or one when they do not.
    fn candidate_width(&self, id: NodeId) -> (usize, Option<Narrowed>) {
        let sources: Vec<NodeId> = self
            .graph
            .node(id)
            .inputs()
            .iter()
            .map(|edge| edge.source())
            .collect();

        let Some(first) = sources.first() else {
            return (1, Some(Narrowed::NotAsked));
        };

        let leading = self.width_of(*first);
        let agrees = sources.iter().all(|source| self.width_of(*source) == leading);

        if !agrees {
            return (1, Some(Narrowed::MixedInputs));
        }

        let reason = if leading == 1 {
            Some(Narrowed::NotAsked)
        } else {
            None
        };
        (leading, reason)
    }

    fn width_of(&self, id: NodeId) -> usize {
        self.nodes[id.index()].as_ref().map(NodePlan::width).unwrap_or(1)
    }

    /// Pulls a sole-consumer upload and any intermediate stateless GPU frame filters into a
    /// downstream widened region.
    fn promote_uploads(&mut self) {
        for &id in self.graph.order() {
            let node = self.graph.node(id);
            if *node.role() != NodeRole::Crossing(Crossing::Upload) {
                continue;
            }

            let mut current = id;
            let mut chain = vec![id];

            while let Some(next_id) = sole_upload_consumer(self.graph, current) {
                let next_node = self.graph.node(next_id);
                if runs_alone(next_node, &self.prepared) {
                    break;
                }

                let next_width = self.width_of(next_id);
                if next_width > 1 {
                    for member in chain {
                        if let Some(plan) = self.nodes[member.index()].as_mut() {
                            plan.width = next_width;
                            plan.narrowed = None;
                        }
                    }

                    break;
                }

                let stage = self.prepared[next_id.index()].as_ref();
                if is_promotable_upload_filter(next_node, stage, next_width) {
                    chain.push(next_id);
                    current = next_id;
                    continue;
                }

                break;
            }
        }
    }

    /// Places every node into a region from scratch, in topological order.
    fn place_regions(&mut self) {
        self.regions.clear();

        let graph = self.graph;
        for id in graph.order() {
            self.place_in_region(*id);
        }
    }

    /// Places one node into a region, following a producer's region or opening a new one.
    fn place_in_region(&mut self, id: NodeId) {
        let width = self.width_of(id);
        let node = self.graph.node(id);
        let sources: Vec<NodeId> = node.inputs().iter().map(|edge| edge.source()).collect();

        if runs_alone(node, &self.prepared) {
            self.open_region(id, width);
            return;
        }

        if matches!(node.role(), NodeRole::Crossing(_)) && !self.is_only_consumer(id, &sources) {
            self.open_region(id, width);
            return;
        }

        if let Some(region) = self.provider_region_to_join(id, &sources, width) {
            self.join_region(id, region);
            return;
        }

        match self.shared_producer_region(&sources, width, node.route()) {
            Some(region) => self.join_region(id, region),
            None => {
                self.open_region(id, width);
            },
        }
    }

    fn is_only_consumer(&self, id: NodeId, sources: &[NodeId]) -> bool {
        sources
            .iter()
            .all(|source| self.graph.node(*source).consumers() == [id])
    }

    /// The region of the host or device provider a metadata provider reads, when it may join it.
    ///
    /// It may when it is that provider's only consumer, and both run one wide.
    fn provider_region_to_join(&self, id: NodeId, sources: &[NodeId], width: usize) -> Option<RegionId> {
        let node = self.graph.node(id);
        if !matches!(node.role(), NodeRole::Provider(_)) {
            return None;
        }

        let [source] = sources else {
            return None;
        };

        let producer = self.graph.node(*source);
        if !runs_alone(producer, &self.prepared) || producer.consumers() != [id] {
            return None;
        }

        let candidate = self.region_of(*source);
        let region = &self.regions[candidate.index()];

        (width == 1 && region.width == 1).then_some(candidate)
    }

    /// The one region every input already shares, when its width matches this node's own.
    ///
    /// A sealed input never counts, so a node reading one heads a region of its own. Neither does
    /// a region headed by a host or device provider. A node with a route only joins a region
    /// routed on that same layer, or on none yet.
    fn shared_producer_region(
        &self,
        sources: &[NodeId],
        width: usize,
        route: Option<ChunkRoute>,
    ) -> Option<RegionId> {
        let first_source = *sources.first()?;

        let any_sealed = sources.iter().any(|source| self.sealed[source.index()]);
        if any_sealed {
            return None;
        }

        let candidate = self.region_of(first_source);

        let all_agree = sources.iter().all(|source| self.region_of(*source) == candidate);
        if !all_agree {
            return None;
        }

        let region = &self.regions[candidate.index()];
        let head = self.graph.node(region.head);
        if runs_alone(head, &self.prepared) {
            return None;
        }

        let same_route = route.is_none() || region.route.is_none() || route == region.route;

        (region.width == width && same_route).then_some(candidate)
    }

    fn region_of(&self, id: NodeId) -> RegionId {
        self.nodes[id.index()]
            .as_ref()
            .map(NodePlan::region)
            .expect("a producer is placed into a region before its consumer, since order is topological")
    }

    /// Adds a node to an existing region.
    ///
    /// A region with no chunk route yet takes the node's own, when it has one.
    fn join_region(&mut self, id: NodeId, region: RegionId) {
        let joined = &mut self.regions[region.index()];
        joined.nodes.push(id);

        if joined.route.is_none() {
            joined.route = self.graph.node(id).route();
        }

        self.set_region(id, region);
    }

    /// Opens a region headed by the given node, with its exchanges set from the rules.
    ///
    /// An aggregate exists above one worker. A disperse exists when the head node has an input
    /// to route, and either the region runs above one worker or the head has more than one
    /// input to pair.
    fn open_region(&mut self, head: NodeId, width: usize) -> RegionId {
        let id = RegionId::new(self.regions.len());
        let head_inputs = self.graph.node(head).inputs().len();
        let chunk_authority = self.prepared[head.index()]
            .as_ref()
            .and_then(PreparedStage::chunk_authority);

        self.regions.push(Region {
            id,
            width,
            head,
            nodes: vec![head],
            chunk_authority,
            route: self.graph.node(head).route(),
            routing: Routing::ByChunk,
            disperse: head_inputs > 0 && (width > 1 || head_inputs > 1),
            aggregate: width > 1,
            exits: Vec::new(),
        });

        self.set_region(head, id);
        id
    }

    fn set_region(&mut self, id: NodeId, region: RegionId) {
        if let Some(node) = self.nodes[id.index()].as_mut() {
            node.region = region;
        }
    }

    /// Records which node in each region an edge outside it reads from.
    ///
    /// Runs once every node has a region, since a node's own consumers are only known to have
    /// settled once the whole graph has been walked.
    fn compute_exits(&mut self) {
        let regions_of: Vec<Option<RegionId>> = self
            .nodes
            .iter()
            .map(|plan| plan.as_ref().map(NodePlan::region))
            .collect();
        let graph = self.graph;

        for region in &mut self.regions {
            let region_id = region.id;

            region.exits = region
                .nodes
                .iter()
                .copied()
                .filter(|&id| {
                    graph
                        .node(id)
                        .consumers()
                        .iter()
                        .any(|consumer| regions_of[consumer.index()] != Some(region_id))
                })
                .collect();
        }
    }

    /// Seals one branch in every region with more than one exit, returning whether any node was
    /// newly sealed.
    fn seal_regions_with_many_exits(&mut self) -> bool {
        let mut to_seal = Vec::new();

        for region in &self.regions {
            if region.exits.len() > 1 {
                let branch = self.branch_of(region);
                to_seal.extend(branch);
            }
        }

        let mut sealed_any = false;
        for id in to_seal {
            let already_sealed = self.sealed[id.index()];
            self.sealed[id.index()] = true;
            sealed_any |= !already_sealed;
        }

        sealed_any
    }

    /// The nodes to seal so a region's earliest exit stops sharing the region with another.
    ///
    /// The earliest exit is sealed itself when another member reads it. Otherwise its producers
    /// inside the region are sealed, since the region branches there instead.
    fn branch_of(&self, region: &Region) -> Vec<NodeId> {
        let earliest_exit = region.exits[0];
        let node = self.graph.node(earliest_exit);

        let read_inside = node
            .consumers()
            .iter()
            .any(|consumer| self.region_of(*consumer) == region.id);
        if read_inside {
            return vec![earliest_exit];
        }

        node.inputs()
            .iter()
            .map(|edge| edge.source())
            .filter(|source| self.region_of(*source) == region.id)
            .collect()
    }

    /// Settles how each region routes, once every node has joined one.
    ///
    /// A region routes by frame only when every node in it is frame mode, since its nodes run
    /// inside one worker as a unit and the most demanding of them decides what that unit needs.
    fn compute_routing(&mut self) {
        let mut modes = Vec::with_capacity(self.regions.len());

        for region in &self.regions {
            let greatest = region
                .nodes
                .iter()
                .filter_map(|id| self.nodes[id.index()].as_ref())
                .map(NodePlan::granularity)
                .max();

            let mode = match greatest {
                Some(Granularity::Frame) => Routing::ByFrame,
                _ => Routing::ByChunk,
            };

            modes.push(mode);
        }

        for (region, mode) in self.regions.iter_mut().zip(modes) {
            region.routing = mode;

            for &id in &region.nodes {
                if let Some(node) = self.nodes[id.index()].as_mut() {
                    node.routing = mode;
                }
            }
        }
    }

    /// Reports a stage that runs off the device but has no side settled yet.
    fn check_side_settled(&mut self, id: NodeId) {
        let Some(stage) = self.prepared[id.index()].as_ref() else {
            return;
        };

        let node = self.graph.node(id);
        if stage.residency() == Residency::Device || node.residency().is_some() {
            return;
        }

        let message = format!(
            "{} does not run on the gpu, so transfers must be placed before planning",
            node.name()
        );

        self.diagnostics.push(Diagnostic::error(
            DiagnosticCode::TransfersNotPlaced,
            stage_path(node.kind(), node.name()),
            node.span(),
            message,
        ));
    }

    fn report_zero_workers(&mut self, id: NodeId) {
        let node = self.graph.node(id);
        let message = format!(
            "{} asked for zero workers, but a stage runs at least one worker",
            node.name()
        );

        self.diagnostics.push(Diagnostic::error(
            DiagnosticCode::InvalidWorkers,
            stage_path(node.kind(), node.name()),
            node.span(),
            message,
        ));
    }

    fn report_whole_stream(&mut self, id: NodeId) {
        let node = self.graph.node(id);
        let message = format!(
            "{} takes the whole stream at once, so it runs one worker wide",
            node.name()
        );

        self.diagnostics.push(Diagnostic::error(
            DiagnosticCode::InvalidWorkers,
            stage_path(node.kind(), node.name()),
            node.span(),
            message,
        ));
    }

    fn finish(self) -> Result<ExecutionPlan, Diagnostics> {
        if self.diagnostics.has_errors() {
            return Err(self.diagnostics);
        }

        let nodes = self
            .nodes
            .into_iter()
            .map(|plan| plan.expect("every node is decided while walking the topological order"))
            .collect();

        Ok(ExecutionPlan {
            nodes,
            regions: self.regions,
        })
    }
}

/// A width the pipeline or the stage asked for, labelled with `reason` when it is one.
fn asked_width(workers: usize, reason: Narrowed) -> (usize, Option<Narrowed>) {
    if workers == 1 {
        return (workers, Some(reason));
    }

    (workers, None)
}

/// Applies a node's granularity to the width it would otherwise run at.
///
/// A node whose granularity is the whole stream always ends up one wide, and the reason recorded
/// then names the granularity rather than whatever reason the pre-clamp width carried, since a
/// stage that only ever takes the whole stream could never have widened at any candidate width.
/// The one exception is a candidate that was never asked to widen at all, since a source really
/// is one wide because nothing asked.
fn clamp_to_granularity(
    granularity: Granularity,
    candidate: usize,
    reason: Option<Narrowed>,
) -> (usize, Option<Narrowed>) {
    if granularity != Granularity::Stream {
        let narrowed = if candidate == 1 { reason } else { None };
        return (candidate, narrowed);
    }

    if reason == Some(Narrowed::NotAsked) {
        return (1, reason);
    }

    (1, Some(Narrowed::Granularity))
}

/// Whether `node` is a stateless GPU frame filter eligible to widen with an upload chain.
fn is_promotable_upload_filter(node: &Node, stage: Option<&PreparedStage>, width: usize) -> bool {
    if width != 1 {
        return false;
    }

    if *node.role() != NodeRole::Stage || node.kind() != StageKind::Filter {
        return false;
    }

    if node.workers().is_some() || node.route().is_some() {
        return false;
    }

    let Some(stage) = stage else {
        return false;
    };

    let has_suggested = stage.suggested_workers().is_some_and(|count| count > 0);
    if has_suggested {
        return false;
    }

    stage.residency() == Residency::Device && stage.parallelism().granularity() == Granularity::Frame
}

/// The single consumer of `upload` when every input of that consumer comes from `upload`.
fn sole_upload_consumer(graph: &CompiledGraph, upload: NodeId) -> Option<NodeId> {
    let consumers = graph.node(upload).consumers();
    let first = *consumers.first()?;
    if !consumers.iter().all(|&consumer| consumer == first) {
        return None;
    }

    let all_from_upload = graph
        .node(first)
        .inputs()
        .iter()
        .all(|edge| edge.source() == upload);
    all_from_upload.then_some(first)
}

fn is_sole_host_upload_entry(graph: &CompiledGraph, node: &Node, sides: &[Residency]) -> bool {
    let inputs = node.inputs();
    let Some(first) = inputs.first() else {
        return false;
    };

    let host_source = first.source();
    if sides[host_source.index()] != Residency::Host {
        return false;
    }

    let all_from_source = inputs.iter().all(|edge| edge.source() == host_source);
    if !all_from_source {
        return false;
    }

    graph
        .node(host_source)
        .consumers()
        .iter()
        .filter(|&&consumer| sides[consumer.index()] == Residency::Device)
        .all(|&consumer| consumer == node.id())
}

fn promote_chain_widths(
    graph: &CompiledGraph,
    start: NodeId,
    prepared: &[Option<PreparedStage>],
    widths: &mut [usize],
) {
    let mut current = start;
    let mut chain = vec![start];

    while let Some(next_id) = sole_upload_consumer(graph, current) {
        let next_node = graph.node(next_id);
        if runs_alone(next_node, prepared) {
            break;
        }

        let next_width = widths[next_id.index()];
        if next_width > 1 {
            for member in chain {
                widths[member.index()] = next_width;
            }

            break;
        }

        let stage = prepared[next_id.index()].as_ref();
        if is_promotable_upload_filter(next_node, stage, next_width) {
            chain.push(next_id);
            current = next_id;
            continue;
        }

        break;
    }
}

fn follow_inputs(node: &Node, authority: Option<usize>, sides: &[Residency]) -> Residency {
    let by_authority = authority.and_then(|slot| node.inputs().iter().find(|edge| edge.slot() == slot));
    let edge = by_authority.or_else(|| node.inputs().first());

    edge.map(|edge| sides[edge.source().index()])
        .unwrap_or(Residency::Device)
}

impl CompiledGraph {
    /// Estimates how many independent compute queues this graph can use before a device is opened.
    pub fn queue_estimate(&self, registry: &PipelineRegistry) -> QueueEstimate {
        let mut diagnostics = Diagnostics::new();
        let prepared = self.prepare_stages(registry, &mut diagnostics);

        let mut sides = vec![Residency::Device; self.len()];
        let mut can_widen = vec![false; self.len()];
        let mut widths = vec![1usize; self.len()];

        for &id in self.order() {
            let node = self.node(id);
            let stage = prepared[id.index()].as_ref();

            let side = match (node.role(), stage) {
                (NodeRole::Crossing(crossing), _) => crossing.to_side(),
                (_, Some(stage)) => match stage.residency() {
                    Residency::Either => follow_inputs(node, stage.chunk_authority(), &sides),
                    fixed => fixed,
                },
                (NodeRole::Provider(placement), None) => {
                    let registered = registry.provider_side(placement.kind).unwrap_or(placement.side);
                    match registered {
                        Residency::Either => follow_inputs(node, None, &sides),
                        fixed => fixed,
                    }
                },
                (_, None) => match node.kind() {
                    StageKind::Filter | StageKind::Mask => Residency::Device,
                    StageKind::Source | StageKind::Provider | StageKind::Crossing | StageKind::Sink => {
                        Residency::Host
                    },
                },
            };
            sides[id.index()] = side;

            let widenable = match stage {
                Some(stage) => stage.parallelism().granularity() != Granularity::Stream,
                None => matches!(node.kind(), StageKind::Filter | StageKind::Mask),
            };
            can_widen[id.index()] = widenable;

            let width = if !widenable {
                1
            } else if let Some(workers) = node.workers() {
                workers.max(1)
            } else if let Some(suggested) = stage
                .and_then(PreparedStage::suggested_workers)
                .filter(|workers| *workers > 0)
            {
                suggested
            } else {
                inherited_width(node, &widths)
            };
            widths[id.index()] = width;
        }

        let has_uploads = self
            .nodes()
            .iter()
            .any(|node| *node.role() == NodeRole::Crossing(Crossing::Upload));

        for &id in self.order() {
            let node = self.node(id);

            if has_uploads {
                if *node.role() == NodeRole::Crossing(Crossing::Upload) {
                    promote_chain_widths(self, id, &prepared, &mut widths);
                }
            } else if sides[id.index()] == Residency::Device
                && is_promotable_upload_filter(node, prepared[id.index()].as_ref(), widths[id.index()])
                && is_sole_host_upload_entry(self, node, &sides)
            {
                promote_chain_widths(self, id, &prepared, &mut widths);
            }
        }

        let mut gpu_head: Vec<Option<NodeId>> = vec![None; self.len()];
        let mut total_slots = 0usize;
        let mut widenable_gpu_heads = 0usize;

        for &id in self.order() {
            let node = self.node(id);
            if sides[id.index()] == Residency::Host || *node.role() == NodeRole::Crossing(Crossing::Upload) {
                continue;
            }

            if let Some(head) = joined_gpu_head(self, node, &prepared, &sides, &widths, &gpu_head) {
                gpu_head[id.index()] = Some(head);
            } else {
                gpu_head[id.index()] = Some(id);
                total_slots = total_slots.saturating_add(widths[id.index()]);
                if can_widen[id.index()] {
                    widenable_gpu_heads += 1;
                }
            }
        }

        let requested_queues = if total_slots <= 1 {
            0
        } else {
            total_slots.min(MAX_REQUESTED_QUEUES) as u32
        };

        QueueEstimate {
            requested_queues,
            widenable_gpu_heads,
        }
    }
}

fn inherited_width(node: &Node, widths: &[usize]) -> usize {
    let inputs = node.inputs();
    let Some(first) = inputs.first() else {
        return 1;
    };

    let leading = widths[first.source().index()];
    let agrees = inputs.iter().all(|edge| widths[edge.source().index()] == leading);
    if agrees { leading } else { 1 }
}

fn joined_gpu_head(
    graph: &CompiledGraph,
    node: &Node,
    prepared: &[Option<PreparedStage>],
    sides: &[Residency],
    widths: &[usize],
    gpu_head: &[Option<NodeId>],
) -> Option<NodeId> {
    if runs_alone(node, prepared) || node.inputs().is_empty() {
        return None;
    }

    let width = widths[node.id().index()];
    let mut shared_head: Option<NodeId> = None;

    for edge in node.inputs() {
        let source = edge.source();
        if sides[source.index()] != Residency::Device {
            return None;
        }

        if runs_alone(graph.node(source), prepared) || widths[source.index()] != width {
            return None;
        }

        let head = gpu_head[source.index()]?;
        match shared_head {
            Some(existing) if existing != head => return None,
            Some(_) => {},
            None => shared_head = Some(head),
        }
    }

    shared_head
}
