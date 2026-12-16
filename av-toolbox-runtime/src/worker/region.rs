use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use av_toolbox_core::{Crossing, StageError};
use av_toolbox_gpu::{AnyItem, ChunkRoute, FrameContext, MetaRecord};
use av_toolbox_graph::{NodeId, StageBox};

use super::inbox::{Inbox, Offered, WaitingMarker};
use super::node::{deliver_record, end_node, run_node, start_node};
use super::unload::{PendingUnloads, StepFlow, WorkerOutput};
use crate::artefacts::ArtefactCollector;
use crate::chunks::chunk_in;
use crate::profile::{Counted, Profiler};
use crate::{Flow, RunError};

const STRAY_RECORDS: &str =
    "records can only be made while a stage produces, processes, selects, consumes or ends a stream";

/// One node's output filling one of another node's input slots.
#[derive(Debug, Clone, Copy)]
pub struct Feed {
    pub producer: NodeId,
    pub slot: usize,
}

/// How a region's nodes feed each other.
///
/// `feeds` holds one entry per node after the head, in the same order those nodes appear in
/// [RegionRunner]'s own node list. Each entry lists which producer fills which of that node's
/// input slots. `exits` names the nodes whose output leaves the region. `paths` names each stage
/// node, so what it emits is filed under that name. `chunked` names the nodes given one chunk at a
/// time, which are restarted whenever their inputs move to a new one. `routes` names the layer
/// each node reads its chunk from, and how. `authorities` names, per node, the input slot its chunk is read
/// from, falling back to its lowest filled slot. `frame_routed` marks a region whose output is
/// returned per input frame, so a filter returning no frames is an error.
#[derive(Debug)]
pub struct RegionEdges {
    feeds: Vec<Vec<Feed>>,
    exits: Vec<NodeId>,
    paths: HashMap<NodeId, Arc<str>>,
    chunked: HashSet<NodeId>,
    routes: HashMap<NodeId, ChunkRoute>,
    authorities: HashMap<NodeId, usize>,
    frame_routed: bool,
}

impl RegionEdges {
    pub fn new(feeds: Vec<Vec<Feed>>, exits: Vec<NodeId>) -> Self {
        Self {
            feeds,
            exits,
            paths: HashMap::new(),
            chunked: HashSet::new(),
            routes: HashMap::new(),
            authorities: HashMap::new(),
            frame_routed: false,
        }
    }

    /// The same edges, filing what each named node emits under its path.
    pub fn with_paths(mut self, paths: HashMap<NodeId, Arc<str>>) -> Self {
        self.paths = paths;
        self
    }

    /// The same edges, restarting each of `chunked` whenever its inputs move to a new chunk.
    pub fn with_chunked(mut self, chunked: HashSet<NodeId>) -> Self {
        self.chunked = chunked;
        self
    }

    /// The same edges, reading each node's chunk from the route `routes` names for it.
    pub fn with_routes(mut self, routes: HashMap<NodeId, ChunkRoute>) -> Self {
        self.routes = routes;
        self
    }

    /// The same edges, reading each node's chunk from the input slot `authorities` names for it.
    pub fn with_authorities(mut self, authorities: HashMap<NodeId, usize>) -> Self {
        self.authorities = authorities;
        self
    }

    /// The same edges, for a region whose frames are each handed back on their own.
    pub fn frame_routed(mut self) -> Self {
        self.frame_routed = true;
        self
    }
}

/// Runs one region's nodes, in topological order, on one thread.
///
/// The head is the only node whose inputs come from outside the region, so [RegionRunner::run]
/// hands it the bundle directly. Every other node's inputs are assembled from other nodes already
/// run in this same list, following the region's edges.
///
/// Every node after the head keeps one queue per feed, holding what its producers emitted until
/// every feed has an item ready, so a node whose producers lag each other still sees matching frames.
///
/// A record keeps its place among the items around it. A node passes one on once it has taken every
/// item that arrived ahead of it, and a meta sink reads it instead of passing it on.
pub struct RegionRunner {
    nodes: Vec<(NodeId, StageBox)>,
    edges: RegionEdges,
    positions: HashMap<NodeId, usize>,
    inboxes: Vec<Inbox>,
    offered: Offered,
    last_chunks: Vec<Option<u64>>,
    unloads: Vec<Option<PendingUnloads>>,
    route: Option<ChunkRoute>,
    profiler: Option<Arc<Profiler>>,
    artefacts: Option<Arc<ArtefactCollector>>,
}

impl RegionRunner {
    pub fn new(nodes: Vec<(NodeId, StageBox)>, edges: RegionEdges) -> Self {
        let positions = nodes
            .iter()
            .enumerate()
            .map(|(position, (id, _))| (*id, position))
            .collect();
        let inboxes = edges.feeds.iter().map(|feeds| Inbox::new(feeds.len())).collect();
        let offered = Offered::fed_by(1);

        let last_chunks = vec![None; nodes.len()];
        let unloads = (0..nodes.len()).map(|_| None).collect();

        Self {
            nodes,
            edges,
            positions,
            inboxes,
            offered,
            last_chunks,
            unloads,
            route: None,
            profiler: None,
            artefacts: None,
        }
    }

    /// The route the region was planned to route its chunks on.
    pub(crate) fn route(&self) -> Option<ChunkRoute> {
        self.route
    }

    /// The same runner, routing its chunks on `route`.
    pub(crate) fn routed_on(mut self, route: Option<ChunkRoute>) -> Self {
        self.route = route;
        self
    }

    /// The same runner, offered records from outside by `links` upstream edges.
    ///
    /// Only a region fed by several links checks what it is offered for repeats, since one link never
    /// carries a record twice. A region is fed by one link unless told otherwise.
    pub(crate) fn fed_by(mut self, links: usize) -> Self {
        self.offered = Offered::fed_by(links);
        self
    }

    /// The same runner, timing every stage call through `profiler` when there is one.
    pub(crate) fn profiled(mut self, profiler: Option<Arc<Profiler>>) -> Self {
        self.profiler = profiler;
        if self.profiler.is_some() {
            self.unloads.fill_with(|| None);
        }
        self
    }

    /// The same runner, handing what its nodes build to `artefacts`.
    pub(crate) fn collecting(mut self, artefacts: Arc<ArtefactCollector>) -> Self {
        self.artefacts = Some(artefacts);
        self
    }

    /// Enables async `Crossing::Unload` readback pipelining up to `depth` batches in flight.
    ///
    /// Disabled automatically when `depth <= 1` or profiling is active.
    pub(crate) fn with_async_unload(mut self, depth: usize) -> Self {
        if depth <= 1 || self.profiler.is_some() {
            self.unloads.fill_with(|| None);
            return self;
        }

        for (slot, (_, stage)) in self.unloads.iter_mut().zip(self.nodes.iter()) {
            if matches!(stage, StageBox::Crossing(Crossing::Unload)) {
                *slot = Some(PendingUnloads::new(depth));
            } else {
                *slot = None;
            }
        }

        self
    }

    /// Whether any `Crossing::Unload` node in this region currently holds an in-flight readback.
    pub(crate) fn has_pending_unloads(&self) -> bool {
        self.unloads.iter().flatten().any(PendingUnloads::has_pending)
    }

    /// Signals the start of a chunk to every node in the region.
    pub fn start(&mut self, context: &mut FrameContext) -> Result<(), RunError> {
        self.last_chunks.fill(None);

        for (id, stage) in &mut self.nodes {
            start_node(*id, stage, context)?;
            refuse_stray_records(*id, context)?;
        }

        Ok(())
    }

    /// Holds records that reached the region from outside.
    ///
    /// They leave through the head, ahead of its next output, or after its end flush. A region fed by
    /// several links leaves out any record it was already offered since it last ended.
    pub fn offer_records(&mut self, records: Vec<MetaRecord>) {
        for record in records {
            self.offered.offer(record);
        }
    }

    /// Runs the region once over `bundle`, the head's inputs, returning what its exits produced.
    ///
    /// Records offered to the region leave ahead of the head's output, behind anything the head flushed
    /// for a chunk it restarted on.
    pub fn run(
        &mut self,
        context: &mut FrameContext,
        bundle: Vec<Option<AnyItem>>,
    ) -> Result<Vec<Flow>, RunError> {
        let steps = self.run_step(context, bundle, None)?;
        Ok(flows_only(steps))
    }

    /// Drains all in-flight async `Crossing::Unload` readbacks without touching offered records.
    pub(crate) fn drain_unloads(&mut self, context: &mut FrameContext) -> Result<Vec<Flow>, RunError> {
        let steps = self.drain_step(context)?;
        Ok(flows_only(steps))
    }

    /// Runs one frame-routed `unit` through the region, emitting items, records, and `EndOfUnit`.
    pub(crate) fn run_unit(
        &mut self,
        context: &mut FrameContext,
        unit: u64,
        bundle: Vec<Option<AnyItem>>,
    ) -> Result<Vec<WorkerOutput>, RunError> {
        let steps = self.run_step(context, bundle, Some(unit))?;
        Ok(steps.into_iter().map(WorkerOutput::from).collect())
    }

    /// Drains all in-flight async `Crossing::Unload` readbacks for an exchanged worker.
    pub(crate) fn drain_unit_unloads(
        &mut self,
        context: &mut FrameContext,
    ) -> Result<Vec<WorkerOutput>, RunError> {
        let steps = self.drain_step(context)?;
        Ok(steps.into_iter().map(WorkerOutput::from).collect())
    }

    /// Flushes every node in topological order for an exchanged worker, preserving `EndOfUnit`.
    pub(crate) fn end_unit(
        &mut self,
        context: &mut FrameContext,
        ended: Option<u64>,
    ) -> Result<Vec<WorkerOutput>, RunError> {
        let steps = self.end_step(context, ended)?;
        Ok(steps.into_iter().map(WorkerOutput::from).collect())
    }

    /// Flushes every node in topological order, threading each flush through its consumers.
    ///
    /// A node downstream of the flushing one is run on whatever the upstream flush produced,
    /// exactly like a normal step, before its own flush is taken. That way anything the
    /// downstream node ends up holding because of the upstream flush is captured too. Every record
    /// still waiting in the region leaves after the end flush of the node it is waiting at. A meta sink
    /// reads the records waiting at it before it ends.
    ///
    /// `ended` is the chunk being ended, when the caller knows it. A node files its artefacts under the
    /// chunk it last ran on, or under `ended` when it has none. In a region routed by frame, a node not
    /// given one chunk at a time files them under no chunk instead. A node given one chunk at a time
    /// that is left with no chunk has its artefacts discarded.
    pub fn end(&mut self, context: &mut FrameContext, ended: Option<u64>) -> Result<Vec<Flow>, RunError> {
        let steps = self.end_step(context, ended)?;
        Ok(flows_only(steps))
    }

    fn run_step(
        &mut self,
        context: &mut FrameContext,
        bundle: Vec<Option<AnyItem>>,
        unit: Option<u64>,
    ) -> Result<Vec<StepFlow>, RunError> {
        let mut outputs: Vec<Vec<StepFlow>> = Vec::with_capacity(self.nodes.len());

        let offered = self.offered.take();
        let head_id = self.nodes[0].0;

        let head_output = if let Some(pending) = self.unloads[0].as_mut() {
            let mut produced = Vec::new();
            for record in offered {
                pending.push_record(record, &mut produced);
            }
            if let Some(item) = bundle.into_iter().next().flatten() {
                pending.push_item(head_id, context, item, &mut produced)?;
            }
            if let Some(unit) = unit {
                pending.push_end_of_unit(unit, &mut produced);
            }
            produced
        } else {
            let mut head_watch = NodeWatch {
                chunked: self.edges.chunked.contains(&head_id),
                frame_routed: self.edges.frame_routed,
                authority: self.edges.authorities.get(&head_id).copied(),
                route: self.edges.routes.get(&head_id).copied(),
                last: &mut self.last_chunks[0],
                artefacts: self.artefacts.as_deref(),
                profiler: self.profiler.as_deref(),
            };
            let mut raw = step_node(&mut self.nodes[0], &mut head_watch, context, bundle, offered)?;
            stamp(&self.edges.paths, head_id, &mut raw);
            let mut produced: Vec<StepFlow> = raw.into_iter().map(StepFlow::Flow).collect();
            if let Some(unit) = unit {
                produced.push(StepFlow::EndOfUnit(unit));
            }
            produced
        };
        outputs.push(head_output);

        for index in 1..self.nodes.len() {
            let feeds = &self.edges.feeds[index - 1];
            let inbox = &mut self.inboxes[index - 1];
            enqueue(feeds, inbox, &outputs, &self.positions);

            let node = self.nodes[index].0;
            let produced = if let Some(pending) = self.unloads[index].as_mut() {
                let mut produced = Vec::new();
                feed_pending_unload(node, feeds, inbox, pending, context, &mut produced)?;
                produced
            } else {
                let mut watch = NodeWatch {
                    chunked: self.edges.chunked.contains(&node),
                    frame_routed: self.edges.frame_routed,
                    authority: self.edges.authorities.get(&node).copied(),
                    route: self.edges.routes.get(&node).copied(),
                    last: &mut self.last_chunks[index],
                    artefacts: self.artefacts.as_deref(),
                    profiler: self.profiler.as_deref(),
                };
                let mut produced = run_fed(feeds, inbox, &mut self.nodes[index], &mut watch, context)?;
                stamp_step_flows(&self.edges.paths, node, &mut produced);
                produced
            };
            outputs.push(produced);
        }

        let exits = collect_step_exits(&self.edges.exits, &self.positions, &outputs);
        Ok(exits)
    }

    fn drain_step(&mut self, context: &mut FrameContext) -> Result<Vec<StepFlow>, RunError> {
        let mut outputs: Vec<Vec<StepFlow>> = Vec::with_capacity(self.nodes.len());

        let head_id = self.nodes[0].0;
        let head_output = if let Some(pending) = self.unloads[0].as_mut() {
            let mut drained = Vec::new();
            pending.drain_all(head_id, &mut drained)?;
            drained
        } else {
            Vec::new()
        };
        outputs.push(head_output);

        for index in 1..self.nodes.len() {
            let feeds = &self.edges.feeds[index - 1];
            let inbox = &mut self.inboxes[index - 1];
            enqueue(feeds, inbox, &outputs, &self.positions);

            let node = self.nodes[index].0;
            let produced = if let Some(pending) = self.unloads[index].as_mut() {
                let mut produced = Vec::new();
                feed_pending_unload(node, feeds, inbox, pending, context, &mut produced)?;
                pending.drain_all(node, &mut produced)?;
                produced
            } else if !feeds.is_empty() {
                let mut watch = NodeWatch {
                    chunked: self.edges.chunked.contains(&node),
                    frame_routed: self.edges.frame_routed,
                    authority: self.edges.authorities.get(&node).copied(),
                    route: self.edges.routes.get(&node).copied(),
                    last: &mut self.last_chunks[index],
                    artefacts: self.artefacts.as_deref(),
                    profiler: self.profiler.as_deref(),
                };
                let mut produced = run_fed(feeds, inbox, &mut self.nodes[index], &mut watch, context)?;
                stamp_step_flows(&self.edges.paths, node, &mut produced);
                produced
            } else {
                Vec::new()
            };
            outputs.push(produced);
        }

        debug_assert!(!self.has_pending_unloads());

        let exits = collect_step_exits(&self.edges.exits, &self.positions, &outputs);
        Ok(exits)
    }

    fn end_step(
        &mut self,
        context: &mut FrameContext,
        ended: Option<u64>,
    ) -> Result<Vec<StepFlow>, RunError> {
        let mut outputs: Vec<Vec<StepFlow>> = Vec::with_capacity(self.nodes.len());

        let head_id = self.nodes[0].0;
        let offered = self.offered.drain();

        let head_flush = if let Some(pending) = self.unloads[0].as_mut() {
            let mut flushed = Vec::new();
            pending.drain_all(head_id, &mut flushed)?;
            for record in offered {
                flushed.push(StepFlow::Flow(Flow::Record(record)));
            }
            flushed
        } else {
            let head_chunked = self.edges.chunked.contains(&head_id);
            let head_tagging = Tagging {
                chunked: head_chunked,
                frame_routed: self.edges.frame_routed,
            };
            let head_chunk = ending_chunk(head_tagging, self.last_chunks[0], ended);
            let head_watch = EndWatch {
                chunk: head_chunk,
                discarding: head_chunked && head_chunk.is_none(),
                artefacts: self.artefacts.as_deref(),
                profiler: self.profiler.as_deref(),
            };
            let (head_id, head_stage) = &mut self.nodes[0];
            let mut raw = end_owing(*head_id, head_stage, context, head_watch, offered)?;
            stamp(&self.edges.paths, *head_id, &mut raw);
            raw.into_iter().map(StepFlow::Flow).collect()
        };
        outputs.push(head_flush);

        for index in 1..self.nodes.len() {
            let feeds = &self.edges.feeds[index - 1];
            let inbox = &mut self.inboxes[index - 1];
            enqueue(feeds, inbox, &outputs, &self.positions);

            let node = self.nodes[index].0;
            let flushed = if let Some(pending) = self.unloads[index].as_mut() {
                let mut flushed = Vec::new();
                feed_pending_unload(node, feeds, inbox, pending, context, &mut flushed)?;

                let leftover: Vec<usize> = inbox.queues.iter().map(VecDeque::len).collect();
                if leftover.iter().any(|&count| count > 0) {
                    return Err(RunError::UnpairedFeeds { node, leftover });
                }

                for marker in inbox.drain() {
                    push_marker_to_pending(pending, marker, &mut flushed);
                }
                pending.drain_all(node, &mut flushed)?;
                flushed
            } else {
                let watch = NodeWatch {
                    chunked: self.edges.chunked.contains(&node),
                    frame_routed: self.edges.frame_routed,
                    authority: self.edges.authorities.get(&node).copied(),
                    route: self.edges.routes.get(&node).copied(),
                    last: &mut self.last_chunks[index],
                    artefacts: self.artefacts.as_deref(),
                    profiler: self.profiler.as_deref(),
                };
                let mut flushed = end_fed(feeds, inbox, &mut self.nodes[index], watch, ended, context)?;
                stamp_step_flows(&self.edges.paths, node, &mut flushed);
                flushed
            };
            outputs.push(flushed);
        }

        let exits = collect_step_exits(&self.edges.exits, &self.positions, &outputs);
        Ok(exits)
    }
}

fn flows_only(steps: Vec<StepFlow>) -> Vec<Flow> {
    steps
        .into_iter()
        .filter_map(|step| match step {
            StepFlow::Flow(flow) => Some(flow),
            StepFlow::EndOfUnit(_) => None,
        })
        .collect()
}

fn push_marker_to_pending(pending: &mut PendingUnloads, marker: WaitingMarker, out: &mut Vec<StepFlow>) {
    match marker {
        WaitingMarker::Record(record) => pending.push_record(record, out),
        WaitingMarker::EndOfUnit(unit) => pending.push_end_of_unit(unit, out),
    }
}

fn feed_pending_unload(
    node: NodeId,
    feeds: &[Feed],
    inbox: &mut Inbox,
    pending: &mut PendingUnloads,
    context: &FrameContext,
    out: &mut Vec<StepFlow>,
) -> Result<(), RunError> {
    for marker in inbox.due() {
        push_marker_to_pending(pending, marker, out);
    }

    let ready = ready_count(&inbox.queues);
    for _ in 0..ready {
        let slots = take_inputs(node, feeds, &mut inbox.queues)?;
        inbox.consumed += 1;

        let item = slots
            .into_iter()
            .flatten()
            .next()
            .expect("unload crossing has one input");
        pending.push_item(node, context, item, out)?;

        for marker in inbox.due() {
            push_marker_to_pending(pending, marker, out);
        }
    }

    Ok(())
}

/// Hands each of `records` on from `node`, in order.
///
/// A meta sink reads each one itself. Any other node passes it on at the end of `produced`.
fn release(
    node: NodeId,
    stage: &mut StageBox,
    context: &mut FrameContext,
    records: Vec<MetaRecord>,
    produced: &mut Vec<Flow>,
) -> Result<(), RunError> {
    for record in records {
        let delivered = deliver_record(node, stage, context, &record)?;
        refuse_stray_records(node, context)?;

        if !delivered {
            produced.push(Flow::Record(record));
        }
    }

    Ok(())
}

fn release_markers(
    node: NodeId,
    stage: &mut StageBox,
    context: &mut FrameContext,
    markers: Vec<WaitingMarker>,
    produced: &mut Vec<StepFlow>,
) -> Result<(), RunError> {
    for marker in markers {
        match marker {
            WaitingMarker::Record(record) => {
                let delivered = deliver_record(node, stage, context, &record)?;
                refuse_stray_records(node, context)?;

                if !delivered {
                    produced.push(StepFlow::Flow(Flow::Record(record)));
                }
            },
            WaitingMarker::EndOfUnit(unit) => produced.push(StepFlow::EndOfUnit(unit)),
        }
    }

    Ok(())
}

/// The records a node made during its last call, checked and ready to place after that call's output.
fn taken_records(node: NodeId, context: &mut FrameContext) -> Result<Vec<Flow>, RunError> {
    let records = context.take_records();
    let mut flows = Vec::with_capacity(records.len());

    for record in records {
        if let Err(reason) = MetaRecord::check_kind(record.kind()) {
            return Err(malformed_kind(node, reason));
        }

        flows.push(Flow::Record(record));
    }

    Ok(flows)
}

/// Fails naming `node` when it left records on the context during a call whose records are not taken.
fn refuse_stray_records(node: NodeId, context: &mut FrameContext) -> Result<(), RunError> {
    let stray = context.take_records();
    if stray.is_empty() {
        return Ok(());
    }

    Err(stray_records(node))
}

fn stray_records(node: NodeId) -> RunError {
    let source = StageError::msg(STRAY_RECORDS);

    RunError::Stage { node, source }
}

fn malformed_kind(node: NodeId, reason: String) -> RunError {
    let source = StageError::msg(reason);

    RunError::Stage { node, source }
}

/// What a node's runs are checked against.
struct NodeWatch<'a> {
    chunked: bool,
    frame_routed: bool,
    authority: Option<usize>,
    route: Option<ChunkRoute>,
    last: &'a mut Option<u64>,
    artefacts: Option<&'a ArtefactCollector>,
    profiler: Option<&'a Profiler>,
}

/// Runs one node, timed when the run is profiled.
fn call_node(
    id: NodeId,
    stage: &mut StageBox,
    context: &mut FrameContext,
    slots: Vec<Option<AnyItem>>,
    profiler: Option<&Profiler>,
) -> Result<Vec<AnyItem>, RunError> {
    let Some(profiler) = profiler else {
        return run_node(id, stage, context, slots);
    };

    let counted = counted_run(stage);

    profiler.time(id, counted, context, |context| {
        run_node(id, stage, context, slots)
    })
}

/// Whether one run of `stage` counts as a frame. A source run that produced nothing does not.
fn counted_run(stage: &StageBox) -> Counted {
    match stage {
        StageBox::Source(_) | StageBox::HostSource(_) => Counted::FrameIfProduced,
        _ => Counted::Frame,
    }
}

/// What ending a node needs beyond the node itself.
#[derive(Copy, Clone)]
struct EndWatch<'a> {
    /// The chunk being ended, or `None` when the node files its artefacts under no chunk.
    chunk: Option<u64>,
    /// Drops what the node built rather than collecting it, for a chunked node that saw no chunk.
    discarding: bool,
    artefacts: Option<&'a ArtefactCollector>,
    profiler: Option<&'a Profiler>,
}

/// What decides the chunk a node's artefacts are filed under as it ends.
#[derive(Copy, Clone)]
struct Tagging {
    chunked: bool,
    frame_routed: bool,
}

/// The chunk a node's artefacts are filed under as it ends.
///
/// The node uses the chunk it last ran on, or `ended` when it ran on none. A node in a region routed
/// by frame that is not given one chunk at a time keeps `last` instead, since `ended` there names a
/// unit of work, not a chunk.
fn ending_chunk(tagging: Tagging, last: Option<u64>, ended: Option<u64>) -> Option<u64> {
    if tagging.chunked || !tagging.frame_routed {
        return last.or(ended);
    }

    last
}

/// Ends one node, handing on `owed`, the records still waiting at it.
///
/// A meta sink reads them before it ends, since it has no end flush for them to follow. Any other node
/// passes them on after its end flush.
fn end_owing(
    id: NodeId,
    stage: &mut StageBox,
    context: &mut FrameContext,
    watch: EndWatch<'_>,
    owed: Vec<MetaRecord>,
) -> Result<Vec<Flow>, RunError> {
    let reads_records = matches!(stage, StageBox::MetaSink(_));

    if reads_records {
        let mut produced = Vec::new();
        release(id, stage, context, owed, &mut produced)?;

        let mut flushed = call_end(id, stage, context, watch)?;
        produced.append(&mut flushed);

        return Ok(produced);
    }

    let mut flushed = call_end(id, stage, context, watch)?;
    release(id, stage, context, owed, &mut flushed)?;

    Ok(flushed)
}

/// Ends one node, placing the records it made after what it flushed.
fn call_end(
    id: NodeId,
    stage: &mut StageBox,
    context: &mut FrameContext,
    watch: EndWatch<'_>,
) -> Result<Vec<Flow>, RunError> {
    let flushed = timed_end(id, stage, context, watch)?;
    let records = taken_records(id, context)?;

    Ok(followed_by(flushed, records))
}

/// `items` as flows, followed by `records`.
fn followed_by(items: Vec<AnyItem>, records: Vec<Flow>) -> Vec<Flow> {
    let mut flows: Vec<Flow> = items.into_iter().map(Flow::Item).collect();
    flows.extend(records);

    flows
}

/// Ends one node, timed when the run is profiled.
fn timed_end(
    id: NodeId,
    stage: &mut StageBox,
    context: &mut FrameContext,
    watch: EndWatch<'_>,
) -> Result<Vec<AnyItem>, RunError> {
    let Some(profiler) = watch.profiler else {
        return end_and_collect(id, stage, context, watch);
    };

    profiler.time(id, Counted::Never, context, |context| {
        end_and_collect(id, stage, context, watch)
    })
}

/// Ends a node, then takes whatever artefacts it built for the stream or chunk that ended.
fn end_and_collect(
    id: NodeId,
    stage: &mut StageBox,
    context: &mut FrameContext,
    watch: EndWatch<'_>,
) -> Result<Vec<AnyItem>, RunError> {
    let flushed = end_node(id, stage, context)?;

    let Some(artefacts) = watch.artefacts else {
        return Ok(flushed);
    };

    match watch.discarding {
        true => artefacts.discard(id, stage, context)?,
        false => artefacts.take(id, watch.chunk, stage, context)?,
    }

    Ok(flushed)
}

/// Runs one node over one bundle of its inputs, handing `arrived` on ahead of what the bundle produces.
///
/// A node given one chunk at a time is ended and started again first when the bundle opens a new chunk,
/// and what that end flushed comes ahead of `arrived`, since those records reached the node after the
/// chunk it ended. The records a call made follow that call's items.
fn step_node(
    node: &mut (NodeId, StageBox),
    watch: &mut NodeWatch<'_>,
    context: &mut FrameContext,
    slots: Vec<Option<AnyItem>>,
    arrived: Vec<MetaRecord>,
) -> Result<Vec<Flow>, RunError> {
    let mut produced = Vec::new();

    if watch.chunked {
        let chunk = chunk_of(&slots, watch.authority, watch.route);
        let mut flushed = restart_on_new_chunk(node, watch, chunk, context)?;
        produced.append(&mut flushed);
    }

    let (id, stage) = node;
    release(*id, stage, context, arrived, &mut produced)?;

    let result = call_node(*id, stage, context, slots, watch.profiler)?;
    let records = taken_records(*id, context)?;

    let held_back = watch.frame_routed && is_filter(stage) && result.is_empty();
    if held_back {
        return Err(RunError::HeldInFrameRegion { node: *id });
    }

    let mut stepped = followed_by(result, records);
    produced.append(&mut stepped);

    Ok(produced)
}

fn is_filter(stage: &StageBox) -> bool {
    matches!(stage, StageBox::Filter(_) | StageBox::HostFilter(_))
}

/// The chunk a bundle belongs to on `route`, read from the slot `authority` names or else its lowest
/// filled slot.
fn chunk_of(slots: &[Option<AnyItem>], authority: Option<usize>, route: Option<ChunkRoute>) -> Option<u64> {
    let authoritative = authority
        .and_then(|slot| slots.get(slot))
        .and_then(Option::as_ref);
    let first_filled = slots.iter().flatten().next();
    let item = authoritative.or(first_filled)?;

    Some(chunk_in(item.meta(), route))
}

/// Ends and starts `node` again when `chunk` differs from the one it last ran on, returning what it flushed.
fn restart_on_new_chunk(
    node: &mut (NodeId, StageBox),
    watch: &mut NodeWatch<'_>,
    chunk: Option<u64>,
    context: &mut FrameContext,
) -> Result<Vec<Flow>, RunError> {
    let Some(chunk) = chunk else {
        return Ok(Vec::new());
    };

    let Some(previous) = watch.last.replace(chunk) else {
        return Ok(Vec::new());
    };

    if previous == chunk {
        return Ok(Vec::new());
    }

    let ending = EndWatch {
        chunk: Some(previous),
        discarding: false,
        artefacts: watch.artefacts,
        profiler: watch.profiler,
    };
    let restarted = end_and_start(node, context, ending);

    in_chunk(restarted, previous)
}

fn end_and_start(
    node: &mut (NodeId, StageBox),
    context: &mut FrameContext,
    ending: EndWatch<'_>,
) -> Result<Vec<Flow>, RunError> {
    let (id, stage) = node;
    let flushed = call_end(*id, stage, context, ending)?;
    start_node(*id, stage, context)?;
    refuse_stray_records(*id, context)?;

    Ok(flushed)
}

/// Names `chunk` in a failure of `result`.
fn in_chunk<T>(result: Result<T, RunError>, chunk: u64) -> Result<T, RunError> {
    match result {
        Ok(value) => Ok(value),
        Err(error) => Err(error.in_chunk(chunk)),
    }
}

/// Places what each of a node's producers emitted this step on that feed, in order.
fn enqueue(feeds: &[Feed], inbox: &mut Inbox, outputs: &[Vec<StepFlow>], positions: &HashMap<NodeId, usize>) {
    for (index, feed) in feeds.iter().enumerate() {
        let position = positions[&feed.producer];

        for flow in &outputs[position] {
            inbox.receive(index, flow);
        }
    }
}

/// Runs one non-head node once for every item all of its feeds have ready, in the order they arrived.
fn run_fed(
    feeds: &[Feed],
    inbox: &mut Inbox,
    node: &mut (NodeId, StageBox),
    watch: &mut NodeWatch<'_>,
    context: &mut FrameContext,
) -> Result<Vec<StepFlow>, RunError> {
    let (mut produced, settled) = feed_node(feeds, inbox, node, watch, context)?;
    release_markers(node.0, &mut node.1, context, settled, &mut produced)?;

    Ok(produced)
}

/// Runs a node the same way as [run_fed], handing back unreleased the markers due once the last step ran.
fn feed_node(
    feeds: &[Feed],
    inbox: &mut Inbox,
    node: &mut (NodeId, StageBox),
    watch: &mut NodeWatch<'_>,
    context: &mut FrameContext,
) -> Result<(Vec<StepFlow>, Vec<WaitingMarker>), RunError> {
    if feeds.is_empty() {
        let produced = step_node(node, watch, context, Vec::new(), Vec::new())?;
        let wrapped = produced.into_iter().map(StepFlow::Flow).collect();
        return Ok((wrapped, Vec::new()));
    }

    let mut produced = Vec::new();
    let mut arrived = inbox.due();
    let ready = ready_count(&inbox.queues);

    for step in 0..ready {
        let slots = take_inputs(node.0, feeds, &mut inbox.queues)?;
        inbox.consumed += 1;

        let arriving = std::mem::take(&mut arrived);
        let arriving_records = split_before_step(node.0, &mut node.1, context, arriving, &mut produced)?;
        let result = step_node(node, watch, context, slots, arriving_records)?;
        produced.extend(result.into_iter().map(StepFlow::Flow));

        let due = inbox.due();
        let last_step = step + 1 == ready;
        if last_step {
            arrived = due;
            break;
        }

        release_markers(node.0, &mut node.1, context, due, &mut produced)?;
    }

    Ok((produced, arrived))
}

/// Emits any markers up to and including the last `EndOfUnit` immediately, returning trailing
/// records to pass into `step_node` so they follow any chunk-restart flush.
fn split_before_step(
    node: NodeId,
    stage: &mut StageBox,
    context: &mut FrameContext,
    mut markers: Vec<WaitingMarker>,
    produced: &mut Vec<StepFlow>,
) -> Result<Vec<MetaRecord>, RunError> {
    let last_unit = markers
        .iter()
        .rposition(|marker| matches!(marker, WaitingMarker::EndOfUnit(_)));

    let trailing = match last_unit {
        Some(index) => {
            let tail = markers.split_off(index + 1);
            release_markers(node, stage, context, markers, produced)?;
            tail
        },
        None => markers,
    };

    let records = trailing
        .into_iter()
        .map(|marker| match marker {
            WaitingMarker::Record(record) => record,
            WaitingMarker::EndOfUnit(_) => unreachable!("split after last EndOfUnit"),
        })
        .collect();

    Ok(records)
}

/// Feeds a node whatever its producers flushed, then flushes the node itself.
fn end_fed(
    feeds: &[Feed],
    inbox: &mut Inbox,
    node: &mut (NodeId, StageBox),
    mut watch: NodeWatch<'_>,
    ended: Option<u64>,
    context: &mut FrameContext,
) -> Result<Vec<StepFlow>, RunError> {
    let (mut forwarded, settled) = feed_node(feeds, inbox, node, &mut watch, context)?;

    let leftover: Vec<usize> = inbox.queues.iter().map(VecDeque::len).collect();
    if leftover.iter().any(|&count| count > 0) {
        let node = node.0;
        return Err(RunError::UnpairedFeeds { node, leftover });
    }

    let tagging = Tagging {
        chunked: watch.chunked,
        frame_routed: watch.frame_routed,
    };
    let chunk = ending_chunk(tagging, *watch.last, ended);
    let ending = EndWatch {
        chunk,
        discarding: watch.chunked && chunk.is_none(),
        artefacts: watch.artefacts,
        profiler: watch.profiler,
    };

    let mut owed_records = Vec::new();
    let mut owed_units = Vec::new();
    for marker in settled.into_iter().chain(inbox.drain()) {
        match marker {
            WaitingMarker::Record(record) => owed_records.push(record),
            WaitingMarker::EndOfUnit(unit) => owed_units.push(unit),
        }
    }

    let (id, stage) = node;
    let flushed = end_owing(*id, stage, context, ending, owed_records)?;
    forwarded.extend(flushed.into_iter().map(StepFlow::Flow));
    for unit in owed_units {
        forwarded.push(StepFlow::EndOfUnit(unit));
    }

    Ok(forwarded)
}

/// Files whatever `node` attached to the items and records in `flows` under its path.
fn stamp(paths: &HashMap<NodeId, Arc<str>>, node: NodeId, flows: &mut [Flow]) {
    let Some(path) = paths.get(&node) else {
        return;
    };

    for flow in flows {
        let attachments = match flow {
            Flow::Item(item) => &mut item.meta_mut().attachments,
            Flow::Record(record) => record.attachments_mut(),
        };
        attachments.stamp(path);
    }
}

fn stamp_step_flows(paths: &HashMap<NodeId, Arc<str>>, node: NodeId, flows: &mut [StepFlow]) {
    let Some(path) = paths.get(&node) else {
        return;
    };

    for step in flows {
        let StepFlow::Flow(flow) = step else {
            continue;
        };

        let attachments = match flow {
            Flow::Item(item) => &mut item.meta_mut().attachments,
            Flow::Record(record) => record.attachments_mut(),
        };
        attachments.stamp(path);
    }
}

/// How many times a node fed by `queues` is ready to run, which is how many items its shortest queue holds.
fn ready_count(queues: &[VecDeque<AnyItem>]) -> usize {
    queues.iter().map(VecDeque::len).min().unwrap_or(0)
}

/// Takes the next item from every feed and places each in the slot its feed fills.
fn take_inputs(
    node: NodeId,
    feeds: &[Feed],
    queues: &mut [VecDeque<AnyItem>],
) -> Result<Vec<Option<AnyItem>>, RunError> {
    let width = feeds.iter().map(|feed| feed.slot + 1).max().unwrap_or(0);
    let mut slots: Vec<Option<AnyItem>> = vec![None; width];
    let mut indices = Vec::with_capacity(feeds.len());

    for (feed, queue) in feeds.iter().zip(queues.iter_mut()) {
        let item = queue
            .pop_front()
            .expect("every queue holds at least the ready count");
        indices.push(item.meta().index);
        slots[feed.slot] = Some(item);
    }

    let first = indices[0];
    if indices.iter().any(|&index| index != first) {
        return Err(RunError::OutOfStepFeeds { node, indices });
    }

    Ok(slots)
}

/// Concatenates what every exit node produced, in the order the region names them.
fn collect_step_exits(
    exits: &[NodeId],
    positions: &HashMap<NodeId, usize>,
    outputs: &[Vec<StepFlow>],
) -> Vec<StepFlow> {
    if exits.is_empty() {
        let Some(last) = outputs.last() else {
            return Vec::new();
        };

        return last
            .iter()
            .filter(|step| matches!(step, StepFlow::EndOfUnit(_)))
            .cloned()
            .collect();
    }

    let mut collected = Vec::new();

    for exit in exits {
        let position = positions[exit];
        collected.extend(outputs[position].iter().cloned());
    }

    collected
}
