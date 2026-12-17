use std::collections::{BTreeMap, HashMap};

use av_toolbox_core::{Crossing, Residency};
use av_toolbox_gpu::{Backend, BuildContext};
use av_toolbox_graph::{CompiledGraph, ExecutionPlan, NodeId, NodeRole, Region, RegionId};

#[cfg(test)]
const MAX_REQUESTED_QUEUES: usize = 16;

/// Which compute queue lane a region worker runs on.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum WorkerLane {
    /// A region with no device work, which uses the backend's default context.
    HostOnly,
    /// A worker in a host-bounded GPU region with its own queue lane and buffer pool.
    Dedicated { lane: usize },
    /// A worker in a device-coupled multi-region component sharing one queue lane and pool.
    SharedComponent { component: usize, lane: usize },
}

/// Queue lane assignments for every region and worker in an [ExecutionPlan].
#[derive(Debug, Clone)]
pub(crate) struct LanePlan {
    workers: Vec<Vec<WorkerLane>>,
    #[cfg(test)]
    total_lane_slots: usize,
}

#[cfg(test)]
impl LanePlan {
    pub(crate) fn lane(&self, region: RegionId, worker: usize) -> WorkerLane {
        self.workers[region.index()][worker]
    }

    pub(crate) fn total_lane_slots(&self) -> usize {
        self.total_lane_slots
    }

    pub(crate) fn requested_queues(&self) -> u32 {
        if self.total_lane_slots <= 1 {
            0
        } else {
            self.total_lane_slots.min(MAX_REQUESTED_QUEUES) as u32
        }
    }
}

/// Per-region and per-worker [BuildContext] handles built from a [LanePlan].
pub(crate) struct LaneContexts<'b> {
    backend: &'b Backend,
    assignments: Vec<Vec<WorkerLane>>,
    dedicated: HashMap<(RegionId, usize), BuildContext>,
    shared: HashMap<usize, BuildContext>,
}

impl<'b> LaneContexts<'b> {
    pub(crate) fn new(plan: &LanePlan, backend: &'b Backend) -> Self {
        let mut dedicated = HashMap::new();
        let mut shared = HashMap::new();

        for (region_index, workers) in plan.workers.iter().enumerate() {
            let region = RegionId::new(region_index);

            for (worker, assignment) in workers.iter().enumerate() {
                match *assignment {
                    WorkerLane::HostOnly => {},
                    WorkerLane::Dedicated { lane } => {
                        let context = backend.for_worker(lane);
                        dedicated.insert((region, worker), context);
                    },
                    WorkerLane::SharedComponent { component, lane } => {
                        shared
                            .entry(component)
                            .or_insert_with(|| backend.for_worker(lane));
                    },
                }
            }
        }

        Self {
            backend,
            assignments: plan.workers.clone(),
            dedicated,
            shared,
        }
    }

    pub(crate) fn context(&self, region: RegionId, worker: usize) -> &BuildContext {
        match self.assignments[region.index()][worker] {
            WorkerLane::HostOnly => self.backend.context(),
            WorkerLane::Dedicated { .. } => &self.dedicated[&(region, worker)],
            WorkerLane::SharedComponent { component, .. } => &self.shared[&component],
        }
    }
}

/// Partitions GPU regions by connected device-residency edges and assigns global round-robin lanes.
pub(crate) fn plan_lanes(graph: &CompiledGraph, plan: &ExecutionPlan) -> LanePlan {
    let regions = plan.regions();
    let region_count = regions.len();
    let mut dsu = DisjointSet::new(region_count);

    for node in graph.nodes() {
        let consumer_region = plan.node(node.id()).region().index();

        for edge in node.inputs() {
            let producer = edge.source();
            let producer_region = plan.node(producer).region().index();
            if producer_region != consumer_region && node_output_side(graph, producer) == Residency::Device {
                dsu.union(producer_region, consumer_region);
            }
        }
    }

    let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for region in regions {
        if !region_uses_device(graph, region) {
            continue;
        }

        let root = dsu.find(region.id().index());
        groups.entry(root).or_default().push(region.id().index());
    }

    let mut components: Vec<Vec<usize>> = groups.into_values().collect();
    for component in &mut components {
        component.sort_unstable();
    }
    components.sort_by_key(|component| component[0]);

    let mut workers: Vec<Vec<WorkerLane>> = regions
        .iter()
        .map(|region| vec![WorkerLane::HostOnly; worker_count(region)])
        .collect();

    let mut next_lane = 0usize;
    let mut next_component = 0usize;

    for component in components {
        if component.len() == 1 {
            let region_index = component[0];

            for slot in &mut workers[region_index] {
                *slot = WorkerLane::Dedicated { lane: next_lane };
                next_lane += 1;
            }
        } else {
            let component_id = next_component;
            let lane = next_lane;
            next_component += 1;
            next_lane += 1;

            let assigned = WorkerLane::SharedComponent {
                component: component_id,
                lane,
            };
            for region_index in component {
                workers[region_index].fill(assigned);
            }
        }
    }

    LanePlan {
        workers,
        #[cfg(test)]
        total_lane_slots: next_lane,
    }
}

fn worker_count(region: &Region) -> usize {
    if region.has_disperse() { region.width() } else { 1 }
}

fn region_uses_device(graph: &CompiledGraph, region: &Region) -> bool {
    region.nodes().iter().any(|&id| {
        let node = graph.node(id);
        let is_crossing = matches!(node.role(), NodeRole::Crossing(_));
        let is_device = node.residency().unwrap_or(Residency::Device) == Residency::Device;

        is_crossing || is_device
    })
}

fn node_output_side(graph: &CompiledGraph, id: NodeId) -> Residency {
    match graph.node(id).role() {
        NodeRole::Crossing(Crossing::Upload) => Residency::Device,
        NodeRole::Crossing(Crossing::Unload) => Residency::Host,
        _ => graph.node(id).residency().unwrap_or(Residency::Device),
    }
}

struct DisjointSet {
    parent: Vec<usize>,
}

impl DisjointSet {
    fn new(len: usize) -> Self {
        Self {
            parent: (0..len).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let grand = self.parent[self.parent[x]];
            self.parent[x] = grand;
            x = grand;
        }

        x
    }

    fn union(&mut self, left: usize, right: usize) {
        let left_root = self.find(left);
        let right_root = self.find(right);
        if left_root != right_root {
            self.parent[right_root] = left_root;
        }
    }
}

#[cfg(test)]
mod tests {
    use av_toolbox_graph::Node;

    use super::*;
    use crate::engine::tests::{
        filter_spec,
        host_pass_spec,
        host_sink_spec,
        host_source_spec,
        planned_graph,
        sink_spec,
        source_spec,
    };

    fn region_of(graph: &CompiledGraph, name: &str) -> RegionId {
        let id = graph
            .nodes()
            .iter()
            .find(|node| node.name() == name)
            .map(Node::id)
            .expect("node exists");
        let plan = graph.execution_plan().expect("graph is planned");

        plan.node(id).region()
    }

    #[test]
    fn single_host_bounded_gpu_region_assigns_distinct_lanes_per_worker() {
        let specs = vec![
            host_source_spec("input", &[0; 4], 0),
            filter_spec("gpu", "input", Some(4)),
            host_sink_spec("out", "gpu"),
        ];
        let (graph, _) = planned_graph(&specs);
        let plan = graph.execution_plan().expect("planned");
        let lanes = plan_lanes(&graph, plan);

        assert_eq!(lanes.total_lane_slots(), 4);
        assert_eq!(lanes.requested_queues(), 4);
        assert_eq!(lanes.lane(region_of(&graph, "input"), 0), WorkerLane::HostOnly);
        assert_eq!(lanes.lane(region_of(&graph, "out"), 0), WorkerLane::HostOnly);

        let gpu_region = region_of(&graph, "gpu");
        for worker in 0..4 {
            assert_eq!(
                lanes.lane(gpu_region, worker),
                WorkerLane::Dedicated { lane: worker }
            );
        }
    }

    #[test]
    fn two_independent_gpu_zones_use_global_round_robin_counter() {
        let specs = vec![
            host_source_spec("input", &[0; 4], 0),
            filter_spec("zone_a", "input", Some(3)),
            host_pass_spec("bridge", "zone_a", Some(1)),
            filter_spec("zone_b", "bridge", Some(2)),
            host_sink_spec("out", "zone_b"),
        ];
        let (graph, _) = planned_graph(&specs);
        let plan = graph.execution_plan().expect("planned");
        let lanes = plan_lanes(&graph, plan);

        assert_eq!(lanes.total_lane_slots(), 5);
        assert_eq!(lanes.requested_queues(), 5);

        let zone_a = region_of(&graph, "zone_a");
        let zone_b = region_of(&graph, "zone_b");
        assert_eq!(lanes.lane(zone_a, 0), WorkerLane::Dedicated { lane: 0 });
        assert_eq!(lanes.lane(zone_a, 1), WorkerLane::Dedicated { lane: 1 });
        assert_eq!(lanes.lane(zone_a, 2), WorkerLane::Dedicated { lane: 2 });
        assert_eq!(lanes.lane(zone_b, 0), WorkerLane::Dedicated { lane: 3 });
        assert_eq!(lanes.lane(zone_b, 1), WorkerLane::Dedicated { lane: 4 });
    }

    #[test]
    fn device_coupled_multi_region_component_pins_all_regions_to_one_shared_lane() {
        let specs = vec![
            source_spec("input", &[0; 4], 0),
            filter_spec("gpu", "input", Some(4)),
            sink_spec("out", "gpu"),
        ];
        let (graph, _) = planned_graph(&specs);
        let plan = graph.execution_plan().expect("planned");
        let lanes = plan_lanes(&graph, plan);

        assert_eq!(lanes.total_lane_slots(), 1);
        assert_eq!(lanes.requested_queues(), 0);

        let expected = WorkerLane::SharedComponent {
            component: 0,
            lane: 0,
        };
        assert_eq!(lanes.lane(region_of(&graph, "input"), 0), expected);
        assert_eq!(lanes.lane(region_of(&graph, "out"), 0), expected);
        let gpu_region = region_of(&graph, "gpu");
        for worker in 0..4 {
            assert_eq!(lanes.lane(gpu_region, worker), expected);
        }
    }

    #[test]
    fn fan_out_upload_pins_both_downstream_gpu_regions_to_upload_component() {
        let specs = vec![
            host_source_spec("input", &[0; 4], 0),
            filter_spec("left", "input", Some(4)),
            filter_spec("right", "input", Some(4)),
            host_sink_spec("out_l", "left"),
            host_sink_spec("out_r", "right"),
        ];
        let (graph, _) = planned_graph(&specs);
        let plan = graph.execution_plan().expect("planned");
        let lanes = plan_lanes(&graph, plan);

        assert_eq!(lanes.total_lane_slots(), 1);
        assert_eq!(lanes.requested_queues(), 0);

        let expected = WorkerLane::SharedComponent {
            component: 0,
            lane: 0,
        };
        assert_eq!(lanes.lane(region_of(&graph, "upload(input)"), 0), expected);

        let left_region = region_of(&graph, "left");
        let right_region = region_of(&graph, "right");
        for worker in 0..4 {
            assert_eq!(lanes.lane(left_region, worker), expected);
            assert_eq!(lanes.lane(right_region, worker), expected);
        }
    }

    #[test]
    fn coupled_component_beside_independent_zone_gets_separate_lanes() {
        let specs = vec![
            source_spec("input", &[0; 4], 0),
            filter_spec("gpu_a", "input", Some(2)),
            host_pass_spec("bridge", "gpu_a", Some(1)),
            filter_spec("gpu_b", "bridge", Some(2)),
            host_sink_spec("out", "gpu_b"),
        ];
        let (graph, _) = planned_graph(&specs);
        let plan = graph.execution_plan().expect("planned");
        let lanes = plan_lanes(&graph, plan);

        assert_eq!(lanes.total_lane_slots(), 3);
        assert_eq!(lanes.requested_queues(), 3);

        let coupled = WorkerLane::SharedComponent {
            component: 0,
            lane: 0,
        };
        assert_eq!(lanes.lane(region_of(&graph, "input"), 0), coupled);
        let gpu_a = region_of(&graph, "gpu_a");
        assert_eq!(lanes.lane(gpu_a, 0), coupled);
        assert_eq!(lanes.lane(gpu_a, 1), coupled);

        let gpu_b = region_of(&graph, "gpu_b");
        assert_eq!(lanes.lane(gpu_b, 0), WorkerLane::Dedicated { lane: 1 });
        assert_eq!(lanes.lane(gpu_b, 1), WorkerLane::Dedicated { lane: 2 });
    }

    #[test]
    fn promoted_upload_frame_filter_before_widened_stage_assigns_dedicated_lanes() {
        let specs = vec![
            host_source_spec("input", &[0; 4], 0),
            filter_spec("chroma", "input", None),
            filter_spec("denoise", "chroma", Some(3)),
            host_sink_spec("out", "denoise"),
        ];
        let (graph, _) = planned_graph(&specs);
        let plan = graph.execution_plan().expect("planned");
        let lanes = plan_lanes(&graph, plan);

        let upload_region = region_of(&graph, "upload(input)");
        let chroma_region = region_of(&graph, "chroma");
        let denoise_region = region_of(&graph, "denoise");

        assert_eq!(upload_region, chroma_region);
        assert_eq!(chroma_region, denoise_region);
        assert_eq!(lanes.total_lane_slots(), 3);
        assert_eq!(lanes.requested_queues(), 3);

        for worker in 0..3 {
            assert_eq!(
                lanes.lane(denoise_region, worker),
                WorkerLane::Dedicated { lane: worker }
            );
        }
    }
}
