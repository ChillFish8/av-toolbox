use std::collections::{HashMap, HashSet, VecDeque};

use av_toolbox_core::{PipelineRegistry, PreparedStage, StageKind};
use av_toolbox_gpu::{Capabilities, FrameFormat, Offered, SampleFormat, StreamFormat};

use crate::widen::DEPTH_STAGE;
use crate::{CompiledGraph, Diagnostics, NodeId, NodeRole, SolvedFormats};

struct ElisionPlan {
    producer: NodeId,
    proposed_outputs: HashMap<NodeId, StreamFormat>,
    intermediates: Vec<NodeId>,
    terminal_inputs: Vec<(NodeId, usize, StreamFormat)>,
}

/// Elides terminal `F32` round-trips when a filter can emit an integer sample directly.
///
/// A filter opts in through [FilterDefinition::direct_integer_output](av_toolbox_core::FilterDefinition::direct_integer_output).
/// The pass rewrites its output and reachable downstream edges only when every downstream path stays
/// within sample-preserving stages and terminates at a matching `resample/depth` or a sink that
/// accepts the integer sample directly.
pub fn elide_terminal_float_round_trips(
    graph: &CompiledGraph,
    registry: &PipelineRegistry,
    capabilities: &Capabilities,
    formats: &mut SolvedFormats,
) {
    let mut diagnostics = Diagnostics::new();
    let prepared = graph.prepare_stages(registry, &mut diagnostics);
    if diagnostics.has_errors() {
        return;
    }

    for &id in graph.order() {
        let Some(stage) = prepared[id.index()].as_ref() else {
            continue;
        };

        let Some(direct_sample) = stage.direct_integer_output(formats.get(id)) else {
            continue;
        };

        let Some(plan) = plan_elision(
            graph,
            registry,
            capabilities,
            &prepared,
            formats,
            id,
            direct_sample,
        ) else {
            continue;
        };

        apply_elision(graph, formats, plan);
    }
}

fn plan_elision(
    graph: &CompiledGraph,
    registry: &PipelineRegistry,
    capabilities: &Capabilities,
    prepared: &[Option<PreparedStage>],
    formats: &SolvedFormats,
    id: NodeId,
    direct_sample: SampleFormat,
) -> Option<ElisionPlan> {
    let current_output = formats.output(id)?;
    if current_output.sample() == direct_sample {
        return None;
    }

    let producer_proposed = with_sample(current_output, direct_sample)?;
    let mut proposed_outputs = HashMap::new();
    proposed_outputs.insert(id, producer_proposed);

    let mut queue = VecDeque::new();
    queue.push_back(id);

    let mut visited_downstream = HashSet::new();
    let mut intermediates = Vec::new();
    let mut terminal_nodes = HashSet::new();
    let mut saw_terminal = false;

    while let Some(current) = queue.pop_front() {
        for &next_id in graph.node(current).consumers() {
            if visited_downstream.contains(&next_id) || terminal_nodes.contains(&next_id) {
                continue;
            }

            let next_node = graph.node(next_id);
            match next_node.role() {
                NodeRole::Crossing(_) | NodeRole::Provider(_) => {
                    let next_output = formats.output(next_id)?;
                    let next_proposed = with_sample(next_output, direct_sample)?;
                    visited_downstream.insert(next_id);
                    intermediates.push(next_id);
                    proposed_outputs.insert(next_id, next_proposed);
                    queue.push_back(next_id);
                },
                NodeRole::Stage => match next_node.kind() {
                    StageKind::Filter if next_node.identifier() == DEPTH_STAGE => {
                        if next_node.inputs().len() != 1 {
                            return None;
                        }

                        let Some(StreamFormat::Frames(output_fmt)) = formats.output(next_id) else {
                            return None;
                        };
                        if output_fmt.sample != direct_sample {
                            return None;
                        }

                        terminal_nodes.insert(next_id);
                        saw_terminal = true;
                    },
                    StageKind::Filter => {
                        let info = registry.stages().find(|info| {
                            info.kind() == StageKind::Filter
                                && info.full_identifier() == next_node.identifier()
                        })?;
                        if !info.preserves_samples() {
                            return None;
                        }

                        let next_output = formats.output(next_id)?;
                        let next_proposed = with_sample(next_output, direct_sample)?;
                        visited_downstream.insert(next_id);
                        intermediates.push(next_id);
                        proposed_outputs.insert(next_id, next_proposed);
                        queue.push_back(next_id);
                    },
                    StageKind::Sink => {
                        terminal_nodes.insert(next_id);
                        saw_terminal = true;
                    },
                    _ => return None,
                },
            }
        }
    }

    if !saw_terminal {
        return None;
    }

    for &mid in &intermediates {
        let mid_node = graph.node(mid);
        let all_inside = mid_node
            .inputs()
            .iter()
            .all(|edge| proposed_outputs.contains_key(&edge.source()));
        if !all_inside {
            return None;
        }

        if !matches!(mid_node.role(), NodeRole::Crossing(_)) {
            let accepted = accepts_proposed_edges(
                graph,
                capabilities,
                prepared,
                formats,
                mid,
                direct_sample,
                &proposed_outputs,
            );
            if !accepted {
                return None;
            }
        }
    }

    let mut terminal_edges = Vec::new();
    let mut terminal_inputs = Vec::new();

    for &term_id in &terminal_nodes {
        let accepted = accepts_proposed_edges(
            graph,
            capabilities,
            prepared,
            formats,
            term_id,
            direct_sample,
            &proposed_outputs,
        );
        if !accepted {
            return None;
        }

        let term_node = graph.node(term_id);
        for (edge_idx, edge) in term_node.inputs().iter().enumerate() {
            let Some(&proposed) = proposed_outputs.get(&edge.source()) else {
                continue;
            };

            terminal_edges.push((term_id, edge_idx));
            terminal_inputs.push((term_id, edge.slot(), proposed));
        }
    }

    let hits_candidate_widen = formats.widens().iter().any(|widen| {
        if widen.consumer == id {
            return false;
        }

        visited_downstream.contains(&widen.consumer)
            || terminal_edges
                .iter()
                .any(|&(term_id, edge_idx)| term_id == widen.consumer && edge_idx == widen.edge)
    });
    if hits_candidate_widen {
        return None;
    }

    Some(ElisionPlan {
        producer: id,
        proposed_outputs,
        intermediates,
        terminal_inputs,
    })
}

fn accepts_proposed_edges(
    graph: &CompiledGraph,
    capabilities: &Capabilities,
    prepared: &[Option<PreparedStage>],
    formats: &SolvedFormats,
    node_id: NodeId,
    direct_sample: SampleFormat,
    proposed_outputs: &HashMap<NodeId, StreamFormat>,
) -> bool {
    let Some(stage) = prepared[node_id.index()].as_ref() else {
        return false;
    };

    let node = graph.node(node_id);
    let current_inputs = formats.get(node_id).inputs();
    let mut offered_inputs: Vec<Offered> = current_inputs
        .iter()
        .map(|slot| match slot {
            Some(format) => Offered::Resolved(*format),
            None => Offered::Unknown,
        })
        .collect();

    for edge in node.inputs() {
        let Some(&proposed) = proposed_outputs.get(&edge.source()) else {
            continue;
        };

        if let Some(entry) = offered_inputs.get_mut(edge.slot()) {
            *entry = Offered::Resolved(proposed);
        }
    }

    for edge in node.inputs() {
        let Some(&proposed) = proposed_outputs.get(&edge.source()) else {
            continue;
        };

        let result = stage.accepts_input(capabilities, edge.slot(), proposed, &offered_inputs);
        let Ok(accepted) = result else {
            return false;
        };
        if !accepted.accepts(direct_sample) {
            return false;
        }
    }

    true
}

fn apply_elision(graph: &CompiledGraph, formats: &mut SolvedFormats, plan: ElisionPlan) {
    let producer_output = plan.proposed_outputs[&plan.producer];
    formats.set_output(plan.producer, producer_output);

    for mid in plan.intermediates {
        for edge in graph.node(mid).inputs() {
            let input_format = plan.proposed_outputs[&edge.source()];
            formats.set_input(mid, edge.slot(), input_format);
        }

        let mid_output = plan.proposed_outputs[&mid];
        formats.set_output(mid, mid_output);
    }

    for (term_id, slot, input_format) in plan.terminal_inputs {
        formats.set_input(term_id, slot, input_format);
    }
}

fn with_sample(format: StreamFormat, sample: SampleFormat) -> Option<StreamFormat> {
    let StreamFormat::Frames(frame) = format else {
        return None;
    };

    Some(StreamFormat::Frames(FrameFormat { sample, ..frame }))
}
