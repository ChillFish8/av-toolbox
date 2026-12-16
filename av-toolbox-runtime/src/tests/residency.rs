use std::sync::atomic::Ordering;
use std::sync::{Arc, mpsc};

use av_toolbox_core::Crossing;
use av_toolbox_graph::{NodeRole, Routing};

use crate::engine::tests as engine;
use crate::{Profiling, Settings};

fn crossings_of(graph: &av_toolbox_graph::CompiledGraph, crossing: Crossing) -> usize {
    graph
        .nodes()
        .iter()
        .filter(|node| *node.role() == NodeRole::Crossing(crossing))
        .count()
}

#[test]
fn a_host_source_through_a_device_filter_to_a_host_sink_delivers_every_frame_in_order() {
    let property = "a_host_source_through_a_device_filter_to_a_host_sink_delivers_every_frame_in_order";
    engine::clear_recorded();

    let specs = vec![
        engine::host_source_spec("input", &[0, 0, 0, 0, 0, 0], 0),
        engine::filter_spec("filter", "input", None),
        engine::host_sink_spec("out", "filter"),
    ];
    let (graph, solved) = engine::planned_graph(&specs);
    assert_eq!(crossings_of(&graph, Crossing::Upload), 1);
    assert_eq!(crossings_of(&graph, Crossing::Unload), 1);

    let engine = engine::engine_from(&graph, &solved, Settings::default());
    let report = engine::run_with_watchdog(engine, property);

    assert_eq!(report.frames, 6);
    assert_eq!(engine::recorded_indices(), vec![0, 1, 2, 3, 4, 5]);
}

#[test]
fn a_widened_region_ending_in_an_unload_still_emits_in_order() {
    let property = "a_widened_region_ending_in_an_unload_still_emits_in_order";
    engine::clear_recorded();

    let specs = vec![
        engine::source_spec("input", &[0; 32], 0),
        engine::filter_spec("filter", "input", Some(4)),
        engine::host_sink_spec("out", "filter"),
    ];
    let (graph, solved) = engine::planned_graph(&specs);
    assert_eq!(engine::planned_width(&graph, "filter"), 4);

    let engine = engine::engine_from(&graph, &solved, Settings::default());
    let report = engine::run_with_watchdog(engine, property);

    assert_eq!(report.frames, 32);
    assert_eq!(engine::recorded_indices(), (0..32).collect::<Vec<_>>());
}

#[test]
fn a_round_trip_through_a_host_filter_still_runs() {
    let property = "a_round_trip_through_a_host_filter_still_runs";
    engine::clear_recorded();

    let specs = vec![
        engine::source_spec("input", &[0, 0, 0, 0], 0),
        engine::host_pass_spec("detect", "input", None),
        engine::filter_spec("filter", "detect", None),
        engine::sink_spec("out", "filter"),
    ];

    let report = engine::run_with_watchdog(engine::build_engine(&specs, Settings::default()), property);

    assert_eq!(report.frames, 4);
}

#[test]
fn a_meta_sink_runs_on_whichever_side_its_input_is_on() {
    let property = "a_meta_sink_runs_on_whichever_side_its_input_is_on";
    engine::clear_recorded();

    let specs = vec![
        engine::host_source_spec("input", &[0, 0, 1, 1], 0),
        engine::meta_sink_spec("log", "input"),
    ];
    let (graph, solved) = engine::planned_graph(&specs);
    assert_eq!(crossings_of(&graph, Crossing::Upload), 0);

    let engine = engine::engine_from(&graph, &solved, Settings::default());
    let report = engine::run_with_watchdog(engine, property);

    assert_eq!(report.frames, 4);
}

#[test]
fn a_host_source_under_a_tight_budget_still_finishes() {
    let property = "a_host_source_under_a_tight_budget_still_finishes";
    engine::clear_recorded();
    engine::SOURCE_BUDGET_PEAK.store(0, Ordering::SeqCst);
    let frame = engine::format().total_bytes();

    let specs = vec![
        engine::host_source_spec("input", &[0; 24], 0),
        engine::filter_spec("filter", "input", None),
        engine::host_sink_spec("out", "filter"),
    ];
    let settings = Settings {
        frame_budget: Some(3 * frame),
        ..Settings::default()
    };

    let report = engine::run_with_watchdog(engine::build_engine(&specs, settings), property);

    assert_eq!(report.frames, 24);
    assert!(engine::SOURCE_BUDGET_PEAK.load(Ordering::SeqCst) <= 3 * frame);
}

#[test]
fn a_widened_stage_feeding_a_device_sink_and_a_host_sink_delivers_every_frame_to_both() {
    let property = "a_widened_stage_feeding_a_device_sink_and_a_host_sink_delivers_every_frame_to_both";
    engine::clear_recorded();

    let specs = vec![
        engine::source_spec("input", &[0; 16], 0),
        engine::filter_spec("filter", "input", Some(4)),
        engine::sink_spec("gpu", "filter"),
        engine::host_sink_spec("host", "filter"),
    ];
    let (graph, solved) = engine::planned_graph(&specs);
    assert_eq!(crossings_of(&graph, Crossing::Unload), 1);

    let engine = engine::engine_from(&graph, &solved, Settings::default());
    let report = engine::run_with_watchdog(engine, property);

    let mut delivered = engine::recorded_indices();
    delivered.sort_unstable();
    let expected: Vec<u64> = (0..16).flat_map(|index| [index, index]).collect();
    assert_eq!(report.frames, 32, "every frame counts once at each sink");
    assert_eq!(delivered, expected);
}

#[test]
fn async_unload_in_chunked_and_frame_regions_never_deadlocks_under_tight_budget() {
    let frame = engine::format().total_bytes();

    // 1. ByFrame region with tight budget
    let property = "async_unload_in_frame_region_never_deadlocks_under_tight_budget";
    engine::clear_recorded();
    let specs = vec![
        engine::host_source_spec("input", &[0; 12], 0),
        engine::filter_spec("filter", "input", Some(2)),
        engine::host_sink_spec("out", "filter"),
    ];
    let (graph, solved) = engine::planned_graph(&specs);
    assert_eq!(engine::routing_of(&graph, "filter"), Routing::ByFrame);
    let settings = Settings {
        frame_budget: Some(2 * frame),
        ..Settings::default()
    };
    let report = engine::run_with_watchdog(engine::engine_from(&graph, &solved, settings), property);
    assert_eq!(report.frames, 12);
    assert_eq!(engine::recorded_indices(), (0..12).collect::<Vec<_>>());
    engine::assert_every_thread_exited(property);

    // 2. ByChunk region with tight budget
    let property = "async_unload_in_chunked_region_never_deadlocks_under_tight_budget";
    engine::clear_recorded();
    let specs = vec![
        engine::host_source_spec("input", &[0, 0, 0, 1, 1, 1, 2, 2, 2], 0),
        engine::flushing_spec("filter", "input", 2, true),
        engine::host_sink_spec("out", "filter"),
    ];
    let (graph, solved) = engine::planned_graph(&specs);
    assert_eq!(engine::routing_of(&graph, "filter"), Routing::ByChunk);
    let settings = Settings {
        frame_budget: Some(2 * frame),
        ..Settings::default()
    };
    let report = engine::run_with_watchdog(engine::engine_from(&graph, &solved, settings), property);
    assert_eq!(report.frames, 12);
    assert_eq!(engine::recorded_indices(), (0..12).collect::<Vec<_>>());
    engine::assert_every_thread_exited(property);
}

#[test]
fn async_unload_in_passthrough_region_never_deadlocks_under_one_frame_budget() {
    let property = "async_unload_in_passthrough_region_never_deadlocks_under_one_frame_budget";
    engine::clear_recorded();
    let frame = engine::format().total_bytes();

    let specs = vec![
        engine::host_source_spec("input", &[0; 10], 0),
        engine::filter_spec("filter", "input", Some(1)),
        engine::host_sink_spec("out", "filter"),
        engine::host_cut_tag_recording_spec("tags", "filter"),
    ];
    let (graph, solved) = engine::planned_graph(&specs);
    let filter_id = graph
        .nodes()
        .iter()
        .find(|node| node.name() == "filter")
        .expect("filter exists")
        .id();
    let source_id = graph
        .nodes()
        .iter()
        .find(|node| node.name() == "input")
        .expect("source exists")
        .id();
    let plan = graph.execution_plan().expect("planned");
    assert_ne!(
        plan.node(filter_id).region(),
        plan.node(source_id).region(),
        "filter must run in its own PassthroughRegion"
    );

    let settings = Settings {
        frame_budget: Some(frame),
        ..Settings::default()
    };
    let report = engine::run_with_watchdog(engine::engine_from(&graph, &solved, settings), property);

    assert_eq!(report.frames, 20);
    assert_eq!(engine::recorded_indices(), (0..10).collect::<Vec<_>>());
    engine::assert_every_thread_exited(property);
}

#[test]
fn async_unload_with_device_source_never_deadlocks_under_tight_budget() {
    let property = "async_unload_with_device_source_never_deadlocks_under_tight_budget";
    engine::clear_recorded();
    let frame = engine::format().total_bytes();

    let specs = vec![
        engine::source_spec("input", &[0; 12], 0),
        engine::filter_spec("filter", "input", Some(2)),
        engine::host_sink_spec("out", "filter"),
    ];
    let settings = Settings {
        frame_budget: Some(2 * frame),
        ..Settings::default()
    };
    let report = engine::run_with_watchdog(engine::build_engine(&specs, settings), property);

    assert_eq!(report.frames, 12);
    assert_eq!(engine::recorded_indices(), (0..12).collect::<Vec<_>>());
    engine::assert_every_thread_exited(property);
}

#[test]
fn async_unload_in_head_unload_region_completes_with_exact_order() {
    let property = "async_unload_in_head_unload_region_completes_with_exact_order";
    engine::clear_recorded();

    let specs = vec![
        engine::source_spec("input", &[0; 16], 0),
        engine::filter_spec("filter", "input", Some(4)),
        engine::sink_spec("gpu", "filter"),
        engine::host_sink_spec("host", "filter"),
    ];
    let (graph, solved) = engine::planned_graph(&specs);
    let unload_id = graph
        .nodes()
        .iter()
        .find(|node| *node.role() == NodeRole::Crossing(Crossing::Unload))
        .expect("graph has unload crossing")
        .id();
    let plan = graph.execution_plan().expect("planned");
    let unload_region = plan.region(plan.node(unload_id).region());
    assert_eq!(unload_region.head(), unload_id);

    let report = engine::run_with_watchdog(
        engine::engine_from(&graph, &solved, Settings::default()),
        property,
    );
    assert_eq!(report.frames, 32);
    engine::assert_every_thread_exited(property);
}

#[test]
fn async_unload_preserves_record_order_in_widened_region() {
    let property = "async_unload_preserves_record_order_in_widened_region";
    engine::clear_flows();

    let specs = vec![
        engine::host_source_spec("input", &[0, 0, 1, 1, 2, 2], 0),
        engine::marking_spec("mark", "input", 2, true),
        engine::host_pass_spec("host", "mark", Some(1)),
        engine::flow_recording_spec("log", "host"),
    ];
    let (graph, solved) = engine::planned_graph(&specs);
    assert_eq!(crossings_of(&graph, Crossing::Unload), 1);

    let report = engine::run_with_watchdog(
        engine::engine_from(&graph, &solved, Settings::default()),
        property,
    );
    assert_eq!(report.frames, 6);

    let flows = engine::FLOWS.lock().expect("not poisoned").clone();
    assert_eq!(
        flows,
        vec![
            "frame 0",
            "mark filter.mark 0",
            "frame 1",
            "mark filter.mark 1",
            "chunk filter.mark 2",
            "frame 2",
            "mark filter.mark 2",
            "frame 3",
            "mark filter.mark 3",
            "chunk filter.mark 2",
            "frame 4",
            "mark filter.mark 4",
            "frame 5",
            "mark filter.mark 5",
            "chunk filter.mark 2",
        ]
    );
    engine::assert_every_thread_exited(property);
}

#[test]
fn async_unload_cancels_cleanly_while_batches_are_in_flight() {
    let property = "async_unload_cancels_cleanly_while_batches_are_in_flight";
    let (got_sender, got_receiver) = mpsc::channel();
    let (release_sender, release_receiver) = mpsc::channel();

    *engine::GATED_GOT.lock().expect("not poisoned") = Some(got_sender);
    *engine::GATED_RELEASE.lock().expect("not poisoned") = Some(release_receiver);

    let specs = vec![
        engine::host_source_spec("input", &[0; 32], 0),
        engine::filter_spec("filter", "input", Some(2)),
        engine::gated_spec("out", "filter"),
    ];
    let run_engine = engine::build_engine(&specs, Settings::default());

    let report = engine::run_driven_with_watchdog(run_engine, property, |cancel| {
        got_receiver
            .recv_timeout(engine::WATCHDOG)
            .expect("first frame reaches gated sink");
        cancel.stop();
        release_sender.send(()).ok();
        drop(release_sender);
    })
    .expect("cancelled run finishes cleanly");

    assert!(report.cancelled);
    engine::assert_every_thread_exited(property);
}

#[test]
fn async_unload_in_source_region_overlaps_and_preserves_order_records_limit_and_cancel() {
    let frame = engine::format().total_bytes();

    // 1. Depth-2 overlap + exact frame & MetaRecord ordering in a single SourceRegion.
    let property = "async_unload_in_source_region_overlaps_and_preserves_order";
    engine::clear_flows();
    engine::SOURCE_BUDGET_PEAK.store(0, Ordering::SeqCst);

    let mut mark = engine::marking_spec("mark", "input", 1, false);
    mark.workers = None;
    let specs = vec![
        engine::host_source_spec("input", &[0; 8], 0),
        mark,
        engine::host_pass_spec("host", "mark", None),
        engine::flow_recording_spec("log", "host"),
    ];
    let (graph, solved) = engine::planned_graph(&specs);
    let plan = graph.execution_plan().expect("planned");
    assert_eq!(
        plan.regions().len(),
        1,
        "pipeline must fuse into one SourceRegion"
    );
    assert_eq!(crossings_of(&graph, Crossing::Upload), 1);
    assert_eq!(crossings_of(&graph, Crossing::Unload), 1);

    let report = engine::run_with_watchdog(
        engine::engine_from(&graph, &solved, Settings::default()),
        property,
    );
    assert_eq!(report.frames, 8);
    assert!(
        engine::SOURCE_BUDGET_PEAK.load(Ordering::SeqCst) >= 2 * frame,
        "depth-2 async unload keeps frame N on device while frame N+1 is produced",
    );

    let flows = engine::FLOWS.lock().expect("not poisoned").clone();
    let expected_flows: Vec<String> = (0..8)
        .flat_map(|index| [format!("frame {index}"), format!("mark filter.mark {index}")])
        .chain(std::iter::once("chunk filter.mark 8".to_string()))
        .collect();
    assert_eq!(flows, expected_flows);
    engine::assert_every_thread_exited(property);

    // 2. frame_limit flushes in-flight unloads cleanly.
    let property = "async_unload_in_source_region_respects_frame_limit";
    engine::clear_recorded();
    let specs = vec![
        engine::host_source_spec("input", &[0; 12], 0),
        engine::filter_spec("filter", "input", None),
        engine::host_sink_spec("out", "filter"),
    ];
    let (graph, solved) = engine::planned_graph(&specs);
    assert_eq!(graph.execution_plan().expect("planned").regions().len(), 1);
    let settings = Settings {
        frame_limit: Some(5),
        ..Settings::default()
    };
    let report = engine::run_with_watchdog(engine::engine_from(&graph, &solved, settings), property);
    assert_eq!(report.frames, 5);
    assert_eq!(engine::recorded_indices(), vec![0, 1, 2, 3, 4]);
    engine::assert_every_thread_exited(property);

    // 3. Cancellation drains cleanly while batches are in flight.
    let property = "async_unload_in_source_region_cancels_cleanly";
    let (got_sender, got_receiver) = mpsc::channel();
    let (release_sender, release_receiver) = mpsc::channel();
    *engine::GATED_GOT.lock().expect("not poisoned") = Some(got_sender);
    *engine::GATED_RELEASE.lock().expect("not poisoned") = Some(release_receiver);

    let specs = vec![
        engine::host_source_spec("input", &[0; 16], 0),
        engine::filter_spec("filter", "input", None),
        engine::gated_spec("out", "filter"),
    ];
    let (graph, solved) = engine::planned_graph(&specs);
    assert_eq!(graph.execution_plan().expect("planned").regions().len(), 1);
    let run_engine = engine::engine_from(&graph, &solved, Settings::default());

    let report = engine::run_driven_with_watchdog(run_engine, property, |cancel| {
        got_receiver
            .recv_timeout(engine::WATCHDOG)
            .expect("first frame reaches gated sink");
        cancel.stop();
        release_sender.send(()).ok();
        drop(release_sender);
    })
    .expect("cancelled run finishes cleanly");

    assert!(report.cancelled);
    engine::assert_every_thread_exited(property);
}

#[test]
fn async_unload_in_source_region_never_deadlocks_under_two_frame_budget() {
    let property = "async_unload_in_source_region_never_deadlocks_under_two_frame_budget";
    engine::clear_recorded();
    engine::SOURCE_BUDGET_PEAK.store(0, Ordering::SeqCst);
    let frame = engine::format().total_bytes();

    let specs = vec![
        engine::host_source_spec("input", &[0; 24], 0),
        engine::filter_spec("filter", "input", None),
        engine::host_sink_spec("out", "filter"),
    ];
    let (graph, solved) = engine::planned_graph(&specs);
    let plan = graph.execution_plan().expect("planned");
    assert_eq!(
        plan.regions().len(),
        1,
        "pipeline must fuse into one SourceRegion"
    );

    let settings = Settings {
        frame_budget: Some(2 * frame),
        ..Settings::default()
    };
    let report = engine::run_with_watchdog(engine::engine_from(&graph, &solved, settings), property);

    assert_eq!(report.frames, 24);
    assert_eq!(engine::recorded_indices(), (0..24).collect::<Vec<_>>());
    assert!(engine::SOURCE_BUDGET_PEAK.load(Ordering::SeqCst) <= 2 * frame);
    engine::assert_every_thread_exited(property);
}

#[test]
fn async_unload_in_source_region_disables_under_profiling() {
    let property = "async_unload_in_source_region_disables_under_profiling";
    engine::clear_recorded();
    engine::SOURCE_BUDGET_PEAK.store(0, Ordering::SeqCst);
    let frame = engine::format().total_bytes();

    let specs = vec![
        engine::host_source_spec("input", &[0; 8], 0),
        engine::filter_spec("filter", "input", None),
        engine::host_sink_spec("out", "filter"),
    ];
    let (graph, solved) = engine::planned_graph(&specs);
    let plan = graph.execution_plan().expect("planned");
    assert_eq!(
        plan.regions().len(),
        1,
        "pipeline must fuse into one SourceRegion"
    );

    let profiling = Profiling {
        sync: Arc::new(|| Ok(())),
        warmup: 2,
    };
    let settings = Settings {
        profiling: Some(profiling),
        ..Settings::default()
    };
    let report = engine::run_with_watchdog(engine::engine_from(&graph, &solved, settings), property);

    assert_eq!(report.frames, 8);
    assert_eq!(engine::recorded_indices(), (0..8).collect::<Vec<_>>());
    assert_eq!(
        engine::SOURCE_BUDGET_PEAK.load(Ordering::SeqCst),
        frame,
        "profiling must disable depth-2 async unload on SourceRegion",
    );
    assert_eq!(report.timings.len(), graph.nodes().len());
    for timing in &report.timings {
        assert_eq!(
            timing.frames, 6,
            "every node must record exact post-warmup frame count"
        );
    }
    engine::assert_every_thread_exited(property);
}
