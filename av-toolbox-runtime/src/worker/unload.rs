use std::collections::VecDeque;

use av_toolbox_gpu::{AnyItem, FrameContext, MetaRecord, PendingBatch};
use av_toolbox_graph::NodeId;

use crate::{Flow, RunError};

/// Maximum number of `Crossing::Unload` readbacks kept in flight per worker.
pub(crate) const ASYNC_UNLOAD_DEPTH: usize = 2;

/// An item, metadata record, or unit completion travelling through a [RegionRunner](super::RegionRunner).
#[derive(Clone)]
pub(crate) enum StepFlow {
    Flow(Flow),
    EndOfUnit(u64),
}

/// One output produced by an exchanged region worker for its aggregate.
pub(crate) enum WorkerOutput {
    Flow(Flow),
    EndOfUnit(u64),
}

impl From<StepFlow> for WorkerOutput {
    fn from(flow: StepFlow) -> Self {
        match flow {
            StepFlow::Flow(flow) => Self::Flow(flow),
            StepFlow::EndOfUnit(unit) => Self::EndOfUnit(unit),
        }
    }
}

enum UnloadEntry {
    Batch(PendingBatch),
    Record(MetaRecord),
    EndOfUnit(u64),
}

/// FIFO pipeline of in-flight `Crossing::Unload` readbacks, preserving record and unit order.
pub(crate) struct PendingUnloads {
    depth: usize,
    in_flight: usize,
    entries: VecDeque<UnloadEntry>,
}

impl PendingUnloads {
    pub(crate) fn new(depth: usize) -> Self {
        Self {
            depth: depth.max(1),
            in_flight: 0,
            entries: VecDeque::new(),
        }
    }

    pub(crate) fn has_pending(&self) -> bool {
        self.in_flight > 0 || !self.entries.is_empty()
    }

    pub(crate) fn push_item(
        &mut self,
        node: NodeId,
        context: &FrameContext,
        item: AnyItem,
        out: &mut Vec<StepFlow>,
    ) -> Result<(), RunError> {
        let AnyItem::Device(device_item) = item else {
            panic!("unload crossing received a host item");
        };

        let batch = context
            .unload_one(device_item)
            .map_err(|source| RunError::Transfer { node, source })?;
        self.entries.push_back(UnloadEntry::Batch(batch));
        self.in_flight += 1;

        while self.in_flight >= self.depth {
            self.pop_one(node, out)?;
        }

        Ok(())
    }

    pub(crate) fn push_record(&mut self, record: MetaRecord, out: &mut Vec<StepFlow>) {
        if self.in_flight == 0 {
            out.push(StepFlow::Flow(Flow::Record(record)));
        } else {
            self.entries.push_back(UnloadEntry::Record(record));
        }
    }

    pub(crate) fn push_end_of_unit(&mut self, unit: u64, out: &mut Vec<StepFlow>) {
        if self.in_flight == 0 {
            out.push(StepFlow::EndOfUnit(unit));
        } else {
            self.entries.push_back(UnloadEntry::EndOfUnit(unit));
        }
    }

    fn pop_one(&mut self, node: NodeId, out: &mut Vec<StepFlow>) -> Result<(), RunError> {
        let Some(UnloadEntry::Batch(batch)) = self.entries.pop_front() else {
            return Ok(());
        };
        self.in_flight -= 1;

        let landed = batch
            .wait_host()
            .map_err(|source| RunError::Transfer { node, source })?;
        out.push(StepFlow::Flow(Flow::Item(AnyItem::Host(landed))));

        self.emit_trailing_markers(out);
        Ok(())
    }

    pub(crate) fn drain_all(&mut self, node: NodeId, out: &mut Vec<StepFlow>) -> Result<(), RunError> {
        while let Some(entry) = self.entries.pop_front() {
            match entry {
                UnloadEntry::Batch(batch) => {
                    self.in_flight -= 1;
                    let landed = batch
                        .wait_host()
                        .map_err(|source| RunError::Transfer { node, source })?;
                    out.push(StepFlow::Flow(Flow::Item(AnyItem::Host(landed))));
                },
                UnloadEntry::Record(record) => out.push(StepFlow::Flow(Flow::Record(record))),
                UnloadEntry::EndOfUnit(unit) => out.push(StepFlow::EndOfUnit(unit)),
            }
        }

        debug_assert_eq!(self.in_flight, 0);
        Ok(())
    }

    fn emit_trailing_markers(&mut self, out: &mut Vec<StepFlow>) {
        while let Some(front) = self.entries.front() {
            match front {
                UnloadEntry::Batch(_) => break,
                UnloadEntry::Record(_) => {
                    if let Some(UnloadEntry::Record(record)) = self.entries.pop_front() {
                        out.push(StepFlow::Flow(Flow::Record(record)));
                    }
                },
                UnloadEntry::EndOfUnit(_) => {
                    if let Some(UnloadEntry::EndOfUnit(unit)) = self.entries.pop_front() {
                        out.push(StepFlow::EndOfUnit(unit));
                    }
                },
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use av_toolbox_core::{Crossing, Filter, HostSide, Inputs, Sink, StageError, StageInstance};
    use av_toolbox_gpu::{
        ColourInfo,
        DeviceAllocator,
        DeviceBuffer,
        DeviceRead,
        FakeReadback,
        Frame,
        FrameFormat,
        FrameLayout,
        FrameMeta,
        GpuError,
        RuntimeError,
        SampleFormat,
        StreamItem,
        Subsampling,
        testing_context,
        testing_context_with,
    };
    use av_toolbox_graph::StageBox;

    use super::*;
    use crate::worker::{Feed, RegionEdges, RegionRunner};

    fn format() -> FrameFormat {
        FrameFormat {
            width: 8,
            height: 8,
            layout: FrameLayout::Yuv {
                subsampling: Subsampling::Yuv420,
            },
            sample: SampleFormat::U8,
            colour: ColourInfo::default(),
            frame_rate: None,
            field_order: None,
        }
    }

    fn device_item(context: &FrameContext, index: u64) -> AnyItem {
        let frame = context.alloc_frame(&format(), FrameMeta::at(index));
        AnyItem::Device(StreamItem::Frame(frame))
    }

    fn record(label: &str) -> MetaRecord {
        MetaRecord::new(label)
    }

    #[derive(Debug, Eq, PartialEq)]
    enum Event {
        Item(u64),
        Record(String),
        Unit(u64),
    }

    fn events_of(flows: Vec<StepFlow>) -> Vec<Event> {
        flows
            .into_iter()
            .map(|flow| match flow {
                StepFlow::Flow(Flow::Item(item)) => Event::Item(item.meta().index),
                StepFlow::Flow(Flow::Record(record)) => Event::Record(record.kind().to_string()),
                StepFlow::EndOfUnit(unit) => Event::Unit(unit),
            })
            .collect()
    }

    fn worker_events_of(outputs: Vec<WorkerOutput>) -> Vec<Event> {
        outputs
            .into_iter()
            .map(|output| match output {
                WorkerOutput::Flow(Flow::Item(item)) => Event::Item(item.meta().index),
                WorkerOutput::Flow(Flow::Record(record)) => Event::Record(record.kind().to_string()),
                WorkerOutput::EndOfUnit(unit) => Event::Unit(unit),
            })
            .collect()
    }

    #[test]
    fn depth_two_holds_first_batch_until_second_arrives_and_emits_fifo() {
        let context = testing_context();
        let mut pending = PendingUnloads::new(2);
        let node = NodeId::new(0);
        let mut out = Vec::new();

        pending
            .push_item(node, &context, device_item(&context, 0), &mut out)
            .expect("push 0");
        assert!(out.is_empty(), "depth 2 holds first batch in flight");
        assert!(pending.has_pending());

        pending
            .push_item(node, &context, device_item(&context, 1), &mut out)
            .expect("push 1");
        assert_eq!(events_of(std::mem::take(&mut out)), vec![Event::Item(0)]);

        pending.drain_all(node, &mut out).expect("drain");
        assert_eq!(events_of(out), vec![Event::Item(1)]);
        assert!(!pending.has_pending());
    }

    #[test]
    fn records_stay_ordered_after_pending_items_and_before_later_items() {
        let context = testing_context();
        let mut pending = PendingUnloads::new(2);
        let node = NodeId::new(0);
        let mut all = Vec::new();

        pending
            .push_item(node, &context, device_item(&context, 0), &mut all)
            .expect("push 0");
        pending.push_record(record("r0"), &mut all);
        assert!(all.is_empty(), "r0 must wait behind pending item 0");

        pending
            .push_item(node, &context, device_item(&context, 1), &mut all)
            .expect("push 1");
        pending.push_record(record("r1"), &mut all);
        pending.drain_all(node, &mut all).expect("drain");

        assert_eq!(
            events_of(all),
            vec![
                Event::Item(0),
                Event::Record("r0".to_string()),
                Event::Item(1),
                Event::Record("r1".to_string()),
            ]
        );
    }

    struct DuplicateTwo;

    impl StageInstance for DuplicateTwo {}

    impl Filter for DuplicateTwo {
        fn process(
            &mut self,
            context: &mut FrameContext,
            mut inputs: Inputs,
        ) -> Result<Vec<Frame>, StageError> {
            let input = inputs.take_frame(0).expect("slot 0");
            let base = input.meta().index * 10;
            let first = context.alloc_like(&input, FrameMeta::at(base));
            let second = context.alloc_like(&input, FrameMeta::at(base + 1));

            Ok(vec![first, second])
        }
    }

    #[test]
    fn unit_boundaries_follow_every_item_of_a_multiplying_unit() {
        let mut context = testing_context();
        let filter = NodeId::new(0);
        let unload = NodeId::new(1);
        let edges = RegionEdges::new(
            vec![vec![Feed {
                producer: filter,
                slot: 0,
            }]],
            vec![unload],
        );
        let mut runner = RegionRunner::new(
            vec![
                (filter, StageBox::Filter(Box::new(DuplicateTwo))),
                (unload, StageBox::Crossing(Crossing::Unload)),
            ],
            edges,
        )
        .with_async_unload(2);

        runner.start(&mut context).expect("start");

        let mut all = Vec::new();
        let item0 = device_item(&context, 0);
        let first = runner
            .run_unit(&mut context, 0, vec![Some(item0)])
            .expect("unit 0");
        all.extend(first);

        let item1 = device_item(&context, 1);
        let second = runner
            .run_unit(&mut context, 1, vec![Some(item1)])
            .expect("unit 1");
        all.extend(second);

        let drained = runner.drain_unit_unloads(&mut context).expect("drain");
        all.extend(drained);

        assert_eq!(
            worker_events_of(all),
            vec![
                Event::Item(0),
                Event::Item(1),
                Event::Unit(0),
                Event::Item(10),
                Event::Item(11),
                Event::Unit(1),
            ]
        );
    }

    struct RecordingHostSink {
        seen: Arc<std::sync::Mutex<Vec<u64>>>,
    }

    impl StageInstance for RecordingHostSink {}

    impl Sink<HostSide> for RecordingHostSink {
        fn consume(
            &mut self,
            _context: &mut FrameContext,
            mut inputs: Inputs<HostSide>,
        ) -> Result<(), StageError> {
            let frame = inputs.take_frame(0).expect("slot 0");
            self.seen.lock().expect("not poisoned").push(frame.meta().index);
            Ok(())
        }
    }

    #[test]
    fn head_unload_region_alone_and_with_host_sink_drains_and_preserves_offered_records() {
        let mut context = testing_context();

        // 1. Head-only `[Unload]` region
        let unload = NodeId::new(0);
        let edges = RegionEdges::new(Vec::new(), vec![unload]);
        let mut alone = RegionRunner::new(vec![(unload, StageBox::Crossing(Crossing::Unload))], edges)
            .with_async_unload(2);
        alone.start(&mut context).expect("start");

        alone.offer_records(vec![record("before0")]);
        let item0 = device_item(&context, 0);
        let out0 = alone
            .run_unit(&mut context, 0, vec![Some(item0)])
            .expect("unit 0");
        assert_eq!(worker_events_of(out0), vec![Event::Record("before0".to_string())]);
        assert!(alone.has_pending_unloads());

        alone.offer_records(vec![record("after0")]);
        let drained = alone.drain_unit_unloads(&mut context).expect("drain");
        assert_eq!(
            worker_events_of(drained),
            vec![Event::Item(0), Event::Unit(0)],
            "drain_unit_unloads must leave offered records untouched"
        );

        let ended = alone.end_unit(&mut context, None).expect("end");
        assert_eq!(worker_events_of(ended), vec![Event::Record("after0".to_string())]);

        // 2. `[Unload, HostSink]` region
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = NodeId::new(1);
        let edges = RegionEdges::new(
            vec![vec![Feed {
                producer: unload,
                slot: 0,
            }]],
            Vec::new(),
        );
        let mut with_sink = RegionRunner::new(
            vec![
                (unload, StageBox::Crossing(Crossing::Unload)),
                (
                    sink,
                    StageBox::HostSink(Box::new(RecordingHostSink { seen: seen.clone() })),
                ),
            ],
            edges,
        )
        .with_async_unload(2);
        with_sink.start(&mut context).expect("start");

        let item0 = device_item(&context, 0);
        let out0 = with_sink
            .run_unit(&mut context, 0, vec![Some(item0)])
            .expect("unit 0");
        assert!(out0.is_empty());
        assert!(seen.lock().expect("not poisoned").is_empty());

        let drained = with_sink.drain_unit_unloads(&mut context).expect("drain");
        assert_eq!(worker_events_of(drained), vec![Event::Unit(0)]);
        assert_eq!(*seen.lock().expect("not poisoned"), vec![0]);
    }

    struct FailingReadback {
        fail: bool,
        drops: Arc<AtomicUsize>,
    }

    impl Drop for FailingReadback {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }

    impl FakeReadback for FailingReadback {
        fn is_ready(&self) -> Result<bool, RuntimeError> {
            Ok(true)
        }

        fn finish(self: Box<Self>) -> Result<Vec<Vec<u8>>, RuntimeError> {
            if self.fail {
                let error = GpuError::Backend("simulated readback failure".to_string());
                return Err(RuntimeError::Readback(error));
            }

            Ok(vec![vec![0; 64], vec![0; 16], vec![0; 16]])
        }
    }

    #[derive(Debug)]
    struct FailingAllocator {
        next_id: AtomicUsize,
        reads: AtomicUsize,
        drops: Arc<AtomicUsize>,
    }

    impl DeviceAllocator for FailingAllocator {
        fn empty(&self, bytes: usize) -> DeviceBuffer {
            let id = self.next_id.fetch_add(1, Ordering::Relaxed) as u64 + 1;
            DeviceBuffer::fake(id, bytes)
        }

        fn upload(&self, bytes: &[u8]) -> Result<DeviceBuffer, RuntimeError> {
            Ok(self.empty(bytes.len()))
        }

        fn upload_writable(&self, bytes: &[u8]) -> Result<DeviceBuffer, RuntimeError> {
            Ok(self.empty(bytes.len()))
        }

        fn upload_into(&self, _target: &DeviceBuffer, _bytes: &[u8]) -> Result<(), RuntimeError> {
            Ok(())
        }

        fn alignment(&self) -> usize {
            64
        }

        fn read(&self, _ranges: &[(DeviceBuffer, u64, usize)]) -> Result<DeviceRead, RuntimeError> {
            let call = self.reads.fetch_add(1, Ordering::SeqCst);
            let readback = FailingReadback {
                fail: call == 0,
                drops: self.drops.clone(),
            };
            Ok(DeviceRead::Fake(Box::new(readback)))
        }
    }

    #[test]
    fn readback_error_propagates_and_drops_remaining_batches_cleanly() {
        let drops = Arc::new(AtomicUsize::new(0));
        let allocator = Arc::new(FailingAllocator {
            next_id: AtomicUsize::new(0),
            reads: AtomicUsize::new(0),
            drops: drops.clone(),
        });
        let context = testing_context_with(allocator);

        let mut pending = PendingUnloads::new(2);
        let node = NodeId::new(0);
        let mut out = Vec::new();

        pending
            .push_item(node, &context, device_item(&context, 0), &mut out)
            .expect("first batch enqueues");
        let error = pending
            .push_item(node, &context, device_item(&context, 1), &mut out)
            .expect_err("failing first batch propagates when depth is reached");

        assert!(matches!(error, RunError::Transfer { .. }), "{error}");
        drop(pending);
        assert_eq!(
            drops.load(Ordering::SeqCst),
            2,
            "both in-flight batches drop cleanly"
        );
    }
}
