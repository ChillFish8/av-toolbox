use std::sync::mpsc::{Receiver, SyncSender, TryRecvError};

use av_toolbox_gpu::{AnyItem, ChunkRoute, FrameContext};

use super::region::WorkerSlot;
use crate::chunks::chunk_in;
use crate::worker::{RegionRunner, WorkerOutput};
use crate::{Flow, RunError, WorkItem, WorkResult};

/// Runs one worker of an exchanged region, one unit at a time.
///
/// Every unit after the first is started by its own first bundle arriving rather than by the
/// unit before it closing, so a worker whose stream ends on a unit close never leaves its
/// stages holding a start they will never see the end of.
///
/// Records the disperse hands over are held by the region whether or not it is started. They leave
/// ahead of what the next bundle produces, or after the region's next end flush.
///
/// Nothing here reads the stop flag. Everything a worker waits on is a channel: its disperse
/// closes the work channel when it winds down, and its aggregate dropping the other end closes
/// the results one. Walking out part way through a unit instead would leave the aggregate
/// waiting on a close that never comes.
///
/// An aggregate that has already gone ends this the same way an `EndOfStream` does, by leaving
/// the loop, so the flush below still runs. Returning from inside the loop instead would leave
/// every stage in this worker holding a start it never sees the end of.
pub(crate) fn run_worker(worker: WorkerSlot) -> Result<(), RunError> {
    let WorkerSlot {
        mut runner,
        mut context,
        work_receiver,
        result_sender,
    } = worker;

    let route = runner.route();

    runner.start(&mut context)?;
    let mut started = true;
    let mut chunk_in_hand = None;

    loop {
        let Some(item) = recv_work(
            &work_receiver,
            &mut runner,
            &mut context,
            &result_sender,
            chunk_in_hand,
        )?
        else {
            break;
        };

        match item {
            WorkItem::Bundle(bundle) => {
                if !started {
                    runner.start(&mut context)?;
                    started = true;
                }

                chunk_in_hand = bundle_chunk(&bundle, route);

                let run = runner.run(&mut context, bundle);
                let produced = run.map_err(|error| named_chunk(error, chunk_in_hand))?;
                if send_results(&result_sender, produced).is_err() {
                    break;
                }
            },
            WorkItem::Unit(unit, bundle) => {
                if !started {
                    runner.start(&mut context)?;
                    started = true;
                }

                chunk_in_hand = bundle_chunk(&bundle, route);

                let run = runner.run_unit(&mut context, unit, bundle);
                let produced = run.map_err(|error| named_chunk(error, chunk_in_hand))?;
                if send_outputs(&result_sender, produced).is_err() {
                    break;
                }
            },
            WorkItem::Records(records) => runner.offer_records(records),
            WorkItem::EndOfChunk(chunk) => {
                chunk_in_hand = Some(chunk);

                if started {
                    let end = runner.end_unit(&mut context, Some(chunk));
                    let flushed = end.map_err(|error| error.in_chunk(chunk))?;
                    started = false;

                    if send_outputs(&result_sender, flushed).is_err() {
                        break;
                    }
                }

                if result_sender.send(WorkResult::EndOfUnit(chunk)).is_err() {
                    break;
                }
            },
            WorkItem::EndOfStream => break,
        }
    }

    if started {
        let end = runner.end_unit(&mut context, chunk_in_hand);
        let flushed = end.map_err(|error| named_chunk(error, chunk_in_hand))?;
        send_outputs(&result_sender, flushed).ok();
    }

    result_sender.send(WorkResult::EndOfStream).ok();
    Ok(())
}

/// Receives the next work item, draining pending async unloads before blocking when the queue is empty.
fn recv_work(
    work_receiver: &Receiver<WorkItem>,
    runner: &mut RegionRunner,
    context: &mut FrameContext,
    result_sender: &SyncSender<WorkResult>,
    chunk_in_hand: Option<u64>,
) -> Result<Option<WorkItem>, RunError> {
    if runner.has_pending_unloads() {
        match work_receiver.try_recv() {
            Ok(item) => return Ok(Some(item)),
            Err(TryRecvError::Disconnected) => return Ok(None),
            Err(TryRecvError::Empty) => {
                let drained = runner
                    .drain_unit_unloads(context)
                    .map_err(|error| named_chunk(error, chunk_in_hand))?;
                if send_outputs(result_sender, drained).is_err() {
                    return Ok(None);
                }
            },
        }
    }

    Ok(work_receiver.recv().ok())
}

/// The chunk a bundle belongs to on `route`, taken from the first slot carrying an item.
fn bundle_chunk(bundle: &[Option<AnyItem>], route: Option<ChunkRoute>) -> Option<u64> {
    let item = bundle.iter().flatten().next()?;

    Some(chunk_in(item.meta(), route))
}

/// `error`, said to have come from `chunk` when there is one to name.
fn named_chunk(error: RunError, chunk: Option<u64>) -> RunError {
    match chunk {
        Some(chunk) => error.in_chunk(chunk),
        None => error,
    }
}

fn send_results(result_sender: &SyncSender<WorkResult>, flows: Vec<Flow>) -> Result<(), ()> {
    for flow in flows {
        let result = match flow {
            Flow::Item(item) => WorkResult::Item(item),
            Flow::Record(record) => WorkResult::Record(record),
        };
        result_sender.send(result).map_err(|_| ())?;
    }

    Ok(())
}

fn send_outputs(result_sender: &SyncSender<WorkResult>, outputs: Vec<WorkerOutput>) -> Result<(), ()> {
    for output in outputs {
        let result = match output {
            WorkerOutput::Flow(Flow::Item(item)) => WorkResult::Item(item),
            WorkerOutput::Flow(Flow::Record(record)) => WorkResult::Record(record),
            WorkerOutput::EndOfUnit(unit) => WorkResult::EndOfUnit(unit),
        };
        result_sender.send(result).map_err(|_| ())?;
    }

    Ok(())
}
