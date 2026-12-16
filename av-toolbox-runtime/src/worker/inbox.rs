use std::collections::{HashSet, VecDeque};

use av_toolbox_gpu::{AnyItem, MetaRecord};

use super::unload::StepFlow;
use crate::Flow;
use crate::flow::Sightings;

/// Non-item events waiting behind the items that preceded them in an [Inbox].
pub(super) enum WaitingMarker {
    Record(MetaRecord),
    EndOfUnit(u64),
}

/// Records offered to a region from outside, waiting to leave through its head.
///
/// `seen` names the records offered since the region last ended, so one arriving again by another link
/// is dropped.
pub(super) struct Offered {
    waiting: VecDeque<MetaRecord>,
    seen: Sightings,
}

impl Offered {
    pub(super) fn fed_by(links: usize) -> Self {
        Self {
            waiting: VecDeque::new(),
            seen: Sightings::for_routes(links),
        }
    }

    pub(super) fn offer(&mut self, record: MetaRecord) {
        let first_sighting = self.seen.first(&record);
        if first_sighting {
            self.waiting.push_back(record);
        }
    }

    pub(super) fn take(&mut self) -> Vec<MetaRecord> {
        self.waiting.drain(..).collect()
    }

    /// Takes every waiting record, and forgets every record seen, as the region ends.
    pub(super) fn drain(&mut self) -> Vec<MetaRecord> {
        self.seen.forget();

        self.take()
    }
}

/// What one node after the head is waiting on.
///
/// `queues` holds one queue of items per feed. `waiting` holds each record or unit boundary that
/// reached the node beside how many bundles the node must have taken before it leaves, which is
/// every item that arrived ahead of it on its feed.
pub(super) struct Inbox {
    pub(super) queues: Vec<VecDeque<AnyItem>>,
    waiting: VecDeque<(u64, WaitingMarker)>,
    seen: Sightings,
    seen_units: HashSet<u64>,
    pub(super) consumed: u64,
}

impl Inbox {
    pub(super) fn new(feeds: usize) -> Self {
        Self {
            queues: vec![VecDeque::new(); feeds],
            waiting: VecDeque::new(),
            seen: Sightings::for_routes(feeds),
            seen_units: HashSet::new(),
            consumed: 0,
        }
    }

    /// Places `flow`, arriving on feed `feed`, behind everything that feed already holds.
    pub(super) fn receive(&mut self, feed: usize, flow: &StepFlow) {
        let queue = &mut self.queues[feed];

        match flow {
            StepFlow::Flow(Flow::Item(item)) => queue.push_back(item.clone()),
            StepFlow::Flow(Flow::Record(record)) => {
                let first_sighting = self.seen.first(record);
                if !first_sighting {
                    return;
                }

                let threshold = self.consumed + queue.len() as u64;
                self.waiting
                    .push_back((threshold, WaitingMarker::Record(record.clone())));
            },
            StepFlow::EndOfUnit(unit) => {
                if !self.seen_units.insert(*unit) {
                    return;
                }

                let threshold = self.consumed + queue.len() as u64;
                self.waiting
                    .push_back((threshold, WaitingMarker::EndOfUnit(*unit)));
            },
        }
    }

    /// Takes every waiting marker whose items ahead of it have all been taken, in arrival order.
    pub(super) fn due(&mut self) -> Vec<WaitingMarker> {
        let mut due = Vec::new();
        let mut later = VecDeque::with_capacity(self.waiting.len());

        for (threshold, marker) in self.waiting.drain(..) {
            if threshold <= self.consumed {
                due.push(marker);
            } else {
                later.push_back((threshold, marker));
            }
        }

        self.waiting = later;
        due
    }

    /// Takes every waiting marker and forgets seen records and units once nothing more can arrive.
    pub(super) fn drain(&mut self) -> Vec<WaitingMarker> {
        self.seen.forget();
        self.seen_units.clear();

        self.waiting.drain(..).map(|(_, marker)| marker).collect()
    }
}
