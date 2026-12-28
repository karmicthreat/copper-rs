//! [`LaneExecutor`](crate::parallel_rt::LaneExecutor) as plain data.
//!
//! The methods have the names and the statement order of the originals, so the two can
//! be read side by side. Differences:
//!
//! - One call is one atomic transition.
//! - A thread is its park token: `unpark` sets it, and a thread that parks goes on once
//!   it is set.
//! - A call that parks returns [`Wait::Park`]. The caller keeps the thread parked until
//!   its token is set, then makes the call again.
//! - With `exact` off, two parts of the state are cut down to what a run can tell apart:
//!   see the module documentation of the check.
//! - The storage pointer of a CopperList is its id. Keyframe pointers and error values
//!   are left out.

use crate::curuntime::ProcessStepOutcome;
use alloc::vec;
use alloc::vec::Vec;

/// Result of a call that can park its thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Wait<T> {
    Ready(T),
    Park,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct LaneSlot {
    aborted: bool,
    /// Also stands for the storage pointer.
    clid: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum FailureSlot {
    Empty,
    Ready(u64),
    Taken,
}

/// A worker thread before and after `register_worker`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum WorkerThread {
    Unregistered,
    Registered { token: bool, parked: bool },
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct LaneModel {
    exact: bool,
    admitted: u64,
    stopping: bool,
    shutdown: bool,
    worker_progress: Vec<u64>,
    slots: Vec<LaneSlot>,
    dispatcher_generation: u64,
    /// Park token of the dispatcher thread.
    dispatcher: bool,
    worker_threads: Vec<WorkerThread>,
    failure: FailureSlot,
}

impl LaneModel {
    pub(super) fn new(first_clid: u64, max_in_flight: usize, workers: usize, exact: bool) -> Self {
        Self {
            exact,
            admitted: first_clid,
            stopping: false,
            shutdown: false,
            worker_progress: vec![0; workers],
            slots: vec![
                LaneSlot {
                    aborted: false,
                    clid: u64::MAX,
                };
                max_in_flight.max(1)
            ],
            dispatcher_generation: 0,
            dispatcher: false,
            worker_threads: vec![WorkerThread::Unregistered; workers],
            failure: FailureSlot::Empty,
        }
    }

    fn slot_index(&self, clid: u64) -> usize {
        (clid % self.slots.len() as u64) as usize
    }

    fn slot(&self, clid: u64) -> &LaneSlot {
        &self.slots[self.slot_index(clid)]
    }

    fn wake_dispatcher(&mut self) {
        if self.exact {
            self.dispatcher_generation += 1;
        } else {
            self.dispatcher_generation = 1;
        }
        self.dispatcher = true;
    }

    fn unpark_worker(&mut self, worker: usize) {
        if let WorkerThread::Registered { token, parked } = &mut self.worker_threads[worker] {
            *token |= self.exact || *parked;
        }
    }

    fn wake_all_workers(&mut self) {
        for worker in 0..self.worker_threads.len() {
            self.unpark_worker(worker);
        }
    }

    fn wait_until(&self, condition: bool) -> Wait<bool> {
        if condition {
            Wait::Ready(true)
        } else if self.shutdown {
            Wait::Ready(false)
        } else {
            Wait::Park
        }
    }

    /// Consumes the park token of the dispatcher and returns whether it was set.
    pub(super) fn unpark_dispatcher_thread(&mut self) -> bool {
        core::mem::take(&mut self.dispatcher)
    }

    /// Whether the dispatcher has a park token.
    pub(super) fn has_dispatcher_token(&self) -> bool {
        self.dispatcher
    }

    /// Consumes the park token of `worker` and returns whether it was set.
    pub(super) fn unpark_worker_thread(&mut self, worker: usize) -> bool {
        match &mut self.worker_threads[worker] {
            WorkerThread::Unregistered => false,
            WorkerThread::Registered { token, .. } => core::mem::take(token),
        }
    }

    /// Records whether `worker` is parked.
    pub(super) fn set_parked(&mut self, worker: usize, value: bool) {
        if let WorkerThread::Registered { parked, .. } = &mut self.worker_threads[worker] {
            *parked = value;
        }
    }

    pub(super) fn register_worker(&mut self, worker: usize) {
        self.worker_threads[worker] = WorkerThread::Registered {
            token: false,
            parked: false,
        };
    }

    pub(super) fn progress_generation(&self) -> u64 {
        self.dispatcher_generation
    }

    /// The dispatcher reads the generation for its next wait.
    pub(super) fn observe_generation(&mut self) -> u64 {
        if !self.exact {
            self.dispatcher_generation = 0;
        }
        self.dispatcher_generation
    }

    /// The part of `wait_for_progress` before its park.
    pub(super) fn wait_for_progress(&self, observed: u64) -> Wait<()> {
        if self.dispatcher_generation != observed {
            return Wait::Ready(());
        }
        Wait::Park
    }

    pub(super) fn admit(&mut self, clid: u64) {
        let slot = self.slot_index(clid);
        self.slots[slot] = LaneSlot {
            aborted: false,
            clid,
        };
        self.admitted = clid + 1;
        self.wake_all_workers();
    }

    pub(super) fn next_admission(&self) -> u64 {
        self.admitted
    }

    pub(super) fn stop_admitting(&mut self) {
        self.stopping = true;
        self.wake_all_workers();
    }

    pub(super) fn request_shutdown(&mut self) {
        self.shutdown = true;
        self.wake_dispatcher();
        self.wake_all_workers();
    }

    pub(super) fn is_shut_down(&self) -> bool {
        self.shutdown
    }

    pub(super) fn wait_admitted(&self, clid: u64) -> Wait<Option<u64>> {
        match self.wait_until(self.admitted > clid || self.stopping) {
            Wait::Park => Wait::Park,
            Wait::Ready(ready) if !ready || self.admitted <= clid => Wait::Ready(None),
            Wait::Ready(_) => Wait::Ready(Some(self.slot(clid).clid)),
        }
    }

    pub(super) fn wait_progress(&self, worker: usize, target: u64) -> Wait<bool> {
        self.wait_until(self.worker_progress[worker] >= target)
    }

    pub(super) fn worker_reached(&self, worker: usize, target: u64) -> bool {
        self.worker_progress[worker] >= target
    }

    pub(super) fn publish_progress(
        &mut self,
        worker: usize,
        progress: u64,
        dependent_workers: &[usize],
        terminal: bool,
    ) {
        self.worker_progress[worker] = progress;
        for &dependent in dependent_workers {
            self.unpark_worker(dependent);
        }
        if terminal {
            self.wake_dispatcher();
        }
    }

    pub(super) fn publish_error(&mut self, clid: u64) {
        if self.failure == FailureSlot::Empty {
            self.failure = FailureSlot::Ready(clid);
        }
        self.stop_admitting();
        self.wake_dispatcher();
    }

    /// The outcome of `clid`, or `None` when its slot holds another CopperList. The
    /// original asserts that in debug builds.
    pub(super) fn completion_outcome(&self, clid: u64) -> Option<ProcessStepOutcome> {
        let slot = self.slot(clid);
        if slot.clid != clid {
            return None;
        }
        Some(if slot.aborted {
            ProcessStepOutcome::AbortCopperList
        } else {
            ProcessStepOutcome::Continue
        })
    }

    pub(super) fn take_failure(&mut self) -> Option<u64> {
        let FailureSlot::Ready(clid) = self.failure else {
            return None;
        };
        self.failure = FailureSlot::Taken;
        Some(clid)
    }

    pub(super) fn abort(&mut self, clid: u64) {
        let slot = self.slot_index(clid);
        self.slots[slot].aborted = true;
    }

    pub(super) fn is_aborted(&self, clid: u64) -> bool {
        self.slot(clid).aborted
    }
}
