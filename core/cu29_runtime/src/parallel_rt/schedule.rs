//! The parallel schedule of a generated application as constant data.
//!
//! The macro emits one [`ParallelSchedule`] per mission. The generated workers and the
//! dispatcher read it at compile time, and [`check`](super::check) reads the same one.

use super::ParallelRtStageMetadata;
use super::WorkerStep;
use crate::planner::StepPrecedence;

/// The parallel schedule of one mission.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParallelSchedule {
    pub stages: &'static [ParallelRtStageMetadata],
    pub workers: &'static [ParallelWorker],
    /// Per CopperList of a cycle: when each worker is done with it.
    pub completion: &'static [&'static [WorkerCompletion]],
    pub copperlists_per_cycle: u32,
    pub max_in_flight: usize,
    /// CopperLists of the runtime's arena.
    pub storage_slots: usize,
    /// How many CopperLists after a launched one need storage.
    pub reservation_horizon: usize,
    /// Output returns storage from its own thread.
    pub async_output: bool,
    /// The configuration of the build has a rate target. A configuration given at
    /// startup can differ.
    pub rate_limited: bool,
    /// Per CopperList of a cycle: worker and position of its last step there. For the
    /// check only, like [`ParallelStep::precedences`].
    pub last_steps: &'static [&'static [(usize, u64)]],
}

/// One worker thread of a [`ParallelSchedule`].
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParallelWorker {
    pub id: &'static str,
    /// The steps of a cycle, in execution order.
    pub steps: &'static [ParallelStep],
}

/// One step of a [`ParallelWorker`].
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParallelStep {
    /// Index in [`ParallelSchedule::stages`].
    pub stage: usize,
    /// What the worker runs.
    pub coordination: WorkerStep<'static>,
    /// The declared dependencies of the step. They come from the plan, not from
    /// `coordination`, so the check can compare the two.
    pub precedences: &'static [StepPrecedence],
}

/// Progress at which a worker is done with a CopperList.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkerCompletion {
    pub worker: usize,
    /// Progress of the worker per cycle.
    pub worker_length: u64,
    /// Progress of its last step for the CopperList within its cycle.
    pub progress: u64,
}

/// Whether every worker is done with the CopperList that is `index` launches after the
/// first one. `reached` tells whether a worker published some progress.
#[doc(hidden)]
#[inline]
pub fn copperlist_completed<C: AsRef<[WorkerCompletion]>>(
    completion: &[C],
    index: u64,
    reached: impl Fn(usize, u64) -> bool,
) -> bool {
    let copperlists_per_cycle = completion.len() as u64;
    let cycle = index / copperlists_per_cycle;
    completion[(index % copperlists_per_cycle) as usize]
        .as_ref()
        .iter()
        .all(|entry| reached(entry.worker, cycle * entry.worker_length + entry.progress))
}

/// A generated application, which is one mission of a configuration.
#[doc(hidden)]
pub trait ParallelApp {
    /// `None` when the mission runs on one thread.
    const PARALLEL_SCHEDULE: Option<&'static ParallelSchedule>;
}
