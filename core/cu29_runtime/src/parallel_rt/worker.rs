//! Decisions of the parallel workers.
//!
//! [`run_worker_step`] runs one step of a worker's schedule. It reads and changes the
//! shared lane state only through [`WorkerLanes`]. The generated workers call it with
//! constant steps and the stage of each step.

use super::LaneExecutor;
use super::ProcessStepOutcome;
use super::ProcessStepResult;
use crate::planner::ScheduledStep;
use crate::planner::StepWait;
use cu29_traits::CuError;

/// Whether the worker runs its next step.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WorkerPass {
    Continue,
    Exit,
}

/// Lane state shared by the dispatcher and the workers.
///
/// Each method is one call to [`LaneExecutor`], which can hold several atomic
/// operations. [`run_worker_step`] calls them in declaration order; other threads can
/// run between two calls.
#[doc(hidden)]
pub trait WorkerLanes {
    /// Blocks until `clid` is admitted and returns its CopperList, or `None` when it
    /// will not be admitted.
    fn wait_admitted(&self, clid: u64) -> Option<*mut u8>;

    /// The CopperList after the last admitted one. Read only when [`Self::wait_admitted`]
    /// returned `None`.
    fn next_admission(&self) -> u64;

    /// Blocks until `worker` published `target`, or returns `false` on shutdown.
    fn wait_progress(&self, worker: usize, target: u64) -> bool;

    /// The CopperList from which on stages are skipped: the lowest failed one, `u64::MAX`
    /// when none failed, or 0 after the shutdown.
    fn failure_point(&self) -> u64;

    /// Whether an earlier step aborted `clid`.
    fn is_aborted(&self, clid: u64) -> bool;

    /// Makes the remaining steps of `clid` skip their stage.
    fn abort(&self, clid: u64);

    /// Reports the failure of `clid` to the dispatcher and stops admission.
    fn publish_error(&self, clid: u64, error: CuError);

    /// Publishes the progress of `worker` and wakes the workers that wait for it, and
    /// the dispatcher when the step is `terminal`.
    fn publish_progress(
        &self,
        worker: usize,
        progress: u64,
        dependent_workers: &[usize],
        terminal: bool,
    );
}

impl WorkerLanes for LaneExecutor {
    #[inline]
    fn wait_admitted(&self, clid: u64) -> Option<*mut u8> {
        LaneExecutor::wait_admitted(self, clid)
    }

    #[inline]
    fn next_admission(&self) -> u64 {
        LaneExecutor::next_admission(self)
    }

    #[inline]
    fn wait_progress(&self, worker: usize, target: u64) -> bool {
        LaneExecutor::wait_progress(self, worker, target)
    }

    #[inline]
    fn failure_point(&self) -> u64 {
        LaneExecutor::failure_point(self)
    }

    #[inline]
    fn is_aborted(&self, clid: u64) -> bool {
        LaneExecutor::is_aborted(self, clid)
    }

    #[inline]
    fn abort(&self, clid: u64) {
        LaneExecutor::abort(self, clid);
    }

    #[inline]
    fn publish_error(&self, clid: u64, error: CuError) {
        LaneExecutor::publish_error(self, clid, error);
    }

    #[inline]
    fn publish_progress(
        &self,
        worker: usize,
        progress: u64,
        dependent_workers: &[usize],
        terminal: bool,
    ) {
        LaneExecutor::publish_progress(self, worker, progress, dependent_workers, terminal);
    }
}

/// One step of a worker, the same in every cycle.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WorkerStep<'a> {
    pub copperlists_per_cycle: u64,
    /// CopperList of the step within its cycle.
    pub copperlist_offset: u64,
    pub waits: &'a [StepWait],
    /// `None` when neither a worker nor the dispatcher waits for this step.
    pub publish: Option<StepPublish<'a>>,
}

impl<'a> WorkerStep<'a> {
    /// The descriptor of `step`, which `worker` runs in a schedule of
    /// `copperlists_per_cycle`. The worker's progress grows by `worker_length` per cycle.
    pub fn from_scheduled(
        step: &'a ScheduledStep,
        worker: usize,
        worker_length: u64,
        copperlists_per_cycle: u64,
    ) -> Self {
        Self {
            copperlists_per_cycle,
            copperlist_offset: step.copperlist_offset,
            waits: &step.waits,
            publish: step.publishes().then_some(StepPublish {
                worker,
                worker_length,
                progress: step.progress,
                dependent_workers: &step.dependent_workers,
                terminal: step.terminal,
            }),
        }
    }
}

/// Progress that a worker publishes after a step.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StepPublish<'a> {
    pub worker: usize,
    /// Progress of the worker per cycle.
    pub worker_length: u64,
    /// Progress of the step within its cycle.
    pub progress: u64,
    pub dependent_workers: &'a [usize],
    /// The step is the worker's last one for its CopperList.
    pub terminal: bool,
}

/// Runs `step` in `cycle`. `run_stage` gets the CopperList id and its storage, and
/// turns a panic of the stage into an error.
///
/// After a failure the worker goes on, because a later step can be on an older CopperList
/// that still has to commit. It runs the stages of the CopperLists before the failure point,
/// skips the others, and publishes its progress in both cases. It exits at the first cycle
/// of which nothing was launched.
#[doc(hidden)]
#[inline]
pub fn run_worker_step<L, S>(
    lanes: &L,
    step: &WorkerStep<'_>,
    first_clid: u64,
    cycle: u64,
    run_stage: S,
) -> WorkerPass
where
    L: WorkerLanes,
    S: FnOnce(u64, *mut u8) -> ProcessStepResult,
{
    let cycle_clid = first_clid + cycle * step.copperlists_per_cycle;
    let clid = cycle_clid + step.copperlist_offset;
    if let Some(culist) = lanes.wait_admitted(clid) {
        for wait in step.waits {
            if cycle >= wait.lag {
                let target = (cycle - wait.lag) * wait.from_length + wait.from_progress;
                if !lanes.wait_progress(wait.from_worker, target) {
                    return WorkerPass::Exit;
                }
            }
        }
        // Read after the waits. A worker that skipped an earlier stage of this CopperList
        // read a failure point at or below it before it published the progress that ends the
        // wait here, so this read sees it too. A read before the waits could miss it and run
        // a stage without its input.
        if clid < lanes.failure_point() && !lanes.is_aborted(clid) {
            match run_stage(clid, culist) {
                Ok(ProcessStepOutcome::Continue) => {}
                Ok(ProcessStepOutcome::AbortCopperList) => lanes.abort(clid),
                Err(error) => lanes.publish_error(clid, error),
            }
        }
    } else if lanes.next_admission() <= cycle_clid {
        return WorkerPass::Exit;
    }
    if let Some(publish) = &step.publish {
        lanes.publish_progress(
            publish.worker,
            cycle * publish.worker_length + publish.progress,
            publish.dependent_workers,
            publish.terminal,
        );
    }
    WorkerPass::Continue
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::String;
    use alloc::string::ToString;
    use alloc::vec::Vec;
    use core::cell::RefCell;

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum Call {
        WaitAdmitted(u64),
        WaitProgress(usize, u64),
        NextAdmission,
        FailurePoint,
        IsAborted(u64),
        Stage(u64),
        Abort(u64),
        PublishError(u64, String),
        PublishProgress(usize, u64, Vec<usize>, bool),
    }

    /// Answers from its fields and records every call.
    struct ScriptedLanes {
        calls: RefCell<Vec<Call>>,
        admitted: bool,
        /// The worker whose progress never arrives.
        stalled_worker: Option<usize>,
        next_admission: u64,
        failure_point: u64,
        aborted: bool,
    }

    impl Default for ScriptedLanes {
        fn default() -> Self {
            Self {
                calls: RefCell::new(Vec::new()),
                admitted: true,
                stalled_worker: None,
                next_admission: 0,
                failure_point: u64::MAX,
                aborted: false,
            }
        }
    }

    impl ScriptedLanes {
        fn record(&self, call: Call) {
            self.calls.borrow_mut().push(call);
        }

        /// Runs `step` from CopperList 10 with a stage that returns `outcome`.
        fn run(
            &self,
            step: &WorkerStep<'_>,
            cycle: u64,
            outcome: ProcessStepResult,
        ) -> (WorkerPass, Vec<Call>) {
            let pass = run_worker_step(self, step, 10, cycle, |clid, culist| {
                assert_eq!(culist, storage(clid));
                self.record(Call::Stage(clid));
                outcome
            });
            (pass, self.calls.take())
        }
    }

    /// A distinct address per CopperList. Nothing reads it.
    fn storage(clid: u64) -> *mut u8 {
        core::ptr::without_provenance_mut(clid as usize)
    }

    impl WorkerLanes for ScriptedLanes {
        fn wait_admitted(&self, clid: u64) -> Option<*mut u8> {
            self.record(Call::WaitAdmitted(clid));
            self.admitted.then(|| storage(clid))
        }

        fn wait_progress(&self, worker: usize, target: u64) -> bool {
            self.record(Call::WaitProgress(worker, target));
            self.stalled_worker != Some(worker)
        }

        fn next_admission(&self) -> u64 {
            self.record(Call::NextAdmission);
            self.next_admission
        }

        fn failure_point(&self) -> u64 {
            self.record(Call::FailurePoint);
            self.failure_point
        }

        fn is_aborted(&self, clid: u64) -> bool {
            self.record(Call::IsAborted(clid));
            self.aborted
        }

        fn abort(&self, clid: u64) {
            self.record(Call::Abort(clid));
        }

        fn publish_error(&self, clid: u64, error: CuError) {
            self.record(Call::PublishError(clid, error.to_string()));
        }

        fn publish_progress(
            &self,
            worker: usize,
            progress: u64,
            dependent_workers: &[usize],
            terminal: bool,
        ) {
            self.record(Call::PublishProgress(
                worker,
                progress,
                dependent_workers.to_vec(),
                terminal,
            ));
        }
    }

    /// The second of three steps of worker 1, on the second CopperList of a cycle.
    const STEP: WorkerStep<'static> = WorkerStep {
        copperlists_per_cycle: 2,
        copperlist_offset: 1,
        waits: &[
            StepWait {
                from_worker: 0,
                from_length: 4,
                from_progress: 3,
                lag: 0,
            },
            StepWait {
                from_worker: 2,
                from_length: 5,
                from_progress: 1,
                lag: 2,
            },
        ],
        publish: Some(StepPublish {
            worker: 1,
            worker_length: 3,
            progress: 2,
            dependent_workers: &[0, 2],
            terminal: true,
        }),
    };

    fn published(cycle: u64) -> Call {
        Call::PublishProgress(1, cycle * 3 + 2, [0, 2].to_vec(), true)
    }

    #[test]
    fn test_step_call_order() {
        let (pass, calls) =
            ScriptedLanes::default().run(&STEP, 7, Ok(ProcessStepOutcome::Continue));
        assert_eq!(pass, WorkerPass::Continue);
        assert_eq!(
            calls,
            [
                Call::WaitAdmitted(25),
                Call::WaitProgress(0, 31),
                Call::WaitProgress(2, 26),
                Call::FailurePoint,
                Call::IsAborted(25),
                Call::Stage(25),
                published(7),
            ]
        );
    }

    #[test]
    fn test_lagged_wait_starts_at_its_lag() {
        let lanes = ScriptedLanes::default();
        for (cycle, target) in [(0, None), (1, None), (2, Some(1)), (3, Some(6))] {
            let (_, calls) = lanes.run(&STEP, cycle, Ok(ProcessStepOutcome::Continue));
            assert!(calls.contains(&Call::WaitProgress(0, cycle * 4 + 3)));
            let lagged = calls.iter().find_map(|call| match call {
                Call::WaitProgress(2, target) => Some(*target),
                _ => None,
            });
            assert_eq!(lagged, target, "cycle {cycle}");
        }
    }

    #[test]
    fn test_exits_when_nothing_of_the_cycle_is_launched() {
        let lanes = ScriptedLanes {
            admitted: false,
            next_admission: 14,
            ..Default::default()
        };
        let (pass, calls) = lanes.run(&STEP, 2, Ok(ProcessStepOutcome::Continue));
        assert_eq!(pass, WorkerPass::Exit);
        assert_eq!(calls, [Call::WaitAdmitted(15), Call::NextAdmission]);
    }

    /// Later steps of the cycle can be on the CopperList that was launched.
    #[test]
    fn test_goes_on_past_a_copperlist_that_is_not_launched() {
        let lanes = ScriptedLanes {
            admitted: false,
            next_admission: 15,
            ..Default::default()
        };
        let (pass, calls) = lanes.run(&STEP, 2, Ok(ProcessStepOutcome::Continue));
        assert_eq!(pass, WorkerPass::Continue);
        assert_eq!(
            calls,
            [Call::WaitAdmitted(15), Call::NextAdmission, published(2)]
        );
    }

    #[test]
    fn test_failed_dependency_wait_exits() {
        let lanes = ScriptedLanes {
            stalled_worker: Some(0),
            ..Default::default()
        };
        let (pass, calls) = lanes.run(&STEP, 2, Ok(ProcessStepOutcome::Continue));
        assert_eq!(pass, WorkerPass::Exit);
        assert_eq!(calls, [Call::WaitAdmitted(15), Call::WaitProgress(0, 11)]);
    }

    #[test]
    fn test_stage_is_skipped_from_the_failure_point_on() {
        for (failure_point, runs) in [(0, false), (10, false), (11, false), (12, true)] {
            let lanes = ScriptedLanes {
                failure_point,
                ..Default::default()
            };
            let (pass, calls) = lanes.run(&STEP, 0, Ok(ProcessStepOutcome::Continue));
            assert_eq!(pass, WorkerPass::Continue);
            let mut expected = [
                Call::WaitAdmitted(11),
                Call::WaitProgress(0, 3),
                Call::FailurePoint,
            ]
            .to_vec();
            if runs {
                expected.extend([Call::IsAborted(11), Call::Stage(11)]);
            }
            expected.push(published(0));
            assert_eq!(calls, expected, "failure point {failure_point}");
        }
    }

    #[test]
    fn test_aborted_copperlist_skips_the_stage_and_publishes() {
        let lanes = ScriptedLanes {
            aborted: true,
            ..Default::default()
        };
        let (pass, calls) = lanes.run(&STEP, 0, Ok(ProcessStepOutcome::Continue));
        assert_eq!(pass, WorkerPass::Continue);
        assert_eq!(
            calls[calls.len() - 2..],
            [Call::IsAborted(11), published(0)]
        );
    }

    #[test]
    fn test_stage_abort_is_recorded_before_progress() {
        let (pass, calls) =
            ScriptedLanes::default().run(&STEP, 0, Ok(ProcessStepOutcome::AbortCopperList));
        assert_eq!(pass, WorkerPass::Continue);
        assert_eq!(
            calls[calls.len() - 3..],
            [Call::Stage(11), Call::Abort(11), published(0)]
        );
    }

    #[test]
    fn test_stage_error_is_reported_before_progress() {
        let error = CuError::from("stage failed");
        let message = error.to_string();
        let (pass, calls) = ScriptedLanes::default().run(&STEP, 0, Err(error));
        assert_eq!(pass, WorkerPass::Continue);
        assert_eq!(
            calls[calls.len() - 3..],
            [
                Call::Stage(11),
                Call::PublishError(11, message),
                published(0)
            ]
        );
    }

    #[test]
    fn test_step_nothing_waits_for_does_not_publish() {
        let step = WorkerStep {
            waits: &[],
            publish: None,
            ..STEP
        };
        let (pass, calls) =
            ScriptedLanes::default().run(&step, 0, Ok(ProcessStepOutcome::Continue));
        assert_eq!(pass, WorkerPass::Continue);
        assert_eq!(
            calls,
            [
                Call::WaitAdmitted(11),
                Call::FailurePoint,
                Call::IsAborted(11),
                Call::Stage(11)
            ]
        );
    }
}
