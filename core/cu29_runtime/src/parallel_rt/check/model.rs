//! The threads of a parallel run and the state they share.
//!
//! [`dispatcher_step`], [`worker_step`] and [`output_step`] advance one thread by one
//! transition. They call the logic under test with environments that act on
//! [`Shared`]. Each environment method mirrors the generated `ParallelDispatchEnv` or
//! the forwarding of `LaneExecutor`.
//! [`outside_step`] stands for code that the dispatcher calls and that parks on its own.

use super::Call;
use super::CheckOptions;
use super::Reached;
use super::ScheduleLogic;
use super::ViolationKind;
use super::lane_model::LaneModel;
use super::lane_model::Wait;
use super::replay::Answer;
use super::replay::Choices;
use super::replay::Effect;
use super::replay::Fault;
use super::replay::Replay;
use super::replay::Reply;
use super::replay::Scope;
use super::replay::StageOutcome;
use super::replay::Suspension;
use super::tables::ScheduleTables;
use crate::curuntime::ProcessStepOutcome;
use crate::curuntime::ProcessStepResult;
use crate::parallel_rt::DispatchCore;
use crate::parallel_rt::DispatchEnv;
use crate::parallel_rt::DispatchPass;
use crate::parallel_rt::StopRequest;
use crate::parallel_rt::WaitFor;
use crate::parallel_rt::WorkerLanes;
use crate::parallel_rt::WorkerPass;
use crate::parallel_rt::WorkerStep;
use crate::parallel_rt::copperlist_completed;
use alloc::collections::VecDeque;
use alloc::format;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::RefCell;
use cu29_clock::CuDuration;
use cu29_traits::CuError;
use cu29_traits::CuResult;

/// What stays the same during a check.
pub(super) struct Setup<'a> {
    pub(super) tables: &'a ScheduleTables<'a>,
    pub(super) options: &'a CheckOptions,
    /// The run is asked to stop after this many launches: whole cycles.
    pub(super) copperlists: u64,
}

/// State that more than one thread touches, and the history the properties need.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct Shared {
    pub(super) lanes: LaneModel,
    /// Arena slots that `DispatchSlots` holds.
    free_slots: Vec<bool>,
    /// Arena slots handed to the output worker, then the ones it is done with.
    output_queue: VecDeque<usize>,
    output_done: VecDeque<usize>,
    exited_workers: usize,

    failures_left: u32,
    aborts_left: u32,

    /// Steps that each worker dealt with, whether or not it ran their stage or published
    /// them.
    steps_done: Vec<u64>,
    /// The lowest CopperList with a stage that failed or did not run, other than after an
    /// abort.
    oldest_gap: Option<u64>,
    /// The next CopperList to commit.
    next_commit: u64,
    /// The lowest CopperList that a worker reported as failed.
    oldest_failure: Option<u64>,
    /// The dispatcher stopped admission or left its loop.
    admission_closed: bool,
    stage_faulted: bool,
    /// An effect of the dispatcher failed, or the checkpoint was wrong.
    dispatcher_faulted: bool,
    /// A worker could not start.
    startup_faulted: bool,
    /// Per lane slot: a stage asked to abort its CopperList.
    aborts_asked: Vec<bool>,
}

/// The rate deadline as the dispatcher's clock shows it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Deadline {
    Unlimited,
    Ahead,
    Passed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum DispatcherPark {
    No,
    Untimed,
    Timed,
}

/// What only the dispatcher reads and writes, besides its [`DispatchCore`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct DispatcherLocal {
    parked: DispatcherPark,
    deadline: Deadline,
    checkpoint: u64,
    /// A read of the failure point showed a failure.
    failure_seen: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum Dispatcher {
    /// In a pass that started from `core` and got `answers` so far.
    Pass {
        core: DispatchCore,
        answers: Vec<Answer>,
        local: DispatcherLocal,
    },
    /// Out of its loop, before `request_shutdown`. `error` tells whether the dispatcher
    /// itself failed.
    Leaving {
        error: bool,
    },
    /// Joins the workers, then waits for the slots that output holds.
    Joining {
        error: bool,
    },
    Exited,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum Worker {
    /// Spawned, not registered.
    Starting,
    /// Could not apply its placement.
    Misplaced,
    /// In step `step` of `cycle`, with `answers` so far.
    Running {
        cycle: u64,
        step: usize,
        answers: Vec<Answer>,
        parked: bool,
    },
    Exited {
        failed: Option<u64>,
    },
}

/// A broken property.
#[derive(Clone, Debug)]
pub(super) struct Finding {
    pub(super) kind: ViolationKind,
    pub(super) detail: String,
}

/// One transition of a thread in state `T`.
pub(super) struct Transition<T> {
    /// `None` when the thread is blocked or the transition broke a property.
    pub(super) next: Option<(T, Shared)>,
    pub(super) finding: Option<Finding>,
    /// The call at which the thread stopped.
    pub(super) pending: Option<Call>,
    pub(super) log: Vec<String>,
    pub(super) reached: Reached,
}

impl<T> Transition<T> {
    fn to(next: T, shared: Shared, log: Vec<String>) -> Self {
        Self {
            next: Some((next, shared)),
            finding: None,
            pending: None,
            log,
            reached: Reached::default(),
        }
    }

    fn blocked(call: Call) -> Self {
        Self {
            pending: Some(call),
            ..Self::none()
        }
    }

    /// The thread has nothing to do.
    fn none() -> Self {
        Self {
            next: None,
            finding: None,
            pending: None,
            log: Vec::new(),
            reached: Reached::default(),
        }
    }
}

/// Records a broken property and ends the transition.
fn violated<R>(finding: &mut Option<Finding>, kind: ViolationKind, detail: String) -> Effect<R> {
    *finding = Some(Finding { kind, detail });
    Effect::Violated
}

impl Setup<'_> {
    fn first_clid(&self) -> u64 {
        self.options.first_clid
    }

    pub(super) fn initial_shared(&self) -> Shared {
        let tables = self.tables;
        let workers = tables.steps.len();
        Shared {
            lanes: LaneModel::new(
                self.first_clid(),
                tables.max_in_flight,
                workers,
                self.options.full_search,
            ),
            free_slots: vec![true; tables.storage_slots],
            output_queue: VecDeque::new(),
            output_done: VecDeque::new(),
            exited_workers: 0,
            failures_left: self.options.failures,
            aborts_left: self.options.aborts,
            steps_done: vec![0; workers],
            oldest_gap: None,
            next_commit: self.first_clid(),
            oldest_failure: None,
            admission_closed: false,
            stage_faulted: false,
            dispatcher_faulted: false,
            startup_faulted: false,
            aborts_asked: vec![false; tables.max_in_flight],
        }
    }

    pub(super) fn initial_dispatcher(&self, deadline: Deadline) -> Dispatcher {
        Dispatcher::Pass {
            core: DispatchCore::new(
                self.first_clid(),
                self.tables.max_in_flight,
                u64::from(self.tables.copperlists_per_cycle),
            ),
            answers: Vec::new(),
            local: DispatcherLocal {
                parked: DispatcherPark::No,
                deadline,
                checkpoint: self.first_clid(),
                failure_seen: false,
            },
        }
    }

    fn storage_slot(&self, clid: u64) -> usize {
        (clid % self.tables.storage_slots as u64) as usize
    }

    fn lane_slot(&self, clid: u64) -> usize {
        (clid % self.tables.max_in_flight as u64) as usize
    }

    /// The generated `completion_ready`.
    fn completion_ready(&self, lanes: &LaneModel, clid: u64) -> bool {
        copperlist_completed(
            &self.tables.completion,
            clid - self.first_clid(),
            |worker, progress| lanes.worker_reached(worker, progress),
        )
    }

    /// The scope of a shared call for which `early` tells whether [`Scope::Early`] holds.
    /// The module documentation of the check gives the reasons.
    fn scope(&self, early: bool) -> Scope {
        if early && !self.options.full_search {
            Scope::Early
        } else {
            Scope::Shared
        }
    }

    /// CopperList that `worker` works on in its step `step` of `cycle`.
    fn clid_of(&self, worker: usize, step: usize, cycle: u64) -> u64 {
        self.first_clid()
            + cycle * u64::from(self.tables.copperlists_per_cycle)
            + self.tables.steps[worker][step].copperlist_offset
    }

    fn stage_label(&self, worker: usize, step: usize) -> Rc<str> {
        Rc::clone(&self.tables.stage_labels[self.tables.stages[worker][step]])
    }

    /// Whether `worker` dealt with its step at `position` of `cycle`.
    fn step_done(&self, shared: &Shared, worker: usize, cycle: u64, position: u64) -> bool {
        let steps = self.tables.steps[worker].len() as u64;
        shared.steps_done[worker] > cycle * steps + position
    }

    /// Whether the workers dealt with every step of `clid`, going by what the workers did
    /// instead of what they published.
    fn is_complete(&self, shared: &Shared, clid: u64) -> bool {
        let per_cycle = u64::from(self.tables.copperlists_per_cycle);
        let index = clid - self.first_clid();
        self.tables.last_steps[(index % per_cycle) as usize]
            .iter()
            .all(|&(worker, position)| self.step_done(shared, worker, index / per_cycle, position))
    }

    fn worker_step(&self, worker: usize, step: usize) -> &WorkerStep<'_> {
        &self.tables.steps[worker][step]
    }
}

impl Shared {
    /// Chooses whether an effect fails, while the budget lasts.
    fn effect_fails(&mut self, choices: &mut Choices, enabled: bool) -> bool {
        let fails = enabled && self.failures_left > 0 && choices.choose(2) == 1;
        if fails {
            self.failures_left -= 1;
            self.dispatcher_faulted = true;
        }
        fails
    }

    fn recycle_output(&mut self) -> bool {
        let Some(slot) = self.output_done.pop_front() else {
            return false;
        };
        self.free_slots[slot] = true;
        true
    }

    fn report_failure(&mut self, clid: u64) {
        self.oldest_failure = lowest(self.oldest_failure, clid);
    }

    /// Records that `worker` dealt with its next step, which is on `clid`. `covered` tells
    /// that the stage ran without an error or was skipped after an abort.
    fn finish_step(&mut self, worker: usize, clid: u64, covered: bool) {
        self.steps_done[worker] += 1;
        if !covered {
            self.oldest_gap = lowest(self.oldest_gap, clid);
        }
    }
}

fn lowest(oldest: Option<u64>, clid: u64) -> Option<u64> {
    Some(oldest.map_or(clid, |oldest| oldest.min(clid)))
}

/// The generated `ParallelDispatchEnv` on the model.
///
/// Local calls, and why no other thread can tell when they run:
///
/// - `commit_in_sync`, `release_commit`: only the dispatcher thread reads or writes
///   the commit checkpoint while the loop runs.
/// - `stop_requested`: asks the caller of the run loop, which this model answers with a
///   free choice.
/// - `deadline_remaining`, `deadline_ready`, `record_tick`: the limiter belongs to the
///   dispatcher, and nothing else reads its clock. Time can pass at each read.
/// - `has_pending_storage`: counts submitted minus reclaimed slots, both by the
///   dispatcher.
/// - `discard_output_slot_wait`: a measurement of the dispatcher.
/// - `try_reclaim_storage` with synchronous output, which returns `None` at once.
struct DispatchModel<'a> {
    setup: &'a Setup<'a>,
    replay: Replay,
    choices: &'a mut Choices,
    shared: Shared,
    local: DispatcherLocal,
    finding: Option<Finding>,
    generation_reads: usize,
    reached: Reached,
}

const EFFECT_FAILED: &str = "injected effect failure";

fn effect_result(reply: Result<bool, Fault>) -> CuResult<bool> {
    reply.map_err(|_| CuError::from(EFFECT_FAILED))
}

impl DispatchEnv for DispatchModel<'_> {
    fn progress_generation(&mut self) -> u64 {
        self.generation_reads += 1;
        let lanes = &mut self.shared.lanes;
        self.replay
            .call(Call::ProgressGeneration, Scope::Shared, 0, || {
                Effect::Done(lanes.observe_generation())
            })
    }

    fn try_reclaim_storage(&mut self) -> CuResult<bool> {
        let async_output = self.setup.tables.async_output;
        let scope = if async_output {
            Scope::Shared
        } else {
            Scope::Local
        };
        // The poison ends the pass and with it the reclaim loop.
        let reply = self
            .replay
            .call(Call::TryReclaimStorage, scope, Err(Fault), || {
                if self.shared.recycle_output() {
                    return Effect::Done(Ok(true));
                }
                let can_fail = async_output && self.setup.options.faults.effect;
                Effect::Done(if self.shared.effect_fails(self.choices, can_fail) {
                    Err(Fault)
                } else {
                    Ok(false)
                })
            });
        effect_result(reply)
    }

    fn completion_ready(&mut self, clid: u64) -> bool {
        let ready = self.setup.completion_ready(&self.shared.lanes, clid);
        let scope = self.setup.scope(ready);
        self.replay
            .call(Call::CompletionReady(clid), scope, false, || {
                Effect::Done(ready)
            })
    }

    fn failure_point(&mut self) -> Option<u64> {
        let lanes = &self.shared.lanes;
        let local = &mut self.local;
        self.replay
            .call(Call::FailurePoint, Scope::Shared, None, || {
                let clid = lanes.failure_point();
                let failure = (clid != u64::MAX).then_some(clid);
                local.failure_seen |= failure.is_some();
                Effect::Done(failure)
            })
    }

    fn commit_in_sync(&mut self, clid: u64) -> bool {
        self.replay
            .call(Call::CommitInSync(clid), Scope::Local, false, || {
                let can_fail = self.setup.options.faults.checkpoint;
                if self.shared.effect_fails(self.choices, can_fail) {
                    self.local.checkpoint = u64::MAX;
                }
                Effect::Done(self.local.checkpoint == clid)
            })
    }

    fn commit(&mut self, clid: u64) -> CuResult<()> {
        let scope = self.setup.scope(true);
        let reply = self.replay.call(Call::Commit(clid), scope, Err(Fault), || {
            let setup = self.setup;
            let shared = &mut self.shared;
            let expected = shared.next_commit;
            let outcome = shared.lanes.completion_outcome(clid);
            let problem = if clid != expected {
                Some(format!("CopperList {expected} is next to commit"))
            } else if !setup.is_complete(shared, clid) {
                Some(format!("CopperList {clid} has unfinished steps"))
            } else if shared.oldest_gap.is_some_and(|gap| gap <= clid) {
                Some(match shared.oldest_failure {
                    Some(failed) if failed <= clid => {
                        format!("CopperList {clid} commits after CopperList {failed} failed")
                    }
                    _ => format!("A stage of CopperList {clid} did not run"),
                })
            } else if outcome.is_none() {
                Some(format!("The lane slot of CopperList {clid} was reused"))
            } else {
                None
            };
            if let Some(problem) = problem {
                return violated(&mut self.finding, ViolationKind::CommitSafety, problem);
            }
            let aborted = outcome == Some(ProcessStepOutcome::AbortCopperList);
            if aborted != shared.aborts_asked[setup.lane_slot(clid)] {
                let problem = if aborted {
                    format!("CopperList {clid} commits as aborted, but no stage aborted it")
                } else {
                    format!("CopperList {clid} commits as if no stage had aborted it")
                };
                return violated(&mut self.finding, ViolationKind::AbortHandling, problem);
            }
            shared.next_commit += 1;
            let slot = setup.storage_slot(clid);
            if setup.tables.async_output {
                shared.output_queue.push_back(slot);
            } else {
                shared.free_slots[slot] = true;
            }
            Effect::Done(
                if shared.effect_fails(self.choices, setup.options.faults.effect) {
                    Err(Fault)
                } else {
                    Ok(true)
                },
            )
        });
        effect_result(reply).map(|_| ())
    }

    fn release_commit(&mut self, next_clid: u64) {
        self.replay
            .call(Call::ReleaseCommit(next_clid), Scope::Local, (), || {
                self.local.checkpoint = next_clid;
                Effect::Done(())
            });
    }

    fn stop_requested(&mut self) -> StopRequest {
        self.replay
            .call(Call::StopRequested, Scope::Local, StopRequest::None, || {
                let launched = self.shared.lanes.next_admission() - self.setup.first_clid();
                // The last option goes when the run has to end.
                let options = [
                    StopRequest::Requested,
                    StopRequest::Shutdown,
                    StopRequest::None,
                ];
                let count = options.len() - usize::from(launched >= self.setup.copperlists);
                Effect::Done(options[self.choices.choose(count)])
            })
    }

    fn stop_admitting(&mut self) {
        self.replay
            .call(Call::StopAdmitting, Scope::Shared, (), || {
                self.shared.lanes.stop_admitting();
                self.shared.admission_closed = true;
                Effect::Done(())
            });
    }

    fn deadline_remaining(&mut self) -> Option<CuDuration> {
        let ahead = self
            .replay
            .call(Call::DeadlineAhead, Scope::Local, true, || {
                Effect::Done(!self.local.read_deadline(self.choices))
            });
        ahead.then(|| CuDuration::from(1u64))
    }

    fn try_launch(&mut self, clid: u64) -> CuResult<bool> {
        let reply = self
            .replay
            .call(Call::TryLaunch(clid), Scope::Shared, Err(Fault), || {
                let setup = self.setup;
                let shared = &mut self.shared;
                if shared.effect_fails(self.choices, setup.options.faults.effect) {
                    return Effect::Done(Err(Fault));
                }
                let horizon = setup.tables.reservation_horizon as u64;
                let reserved =
                    (clid..=clid + horizon).all(|clid| shared.free_slots[setup.storage_slot(clid)]);
                if !reserved {
                    self.reached.storage_refusal = true;
                    return Effect::Done(Ok(false));
                }
                let in_flight = clid.saturating_sub(shared.next_commit);
                let problem = if clid != shared.lanes.next_admission() {
                    Some(format!("Launch of CopperList {clid} is out of order"))
                } else if in_flight >= setup.tables.max_in_flight as u64 {
                    Some(format!(
                        "Launch of CopperList {clid} with {in_flight} in flight"
                    ))
                } else if clid - setup.first_clid() >= setup.copperlists {
                    Some(format!(
                        "Launch of CopperList {clid} after the stop request"
                    ))
                } else if shared.admission_closed {
                    Some(format!(
                        "Launch of CopperList {clid} after the dispatcher stopped admission"
                    ))
                } else if self.local.failure_seen {
                    Some(format!(
                        "Launch of CopperList {clid} after the dispatcher saw a failure"
                    ))
                } else if self.local.deadline == Deadline::Ahead {
                    Some(format!(
                        "Launch of CopperList {clid} before the rate deadline"
                    ))
                } else {
                    None
                };
                if let Some(problem) = problem {
                    return violated(&mut self.finding, ViolationKind::LaunchSafety, problem);
                }
                shared.free_slots[setup.storage_slot(clid)] = false;
                shared.lanes.admit(clid);
                shared.aborts_asked[setup.lane_slot(clid)] = false;
                let launched = clid - setup.first_clid();
                self.reached.storage_slot_reuse |= launched >= setup.tables.storage_slots as u64;
                self.reached.lane_slot_reuse |= launched >= setup.tables.max_in_flight as u64;
                Effect::Done(Ok(true))
            });
        effect_result(reply)
    }

    fn record_tick(&mut self, clid: u64, _overran: bool) {
        self.replay
            .call(Call::RecordTick(clid), Scope::Local, (), || {
                if self.local.deadline != Deadline::Unlimited {
                    self.local.deadline = Deadline::Ahead;
                }
                Effect::Done(())
            });
    }

    fn has_pending_storage(&mut self) -> bool {
        self.replay
            .call(Call::HasPendingStorage, Scope::Local, false, || {
                Effect::Done(
                    !self.shared.output_queue.is_empty() || !self.shared.output_done.is_empty(),
                )
            })
    }

    fn wait_reclaim_storage(&mut self) -> CuResult<()> {
        let reply = self
            .replay
            .call(Call::WaitReclaimStorage, Scope::Shared, Err(Fault), || {
                // Synchronous output refuses to wait.
                if !self.setup.tables.async_output {
                    return Effect::Done(Err(Fault));
                }
                if self.shared.recycle_output() {
                    return Effect::Done(Ok(true));
                }
                if self
                    .shared
                    .effect_fails(self.choices, self.setup.options.faults.effect)
                {
                    return Effect::Done(Err(Fault));
                }
                Effect::Blocked
            });
        effect_result(reply).map(|_| ())
    }

    fn discard_output_slot_wait(&mut self) {
        self.replay
            .call(Call::DiscardOutputSlotWait, Scope::Local, (), || {
                Effect::Done(())
            });
    }

    fn wait_for_progress(&mut self, observed: u64, wait: WaitFor) {
        let (call, park) = match wait {
            WaitFor::Progress => (Call::WaitForProgress(observed), DispatcherPark::Untimed),
            WaitFor::Deadline(_) => (
                Call::WaitForProgressUntilDeadline(observed),
                DispatcherPark::Timed,
            ),
        };
        let overtaken = self.local.parked == DispatcherPark::No
            && self.shared.lanes.progress_generation() != observed;
        let scope = self.setup.scope(overtaken);
        self.replay.call(call, scope, (), || {
            let local = &mut self.local;
            if local.parked == DispatcherPark::No {
                return match self.shared.lanes.wait_for_progress(observed) {
                    Wait::Ready(()) => Effect::Done(()),
                    Wait::Park => {
                        local.parked = park;
                        Effect::Parked
                    }
                };
            }
            if !self.shared.lanes.unpark_dispatcher_thread() {
                if local.parked == DispatcherPark::Untimed {
                    return Effect::Blocked;
                }
                // The timeout, or a wake without a reason.
                if self.choices.choose(2) == 0 {
                    local.deadline = Deadline::Passed;
                }
            }
            local.parked = DispatcherPark::No;
            Effect::Done(())
        });
    }

    fn deadline_ready(&mut self) -> bool {
        self.replay
            .call(Call::DeadlineReady, Scope::Local, false, || {
                Effect::Done(
                    self.local.deadline != Deadline::Unlimited
                        && self.local.read_deadline(self.choices),
                )
            })
    }
}

impl DispatcherLocal {
    /// Whether nothing holds the launch back at the time of this read.
    fn read_deadline(&mut self, choices: &mut Choices) -> bool {
        if self.deadline == Deadline::Ahead && choices.choose(2) == 1 {
            self.deadline = Deadline::Passed;
        }
        self.deadline != Deadline::Ahead
    }
}

fn diverged() -> CuError {
    CuError::from("The schedule logic made other calls when it was run again")
}

pub(super) fn dispatcher_step<L: ScheduleLogic>(
    setup: &Setup<'_>,
    state: &Dispatcher,
    shared: &Shared,
    choices: &mut Choices,
    traced: bool,
) -> CuResult<Transition<Dispatcher>> {
    let line = |text: &str| -> Vec<String> {
        if traced {
            vec![text.into()]
        } else {
            Vec::new()
        }
    };
    match state {
        Dispatcher::Pass {
            core,
            answers,
            local,
        } => dispatcher_pass::<L>(setup, core, answers, local, shared, choices, traced),
        Dispatcher::Leaving { error } => {
            let mut shared = shared.clone();
            shared.lanes.request_shutdown();
            shared.admission_closed = true;
            Ok(Transition::to(
                Dispatcher::Joining { error: *error },
                shared,
                line("request_shutdown()"),
            ))
        }
        Dispatcher::Joining { error } => {
            if shared.exited_workers < setup.tables.steps.len() || !shared.output_queue.is_empty() {
                return Ok(Transition::blocked(Call::JoinWorkers));
            }
            let mut shared = shared.clone();
            let failure = shared.lanes.take_failure();
            let launched = shared.lanes.next_admission() != setup.first_clid();
            let worker_faulted = shared.stage_faulted || shared.startup_faulted;
            let has_to_report = shared.stage_faulted
                || shared.dispatcher_faulted
                || (shared.startup_faulted
                    && (launched || setup.options.require_idle_startup_error));
            let made_up =
                (*error && !shared.dispatcher_faulted) || (failure.is_some() && !worker_faulted);
            let detail = if made_up {
                Some("The run ends with an error, but nothing failed".into())
            } else if !*error && failure.is_none() && has_to_report {
                Some("The run ends without an error after a failure".into())
            } else if failure.is_some() && failure != shared.oldest_failure {
                Some(format!(
                    "The run keeps the error of CopperList {failure:?}, but the lowest failed one \
                     is {:?}",
                    shared.oldest_failure
                ))
            } else {
                None
            };
            if let Some(detail) = detail {
                return Ok(Transition {
                    finding: Some(Finding {
                        kind: ViolationKind::RunResult,
                        detail,
                    }),
                    log: line("joined the workers"),
                    ..Transition::none()
                });
            }
            let result = match failure {
                _ if *error => "joined the workers, the run ends with the dispatcher's error",
                Some(_) => "joined the workers, the run ends with a worker's error",
                None => "joined the workers, the run ends",
            };
            Ok(Transition::to(Dispatcher::Exited, shared, line(result)))
        }
        Dispatcher::Exited => Ok(Transition::none()),
    }
}

fn dispatcher_pass<L: ScheduleLogic>(
    setup: &Setup<'_>,
    core: &DispatchCore,
    answers: &[Answer],
    local: &DispatcherLocal,
    shared: &Shared,
    choices: &mut Choices,
    traced: bool,
) -> CuResult<Transition<Dispatcher>> {
    let mut env = DispatchModel {
        setup,
        replay: Replay::new(answers, false, traced),
        choices,
        shared: shared.clone(),
        local: local.clone(),
        finding: None,
        generation_reads: 0,
        reached: Reached::default(),
    };
    let mut next_core = core.clone();
    let result = L::pass(&mut next_core, &mut env);
    let DispatchModel {
        replay,
        shared,
        local,
        mut finding,
        generation_reads,
        mut reached,
        ..
    } = env;
    if replay.diverged() {
        return Err(diverged());
    }
    if generation_reads > 1 && !setup.options.full_search {
        return Err(CuError::from(
            "A pass reads the progress generation more than once. That needs full_search",
        ));
    }
    let suspension = replay.suspension();
    let pending = replay.pending();
    let (answers, mut log) = replay.into_parts();
    let next = match suspension {
        Some(Suspension::Blocked | Suspension::Violated) => None,
        Some(Suspension::Yielded | Suspension::Parked) => Some(Dispatcher::Pass {
            core: core.clone(),
            answers,
            local,
        }),
        None => {
            if traced {
                log.push(format!(
                    "pass ends: {}",
                    match &result {
                        Ok(DispatchPass::Continue) => "Continue",
                        Ok(DispatchPass::Exit) => "Exit",
                        Err(_) => "error",
                    }
                ));
            }
            match result {
                Ok(DispatchPass::Continue) => {
                    reached.window_limit = !next_core.stop_launching()
                        && next_core.in_flight() == setup.tables.max_in_flight
                        && next_launch_clid(&next_core) == next_launch_clid(core);
                    Some(Dispatcher::Pass {
                        core: next_core,
                        answers: Vec::new(),
                        local,
                    })
                }
                Ok(DispatchPass::Exit) => {
                    // An older CopperList can still commit unless the checkpoint is lost.
                    let launched = shared.lanes.next_admission();
                    let end = shared
                        .oldest_failure
                        .map_or(launched, |failed| failed.min(launched));
                    if shared.next_commit < end && local.checkpoint != u64::MAX {
                        finding = Some(Finding {
                            kind: ViolationKind::CommitSafety,
                            detail: format!(
                                "The dispatcher leaves without committing CopperList {}",
                                shared.next_commit
                            ),
                        });
                        None
                    } else {
                        Some(Dispatcher::Leaving {
                            error: local.checkpoint == u64::MAX,
                        })
                    }
                }
                Err(_) => Some(Dispatcher::Leaving { error: true }),
            }
        }
    };
    Ok(Transition {
        next: next.map(|next| (next, shared)),
        finding,
        pending,
        log,
        reached,
    })
}

fn next_launch_clid(core: &DispatchCore) -> u64 {
    core.next_commit_clid() + core.in_flight() as u64
}

/// Code outside the runtime parks on the dispatcher's thread and consumes its token. A
/// pass calls such code between its checks and its wait. A parked dispatcher runs none.
pub(super) fn outside_step(
    dispatcher: &Dispatcher,
    shared: &Shared,
    traced: bool,
) -> Transition<()> {
    let in_loop = matches!(
        dispatcher,
        Dispatcher::Pass { local, .. } if local.parked == DispatcherPark::No
    );
    if !in_loop || !shared.lanes.has_dispatcher_token() {
        return Transition::none();
    }
    let mut shared = shared.clone();
    shared.lanes.unpark_dispatcher_thread();
    let log = traced.then(|| "consumes the dispatcher's park token".into());
    Transition::to((), shared, log.into_iter().collect())
}

struct WorkerState<'a> {
    replay: Replay,
    choices: &'a mut Choices,
    shared: Shared,
    parked: bool,
    failed: Option<u64>,
    finding: Option<Finding>,
    /// No call of this transition had an effect.
    pure: bool,
    /// The CopperList that the step was told is not aborted.
    not_aborted: Option<u64>,
    /// After its last wait the step was told that its CopperList is before the failure
    /// point.
    before_failure: bool,
    /// The stage of the step ended without an error, or an abort made the step skip it.
    covered: bool,
}

/// `LaneExecutor` as one worker sees it. Every call touches shared state.
struct WorkerModel<'a> {
    setup: &'a Setup<'a>,
    worker: usize,
    cycle: u64,
    step: usize,
    state: RefCell<WorkerState<'a>>,
}

impl WorkerModel<'_> {
    /// The CopperList of the step.
    fn clid(&self) -> u64 {
        self.setup.clid_of(self.worker, self.step, self.cycle)
    }

    /// A call with an effect on other threads.
    fn call<R: Reply>(&self, call: Call, poison: R, act: impl FnOnce(&mut Shared) -> R) -> R {
        let state = &mut *self.state.borrow_mut();
        let shared = &mut state.shared;
        let pure = &mut state.pure;
        state.replay.call(call, Scope::Shared, poison, || {
            *pure = false;
            Effect::Done(act(shared))
        })
    }

    /// A thread that is woken checks its condition in the same transition. Another
    /// thread that runs in between could only leave a token behind, which makes the
    /// worker check once more.
    ///
    /// `settled` tells whether the call returns at once and always would from now on.
    fn wait<R: Reply>(
        &self,
        call: Call,
        poison: R,
        settled: impl FnOnce(&LaneModel) -> bool,
        wait: impl FnOnce(&LaneModel) -> Wait<R>,
    ) -> R {
        let state = &mut *self.state.borrow_mut();
        state.before_failure = false;
        let lanes = &mut state.shared.lanes;
        let parked = &mut state.parked;
        let pure = &mut state.pure;
        let scope = self.setup.scope(!*parked && settled(lanes));
        state.replay.call(call, scope, poison, || {
            *pure = false;
            if *parked && !lanes.unpark_worker_thread(self.worker) {
                return Effect::Blocked;
            }
            match wait(lanes) {
                Wait::Ready(reply) => {
                    *parked = false;
                    lanes.set_parked(self.worker, false);
                    Effect::Done(reply)
                }
                Wait::Park => {
                    *parked = true;
                    lanes.set_parked(self.worker, true);
                    Effect::Parked
                }
            }
        })
    }

    fn run_stage(&self, clid: u64, culist: *mut u8) -> ProcessStepResult {
        let setup = self.setup;
        let state = &mut *self.state.borrow_mut();
        let shared = &mut state.shared;
        let choices = &mut *state.choices;
        let finding = &mut state.finding;
        let stage = setup.stage_label(self.worker, self.step);
        let call = Call::Stage {
            stage: Rc::clone(&stage),
            clid,
        };
        let scope = setup.scope(state.pure);
        let outcome = state.replay.call(call, scope, StageOutcome::Continue, || {
            if culist.addr() as u64 != clid {
                return violated(
                    finding,
                    ViolationKind::CausalOrder,
                    format!("Stage {stage} got the storage of another CopperList"),
                );
            }
            if state.not_aborted != Some(clid) {
                return violated(
                    finding,
                    ViolationKind::AbortHandling,
                    format!(
                        "Stage {stage} runs without an answer that CopperList {clid} is not aborted"
                    ),
                );
            }
            if !state.before_failure {
                return violated(
                    finding,
                    ViolationKind::FailureHandling,
                    format!(
                        "Stage {stage} runs without an answer after its waits that CopperList \
                         {clid} is before the failure point"
                    ),
                );
            }
            let missing = setup.tables.precedences[self.worker][self.step]
                .iter()
                .find(|precedence| {
                    self.cycle >= precedence.lag
                        && !setup.step_done(
                            shared,
                            precedence.worker,
                            self.cycle - precedence.lag,
                            precedence.position,
                        )
                });
            if let Some(missing) = missing {
                return violated(
                    finding,
                    ViolationKind::CausalOrder,
                    format!(
                        "Stage {stage} runs on CopperList {clid} before step {} of \
                                 worker '{}' is done in cycle {}",
                        missing.position,
                        setup.tables.worker_ids[missing.worker],
                        self.cycle - missing.lag,
                    ),
                );
            }
            let mut options = [StageOutcome::Continue; 3];
            let mut count = 1;
            if setup.options.faults.stage && shared.failures_left > 0 {
                options[count] = StageOutcome::Error;
                count += 1;
            }
            if shared.aborts_left > 0 {
                options[count] = StageOutcome::AbortCopperList;
                count += 1;
            }
            let outcome = options[choices.choose(count)];
            match outcome {
                StageOutcome::Continue => {}
                StageOutcome::AbortCopperList => {
                    shared.aborts_left -= 1;
                    shared.aborts_asked[setup.lane_slot(clid)] = true;
                }
                StageOutcome::Error => {
                    shared.failures_left -= 1;
                    shared.stage_faulted = true;
                }
            }
            Effect::Done(outcome)
        });
        // A replayed step gets the recorded outcome, so this holds in later transitions.
        state.covered = outcome != StageOutcome::Error;
        match outcome {
            StageOutcome::Continue => Ok(ProcessStepOutcome::Continue),
            StageOutcome::AbortCopperList => Ok(ProcessStepOutcome::AbortCopperList),
            StageOutcome::Error => Err(CuError::from("injected stage failure")),
        }
    }
}

impl WorkerLanes for WorkerModel<'_> {
    fn wait_admitted(&self, clid: u64) -> Option<*mut u8> {
        // Until this step is done, no other CopperList can take the lane slot.
        let own = clid == self.clid();
        self.wait(
            Call::WaitAdmitted(clid),
            None,
            |lanes| own && lanes.next_admission() > clid,
            |lanes| lanes.wait_admitted(clid),
        )
        .map(|culist| core::ptr::without_provenance_mut(culist as usize))
    }

    fn wait_progress(&self, worker: usize, target: u64) -> bool {
        self.wait(
            Call::WaitProgress { worker, target },
            false,
            |lanes| lanes.worker_reached(worker, target),
            |lanes| lanes.wait_progress(worker, target),
        )
    }

    /// Reduced to whether something of the step's cycle was launched.
    fn next_admission(&self) -> u64 {
        let cycle_clid = self.clid()
            - self
                .setup
                .worker_step(self.worker, self.step)
                .copperlist_offset;
        let state = &mut *self.state.borrow_mut();
        let shared = &state.shared;
        let launched = shared.lanes.next_admission() > cycle_clid;
        let scope = self.setup.scope(launched || shared.admission_closed);
        let call = Call::AdmittedPast(cycle_clid);
        let launched = state
            .replay
            .call(call, scope, false, || Effect::Done(launched));
        cycle_clid + u64::from(launched)
    }

    /// Reduced to whether the step's CopperList is before the failure point.
    fn failure_point(&self) -> u64 {
        let clid = self.clid();
        let state = &mut *self.state.borrow_mut();
        let before = clid < state.shared.lanes.failure_point();
        let scope = self.setup.scope(!before);
        let call = Call::FailurePointPast(clid);
        state.before_failure = state
            .replay
            .call(call, scope, false, || Effect::Done(before));
        if state.before_failure { u64::MAX } else { 0 }
    }

    fn is_aborted(&self, clid: u64) -> bool {
        let state = &mut *self.state.borrow_mut();
        let aborted = state.shared.lanes.is_aborted(clid);
        let never_aborts = self.setup.options.aborts == 0;
        let scope = self.setup.scope(never_aborts && !aborted);
        let call = Call::IsAborted(clid);
        let answer = state
            .replay
            .call(call, scope, true, || Effect::Done(aborted));
        // A replayed step gets the recorded answer, so this holds in later transitions.
        state.covered = answer;
        if !answer {
            state.not_aborted = Some(clid);
        }
        answer
    }

    fn abort(&self, clid: u64) {
        self.call(Call::Abort(clid), (), |shared| shared.lanes.abort(clid));
    }

    fn publish_error(&self, clid: u64, _error: CuError) {
        self.call(Call::PublishError(clid), (), |shared| {
            shared.lanes.publish_error(clid);
            shared.report_failure(clid);
        });
        self.state.borrow_mut().failed = Some(clid);
    }

    fn publish_progress(
        &self,
        worker: usize,
        progress: u64,
        dependent_workers: &[usize],
        terminal: bool,
    ) {
        let state = &mut *self.state.borrow_mut();
        let call = Call::PublishProgress { worker, progress };
        state.replay.call(call, Scope::Shared, (), || {
            state.pure = false;
            let lanes = &mut state.shared.lanes;
            if lanes.worker_reached(worker, progress) {
                return violated(
                    &mut state.finding,
                    ViolationKind::CausalOrder,
                    format!("Progress {progress} of worker {worker} is not above the last one"),
                );
            }
            lanes.publish_progress(worker, progress, dependent_workers, terminal);
            Effect::Done(())
        });
    }
}

/// A worker's place in its schedule.
struct Position<'a> {
    cycle: u64,
    step: usize,
    answers: &'a [Answer],
    parked: bool,
}

const RUN_START: Position<'static> = Position {
    cycle: 0,
    step: 0,
    answers: &[],
    parked: false,
};

/// Runs a step of `worker` up to its next scheduling point. `acted` tells that the
/// transition already ran one.
fn run_from<L: ScheduleLogic>(
    setup: &Setup<'_>,
    worker: usize,
    position: Position<'_>,
    shared: Shared,
    acted: bool,
    choices: &mut Choices,
    traced: bool,
) -> CuResult<Transition<Worker>> {
    let Position {
        cycle,
        step,
        answers,
        parked,
    } = position;
    let env = WorkerModel {
        setup,
        worker,
        cycle,
        step,
        state: RefCell::new(WorkerState {
            replay: Replay::new(answers, acted, traced),
            choices,
            shared,
            parked,
            failed: None,
            finding: None,
            pure: !acted,
            not_aborted: None,
            before_failure: false,
            covered: false,
        }),
    };
    let pass = L::run_step(
        &env,
        setup.worker_step(worker, step),
        setup.first_clid(),
        cycle,
        |clid, culist| env.run_stage(clid, culist),
    );
    let WorkerState {
        replay,
        mut shared,
        parked,
        failed,
        finding,
        covered,
        ..
    } = env.state.into_inner();
    if replay.diverged() {
        return Err(diverged());
    }
    let suspension = replay.suspension();
    let pending = replay.pending();
    let (answers, mut log) = replay.into_parts();
    let next = match suspension {
        Some(Suspension::Blocked | Suspension::Violated) => None,
        Some(Suspension::Yielded | Suspension::Parked) => Some(Worker::Running {
            cycle,
            step,
            answers,
            parked,
        }),
        None => Some(match pass {
            WorkerPass::Continue => {
                shared.finish_step(worker, setup.clid_of(worker, step, cycle), covered);
                let wraps = step + 1 == setup.tables.steps[worker].len();
                Worker::Running {
                    cycle: cycle + u64::from(wraps),
                    step: if wraps { 0 } else { step + 1 },
                    answers: Vec::new(),
                    parked: false,
                }
            }
            WorkerPass::Exit => {
                shared.exited_workers += 1;
                if traced {
                    log.push("exits".into());
                }
                Worker::Exited { failed }
            }
        }),
    };
    Ok(Transition {
        next: next.map(|next| (next, shared)),
        finding,
        pending,
        log,
        reached: Reached::default(),
    })
}

/// Lets a worker that just reached the start of a step also run the calls there that
/// are not a scheduling point.
fn enter_step<L: ScheduleLogic>(
    setup: &Setup<'_>,
    worker: usize,
    transition: Transition<Worker>,
    choices: &mut Choices,
    traced: bool,
) -> CuResult<Transition<Worker>> {
    let Transition {
        next:
            Some((
                Worker::Running {
                    cycle,
                    step,
                    ref answers,
                    parked: false,
                },
                ref shared,
            )),
        ..
    } = transition
    else {
        return Ok(transition);
    };
    if setup.options.full_search || !answers.is_empty() {
        return Ok(transition);
    }
    let position = Position {
        cycle,
        step,
        ..RUN_START
    };
    let shared = shared.clone();
    let mut entered = run_from::<L>(setup, worker, position, shared, true, choices, traced)?;
    let mut log = transition.log;
    log.append(&mut entered.log);
    Ok(Transition { log, ..entered })
}

pub(super) fn worker_step<L: ScheduleLogic>(
    setup: &Setup<'_>,
    worker: usize,
    state: &Worker,
    shared: &Shared,
    choices: &mut Choices,
    traced: bool,
) -> CuResult<Transition<Worker>> {
    let first_clid = setup.first_clid();
    match state {
        Worker::Starting => {
            let mut shared = shared.clone();
            shared.lanes.register_worker(worker);
            let misplaced = setup.options.faults.placement
                && shared.failures_left > 0
                && choices.choose(2) == 1;
            if misplaced {
                shared.failures_left -= 1;
                shared.startup_faulted = true;
            }
            let log = traced.then(|| {
                let suffix = if misplaced { ", placement fails" } else { "" };
                format!("register_worker({worker}){suffix}")
            });
            let next = if misplaced {
                Worker::Misplaced
            } else {
                Worker::Running {
                    cycle: 0,
                    step: 0,
                    answers: Vec::new(),
                    parked: false,
                }
            };
            let started = Transition::to(next, shared, log.into_iter().collect());
            enter_step::<L>(setup, worker, started, choices, traced)
        }
        Worker::Misplaced => {
            let mut shared = shared.clone();
            shared.lanes.publish_error(first_clid);
            shared.report_failure(first_clid);
            shared.exited_workers += 1;
            let log = traced.then(|| format!("{}, exits", Call::PublishError(first_clid)));
            Ok(Transition::to(
                Worker::Exited {
                    failed: Some(first_clid),
                },
                shared,
                log.into_iter().collect(),
            ))
        }
        Worker::Running {
            cycle,
            step,
            answers,
            parked,
        } => {
            let position = Position {
                cycle: *cycle,
                step: *step,
                answers,
                parked: *parked,
            };
            let shared = shared.clone();
            let transition =
                run_from::<L>(setup, worker, position, shared, false, choices, traced)?;
            enter_step::<L>(setup, worker, transition, choices, traced)
        }
        Worker::Exited { .. } => Ok(Transition::none()),
    }
}

/// The output worker finishes its oldest CopperList. It outlives the run.
pub(super) fn output_step(shared: &Shared, traced: bool) -> Transition<()> {
    let mut shared = shared.clone();
    let Some(slot) = shared.output_queue.pop_front() else {
        return Transition::none();
    };
    shared.output_done.push_back(slot);
    let log = traced.then(|| format!("returns storage slot {slot}"));
    Transition::to((), shared, log.into_iter().collect())
}

/// Where a thread is, for a report. `pending` is the call it is blocked in.
pub(super) fn describe_dispatcher(state: &Dispatcher, pending: Option<Call>) -> String {
    match state {
        Dispatcher::Pass { core, local, .. } => {
            let waiting = if core.in_flight() > 0 {
                format!("waiting for CopperList {}", core.next_commit_clid())
            } else {
                "nothing in flight".into()
            };
            match (local.parked, pending) {
                (DispatcherPark::Untimed, Some(_)) => {
                    format!("parked without timeout, {waiting}")
                }
                (_, Some(call)) => format!("blocked in {call}, {waiting}"),
                (_, None) => format!("running, {waiting}"),
            }
        }
        Dispatcher::Leaving { .. } => "left its loop".into(),
        Dispatcher::Joining { .. } => "left its loop, joining the workers".into(),
        Dispatcher::Exited => "exited".into(),
    }
}

pub(super) fn describe_worker(
    setup: &Setup<'_>,
    worker: usize,
    state: &Worker,
    pending: Option<Call>,
) -> String {
    match state {
        Worker::Starting => "not started".into(),
        Worker::Misplaced => "could not apply its placement".into(),
        Worker::Running { cycle, step, .. } => {
            let clid = setup.clid_of(worker, *step, *cycle);
            let place = format!(
                "stage {} of CopperList {clid}",
                setup.stage_label(worker, *step)
            );
            match pending {
                Some(call) => format!("parked in {call} before {place}"),
                None => format!("running {place}"),
            }
        }
        Worker::Exited { failed: Some(clid) } => {
            format!("exited after error on CopperList {clid}")
        }
        Worker::Exited { failed: None } => "exited".into(),
    }
}
