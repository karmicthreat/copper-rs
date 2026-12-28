//! Exhaustive check of one schedule in the parallel runtime.
//!
//! [`check_schedule`] explores the orders in which the dispatcher and the workers of a
//! [`DistributedSchedule`] can run, within the bounds of [`CheckOptions`]. It runs the
//! shipped [`DispatchCore::pass`] and [`run_worker_step`] on a model of
//! [`LaneExecutor`](super::LaneExecutor). It is for tests and tools: it allocates and
//! can take seconds.
//!
//! # Application tests
//!
//! [`assert_app_preset`] checks the schedule that is compiled into an application: the
//! constant that its workers and its dispatcher read. Named missions have a type each, such
//! as `takeoff::App`. An application has two tests, one for every test run and one to start
//! by hand:
//!
//! ```ignore
//! use cu29::parallel_rt::check::{Preset, assert_app_preset};
//!
//! #[test]
//! fn schedule_passes_the_quick_check() {
//!     println!("{}", assert_app_preset::<App>(Preset::Quick));
//! }
//!
//! /// Run it with `cargo test --release -- --ignored --nocapture --test-threads=1 extensive`.
//! #[test]
//! #[ignore = "extensive search: takes minutes and up to 6 GB"]
//! fn schedule_passes_the_extensive_check() {
//!     println!("{}", assert_app_preset::<App>(Preset::Extensive));
//! }
//! ```
//!
//! Storage, asynchronous output and whether there is a rate target come from the build. A
//! configuration that is given at startup can add or remove the rate target:
//! [`RateLimit::Both`] covers that.
//!
//! # Presets
//!
//! A [`Preset`] is the normal entry point. The size of a search multiplies with every
//! option and grows about sevenfold per worker, so a preset is a list of searches that are
//! each large in one direction only. What needs two directions at once, such as a second
//! failure or a failure next to an abort in [`Preset::Quick`], is not covered.
//!
//! - [`Preset::Quick`] searches runs with one failure and runs with one abort. It fails when
//!   a search exceeds its budget of 5 million states, which a debug build reaches after
//!   about 25 seconds. Schedules of up to three workers take about 12 seconds in a debug
//!   build. One of four workers can take 35 seconds, or a few seconds with optimization,
//!   and larger ones may not fit.
//! - [`Preset::Extensive`] adds a failure together with an abort, two failures, a window of
//!   three, longer runs and the built window without faults. Every search can use 40
//!   million states and about 6 GB. A search that exceeds this is reported as incomplete
//!   and does not fail the test, so read the report. A search that an exhaustive one covers
//!   is left out.
//!
//! Both presets check the rate mode of the build. A custom search with
//! [`RateLimit::Both`] covers a rate target that the configuration adds or removes at
//! startup.
//!
//! [`assert_app`] with [`CheckOptions`] runs one custom search, for example a narrower one
//! for a schedule that does not fit the quick preset:
//!
//! ```ignore
//! let options = CheckOptions {
//!     failures: 1,
//!     aborts: 0,
//!     outside_parks: false,
//!     ..CheckOptions::default()
//! };
//! assert_app::<App>(&options);
//! ```
//!
//! # Window
//!
//! The dispatcher keeps at most `max_in_flight` CopperLists in flight, the window. A run
//! that launches no more than that never meets the limit and reuses no slot, so it says
//! little about either. By default [`Window::Automatic`] therefore checks a smaller window
//! when [`CheckOptions::copperlists`] does not exceed the built one.
//!
//! The dispatcher and the workers compare the number of CopperLists in flight with the
//! window and index the lane ring by it, and nothing else depends on it. The storage keeps
//! what tells the cases apart: `window + reservation_horizon` slots, and one more when the
//! build has any to spare. Without a spare slot a full window is also full storage, and the
//! refused launch hides a dispatcher that ignores the window. A scaled check covers the
//! same comparisons and the same reuse of slots as the built size, but it is not a proof
//! for the built size. For that, use [`Window::AsBuilt`] and more CopperLists. A window of
//! two also leaves out what takes three CopperLists in flight, such as a launch while the
//! dispatcher commits the ones older than a failed one: [`Window::Scaled`] covers that at
//! the price of more states.
//!
//! [`CheckReport::reached`] tells what the search came across. [`assert_app`] fails when no
//! launch was held back by the window: see [`CheckOptions::require_window_limit`].
//!
//! # Coverage
//!
//! The scheduling points are the calls of [`DispatchEnv`] and [`WorkerLanes`] that touch
//! state of another thread. One call is one atomic transition, except that a wait
//! first checks its condition and then parks. A worker that is woken checks again in the
//! same transition. Orders within a call are not covered, nor are weak memory effects.
//! Of the orders that differ only as described under [Reduction](#reduction), one is
//! explored.
//!
//! A stage can fail or abort its CopperList, a worker can fail to start, an effect of
//! the dispatcher can fail, output can return a slot at any time, a rate deadline can
//! pass at any time, and the stop request can arrive between any two cycles. A timed
//! wait can end early. An untimed park ends only when the thread is unparked.
//!
//! `thread::park` returns at once when an unpark came before it, and consumes that token.
//! The dispatcher calls code that can park: the stop callback of the caller, the monitor,
//! logging. When such code consumes the token of a worker's wake-up, only the progress
//! generation keeps the dispatcher from sleeping through it. With
//! [`CheckOptions::outside_parks`] the token can go at any time while the dispatcher is in
//! its loop and not parked. That is more than the calls above can do. It cannot go between
//! the generation check of the wait and the park, where the dispatcher runs no other code.
//! Workers need no such step. They check their condition right before every park, and what
//! wakes them changes the condition before it unparks. A token that is lost before the
//! check is then not needed.
//!
//! # Properties
//!
//! - No deadlock: when no thread can run, all of them have exited.
//! - The run can end from every state.
//! - CopperLists launch and commit in order, once, when their steps are done and within
//!   `max_in_flight`.
//! - Every stage of a committed CopperList ran without an error, or was skipped because a
//!   stage aborted the CopperList.
//! - After a failure, no CopperList commits from the lowest failed one on, and every older
//!   one commits before the run ends. Failed effects of the dispatcher and a wrong checkpoint
//!   end the run at once. A worker that fails to start counts as a failure of the first
//!   CopperList. One in which it has no step can have committed before that failure.
//! - Nothing launches after the dispatcher stopped admission or saw a failure, or before the
//!   rate deadline.
//! - The run ends with an error when something failed, and only then. Unless the dispatcher
//!   itself failed, it is the error of the lowest failed CopperList.
//! - A stage runs after every declared dependency, on the storage of its CopperList.
//!   The planner checks that the declared dependencies cover the graph; this check does
//!   not.
//! - A stage runs only after its own step asked whether the CopperList is aborted and was
//!   told that it is not. A parallel stage can abort it right after that answer.
//! - A stage runs only after its own step read the failure point after its last wait and found
//!   the CopperList before it. A parallel stage can fail right after that read.
//! - A CopperList commits as aborted when one of its stages aborted it, and only then.
//!
//! # Simplifications
//!
//! - Storage is a set of free slots. Reservations only require the lookahead slots to be
//!   free. An output error fails a storage call; one that is first seen after the loop
//!   is left out.
//! - Task startup and shutdown, a failed thread spawn, monitors, keyframes and logging
//!   are left out.
//! - A panic of a stage or an effect counts as its failure.
//!
//! # Reduction
//!
//! Some calls run in the same transition as the previous call of their thread, so no
//! other thread runs in between. [`CheckOptions::full_search`] turns this off. Take a run
//! in which other threads do run in between. Moving the call before their calls gives
//! a run of the reduced search if no answer and no later state changes:
//!
//! - `wait_admitted` of the step's own CopperList and `wait_progress`, once their
//!   condition holds. It holds forever: `admitted` and the progress of a worker only
//!   grow, and `wait_until` tests the condition before the shutdown. The lane slot keeps
//!   its CopperList until that is committed, which is not before this step is done.
//!   Such a wait changes nothing and takes no park token.
//! - `completion_ready` when it is `true`, and `wait_for_progress` when the generation moved
//!   on. These answers are final too.
//! - `failure_point` of a worker when it is at or below the CopperList of the step. The value
//!   changes with every lower failure and with the shutdown, but it only goes down, and the
//!   step only compares it with its CopperList. The model answers with the outcome of that
//!   comparison, which is final. While the CopperList is before the failure point, and for
//!   the dispatcher, which uses the value itself, the read is a scheduling point.
//! - `next_admission` of a worker when something of the cycle was launched, by the same
//!   argument: it only grows, and the step only compares it with the start of the cycle. When
//!   nothing was launched, the answer is final once the dispatcher stopped admission or left
//!   its loop, because a launch after that breaks a property.
//! - `is_aborted` when no stage can abort. It is always `false` then.
//! - `commit`. What it changes belongs to the dispatcher, apart from the slot that it
//!   appends to the output queue. Appending early does not change what output takes first.
//!   Whether a stage of the CopperList failed or was skipped is settled when its steps are
//!   done, and a commit before that is itself a violation.
//! - A stage, when the calls before it in the transition had no effect. No answer that
//!   another thread gets depends on whether the stage ran. The failure and abort budgets
//!   are counters, so the order in which they are used makes no difference.
//!
//! The step of outside code only clears the park token of the dispatcher. No call above
//! reads or changes that token, and none parks the dispatcher, so the step can follow the
//! moved call instead. If the call ends the loop, the step is left out: the dispatcher does
//! not park on its token after the loop.
//!
//! If a property breaks in the original run before the call was made, the call is left
//! out instead of moved, together with the effect-free calls before a stage. The moved
//! call can itself break a property. That is then a violation of a real run. In a
//! deadlock and in a finished run no such call is pending, so the reduced search reaches
//! these states as well. The two invariants used above, growing progress and no commit of
//! an unfinished CopperList, are checked in both searches. The argument needs a
//! [`ScheduleLogic`] that aborts a CopperList only when a stage asks for it.
//!
//! Two parts of the state that no run can tell apart are merged:
//!
//! - A worker that is not parked has no park token. A token that it already has when it
//!   parks makes it check its condition again at once. Leaving out the first check, which
//!   changed nothing, gives the same run without the token.
//! - The progress generation is only whether it moved since the dispatcher read it. The
//!   wait compares it for equality, and a pass reads it once. A pass that reads it twice
//!   needs [`CheckOptions::full_search`].

mod explore;
mod lane_model;
mod model;
mod preset;
mod replay;
mod tables;

pub use preset::LeftOut;
pub use preset::Preset;
pub use preset::PresetReport;
pub use preset::PresetSearch;
pub use preset::SearchReport;
pub use preset::assert_app_preset;
pub use preset::check_app_preset;
pub use preset::check_schedule_preset;

use super::DispatchCore;
use super::DispatchEnv;
use super::DispatchPass;
use super::ParallelApp;
use super::ParallelSchedule;
use super::ProcessStepResult;
use super::WorkerLanes;
use super::WorkerPass;
use super::WorkerStep;
use super::run_worker_step;
use crate::planner::DistributedSchedule;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Display;
use core::fmt::Formatter;
use core::fmt::Result as FmtResult;
use cu29_traits::CuError;
use cu29_traits::CuResult;

/// Whether the run has a rate target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RateLimit {
    Off,
    On,
    /// Checks a run with a rate target and one without.
    Both,
    /// As in the build of the application, or [`Self::Both`] for a schedule that does not
    /// tell.
    Configured,
}

/// What can fail. Every failure counts against [`CheckOptions::failures`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Faults {
    /// A stage returns an error.
    pub stage: bool,
    /// A worker cannot apply its placement.
    pub placement: bool,
    /// A launch, a commit or a storage call of the dispatcher returns an error. Without
    /// asynchronous output, storage calls cannot fail.
    pub effect: bool,
    /// The commit checkpoint is wrong. Generated code cannot cause this: only the
    /// dispatcher writes the checkpoint.
    pub checkpoint: bool,
}

impl Default for Faults {
    fn default() -> Self {
        Self {
            stage: true,
            placement: true,
            effect: true,
            checkpoint: false,
        }
    }
}

/// How many CopperLists can be in flight during a check. See the [module
/// documentation](self#window).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Window {
    /// The built window if the run launches more CopperLists than that. Otherwise two, or
    /// the CopperLists of a cycle if they are more.
    Automatic,
    /// `max_in_flight` of the schedule.
    AsBuilt,
    /// This many: at least the CopperLists of a cycle, at most the built window.
    Scaled(usize),
}

/// Bounds of a check.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckOptions {
    /// Id of the first CopperList of the run.
    pub first_clid: u64,
    /// The run is asked to stop at the latest after this many CopperLists, rounded up to
    /// whole cycles.
    pub copperlists: u64,
    /// How many failures a run can have.
    pub failures: u32,
    pub faults: Faults,
    /// How many stages of a run can abort their CopperList.
    pub aborts: u32,
    pub rate_limit: RateLimit,
    pub window: Window,
    /// Code that the dispatcher calls can park and so consume a wake-up. See the [module
    /// documentation](self#coverage).
    pub outside_parks: bool,
    /// Also report a run that launches nothing and ends without the error of a worker
    /// that failed to start.
    pub require_idle_startup_error: bool,
    /// The search gives up beyond this many states.
    pub max_states: usize,
    /// Explore every order of the calls, without the [reduction](self#reduction).
    pub full_search: bool,
    /// [`assert_app`] fails when the search gives up before it covers every state.
    pub require_complete: bool,
    /// [`assert_app`] fails when no launch was held back by the window.
    pub require_window_limit: bool,
}

impl Default for CheckOptions {
    fn default() -> Self {
        Self {
            first_clid: 0,
            copperlists: 4,
            failures: 2,
            faults: Faults::default(),
            aborts: 1,
            rate_limit: RateLimit::Configured,
            window: Window::Automatic,
            outside_parks: true,
            require_idle_startup_error: false,
            max_states: 5_000_000,
            full_search: false,
            require_complete: true,
            require_window_limit: true,
        }
    }
}

/// The property that a run broke.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViolationKind {
    /// No thread can run and not all of them exited.
    Deadlock,
    /// Threads can run, but no order ends the run.
    ExitUnreachable,
    /// A CopperList was launched out of order, without capacity, before the rate deadline,
    /// or after the stop or a failure.
    LaunchSafety,
    /// A CopperList was committed out of order, unfinished or although it failed, or not at
    /// all.
    CommitSafety,
    /// A stage ran before one it depends on, or on the wrong storage.
    CausalOrder,
    /// A stage ran without asking whether its CopperList is aborted, or the commit does not
    /// show what the stages asked for.
    AbortHandling,
    /// A stage ran without asking, after its waits, whether an older or the same CopperList
    /// failed.
    FailureHandling,
    /// The run lost an error, made one up, or kept the one of the wrong CopperList.
    RunResult,
}

/// A run that breaks a property.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Violation {
    pub kind: ViolationKind,
    pub detail: String,
    /// The calls from the start of the run, one `thread: call -> result` per line. No
    /// run of the search with fewer transitions breaks a property.
    pub trace: Vec<String>,
    /// Name of each thread and where it is.
    pub threads: Vec<(String, String)>,
}

impl Display for Violation {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        writeln!(f, "{:?}: {}", self.kind, self.detail)?;
        for line in &self.trace {
            writeln!(f, "  {line}")?;
        }
        writeln!(f, "Threads:")?;
        for (name, place) in &self.threads {
            writeln!(f, "  {name}: {place}")?;
        }
        Ok(())
    }
}

/// The CopperLists that a schedule has room for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capacity {
    /// The window: how many can be in flight.
    pub max_in_flight: usize,
    pub storage_slots: usize,
}

/// Situations that at least one run of the search came to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reached {
    /// The dispatcher had a CopperList to launch, but the window was full.
    pub window_limit: bool,
    /// A launch found no free storage.
    pub storage_refusal: bool,
    /// A CopperList took the storage slot of an earlier one.
    pub storage_slot_reuse: bool,
    /// A CopperList took the lane slot of an earlier one.
    pub lane_slot_reuse: bool,
}

impl Reached {
    fn merge(&mut self, other: Self) {
        self.window_limit |= other.window_limit;
        self.storage_refusal |= other.storage_refusal;
        self.storage_slot_reuse |= other.storage_slot_reuse;
        self.lane_slot_reuse |= other.lane_slot_reuse;
    }
}

impl Display for Reached {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        let answer = |reached| if reached { "yes" } else { "no" };
        write!(
            f,
            "Launch held back by the window: {}, refused for storage: {}, storage slot reused: \
             {}, lane slot reused: {}",
            answer(self.window_limit),
            answer(self.storage_refusal),
            answer(self.storage_slot_reuse),
            answer(self.lane_slot_reuse)
        )
    }
}

/// Outcome of a check.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckReport {
    /// Every state within the bounds was visited.
    pub complete: bool,
    pub states: usize,
    pub transitions: usize,
    /// The launch bound in whole cycles.
    pub copperlists: u64,
    /// The options of the check. [`RateLimit::Configured`] is resolved.
    pub options: CheckOptions,
    pub async_output: bool,
    /// What the check used. It differs from [`Self::built_capacity`] when the window is
    /// scaled.
    pub capacity: Capacity,
    pub built_capacity: Capacity,
    pub reached: Reached,
    pub violation: Option<Violation>,
}

impl CheckReport {
    /// Whether every run within the bounds has all properties.
    pub fn is_verified(&self) -> bool {
        self.complete && self.violation.is_none()
    }
}

impl Display for CheckReport {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        let Self {
            states,
            transitions,
            copperlists,
            options,
            ..
        } = self;
        if self.complete {
            write!(f, "Exhaustive")?;
        } else if self.violation.is_some() {
            write!(f, "Stopped at a violation")?;
        } else {
            write!(
                f,
                "Incomplete: stopped at the state budget of {} states",
                options.max_states
            )?;
        }
        writeln!(
            f,
            " for runs of up to {copperlists} CopperLists with up to {} failures and {} aborts, \
             at call granularity",
            options.failures, options.aborts
        )?;
        writeln!(
            f,
            "Rate limit: {:?}, asynchronous output: {}, faults: {:?}",
            options.rate_limit, self.async_output, options.faults
        )?;
        let Capacity {
            max_in_flight,
            storage_slots,
        } = self.capacity;
        write!(
            f,
            "Window: {max_in_flight} CopperLists, storage: {storage_slots} slots"
        )?;
        let built = self.built_capacity;
        if self.capacity != built {
            write!(
                f,
                ". Scaled down from {} and {}: not a proof for the built size",
                built.max_in_flight, built.storage_slots
            )?;
        }
        writeln!(f, "\n{}", self.reached)?;
        writeln!(f, "{states} states, {transitions} transitions")?;
        if let Some(violation) = &self.violation {
            write!(f, "{violation}")?;
        }
        Ok(())
    }
}

/// The logic under check. [`Shipped`] is the runtime's own; a test can replace a part.
///
/// Both functions have to be deterministic given the answers of their environment. They
/// have to return after a bounded number of calls once every call answers with an
/// error, `None` or `false`. From then on `is_aborted` answers `true`, `deadline_remaining`
/// answers with some time, and to a worker no CopperList is before the failure point.
///
/// `run_step` may only compare `failure_point` with the CopperList of the step and
/// `next_admission` with the first one of its cycle. The model answers with any value on the
/// same side.
pub trait ScheduleLogic {
    fn pass<E: DispatchEnv>(core: &mut DispatchCore, env: &mut E) -> CuResult<DispatchPass> {
        core.pass(env)
    }

    fn run_step<L, S>(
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
        run_worker_step(lanes, step, first_clid, cycle, run_stage)
    }
}

/// The dispatcher and worker logic that generated applications run.
pub struct Shipped;

impl ScheduleLogic for Shipped {}

/// Checks how the shipped logic runs `schedule`.
///
/// Fails when the parallel runtime does not run such a schedule. A broken property is
/// not an error: see [`CheckReport::violation`].
pub fn check_schedule(
    schedule: &DistributedSchedule,
    options: &CheckOptions,
) -> CuResult<CheckReport> {
    check_schedule_with::<Shipped>(schedule, options)
}

/// Checks how `L` runs `schedule`. See [`check_schedule`].
pub fn check_schedule_with<L: ScheduleLogic>(
    schedule: &DistributedSchedule,
    options: &CheckOptions,
) -> CuResult<CheckReport> {
    let steps = schedule.worker_steps()?;
    let tables = tables::ScheduleTables::from_distributed(schedule, &steps)?;
    explore::explore::<L>(&tables, options)
}

/// Checks how the shipped logic runs a schedule that is compiled into an application.
/// See [`check_schedule`].
pub fn check_compiled_schedule(
    schedule: &ParallelSchedule,
    options: &CheckOptions,
) -> CuResult<CheckReport> {
    explore::explore::<Shipped>(&tables::ScheduleTables::from_compiled(schedule), options)
}

/// Checks the schedule that is compiled into the application `A`. Fails when `A` does not
/// use the parallel runtime. See [`check_schedule`].
pub fn check_app<A: ParallelApp>(options: &CheckOptions) -> CuResult<CheckReport> {
    let schedule = A::PARALLEL_SCHEDULE
        .ok_or_else(|| CuError::from("The application has no parallel schedule"))?;
    check_compiled_schedule(schedule, options)
}

/// Checks the schedule that is compiled into the application `A` and returns the report.
///
/// # Panics
///
/// When a property is broken and when [`check_app`] fails. Unless
/// [`CheckOptions::require_complete`] is off, also when the search is incomplete. Unless
/// [`CheckOptions::require_window_limit`] is off, also when no launch was held back by the
/// window.
pub fn assert_app<A: ParallelApp>(options: &CheckOptions) -> CheckReport {
    let report = match check_app::<A>(options) {
        Ok(report) => report,
        Err(error) => panic!("{error}"),
    };
    assert!(
        report.violation.is_none() && (report.complete || !options.require_complete),
        "{report}"
    );
    assert!(
        report.reached.window_limit || !options.require_window_limit,
        "A launch was never held back by the window of {window} CopperLists. Raise \
         `copperlists` above `max_in_flight`, or scale the window below `copperlists` with \
         `Window::Automatic` or `Window::Scaled`\n{report}",
        window = report.capacity.max_in_flight
    );
    report
}

/// A call at which a thread can stop, or that a trace shows.
#[derive(Clone, Debug)]
enum Call {
    ProgressGeneration,
    TryReclaimStorage,
    CompletionReady(u64),
    FailurePoint,
    CommitInSync(u64),
    Commit(u64),
    ReleaseCommit(u64),
    StopRequested,
    StopAdmitting,
    /// `deadline_remaining`, reduced to whether time is left.
    DeadlineAhead,
    TryLaunch(u64),
    RecordTick(u64),
    HasPendingStorage,
    WaitReclaimStorage,
    DiscardOutputSlotWait,
    WaitForProgress(u64),
    WaitForProgressUntilDeadline(u64),
    DeadlineReady,
    JoinWorkers,

    WaitAdmitted(u64),
    WaitProgress {
        worker: usize,
        target: u64,
    },
    /// `next_admission` of a worker, reduced to whether it is above this CopperList.
    AdmittedPast(u64),
    /// `failure_point` of a worker, reduced to whether it is above this CopperList.
    FailurePointPast(u64),
    IsAborted(u64),
    Stage {
        stage: Rc<str>,
        clid: u64,
    },
    Abort(u64),
    PublishError(u64),
    PublishProgress {
        worker: usize,
        progress: u64,
    },
}

impl Display for Call {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            Self::ProgressGeneration => write!(f, "progress_generation()"),
            Self::TryReclaimStorage => write!(f, "try_reclaim_storage()"),
            Self::FailurePoint => write!(f, "failure_point()"),
            Self::CompletionReady(clid) => write!(f, "completion_ready({clid})"),
            Self::CommitInSync(clid) => write!(f, "commit_in_sync({clid})"),
            Self::Commit(clid) => write!(f, "commit({clid})"),
            Self::ReleaseCommit(clid) => write!(f, "release_commit({clid})"),
            Self::StopRequested => write!(f, "stop_requested()"),
            Self::StopAdmitting => write!(f, "stop_admitting()"),
            Self::DeadlineAhead => write!(f, "deadline_remaining().is_some()"),
            Self::TryLaunch(clid) => write!(f, "try_launch({clid})"),
            Self::RecordTick(clid) => write!(f, "record_tick({clid})"),
            Self::HasPendingStorage => write!(f, "has_pending_storage()"),
            Self::WaitReclaimStorage => write!(f, "wait_reclaim_storage()"),
            Self::DiscardOutputSlotWait => write!(f, "discard_output_slot_wait()"),
            Self::WaitForProgress(observed) => write!(f, "wait_for_progress({observed})"),
            Self::WaitForProgressUntilDeadline(observed) => {
                write!(f, "wait_for_progress({observed}, until the deadline)")
            }
            Self::DeadlineReady => write!(f, "deadline_ready()"),
            Self::JoinWorkers => write!(f, "join"),
            Self::WaitAdmitted(clid) => write!(f, "wait_admitted({clid})"),
            Self::WaitProgress { worker, target } => {
                write!(f, "wait_progress(worker {worker}, {target})")
            }
            Self::AdmittedPast(clid) => write!(f, "next_admission() > {clid}"),
            Self::FailurePointPast(clid) => write!(f, "failure_point() > {clid}"),
            Self::IsAborted(clid) => write!(f, "is_aborted({clid})"),
            Self::Stage { stage, clid } => write!(f, "stage {stage} on CopperList {clid}"),
            Self::Abort(clid) => write!(f, "abort({clid})"),
            Self::PublishError(clid) => write!(f, "publish_error({clid})"),
            Self::PublishProgress { worker, progress } => {
                write!(f, "publish_progress(worker {worker}, {progress})")
            }
        }
    }
}

#[cfg(test)]
mod tests;
