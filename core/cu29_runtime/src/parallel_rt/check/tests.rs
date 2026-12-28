use super::explore::Bounds;
use super::explore::explore;
use super::lane_model::LaneModel;
use super::lane_model::Wait;
use super::preset::check_searches;
use super::tables::ScheduleTables;
use super::*;
use crate::config::CuConfig;
use crate::parallel_rt::LaneExecutor;
use crate::parallel_rt::StopRequest;
use crate::parallel_rt::WaitFor;
use crate::planner::StepPrecedence;
use crate::planner::assemble_runtime_plan_for_mission;
use alloc::format;
use alloc::vec;
use core::cell::Cell;
use core::time::Duration;
use cu29_clock::CuDuration;
use cu29_traits::CuError;
use std::sync::Barrier;
use std::thread;
use std::time::Instant;

fn schedule(ron: &str) -> DistributedSchedule {
    let config = CuConfig::deserialize_ron(ron).expect("test config");
    let graph = config.get_graph(None).expect("test graph");
    let assembled =
        assemble_runtime_plan_for_mission(&config, graph, "default").expect("test plan");
    DistributedSchedule::from_assembled(&assembled).expect("test schedule")
}

/// Source and sink on a worker each, as in `parallel_shuttle_pipeline.ron`.
fn pipeline() -> DistributedSchedule {
    pipeline_with_delivery("current")
}

fn pipeline_with_delivery(delivery: &str) -> DistributedSchedule {
    schedule(&format!(
        r#"(
            runtime: (planner: (kind: Pipeline, config: {{"max_in_flight": 2}})),
            tasks: [(id: "source", type: "Source"), (id: "sink", type: "Sink")],
            cnx: [(src: "source", dst: "sink", msg: "u32", delivery: {delivery})],
        )"#
    ))
}

/// Source and sink on a worker each. With more storage than the window, a full window does
/// not mean full storage.
fn pipeline_with_capacity(max_in_flight: usize, storage_slots: usize) -> DistributedSchedule {
    chain(2, max_in_flight)
        .with_storage_slots(storage_slots)
        .expect("enough storage")
}

/// Source and sink of two CopperLists per cycle. `workers` and `dependencies` index
/// source(CL 0), sink(CL 0), source(CL 1), sink(CL 1).
fn two_copperlist_cycle(workers: &str, dependencies: &str) -> DistributedSchedule {
    two_copperlist_cycle_with_sink("", workers, dependencies)
}

/// [`two_copperlist_cycle`] with more fields for the sink task, such as its kind.
fn two_copperlist_cycle_with_sink(
    sink: &str,
    workers: &str,
    dependencies: &str,
) -> DistributedSchedule {
    schedule(&format!(
        r#"(
            runtime: (planner: (kind: ExplicitSchedule, config: {{"plan": (missions: {{
                "default": (
                    copperlists_per_cycle: 2,
                    max_in_flight: 2,
                    steps: [
                        (key: "mission:default|task:source|phase:whole", copperlist: 0),
                        (key: "mission:default|task:sink|phase:whole", copperlist: 0),
                        (key: "mission:default|task:source|phase:whole", copperlist: 1),
                        (key: "mission:default|task:sink|phase:whole", copperlist: 1),
                    ],
                    workers: [{workers}],
                    dependencies: [{dependencies}],
                ),
            }})}})),
            tasks: [(id: "source", type: "Source"), (id: "sink", type: "Sink"{sink})],
            cnx: [(src: "source", dst: "sink", msg: "u32")],
        )"#
    ))
}

/// The sink is stateless, and its worker runs the one of the newer CopperList first.
fn newest_sink_first() -> DistributedSchedule {
    two_copperlist_cycle_with_sink(
        ", kind: stateless_task",
        r#"(id: "sources", placement: (kind: "thread"), steps: [0, 2]),
           (id: "sinks", placement: (kind: "thread"), steps: [3, 1])"#,
        "(from: 0, to: 1, cycle_lag: 0), (from: 2, to: 3, cycle_lag: 0), (from: 0, to: 2, cycle_lag: 0),
         (from: 2, to: 0, cycle_lag: 1)",
    )
}

/// Both sources run before the older CopperList's sink, as in
/// `parallel_shuttle_explicit.ron`.
fn explicit() -> DistributedSchedule {
    two_copperlist_cycle(
        r#"(id: "worker", placement: (kind: "thread"), steps: [0, 2, 1, 3])"#,
        "",
    )
}

/// Each worker waits for the other one, in the same cycle and in the one before.
fn ring() -> DistributedSchedule {
    two_copperlist_cycle(
        r#"(id: "even", placement: (kind: "thread"), steps: [0, 3]),
           (id: "odd", placement: (kind: "thread"), steps: [2, 1])"#,
        "(from: 0, to: 1, cycle_lag: 0), (from: 2, to: 3, cycle_lag: 0), (from: 0, to: 2, cycle_lag: 0), (from: 1, to: 3, cycle_lag: 0),
         (from: 2, to: 0, cycle_lag: 1), (from: 3, to: 1, cycle_lag: 1)",
    )
}

/// A cycle of three CopperLists, as in `parallel_shuttle_cycle.ron`. The worker "ends" runs
/// the three sources before the first sink.
fn three_copperlist_cycle() -> DistributedSchedule {
    schedule(
        r#"(
            runtime: (planner: (kind: ExplicitSchedule, config: {"plan": (missions: {
                "default": (
                    copperlists_per_cycle: 3,
                    max_in_flight: 3,
                    steps: [
                        (key: "mission:default|task:source|phase:whole", copperlist: 0),
                        (key: "mission:default|task:filter|phase:whole", copperlist: 0),
                        (key: "mission:default|task:sink|phase:whole", copperlist: 0),
                        (key: "mission:default|task:source|phase:whole", copperlist: 1),
                        (key: "mission:default|task:filter|phase:whole", copperlist: 1),
                        (key: "mission:default|task:sink|phase:whole", copperlist: 1),
                        (key: "mission:default|task:source|phase:whole", copperlist: 2),
                        (key: "mission:default|task:filter|phase:whole", copperlist: 2),
                        (key: "mission:default|task:sink|phase:whole", copperlist: 2),
                    ],
                    workers: [
                        (id: "ends", placement: (kind: "thread"), steps: [0, 3, 6, 2, 5, 8]),
                        (id: "middle", placement: (kind: "thread"), steps: [1, 4, 7]),
                    ],
                    dependencies: [
                        (from: 0, to: 1, cycle_lag: 0), (from: 1, to: 2, cycle_lag: 0),
                        (from: 3, to: 4, cycle_lag: 0), (from: 4, to: 5, cycle_lag: 0),
                        (from: 6, to: 7, cycle_lag: 0), (from: 7, to: 8, cycle_lag: 0),
                    ],
                ),
            })})),
            tasks: [(id: "source", type: "Source"), (id: "filter", type: "Filter"),
                (id: "sink", type: "Sink")],
            cnx: [(src: "source", dst: "filter", msg: "u32"),
                (src: "filter", dst: "sink", msg: "u32")],
        )"#,
    )
}

/// One worker forks to a second one and joins its result.
fn fork_join() -> DistributedSchedule {
    schedule(
        r#"(
            runtime: (planner: (kind: ExplicitSchedule, config: {"plan": (missions: {
                "default": (
                    copperlists_per_cycle: 1,
                    max_in_flight: 2,
                    steps: [
                        (key: "mission:default|task:source|phase:whole", copperlist: 0),
                        (key: "mission:default|task:filter|phase:whole", copperlist: 0),
                        (key: "mission:default|task:features|phase:whole", copperlist: 0),
                        (key: "mission:default|task:fuse|phase:whole", copperlist: 0),
                    ],
                    workers: [
                        (id: "main_lane", placement: (kind: "thread"), steps: [0, 1, 3]),
                        (id: "side_lane", placement: (kind: "thread"), steps: [2]),
                    ],
                    dependencies: [(from: 0, to: 2, cycle_lag: 0), (from: 2, to: 3, cycle_lag: 0)],
                ),
            })})),
            tasks: [(id: "source", type: "Source"), (id: "filter", type: "Filter"),
                (id: "features", type: "Features"), (id: "fuse", type: "Fuse")],
            cnx: [(src: "source", dst: "filter", msg: "u32"),
                (src: "source", dst: "features", msg: "u32"),
                (src: "filter", dst: "fuse", msg: "u32"),
                (src: "features", dst: "fuse", msg: "u32")],
        )"#,
    )
}

/// Source and sink on one worker.
fn single_worker() -> DistributedSchedule {
    schedule(
        r#"(
            runtime: (planner: (kind: ExplicitSchedule, config: {"plan": (missions: {
                "default": (
                    copperlists_per_cycle: 1,
                    max_in_flight: 2,
                    steps: [(key: "mission:default|task:source|phase:whole", copperlist: 0),
                        (key: "mission:default|task:sink|phase:whole", copperlist: 0)],
                    workers: [(id: "worker", placement: (kind: "thread"), steps: [0, 1])],
                ),
            })})),
            tasks: [(id: "source", type: "Source"), (id: "sink", type: "Sink")],
            cnx: [(src: "source", dst: "sink", msg: "u32")],
        )"#,
    )
}

/// `workers` tasks in a row, one per worker.
fn chain(workers: usize, max_in_flight: usize) -> DistributedSchedule {
    let last = workers - 1;
    let tasks: String = (0..workers)
        .map(|task| format!(r#"(id: "t{task}", type: "T{task}"),"#))
        .collect();
    let connections: String = (0..last)
        .map(|task| format!(r#"(src: "t{task}", dst: "t{}", msg: "u32"),"#, task + 1))
        .collect();
    let schedule = schedule(&format!(
        r#"(
            runtime: (planner: (kind: Pipeline, config: {{"max_in_flight": {max_in_flight}}})),
            tasks: [{tasks}],
            cnx: [{connections}],
        )"#
    ));
    assert_eq!(schedule.plan.workers.len(), workers);
    schedule
}

const NO_FAULTS: Faults = Faults {
    stage: false,
    placement: false,
    effect: false,
    checkpoint: false,
};
const STAGE_FAULTS: Faults = Faults {
    stage: true,
    ..NO_FAULTS
};

fn with_failures(failures: u32, faults: Faults) -> CheckOptions {
    CheckOptions {
        failures,
        faults,
        ..CheckOptions::default()
    }
}

/// Checks that every run within `options` has all properties.
fn assert_verified(schedule: &DistributedSchedule, options: &CheckOptions) {
    let start = Instant::now();
    let report = check_schedule(schedule, options).expect("check");
    std::println!("{report}{:?}", start.elapsed());
    assert!(report.is_verified(), "{report}");
}

fn violation(report: CheckReport) -> Violation {
    std::println!("{report}");
    report.violation.expect("a violation")
}

/// Checks for a deadlock in which the dispatcher waits without timeout for CopperList 0.
fn assert_waits_for_copperlist_0(violation: &Violation) {
    assert_eq!(violation.kind, ViolationKind::Deadlock);
    assert!(!violation.trace.is_empty());
    assert_eq!(
        violation.threads[0].1,
        "parked without timeout, waiting for CopperList 0"
    );
}

fn worker_places(violation: &Violation) -> Vec<&str> {
    violation.threads[1..]
        .iter()
        .map(|(_, place)| place.as_str())
        .collect()
}

#[test]
fn test_healthy_pipeline_is_verified() {
    assert_verified(&pipeline(), &with_failures(0, NO_FAULTS));
}

#[test]
fn test_healthy_pipeline_with_spare_storage_is_verified() {
    let schedule = pipeline_with_capacity(2, 4);
    assert_verified(&schedule, &with_failures(0, NO_FAULTS));
    assert_verified(&schedule, &with_failures(1, Faults::default()));
}

#[test]
fn test_healthy_explicit_schedule_is_verified() {
    assert_verified(&explicit(), &with_failures(0, NO_FAULTS));
}

#[test]
fn test_healthy_ring_with_cycle_lag_is_verified() {
    assert_verified(&ring(), &with_failures(0, NO_FAULTS));
}

#[test]
fn test_healthy_three_copperlist_cycle_is_verified() {
    assert_verified(&three_copperlist_cycle(), &with_failures(0, NO_FAULTS));
}

#[test]
fn test_healthy_fork_join_is_verified() {
    assert_verified(&fork_join(), &with_failures(0, NO_FAULTS));
}

#[test]
fn test_pipeline_with_one_failure_is_verified() {
    assert_verified(&pipeline(), &with_failures(1, Faults::default()));
}

#[test]
fn test_fork_join_with_one_failure_is_verified() {
    assert_verified(&fork_join(), &with_failures(1, Faults::default()));
}

/// The filter and the features stage of a CopperList run in parallel. One can abort it right
/// after the other was told that it is not aborted. Both then run, which is correct.
#[test]
fn test_abort_races_of_parallel_stages_are_verified() {
    let options = CheckOptions {
        aborts: 2,
        ..with_failures(0, NO_FAULTS)
    };
    assert_verified(&fork_join(), &options);
}

#[test]
fn test_fork_join_with_two_failures_is_verified() {
    let options = CheckOptions {
        aborts: 0,
        ..with_failures(2, Faults::default())
    };
    assert_verified(&fork_join(), &options);
}

#[test]
fn test_asynchronous_output_is_verified() {
    let options = CheckOptions {
        copperlists: 3,
        aborts: 0,
        rate_limit: RateLimit::Off,
        ..with_failures(1, Faults::default())
    };
    assert_verified(&pipeline().with_async_output(true), &options);
}

/// A launch also needs the free slot of the next CopperList.
#[test]
fn test_lookahead_storage_is_verified() {
    let schedule = pipeline_with_delivery("next");
    assert_eq!(
        (schedule.reservation_horizon, schedule.storage_slots),
        (1, 3)
    );
    let options = CheckOptions {
        aborts: 0,
        rate_limit: RateLimit::Off,
        ..with_failures(1, Faults::default())
    };
    assert_verified(&schedule, &options);
    assert_verified(&schedule.with_async_output(true), &options);
}

/// Lane and storage slots are picked by CopperList id, cycles by distance to the first.
#[test]
fn test_run_can_start_at_any_copperlist() {
    let options = CheckOptions {
        first_clid: 5,
        aborts: 0,
        rate_limit: RateLimit::Off,
        ..with_failures(0, NO_FAULTS)
    };
    assert_verified(&pipeline(), &options);
    assert_verified(&ring(), &options);
}

// The next four graphs hung when a step that an older CopperList needs never ran after a
// failure. The faults below bring two of these hangs back.

/// The sink can fail on CopperList 0 after the source failed on CopperList 1, and a worker can
/// fail to start after a stage failed.
#[test]
fn test_pipeline_with_two_failures_is_verified() {
    assert_verified(&pipeline(), &with_failures(2, STAGE_FAULTS));
    assert_verified(&pipeline(), &with_failures(2, Faults::default()));
}

/// The worker that fails on CopperList 1 still owes a step of CopperList 0.
#[test]
fn test_failed_worker_finishes_older_copperlists() {
    for schedule in [explicit(), ring()] {
        assert_verified(&schedule, &with_failures(1, Faults::default()));
    }
    let two_failures = CheckOptions {
        aborts: 0,
        ..with_failures(2, Faults::default())
    };
    assert_verified(&explicit(), &two_failures);
    assert_verified(&ring(), &two_failures);
}

/// The filter fails on CopperList 1 before CopperList 2 is launched. The healthy worker goes
/// on past its source step on CopperList 2 to the sink step of CopperList 0.
#[test]
fn test_healthy_worker_finishes_older_copperlists() {
    assert_verified(
        &three_copperlist_cycle(),
        &with_failures(1, Faults::default()),
    );
}

/// The source fails on CopperList 1 and its worker has no later step that is launched. The
/// sink step of CopperList 1 waits for the progress of the failed step, and the sink step of
/// CopperList 0 comes after it, so the failed step has to publish its progress.
#[test]
fn test_failed_step_releases_a_worker_that_owes_an_older_copperlist() {
    let schedule = newest_sink_first();
    assert_verified(&schedule, &with_failures(0, NO_FAULTS));
    assert_verified(&schedule, &with_failures(1, Faults::default()));
}

/// After a failure on CopperList 1, the checkpoint is wrong at CopperList 0. Generated code
/// cannot get a wrong checkpoint, so this needs an injected one.
#[test]
fn test_wrong_checkpoint_after_a_failure_is_verified() {
    let faults = Faults {
        checkpoint: true,
        ..STAGE_FAULTS
    };
    assert_verified(&single_worker(), &with_failures(2, faults));
    assert_verified(&pipeline(), &with_failures(2, faults));
}

/// A worker fails to start while the dispatcher leaves a run that launched nothing.
#[test]
fn test_startup_error_of_an_idle_run_is_reported() {
    let options = CheckOptions {
        require_idle_startup_error: true,
        ..with_failures(1, Faults::default())
    };
    assert_verified(&pipeline(), &options);
}

/// A worker that takes no part in CopperList 0 fails to start after that one committed.
#[test]
fn test_late_startup_failure_after_a_commit_is_verified() {
    let schedule = two_copperlist_cycle(
        r#"(id: "even", placement: (kind: "thread"), steps: [0, 1]),
           (id: "odd", placement: (kind: "thread"), steps: [2, 3])"#,
        "(from: 0, to: 2, cycle_lag: 0), (from: 1, to: 3, cycle_lag: 0),
         (from: 2, to: 0, cycle_lag: 1), (from: 3, to: 1, cycle_lag: 1)",
    );
    assert_verified(&schedule, &with_failures(1, Faults::default()));
}

/// Reads the rate deadline again for the wait. If it passes after the first read, nothing is
/// launched and nothing ends the wait. The dispatcher once did that.
struct TwoDeadlineReads;

impl ScheduleLogic for TwoDeadlineReads {
    fn pass<E: DispatchEnv>(core: &mut DispatchCore, env: &mut E) -> CuResult<DispatchPass> {
        core.pass(&mut FaultyEnv::new(env, EnvFault::SecondDeadlineRead))
    }
}

#[test]
fn test_finds_deadline_race_of_two_reads() {
    let options = CheckOptions {
        aborts: 0,
        rate_limit: RateLimit::On,
        ..with_failures(0, NO_FAULTS)
    };
    let report = check_schedule_with::<TwoDeadlineReads>(&pipeline(), &options);
    let violation = violation(report.expect("check"));
    assert_eq!(violation.kind, ViolationKind::Deadlock);
    assert_eq!(
        violation.threads[0].1,
        "parked without timeout, nothing in flight"
    );
    assert!(
        worker_places(&violation)
            .iter()
            .all(|place| place.starts_with("parked in wait_admitted(0)")),
        "{violation}"
    );

    assert_verified(&pipeline(), &options);
}

fn violation_of<L: ScheduleLogic>(
    schedule: &DistributedSchedule,
    options: &CheckOptions,
) -> Violation {
    violation(check_schedule_with::<L>(schedule, options).expect("check"))
}

/// Launches one CopperList more when `WINDOW` are in flight.
struct ExtraLaunch<const WINDOW: usize>;

impl<const WINDOW: usize> ScheduleLogic for ExtraLaunch<WINDOW> {
    fn pass<E: DispatchEnv>(core: &mut DispatchCore, env: &mut E) -> CuResult<DispatchPass> {
        let pass = core.pass(env)?;
        if core.in_flight() == WINDOW {
            env.try_launch(core.next_commit_clid() + core.in_flight() as u64)?;
        }
        Ok(pass)
    }
}

#[test]
fn test_finds_launch_over_capacity() {
    let options = with_failures(0, NO_FAULTS);
    let found = violation_of::<ExtraLaunch<2>>(&pipeline_with_capacity(2, 4), &options);
    assert_eq!(found.kind, ViolationKind::LaunchSafety);
    assert!(found.detail.ends_with("with 2 in flight"), "{found}");

    // Every slot is taken when the window is full. The storage refuses the extra launch and
    // hides the fault.
    let report = check_schedule_with::<ExtraLaunch<2>>(&pipeline_with_capacity(2, 2), &options);
    let report = report.expect("check");
    assert!(report.is_verified(), "{report}");
    assert!(report.reached.storage_refusal);
}

/// Four CopperLists never fill the built window of eight, so only a scaled one shows the
/// fault. The scaled storage has to keep a spare slot for that.
#[test]
fn test_scaled_window_finds_launch_over_capacity() {
    let schedule = pipeline_with_capacity(8, 16);
    let options = with_failures(0, NO_FAULTS);
    let found = violation_of::<ExtraLaunch<2>>(&schedule, &options);
    assert_eq!(found.kind, ViolationKind::LaunchSafety);

    let as_built = CheckOptions {
        window: Window::AsBuilt,
        aborts: 0,
        rate_limit: RateLimit::Off,
        outside_parks: false,
        ..options
    };
    let report = check_schedule_with::<ExtraLaunch<8>>(&schedule, &as_built).expect("check");
    assert!(
        report.is_verified() && !report.reached.window_limit,
        "{report}"
    );
}

#[test]
fn test_window_is_scaled_to_the_bound() {
    let capacity = |schedule: &DistributedSchedule, window, copperlists| {
        let options = CheckOptions {
            window,
            copperlists,
            max_states: 1,
            ..with_failures(0, NO_FAULTS)
        };
        check_schedule(schedule, &options).ok().map(|report| {
            assert_eq!(report.built_capacity.storage_slots, schedule.storage_slots);
            (report.capacity.max_in_flight, report.capacity.storage_slots)
        })
    };
    let spare = pipeline_with_capacity(8, 16);
    assert_eq!(capacity(&spare, Window::Automatic, 4), Some((2, 3)));
    assert_eq!(capacity(&spare, Window::Automatic, 1), Some((2, 3)));
    assert_eq!(capacity(&spare, Window::Automatic, 8), Some((2, 3)));
    assert_eq!(capacity(&spare, Window::Automatic, 9), Some((8, 16)));
    assert_eq!(capacity(&spare, Window::AsBuilt, 4), Some((8, 16)));
    assert_eq!(capacity(&spare, Window::Scaled(3), 4), Some((3, 4)));
    assert_eq!(capacity(&spare, Window::Scaled(8), 4), Some((8, 16)));
    assert!(capacity(&spare, Window::Scaled(0), 4).is_none());
    assert!(capacity(&spare, Window::Scaled(9), 4).is_none());

    let tight = pipeline_with_capacity(8, 8);
    assert_eq!(capacity(&tight, Window::Automatic, 4), Some((2, 2)));
    let serial_window = pipeline_with_capacity(1, 1);
    assert_eq!(capacity(&serial_window, Window::Automatic, 1), Some((1, 1)));

    // A cycle of two CopperLists needs a window of two.
    assert_eq!(capacity(&explicit(), Window::Automatic, 1), Some((2, 2)));
    assert!(capacity(&explicit(), Window::Scaled(1), 4).is_none());
}

#[test]
fn test_report_tells_what_the_search_reached() {
    let options = CheckOptions {
        aborts: 0,
        rate_limit: RateLimit::Off,
        window: Window::AsBuilt,
        ..with_failures(0, NO_FAULTS)
    };
    let reached = |schedule: &DistributedSchedule, copperlists| {
        let options = CheckOptions {
            copperlists,
            ..options.clone()
        };
        let report = check_schedule(schedule, &options).expect("check");
        std::println!("{report}");
        report.reached
    };
    let spare = pipeline_with_capacity(2, 4);
    // Two CopperLists fill the window, but the run wants no third one.
    assert_eq!(reached(&spare, 2), Reached::default());
    assert_eq!(
        reached(&spare, 4),
        Reached {
            window_limit: true,
            lane_slot_reuse: true,
            ..Reached::default()
        }
    );
    assert!(reached(&spare, 5).storage_slot_reuse);

    // Asynchronous output holds storage after the commit.
    let output = pipeline_with_capacity(2, 2).with_async_output(true);
    assert!(reached(&output, 3).storage_refusal);
}

/// Launches one CopperList more after a failure if the window has room for it.
struct LaunchesAfterFailure;

impl ScheduleLogic for LaunchesAfterFailure {
    fn pass<E: DispatchEnv>(core: &mut DispatchCore, env: &mut E) -> CuResult<DispatchPass> {
        let pass = core.pass(env)?;
        let failed = core.stop_launching() && core.stop_request() == StopRequest::None;
        if failed && core.in_flight() < 3 {
            env.try_launch(core.next_commit_clid() + core.in_flight() as u64)?;
        }
        Ok(pass)
    }
}

/// The dispatcher goes on after a failure only for an older CopperList in flight. A launch
/// next to both needs a window of three.
#[test]
fn test_finds_launch_after_a_failure() {
    let options = CheckOptions {
        aborts: 0,
        rate_limit: RateLimit::Off,
        ..with_failures(1, STAGE_FAULTS)
    };
    let schedule = pipeline_with_capacity(3, 4);
    let found = violation_of::<LaunchesAfterFailure>(&schedule, &options);
    assert_eq!(found.kind, ViolationKind::LaunchSafety);
    assert!(
        found.detail.ends_with("after the dispatcher saw a failure"),
        "{found}"
    );
    assert_verified(&schedule, &options);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EnvFault {
    /// The launch does not wait for the rate deadline.
    IgnoredDeadline,
    /// The generation for the wait is read right before the wait, not before the checks.
    LateGeneration,
    /// The wait reads the rate deadline again.
    SecondDeadlineRead,
    /// The failure point is read at the start of the pass, not after the completion checks.
    EarlyFailurePoint,
}

/// Passes the calls of the dispatcher on, except for one fault.
struct FaultyEnv<'a, E> {
    env: &'a mut E,
    fault: EnvFault,
    early_failure_point: Option<u64>,
}

impl<'a, E: DispatchEnv> FaultyEnv<'a, E> {
    fn new(env: &'a mut E, fault: EnvFault) -> Self {
        Self {
            env,
            fault,
            early_failure_point: None,
        }
    }
}

impl<E: DispatchEnv> DispatchEnv for FaultyEnv<'_, E> {
    fn progress_generation(&mut self) -> u64 {
        if self.fault == EnvFault::LateGeneration {
            return 0;
        }
        let generation = self.env.progress_generation();
        if self.fault == EnvFault::EarlyFailurePoint {
            self.early_failure_point = self.env.failure_point();
        }
        generation
    }

    fn try_reclaim_storage(&mut self) -> CuResult<bool> {
        self.env.try_reclaim_storage()
    }

    fn completion_ready(&mut self, clid: u64) -> bool {
        self.env.completion_ready(clid)
    }

    fn failure_point(&mut self) -> Option<u64> {
        if self.fault == EnvFault::EarlyFailurePoint {
            return self.early_failure_point;
        }
        self.env.failure_point()
    }

    fn commit_in_sync(&mut self, clid: u64) -> bool {
        self.env.commit_in_sync(clid)
    }

    fn commit(&mut self, clid: u64) -> CuResult<()> {
        self.env.commit(clid)
    }

    fn release_commit(&mut self, next_clid: u64) {
        self.env.release_commit(next_clid);
    }

    fn stop_requested(&mut self) -> StopRequest {
        self.env.stop_requested()
    }

    fn stop_admitting(&mut self) {
        self.env.stop_admitting();
    }

    fn deadline_remaining(&mut self) -> Option<CuDuration> {
        let remaining = self.env.deadline_remaining();
        remaining.filter(|_| self.fault != EnvFault::IgnoredDeadline)
    }

    fn try_launch(&mut self, clid: u64) -> CuResult<bool> {
        self.env.try_launch(clid)
    }

    fn record_tick(&mut self, clid: u64, overran: bool) {
        self.env.record_tick(clid, overran);
    }

    fn has_pending_storage(&mut self) -> bool {
        self.env.has_pending_storage()
    }

    fn wait_reclaim_storage(&mut self) -> CuResult<()> {
        self.env.wait_reclaim_storage()
    }

    fn discard_output_slot_wait(&mut self) {
        self.env.discard_output_slot_wait();
    }

    fn wait_for_progress(&mut self, observed: u64, wait: WaitFor) {
        let observed = if self.fault == EnvFault::LateGeneration {
            self.env.progress_generation()
        } else {
            observed
        };
        let wait = match wait {
            WaitFor::Deadline(_) if self.fault == EnvFault::SecondDeadlineRead => self
                .env
                .deadline_remaining()
                .map_or(WaitFor::Progress, WaitFor::Deadline),
            wait => wait,
        };
        self.env.wait_for_progress(observed, wait);
    }

    fn deadline_ready(&mut self) -> bool {
        self.env.deadline_ready()
    }
}

struct LaunchesBeforeDeadline;

impl ScheduleLogic for LaunchesBeforeDeadline {
    fn pass<E: DispatchEnv>(core: &mut DispatchCore, env: &mut E) -> CuResult<DispatchPass> {
        core.pass(&mut FaultyEnv::new(env, EnvFault::IgnoredDeadline))
    }
}

#[test]
fn test_finds_launch_before_the_deadline() {
    let options = CheckOptions {
        rate_limit: RateLimit::On,
        ..with_failures(0, NO_FAULTS)
    };
    let found = violation_of::<LaunchesBeforeDeadline>(&pipeline(), &options);
    assert_eq!(found.kind, ViolationKind::LaunchSafety);
    assert!(
        found.detail.ends_with("before the rate deadline"),
        "{found}"
    );
}

struct ReadsGenerationLate;

impl ScheduleLogic for ReadsGenerationLate {
    fn pass<E: DispatchEnv>(core: &mut DispatchCore, env: &mut E) -> CuResult<DispatchPass> {
        core.pass(&mut FaultyEnv::new(env, EnvFault::LateGeneration))
    }
}

/// A worker finishes after the dispatcher looked for completed CopperLists and before it
/// reads the generation. The generation then shows nothing new, and the token of the wake-up
/// is all that keeps the dispatcher awake. The fault is only visible when something can
/// consume that token.
#[test]
fn test_finds_lost_wakeup_of_a_late_generation_read() {
    let options = CheckOptions {
        aborts: 0,
        rate_limit: RateLimit::Off,
        ..with_failures(0, NO_FAULTS)
    };
    let found = violation_of::<ReadsGenerationLate>(&pipeline(), &options);
    assert_eq!(found.kind, ViolationKind::Deadlock);
    let step = "outside code: consumes the dispatcher's park token";
    assert!(found.trace.iter().any(|line| line == step), "{found}");

    let without_parks = CheckOptions {
        outside_parks: false,
        ..options
    };
    let report = check_schedule_with::<ReadsGenerationLate>(&pipeline(), &without_parks);
    let report = report.expect("check");
    assert!(report.is_verified(), "{report}");
}

struct ReadsFailurePointEarly;

impl ScheduleLogic for ReadsFailurePointEarly {
    fn pass<E: DispatchEnv>(core: &mut DispatchCore, env: &mut E) -> CuResult<DispatchPass> {
        core.pass(&mut FaultyEnv::new(env, EnvFault::EarlyFailurePoint))
    }
}

/// The last stage of a CopperList fails between the two reads. The CopperList then looks
/// complete and healthy.
#[test]
fn test_finds_commit_of_a_failed_copperlist() {
    let options = with_failures(1, STAGE_FAULTS);
    let found = violation_of::<ReadsFailurePointEarly>(&pipeline(), &options);
    assert_eq!(found.kind, ViolationKind::CommitSafety);
    assert!(
        found.detail.ends_with("commits after CopperList 0 failed"),
        "{found}"
    );
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LaneFault {
    /// An abort is not recorded.
    LostAbort,
    /// The stage runs without a look at the abort flag.
    UnreadAbort,
    /// The failure point is read before the waits, not after them.
    EarlyFailurePoint,
    /// A worker exits after its own failure and publishes no progress.
    ExitAfterFailure,
    /// A worker exits at the first step whose CopperList is not launched.
    ExitWhenNotLaunched,
}

/// Passes the calls of a worker on, except for one fault.
struct FaultyLanes<'a, L> {
    lanes: &'a L,
    fault: LaneFault,
    early_failure_point: Cell<u64>,
    exits: Cell<bool>,
}

impl<L: WorkerLanes> WorkerLanes for FaultyLanes<'_, L> {
    fn wait_admitted(&self, clid: u64) -> Option<*mut u8> {
        let culist = self.lanes.wait_admitted(clid);
        match self.fault {
            LaneFault::EarlyFailurePoint if culist.is_some() => {
                self.early_failure_point.set(self.lanes.failure_point());
            }
            LaneFault::ExitWhenNotLaunched => self.exits.set(culist.is_none()),
            _ => {}
        }
        culist
    }

    fn next_admission(&self) -> u64 {
        if self.exits.get() {
            return 0;
        }
        self.lanes.next_admission()
    }

    fn wait_progress(&self, worker: usize, target: u64) -> bool {
        self.lanes.wait_progress(worker, target)
    }

    fn failure_point(&self) -> u64 {
        if self.fault == LaneFault::EarlyFailurePoint {
            return self.early_failure_point.get();
        }
        self.lanes.failure_point()
    }

    fn is_aborted(&self, clid: u64) -> bool {
        self.fault != LaneFault::UnreadAbort && self.lanes.is_aborted(clid)
    }

    fn abort(&self, clid: u64) {
        if self.fault != LaneFault::LostAbort {
            self.lanes.abort(clid);
        }
    }

    fn publish_error(&self, clid: u64, error: CuError) {
        self.lanes.publish_error(clid, error);
        self.exits.set(self.fault == LaneFault::ExitAfterFailure);
    }

    fn publish_progress(
        &self,
        worker: usize,
        progress: u64,
        dependent_workers: &[usize],
        terminal: bool,
    ) {
        if !self.exits.get() {
            self.lanes
                .publish_progress(worker, progress, dependent_workers, terminal);
        }
    }
}

/// Defines worker logic with one [`LaneFault`].
macro_rules! faulty_worker {
    ($name:ident, $fault:expr) => {
        struct $name;

        impl ScheduleLogic for $name {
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
                let lanes = FaultyLanes {
                    lanes,
                    fault: $fault,
                    early_failure_point: Cell::new(0),
                    exits: Cell::new(false),
                };
                let pass = run_worker_step(&lanes, step, first_clid, cycle, run_stage);
                if lanes.exits.get() {
                    WorkerPass::Exit
                } else {
                    pass
                }
            }
        }
    };
}

faulty_worker!(LosesAborts, LaneFault::LostAbort);
faulty_worker!(IgnoresAborts, LaneFault::UnreadAbort);
faulty_worker!(ReadsFailurePointBeforeWaits, LaneFault::EarlyFailurePoint);
faulty_worker!(ExitsAfterFailure, LaneFault::ExitAfterFailure);
faulty_worker!(ExitsWhenNotLaunched, LaneFault::ExitWhenNotLaunched);

#[test]
fn test_finds_failure_point_read_before_the_waits() {
    let options = with_failures(1, STAGE_FAULTS);
    let found = violation_of::<ReadsFailurePointBeforeWaits>(&pipeline(), &options);
    assert_eq!(found.kind, ViolationKind::FailureHandling);
}

/// The worker exits on CopperList 1 with a step of CopperList 0 left.
#[test]
fn test_finds_hang_when_a_failed_worker_exits() {
    let options = with_failures(1, STAGE_FAULTS);
    let found = violation_of::<ExitsAfterFailure>(&explicit(), &options);
    assert_waits_for_copperlist_0(&found);
    assert_eq!(
        worker_places(&found),
        ["exited after error on CopperList 1"]
    );

    // Here the other worker is healthy and waits for the failed one.
    let found = violation_of::<ExitsAfterFailure>(&ring(), &options);
    assert_waits_for_copperlist_0(&found);
    let places = worker_places(&found);
    assert!(places[0].starts_with("parked in wait_progress(worker 1"));
    assert_eq!(places[1], "exited after error on CopperList 1");
}

/// The filter fails on CopperList 1 before CopperList 2 is launched. The healthy worker exits
/// at its source step on CopperList 2 with the sink step of CopperList 0 left.
#[test]
fn test_finds_hang_when_a_worker_exits_in_the_middle_of_a_cycle() {
    let options = with_failures(1, STAGE_FAULTS);
    let found = violation_of::<ExitsWhenNotLaunched>(&three_copperlist_cycle(), &options);
    assert_waits_for_copperlist_0(&found);
    assert_eq!(worker_places(&found)[0], "exited");
}

#[test]
fn test_finds_faulty_abort_handling() {
    let options = with_failures(0, NO_FAULTS);
    let lost = violation_of::<LosesAborts>(&fork_join(), &options);
    assert_eq!(lost.kind, ViolationKind::AbortHandling);
    assert!(
        lost.detail.ends_with("as if no stage had aborted it"),
        "{lost}"
    );

    let ignored = violation_of::<IgnoresAborts>(&fork_join(), &options);
    assert_eq!(ignored.kind, ViolationKind::AbortHandling);
    assert!(
        ignored.detail.contains("runs without an answer"),
        "{ignored}"
    );
}

fn violation_of_tables(tables: &ScheduleTables<'_>) -> Violation {
    let options = with_failures(0, NO_FAULTS);
    violation(explore::<Shipped>(tables, &options).expect("check"))
}

#[test]
fn test_finds_lost_wakeup_of_a_missing_dependent() {
    let schedule = pipeline();
    let steps = schedule.worker_steps().unwrap();
    let mut tables = ScheduleTables::from_distributed(&schedule, &steps).unwrap();
    let publish = tables.steps[0][0].publish.as_mut().unwrap();
    assert_eq!(publish.dependent_workers, [1]);
    publish.dependent_workers = &[];
    let violation = violation_of_tables(&tables);
    assert_eq!(violation.kind, ViolationKind::Deadlock);
    assert!(
        worker_places(&violation)[1].starts_with("parked in wait_progress(worker 0"),
        "{violation}"
    );
}

#[test]
fn test_finds_stage_that_misses_a_wait() {
    let schedule = fork_join();
    let steps = schedule.worker_steps().unwrap();
    let mut tables = ScheduleTables::from_distributed(&schedule, &steps).unwrap();
    assert_eq!(tables.steps[0][2].waits.len(), 1);
    tables.steps[0][2].waits = &[];
    assert_eq!(
        violation_of_tables(&tables).kind,
        ViolationKind::CausalOrder
    );
}

#[test]
fn test_finds_commit_that_misses_a_worker() {
    let schedule = pipeline();
    let steps = schedule.worker_steps().unwrap();
    let mut tables = ScheduleTables::from_distributed(&schedule, &steps).unwrap();
    assert_eq!(tables.completion[0].len(), 2);
    tables.completion[0].pop();
    assert_eq!(
        violation_of_tables(&tables).kind,
        ViolationKind::CommitSafety
    );
}

/// Never leaves its loop, but never blocks either.
struct NeverExits;

impl ScheduleLogic for NeverExits {
    fn pass<E: DispatchEnv>(core: &mut DispatchCore, env: &mut E) -> CuResult<DispatchPass> {
        core.pass(env).map(|_| DispatchPass::Continue)
    }
}

#[test]
fn test_finds_loop_without_exit() {
    let options = CheckOptions {
        copperlists: 1,
        aborts: 0,
        rate_limit: RateLimit::Off,
        ..with_failures(0, NO_FAULTS)
    };
    let report = check_schedule_with::<NeverExits>(&pipeline(), &options);
    assert_eq!(
        violation(report.expect("check")).kind,
        ViolationKind::ExitUnreachable
    );
}

#[test]
fn test_state_budget_makes_the_report_incomplete() {
    let options = CheckOptions {
        max_states: 100,
        ..with_failures(0, NO_FAULTS)
    };
    let report = check_schedule(&pipeline(), &options).unwrap();
    assert!(!report.complete && !report.is_verified());
    assert!(
        format!("{report}").starts_with("Incomplete: stopped at the state budget of 100 states"),
        "{report}"
    );
}

#[test]
fn test_quick_preset_verifies_small_graphs() {
    for schedule in [
        pipeline(),
        pipeline_with_capacity(2, 4),
        fork_join(),
        single_worker(),
        explicit(),
        ring(),
        three_copperlist_cycle(),
    ] {
        let report = check_schedule_preset(&schedule, Preset::Quick).expect("check");
        std::println!("{report}");
        assert!(report.is_verified(), "{report}");
        assert_eq!(report.failure(), None);
        assert_eq!((report.searches.len(), report.left_out.len()), (2, 0));
    }
}

#[test]
fn test_quick_preset_reports_a_violation() {
    let schedule = pipeline();
    let steps = schedule.worker_steps().unwrap();
    let mut tables = ScheduleTables::from_distributed(&schedule, &steps).unwrap();
    tables.completion[0].pop();
    let searches = Preset::Quick.searches(2, 1);
    let report = check_searches(&tables, Preset::Quick, searches).expect("check");
    assert!(!report.is_verified());
    assert_eq!(
        report.failure().as_deref(),
        Some("The search 'one failure' found a violation")
    );
    assert!(
        format!("{report}").contains(
            "Quick: 0 of 2 searches exhaustive, VIOLATION: [\"one failure\", \"one abort\"], "
        ),
        "{report}"
    );
}

/// Runs the list of `preset` with a budget that no search fits.
fn exhausted_preset(preset: Preset) -> PresetReport {
    let schedule = chain(4, 8);
    let mut searches = preset.searches(8, 1);
    for search in &mut searches {
        search.options.max_states = 1_000;
    }
    let steps = schedule.worker_steps().unwrap();
    let tables = ScheduleTables::from_distributed(&schedule, &steps).unwrap();
    check_searches(&tables, preset, searches).expect("check")
}

#[test]
fn test_quick_preset_fails_when_a_search_is_too_large() {
    let report = exhausted_preset(Preset::Quick);
    let text = format!("{report}");
    assert!(!report.is_verified());
    assert!(
        text.starts_with("Quick preset: up to 1000 states"),
        "{text}"
    );
    assert!(
        text.contains("[Quick: one failure]\nIncomplete: stopped at the state budget of 1000"),
        "{text}"
    );
    let summary = text.lines().last().unwrap_or_default();
    assert!(
        summary.starts_with(
            "Quick: 0 of 2 searches exhaustive, INCOMPLETE: [\"one failure\", \"one abort\"], \
             no violation found, "
        ),
        "{text}"
    );
    let failure = report.failure().expect("an incomplete search fails");
    assert!(
        failure.contains("explicit `CheckOptions`") && failure.contains("`Preset::Extensive`"),
        "{failure}"
    );
}

#[test]
fn test_extensive_preset_only_reports_a_search_that_is_too_large() {
    let report = exhausted_preset(Preset::Extensive);
    assert!(!report.is_verified());
    assert_eq!(report.failure(), None);
    assert_eq!((report.searches.len(), report.left_out.len()), (6, 0));
    let text = format!("{report}");
    assert!(
        text.contains("\nExtensive: 0 of 6 searches exhaustive, INCOMPLETE: "),
        "{text}"
    );
}

/// A window of two is the built one here, and there is no window of three.
#[test]
fn test_extensive_preset_leaves_out_covered_searches() {
    let report = check_schedule_preset(&single_worker(), Preset::Extensive).expect("check");
    std::println!("{report}");
    assert!(report.is_verified(), "{report}");
    let names: Vec<_> = report.searches.iter().map(|search| search.name).collect();
    assert_eq!(
        names,
        [
            "one failure and one abort",
            "two failures",
            "longer run, one failure"
        ]
    );
    assert_eq!(report.left_out.len(), 3);
    assert!(
        report
            .left_out
            .iter()
            .all(|left_out| left_out.covered_by == "one failure and one abort")
    );
    assert!(
        format!("{report}").contains("(no window of 3 in this schedule)' is part of"),
        "{report}"
    );
}

/// The window can only hold a launch back in a run of more CopperLists.
#[test]
fn test_preset_searches_can_fill_their_window() {
    let schedule = pipeline();
    let steps = schedule.worker_steps().unwrap();
    let mut tables = ScheduleTables::from_distributed(&schedule, &steps).unwrap();
    for preset in [Preset::Quick, Preset::Extensive] {
        for built in 1..=9 {
            for cycle in 1..=built {
                tables.max_in_flight = built;
                tables.storage_slots = built;
                tables.copperlists_per_cycle = cycle as u32;
                for PresetSearch { name, options } in preset.searches(built, cycle as u32) {
                    let bounds = Bounds::new(&tables, &options).expect("bounds");
                    let window = bounds.tables.max_in_flight;
                    assert!(
                        bounds.copperlists > window as u64,
                        "{preset:?}, {name}: window {window} of {built}, cycle {cycle}"
                    );
                }
            }
        }
    }
}

fn full(options: &CheckOptions) -> CheckOptions {
    CheckOptions {
        full_search: true,
        max_states: 20_000_000,
        ..options.clone()
    }
}

/// Checks that the reduced and the full search agree on `schedule`.
fn assert_same_verdict<L: ScheduleLogic>(schedule: &DistributedSchedule, options: &CheckOptions) {
    let reduced = check_schedule_with::<L>(schedule, options).expect("reduced check");
    let full = check_schedule_with::<L>(schedule, &full(options)).expect("full check");
    let kind = |report: &CheckReport| report.violation.as_ref().map(|violation| violation.kind);
    std::println!(
        "{} of {} states, {:?}",
        reduced.states,
        full.states,
        kind(&full)
    );
    assert!(full.complete || full.violation.is_some(), "{full}");
    assert_eq!(kind(&reduced), kind(&full), "{reduced}{full}");
    assert_eq!(reduced.complete, full.complete);
    assert!(!full.complete || reduced.states <= full.states);
}

/// Checks that both searches agree on `schedule`, with and without failures and aborts.
fn assert_same_verdict_of_shipped(schedule: &DistributedSchedule) {
    for aborts in [0, 1] {
        let options = |copperlists, failures, faults| CheckOptions {
            copperlists,
            aborts,
            rate_limit: RateLimit::On,
            window: Window::AsBuilt,
            ..with_failures(failures, faults)
        };
        assert_same_verdict::<Shipped>(schedule, &options(4, 0, NO_FAULTS));
        assert_same_verdict::<Shipped>(schedule, &options(2, 2, Faults::default()));
    }
}

#[test]
fn test_reduction_keeps_the_verdict_of_pipelines() {
    assert_same_verdict_of_shipped(&pipeline());
    assert_same_verdict_of_shipped(&pipeline_with_capacity(2, 4));
}

#[test]
fn test_reduction_keeps_the_verdict_of_explicit_schedules() {
    for schedule in [explicit(), ring(), fork_join()] {
        assert_same_verdict_of_shipped(&schedule);
    }
}

#[test]
fn test_reduction_keeps_the_verdict_of_a_three_copperlist_cycle() {
    let options = |failures, faults| CheckOptions {
        copperlists: 3,
        aborts: 0,
        rate_limit: RateLimit::Off,
        window: Window::AsBuilt,
        ..with_failures(failures, faults)
    };
    let schedule = three_copperlist_cycle();
    assert_same_verdict::<Shipped>(&schedule, &options(0, NO_FAULTS));
    assert_same_verdict::<Shipped>(&schedule, &options(1, Faults::default()));
    assert_same_verdict::<ExitsWhenNotLaunched>(&schedule, &options(1, STAGE_FAULTS));
}

#[test]
fn test_reduction_keeps_the_verdict_with_asynchronous_output() {
    let options = CheckOptions {
        copperlists: 2,
        window: Window::AsBuilt,
        ..with_failures(1, Faults::default())
    };
    let output = pipeline().with_async_output(true);
    assert_same_verdict::<Shipped>(&output, &options);
    let lookahead = pipeline_with_delivery("next").with_async_output(true);
    assert_same_verdict::<Shipped>(&lookahead, &options);

    // The other searches let outside code consume the token of the dispatcher.
    let without_parks = CheckOptions {
        outside_parks: false,
        ..options
    };
    assert_same_verdict::<Shipped>(&output, &without_parks);
}

#[test]
fn test_reduction_keeps_the_verdict_of_faulty_logic() {
    let options = CheckOptions {
        copperlists: 3,
        rate_limit: RateLimit::On,
        ..with_failures(0, NO_FAULTS)
    };
    assert_same_verdict::<TwoDeadlineReads>(&pipeline(), &options);
    assert_same_verdict::<NeverExits>(&pipeline(), &options);
    assert_same_verdict::<LaunchesBeforeDeadline>(&pipeline(), &options);
    assert_same_verdict::<LosesAborts>(&pipeline(), &options);
    assert_same_verdict::<IgnoresAborts>(&pipeline(), &options);
    let spare_storage = pipeline_with_capacity(2, 4);
    assert_same_verdict::<ExtraLaunch<2>>(&spare_storage, &options);
    assert_same_verdict::<ExtraLaunch<2>>(&pipeline(), &options);
    for outside_parks in [false, true] {
        let options = CheckOptions {
            outside_parks,
            ..options.clone()
        };
        assert_same_verdict::<ReadsGenerationLate>(&pipeline(), &options);
    }
    let failure = CheckOptions {
        copperlists: 3,
        window: Window::AsBuilt,
        aborts: 0,
        rate_limit: RateLimit::Off,
        ..with_failures(1, STAGE_FAULTS)
    };
    let wide = pipeline_with_capacity(3, 4);
    assert_same_verdict::<LaunchesAfterFailure>(&wide, &failure);
    assert_same_verdict::<ReadsFailurePointEarly>(&pipeline(), &failure);
    assert_same_verdict::<ReadsFailurePointBeforeWaits>(&pipeline(), &failure);
    assert_same_verdict::<ExitsAfterFailure>(&explicit(), &failure);
    assert_same_verdict::<ExitsAfterFailure>(&ring(), &failure);
    let idle = CheckOptions {
        require_idle_startup_error: true,
        ..with_failures(1, Faults::default())
    };
    assert_same_verdict::<Shipped>(&pipeline(), &idle);
}

/// Breaks one entry of the tables. The last cases demand an order that nothing enforces.
fn break_tables(tables: &mut ScheduleTables<'_>, random: &mut Lcg) {
    let worker = random.below(tables.steps.len() as u64) as usize;
    let index = random.below(tables.steps[worker].len() as u64) as usize;
    let step = &mut tables.steps[worker][index];
    let other = random.below(tables.worker_ids.len() as u64) as usize;
    match (random.below(8), &mut step.publish) {
        (0, _) => step.waits = &[],
        (1, Some(publish)) => publish.dependent_workers = &[],
        (2, Some(publish)) => publish.terminal = !publish.terminal,
        (3, Some(publish)) => publish.progress += 1,
        (4, publish) => *publish = None,
        (5, _) => {
            let offset = random.below(tables.completion.len() as u64) as usize;
            tables.completion[offset].pop();
        }
        _ => {
            let position = random.below(tables.steps[other].len() as u64);
            tables.precedences[worker][index].push(StepPrecedence {
                worker: other,
                position,
                lag: random.below(2),
            });
        }
    }
}

#[test]
fn test_reduction_keeps_the_verdict_of_broken_tables() {
    let schedules = [pipeline(), explicit(), ring(), fork_join()];
    let mut broken = 0;
    for seed in 0..CASES {
        let mut random = Lcg(seed);
        let schedule = &schedules[seed as usize % schedules.len()];
        let steps = schedule.worker_steps().unwrap();
        let mut tables = ScheduleTables::from_distributed(schedule, &steps).unwrap();
        for _ in 0..1 + random.below(2) {
            break_tables(&mut tables, &mut random);
        }
        let options = CheckOptions {
            copperlists: 2 + random.below(2),
            aborts: random.below(2) as u32,
            rate_limit: RateLimit::Off,
            window: Window::AsBuilt,
            ..with_failures(random.below(2) as u32, Faults::default())
        };
        let reduced = explore::<Shipped>(&tables, &options).expect("reduced check");
        let full = explore::<Shipped>(&tables, &full(&options)).expect("full check");
        assert!(full.complete || full.violation.is_some(), "seed {seed}");
        assert_eq!(
            reduced.is_verified(),
            full.is_verified(),
            "seed {seed}: {tables:?}{reduced}{full}"
        );
        broken += u64::from(!full.is_verified());
    }
    std::println!("{broken} of {CASES} cases break a property");
    assert!(broken > CASES / 4 && broken < CASES);
}

/// Prints how the search grows with the number of workers, with one failure and with one
/// failure, one abort and both rate modes.
#[test]
#[ignore = "takes minutes in a debug build"]
fn test_search_size_per_worker() {
    let small = CheckOptions {
        aborts: 0,
        rate_limit: RateLimit::Off,
        max_states: 40_000_000,
        ..with_failures(1, Faults::default())
    };
    let large = CheckOptions {
        max_states: 40_000_000,
        ..with_failures(1, Faults::default())
    };
    for (workers, options, compared) in [
        (2, &small, true),
        (2, &large, true),
        (3, &small, true),
        (3, &large, true),
        (4, &small, true),
        (4, &large, false),
        (5, &small, false),
    ] {
        let schedule = chain(workers, 2);
        for full_search in [false, true] {
            if full_search && !compared {
                continue;
            }
            let options = CheckOptions {
                full_search,
                ..options.clone()
            };
            let start = Instant::now();
            let report = check_schedule(&schedule, &options).expect("check");
            std::println!(
                "{workers} workers, {} aborts, full {full_search}: {} states, complete {}, {:?}",
                options.aborts,
                report.states,
                report.complete,
                start.elapsed()
            );
            assert!(report.violation.is_none(), "{report}");
        }
    }
}

/// Prints how the search grows with a scaled window, for four workers and a built window of
/// eight.
#[test]
#[ignore = "takes minutes in a debug build"]
fn test_search_size_per_window() {
    let schedule = chain(4, 8);
    for window in [2, 3] {
        for aborts in [0, 1] {
            for rate_limit in [RateLimit::Off, RateLimit::On] {
                let options = CheckOptions {
                    window: Window::Scaled(window),
                    aborts,
                    rate_limit,
                    max_states: 60_000_000,
                    ..with_failures(1, Faults::default())
                };
                let start = Instant::now();
                let report = check_schedule(&schedule, &options).expect("check");
                std::println!(
                    "window {window}, {aborts} aborts, rate limit {rate_limit:?}: {} states, \
                     complete {}, {:?}",
                    report.states,
                    report.complete,
                    start.elapsed()
                );
                assert!(report.violation.is_none(), "{report}");
            }
        }
    }
}

/// Prints the size and the time of every preset search for two to four workers, and of a
/// quick search with two failures. A debug build leaves out [`Preset::Extensive`].
#[test]
#[ignore = "takes minutes in a release build"]
fn test_search_size_per_preset() {
    let presets: &[Preset] = if cfg!(debug_assertions) {
        &[Preset::Quick]
    } else {
        &[Preset::Quick, Preset::Extensive]
    };
    let two_failures = {
        let mut searches = Preset::Quick.searches(8, 1);
        searches.truncate(1);
        searches[0].name = "two failures";
        searches[0].options.failures = 2;
        searches
    };
    for workers in 2..=4 {
        let schedule = chain(workers, 8);
        let steps = schedule.worker_steps().unwrap();
        let tables = ScheduleTables::from_distributed(&schedule, &steps).unwrap();
        let report = check_searches(&tables, Preset::Quick, two_failures.clone()).expect("check");
        std::println!("{workers} workers, two failures\n{report}");
        for &preset in presets {
            let report = check_schedule_preset(&chain(workers, 8), preset).expect("check");
            for SearchReport {
                name,
                report,
                elapsed,
            } in &report.searches
            {
                std::println!(
                    "{workers} workers, {preset:?}, {name}: {} states, complete {}, {:.1} s",
                    report.states,
                    report.complete,
                    elapsed.as_secs_f64()
                );
            }
            std::println!("{report}");
        }
    }
}

/// Prints what the consumed wake-ups of the dispatcher add to the search.
#[test]
#[ignore = "only prints the size of the search"]
fn test_search_size_of_outside_parks() {
    let options = with_failures(1, Faults::default());
    for (name, schedule) in [
        ("pipeline", pipeline()),
        ("spare storage", pipeline_with_capacity(2, 4)),
        ("fork-join", fork_join()),
        ("explicit", explicit()),
        ("ring", ring()),
    ] {
        let states = [false, true].map(|outside_parks| {
            let options = CheckOptions {
                outside_parks,
                ..options.clone()
            };
            let report = check_schedule(&schedule, &options).expect("check");
            assert!(report.is_verified(), "{report}");
            report.states
        });
        std::println!("{name}: {} states, {} with parks", states[0], states[1]);
    }
}

#[test]
fn test_serial_schedule_is_refused() {
    let serial = schedule(
        r#"(
            tasks: [(id: "source", type: "Source"), (id: "sink", type: "Sink")],
            cnx: [(src: "source", dst: "sink", msg: "u32")],
        )"#,
    );
    assert!(check_schedule(&serial, &CheckOptions::default()).is_err());
}

/// A small pseudo-random generator with a fixed sequence per seed.
struct Lcg(u64);

impl Lcg {
    fn below(&mut self, limit: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % limit
    }
}

/// Broken schedules that both searches check.
const CASES: u64 = 120;

const FIRST_CLID: u64 = 5;
const WORKERS: usize = 3;
const SLOTS: usize = 2;
const COPPERLISTS_PER_CYCLE: u32 = 2;

/// The model and the executor it stands for.
struct LanePair {
    model: LaneModel,
    lanes: LaneExecutor,
    progress: [u64; WORKERS],
}

impl LanePair {
    fn new() -> Self {
        Self {
            model: LaneModel::new(FIRST_CLID, SLOTS, WORKERS, true),
            lanes: LaneExecutor::new(FIRST_CLID, SLOTS, COPPERLISTS_PER_CYCLE, WORKERS),
            progress: [0; WORKERS],
        }
    }

    /// Makes one random call that can block, on both when the model says it returns.
    /// Returns whether it did.
    fn wait(&mut self, random: &mut Lcg) -> bool {
        match random.below(3) {
            0 => {
                let clid = FIRST_CLID + random.below(12);
                let Wait::Ready(culist) = self.model.wait_admitted(clid) else {
                    return false;
                };
                let actual = self.lanes.wait_admitted(clid);
                assert_eq!(actual.map(|culist| culist.addr() as u64), culist);
            }
            1 => {
                let worker = random.below(WORKERS as u64) as usize;
                let target = random.below(self.progress[worker] + 3);
                let Wait::Ready(reached) = self.model.wait_progress(worker, target) else {
                    return false;
                };
                assert_eq!(self.lanes.wait_progress(worker, target), reached);
            }
            _ => {
                let observed = self
                    .model
                    .progress_generation()
                    .saturating_sub(random.below(2));
                if self.model.wait_for_progress(observed) == Wait::Park
                    && !self.model.unpark_dispatcher_thread()
                {
                    return false;
                }
                self.lanes.wait_for_progress(observed, None);
            }
        }
        true
    }

    fn assert_same_state(&self) {
        let Self {
            model,
            lanes,
            progress,
        } = self;
        assert_eq!(model.progress_generation(), lanes.progress_generation());
        assert_eq!(model.next_admission(), lanes.next_admission());
        assert_eq!(model.failure_point(), lanes.failure_point());
        for (worker, &progress) in progress.iter().enumerate() {
            for target in [progress, progress + 1] {
                assert_eq!(
                    model.worker_reached(worker, target),
                    lanes.worker_reached(worker, target)
                );
            }
        }
        for clid in FIRST_CLID..FIRST_CLID + 4 {
            assert_eq!(model.is_aborted(clid), lanes.is_aborted(clid));
        }
        // The executor asserts that the slot still holds the CopperList.
        for clid in FIRST_CLID..model.next_admission() {
            if let Some(outcome) = model.completion_outcome(clid) {
                assert_eq!(lanes.completion_outcome(clid).ok(), Some(outcome));
            }
        }
    }
}

/// Makes one random call that wakes threads, on both.
fn wake(
    model: &mut LaneModel,
    lanes: &LaneExecutor,
    progress: &mut [u64; WORKERS],
    random: &mut Lcg,
) {
    match random.below(16) {
        0 => {
            model.stop_admitting();
            lanes.stop_admitting();
        }
        1 => {
            model.request_shutdown();
            lanes.request_shutdown();
        }
        2 => {
            let clid = FIRST_CLID + random.below(8);
            model.publish_error(clid);
            lanes.publish_error(clid, CuError::from("failed"));
        }
        3..8 => {
            let clid = model.next_admission();
            let culist = core::ptr::without_provenance_mut(clid as usize);
            model.admit(clid);
            lanes.admit_with_keyframe(clid, culist, core::ptr::null_mut(), 0);
        }
        _ => {
            let worker = random.below(WORKERS as u64) as usize;
            progress[worker] += 1 + random.below(2);
            let mask = random.below(1 << WORKERS);
            let dependents: Vec<usize> = (0..WORKERS)
                .filter(|worker| mask & (1 << worker) != 0)
                .collect();
            let terminal = random.below(2) == 0;
            let published = progress[worker];
            model.publish_progress(worker, published, &dependents, terminal);
            lanes.publish_progress(worker, published, &dependents, terminal);
        }
    }
}

/// One thread plays all roles, so this compares results but not which thread wakes.
#[test]
fn test_lane_model_returns_what_the_executor_returns() {
    let mut waits = 0;
    for seed in 0..400 {
        let mut random = Lcg(seed);
        let mut pair = LanePair::new();
        let mut unregistered = vec![0, 1, 2];
        for _ in 0..60 {
            match random.below(8) {
                0 => {
                    if let Some(worker) = unregistered.pop() {
                        pair.model.register_worker(worker);
                        pair.lanes.register_worker(worker);
                    }
                }
                1 => {
                    let clid = FIRST_CLID + random.below(8);
                    pair.model.abort(clid);
                    pair.lanes.abort(clid);
                }
                2 => {
                    let failure = pair.lanes.take_failure().map(|(clid, _)| clid);
                    assert_eq!(pair.model.take_failure(), failure);
                }
                3 | 4 => waits += usize::from(pair.wait(&mut random)),
                _ => wake(
                    &mut pair.model,
                    &pair.lanes,
                    &mut pair.progress,
                    &mut random,
                ),
            }
            pair.assert_same_state();
        }
    }
    assert!(waits > 1_000, "{waits} waits returned");
}

/// Consumes the park token of this thread and returns whether it was set.
fn take_park_token() -> bool {
    const PROBE: Duration = Duration::from_millis(100);
    let start = Instant::now();
    thread::park_timeout(PROBE);
    start.elapsed() < PROBE
}

/// Compares which threads the calls unpark. Workers register between two groups of
/// calls, and one never does.
#[test]
fn test_lane_model_unparks_the_threads_the_executor_unparks() {
    let mut unparked = [0; 2];
    for seed in 0..16 {
        let mut random = Lcg(1_000 + seed);
        thread::park_timeout(Duration::ZERO);
        let LanePair {
            mut model,
            lanes,
            mut progress,
        } = LanePair::new();
        for _ in 0..random.below(3) {
            wake(&mut model, &lanes, &mut progress, &mut random);
        }
        for worker in 0..WORKERS - 1 {
            model.register_worker(worker);
        }
        let barrier = Barrier::new(WORKERS + 1);
        thread::scope(|scope| {
            let handles: Vec<_> = (0..WORKERS)
                .map(|worker| {
                    let (lanes, barrier) = (&lanes, &barrier);
                    scope.spawn(move || {
                        if worker < WORKERS - 1 {
                            lanes.register_worker(worker);
                        }
                        barrier.wait();
                        barrier.wait();
                        take_park_token()
                    })
                })
                .collect();
            barrier.wait();
            for _ in 0..random.below(3) {
                wake(&mut model, &lanes, &mut progress, &mut random);
            }
            barrier.wait();
            assert_eq!(model.unpark_dispatcher_thread(), take_park_token());
            for (worker, handle) in handles.into_iter().enumerate() {
                let token = handle.join().unwrap();
                assert_eq!(model.unpark_worker_thread(worker), token, "seed {seed}");
                unparked[usize::from(token)] += 1;
            }
        });
    }
    assert!(unparked.iter().all(|&count| count > 5), "{unparked:?}");
}
