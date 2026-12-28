use super::explore::explore;
use super::lane_model::LaneModel;
use super::lane_model::Wait;
use super::tables::ScheduleTables;
use super::*;
use crate::config::CuConfig;
use crate::parallel_rt::LaneExecutor;
use crate::planner::StepPrecedence;
use crate::planner::assemble_runtime_plan_for_mission;
use alloc::format;
use alloc::vec;
use core::time::Duration;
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

/// Source and sink of two CopperLists per cycle. `workers` and `dependencies` index
/// source(CL 0), sink(CL 0), source(CL 1), sink(CL 1).
fn two_copperlist_cycle(workers: &str, dependencies: &str) -> DistributedSchedule {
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
            tasks: [(id: "source", type: "Source"), (id: "sink", type: "Sink")],
            cnx: [(src: "source", dst: "sink", msg: "u32")],
        )"#
    ))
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

/// `workers` tasks in a row, one per worker.
fn chain(workers: usize) -> DistributedSchedule {
    let last = workers - 1;
    let tasks: String = (0..workers)
        .map(|task| format!(r#"(id: "t{task}", type: "T{task}"),"#))
        .collect();
    let connections: String = (0..last)
        .map(|task| format!(r#"(src: "t{task}", dst: "t{}", msg: "u32"),"#, task + 1))
        .collect();
    let schedule = schedule(&format!(
        r#"(
            runtime: (planner: (kind: Pipeline, config: {{"max_in_flight": 2}})),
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

/// Checks that the search finds a deadlock in which the dispatcher waits without
/// timeout for CopperList 0.
fn assert_dispatcher_waits_forever(
    schedule: &DistributedSchedule,
    options: &CheckOptions,
) -> Violation {
    let violation = violation(check_schedule(schedule, options).expect("check"));
    assert_eq!(violation.kind, ViolationKind::Deadlock);
    assert!(!violation.trace.is_empty());
    assert_eq!(
        violation.threads[0].1,
        "parked without timeout, waiting for CopperList 0"
    );
    violation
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
fn test_healthy_explicit_schedule_is_verified() {
    assert_verified(&explicit(), &with_failures(0, NO_FAULTS));
}

#[test]
fn test_healthy_ring_with_cycle_lag_is_verified() {
    assert_verified(&ring(), &with_failures(0, NO_FAULTS));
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

/// No worker of this graph can fail on an older CopperList after another one failed.
#[test]
fn test_fork_join_with_two_failures_is_verified() {
    let options = CheckOptions {
        aborts: 0,
        ..with_failures(2, Faults::default())
    };
    assert_verified(&fork_join(), &options);
}

/// A failed stage hangs these schedules: see
/// [`test_finds_hang_when_the_failed_worker_owns_an_older_copperlist`].
#[test]
fn test_two_copperlist_cycles_with_one_other_failure_are_verified() {
    let faults = Faults {
        stage: false,
        ..Faults::default()
    };
    assert_verified(&explicit(), &with_failures(1, faults));
    assert_verified(&ring(), &with_failures(1, faults));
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

// The `finds_hang` tests assert that the runtime still has the hang. When it is fixed
// they fail: replace the assertion with `assert_verified`.

/// Only the first error is kept. The dispatcher waits for an older CopperList whose
/// worker failed after it.
#[test]
fn test_finds_hang_of_two_failed_stages() {
    let violation = assert_dispatcher_waits_forever(&pipeline(), &with_failures(2, STAGE_FAULTS));
    assert_eq!(
        worker_places(&violation),
        [
            "exited after error on CopperList 1",
            "exited after error on CopperList 0"
        ]
    );
}

/// The same with a worker that fails to start late, after a stage failed.
#[test]
fn test_finds_hang_of_a_failed_stage_and_a_failed_start() {
    let violation =
        assert_dispatcher_waits_forever(&pipeline(), &with_failures(2, Faults::default()));
    assert!(
        violation
            .trace
            .iter()
            .any(|line| line.ends_with("placement fails")),
        "{violation}"
    );
}

/// The worker exits on CopperList 1 with a step of CopperList 0 left.
#[test]
fn test_finds_hang_when_the_failed_worker_owns_an_older_copperlist() {
    let violation = assert_dispatcher_waits_forever(&explicit(), &with_failures(1, STAGE_FAULTS));
    assert_eq!(
        worker_places(&violation),
        ["exited after error on CopperList 1"]
    );

    // Here the other worker is healthy and waits for the failed one.
    let violation = assert_dispatcher_waits_forever(&ring(), &with_failures(1, STAGE_FAULTS));
    let places = worker_places(&violation);
    assert!(places[0].starts_with("parked in wait_progress(worker 1"));
    assert_eq!(places[1], "exited after error on CopperList 1");
}

/// After a failure on CopperList 1, a wrong checkpoint at CopperList 0 stops the commit
/// but not the loop. One worker rules out the two hangs above. Generated code cannot
/// get a wrong checkpoint, so this needs an injected one.
#[test]
fn test_finds_hang_of_a_wrong_checkpoint_after_a_failure() {
    let chain = schedule(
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
    );
    assert_verified(&chain, &with_failures(2, Faults::default()));

    let faults = Faults {
        checkpoint: true,
        ..STAGE_FAULTS
    };
    let violation = assert_dispatcher_waits_forever(&chain, &with_failures(2, faults));
    assert!(
        violation
            .trace
            .iter()
            .any(|line| line.ends_with("commit_in_sync(0) -> false")),
        "{violation}"
    );
}

/// The dispatcher leaves before it reads the failure of a worker that had no work yet.
#[test]
fn test_finds_lost_startup_error_of_an_idle_run() {
    let options = CheckOptions {
        require_idle_startup_error: true,
        ..with_failures(1, Faults::default())
    };
    let violation = violation(check_schedule(&pipeline(), &options).expect("check"));
    assert_eq!(violation.kind, ViolationKind::RunResult);
    assert!(
        !violation
            .trace
            .iter()
            .any(|line| line.contains("try_launch")),
        "{violation}"
    );
}

/// Reads the rate deadline twice per pass.
struct TwoDeadlineReads;

impl ScheduleLogic for TwoDeadlineReads {
    fn pass<E: DispatchEnv>(core: &mut DispatchCore, env: &mut E) -> CuResult<DispatchPass> {
        core.pass_with_two_deadline_reads(env)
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
    std::println!("{} of {} states", reduced.states, full.states);
    let kind = |report: &CheckReport| report.violation.as_ref().map(|violation| violation.kind);
    assert!(full.complete || full.violation.is_some(), "{full}");
    assert_eq!(kind(&reduced), kind(&full), "{reduced}{full}");
    assert_eq!(reduced.complete, full.complete);
    assert!(!full.complete || reduced.states <= full.states);
}

#[test]
fn test_reduction_keeps_the_verdict_of_every_graph() {
    let bounded = |copperlists, options| CheckOptions {
        copperlists,
        ..options
    };
    for schedule in [&pipeline(), &explicit(), &ring(), &fork_join()] {
        for aborts in [0, 1] {
            let options = |failures, faults| CheckOptions {
                aborts,
                rate_limit: RateLimit::On,
                ..with_failures(failures, faults)
            };
            assert_same_verdict::<Shipped>(schedule, &bounded(4, options(0, NO_FAULTS)));
            assert_same_verdict::<Shipped>(schedule, &bounded(2, options(2, Faults::default())));
        }
    }
    let options = bounded(2, with_failures(1, Faults::default()));
    assert_same_verdict::<Shipped>(&pipeline().with_async_output(true), &options);
    let lookahead = pipeline_with_delivery("next").with_async_output(true);
    assert_same_verdict::<Shipped>(&lookahead, &options);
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
        let schedule = chain(workers);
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
        assert_eq!(model.is_shut_down(), lanes.is_shut_down());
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
