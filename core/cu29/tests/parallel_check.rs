//! Checks the schedules that are compiled into applications. Nothing runs here.
#![cfg(feature = "parallel-rt")]

use cu29::config::read_configuration;
use cu29::parallel_rt::check::{
    Capacity, CheckOptions, CheckReport, Faults, Preset, RateLimit, ViolationKind, Window,
    assert_app, assert_app_preset, check_app, check_compiled_schedule, check_schedule,
};
use cu29::parallel_rt::{ParallelApp, ParallelSchedule};
use cu29::planner::{DistributedSchedule, assemble_runtime_plan_for_mission};
use cu29::prelude::*;
use explicit::Explicit;
use healthy::Healthy;
use missions::{Serial, Threaded};
use wide_window::WideWindow;

#[derive(Reflect)]
struct Source;
impl Freezable for Source {}
impl CuSrcTask for Source {
    type Resources<'r> = ();
    type Output<'m> = output_msg!(u32);

    fn new(_: Option<&ComponentConfig>, _: ()) -> CuResult<Self> {
        Ok(Self)
    }

    fn process(&mut self, _: &CuContext, _: &mut Self::Output<'_>) -> CuResult<()> {
        Ok(())
    }
}

#[derive(Reflect)]
struct Sink;
impl Freezable for Sink {}
impl CuSinkTask for Sink {
    type Resources<'r> = ();
    type Input<'m> = input_msg!(u32);

    fn new(_: Option<&ComponentConfig>, _: ()) -> CuResult<Self> {
        Ok(Self)
    }

    fn process(&mut self, _: &CuContext, _: &Self::Input<'_>) -> CuResult<()> {
        Ok(())
    }
}

/// The task and monitor types of `parallel_shuttle_healthy.ron`.
type CountingSink = Sink;
type ShutdownOnError = NoMonitor;

mod healthy {
    use super::*;

    #[copper_runtime(config = "tests/parallel_shuttle_healthy.ron")]
    struct App {}
    pub type Healthy = App;
}

mod explicit {
    use super::*;

    #[copper_runtime(config = "tests/parallel_shuttle_explicit.ron")]
    struct App {}
    pub type Explicit = App;
}

mod missions {
    use super::*;

    #[copper_runtime(config = "tests/parallel_check_missions.ron")]
    struct App {}
    pub type Threaded = threaded::App;
    pub type Serial = serial::App;
}

mod wide_window {
    use super::*;

    #[copper_runtime(config = "tests/parallel_check_window.ron")]
    struct App {}
    pub type WideWindow = App;
}

#[test]
fn pipeline_passes_quick() {
    println!("{}", assert_app_preset::<Healthy>(Preset::Quick));
}

#[test]
#[ignore = "extensive search: run `just parallel-check-extensive`"]
fn pipeline_passes_extensive() {
    println!("{}", assert_app_preset::<Healthy>(Preset::Extensive));
}

#[test]
fn wide_window_passes_quick() {
    println!("{}", assert_app_preset::<WideWindow>(Preset::Quick));
}

#[test]
#[ignore = "extensive search: run `just parallel-check-extensive`"]
fn wide_window_passes_extensive() {
    println!("{}", assert_app_preset::<WideWindow>(Preset::Extensive));
}

#[test]
fn named_mission_passes_quick() {
    println!("{}", assert_app_preset::<Threaded>(Preset::Quick));
}

#[test]
#[ignore = "extensive search: run `just parallel-check-extensive`"]
fn named_mission_passes_extensive() {
    println!("{}", assert_app_preset::<Threaded>(Preset::Extensive));
}

/// The known hang of [`finds_the_hang_of_the_explicit_schedule`]. When it is fixed this and
/// the next test fail: remove their `should_panic`.
#[test]
#[should_panic(expected = "Deadlock: No thread can run")]
fn explicit_schedule_fails_quick() {
    assert_app_preset::<Explicit>(Preset::Quick);
}

#[test]
#[ignore = "extensive search: run `just parallel-check-extensive`"]
#[should_panic(expected = "Deadlock: No thread can run")]
fn explicit_schedule_fails_extensive() {
    assert_app_preset::<Explicit>(Preset::Extensive);
}

fn with_failures(failures: u32) -> CheckOptions {
    CheckOptions {
        failures,
        ..CheckOptions::default()
    }
}

/// Two failed stages can still hang the runtime, see `parallel_shuttle.rs`.
#[test]
fn pipeline_survives_one_failure() {
    let report = assert_app::<Healthy>(&with_failures(1));
    println!("{report}");
    assert_eq!(report.options.rate_limit, RateLimit::Off);
    assert!(!report.async_output, "task logging is off");
}

#[test]
fn explicit_schedule_is_healthy_without_stage_failures() {
    let options = CheckOptions {
        faults: Faults {
            stage: false,
            ..Faults::default()
        },
        ..with_failures(1)
    };
    println!("{}", assert_app::<Explicit>(&options));
}

/// The source fails on CopperList 1, before the same worker runs the sink on
/// CopperList 0. When the hang is fixed this fails: use `assert_app` then.
#[test]
fn finds_the_hang_of_the_explicit_schedule() -> CuResult<()> {
    let report = check_app::<Explicit>(&with_failures(1))?;
    println!("{report}");
    let violation = report.violation.expect("the known hang");
    assert_eq!(violation.kind, ViolationKind::Deadlock);
    assert_eq!(violation.threads[1].1, "exited after error on CopperList 1");
    assert!(
        violation
            .trace
            .iter()
            .any(|line| line.contains("stage source on CopperList 1 -> Error")),
        "traces name the stages"
    );
    Ok(())
}

#[test]
#[should_panic(expected = "Deadlock: No thread can run")]
fn assert_app_reports_the_violation() {
    assert_app::<Explicit>(&with_failures(1));
}

#[test]
#[should_panic(expected = "Incomplete: stopped at the state budget")]
fn assert_app_refuses_an_incomplete_search() {
    let options = CheckOptions {
        max_states: 100,
        ..with_failures(0)
    };
    assert_app::<Healthy>(&options);
}

/// Four CopperLists do not fill a window of eight, so the check uses a smaller one.
#[test]
fn wide_window_is_scaled_down() {
    let report = assert_app::<WideWindow>(&with_failures(1));
    println!("{report}");
    let capacity = |max_in_flight, storage_slots| Capacity {
        max_in_flight,
        storage_slots,
    };
    assert_eq!(report.capacity, capacity(2, 3));
    assert_eq!(report.built_capacity, capacity(8, 16));
    assert!(report.reached.window_limit);
    assert!(
        report
            .to_string()
            .contains("not a proof for the built size")
    );
}

#[test]
#[should_panic(expected = "A launch was never held back by the window of 8 CopperLists")]
fn assert_app_refuses_a_window_that_never_fills() {
    let options = CheckOptions {
        window: Window::AsBuilt,
        ..with_failures(0)
    };
    assert_app::<WideWindow>(&options);
}

#[test]
fn named_mission_is_checked_with_its_own_settings() {
    let report = assert_app::<Threaded>(&with_failures(1));
    println!("{report}");
    assert_eq!(report.options.rate_limit, RateLimit::On);
    assert_eq!(report.async_output, cfg!(feature = "async-cl-io"));
    let schedule = Threaded::PARALLEL_SCHEDULE.expect("a parallel schedule");
    assert_eq!(schedule.storage_slots, 3);
}

#[test]
fn serial_mission_has_no_parallel_schedule() {
    assert!(Serial::PARALLEL_SCHEDULE.is_none());
    assert!(check_app::<Serial>(&CheckOptions::default()).is_err());
}

/// The demands on a run do not follow from the tables that the threads run from.
#[test]
fn broken_constant_is_found() -> CuResult<()> {
    let schedule = Healthy::PARALLEL_SCHEDULE.expect("a parallel schedule");
    let broken = ParallelSchedule {
        completion: &[&[]],
        ..*schedule
    };
    let report = check_compiled_schedule(&broken, &with_failures(0))?;
    let violation = report.violation.expect("a commit of unfinished work");
    assert_eq!(violation.kind, ViolationKind::CommitSafety);
    Ok(())
}

/// The compiled constant describes the schedule that the planner makes from the same
/// configuration.
#[test]
fn compiled_schedule_matches_the_planner() -> CuResult<()> {
    fn planned(config: &str, options: &CheckOptions) -> CuResult<CheckReport> {
        let config = read_configuration(config)?;
        let graph = config.get_graph(None)?;
        let assembled = assemble_runtime_plan_for_mission(&config, graph, "default")?;
        check_schedule(&DistributedSchedule::from_assembled(&assembled)?, options)
    }
    let options = CheckOptions {
        rate_limit: RateLimit::Off,
        ..with_failures(0)
    };
    let size = |report: CheckReport| (report.states, report.transitions);
    assert_eq!(
        size(check_app::<Healthy>(&options)?),
        size(planned("tests/parallel_shuttle_healthy.ron", &options)?)
    );
    assert_eq!(
        size(check_app::<Explicit>(&options)?),
        size(planned("tests/parallel_shuttle_explicit.ron", &options)?)
    );
    Ok(())
}
