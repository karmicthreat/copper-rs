//! Runs the generated parallel runtime under the shuttle concurrency tester.
//!
//! `RUSTFLAGS="--cfg cu_shuttle"` selects shuttle's threads and atomics in place of
//! the `std` ones. No configuration here sets `rate_target_hz`: shuttle does not
//! model time, so a timed park never times out.
#![cfg(all(cu_shuttle, feature = "parallel-rt"))]

use cu29::app::CuRunExit;
use cu29::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering};

// Building the app calibrates its clock, which sleeps about 45 ms per iteration.
const ITERATIONS: usize = 200;
const PCT_DEPTH: usize = 3;
const COPPERLISTS: u64 = 4;

/// CopperLists that reached the sink of the healthy app. Only its test uses this.
static SUNK: AtomicU64 = AtomicU64::new(0);

/// The CopperList on which a task returns an error.
#[derive(Reflect)]
struct FailOn(Option<u64>);

impl FailOn {
    fn from_config(config: Option<&ComponentConfig>) -> CuResult<Self> {
        let clid = match config {
            Some(config) => config.get::<u64>("fail_on")?,
            None => None,
        };
        Ok(Self(clid))
    }

    fn check(&self, ctx: &CuContext) -> CuResult<()> {
        if self.0 == Some(ctx.cl_id()) {
            return Err(CuError::from(format!(
                "injected on CopperList {}",
                ctx.cl_id()
            )));
        }
        Ok(())
    }
}

#[derive(Reflect)]
struct Source(FailOn);
impl Freezable for Source {}
impl CuSrcTask for Source {
    type Resources<'r> = ();
    type Output<'m> = output_msg!(u32);

    fn new(config: Option<&ComponentConfig>, _: ()) -> CuResult<Self> {
        FailOn::from_config(config).map(Self)
    }

    fn process(&mut self, ctx: &CuContext, output: &mut Self::Output<'_>) -> CuResult<()> {
        self.0.check(ctx)?;
        output.set_payload(ctx.cl_id() as u32);
        Ok(())
    }
}

#[derive(Reflect)]
struct Filter(FailOn);
impl Freezable for Filter {}
impl CuTask for Filter {
    type Resources<'r> = ();
    type Input<'m> = input_msg!(u32);
    type Output<'m> = output_msg!(u32);

    fn new(config: Option<&ComponentConfig>, _: ()) -> CuResult<Self> {
        FailOn::from_config(config).map(Self)
    }

    fn process(
        &mut self,
        ctx: &CuContext,
        input: &Self::Input<'_>,
        output: &mut Self::Output<'_>,
    ) -> CuResult<()> {
        self.0.check(ctx)?;
        if let Some(value) = input.payload() {
            output.set_payload(*value);
        }
        Ok(())
    }
}

#[derive(Reflect)]
struct Sink(FailOn);
impl Freezable for Sink {}
impl CuSinkTask for Sink {
    type Resources<'r> = ();
    type Input<'m> = input_msg!(u32);

    fn new(config: Option<&ComponentConfig>, _: ()) -> CuResult<Self> {
        FailOn::from_config(config).map(Self)
    }

    fn process(&mut self, ctx: &CuContext, _: &Self::Input<'_>) -> CuResult<()> {
        self.0.check(ctx)
    }
}

#[derive(Reflect)]
struct CountingSink;
impl Freezable for CountingSink {}
impl CuSinkTask for CountingSink {
    type Resources<'r> = ();
    type Input<'m> = input_msg!(u32);

    fn new(_: Option<&ComponentConfig>, _: ()) -> CuResult<Self> {
        Ok(Self)
    }

    fn process(&mut self, ctx: &CuContext, input: &Self::Input<'_>) -> CuResult<()> {
        assert_eq!(input.payload().copied(), Some(ctx.cl_id() as u32));
        assert_eq!(SUNK.fetch_add(1, Ordering::Relaxed), ctx.cl_id());
        Ok(())
    }
}

/// Ends the run on a task error. An injected panic would also reach shuttle's panic
/// hook, which reports a failing schedule even though the worker catches the panic.
struct ShutdownOnError;
impl CuMonitor for ShutdownOnError {
    fn new(_: CuMonitoringMetadata, _: CuMonitoringRuntime) -> CuResult<Self> {
        Ok(Self)
    }

    fn process_copperlist(&self, _: &CuContext, _: CopperListView<'_>) -> CuResult<()> {
        Ok(())
    }

    fn process_error(&self, _: ComponentId, _: CuComponentState, _: &CuError) -> Decision {
        Decision::Shutdown
    }
}

/// Checks that `result` is the error of the lowest failed CopperList, `clid`.
fn assert_failed_on(clid: u64, result: CuResult<CuRunExit>) {
    let error = result.expect_err("a task failure ends the run").to_string();
    let expected = format!("injected on CopperList {clid}");
    assert!(error.contains(&expected), "{expected}: {error}");
}

mod pipeline {
    use super::*;

    #[copper_runtime(config = "tests/parallel_shuttle_pipeline.ron")]
    struct App {}

    /// The source fails on CopperList 1 and the sink on CopperList 0, in any order.
    pub(super) fn run_until_failure() {
        let mut app = App::builder().build().unwrap().start().unwrap();
        assert_failed_on(0, app.run_until(|| false));
    }
}

mod explicit {
    use super::*;

    #[copper_runtime(config = "tests/parallel_shuttle_explicit.ron")]
    struct App {}

    /// The source fails on CopperList 1, before the same worker runs the sink on
    /// CopperList 0.
    pub(super) fn run_until_failure() {
        let mut app = App::builder().build().unwrap().start().unwrap();
        assert_failed_on(1, app.run_until(|| false));
    }
}

mod cycle {
    use super::*;

    #[copper_runtime(config = "tests/parallel_shuttle_cycle.ron")]
    struct App {}

    /// The filter fails on CopperList 1. If that stops admission before CopperList 2, the
    /// other worker still owes the sink on CopperList 0.
    pub(super) fn run_until_failure() {
        let mut app = App::builder().build().unwrap().start().unwrap();
        assert_failed_on(1, app.run_until(|| false));
    }
}

mod healthy {
    use super::*;

    #[copper_runtime(config = "tests/parallel_shuttle_healthy.ron")]
    struct App {}

    pub(super) fn run_to_completion() {
        SUNK.store(0, Ordering::Relaxed);
        let mut app = App::builder().build().unwrap().start().unwrap();
        app.run_until(|| SUNK.load(Ordering::Relaxed) >= COPPERLISTS)
            .unwrap();
        app.stop().unwrap();
        assert!(SUNK.load(Ordering::Relaxed) >= COPPERLISTS);
    }
}

// These runs hung when a step that an older CopperList needs never ran after the failure.
// Shuttle reports a hang as a deadlock.

#[test]
fn two_failed_workers_end_the_run() {
    shuttle::check_random(pipeline::run_until_failure, ITERATIONS);
    shuttle::check_pct(pipeline::run_until_failure, ITERATIONS, PCT_DEPTH);
}

#[test]
fn failed_worker_finishes_older_copperlist() {
    shuttle::check_random(explicit::run_until_failure, ITERATIONS);
    shuttle::check_pct(explicit::run_until_failure, ITERATIONS, PCT_DEPTH);
}

#[test]
fn healthy_worker_finishes_older_copperlist() {
    shuttle::check_random(cycle::run_until_failure, ITERATIONS);
    shuttle::check_pct(cycle::run_until_failure, ITERATIONS, PCT_DEPTH);
}

// One test: both schedulers share the counter of the sink.
#[test]
fn healthy_run_completes() {
    shuttle::check_random(healthy::run_to_completion, ITERATIONS);
    shuttle::check_pct(healthy::run_to_completion, ITERATIONS, PCT_DEPTH);
}
