//! Runs the generated parallel runtime under the shuttle concurrency tester.
//!
//! `RUSTFLAGS="--cfg cu_shuttle"` selects shuttle's threads and atomics in place of
//! the `std` ones. No configuration here sets `rate_target_hz`: shuttle does not
//! model time, so a timed park never times out.
#![cfg(all(cu_shuttle, feature = "parallel-rt"))]

use cu29::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering};

// Building the app calibrates its clock, which sleeps about 45 ms per iteration.
const HEALTHY_ITERATIONS: usize = 200;
/// A search stops at the first hang.
const HANG_ITERATIONS: usize = 1_000;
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
            return Err(CuError::from("injected failure"));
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

mod pipeline {
    use super::*;

    #[copper_runtime(config = "tests/parallel_shuttle_pipeline.ron")]
    struct App {}

    /// The source fails on CopperList 1 and the sink on CopperList 0.
    pub(super) fn run_until_failure() {
        let mut app = App::builder().build().unwrap().start().unwrap();
        app.run_until(|| false)
            .expect_err("a task failure ends the run");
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
        app.run_until(|| false)
            .expect_err("a task failure ends the run");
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
        app.run_until(|| false)
            .expect_err("a task failure ends the run");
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

// The `known_hang` tests pass while the runtime still has the hang. When it is
// fixed they fail: remove `should_panic` and keep the checks.
//
// The main thread runs the dispatcher. It is the only blocked task because the
// workers have already exited.

#[test]
#[should_panic(expected = "deadlock! blocked tasks: [main-thread (task main-thread(0))]")]
fn known_hang_two_failed_workers_random() {
    shuttle::check_random(pipeline::run_until_failure, HANG_ITERATIONS);
}

#[test]
#[should_panic(expected = "deadlock! blocked tasks: [main-thread (task main-thread(0))]")]
fn known_hang_two_failed_workers_pct() {
    shuttle::check_pct(pipeline::run_until_failure, HANG_ITERATIONS, PCT_DEPTH);
}

#[test]
#[should_panic(expected = "deadlock! blocked tasks: [main-thread (task main-thread(0))]")]
fn known_hang_failed_worker_owns_older_copperlist() {
    shuttle::check_random(explicit::run_until_failure, HANG_ITERATIONS);
}

#[test]
#[should_panic(expected = "deadlock! blocked tasks: [main-thread (task main-thread(0))]")]
fn known_hang_healthy_worker_owns_older_copperlist_random() {
    shuttle::check_random(cycle::run_until_failure, HANG_ITERATIONS);
}

#[test]
#[should_panic(expected = "deadlock! blocked tasks: [main-thread (task main-thread(0))]")]
fn known_hang_healthy_worker_owns_older_copperlist_pct() {
    shuttle::check_pct(cycle::run_until_failure, HANG_ITERATIONS, PCT_DEPTH);
}

// One test: both schedulers share the counter of the sink.
#[test]
fn healthy_run_completes() {
    shuttle::check_random(healthy::run_to_completion, HEALTHY_ITERATIONS);
    shuttle::check_pct(healthy::run_to_completion, HEALTHY_ITERATIONS, PCT_DEPTH);
}
