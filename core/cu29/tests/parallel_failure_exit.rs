//! A run with a failed task ends: it commits the CopperLists before the lowest failed one
//! and returns that one's error.
//!
//! These runs hung when a step that an older CopperList needs never ran after the failure.
//! `parallel_shuttle.rs` explores more orders of the first three.
#![cfg(all(feature = "parallel-rt", not(feature = "static-config")))]

use cu29::app::CuRunExit;
use cu29::prelude::*;
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

/// Each run also calibrates a clock, which takes about 45 ms.
const RUNS: usize = 10;
const RUN_LIMIT: Duration = Duration::from_secs(10);
/// Slow enough for a failure to stop admission before the next CopperList is launched.
const RATE_TARGET_HZ: u64 = 20;

/// The tests share [`SUNK`].
static ONE_TEST: Mutex<()> = Mutex::new(());
/// CopperLists that the sink of the current run processed.
static SUNK: Mutex<Vec<u64>> = Mutex::new(Vec::new());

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

    fn process(&mut self, ctx: &CuContext, input: &Self::Input<'_>) -> CuResult<()> {
        self.0.check(ctx)?;
        assert_eq!(input.payload().copied(), Some(ctx.cl_id() as u32));
        SUNK.lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(ctx.cl_id());
        Ok(())
    }
}

/// Ends the run on a task error.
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

    pub(super) fn run() -> CuResult<CuRunExit> {
        App::builder().build()?.start()?.run_until(|| false)
    }
}

mod explicit {
    use super::*;

    #[copper_runtime(config = "tests/parallel_shuttle_explicit.ron")]
    struct App {}

    pub(super) fn run() -> CuResult<CuRunExit> {
        App::builder().build()?.start()?.run_until(|| false)
    }
}

mod cycle {
    use super::*;

    #[copper_runtime(config = "tests/parallel_shuttle_cycle.ron")]
    struct App {}

    fn run_with_failure_on(clid: u64) -> CuResult<CuRunExit> {
        let mut config = CuConfig::deserialize_ron(&App::original_config())?;
        let runtime = config.runtime.as_mut();
        runtime.expect("runtime settings").rate_target_hz = Some(RATE_TARGET_HZ);
        let graph = config.get_graph_mut(None)?;
        let filter = graph.get_node_id_by_name("filter").expect("the filter");
        let filter = graph.get_node_mut(filter).expect("the filter");
        filter.set_param("fail_on", clid);
        App::builder()
            .with_config(config)
            .build()?
            .start()?
            .run_until(|| false)
    }

    pub(super) fn run_with_failure_on_middle() -> CuResult<CuRunExit> {
        run_with_failure_on(1)
    }

    pub(super) fn run_with_failure_on_last() -> CuResult<CuRunExit> {
        run_with_failure_on(2)
    }
}

/// Checks that `run` ends with the error of CopperList `failed`, after the sink processed
/// exactly the CopperLists before it. A run that hangs keeps its thread, which the end of the
/// test process stops.
fn assert_fails_on(failed: u64, run: fn() -> CuResult<CuRunExit>) {
    let _one_test = ONE_TEST.lock().unwrap_or_else(PoisonError::into_inner);
    for attempt in 0..RUNS {
        SUNK.lock().unwrap_or_else(PoisonError::into_inner).clear();
        let (sender, receiver) = channel();
        std::thread::spawn(move || sender.send(run()));
        let result = match receiver.recv_timeout(RUN_LIMIT) {
            Ok(result) => result,
            Err(RecvTimeoutError::Timeout) => {
                panic!("run {attempt} hangs: it has not ended after {RUN_LIMIT:?}")
            }
            Err(RecvTimeoutError::Disconnected) => panic!("run {attempt} panicked"),
        };
        let error = result.expect_err("a failed task ends the run").to_string();
        let expected = format!("injected on CopperList {failed}");
        assert!(error.contains(&expected), "{expected}: {error}");
        let sunk = SUNK.lock().unwrap_or_else(PoisonError::into_inner);
        assert_eq!(*sunk, (0..failed).collect::<Vec<_>>(), "run {attempt}");
    }
}

/// The source fails on CopperList 1 and the sink on CopperList 0, in any order.
#[test]
fn two_failed_workers_end_the_run() {
    assert_fails_on(0, pipeline::run);
}

/// The worker that fails on CopperList 1 still owes the sink on CopperList 0.
#[test]
fn failed_worker_finishes_older_copperlist() {
    assert_fails_on(1, explicit::run);
}

/// The filter fails on CopperList 1 before CopperList 2 is launched. The other worker still
/// owes the sink on CopperList 0, after its source step on CopperList 2.
#[test]
fn healthy_worker_finishes_older_copperlist() {
    assert_fails_on(1, cycle::run_with_failure_on_middle);
}

/// The whole cycle is launched before the filter fails on its last CopperList.
#[test]
fn failure_on_the_last_copperlist_of_a_cycle_ends_the_run() {
    assert_fails_on(2, cycle::run_with_failure_on_last);
}
