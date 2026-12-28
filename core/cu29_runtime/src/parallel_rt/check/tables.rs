//! What the checker reads from a schedule.

use super::Capacity;
use super::Window;
use crate::parallel_rt::ParallelSchedule;
use crate::parallel_rt::ParallelStep;
use crate::parallel_rt::WorkerCompletion;
use crate::parallel_rt::WorkerStep;
use crate::planner::CuPlanPlacement;
use crate::planner::DistributedSchedule;
use crate::planner::ScheduledStep;
use crate::planner::StepPrecedence;
use alloc::format;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::string::ToString;
use alloc::vec;
use alloc::vec::Vec;
use cu29_traits::CuError;
use cu29_traits::CuResult;

/// The window that [`Window::Automatic`] scales to. With three, a schedule of four workers
/// exceeds the default state budget as soon as a run can fail.
const AUTOMATIC_WINDOW: usize = 2;

/// One schedule: the tables the generated code runs from, then the facts that the
/// properties compare against. The second group is not derived from the first, so a
/// wrong wait or completion entry shows up as a violation.
#[derive(Clone, Debug)]
pub(super) struct ScheduleTables<'a> {
    pub(super) worker_ids: Vec<String>,
    pub(super) stage_labels: Vec<Rc<str>>,
    /// Per worker and step: the stage to run.
    pub(super) stages: Vec<Vec<usize>>,
    pub(super) steps: Vec<Vec<WorkerStep<'a>>>,
    pub(super) completion: Vec<Vec<WorkerCompletion>>,
    pub(super) copperlists_per_cycle: u32,
    pub(super) max_in_flight: usize,
    pub(super) storage_slots: usize,
    pub(super) reservation_horizon: usize,
    pub(super) async_output: bool,
    /// `None` when the schedule does not tell.
    pub(super) rate_limited: Option<bool>,

    /// Per worker and step: every declared dependency, those within a worker included.
    pub(super) precedences: Vec<Vec<Vec<StepPrecedence>>>,
    /// Per CopperList of a cycle: the last step of each worker that takes part in it.
    pub(super) last_steps: Vec<Vec<(usize, u64)>>,

    /// Per stage: whether an injected failure can hit it. A test that is about one failure
    /// rules out the others.
    pub(super) fallible: Vec<bool>,
}

impl<'a> ScheduleTables<'a> {
    /// `steps` are the [`DistributedSchedule::worker_steps`] of `schedule`.
    pub(super) fn from_distributed(
        schedule: &DistributedSchedule,
        steps: &'a [Vec<ScheduledStep>],
    ) -> CuResult<Self> {
        let plan = &schedule.plan;
        if plan
            .workers
            .iter()
            .any(|worker| worker.placement == CuPlanPlacement::Main)
        {
            return Err(CuError::from(
                "The schedule runs on the main thread, not in the parallel runtime",
            ));
        }
        crate::planner::validate_copperlist_capacity(
            plan.max_in_flight as usize,
            schedule.reservation_horizon,
            0,
            schedule.storage_slots,
        )?;

        let declared = schedule.declared_order()?;
        let worker_length = |worker: usize| schedule.worker_lengths[worker];
        Ok(Self {
            worker_ids: plan
                .workers
                .iter()
                .map(|worker| worker.id.to_string())
                .collect(),
            stage_labels: (0..schedule.stages)
                .map(|stage| stage.to_string().into())
                .collect(),
            stages: steps
                .iter()
                .map(|steps| steps.iter().map(|step| step.stage).collect())
                .collect(),
            steps: steps
                .iter()
                .enumerate()
                .map(|(worker, steps)| {
                    steps
                        .iter()
                        .map(|step| {
                            WorkerStep::from_scheduled(
                                step,
                                worker,
                                worker_length(worker),
                                u64::from(plan.copperlists_per_cycle),
                            )
                        })
                        .collect()
                })
                .collect(),
            completion: schedule
                .completion
                .iter()
                .map(|entries| {
                    entries
                        .iter()
                        .map(|&(worker, progress)| WorkerCompletion {
                            worker,
                            worker_length: worker_length(worker),
                            progress,
                        })
                        .collect()
                })
                .collect(),
            copperlists_per_cycle: plan.copperlists_per_cycle,
            max_in_flight: plan.max_in_flight as usize,
            storage_slots: schedule.storage_slots,
            reservation_horizon: schedule.reservation_horizon,
            async_output: schedule.async_output,
            rate_limited: None,
            precedences: declared.precedences,
            last_steps: declared.last_steps,
            fallible: vec![true; schedule.stages],
        })
    }
}

impl ScheduleTables<'_> {
    pub(super) fn capacity(&self) -> Capacity {
        Capacity {
            max_in_flight: self.max_in_flight,
            storage_slots: self.storage_slots,
        }
    }

    /// The schedule with the window that `window` asks for in a run of `copperlists`. The
    /// module documentation of the check tells what a smaller window keeps.
    pub(super) fn with_window(&self, window: Window, copperlists: u64) -> CuResult<Self> {
        let built = self.max_in_flight;
        let smallest = self.copperlists_per_cycle as usize;
        let max_in_flight = match window {
            Window::AsBuilt => built,
            Window::Automatic if copperlists > built as u64 => built,
            Window::Automatic => smallest.max(AUTOMATIC_WINDOW).min(built),
            Window::Scaled(size) if (smallest..=built).contains(&size) => size,
            Window::Scaled(size) => {
                return Err(CuError::from(format!(
                    "A window of {size} CopperLists is not between the {smallest} of a cycle and \
                     the {built} of the build"
                )));
            }
        };
        let mut tables = self.clone();
        if max_in_flight < built {
            let spare = self
                .storage_slots
                .checked_sub(built + self.reservation_horizon)
                .ok_or_else(|| CuError::from("The schedule has less storage than it needs"))?;
            tables.max_in_flight = max_in_flight;
            tables.storage_slots = max_in_flight + self.reservation_horizon + spare.min(1);
        }
        Ok(tables)
    }
}

impl ScheduleTables<'static> {
    /// The tables of a schedule that is compiled into an application.
    pub(super) fn from_compiled(schedule: &ParallelSchedule) -> Self {
        fn per_step<T>(
            schedule: &ParallelSchedule,
            value: impl Fn(&ParallelStep) -> T,
        ) -> Vec<Vec<T>> {
            schedule
                .workers
                .iter()
                .map(|worker| worker.steps.iter().map(&value).collect())
                .collect()
        }
        Self {
            worker_ids: schedule
                .workers
                .iter()
                .map(|worker| worker.id.to_string())
                .collect(),
            stage_labels: schedule
                .stages
                .iter()
                .map(|stage| stage.label.into())
                .collect(),
            stages: per_step(schedule, |step| step.stage),
            steps: per_step(schedule, |step| step.coordination),
            completion: schedule
                .completion
                .iter()
                .map(|entries| entries.to_vec())
                .collect(),
            copperlists_per_cycle: schedule.copperlists_per_cycle,
            max_in_flight: schedule.max_in_flight,
            storage_slots: schedule.storage_slots,
            reservation_horizon: schedule.reservation_horizon,
            async_output: schedule.async_output,
            rate_limited: Some(schedule.rate_limited),
            precedences: per_step(schedule, |step| step.precedences.to_vec()),
            last_steps: schedule
                .last_steps
                .iter()
                .map(|entries| entries.to_vec())
                .collect(),
            fallible: vec![true; schedule.stages.len()],
        }
    }
}
