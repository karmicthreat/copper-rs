//! Build-time coordination derived from a validated worker schedule.

use super::AssembledPlan;
use super::CuPlanPlacement;
use super::LaneOccurrence;
use super::LanePlan;
use super::LaneWorker;
use crate::curuntime::CuExecutionLoop;
use crate::curuntime::CuExecutionStep;
use crate::curuntime::CuExecutionUnit;
use crate::curuntime::CuStepPhase;
use alloc::collections::BTreeMap;
use alloc::collections::BTreeSet;
use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use cu29_traits::CuError;
use cu29_traits::CuResult;

/// A resolved periodic schedule. All analysis and allocation happen at build time.
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct DistributedSchedule {
    pub plan: LanePlan,
    pub storage_slots: usize,
    pub reservation_horizon: usize,
    pub async_output: bool,
    pub stage_of_step: Vec<Option<usize>>,
    pub stages: usize,
    pub base_of: Vec<Option<usize>>,
    pub previous_phase: Vec<Option<usize>>,
    pub dependencies: Vec<(usize, usize, u32)>,
    pub reference_dependencies: Vec<(usize, usize, u32)>,
    pub owner: Vec<usize>,
    pub finish_counts: Vec<u32>,
    pub publish: Vec<bool>,
    pub progress: Vec<u64>,
    pub worker_lengths: Vec<u64>,
    pub completion: Vec<Vec<(usize, u64)>>,
}

/// Progress of another worker that a step waits for.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StepWait {
    pub from_worker: usize,
    /// Progress of `from_worker` per cycle.
    pub from_length: u64,
    /// Progress of the awaited step within its cycle.
    pub from_progress: u64,
    /// How many cycles earlier the awaited step runs.
    pub lag: u64,
}

/// One executable step of a worker, the same in every cycle.
#[doc(hidden)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScheduledStep {
    /// Index of the generated stage to run.
    pub stage: usize,
    /// CopperList of the step within its cycle.
    pub copperlist_offset: u64,
    pub waits: Vec<StepWait>,
    /// Progress of the worker within its cycle once the step is done.
    pub progress: u64,
    /// Workers that wait for this step, in ascending order.
    pub dependent_workers: Vec<usize>,
    /// The step is the worker's last one for its CopperList.
    pub terminal: bool,
}

impl ScheduledStep {
    /// Whether another worker or the dispatcher waits for this step.
    pub fn publishes(&self) -> bool {
        !self.dependent_workers.is_empty() || self.terminal
    }
}

/// A step that has to be done before another one starts.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StepPrecedence {
    pub worker: usize,
    /// Index of the step in the worker's cycle.
    pub position: u64,
    /// How many cycles earlier the step runs.
    pub lag: u64,
}

/// What the plan demands from every run, for checks of the compiled coordination.
#[doc(hidden)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeclaredOrder {
    /// Per worker and step: every declared dependency, those within a worker included.
    pub precedences: Vec<Vec<Vec<StepPrecedence>>>,
    /// Per CopperList of a cycle: the last step of each worker that takes part in it.
    pub last_steps: Vec<Vec<(usize, u64)>>,
}

impl DistributedSchedule {
    /// Normalize a resolved serial or fixed worker plan without changing its order.
    pub fn from_assembled(assembled: &AssembledPlan) -> CuResult<Self> {
        let plan = assembled.lanes.clone().unwrap_or_else(|| LanePlan {
            copperlists_per_cycle: 1,
            max_in_flight: 1,
            occurrences: (0..assembled.execution.steps.len())
                .map(|step| LaneOccurrence {
                    step,
                    copperlist: 0,
                })
                .collect(),
            workers: vec![LaneWorker {
                id: "main".into(),
                placement: CuPlanPlacement::Main,
                occurrences: (0..assembled.execution.steps.len()).collect(),
            }],
            dispatcher: None,
            dependencies: Vec::new(),
        });
        let mut compiled = Self::compile(&plan, &assembled.execution)?;
        compiled.reservation_horizon = assembled.reservation_horizon;
        compiled.storage_slots = required_copperlists(
            plan.max_in_flight as usize,
            assembled.reservation_horizon,
            0,
        )?;
        Ok(compiled)
    }

    pub fn is_serial(&self) -> bool {
        self.plan.workers.len() == 1
            && self.plan.max_in_flight == 1
            && self.plan.copperlists_per_cycle == 1
            && self.plan.workers[0].placement == CuPlanPlacement::Main
    }

    pub fn isolate_outputs(&self) -> bool {
        self.plan.workers.len() > 1
    }

    pub fn slot_alignment(&self) -> usize {
        if self.is_serial() { 1 } else { 128 }
    }

    pub fn storage_reuse_slots(&self) -> usize {
        if self.async_output {
            self.storage_slots
        } else {
            self.plan.max_in_flight as usize + self.reservation_horizon
        }
    }

    pub fn with_async_output(mut self, enabled: bool) -> Self {
        self.async_output = enabled;
        self
    }

    pub fn with_storage_slots(mut self, slots: usize) -> CuResult<Self> {
        validate_copperlist_capacity(
            self.plan.max_in_flight as usize,
            self.reservation_horizon,
            usize::from(self.is_serial() && self.async_output),
            slots,
        )?;
        self.storage_slots = slots;
        Ok(self)
    }

    /// The executable steps of each worker, in execution order. Refine steps run in
    /// the stage of their base step.
    pub fn worker_steps(&self) -> CuResult<Vec<Vec<ScheduledStep>>> {
        self.plan
            .workers
            .iter()
            .map(|worker| {
                worker
                    .occurrences
                    .iter()
                    .filter(|&&index| self.base_of[index].is_none())
                    .map(|&index| self.scheduled_step(index))
                    .collect()
            })
            .collect()
    }

    fn scheduled_step(&self, index: usize) -> CuResult<ScheduledStep> {
        let occurrence = self.plan.occurrences[index];
        let stage = self.stage_of_step[occurrence.step]
            .ok_or_else(|| CuError::from("Executable occurrence has no generated stage"))?;
        let waits = self
            .dependencies
            .iter()
            .filter(|(_, to, _)| *to == index)
            .map(|&(from, _, lag)| {
                let from_worker = self.owner[from];
                StepWait {
                    from_worker,
                    from_length: self.worker_lengths[from_worker],
                    from_progress: self.progress[from],
                    lag: u64::from(lag),
                }
            })
            .collect();
        let dependent_workers: BTreeSet<usize> = self
            .dependencies
            .iter()
            .filter(|(from, _, _)| *from == index)
            .map(|&(_, to, _)| self.owner[to])
            .collect();
        Ok(ScheduledStep {
            stage,
            copperlist_offset: u64::from(occurrence.copperlist),
            waits,
            progress: self.progress[index],
            dependent_workers: dependent_workers.into_iter().collect(),
            terminal: self.finish_counts[index] != 0,
        })
    }

    /// The declared dependencies and the last steps by position in each worker's cycle.
    /// This reads the plan and its dependencies only. It leaves out `progress`,
    /// `finish_counts`, `completion` and the filtered `dependencies`, from which
    /// [`Self::worker_steps`] derives waits and publications.
    pub fn declared_order(&self) -> CuResult<DeclaredOrder> {
        let plan = &self.plan;
        let mut position_of = vec![None; plan.occurrences.len()];
        let mut last_steps = vec![Vec::new(); plan.copperlists_per_cycle as usize];
        let mut precedences = Vec::with_capacity(plan.workers.len());
        for (worker_index, worker) in plan.workers.iter().enumerate() {
            let mut steps = 0;
            for &index in &worker.occurrences {
                if self.base_of[index].is_some() {
                    continue;
                }
                position_of[index] = Some((worker_index, steps));
                let offset = plan.occurrences[index].copperlist as usize;
                let entries: &mut Vec<(usize, u64)> = &mut last_steps[offset];
                match entries.last_mut() {
                    Some((worker, last)) if *worker == worker_index => *last = steps,
                    _ => entries.push((worker_index, steps)),
                }
                steps += 1;
            }
            precedences.push(vec![Vec::new(); steps as usize]);
        }
        let position = |index: usize| {
            position_of[index].ok_or_else(|| {
                CuError::from(format!(
                    "Dependency on occurrence {index}, which no worker runs"
                ))
            })
        };
        for &(from, to, lag) in &self.reference_dependencies {
            let (worker, from_position) = position(from)?;
            let (to_worker, to_position) = position(to)?;
            precedences[to_worker][to_position as usize].push(StepPrecedence {
                worker,
                position: from_position,
                lag: u64::from(lag),
            });
        }
        Ok(DeclaredOrder {
            precedences,
            last_steps,
        })
    }

    /// Compile a structurally validated plan into executable coordination.
    pub fn compile(plan: &LanePlan, execution: &CuExecutionLoop) -> CuResult<Self> {
        let steps: Vec<&CuExecutionStep> = execution
            .steps
            .iter()
            .map(|unit| match unit {
                CuExecutionUnit::Step(step) => Ok(step.as_ref()),
                CuExecutionUnit::Loop(_) => Err(CuError::from(
                    "Execution loops are not supported by the worker executor",
                )),
            })
            .collect::<CuResult<_>>()?;
        if plan.workers.len() == 1
            && plan.max_in_flight == 1
            && plan.copperlists_per_cycle == 1
            && plan.workers[0].placement == CuPlanPlacement::Main
        {
            let count = plan.occurrences.len();
            let mut finish_counts = vec![0; count];
            if let Some(&last) = plan.workers[0].occurrences.last() {
                finish_counts[last] = count as u32;
            }
            return Ok(Self {
                reservation_horizon: 0,
                storage_slots: 1,
                async_output: false,
                plan: plan.clone(),
                stage_of_step: (0..steps.len()).map(Some).collect(),
                stages: steps.len(),
                base_of: vec![None; count],
                previous_phase: vec![None; count],
                dependencies: Vec::new(),
                reference_dependencies: Vec::new(),
                owner: vec![0; count],
                finish_counts,
                publish: vec![false; count],
                progress: (1..=count as u64).collect(),
                worker_lengths: vec![count as u64],
                completion: vec![vec![(0, count as u64)]],
            });
        }

        let mut stage_of_step = Vec::with_capacity(steps.len());
        let mut next_stage = 0usize;
        for step in &steps {
            if step.phase == CuStepPhase::AnytimeRefine {
                stage_of_step.push(None);
            } else {
                stage_of_step.push(Some(next_stage));
                next_stage += 1;
            }
        }
        let occurrences = &plan.occurrences;
        let occurrence_at = |step: usize, copperlist: u32| {
            occurrences.iter().position(|occurrence| {
                occurrence.step == step && occurrence.copperlist == copperlist
            })
        };
        let mut base_of = vec![None; occurrences.len()];
        let mut previous_phase = vec![None; occurrences.len()];
        for (index, occurrence) in occurrences.iter().enumerate() {
            let step = steps[occurrence.step];
            if step.phase != CuStepPhase::AnytimeRefine {
                continue;
            }
            let base_step = (0..occurrence.step).rev().find(|&candidate| {
                steps[candidate].node_id == step.node_id
                    && steps[candidate].phase == CuStepPhase::AnytimeBase
            });
            let previous_step = (0..occurrence.step)
                .rev()
                .find(|&candidate| steps[candidate].node_id == step.node_id);
            let (Some(base_step), Some(previous_step)) = (base_step, previous_step) else {
                return Err(CuError::from(format!(
                    "Worker executor: refine step of task '{}' has no base step",
                    step.node.get_id()
                )));
            };
            base_of[index] = occurrence_at(base_step, occurrence.copperlist);
            previous_phase[index] = occurrence_at(previous_step, occurrence.copperlist);
        }

        let resolve = |index: usize| base_of[index].unwrap_or(index);
        let mut dependencies = Vec::new();
        for edge in &plan.dependencies {
            let (from, to, lag) = (edge.from as usize, edge.to as usize, edge.cycle_lag);
            if base_of[to].is_some() {
                if previous_phase[to] == Some(from) && lag == 0 {
                    continue;
                }
                let occurrence = occurrences[to];
                return Err(CuError::from(format!(
                    "Worker executor: refine step of task '{}' (CL {}) may only depend on its previous phase",
                    steps[occurrence.step].node.get_id(),
                    occurrence.copperlist
                )));
            }
            dependencies.push((resolve(from), to, lag));
        }

        let mut owner = vec![usize::MAX; occurrences.len()];
        let mut finish_counts = vec![0u32; occurrences.len()];
        for (worker_id, worker) in plan.workers.iter().enumerate() {
            let mut last_and_count = BTreeMap::new();
            for &index in &worker.occurrences {
                owner[index] = worker_id;
                if base_of[index].is_none() {
                    let entry = last_and_count
                        .entry(occurrences[index].copperlist)
                        .or_insert((index, 0u32));
                    entry.0 = index;
                    entry.1 += 1;
                }
            }
            for (_, (last, count)) in last_and_count {
                finish_counts[last] = count;
            }
        }
        let reference_dependencies = dependencies.clone();
        dependencies.retain(|&(from, to, _)| owner[from] != owner[to]);
        let mut publish = vec![false; occurrences.len()];
        for &(from, _, _) in &dependencies {
            publish[from] = true;
        }
        for worker in &plan.workers {
            let mut previous = None;
            for &index in &worker.occurrences {
                if base_of[index].is_some() && previous_phase[index] != previous {
                    return Err(CuError::from(format!(
                        "Worker executor: refine step of task '{}' (CL {}) must directly follow its previous phase on worker '{}'",
                        steps[occurrences[index].step].node.get_id(),
                        occurrences[index].copperlist,
                        worker.id
                    )));
                }
                previous = Some(index);
            }
        }

        let mut progress = vec![0; occurrences.len()];
        let mut worker_lengths = vec![0; plan.workers.len()];
        let mut completion = vec![Vec::new(); plan.copperlists_per_cycle as usize];
        for (worker_id, worker) in plan.workers.iter().enumerate() {
            for &index in &worker.occurrences {
                if base_of[index].is_none() {
                    worker_lengths[worker_id] += 1;
                    progress[index] = worker_lengths[worker_id];
                    if finish_counts[index] != 0 {
                        completion[occurrences[index].copperlist as usize]
                            .push((worker_id, progress[index]));
                    }
                }
            }
        }
        Ok(Self {
            reservation_horizon: 0,
            storage_slots: plan.max_in_flight as usize,
            async_output: false,
            plan: plan.clone(),
            stage_of_step,
            stages: next_stage,
            base_of,
            previous_phase,
            dependencies,
            reference_dependencies,
            owner,
            finish_counts,
            publish,
            progress,
            worker_lengths,
            completion,
        })
    }
}

/// Fixed execution, reservation, and output storage for a mission.
pub(crate) fn required_copperlists(
    window: usize,
    horizon: usize,
    retained: usize,
) -> CuResult<usize> {
    window
        .checked_add(horizon)
        .and_then(|slots| slots.checked_add(retained))
        .ok_or_else(|| CuError::from("CopperList storage budget overflow"))
}

#[doc(hidden)]
pub fn validate_copperlist_capacity(
    window: usize,
    horizon: usize,
    retained: usize,
    capacity: usize,
) -> CuResult<()> {
    let needed = required_copperlists(window, horizon, retained)?;
    if needed > capacity {
        return Err(CuError::from(format!(
            "Admission window {window}, lookahead {horizon} and {retained} output slots require {needed} CopperLists, but only {capacity} are configured"
        )));
    }
    Ok(())
}
