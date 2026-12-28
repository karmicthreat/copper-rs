//! Breadth-first search over the states of a run.
//!
//! A state is the shared state and the state of each thread. Each part is stored once
//! and a state is the indices of its parts. A transition of a thread depends on its own
//! part and the shared part only, so its result is kept and reused in every state that
//! has both.

use super::Capacity;
use super::CheckOptions;
use super::CheckReport;
use super::RateLimit;
use super::Reached;
use super::ScheduleLogic;
use super::Violation;
use super::ViolationKind;
use super::model::Deadline;
use super::model::Dispatcher;
use super::model::Finding;
use super::model::Setup;
use super::model::Shared;
use super::model::Transition;
use super::model::Worker;
use super::model::describe_dispatcher;
use super::model::describe_worker;
use super::model::dispatcher_step;
use super::model::output_step;
use super::model::outside_step;
use super::model::worker_step;
use super::replay::Choices;
use super::tables::ScheduleTables;
use alloc::format;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::string::ToString;
use alloc::vec;
use alloc::vec::Vec;
use core::hash::Hash;
use core::ops::Range;
use cu29_traits::CuError;
use cu29_traits::CuResult;
use std::collections::HashMap;

const NONE: u32 = u32::MAX;

fn index_u32(index: usize) -> CuResult<u32> {
    u32::try_from(index)
        .ok()
        .filter(|&index| index != NONE)
        .ok_or_else(|| CuError::from("The schedule check ran out of state indices"))
}

/// Distinct values and their indices.
struct Interner<T> {
    values: Vec<Rc<T>>,
    indices: HashMap<Rc<T>, u32>,
}

impl<T: Hash + Eq> Interner<T> {
    fn new() -> Self {
        Self {
            values: Vec::new(),
            indices: HashMap::new(),
        }
    }

    fn insert(&mut self, value: T) -> CuResult<u32> {
        if let Some(&index) = self.indices.get(&value) {
            return Ok(index);
        }
        let index = index_u32(self.values.len())?;
        let value = Rc::new(value);
        self.values.push(Rc::clone(&value));
        self.indices.insert(value, index);
        Ok(index)
    }

    fn get(&self, index: u32) -> Rc<T> {
        Rc::clone(&self.values[index as usize])
    }
}

/// Distinct states, each `width` part indices, in insertion order.
struct StateSet {
    width: usize,
    parts: Vec<u32>,
    /// Open addressing over state indices. The length is a power of two.
    buckets: Vec<u32>,
}

impl StateSet {
    fn new(width: usize) -> Self {
        Self {
            width,
            parts: Vec::new(),
            buckets: vec![NONE; 1 << 12],
        }
    }

    fn len(&self) -> usize {
        self.parts.len() / self.width
    }

    fn get(&self, state: usize) -> &[u32] {
        &self.parts[state * self.width..(state + 1) * self.width]
    }

    /// The bucket that holds `parts`, or the empty one where it belongs.
    fn bucket(&self, parts: &[u32]) -> usize {
        let mut hash = 0u64;
        for &part in parts {
            hash = (hash.rotate_left(23) ^ u64::from(part)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
        let mask = self.buckets.len() - 1;
        let mut bucket = (hash >> 32) as usize & mask;
        while self.buckets[bucket] != NONE && self.get(self.buckets[bucket] as usize) != parts {
            bucket = (bucket + 1) & mask;
        }
        bucket
    }

    /// Returns the index of the state and whether it is new.
    fn insert(&mut self, parts: &[u32]) -> CuResult<(u32, bool)> {
        let bucket = self.bucket(parts);
        if self.buckets[bucket] != NONE {
            return Ok((self.buckets[bucket], false));
        }
        let state = index_u32(self.len())?;
        self.buckets[bucket] = state;
        self.parts.extend_from_slice(parts);
        if self.len() * 2 > self.buckets.len() {
            self.buckets = vec![NONE; self.buckets.len() * 2];
            for state in 0..self.len() {
                let bucket = self.bucket(self.get(state));
                self.buckets[bucket] = state as u32;
            }
        }
        Ok((state, true))
    }
}

/// Position of a thread's part within a state. The shared part is first.
const SHARED: usize = 0;
const DISPATCHER: usize = 1;
const FIRST_WORKER: usize = 2;

/// Code outside the runtime that runs on the dispatcher's thread. It has no part of its
/// own: see [`part_of`].
const OUTSIDE: usize = usize::MAX;

/// Position of the part that a transition of `thread` depends on, besides the shared one.
fn part_of(thread: usize) -> usize {
    if thread == OUTSIDE {
        DISPATCHER
    } else {
        thread
    }
}

/// A result of a thread's transition.
#[derive(Clone)]
struct Successor {
    part: u32,
    shared: u32,
}

struct Explorer<'a, L> {
    setup: Setup<'a>,
    shared: Interner<Shared>,
    dispatchers: Interner<Dispatcher>,
    workers: Vec<Interner<Worker>>,
    states: StateSet,
    /// The state from which each state was first reached.
    parents: Vec<u32>,
    /// Range in `successors` per thread, its part and the shared part.
    known: HashMap<(usize, u32, u32), Range<usize>>,
    successors: Vec<Successor>,
    /// Successor states in the order of the states they leave.
    edges: Vec<u32>,
    /// End of each explored state's range in `edges`.
    edge_ends: Vec<usize>,
    reached: Reached,
    logic: core::marker::PhantomData<L>,
}

/// The transitions of one thread from one state.
enum Expansion {
    /// Range in [`Explorer::successors`].
    Successors(Range<usize>),
    /// One of them breaks a property. Its calls are attached.
    Violated(Finding, Vec<String>),
}

/// A thread's transition with its parts stored.
struct Stored {
    successor: Option<Successor>,
    finding: Option<Finding>,
    pending: Option<super::Call>,
    log: Vec<String>,
    reached: Reached,
}

/// What the options of a check come down to for one schedule.
pub(super) struct Bounds<'a> {
    /// With the window of the check.
    pub(super) tables: ScheduleTables<'a>,
    /// [`RateLimit::Configured`] is resolved.
    pub(super) options: CheckOptions,
    /// The launch bound in whole cycles.
    pub(super) copperlists: u64,
    built_capacity: Capacity,
}

impl<'a> Bounds<'a> {
    pub(super) fn new(tables: &ScheduleTables<'a>, options: &CheckOptions) -> CuResult<Self> {
        let options = CheckOptions {
            rate_limit: match (options.rate_limit, tables.rate_limited) {
                (RateLimit::Configured, None) => RateLimit::Both,
                (RateLimit::Configured, Some(true)) => RateLimit::On,
                (RateLimit::Configured, Some(false)) => RateLimit::Off,
                (rate_limit, _) => rate_limit,
            },
            ..options.clone()
        };
        let per_cycle = u64::from(tables.copperlists_per_cycle);
        let copperlists = options.copperlists.max(1).div_ceil(per_cycle) * per_cycle;
        Ok(Self {
            tables: tables.with_window(options.window, copperlists)?,
            options,
            copperlists,
            built_capacity: tables.capacity(),
        })
    }
}

pub(super) fn explore<L: ScheduleLogic>(
    tables: &ScheduleTables<'_>,
    options: &CheckOptions,
) -> CuResult<CheckReport> {
    explore_within::<L>(&Bounds::new(tables, options)?)
}

pub(super) fn explore_within<L: ScheduleLogic>(bounds: &Bounds<'_>) -> CuResult<CheckReport> {
    let &Bounds {
        ref tables,
        ref options,
        copperlists,
        built_capacity,
    } = bounds;
    let setup = Setup {
        tables,
        options,
        copperlists,
    };
    let threads = FIRST_WORKER + tables.steps.len() + usize::from(tables.async_output);
    let mut explorer = Explorer::<L> {
        setup,
        shared: Interner::new(),
        dispatchers: Interner::new(),
        workers: tables.steps.iter().map(|_| Interner::new()).collect(),
        states: StateSet::new(threads),
        parents: Vec::new(),
        known: HashMap::new(),
        successors: Vec::new(),
        edges: Vec::new(),
        edge_ends: Vec::new(),
        reached: Reached::default(),
        logic: core::marker::PhantomData,
    };
    let (complete, violation) = explorer.run()?;
    Ok(CheckReport {
        complete,
        states: explorer.states.len(),
        transitions: explorer.edges.len(),
        copperlists,
        options: options.clone(),
        async_output: tables.async_output,
        capacity: tables.capacity(),
        built_capacity,
        reached: explorer.reached,
        violation,
    })
}

impl<L: ScheduleLogic> Explorer<'_, L> {
    /// The threads that can have a transition in a state of `width` parts.
    fn threads(&self, width: usize) -> impl Iterator<Item = usize> + use<L> {
        (DISPATCHER..width).chain(self.setup.options.outside_parks.then_some(OUTSIDE))
    }

    fn add_initial_states(&mut self) -> CuResult<()> {
        let deadlines: &[Deadline] = match self.setup.options.rate_limit {
            RateLimit::Off => &[Deadline::Unlimited],
            RateLimit::On => &[Deadline::Ahead],
            RateLimit::Both | RateLimit::Configured => &[Deadline::Unlimited, Deadline::Ahead],
        };
        let mut parts = vec![0; self.states.width];
        parts[SHARED] = self.shared.insert(self.setup.initial_shared())?;
        for (worker, part) in self.workers.iter_mut().zip(&mut parts[FIRST_WORKER..]) {
            *part = worker.insert(Worker::Starting)?;
        }
        for &deadline in deadlines {
            let dispatcher = self.setup.initial_dispatcher(deadline);
            parts[DISPATCHER] = self.dispatchers.insert(dispatcher)?;
            self.states.insert(&parts)?;
            self.parents.push(NONE);
        }
        Ok(())
    }

    /// Runs the search and returns whether it covered every state, with the first
    /// violation. The search order makes its trace a shortest one.
    fn run(&mut self) -> CuResult<(bool, Option<Violation>)> {
        self.add_initial_states()?;
        let mut state = 0;
        while state < self.states.len() {
            if self.states.len() > self.setup.options.max_states {
                return Ok((false, None));
            }
            let parts = self.states.get(state).to_vec();
            let edges = self.edges.len();
            for thread in self.threads(parts.len()) {
                match self.thread_successors(thread, &parts)? {
                    Expansion::Successors(range) => {
                        for index in range {
                            let successor = self.successors[index].clone();
                            let mut next = parts.clone();
                            next[SHARED] = successor.shared;
                            next[part_of(thread)] = successor.part;
                            let (next, new) = self.states.insert(&next)?;
                            if new {
                                self.parents.push(state as u32);
                            }
                            self.edges.push(next);
                        }
                    }
                    Expansion::Violated(finding, log) => {
                        let mut trace = self.trace(state)?;
                        trace.extend(self.name_lines(thread, log));
                        return Ok((false, Some(self.violation(finding, trace, &parts)?)));
                    }
                }
            }
            self.edge_ends.push(self.edges.len());
            if edges == self.edges.len() && !self.is_final(&parts) {
                let finding = Finding {
                    kind: ViolationKind::Deadlock,
                    detail: "No thread can run, but not all of them exited".into(),
                };
                let trace = self.trace(state)?;
                return Ok((false, Some(self.violation(finding, trace, &parts)?)));
            }
            state += 1;
        }
        let trap = self.first_state_without_exit();
        let violation = trap
            .map(|state| {
                let finding = Finding {
                    kind: ViolationKind::ExitUnreachable,
                    detail: "Threads can run, but no order ends the run".into(),
                };
                let trace = self.trace(state)?;
                let parts = self.states.get(state).to_vec();
                self.violation(finding, trace, &parts)
            })
            .transpose()?;
        Ok((true, violation))
    }

    /// The dispatcher exits last: it joins the workers.
    fn is_final(&self, parts: &[u32]) -> bool {
        *self.dispatchers.get(parts[DISPATCHER]) == Dispatcher::Exited
    }

    fn thread_successors(&mut self, thread: usize, parts: &[u32]) -> CuResult<Expansion> {
        let key = (thread, parts[part_of(thread)], parts[SHARED]);
        if let Some(range) = self.known.get(&key) {
            return Ok(Expansion::Successors(range.clone()));
        }
        let start = self.successors.len();
        let mut choices = Choices::default();
        loop {
            let stored = self.step(thread, parts, &mut choices, false)?;
            self.reached.merge(stored.reached);
            if let Some(successor) = stored.successor {
                self.successors.push(successor);
            } else if stored.finding.is_some() {
                // Run it again for its log.
                choices.rewind();
                let stored = self.step(thread, parts, &mut choices, true)?;
                if let Some(finding) = stored.finding {
                    return Ok(Expansion::Violated(finding, stored.log));
                }
            }
            if !choices.advance() {
                break;
            }
        }
        let range = start..self.successors.len();
        self.known.insert(key, range.clone());
        Ok(Expansion::Successors(range))
    }

    /// Runs one transition of `thread`.
    fn step(
        &mut self,
        thread: usize,
        parts: &[u32],
        choices: &mut Choices,
        traced: bool,
    ) -> CuResult<Stored> {
        fn store<T: Hash + Eq>(
            transition: Transition<T>,
            shared: &mut Interner<Shared>,
            insert: impl FnOnce(T) -> CuResult<u32>,
        ) -> CuResult<Stored> {
            let successor = transition
                .next
                .map(|(part, next_shared)| {
                    Ok::<_, CuError>(Successor {
                        part: insert(part)?,
                        shared: shared.insert(next_shared)?,
                    })
                })
                .transpose()?;
            Ok(Stored {
                successor,
                finding: transition.finding,
                pending: transition.pending,
                log: transition.log,
                reached: transition.reached,
            })
        }

        let shared = self.shared.get(parts[SHARED]);
        if thread == OUTSIDE {
            let dispatcher = parts[DISPATCHER];
            let transition = outside_step(&self.dispatchers.get(dispatcher), &shared, traced);
            return store(transition, &mut self.shared, |()| Ok(dispatcher));
        }
        if thread == DISPATCHER {
            let state = self.dispatchers.get(parts[thread]);
            let transition = dispatcher_step::<L>(&self.setup, &state, &shared, choices, traced)?;
            return store(transition, &mut self.shared, |part| {
                self.dispatchers.insert(part)
            });
        }
        let worker = thread - FIRST_WORKER;
        let Some(workers) = self.workers.get_mut(worker) else {
            return store(output_step(&shared, traced), &mut self.shared, |()| Ok(0));
        };
        let state = workers.get(parts[thread]);
        let transition = worker_step::<L>(&self.setup, worker, &state, &shared, choices, traced)?;
        store(transition, &mut self.shared, |part| workers.insert(part))
    }

    /// The first state from which no order of transitions ends the run.
    fn first_state_without_exit(&self) -> Option<usize> {
        let count = self.states.len();
        let mut starts = vec![0usize; count + 1];
        for &to in &self.edges {
            starts[to as usize + 1] += 1;
        }
        for state in 0..count {
            starts[state + 1] += starts[state];
        }
        let mut filled = starts.clone();
        let mut sources = vec![0u32; self.edges.len()];
        let mut edge = 0;
        for (from, &end) in self.edge_ends.iter().enumerate() {
            for &to in &self.edges[edge..end] {
                sources[filled[to as usize]] = from as u32;
                filled[to as usize] += 1;
            }
            edge = end;
        }

        let mut exits: Vec<bool> = (0..count)
            .map(|state| self.is_final(self.states.get(state)))
            .collect();
        let mut pending: Vec<usize> = (0..count).filter(|&state| exits[state]).collect();
        while let Some(state) = pending.pop() {
            for &source in &sources[starts[state]..starts[state + 1]] {
                if !core::mem::replace(&mut exits[source as usize], true) {
                    pending.push(source as usize);
                }
            }
        }
        exits.iter().position(|exits| !exits)
    }

    fn thread_name(&self, thread: usize) -> String {
        if thread == DISPATCHER {
            return "dispatcher".into();
        }
        if thread == OUTSIDE {
            return "outside code".into();
        }
        match self.setup.tables.worker_ids.get(thread - FIRST_WORKER) {
            Some(id) => format!("worker {} '{id}'", thread - FIRST_WORKER),
            None => "output".into(),
        }
    }

    fn name_lines(&self, thread: usize, log: Vec<String>) -> Vec<String> {
        let name = self.thread_name(thread);
        log.into_iter()
            .map(|line| format!("{name}: {line}"))
            .collect()
    }

    /// The calls that lead to `state`.
    fn trace(&mut self, state: usize) -> CuResult<Vec<String>> {
        let mut path = vec![state];
        while let Some(&parent) = path.last().and_then(|&state| self.parents.get(state))
            && parent != NONE
        {
            path.push(parent as usize);
        }
        path.reverse();
        let mut lines = Vec::new();
        for pair in path.windows(2) {
            let from = self.states.get(pair[0]).to_vec();
            let to = self.states.get(pair[1]).to_vec();
            let log = self.transition_log(&from, &to)?;
            lines.extend(log);
        }
        Ok(lines)
    }

    /// Runs the transition between two states again to record its calls.
    fn transition_log(&mut self, from: &[u32], to: &[u32]) -> CuResult<Vec<String>> {
        for thread in self.threads(from.len()) {
            let mut choices = Choices::default();
            loop {
                let stored = self.step(thread, from, &mut choices, true)?;
                if let Some(successor) = stored.successor {
                    let mut next = from.to_vec();
                    next[SHARED] = successor.shared;
                    next[part_of(thread)] = successor.part;
                    if next == to {
                        return Ok(self.name_lines(thread, stored.log));
                    }
                }
                if !choices.advance() {
                    break;
                }
            }
        }
        Err(CuError::from("The schedule check lost a transition"))
    }

    fn violation(
        &mut self,
        finding: Finding,
        trace: Vec<String>,
        parts: &[u32],
    ) -> CuResult<Violation> {
        let mut threads = Vec::new();
        for thread in DISPATCHER..FIRST_WORKER + self.workers.len() {
            let stored = self.step(thread, parts, &mut Choices::default(), false)?;
            let pending = if stored.successor.is_none() && stored.finding.is_none() {
                stored.pending
            } else {
                None
            };
            let place = if thread == DISPATCHER {
                describe_dispatcher(&self.dispatchers.get(parts[thread]), pending)
            } else {
                let worker = thread - FIRST_WORKER;
                let state = self.workers[worker].get(parts[thread]);
                describe_worker(&self.setup, worker, &state, pending)
            };
            threads.push((self.thread_name(thread), place));
        }
        Ok(Violation {
            kind: finding.kind,
            detail: finding.detail.to_string(),
            trace,
            threads,
        })
    }
}
