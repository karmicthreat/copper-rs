//! Runs a function up to its next scheduling point, without a thread.
//!
//! The dispatcher pass and the worker step are deterministic given the answers their
//! environment returns. A suspended call is therefore its input and the answers so far.
//! To go on, [`Replay`] runs the function again from its start:
//!
//! 1. The recorded answers are returned without touching the model.
//! 2. The next call acts on the model. It is a scheduling point: other threads ran
//!    before it. The local calls that follow it act too.
//!    So do calls that are not a scheduling point in the state they run in.
//! 3. The next scheduling point suspends the function. Its call and all later ones get
//!    a poison answer, which leads the function to its end, and change nothing.
//!
//! The caller drops what a suspended function returned or changed.

use super::Call;
use crate::parallel_rt::StopRequest;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Debug;

/// How a stage ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum StageOutcome {
    Continue,
    AbortCopperList,
    Error,
}

/// An injected error of the environment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Fault;

/// A recorded answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Answer {
    Done,
    Flag(bool),
    Generation(u64),
    Clid(Option<u64>),
    Stop(StopRequest),
    Fallible(Result<bool, Fault>),
    Stage(StageOutcome),
}

/// A type that an environment call returns.
pub(super) trait Reply: Copy + Debug {
    fn answer(self) -> Answer;
    fn from_answer(answer: Answer) -> Option<Self>;
}

macro_rules! reply {
    ($type:ty, $variant:ident) => {
        impl Reply for $type {
            fn answer(self) -> Answer {
                Answer::$variant(self)
            }

            fn from_answer(answer: Answer) -> Option<Self> {
                match answer {
                    Answer::$variant(value) => Some(value),
                    _ => None,
                }
            }
        }
    };
}

reply!(bool, Flag);
reply!(u64, Generation);
reply!(Option<u64>, Clid);
reply!(StopRequest, Stop);
reply!(Result<bool, Fault>, Fallible);
reply!(StageOutcome, Stage);

impl Reply for () {
    fn answer(self) -> Answer {
        Answer::Done
    }

    fn from_answer(answer: Answer) -> Option<Self> {
        (answer == Answer::Done).then_some(())
    }
}

/// Whether other threads can run right before a call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Scope {
    /// The call touches state of other threads.
    Shared,
    /// The call touches state of other threads, but every run is equivalent to one in
    /// which it directly follows the previous call of its thread.
    Early,
    /// The call touches state of its own thread only, so its place among the calls of
    /// other threads makes no difference.
    Local,
}

/// What a call did to the model.
pub(super) enum Effect<R> {
    Done(R),
    /// The thread parked.
    Parked,
    /// The call cannot run now. It changed nothing.
    Blocked,
    /// The call broke a property.
    Violated,
}

/// Where a replayed function stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Suspension {
    /// At the scheduling point after the one that ran.
    Yielded,
    Parked,
    Blocked,
    Violated,
}

pub(super) struct Replay {
    answers: Vec<Answer>,
    recorded: usize,
    cursor: usize,
    acted: bool,
    suspension: Option<Suspension>,
    /// The call at which the function stopped.
    pending: Option<Call>,
    /// The function did not make the calls that its answers belong to.
    diverged: bool,
    /// One line per call that ran, when a trace is wanted.
    log: Option<Vec<String>>,
}

impl Replay {
    /// `acted` tells that the transition already ran a scheduling point.
    pub(super) fn new(answers: &[Answer], acted: bool, traced: bool) -> Self {
        Self {
            answers: answers.to_vec(),
            recorded: answers.len(),
            cursor: 0,
            acted,
            suspension: None,
            pending: None,
            diverged: false,
            log: traced.then(Vec::new),
        }
    }

    pub(super) fn call<R: Reply>(
        &mut self,
        call: Call,
        scope: Scope,
        poison: R,
        act: impl FnOnce() -> Effect<R>,
    ) -> R {
        if self.suspension.is_some() {
            return poison;
        }
        if self.cursor < self.recorded {
            let answer = R::from_answer(self.answers[self.cursor]);
            self.cursor += 1;
            return answer.unwrap_or_else(|| {
                self.diverged = true;
                poison
            });
        }
        if scope == Scope::Shared && self.acted {
            self.suspend(Suspension::Yielded, call);
            return poison;
        }
        self.acted |= scope != Scope::Local;
        let (suspension, result) = match act() {
            Effect::Done(reply) => {
                if let Some(log) = &mut self.log {
                    log.push(format!("{call} -> {reply:?}"));
                }
                self.answers.push(reply.answer());
                return reply;
            }
            Effect::Parked => (Suspension::Parked, "parks"),
            Effect::Blocked => (Suspension::Blocked, "blocked"),
            Effect::Violated => (Suspension::Violated, "violation"),
        };
        if let Some(log) = &mut self.log {
            log.push(format!("{call} -> {result}"));
        }
        self.suspend(suspension, call);
        poison
    }

    fn suspend(&mut self, suspension: Suspension, call: Call) {
        self.suspension = Some(suspension);
        self.pending = Some(call);
    }

    pub(super) fn suspension(&self) -> Option<Suspension> {
        self.suspension
    }

    pub(super) fn pending(&self) -> Option<Call> {
        self.pending.clone()
    }

    pub(super) fn diverged(&self) -> bool {
        self.diverged
    }

    pub(super) fn into_parts(self) -> (Vec<Answer>, Vec<String>) {
        (self.answers, self.log.unwrap_or_default())
    }
}

/// Enumerates the outcomes of the nondeterministic choices in one transition.
#[derive(Default)]
pub(super) struct Choices {
    /// The option taken and the number of options, per choice.
    taken: Vec<(usize, usize)>,
    cursor: usize,
}

impl Choices {
    /// Returns an index below `options`.
    pub(super) fn choose(&mut self, options: usize) -> usize {
        if self.cursor == self.taken.len() {
            self.taken.push((0, options));
        }
        let (option, _) = self.taken[self.cursor];
        self.cursor += 1;
        option
    }

    /// Takes the same options again.
    pub(super) fn rewind(&mut self) {
        self.cursor = 0;
    }

    /// Moves to the next combination and returns whether there is one.
    pub(super) fn advance(&mut self) -> bool {
        self.cursor = 0;
        while let Some((option, options)) = self.taken.last_mut() {
            *option += 1;
            if option < options {
                return true;
            }
            self.taken.pop();
        }
        false
    }
}
