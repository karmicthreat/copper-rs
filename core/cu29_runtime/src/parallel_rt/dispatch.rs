//! Decisions of the parallel dispatcher.
//!
//! [`DispatchCore`] decides when to launch, commit, wait and exit. It reads shared
//! state and acts on it only through a [`DispatchEnv`], which the generated run
//! loop implements for its application.

use cu29_clock::CuDuration;
use cu29_traits::CuResult;

/// Whether the dispatcher runs another pass.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DispatchPass {
    Continue,
    Exit,
}

/// What asked the run loop to stop.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StopRequest {
    None,
    /// The caller of the run loop.
    Requested,
    /// The shutdown signal of the process.
    Shutdown,
}

/// What ends a wait of the dispatcher.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitFor {
    /// Worker progress only.
    Progress,
    /// Worker progress, or the time left until the rate deadline.
    Deadline(CuDuration),
}

/// Shared state and effects of the dispatcher.
///
/// Each method is one read or one effect. [`DispatchCore::pass`] calls them on
/// demand, in declaration order; other threads can run between two calls.
#[doc(hidden)]
pub trait DispatchEnv {
    /// Reads the generation that [`Self::wait_for_progress`] compares against.
    fn progress_generation(&mut self) -> u64;

    /// Takes back one storage slot that output finished with, if there is one.
    fn try_reclaim_storage(&mut self) -> CuResult<bool>;

    /// Takes the published worker failure and returns its CopperList id. The
    /// environment keeps the error.
    fn take_failure(&mut self) -> Option<u64>;

    /// Whether the workers finished every step of `clid`.
    fn completion_ready(&mut self, clid: u64) -> bool;

    /// Whether the commit checkpoint is at `clid`. The environment keeps the error
    /// when it is not.
    fn commit_in_sync(&mut self, clid: u64) -> bool;

    /// Hands `clid` to the monitor and to output.
    fn commit(&mut self, clid: u64) -> CuResult<()>;

    /// Moves the commit checkpoint to `next_clid`.
    fn release_commit(&mut self, next_clid: u64);

    /// Whether the run loop has to stop launching. Read only between two cycles.
    fn stop_requested(&mut self) -> StopRequest;

    /// Tells the workers that no CopperList follows the admitted ones.
    fn stop_admitting(&mut self);

    /// Time left until the rate deadline, or `None` when a launch is allowed now.
    fn deadline_remaining(&mut self) -> Option<CuDuration>;

    /// Launches `clid` if storage is available and returns whether it did.
    fn try_launch(&mut self, clid: u64) -> CuResult<bool>;

    /// Advances the rate deadline for the launch of `clid` and reports the tick.
    fn record_tick(&mut self, clid: u64, overran: bool);

    /// Whether output still holds storage slots.
    fn has_pending_storage(&mut self) -> bool;

    /// Blocks until output returns a storage slot.
    fn wait_reclaim_storage(&mut self) -> CuResult<()>;

    /// Drops the output wait measured so far: output is not what delays the launch.
    fn discard_output_slot_wait(&mut self);

    /// Blocks until `wait` ends, unless the progress generation is no longer
    /// `observed`.
    fn wait_for_progress(&mut self, observed: u64, wait: WaitFor);

    /// Whether the rate deadline has passed. Read only after a wait with a deadline.
    fn deadline_ready(&mut self) -> bool;
}

/// State of the parallel dispatcher between two passes.
#[doc(hidden)]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DispatchCore {
    start_clid: u64,
    max_in_flight: usize,
    copperlists_per_cycle: u64,
    next_launch_clid: u64,
    next_commit_clid: u64,
    in_flight: usize,
    /// The rate deadline passed while it was all the next launch waited for.
    waited_for_deadline: bool,
    stop_launching: bool,
    stop_request: StopRequest,
    /// The run ends with an error.
    fatal: bool,
    /// CopperList of the worker failure. Older ones still commit.
    failed_clid: Option<u64>,
}

impl DispatchCore {
    #[inline]
    pub const fn new(start_clid: u64, max_in_flight: usize, copperlists_per_cycle: u64) -> Self {
        Self {
            start_clid,
            max_in_flight,
            copperlists_per_cycle,
            next_launch_clid: start_clid,
            next_commit_clid: start_clid,
            in_flight: 0,
            waited_for_deadline: false,
            stop_launching: false,
            stop_request: StopRequest::None,
            fatal: false,
            failed_clid: None,
        }
    }

    /// The stop request that ended launching, if one did.
    #[inline]
    pub const fn stop_request(&self) -> StopRequest {
        self.stop_request
    }

    /// The oldest CopperList that is not committed. It is in flight unless
    /// [`Self::in_flight`] is zero.
    #[inline]
    pub const fn next_commit_clid(&self) -> u64 {
        self.next_commit_clid
    }

    /// How many launched CopperLists are not committed.
    #[inline]
    pub const fn in_flight(&self) -> usize {
        self.in_flight
    }

    /// Whether the dispatcher launches nothing more, after a stop request or a failure.
    #[doc(hidden)]
    #[inline]
    pub const fn stop_launching(&self) -> bool {
        self.stop_launching
    }

    /// Runs one pass of the dispatcher.
    #[inline]
    pub fn pass<E: DispatchEnv>(&mut self, env: &mut E) -> CuResult<DispatchPass> {
        let observed = env.progress_generation();
        while env.try_reclaim_storage()? {}
        if let Some(clid) = env.take_failure() {
            self.fatal = true;
            self.failed_clid = Some(clid);
            self.stop_launching = true;
        }

        while self.in_flight > 0
            && self
                .failed_clid
                .is_none_or(|clid| self.next_commit_clid < clid)
            && env.completion_ready(self.next_commit_clid)
        {
            if !env.commit_in_sync(self.next_commit_clid) {
                self.fatal = true;
                self.stop_launching = true;
                break;
            }
            env.commit(self.next_commit_clid)?;
            env.release_commit(self.next_commit_clid + 1);
            self.next_commit_clid += 1;
            self.in_flight -= 1;
        }

        if self.fatal
            && self
                .failed_clid
                .is_none_or(|clid| self.next_commit_clid >= clid)
        {
            return Ok(DispatchPass::Exit);
        }

        if !self.stop_launching
            && (self.next_launch_clid - self.start_clid).is_multiple_of(self.copperlists_per_cycle)
        {
            let request = env.stop_requested();
            if request != StopRequest::None {
                self.stop_request = request;
                self.stop_launching = true;
                env.stop_admitting();
            }
        }

        let mut waiting_for_storage = false;
        // One clock read decides both the launch and the wait. `None` allows a launch
        // now, so if none happens, a worker will end the wait. A second read could
        // return `None` with nothing in flight.
        let until_deadline = env.deadline_remaining();
        if !self.stop_launching && self.in_flight < self.max_in_flight && until_deadline.is_none() {
            let clid = self.next_launch_clid;
            if env.try_launch(clid)? {
                self.next_launch_clid += 1;
                self.in_flight += 1;
                env.record_tick(clid, !self.waited_for_deadline);
                self.waited_for_deadline = false;
                return Ok(DispatchPass::Continue);
            }
            waiting_for_storage = true;
            self.waited_for_deadline = false;
        }

        if self.in_flight == 0 && (self.stop_launching || self.fatal) {
            return Ok(DispatchPass::Exit);
        }
        if waiting_for_storage && env.has_pending_storage() {
            env.wait_reclaim_storage()?;
            return Ok(DispatchPass::Continue);
        }
        // From here the launch waits on execution, for capacity or for storage only
        // in-flight CopperLists hold, so output is not what holds it back.
        if self.in_flight >= self.max_in_flight || waiting_for_storage {
            env.discard_output_slot_wait();
        }
        let wait = match until_deadline {
            Some(remaining) if !self.stop_launching => WaitFor::Deadline(remaining),
            _ => WaitFor::Progress,
        };
        env.wait_for_progress(observed, wait);
        // Checked after the wait: a CopperList that completes before the deadline ends
        // the wait early, and committing it can still overrun.
        self.waited_for_deadline = matches!(wait, WaitFor::Deadline(_))
            && self.in_flight < self.max_in_flight
            && env.deadline_ready();
        Ok(DispatchPass::Continue)
    }
}

#[cfg(test)]
impl DispatchCore {
    /// Makes the next pass launch in spite of a failure. The schedule checker has to find
    /// this.
    pub(super) fn resume_launching_after_failure(&mut self) {
        if self.fatal {
            self.stop_launching = false;
        }
    }

    /// [`Self::pass`] with a fault that it once had: the wait reads the deadline again. If
    /// the deadline passes after the first read, nothing is launched and nothing ends the
    /// wait. The schedule checker has to find this.
    pub(super) fn pass_with_two_deadline_reads<E: DispatchEnv>(
        &mut self,
        env: &mut E,
    ) -> CuResult<DispatchPass> {
        let observed = env.progress_generation();
        while env.try_reclaim_storage()? {}
        if let Some(clid) = env.take_failure() {
            self.fatal = true;
            self.failed_clid = Some(clid);
            self.stop_launching = true;
        }

        while self.in_flight > 0
            && self
                .failed_clid
                .is_none_or(|clid| self.next_commit_clid < clid)
            && env.completion_ready(self.next_commit_clid)
        {
            if !env.commit_in_sync(self.next_commit_clid) {
                self.fatal = true;
                self.stop_launching = true;
                break;
            }
            env.commit(self.next_commit_clid)?;
            env.release_commit(self.next_commit_clid + 1);
            self.next_commit_clid += 1;
            self.in_flight -= 1;
        }

        if self.fatal
            && self
                .failed_clid
                .is_none_or(|clid| self.next_commit_clid >= clid)
        {
            return Ok(DispatchPass::Exit);
        }

        if !self.stop_launching
            && (self.next_launch_clid - self.start_clid).is_multiple_of(self.copperlists_per_cycle)
        {
            let request = env.stop_requested();
            if request != StopRequest::None {
                self.stop_request = request;
                self.stop_launching = true;
                env.stop_admitting();
            }
        }

        let mut waiting_for_storage = false;
        if !self.stop_launching
            && self.in_flight < self.max_in_flight
            && env.deadline_remaining().is_none()
        {
            let clid = self.next_launch_clid;
            if env.try_launch(clid)? {
                self.next_launch_clid += 1;
                self.in_flight += 1;
                env.record_tick(clid, !self.waited_for_deadline);
                self.waited_for_deadline = false;
                return Ok(DispatchPass::Continue);
            }
            waiting_for_storage = true;
            self.waited_for_deadline = false;
        }

        if self.in_flight == 0 && (self.stop_launching || self.fatal) {
            return Ok(DispatchPass::Exit);
        }
        if waiting_for_storage && env.has_pending_storage() {
            env.wait_reclaim_storage()?;
            return Ok(DispatchPass::Continue);
        }
        if self.in_flight >= self.max_in_flight || waiting_for_storage {
            env.discard_output_slot_wait();
        }
        let wait = match env.deadline_remaining() {
            Some(remaining) if !self.stop_launching => WaitFor::Deadline(remaining),
            _ => WaitFor::Progress,
        };
        env.wait_for_progress(observed, wait);
        self.waited_for_deadline = matches!(wait, WaitFor::Deadline(_))
            && self.in_flight < self.max_in_flight
            && env.deadline_ready();
        Ok(DispatchPass::Continue)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;
    use cu29_traits::CuError;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Call {
        ProgressGeneration,
        TryReclaimStorage,
        TakeFailure,
        CompletionReady(u64),
        CommitInSync(u64),
        Commit(u64),
        ReleaseCommit(u64),
        StopRequested,
        StopAdmitting,
        DeadlineRemaining,
        TryLaunch(u64),
        RecordTick(u64, bool),
        HasPendingStorage,
        WaitReclaimStorage,
        DiscardOutputSlotWait,
        WaitForProgress(u64, WaitFor),
        DeadlineReady,
    }

    /// Answers from its fields and records every call.
    struct ScriptedEnv {
        calls: Vec<Call>,
        reclaimable: usize,
        failure: Option<u64>,
        /// CopperLists below this id are complete.
        completed: u64,
        in_sync: bool,
        commit_fails: bool,
        stop: StopRequest,
        remaining: Option<CuDuration>,
        storage: bool,
        pending_storage: bool,
        deadline_ready: bool,
    }

    impl Default for ScriptedEnv {
        fn default() -> Self {
            Self {
                calls: Vec::new(),
                reclaimable: 0,
                failure: None,
                completed: 0,
                in_sync: true,
                commit_fails: false,
                stop: StopRequest::None,
                remaining: None,
                storage: true,
                pending_storage: false,
                deadline_ready: false,
            }
        }
    }

    impl ScriptedEnv {
        /// Runs one pass and returns its outcome and calls.
        fn pass(&mut self, core: &mut DispatchCore) -> (DispatchPass, Vec<Call>) {
            self.calls.clear();
            let outcome = core.pass(self).expect("pass");
            (outcome, core::mem::take(&mut self.calls))
        }
    }

    impl DispatchEnv for ScriptedEnv {
        fn progress_generation(&mut self) -> u64 {
            self.calls.push(Call::ProgressGeneration);
            7
        }

        fn try_reclaim_storage(&mut self) -> CuResult<bool> {
            self.calls.push(Call::TryReclaimStorage);
            let reclaimed = self.reclaimable > 0;
            self.reclaimable = self.reclaimable.saturating_sub(1);
            Ok(reclaimed)
        }

        fn take_failure(&mut self) -> Option<u64> {
            self.calls.push(Call::TakeFailure);
            self.failure.take()
        }

        fn completion_ready(&mut self, clid: u64) -> bool {
            self.calls.push(Call::CompletionReady(clid));
            clid < self.completed
        }

        fn commit_in_sync(&mut self, clid: u64) -> bool {
            self.calls.push(Call::CommitInSync(clid));
            self.in_sync
        }

        fn commit(&mut self, clid: u64) -> CuResult<()> {
            self.calls.push(Call::Commit(clid));
            if self.commit_fails {
                return Err(CuError::from("commit failed"));
            }
            Ok(())
        }

        fn release_commit(&mut self, next_clid: u64) {
            self.calls.push(Call::ReleaseCommit(next_clid));
        }

        fn stop_requested(&mut self) -> StopRequest {
            self.calls.push(Call::StopRequested);
            self.stop
        }

        fn stop_admitting(&mut self) {
            self.calls.push(Call::StopAdmitting);
        }

        fn deadline_remaining(&mut self) -> Option<CuDuration> {
            self.calls.push(Call::DeadlineRemaining);
            self.remaining
        }

        fn try_launch(&mut self, clid: u64) -> CuResult<bool> {
            self.calls.push(Call::TryLaunch(clid));
            Ok(self.storage)
        }

        fn record_tick(&mut self, clid: u64, overran: bool) {
            self.calls.push(Call::RecordTick(clid, overran));
        }

        fn has_pending_storage(&mut self) -> bool {
            self.calls.push(Call::HasPendingStorage);
            self.pending_storage
        }

        fn wait_reclaim_storage(&mut self) -> CuResult<()> {
            self.calls.push(Call::WaitReclaimStorage);
            Ok(())
        }

        fn discard_output_slot_wait(&mut self) {
            self.calls.push(Call::DiscardOutputSlotWait);
        }

        fn wait_for_progress(&mut self, observed: u64, wait: WaitFor) {
            self.calls.push(Call::WaitForProgress(observed, wait));
        }

        fn deadline_ready(&mut self) -> bool {
            self.calls.push(Call::DeadlineReady);
            self.deadline_ready
        }
    }

    /// A dispatcher with CopperLists `10..10 + in_flight` launched.
    fn launched(in_flight: usize, max_in_flight: usize) -> (DispatchCore, ScriptedEnv) {
        let mut core = DispatchCore::new(10, max_in_flight, 1);
        let mut env = ScriptedEnv::default();
        for _ in 0..in_flight {
            assert_eq!(env.pass(&mut core).0, DispatchPass::Continue);
        }
        assert_eq!(core.in_flight, in_flight);
        (core, env)
    }

    fn commits(calls: &[Call]) -> Vec<u64> {
        calls
            .iter()
            .filter_map(|call| match call {
                Call::Commit(clid) => Some(*clid),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn test_launches_up_to_max_in_flight() {
        let mut core = DispatchCore::new(10, 2, 1);
        let mut env = ScriptedEnv::default();
        for clid in [10, 11] {
            let (_, calls) = env.pass(&mut core);
            assert!(calls.contains(&Call::TryLaunch(clid)), "{calls:?}");
        }

        let (outcome, calls) = env.pass(&mut core);
        assert_eq!(outcome, DispatchPass::Continue);
        assert_eq!(
            calls[calls.len() - 2..],
            [
                Call::DiscardOutputSlotWait,
                Call::WaitForProgress(7, WaitFor::Progress)
            ]
        );
        assert!(!calls.iter().any(|call| matches!(call, Call::TryLaunch(_))));
    }

    #[test]
    fn test_commits_in_clid_order() {
        let (mut core, mut env) = launched(3, 3);
        env.completed = 12;
        assert_eq!(commits(&env.pass(&mut core).1), [10, 11]);
        env.completed = 13;
        assert_eq!(commits(&env.pass(&mut core).1), [12]);
    }

    #[test]
    fn test_failure_commits_older_copperlists_then_exits() {
        let (mut core, mut env) = launched(3, 4);
        env.failure = Some(12);
        env.completed = 11;
        let (outcome, calls) = env.pass(&mut core);
        assert_eq!(outcome, DispatchPass::Continue);
        assert_eq!(commits(&calls), [10]);
        assert!(!calls.contains(&Call::StopRequested));
        assert!(!calls.iter().any(|call| matches!(call, Call::TryLaunch(_))));
        assert_eq!(
            calls.last(),
            Some(&Call::WaitForProgress(7, WaitFor::Progress))
        );

        env.completed = 13;
        let (outcome, calls) = env.pass(&mut core);
        assert_eq!(outcome, DispatchPass::Exit);
        assert_eq!(commits(&calls), [11]);
        assert_eq!(calls.last(), Some(&Call::ReleaseCommit(12)));
    }

    #[test]
    fn test_checkpoint_mismatch_exits_without_committing() {
        let (mut core, mut env) = launched(1, 2);
        env.completed = 11;
        env.in_sync = false;
        let (outcome, calls) = env.pass(&mut core);
        assert_eq!(outcome, DispatchPass::Exit);
        assert_eq!(calls.last(), Some(&Call::CommitInSync(10)));
    }

    #[test]
    fn test_effect_error_leaves_the_pass() {
        let (mut core, mut env) = launched(1, 2);
        env.completed = 11;
        env.commit_fails = true;
        env.calls.clear();
        assert!(core.pass(&mut env).is_err());
        assert_eq!(env.calls.last(), Some(&Call::Commit(10)));
    }

    #[test]
    fn test_stop_is_read_between_cycles() {
        let mut core = DispatchCore::new(10, 4, 2);
        let mut env = ScriptedEnv::default();
        env.pass(&mut core);
        env.stop = StopRequest::Shutdown;

        // CopperList 11 completes the cycle that 10 started.
        let (_, calls) = env.pass(&mut core);
        assert!(!calls.contains(&Call::StopRequested));
        assert!(calls.contains(&Call::TryLaunch(11)));

        let (outcome, calls) = env.pass(&mut core);
        assert_eq!(outcome, DispatchPass::Continue);
        assert_eq!(
            calls[calls.len() - 4..],
            [
                Call::StopRequested,
                Call::StopAdmitting,
                Call::DeadlineRemaining,
                Call::WaitForProgress(7, WaitFor::Progress)
            ]
        );
        assert_eq!(core.stop_request(), StopRequest::Shutdown);

        env.completed = 12;
        let (outcome, calls) = env.pass(&mut core);
        assert_eq!(outcome, DispatchPass::Exit);
        assert_eq!(commits(&calls), [10, 11]);
        assert!(!calls.contains(&Call::StopRequested));
    }

    #[test]
    fn test_future_deadline_waits_with_one_deadline_read() {
        let (mut core, mut env) = launched(1, 2);
        let remaining = CuDuration::from(500u64);
        env.remaining = Some(remaining);
        env.deadline_ready = true;
        let (_, calls) = env.pass(&mut core);
        let reads = calls
            .iter()
            .filter(|call| **call == Call::DeadlineRemaining)
            .count();
        assert_eq!(reads, 1);
        assert_eq!(
            calls[calls.len() - 2..],
            [
                Call::WaitForProgress(7, WaitFor::Deadline(remaining)),
                Call::DeadlineReady
            ]
        );

        // The launch waited for its deadline, so it did not overrun.
        env.remaining = None;
        let (_, calls) = env.pass(&mut core);
        assert_eq!(calls.last(), Some(&Call::RecordTick(11, false)));
    }

    #[test]
    fn test_blocks_on_output_only_while_it_holds_storage() {
        let (mut core, mut env) = launched(1, 2);
        env.storage = false;
        env.pending_storage = true;
        let (_, calls) = env.pass(&mut core);
        assert_eq!(
            calls[calls.len() - 3..],
            [
                Call::TryLaunch(11),
                Call::HasPendingStorage,
                Call::WaitReclaimStorage
            ]
        );

        env.pending_storage = false;
        let (_, calls) = env.pass(&mut core);
        assert_eq!(
            calls[calls.len() - 3..],
            [
                Call::HasPendingStorage,
                Call::DiscardOutputSlotWait,
                Call::WaitForProgress(7, WaitFor::Progress)
            ]
        );
    }

    #[test]
    fn test_pass_call_order() {
        let (mut core, mut env) = launched(2, 2);
        env.reclaimable = 1;
        env.completed = 11;
        let (outcome, calls) = env.pass(&mut core);
        assert_eq!(outcome, DispatchPass::Continue);
        assert_eq!(
            calls,
            [
                Call::ProgressGeneration,
                Call::TryReclaimStorage,
                Call::TryReclaimStorage,
                Call::TakeFailure,
                Call::CompletionReady(10),
                Call::CommitInSync(10),
                Call::Commit(10),
                Call::ReleaseCommit(11),
                Call::CompletionReady(11),
                Call::StopRequested,
                Call::DeadlineRemaining,
                Call::TryLaunch(12),
                Call::RecordTick(12, true),
            ]
        );
    }
}
