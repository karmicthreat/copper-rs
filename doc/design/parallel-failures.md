# Failures in the parallel runtime

Implemented. When a stage fails, the parallel run ends the way the serial one does: it commits the CopperLists before the failed one and returns its error. The [dispatcher](../../core/cu29_runtime/src/parallel_rt/dispatch.rs) and the [workers](../../core/cu29_runtime/src/parallel_rt/worker.rs) follow one rule for that.

## Rule

`LaneExecutor::failure_point` is the lowest CopperList on which a failure was published. It starts at `u64::MAX` and only goes down. `publish_error` lowers it, keeps the error of the lowest CopperList, and stops admission.

A worker does not leave when a stage fails, its own included. Its schedule can hold a step of an older CopperList after the failed step, and that CopperList still has to commit. Until it has dealt with every launched CopperList, it

- runs the stage when the CopperList is before the failure point;
- skips the stage otherwise;
- publishes its progress in both cases, so no other thread waits for a step that never comes;
- passes a step whose CopperList was not launched, and exits at the first cycle of which nothing was launched.

## Result

- The CopperLists before the lowest failed one commit. The failed one and all later ones do not, even when their stages ran.
- The run returns the error of the lowest failed CopperList, whichever failure was published first. The same failures therefore give the same committed CopperLists and the same error.
- A worker that cannot apply its placement fails the first CopperList. If it has no step in that one, the CopperList can already have committed. The run still returns the placement error, also when it was asked to stop before it launched anything.
- An error of the dispatcher itself ends the loop at once and is returned instead: a failed launch, commit or storage call, a panic, or a wrong commit checkpoint.

## Read orders

Two reads of the failure point carry the rule. Each follows an acquire load of progress that a worker released after it published or saw the failure.

| Reader | Order | With the reads swapped |
| --- | --- | --- |
| `run_worker_step` | Waits for earlier stages, then the failure point, then the stage | An earlier stage is skipped between the reads. The step misses that and runs its stage on input that was never written. |
| `DispatchCore::pass` | Completion of the oldest CopperLists, then the failure point, then the commits | The last stage of a CopperList fails between the reads. The CopperList looks complete and commits. |

A healthy step and a pass each load the failure point once.

## Shutdown

After its loop the dispatcher calls `request_shutdown`, which lowers the failure point to 0 and releases all waits. A worker skips every stage it has not started and leaves. The dispatcher joins the workers and then takes the kept error with `take_failure`.

## Stateless tasks

A `stateless` task can run on CopperLists in any order. It can fail on a newer CopperList and then be called on an older one, which still has to commit. Stateful tasks and bridges are not called again after they failed: the planner keeps their steps in CopperList order, and the later ones are skipped.

## Checks

- The [schedule checker](../../core/cu29_runtime/src/parallel_rt/check.rs) explores the orders of the shipped logic with up to two failures. Its tests seed the swapped reads and the two early exits and require that each is found.
- [parallel_shuttle.rs](../../core/cu29/tests/parallel_shuttle.rs) runs generated applications under shuttle.
- [parallel_failure_exit.rs](../../core/cu29/tests/parallel_failure_exit.rs) runs them on real threads with a time limit.

## Not covered

- Two parallel stages of the same CopperList can both fail. The first error to arrive is returned, so which one it is depends on timing.
- Errors other than the returned one are dropped. Remaining work: return all of them, or let the caller ask for them.
- A stage that never returns still blocks the run.
