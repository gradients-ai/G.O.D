"""Long benchmark runs of the Cascade tournament as background asyncio tasks, so a driver step never waits on one.

The side tournament's loop (driver.process_side_tournaments) is one coroutine of the tournament runner's asyncio.gather
(validator/tournament/runner.py), in the same process and event loop as the main tournaments' loops. A Lium run, a TB2
run or a sharded Runpod eval can take 12 hours or more; awaited inside a step it held up the whole side loop (every other
Cascade tournament's step and the winner publication) for that long. Here each run is a task of its own: poll_all starts
the missing ones, waits at most GRACE_S for them (a run that fails at once, or a test fake, is handled in the same step),
and returns each one's state. The step returns "pending" while a run is running and polls it again on the next cycle.

What a run produces is written to the database by the run itself (vectors, TB2 runs, status rows); its failure is counted
by the caller in the database (gates attempt rows, the crown runner's status row). Only the running task is in memory: a
validator restart loses it, the next step starts it again, and a Lium run re-attaches to its live pod by name
(lium.lium_rental), so a restart does not rent twice.
"""

import asyncio
from collections.abc import Awaitable
from collections.abc import Callable
from dataclasses import dataclass


# How long poll_all waits for the runs it polls before the step goes on (the runs keep going after it).
GRACE_S = 1.0

_JOBS: dict[str, asyncio.Task] = {}

RUNNING, DONE, FAILED = "running", "done", "failed"


@dataclass(frozen=True)
class JobPoll:
    state: str  # RUNNING, DONE or FAILED
    result: object = None
    error: BaseException | None = None


def _collect(key: str, task: asyncio.Task) -> JobPoll:
    if not task.done():
        return JobPoll(RUNNING)
    _JOBS.pop(key, None)
    if task.cancelled():
        return JobPoll(FAILED, error=asyncio.CancelledError(f"{key} was cancelled"))
    error = task.exception()
    return JobPoll(FAILED, error=error) if error is not None else JobPoll(DONE, result=task.result())


async def poll_all(jobs: dict[str, Callable[[], Awaitable[object]]]) -> dict[str, JobPoll]:
    """key -> a function starting the run. Each key's run is started once (a running one is left alone), then all are
    waited for at most GRACE_S together. A finished run is collected once: DONE with its result or FAILED with its error
    (the next poll of that key starts it again)."""
    loop = asyncio.get_running_loop()
    tasks = {}
    for key, start in jobs.items():
        task = _JOBS.get(key)
        if task is None or task.get_loop() is not loop:
            task = _JOBS[key] = loop.create_task(start(), name=f"cascade:{key}")
        tasks[key] = task
    pending = [task for task in tasks.values() if not task.done()]
    if pending and GRACE_S > 0:
        await asyncio.wait(pending, timeout=GRACE_S)
    return {key: _collect(key, task) for key, task in tasks.items()}


async def poll(key: str, start: Callable[[], Awaitable[object]]) -> JobPoll:
    return (await poll_all({key: start}))[key]


def running(prefix: str = "") -> list[str]:
    """The keys of the runs still running in this process (starting with prefix)."""
    return sorted(key for key, task in _JOBS.items() if key.startswith(prefix) and not task.done())


def discard(key: str) -> JobPoll | None:
    """Collect key's run when it has finished (its result or error is dropped: the caller reads the database instead);
    None when there is none or it still runs."""
    task = _JOBS.get(key)
    return _collect(key, task) if task is not None and task.done() else None
