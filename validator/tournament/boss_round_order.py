"""The order a boss round plays its tasks in, and when it stops early: pure models and functions.

The same for text, image and compression. A boss round plays its tasks from the least to the most compute-intensive, in GPU
hours (hours_to_complete times the GPUs the task needs). Ties are broken by task type, then task id. A task is in flight
once a player's run on it has begun and until it is scored. A task in flight blocks the next one until every player's
training on it is over and BOSS_ROUND_EVAL_RELEASE_SECONDS have passed since the last one ended (eval_released): its
evaluation runs on eval pods, not on the trainers, and some evaluations take hours. So the next task is released once no
task in flight blocks; normally that leaves one task training at a time. While a task is unstarted or still training and
the challenger can no longer be crowned on what is scored so far, nothing more is released, every unstarted task is closed
(BossRoundTurn.closes_early) and every task still training is cancelled (BossRoundTurn.cancels_early).

A round may release its next task while one blocks only when every active tournament is in its boss round, each of
those boss rounds has a task that blocks or none left to start, and the free trainer GPUs fit the next task
(allows_extra_release). A task released while another is undecided cannot bring the crown back: the crown rule counts every
undecided task as a win, so a further result can only add a non-win. That is why it is cancelled while still training once
the crown goes out of reach; a task already past training is evaluated and recorded like any other.

The next task is chosen only once every unstarted task's GPU hours are known (its prep is done and its hours measured).
Until then nothing new is released, so a task still in prep is never overtaken by a heavier one.
"""

from pydantic import BaseModel
from pydantic import ConfigDict

from core.models.task_models import TaskStatus
from core.models.task_models import TaskType
from validator.tournament.models import GpuRequirement


class BossRoundTask(BaseModel):
    """One task of a boss round as the order sees it.

    ``started`` is whether a player's run on it has begun; the boss's run on a text seed, made at tournament start, does not
    count. ``training_over`` is whether every such run has ended (succeeded or failed for good); ``eval_released`` whether
    BOSS_ROUND_EVAL_RELEASE_SECONDS have passed since the last one ended, so the task no longer blocks the next one.
    ``runs`` is how many training runs releasing it starts (its training rows, that upfront run left out).
    ``gpu_requirement`` and ``hours_to_complete`` are None until the task's prep is done.
    """

    model_config = ConfigDict(extra="forbid")

    task_id: str
    task_type: TaskType
    status: TaskStatus
    scored: bool
    started: bool = False
    training_over: bool = False
    eval_released: bool = False
    runs: int = 1
    gpu_requirement: GpuRequirement | None = None
    hours_to_complete: float | None = None

    @property
    def gpu_hours(self) -> float | None:
        if self.gpu_requirement is None or self.hours_to_complete is None:
            return None
        return self.hours_to_complete * self.gpu_requirement.gpu_count


class BossRoundTurn(BaseModel):
    """Where a boss round stands.

    ``can_still_be_crowned`` is the crown rule on rounds 1-3 and the boss-round tasks scored so far, every undecided task
    counted as a win. It is read only while a task is unstarted or still training, else None.
    """

    model_config = ConfigDict(extra="forbid")

    round_id: str
    tasks: list[BossRoundTask]
    can_still_be_crowned: bool | None = None
    crown_reason: str = ""

    @property
    def in_flight(self) -> list[BossRoundTask]:
        return [task for task in self.tasks if task.started and not task.scored]

    @property
    def blocking(self) -> list[BossRoundTask]:
        """The tasks in flight that keep the next task back: training, or evaluated for less than
        BOSS_ROUND_EVAL_RELEASE_SECONDS."""
        return [task for task in self.in_flight if not task.eval_released]

    @property
    def still_training(self) -> list[BossRoundTask]:
        """The tasks in flight with a player's run not over yet."""
        return [task for task in self.in_flight if not task.training_over]

    @property
    def unstarted(self) -> list[BossRoundTask]:
        return [task for task in self.tasks if not task.started and not task.scored]

    @property
    def next_task(self) -> BossRoundTask | None:
        """The unstarted task that plays next (play_order); None when none is left or a GPU-hours figure is still unknown."""
        order = play_order(self.unstarted)
        return order[0] if order else None

    @property
    def closes_early(self) -> bool:
        """Whether the round closes its unstarted tasks: some are left and the challenger can no longer be crowned."""
        return bool(self.unstarted) and self.can_still_be_crowned is False

    @property
    def cancels_early(self) -> list[BossRoundTask]:
        """The tasks to cancel because the challenger can no longer be crowned: those still training. Empty otherwise."""
        if self.can_still_be_crowned is not False:
            return []
        return self.still_training

    @property
    def stalled_on(self) -> list[BossRoundTask]:
        """The unstarted tasks whose unknown GPU hours keep the round from releasing anything, while no task blocks; empty
        when the round is not stalled that way."""
        if self.blocking or self.closes_early:
            return []
        return [task for task in self.unstarted if task.gpu_hours is None]

    @property
    def busy_or_done(self) -> bool:
        """Whether the round has a task in flight that blocks, or none left to start. A round whose tasks in flight no longer
        block releases its own next task first, so it never lends GPUs to another round's extra release."""
        return bool(self.blocking) or not self.unstarted


class ActiveTournament(BaseModel):
    """A tournament not completed or cancelled, for allows_extra_release.

    ``turn`` is its boss round's turn when it is in a boss round played in order; None for a boss round that is not (all of
    its tasks are released together) or a tournament not in its boss round. A tournament whose boss round cannot be read is
    given ``in_boss_round`` False, so it never allows an extra release.
    """

    model_config = ConfigDict(extra="forbid")

    tournament_id: str
    in_boss_round: bool
    turn: BossRoundTurn | None = None


class ExtraReleaseContext(BaseModel):
    """What decides whether a round with a task in flight may release its next one too: every active tournament, and
    whether the free trainer GPUs (the scheduler's own view) fit that next task."""

    model_config = ConfigDict(extra="forbid")

    active_tournaments: list[ActiveTournament]
    next_task_fits_free_gpus: bool


def play_order(tasks: list[BossRoundTask]) -> list[BossRoundTask]:
    """Tasks from the least to the most GPU hours, ties by task type then task id; empty while any figure is unknown."""
    if any(task.gpu_hours is None for task in tasks):
        return []
    return sorted(tasks, key=lambda task: (task.gpu_hours, task.task_type.value, task.task_id))


def allows_extra_release(context: ExtraReleaseContext) -> bool:
    """Whether a round with a task in flight may release its next task: the free GPUs fit it, and every active tournament
    is in its boss round with a task in flight or none left to start."""
    if not context.next_task_fits_free_gpus or not context.active_tournaments:
        return False
    return all(
        tournament.in_boss_round and (tournament.turn is None or tournament.turn.busy_or_done)
        for tournament in context.active_tournaments
    )


def released_task_ids(turn: BossRoundTurn, context: ExtraReleaseContext | None = None) -> set[str]:
    """The tasks of a round whose rows may be dispatched: every task in flight, plus the next task while the challenger can
    still be crowned and either no task in flight blocks or ``context`` allows an extra release."""
    released = {task.task_id for task in turn.in_flight}
    next_task = turn.next_task
    if next_task is None or turn.can_still_be_crowned is not True:
        return released
    if not turn.blocking or (context is not None and allows_extra_release(context)):
        released.add(next_task.task_id)
    return released


def wants_extra_release(turn: BossRoundTurn) -> bool:
    """Whether released_task_ids would read an ExtraReleaseContext for this round: a task blocks and a next one could
    otherwise be released."""
    return bool(turn.blocking) and turn.next_task is not None and turn.can_still_be_crowned is True
