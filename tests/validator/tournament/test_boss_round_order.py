"""The boss round of text, image and compression plays its tasks one at a time, from the least to the most GPU hours, and
closes the tasks nobody started once the challenger can no longer be crowned (boss_round_order.py).

The pure rules first, then each tournament type through the real readers (round_results.boss_round_turn), the scheduler's
hold (orchestrator.BossRoundOrderHold) and the close (tournament_manager._close_boss_round_early), with the database faked.
"""

from dataclasses import dataclass
from dataclasses import field
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import validator.tournament.round_results as rr
import validator.tournament.tournament_manager as tm
from core.models.task_models import TaskStatus
from core.models.task_models import TaskType
from validator.db.sql import tasks as task_sql
from validator.scoring.constants import EMISSION_BURN_HOTKEY
from validator.tournament import boss_round_cancel
from validator.tournament import constants as t_cst
from validator.tournament import orchestrator
from validator.tournament.boss_round_order import ActiveTournament
from validator.tournament.boss_round_order import BossRoundTask
from validator.tournament.boss_round_order import BossRoundTurn
from validator.tournament.boss_round_order import ExtraReleaseContext
from validator.tournament.boss_round_order import allows_extra_release
from validator.tournament.boss_round_order import play_order
from validator.tournament.boss_round_order import released_task_ids
from validator.tournament.boss_round_order import wants_extra_release
from validator.tournament.crown import HeadToHead
from validator.tournament.models import GpuRequirement
from validator.tournament.models import HeadToHeadOutcome
from validator.tournament.models import RoundType
from validator.tournament.models import SeedRole
from validator.tournament.models import TournamentData
from validator.tournament.models import TournamentRoundData
from validator.tournament.models import TournamentTask
from validator.tournament.models import TournamentType
from validator.tournament.models import TrainingRowAge
from validator.tournament.models import TrainingStatus


BOSS = EMISSION_BURN_HOTKEY
CHALLENGER = "5Challenger"
TID = "tourn"
ROUND_ID = f"{TID}_round_004"
GPUS = {1: GpuRequirement.H100_1X, 2: GpuRequirement.H100_2X, 4: GpuRequirement.H100_4X}


def _task(task_id: str, task_type=TaskType.DPOTASK, gpus: int = 1, hours: float | None = 1.0, **flags) -> BossRoundTask:
    return BossRoundTask(
        task_id=task_id,
        task_type=task_type,
        status=TaskStatus.TRAINING if hours is not None else TaskStatus.PREPARING_DATA,
        scored=flags.get("scored", False),
        started=flags.get("started", False),
        training_over=flags.get("training_over", False) or flags.get("eval_released", False),
        eval_released=flags.get("eval_released", False),
        gpu_requirement=GPUS[gpus] if hours is not None else None,
        hours_to_complete=hours,
    )


def _turn(*tasks: BossRoundTask, possible: bool | None = True) -> BossRoundTurn:
    return BossRoundTurn(round_id=ROUND_ID, tasks=list(tasks), can_still_be_crowned=possible)


class TestThePlayOrder:
    def test_least_gpu_hours_first_counting_the_gpus(self):
        tasks = [_task("a", hours=3.0), _task("b", gpus=4, hours=1.0), _task("c", gpus=2, hours=1.0)]

        assert [task.task_id for task in play_order(tasks)] == ["c", "a", "b"]  # 2, 3 and 4 GPU hours

    def test_a_tie_goes_by_task_type_then_task_id(self):
        tasks = [
            _task("b", TaskType.GRPOTASK, hours=2.0),
            _task("z", TaskType.DPOTASK, hours=2.0),
            _task("a", TaskType.DPOTASK, hours=2.0),
        ]

        assert [task.task_id for task in play_order(tasks)] == ["a", "z", "b"]

    def test_an_unknown_figure_orders_nothing(self):
        assert play_order([_task("a"), _task("b", hours=None)]) == []
        assert _turn(_task("a"), _task("b", hours=None)).next_task is None

    def test_scored_and_started_tasks_are_not_candidates(self):
        turn = _turn(_task("a", hours=1.0, scored=True), _task("b", hours=2.0, started=True), _task("c", hours=3.0))

        assert turn.next_task.task_id == "c"
        assert [task.task_id for task in turn.in_flight] == ["b"]


class TestWhatIsReleased:
    def test_with_nothing_in_flight_the_next_task_alone(self):
        assert released_task_ids(_turn(_task("a", hours=1.0), _task("b", hours=2.0))) == {"a"}

    def test_a_task_in_flight_holds_the_next(self):
        assert released_task_ids(_turn(_task("a", started=True), _task("b"))) == {"a"}

    def test_an_impossible_crown_releases_nothing_new_and_closes(self):
        turn = _turn(_task("a", started=True), _task("b"), possible=False)

        assert released_task_ids(turn) == {"a"}
        assert turn.closes_early

    def test_a_possible_crown_plays_on(self):
        turn = _turn(_task("a", scored=True), _task("b"))

        assert not turn.closes_early and released_task_ids(turn) == {"b"}

    def test_unknown_hours_release_nothing_new(self):
        assert released_task_ids(_turn(_task("a", hours=None), _task("b"))) == set()

    def test_every_task_scored_closes_nothing(self):
        assert not _turn(_task("a", scored=True), possible=None).closes_early


class TestALongEvaluation:
    def test_a_task_evaluated_past_the_release_time_lets_the_next_one_go(self):
        turn = _turn(_task("a", started=True, eval_released=True), _task("b", hours=2.0), _task("c", hours=3.0))

        assert turn.blocking == [] and [task.task_id for task in turn.in_flight] == ["a"]
        assert released_task_ids(turn) == {"a", "b"}
        assert not wants_extra_release(turn)

    def test_a_task_trained_but_not_yet_past_the_release_time_still_blocks(self):
        turn = _turn(_task("a", started=True, training_over=True), _task("b", hours=2.0))

        assert released_task_ids(turn) == {"a"}

    def test_the_task_released_next_blocks_the_one_after_it(self):
        turn = _turn(_task("a", started=True, eval_released=True), _task("b", hours=2.0, started=True), _task("c", hours=3.0))

        assert released_task_ids(turn) == {"a", "b"}

    def test_nothing_new_is_released_once_the_crown_is_out_of_reach(self):
        turn = _turn(_task("a", started=True, eval_released=True), _task("b", hours=2.0), possible=False)

        assert released_task_ids(turn) == {"a"}


class TestWhatIsCancelled:
    def test_an_impossible_crown_cancels_the_tasks_still_training_only(self):
        turn = _turn(
            _task("a", started=True, eval_released=True),
            _task("b", started=True, training_over=True),
            _task("c", started=True),
            possible=False,
        )

        assert [task.task_id for task in turn.cancels_early] == ["c"]

    def test_a_possible_or_unread_crown_cancels_nothing(self):
        assert _turn(_task("a", started=True)).cancels_early == []
        assert _turn(_task("a", started=True), possible=None).cancels_early == []


class TestWhatStallsARound:
    def test_with_nothing_in_flight_the_tasks_still_in_prep(self):
        turn = _turn(_task("a", scored=True), _task("b", hours=None), _task("c"))

        assert [task.task_id for task in turn.stalled_on] == ["b"]
        assert turn.stalled_on[0].status == TaskStatus.PREPARING_DATA

    @pytest.mark.parametrize(
        "turn",
        [
            _turn(_task("a", started=True), _task("b", hours=None)),  # something is training
            _turn(_task("a"), _task("b")),  # every hour known: the next task is released
            _turn(_task("a", hours=None), possible=False),  # closing early
        ],
        ids=["in flight", "hours known", "closing"],
    )
    def test_nothing_otherwise(self, turn):
        assert turn.stalled_on == []


def _context(*tournaments: ActiveTournament, fits: bool = True) -> ExtraReleaseContext:
    return ExtraReleaseContext(active_tournaments=list(tournaments), next_task_fits_free_gpus=fits)


BUSY = _turn(_task("x", started=True), _task("y"))
DONE = _turn(_task("x", scored=True), possible=None)
IDLE = _turn(_task("x"), _task("y"))


class TestTheExtraRelease:
    def test_every_tournament_in_its_boss_round_and_busy_with_free_gpus_releases_the_next_task(self):
        context = _context(
            ActiveTournament(tournament_id="text", in_boss_round=True, turn=BUSY),
            ActiveTournament(tournament_id="image", in_boss_round=True, turn=DONE),
            ActiveTournament(tournament_id="quant", in_boss_round=True, turn=None),
        )
        turn = _turn(_task("a", started=True), _task("c", hours=5.0), _task("b", hours=2.0))

        assert allows_extra_release(context)
        assert released_task_ids(turn, context) == {"a", "b"}  # the next in order, never more than one per decision

    def test_a_tournament_not_in_its_boss_round_blocks_it(self):
        context = _context(
            ActiveTournament(tournament_id="text", in_boss_round=True, turn=BUSY),
            ActiveTournament(tournament_id="quant", in_boss_round=False),
        )

        assert not allows_extra_release(context)
        assert released_task_ids(_turn(_task("a", started=True), _task("b")), context) == {"a"}

    def test_a_boss_round_with_nothing_in_flight_but_tasks_to_start_blocks_it(self):
        context = _context(
            ActiveTournament(tournament_id="text", in_boss_round=True, turn=BUSY),
            ActiveTournament(tournament_id="image", in_boss_round=True, turn=IDLE),
        )

        assert not allows_extra_release(context)

    def test_no_free_gpus_block_it(self):
        busy = ActiveTournament(tournament_id="text", in_boss_round=True, turn=BUSY)

        assert not allows_extra_release(_context(busy, fits=False))

    def test_no_active_tournament_listed_blocks_it(self):
        assert not allows_extra_release(_context())

    def test_an_impossible_crown_or_unknown_hours_block_it(self):
        context = _context(ActiveTournament(tournament_id="text", in_boss_round=True, turn=BUSY))

        assert released_task_ids(_turn(_task("a", started=True), _task("b"), possible=False), context) == {"a"}
        assert released_task_ids(_turn(_task("a", started=True), _task("b", hours=None)), context) == {"a"}


# ----- each tournament type through the real readers ----------------------------------------------------------------


@dataclass
class Spec:
    task_type: TaskType
    gpus: int
    hours: float
    seed_role: SeedRole | None = None


LAYOUTS = {
    TournamentType.TEXT: [
        Spec(TaskType.GRPOTASK, 2, 3.0),
        Spec(TaskType.DPOTASK, 2, 1.0),
        Spec(TaskType.CHATTASK, 2, 2.0, SeedRole.TEXT_CONTINUOUS),
    ],
    TournamentType.IMAGE: [Spec(TaskType.IMAGETASK, 1, 2.0), Spec(TaskType.IMAGETASK, 1, 1.0), Spec(TaskType.IMAGETASK, 1, 3.0)],
    TournamentType.QUANT: [
        Spec(TaskType.QUANTFREEFORMTASK, 1, 4.0, SeedRole.BOSS_R2_FREEFORM),
        Spec(TaskType.QUANTFIXEDTASK, 2, 1.0, SeedRole.BOSS_R3_FIXED),
        Spec(TaskType.QUANTFREEFORMTASK, 1, 3.0, SeedRole.BOSS_CONTINUOUS_FREEFORM),
        Spec(TaskType.QUANTFIXEDTASK, 1, 5.0, SeedRole.BOSS_CONTINUOUS_FIXED),
    ],
}


@dataclass
class Round:
    """A boss round in play: every task TRAINING with both players' rows pending (the text boss's run on its seed made at
    tournament start), none scored. ``outcomes`` is the head-to-head of each task once scored."""

    tournament_type: TournamentType
    tasks: list[SimpleNamespace] = field(default_factory=list)
    rows: dict[str, dict[str, str]] = field(default_factory=dict)
    seeds: dict[str, SeedRole] = field(default_factory=dict)
    outcomes: dict[str, HeadToHeadOutcome] = field(default_factory=dict)
    boss_entry_failed: set[str] = field(default_factory=set)
    closed: list[str] = field(default_factory=list)
    # Seconds since each task's training rows last changed; 0 (just now) unless a test sets it.
    ages: dict[str, float] = field(default_factory=dict)
    cancelled: list[str] = field(default_factory=list)
    trainer_cancels: list[tuple[str, str]] = field(default_factory=list)

    def in_order(self) -> list[SimpleNamespace]:
        return sorted(self.tasks, key=lambda task: task.hours_to_complete * task.gpus)

    def play(self, task: SimpleNamespace, outcome: HeadToHeadOutcome = HeadToHeadOutcome.WIN) -> None:
        """Both players trained the task and it is scored."""
        task.status = TaskStatus.SUCCESS
        self.rows[task.task_id] = {BOSS: TrainingStatus.SUCCESS.value, CHALLENGER: TrainingStatus.SUCCESS.value}
        self.outcomes[task.task_id] = outcome

    def start(self, task: SimpleNamespace) -> None:
        self.rows[task.task_id][CHALLENGER] = TrainingStatus.TRAINING.value

    def trained(self, task: SimpleNamespace, seconds_ago: float) -> None:
        """Both players' training is over, the last one ``seconds_ago``; the task is being evaluated."""
        task.status = TaskStatus.EVALUATING
        self.rows[task.task_id] = {BOSS: TrainingStatus.SUCCESS.value, CHALLENGER: TrainingStatus.SUCCESS.value}
        self.ages[task.task_id] = seconds_ago

    async def held(self, task: SimpleNamespace, hotkey: str, hold=None) -> bool:
        row = SimpleNamespace(task=SimpleNamespace(task_id=task.task_id, task_type=task.task_type, status=task.status))
        row.hotkey, row.priority = hotkey, 2
        return await (hold or orchestrator.BossRoundOrderHold(SimpleNamespace(psql_db=None))).holds_in(row, TID)

    async def released(self) -> list[str]:
        """The tasks whose challenger row this cycle's hold lets through, in play order (the boss's row on a task is released
        with it, except its upfront run on a text seed, which is never held)."""
        hold = orchestrator.BossRoundOrderHold(SimpleNamespace(psql_db=None))
        return [task.task_id for task in self.in_order() if not await self.held(task, CHALLENGER, hold)]

    async def close(self) -> bool:
        return await tm._close_boss_round_early(
            TournamentRoundData(
                round_id=ROUND_ID, tournament_id=TID, round_number=4, round_type=RoundType.KNOCKOUT, is_final_round=True
            ),
            SimpleNamespace(psql_db=None),
        )


@pytest.fixture(params=list(LAYOUTS), ids=lambda tournament_type: tournament_type.value)
def boss_round(request, monkeypatch) -> Round:
    tournament_type = request.param
    state = Round(tournament_type)
    for index, spec in enumerate(LAYOUTS[tournament_type]):
        task_id = f"00000000-0000-0000-0000-{index:012d}"
        task = SimpleNamespace(
            task_id=task_id,
            task_type=spec.task_type,
            status=TaskStatus.TRAINING,
            hours_to_complete=spec.hours,
            gpus=spec.gpus,
            model_id="org/model",
        )
        state.tasks.append(task)
        state.rows[task_id] = {BOSS: TrainingStatus.PENDING.value, CHALLENGER: TrainingStatus.PENDING.value}
        if spec.seed_role is not None:
            state.seeds[task_id] = spec.seed_role
        if spec.seed_role == SeedRole.TEXT_CONTINUOUS:
            state.rows[task_id][BOSS] = TrainingStatus.SUCCESS.value
    tasks = {task.task_id: task for task in state.tasks}
    round_data = TournamentRoundData(
        round_id=ROUND_ID, tournament_id=TID, round_number=4, round_type=RoundType.KNOCKOUT, is_final_round=True
    )

    async def seed_of(task_id, _db):
        role = state.seeds.get(str(task_id))
        return SimpleNamespace(role=role) if role else None

    async def head_to_heads(_tournament, challenger, scored, _db):
        assert challenger == CHALLENGER
        boss_round = [
            HeadToHead(task_id=str(task.task_id), label="x", task_type=tasks[str(task.task_id)].task_type, outcome=outcome)
            for task in scored
            if (outcome := state.outcomes.get(str(task.task_id))) is not None
        ]
        earlier = [
            HeadToHead(task_id=f"r{n}", label="x", task_type=TaskType.DPOTASK, outcome=HeadToHeadOutcome.WIN) for n in (1, 2, 3)
        ]
        return rr.ChallengerHeadToHeads(rounds=earlier, boss_round=boss_round)

    async def close_unstarted(task_id, ignored_hotkey, _db):
        task = tasks[str(task_id)]
        runs = {hotkey: status for hotkey, status in state.rows[str(task_id)].items() if hotkey != ignored_hotkey}
        if task.status not in task_sql.UNSTARTED_TASK_STATUSES or any(status != "pending" for status in runs.values()):
            return False
        task.status = TaskStatus.SUCCESS
        state.closed.append(str(task_id))
        return True

    async def statuses(task_id, _db):
        return dict(state.rows[str(task_id)])

    async def training_rows(task_id, _db):
        return [
            TrainingRowAge(
                hotkey=hotkey,
                status=TrainingStatus(status),
                seconds_since_update=state.ages.get(str(task_id), 0.0),
                trainer_ip="1.2.3.4",
            )
            for hotkey, status in state.rows[str(task_id)].items()
        ]

    async def close_cancelled(task_id, ignored_hotkey, _db):
        task = tasks[str(task_id)]
        if task.status != TaskStatus.TRAINING:
            return None
        task.status = TaskStatus.SUCCESS
        running = []
        for hotkey, status in state.rows[str(task_id)].items():
            if hotkey != ignored_hotkey:
                if status == TrainingStatus.TRAINING.value:
                    running.append((hotkey, "1.2.3.4"))
                state.rows[str(task_id)][hotkey] = TrainingStatus.PENDING.value
        state.cancelled.append(str(task_id))
        return running

    async def trainer_cancel(_ip, task_id, hotkey, _reason):
        state.trainer_cancels.append((task_id, hotkey))
        return True

    async def evaluation_rows(task_id, _db):
        return [{"hotkey": BOSS, "evaluation_status": "success"}]

    tournament = TournamentData(tournament_id=TID, tournament_type=tournament_type)
    registered = [TournamentTask(tournament_id=TID, round_id=ROUND_ID, task_id=task_id) for task_id in tasks]
    for name, fake in [
        ("get_tournament", AsyncMock(return_value=tournament)),
        ("is_seeded_text_tournament", AsyncMock(return_value=True)),
        ("is_planned_image_tournament", AsyncMock(return_value=True)),
        ("get_tournament_rounds", AsyncMock(return_value=[round_data])),
        ("get_tournament_tasks", AsyncMock(return_value=registered)),
        ("get_tournament_pairs", AsyncMock(return_value=[SimpleNamespace(hotkey1=CHALLENGER, hotkey2=BOSS)])),
        ("get_task", AsyncMock(side_effect=lambda task_id, _db: tasks.get(str(task_id)))),
        ("get_training_status_for_task", statuses),
        ("get_training_row_ages_for_task", training_rows),
        ("get_seed_task_by_task_id", seed_of),
        ("boss_side_seed_failure", AsyncMock(return_value=None)),
        ("boss_compression_entry_failed", AsyncMock(side_effect=lambda task_id, _db: str(task_id) in state.boss_entry_failed)),
        ("get_task_failure_review", AsyncMock(return_value=None)),
        ("get_task_gpu_requirement", lambda task: GPUS[task.gpus]),
        ("challenger_head_to_heads", head_to_heads),
        ("_CROWN_VERDICTS", {}),
        ("_GPU_REQUIREMENTS", {}),
    ]:
        monkeypatch.setattr(rr, name, fake)
    monkeypatch.setattr(task_sql, "close_unstarted_task", close_unstarted)
    monkeypatch.setattr(task_sql, "close_cancelled_task", close_cancelled)
    monkeypatch.setattr(boss_round_cancel, "cancel_trainer_run", trainer_cancel)
    monkeypatch.setattr(boss_round_cancel.gpu_cost_sql, "finish_cost_run", AsyncMock())
    monkeypatch.setattr(task_sql, "get_task_evaluation_rows", evaluation_rows)
    monkeypatch.setattr(tm, "get_training_status_for_task", statuses)
    monkeypatch.setattr(
        orchestrator.tournament_sql,
        "get_tournament_task_by_task_id",
        AsyncMock(side_effect=lambda task_id, _db: SimpleNamespace(round_id=ROUND_ID) if task_id in tasks else None),
    )
    # Another tournament is still in round 2: never an extra release here.
    monkeypatch.setattr(
        orchestrator.tournament_sql, "get_tournaments_with_status", AsyncMock(return_value=[SimpleNamespace(tournament_id="o")])
    )
    monkeypatch.setattr(
        orchestrator.tournament_sql,
        "get_tournament_rounds",
        AsyncMock(return_value=[SimpleNamespace(round_id="o_round_002", round_number=2, is_final_round=False)]),
    )
    monkeypatch.setattr(orchestrator, "_check_suitable_gpus", AsyncMock(return_value=("1.2.3.4", [0], "NVLINK")))
    return state


class TestEachBossRoundPlaysOneTaskAtATime:
    async def test_the_least_gpu_hours_task_plays_first_for_both_players(self, boss_round):
        first = boss_round.in_order()[0]

        assert await boss_round.released() == [first.task_id]
        assert not await boss_round.held(first, BOSS) and not await boss_round.held(first, CHALLENGER)

    async def test_each_next_task_waits_until_the_one_before_it_is_fully_scored(self, boss_round):
        order = boss_round.in_order()
        for index, task in enumerate(order):
            assert await boss_round.released() == [task.task_id]
            boss_round.start(task)
            task.status = TaskStatus.EVALUATING  # trained, its evaluations not finalised yet
            boss_round.rows[task.task_id] = {BOSS: TrainingStatus.SUCCESS.value, CHALLENGER: TrainingStatus.SUCCESS.value}
            assert await boss_round.released() == [task.task_id]  # in flight; nothing else starts
            boss_round.play(task)
        assert await boss_round.released() == []

    async def test_the_next_task_is_released_once_an_evaluation_has_run_for_the_release_time(self, boss_round):
        first, second, *_ = boss_round.in_order()
        boss_round.start(first)
        boss_round.trained(first, seconds_ago=t_cst.BOSS_ROUND_EVAL_RELEASE_SECONDS - 1)
        assert await boss_round.released() == [first.task_id]

        boss_round.ages[first.task_id] = t_cst.BOSS_ROUND_EVAL_RELEASE_SECONDS
        assert await boss_round.released() == [first.task_id, second.task_id]

    async def test_a_task_whose_trainings_mostly_failed_keeps_blocking(self, boss_round):
        first, *_ = boss_round.in_order()
        boss_round.trained(first, seconds_ago=10 * t_cst.BOSS_ROUND_EVAL_RELEASE_SECONDS)
        boss_round.rows[first.task_id] = {BOSS: TrainingStatus.FAILURE.value, CHALLENGER: TrainingStatus.FAILURE.value}

        assert await boss_round.released() == [first.task_id]  # waits for a review of its failed trainings

    async def test_a_task_with_a_run_still_training_blocks_however_long_ago_another_ended(self, boss_round):
        first, *_ = boss_round.in_order()
        boss_round.rows[first.task_id] = {BOSS: TrainingStatus.SUCCESS.value, CHALLENGER: TrainingStatus.TRAINING.value}
        boss_round.ages[first.task_id] = 10 * t_cst.BOSS_ROUND_EVAL_RELEASE_SECONDS

        assert await boss_round.released() == [first.task_id]

    async def test_a_task_still_in_prep_holds_every_release(self, boss_round):
        boss_round.in_order()[-1].status = TaskStatus.PREPARING_DATA

        assert await boss_round.released() == []

    async def test_tasks_already_started_keep_running_and_nothing_else_starts(self, boss_round):
        order = boss_round.in_order()
        for task in order[1:]:
            boss_round.start(task)

        assert await boss_round.released() == [task.task_id for task in order[1:]]


class TestEachBossRoundStopsOnceTheBossIsSafe:
    async def test_an_impossible_crown_closes_the_unstarted_tasks_and_completes_the_round(self, boss_round):
        first, *rest = boss_round.in_order()
        boss_round.play(first, HeadToHeadOutcome.BEYOND)

        assert await boss_round.released() == []
        assert await boss_round.close()
        assert sorted(boss_round.closed) == sorted(task.task_id for task in rest)
        assert all(task.status == TaskStatus.SUCCESS for task in rest)
        for task in rest:  # nothing deleted: every row stays where it was, pending and never fetched
            assert boss_round.rows[task.task_id][CHALLENGER] == TrainingStatus.PENDING.value
            assert await boss_round.held(task, CHALLENGER)

    async def test_a_possible_crown_plays_on(self, boss_round):
        first, second, *_ = boss_round.in_order()
        boss_round.play(first, HeadToHeadOutcome.WITHIN_LARGER)

        assert not await boss_round.close()
        assert boss_round.closed == []
        assert await boss_round.released() == [second.task_id]

    async def test_a_task_still_training_is_cancelled_and_the_round_completes(self, boss_round):
        first, second, *rest = boss_round.in_order()
        boss_round.play(first, HeadToHeadOutcome.BEYOND)
        boss_round.start(second)

        assert not await boss_round.close()  # cancels the task still training; rechecked next cycle
        assert boss_round.cancelled == [second.task_id]
        assert boss_round.trainer_cancels == [(second.task_id, CHALLENGER)]
        assert second.status == TaskStatus.SUCCESS
        assert boss_round.rows[second.task_id][CHALLENGER] == TrainingStatus.PENDING.value

        assert await boss_round.close()  # now read as unplayed: the rest is closed and the round is complete
        assert sorted(boss_round.closed) == sorted(task.task_id for task in rest)
        assert await boss_round.released() == []

    async def test_a_task_past_training_is_not_cancelled_and_the_round_waits_for_its_score(self, boss_round):
        first, second, *rest = boss_round.in_order()
        boss_round.play(first, HeadToHeadOutcome.BEYOND)
        boss_round.trained(second, seconds_ago=0)

        assert not await boss_round.close()  # closed the rest; the round waits for the evaluation in flight
        assert boss_round.cancelled == []
        assert sorted(boss_round.closed) == sorted(task.task_id for task in rest)
        assert second.status == TaskStatus.EVALUATING

    async def test_a_task_released_during_a_long_evaluation_is_cancelled_when_that_evaluation_ends_the_crown(
        self, boss_round
    ):
        first, second, *_ = boss_round.in_order()
        boss_round.trained(first, seconds_ago=t_cst.BOSS_ROUND_EVAL_RELEASE_SECONDS)
        assert await boss_round.released() == [first.task_id, second.task_id]
        boss_round.start(second)

        boss_round.play(first, HeadToHeadOutcome.BEYOND)
        assert not await boss_round.close()
        assert boss_round.cancelled == [second.task_id]
        assert boss_round.trainer_cancels == [(second.task_id, CHALLENGER)]


class TestARoundThatCannotBeRead:
    async def test_a_crown_evaluation_fault_is_alerted_once_and_the_round_waits(self, boss_round, monkeypatch):
        alerts = AsyncMock()
        monkeypatch.setattr(tm, "_notify_discord", alerts)
        monkeypatch.setattr(tm, "_CROWN_EVALUATION_FAULT_ROUNDS_ALERTED", set())
        monkeypatch.setattr(rr, "challenger_head_to_heads", AsyncMock(side_effect=rr.CrownEvaluationFault(["t1"])))
        monkeypatch.setattr(tm, "get_tournament", rr.get_tournament)

        for _ in range(3):
            assert not await boss_round.close()
            assert await boss_round.released() == []

        alerts.assert_awaited_once()
        assert "t1" in alerts.await_args.args[0]
        assert boss_round.closed == []


class TestAStalledRound:
    @pytest.fixture(autouse=True)
    def clock(self, monkeypatch):
        self.now = 1000.0
        self.alerts = AsyncMock()
        monkeypatch.setattr(tm.time, "monotonic", lambda: self.now)
        monkeypatch.setattr(tm, "_notify_discord", self.alerts)
        monkeypatch.setattr(tm, "_BOSS_ROUND_STALLED_SINCE", {})
        monkeypatch.setattr(tm, "_BOSS_ROUND_STALL_ALERTED", set())

    async def test_a_task_in_prep_past_the_threshold_is_named_once(self, boss_round):
        blocking = boss_round.in_order()[-1]
        blocking.status = TaskStatus.PREPARING_DATA

        await boss_round.close()
        self.now += t_cst.BOSS_ROUND_STALL_ALERT_SECONDS - 1
        await boss_round.close()
        self.alerts.assert_not_awaited()

        self.now += 1
        await boss_round.close()
        await boss_round.close()
        self.alerts.assert_awaited_once()
        assert blocking.task_id in self.alerts.await_args.args[0] and "preparing_data" in self.alerts.await_args.args[0]
        assert boss_round.closed == []  # nothing else changes

    async def test_the_wait_restarts_once_the_round_moves(self, boss_round):
        blocking = boss_round.in_order()[-1]
        blocking.status = TaskStatus.PREPARING_DATA
        await boss_round.close()

        self.now += t_cst.BOSS_ROUND_STALL_ALERT_SECONDS
        blocking.status = TaskStatus.TRAINING
        await boss_round.close()
        blocking.status = TaskStatus.PREPARING_DATA
        await boss_round.close()

        self.alerts.assert_not_awaited()


class TestTheScoredSignal:
    async def test_a_task_waiting_for_review_of_its_failed_trainings_is_not_scored(self, boss_round, monkeypatch):
        first = boss_round.in_order()[0]
        boss_round.play(first)
        boss_round.rows[first.task_id] = {BOSS: TrainingStatus.FAILURE.value, CHALLENGER: TrainingStatus.FAILURE.value}

        assert not await rr.boss_round_task_scored(first, None)

        review = SimpleNamespace(status=rr.TaskFailureReviewStatus.APPROVED)
        monkeypatch.setattr(rr, "get_task_failure_review", AsyncMock(return_value=review))
        assert await rr.boss_round_task_scored(first, None)


@pytest.mark.parametrize(
    "status, entry_failed, scored",
    [
        (TaskStatus.FAILURE, True, True),  # both runs came to nothing: the boss keeps the task by default
        (TaskStatus.FAILURE, False, False),
        (TaskStatus.EVALUATING, False, False),
    ],
)
async def test_a_compression_task_with_the_bosss_entry_failed_is_scored(monkeypatch, status, entry_failed, scored):
    monkeypatch.setattr(rr, "boss_side_seed_failure", AsyncMock(return_value=None))
    monkeypatch.setattr(rr, "boss_compression_entry_failed", AsyncMock(return_value=entry_failed))
    task = SimpleNamespace(task_id="t", task_type=TaskType.QUANTFIXEDTASK, status=status)

    assert await rr.boss_round_task_scored(task, None) == scored


async def test_a_compression_seed_dead_on_the_bosss_side_is_scored(monkeypatch):
    monkeypatch.setattr(rr, "boss_side_seed_failure", AsyncMock(return_value=SeedRole.BOSS_R3_FIXED))
    task = SimpleNamespace(task_id="t", task_type=TaskType.QUANTFIXEDTASK, status=TaskStatus.PREP_TASK_FAILURE)

    assert await rr.boss_round_task_scored(task, None)


@pytest.mark.parametrize(
    "role, played",
    [(SeedRole.TEXT_CONTINUOUS, False), (SeedRole.BOSS_CONTINUOUS_FREEFORM, True), (None, True)],
)
async def test_only_a_text_seeds_upfront_boss_run_does_not_count_as_played(monkeypatch, role, played):
    monkeypatch.setattr(
        rr, "get_training_status_for_task", AsyncMock(return_value={BOSS: "success", CHALLENGER: "pending"})
    )
    monkeypatch.setattr(rr, "get_seed_task_by_task_id", AsyncMock(return_value=SimpleNamespace(role=role) if role else None))

    assert await rr.boss_round_task_played("t", None) == played


class TestTheTrainerCancelCall:
    async def test_an_unreachable_trainer_is_logged_not_raised(self, monkeypatch):
        class Unreachable:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def post(self, *args, **kwargs):
                raise boss_round_cancel.httpx.ConnectError("unreachable")

        monkeypatch.setattr(boss_round_cancel.httpx, "AsyncClient", Unreachable)

        assert not await boss_round_cancel.cancel_trainer_run("1.2.3.4", "t", "hk", "test")

    async def test_the_trainer_answer_says_whether_a_run_was_stopped(self, monkeypatch):
        posted = []

        class Trainer:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def post(self, url, json):
                posted.append((url, json))
                request = boss_round_cancel.httpx.Request("POST", url)
                return boss_round_cancel.httpx.Response(200, json={"cancelled": True}, request=request)

        monkeypatch.setattr(boss_round_cancel.httpx, "AsyncClient", Trainer)

        assert await boss_round_cancel.cancel_trainer_run("1.2.3.4", "t", "hk", "test")
        assert posted == [("http://1.2.3.4:8001/v1/trainer/cancel_training", {"task_id": "t", "hotkey": "hk", "reason": "test"})]
