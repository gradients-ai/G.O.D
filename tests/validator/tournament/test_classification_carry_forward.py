"""_carry_forward_classification: round 3's classification winner becomes the lineage's next base.

Unit tests mock the DB seams (round 3's tasks, get_task, the ranked lowest-loss pick, advance) and assert the routing:
the winner carried under the classification lineage with round 3's id and the task's id (so the cursor moves past that
task's chunk), idempotent on the round id, None still advancing, a fallback week advancing nothing, exclude_hotkeys
reaching the pick, the continuous lineage's row never touched. The flow tests drive the real advance_tournament over the
in-memory seeded text tournament of test_text_boss_round_crown (Cup) and check every completion path carries it.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core.constants.environments import TrainingStartPoint
from core.models.task_models import TaskType
from tests.validator.tournament.test_text_boss_round_crown import BOSS
from tests.validator.tournament.test_text_boss_round_crown import BOSS_SCORE
from tests.validator.tournament.test_text_boss_round_crown import CHALLENGER
from tests.validator.tournament.test_text_boss_round_crown import LINEAGE as CONTINUOUS_LINEAGE
from tests.validator.tournament.test_text_boss_round_crown import RUNNER_UP
from tests.validator.tournament.test_text_boss_round_crown import TID
from tests.validator.tournament.test_text_boss_round_crown import WIN
from tests.validator.tournament.test_text_boss_round_crown import Cup
from validator.scoring.tasks import RANKED_REASON_PREFIXES
from validator.tournament import classification as cls_cst
from validator.tournament import task_creator
from validator.tournament import tournament_manager as tm
from validator.tournament.models import RoundStatus
from validator.tournament.models import RoundType
from validator.tournament.models import SeedRole
from validator.tournament.models import TournamentData
from validator.tournament.models import TournamentRoundData
from validator.tournament.models import TournamentStatus
from validator.tournament.models import TournamentType


CLS_LINEAGE, _SEED = cls_cst.round_three_lineage()
PSQL = object()
R3_ID = f"{TID}_round_003"


def _classification_task(task_id="cls-task"):
    return SimpleNamespace(
        task_id=task_id,
        task_type=TaskType.INSTRUCTTEXTTASK,
        training_start_point=TrainingStartPoint.CONTINUOUS_SFT,
        ds=cls_cst.classification_ds(CLS_LINEAGE, "c0003"),
    )


def _tournament(tournament_type=TournamentType.TEXT):
    return TournamentData(tournament_id=TID, tournament_type=tournament_type, status=TournamentStatus.ACTIVE)


class _Cursor:
    """advance_continuous_sft_state's contract: per lineage, idempotent on the source round id, +1 past the task's chunk."""

    def __init__(self, chunk_index_by_task: dict[str, int]):
        self.chunk_index_by_task = chunk_index_by_task
        self.state: dict[str, dict] = {}
        self.calls: list[tuple] = []

    async def advance(self, lineage, winner_repo, source_round_id, psql_db, task_id=None):
        self.calls.append((lineage, winner_repo, source_round_id, task_id))
        row = self.state.setdefault(lineage, {"train_index": 0, "repo": None, "round": None})
        if row["round"] == source_round_id:
            return
        row["train_index"] = max(row["train_index"], self.chunk_index_by_task[str(task_id)] + 1)
        row["repo"] = winner_repo or row["repo"]
        row["round"] = source_round_id


def _wire(monkeypatch, *, tasks, results, chunk_index=3, seeded=True):
    """tasks: round 3's task objects. results: task_id -> [(hotkey, repo, loss)] of the ranked results."""
    monkeypatch.setattr(tm.seeds_sql, "is_seeded_text_tournament", AsyncMock(return_value=seeded))
    rows = [SimpleNamespace(task_id=t.task_id) for t in tasks]
    monkeypatch.setattr(tm, "get_tournament_tasks", AsyncMock(side_effect=lambda rid, _db: rows if rid == R3_ID else []))
    by_id = {str(t.task_id): t for t in tasks}
    monkeypatch.setattr(tm.task_sql, "get_task", AsyncMock(side_effect=lambda task_id, _db: by_id.get(str(task_id))))

    async def pick(task_id, _db, *, ranked_reason_prefixes, exclude_hotkeys=()):
        assert tuple(ranked_reason_prefixes) == RANKED_REASON_PREFIXES
        left = [(loss, repo) for hotkey, repo, loss in results.get(str(task_id), []) if hotkey not in set(exclude_hotkeys)]
        return min(left)[1] if left else None

    monkeypatch.setattr(tm.task_sql, "get_lowest_loss_ranked_repo_for_task", AsyncMock(side_effect=pick))
    cursor = _Cursor({str(t.task_id): chunk_index for t in tasks})
    monkeypatch.setattr(tm, "advance_continuous_sft_state", cursor.advance)
    return cursor


class TestTheCarry:
    async def test_the_winner_is_carried_and_the_cursor_moves_past_the_chunk(self, monkeypatch):
        cursor = _wire(
            monkeypatch,
            tasks=[_classification_task()],
            results={"cls-task": [(BOSS, "boss/repo", 0.31), (CHALLENGER, "miner/best", 0.22), (RUNNER_UP, "miner/2nd", 0.4)]},
        )

        await tm._carry_forward_classification(_tournament(), PSQL)

        assert cursor.calls == [(CLS_LINEAGE, "miner/best", R3_ID, "cls-task")]
        assert cursor.state[CLS_LINEAGE] == {"train_index": 4, "repo": "miner/best", "round": R3_ID}

    async def test_the_boss_can_be_the_carried_winner(self, monkeypatch):
        cursor = _wire(
            monkeypatch, tasks=[_classification_task()], results={"cls-task": [(BOSS, "boss/repo", 0.1), (CHALLENGER, "m", 0.2)]}
        )

        await tm._carry_forward_classification(_tournament(), PSQL)

        assert cursor.state[CLS_LINEAGE]["repo"] == "boss/repo"

    async def test_idempotent_on_the_round_id(self, monkeypatch):
        cursor = _wire(monkeypatch, tasks=[_classification_task()], results={"cls-task": [(CHALLENGER, "miner/best", 0.2)]})

        await tm._carry_forward_classification(_tournament(), PSQL)
        await tm._carry_forward_classification(_tournament(), PSQL)

        assert cursor.state[CLS_LINEAGE]["train_index"] == 4

    async def test_no_valid_result_keeps_the_previous_repo_and_still_advances(self, monkeypatch):
        cursor = _wire(monkeypatch, tasks=[_classification_task()], results={})
        cursor.state[CLS_LINEAGE] = {"train_index": 3, "repo": "last/week", "round": "older_round"}

        await tm._carry_forward_classification(_tournament(), PSQL)

        assert cursor.calls == [(CLS_LINEAGE, None, R3_ID, "cls-task")]
        assert cursor.state[CLS_LINEAGE] == {"train_index": 4, "repo": "last/week", "round": R3_ID}

    async def test_a_fallback_week_advances_nothing(self, monkeypatch):
        fallback = SimpleNamespace(
            task_id="fallback", task_type=TaskType.INSTRUCTTEXTTASK, training_start_point=TrainingStartPoint.DEFAULT, ds="org/d"
        )
        cursor = _wire(monkeypatch, tasks=[fallback], results={"fallback": [(CHALLENGER, "miner/x", 0.1)]})

        await tm._carry_forward_classification(_tournament(), PSQL)

        assert cursor.calls == []

    async def test_a_round_three_never_reached_advances_nothing(self, monkeypatch):
        cursor = _wire(monkeypatch, tasks=[], results={})

        await tm._carry_forward_classification(_tournament(), PSQL)

        assert cursor.calls == []

    async def test_a_disqualified_miners_repo_is_not_carried(self, monkeypatch):
        cursor = _wire(
            monkeypatch,
            tasks=[_classification_task()],
            results={"cls-task": [(CHALLENGER, "cheat/repo", 0.05), (BOSS, "boss/repo", 0.3), (RUNNER_UP, "miner/2nd", 0.2)]},
        )

        await tm._carry_forward_classification(_tournament(), PSQL, exclude_hotkeys=[CHALLENGER])

        assert cursor.calls == [(CLS_LINEAGE, "miner/2nd", R3_ID, "cls-task")]

    async def test_the_continuous_lineage_row_is_untouched(self, monkeypatch):
        cursor = _wire(monkeypatch, tasks=[_classification_task()], results={"cls-task": [(CHALLENGER, "m", 0.2)]})
        cursor.state[CONTINUOUS_LINEAGE] = {"train_index": 9, "repo": "cont/repo", "round": "r"}

        await tm._carry_forward_classification(_tournament(), PSQL)

        assert {call[0] for call in cursor.calls} == {CLS_LINEAGE}
        assert cursor.state[CONTINUOUS_LINEAGE] == {"train_index": 9, "repo": "cont/repo", "round": "r"}

    @pytest.mark.parametrize("tournament_type,seeded", [(TournamentType.TEXT, False), (TournamentType.IMAGE, True)])
    async def test_a_no_op_for_any_other_tournament(self, monkeypatch, tournament_type, seeded):
        cursor = _wire(monkeypatch, tasks=[_classification_task()], results={"cls-task": [(CHALLENGER, "m", 0.2)]}, seeded=seeded)

        await tm._carry_forward_classification(_tournament(tournament_type), PSQL)

        assert cursor.calls == []

    async def test_a_failed_advance_propagates(self, monkeypatch):
        _wire(monkeypatch, tasks=[_classification_task()], results={"cls-task": [(CHALLENGER, "m", 0.2)]})
        monkeypatch.setattr(tm, "advance_continuous_sft_state", AsyncMock(side_effect=RuntimeError("db down")))

        with pytest.raises(RuntimeError, match="db down"):
            await tm._carry_forward_classification(_tournament(), PSQL)


# ----- every completion path ------------------------------------------------------------------------------------------


def _make_round_three_classification(cup: Cup) -> SimpleNamespace:
    """Cup's round-3 task (a GRPO task there) turned into the classification lineage's task."""
    (row,) = cup.round_tasks(R3_ID)
    task = cup.tasks[str(row.task_id)]
    task.task_type = TaskType.INSTRUCTTEXTTASK
    task.training_start_point = TrainingStartPoint.CONTINUOUS_SFT
    task.ds = cls_cst.classification_ds(CLS_LINEAGE, "c0000")
    assert cls_cst.is_classification_task(task)
    return task


def _ranked_pick(monkeypatch, winner_of):
    """The ranked lowest-loss pick: winner_of(exclude_hotkeys) -> repo; the exclusions it was asked for are recorded."""
    excluded: list[list[str]] = []

    async def pick(task_id, _db, *, ranked_reason_prefixes, exclude_hotkeys=()):
        excluded.append(sorted(exclude_hotkeys))
        return winner_of(set(exclude_hotkeys))

    monkeypatch.setattr(tm.task_sql, "get_lowest_loss_ranked_repo_for_task", pick)
    return excluded


def _classification_carries(cup: Cup) -> list[tuple]:
    return [entry for entry in cup.carried if entry[0] == CLS_LINEAGE]


def _continuous_carries(cup: Cup) -> list[tuple]:
    return [entry for entry in cup.carried if entry[0] == CONTINUOUS_LINEAGE]


class TestEveryCompletionPath:
    async def test_ending_after_round_three_carries_it(self, monkeypatch):
        cup = Cup(monkeypatch)
        cup.earlier_rounds([(BOSS_SCORE, BOSS_SCORE)] * 3)  # no wins: the crown is out of reach after round 3
        task = _make_round_three_classification(cup)
        cup.seed_task = cup.add_task(continuous=True, task_id=cup.seed.task_id)
        _ranked_pick(monkeypatch, lambda _excluded: "miner/r3-best")
        round_three = TournamentRoundData(
            round_id=R3_ID, tournament_id=TID, round_number=3, round_type=RoundType.GROUP, status=RoundStatus.COMPLETED
        )

        await cup.advance(completed=round_three)

        assert cup.winners_set == [BOSS]
        assert _classification_carries(cup) == [(CLS_LINEAGE, "miner/r3-best", R3_ID, str(task.task_id))]
        assert len(_continuous_carries(cup)) == 1

    @pytest.fixture
    async def boss_round_played(self, monkeypatch):
        """Rounds 1-3 won by the challenger (round 3 the classification task), the boss round's seven tasks to be scored."""
        cup = Cup(monkeypatch)
        cup.earlier_rounds([(BOSS_SCORE, WIN)] * 3)
        cup.r3_classification = _make_round_three_classification(cup)
        await cup.start_boss_round()
        await task_creator.create_seeded_text_big_task(TID, cup.final_round.round_id, cup.config)
        cup.assign_everything()
        return cup

    @staticmethod
    def _score_boss_round(cup: Cup, result: float) -> None:
        text_r3 = next(seed for seed in cup.seeds if seed.role == SeedRole.TEXT_R3)
        for task in (
            cup.boss_round_task(continuous=True),
            cup.tasks[str(text_r3.task_id)],
            cup.boss_round_task(TaskType.DPOTASK),
        ):
            cup.score(task, BOSS_SCORE, result)
        big = next(t for t in cup.tasks.values() if task_creator.is_text_big_task(t))
        cup.score(big, BOSS_SCORE, result)

    async def test_a_crowned_challenger_carries_it(self, boss_round_played, monkeypatch):
        cup = boss_round_played
        self._score_boss_round(cup, WIN)
        excluded = _ranked_pick(monkeypatch, lambda _excluded: "miner/r3-best")

        await cup.advance()

        assert cup.placements and cup.placements[0][1] == CHALLENGER
        assert _classification_carries(cup) == [
            (CLS_LINEAGE, "miner/r3-best", R3_ID, str(cup.r3_classification.task_id))
        ]
        assert excluded == [[]]
        assert len(_continuous_carries(cup)) == 1

    async def test_a_boss_that_holds_carries_it(self, boss_round_played, monkeypatch):
        cup = boss_round_played
        self._score_boss_round(cup, 1100.0)
        _ranked_pick(monkeypatch, lambda _excluded: "boss/r3-repo")

        await cup.advance()

        assert cup.placements and cup.placements[0][1] == BOSS
        assert _classification_carries(cup) == [(CLS_LINEAGE, "boss/r3-repo", R3_ID, str(cup.r3_classification.task_id))]

    async def test_a_disqualified_challengers_repo_is_never_carried(self, boss_round_played, monkeypatch):
        cup = boss_round_played
        self._score_boss_round(cup, WIN)
        monkeypatch.setattr(
            tm,
            "resolve_stored_boss_code_review",
            AsyncMock(return_value=SimpleNamespace(halt=False, disqualified=True, replacement_hotkey=RUNNER_UP)),
        )
        monkeypatch.setattr(tm, "get_tournament_participant", AsyncMock(return_value=None))
        excluded = _ranked_pick(monkeypatch, lambda ex: "runner/repo" if CHALLENGER in ex else "cheat/repo")

        await cup.advance()

        assert excluded == [[CHALLENGER]]
        assert _classification_carries(cup) == [(CLS_LINEAGE, "runner/repo", R3_ID, str(cup.r3_classification.task_id))]

    async def test_a_failed_classification_advance_holds_completion_and_the_retry_carries_once(
        self, boss_round_played, monkeypatch
    ):
        cup = boss_round_played
        self._score_boss_round(cup, WIN)
        _ranked_pick(monkeypatch, lambda _excluded: "miner/r3-best")
        working = tm.advance_continuous_sft_state

        async def failing_for_classification(lineage, *args, **kwargs):
            if lineage == CLS_LINEAGE:
                raise RuntimeError("db down")
            return await working(lineage, *args, **kwargs)

        monkeypatch.setattr(tm, "advance_continuous_sft_state", failing_for_classification)
        await cup.advance()
        assert cup.winners_set == [] and cup.placements == []

        monkeypatch.setattr(tm, "advance_continuous_sft_state", working)
        await cup.advance()

        assert len(_classification_carries(cup)) == 1 and cup.placements

    async def test_no_challenger_left_after_round_one_carries_nothing(self, monkeypatch):
        cup = Cup(monkeypatch)
        _ranked_pick(monkeypatch, lambda _excluded: "never")
        monkeypatch.setattr(tm, "get_tournament_tasks", AsyncMock(return_value=[]))  # round 3 was never created

        await tm._carry_forward_classification(cup.tournament, None)

        assert _classification_carries(cup) == []
