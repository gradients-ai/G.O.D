"""Round 3 of a seeded text tournament plays the classification lineage's task
(task_creator.create_text_round_classification_task).

The round creates one classification task and registers it under its group; a second pass creates nothing. While no
chunk can be served the round holds (the error is raised, so it stays PENDING) with a rate-limited alert; once it has held
for CLASSIFICATION_HOLD_MAX_HOURS it plays one ordinary instruct task instead, and the lineage's cursor does not move. The
boss is assigned to round 3's task, whichever of the two it is. A failed classification task is replaced on the same
lineage, model and chunk, and the boss moves to the replacement with the miners.
"""

from datetime import datetime
from datetime import timedelta
from datetime import timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock
from unittest.mock import MagicMock
from uuid import uuid4

import numpy as np
import pytest

import validator.tournament.task_creator as task_creator
import validator.tournament.tournament_manager as tm
from core.constants.environments import TrainingStartPoint
from core.models.task_models import TaskStatus
from core.models.task_models import TaskType
from core.models.tournament_models import TournamentType
from tests.validator.tournament.test_compression_rounds import _Db
from tests.validator.tournament.test_compression_rounds import cluster  # noqa: F401  (fixture)
from tests.validator.tournament.test_text_round_three_grpo import _GATE_SCHEMA
from validator.db import constants as db_cst
from validator.db.sql import tasks as task_sql
from validator.db.sql import tournament_performance
from validator.db.sql import tournament_seeds as seeds_sql
from validator.db.sql.submissions_and_scoring import StoredLosses
from validator.scoring import tasks as scoring_tasks
from validator.scoring.constants import EMISSION_BURN_HOTKEY
from validator.scoring.models import MinerResultsText
from validator.tasks.datasets import classification_data
from validator.tasks.synthetics import classification as cls_task
from validator.tournament import classification as cls_cst
from validator.tournament import round_results
from validator.tournament.crown import HeadToHeadOutcome
from validator.tournament.models import ContinuousSftState
from validator.tournament.models import GpuRequirement
from validator.tournament.models import Group
from validator.tournament.models import GroupRound
from validator.tournament.models import RoundStatus
from validator.tournament.models import RoundType
from validator.tournament.models import SeedRole
from validator.tournament.models import SeedStatus
from validator.tournament.models import TournamentRoundData
from validator.tournament.models import TournamentSeedTask
from validator.tournament.models import TournamentTask
from validator.tournament.task_reads import TaskReads


TID = "tourn_text_cls"
ROUND_ID = f"{TID}_round_003"
GROUP_ID = f"{ROUND_ID}_group_001"
LINEAGE, SEED = cls_cst.round_three_lineage()
MINERS = ["miner_a", "miner_b"]
TRAIN_URL = "https://content-s3.example/classification/aaaa.json?X-Amz-Signature=train-secret"
TEST_URL = "https://content-s3.example/classification/bbbb.json?X-Amz-Signature=test-secret"


def _chunk_response(index: int) -> dict:
    return {
        "chunk_index": index,
        "ds": f"c{index:04d}",
        "train_s3_url": TRAIN_URL,
        "test_s3_url": TEST_URL,
        "train_sha256": "a" * 64,
        "test_sha256": "b" * 64,
        "chunks_total": 12,
        "chunks_remaining": 12 - index - 1,
        "report": {"train_rows": 40_000, "test_rows": 3_000, "tokenizer_repo": SEED},
    }


class Round3:
    """An in-memory round 3: its tournament_tasks rows, the tasks, the seed rows, the lineage state and the chunk service."""

    def __init__(
        self, monkeypatch, *, train_index: int = 0, round_age_hours: float = 0.0, observed_hours: float | None = None
    ) -> None:
        """observed_hours: how long this process has already seen round 3 hold (None: not yet)."""
        self.mp = monkeypatch
        self.config = SimpleNamespace(keypair=None, psql_db=None, discord_url="https://discord.example/webhook")
        self.registry: list[TournamentTask] = []
        self.tasks: dict[str, object] = {}
        self.seeds: list[TournamentSeedTask] = []
        self.assigned: dict[str, list[str]] = {}
        self.records: list = []
        self.advanced: list = []
        self.state = ContinuousSftState(lineage=LINEAGE, train_index=train_index)
        self.chunk_service = AsyncMock(side_effect=lambda *_a, params, **_k: _chunk_response(params["train_index"]))
        self.round_created_at = datetime.now(timezone.utc) - timedelta(hours=round_age_hours)
        self.fallback = AsyncMock(side_effect=self._fallback_task)
        self.alerts: list[str] = []
        self.observed_hours = observed_hours
        self._wire()

    def _store(self, task):
        task.task_id = uuid4()
        self.tasks[str(task.task_id)] = task
        return task

    async def _fallback_task(self, *_args, **_kwargs):
        return self._store(
            SimpleNamespace(
                task_type=TaskType.INSTRUCTTEXTTASK,
                training_start_point=TrainingStartPoint.DEFAULT,
                ds="org/instruct-dataset",
                model_id="org/small-3b",
                model_params_count=3_000_000_000,
                status=TaskStatus.PENDING,
                hours_to_complete=2,
            )
        )

    def _wire(self) -> None:
        mp = self.mp

        async def add_task(task, _db):
            return self._store(task)

        async def record_chunk(record, _db):
            self.records.append(record)

        async def add_tournament_tasks(rows, _db):
            self.registry.extend(rows)

        async def tournament_tasks(round_id, _db):
            return [row for row in self.registry if row.round_id == round_id]

        async def get_task(task_id, _db):
            return self.tasks.get(str(task_id))

        async def seed_of_task(task_id, _db):
            return next((seed for seed in self.seeds if str(seed.task_id) == str(task_id)), None)

        async def assigned_nodes(task_id, _db):
            return [SimpleNamespace(hotkey=hotkey) for hotkey in self.assigned.get(str(task_id), [])]

        async def assign(task_id, node, _db):
            self.assigned.setdefault(str(task_id), []).append(node.hotkey)

        async def detach(task_id, _tid, _db):
            self.registry = [row for row in self.registry if str(row.task_id) != str(task_id)]

        async def alert(webhook, message):
            self.alerts.append(message)

        # the lineage and the content service (the real create_classification_task runs on them)
        mp.setattr(cls_task, "get_continuous_sft_state", AsyncMock(side_effect=lambda *_: self.state))
        mp.setattr(cls_task, "add_task", add_task)
        mp.setattr(cls_task, "delete_task", AsyncMock())
        mp.setattr(cls_task, "record_continuous_sft_task_chunk", record_chunk)
        mp.setattr(cls_task, "send_to_discord", alert)
        mp.setattr(cls_task, "_LOW_CHUNKS_ALERTED", set())
        mp.setattr(classification_data, "call_content_service", self.chunk_service)
        # the round
        mp.setattr(task_creator.tournament_sql, "get_round_created_at", AsyncMock(side_effect=lambda *_: self.round_created_at))
        mp.setattr(task_creator, "_CLASSIFICATION_HOLD_LAST_ALERTED", {})
        first_seen = {}
        if self.observed_hours is not None:
            first_seen[ROUND_ID] = datetime.now(timezone.utc) - timedelta(hours=self.observed_hours)
        mp.setattr(task_creator, "_CLASSIFICATION_HOLD_FIRST_SEEN", first_seen)

        async def chunk_of(task_id, _db):
            return next((record for record in self.records if str(record.task_id) == str(task_id)), None)

        async def prep_failures(lineage, train_index, round_id, _db):
            assert round_id == ROUND_ID
            return sum(
                1
                for record in self.records
                if (record.lineage, record.train_index) == (lineage, train_index)
                and self.tasks[str(record.task_id)].status == TaskStatus.PREP_TASK_FAILURE
            )

        mp.setattr(task_creator, "get_continuous_sft_task_chunk", chunk_of)
        mp.setattr(task_creator, "count_round_chunk_prep_failures", prep_failures)
        mp.setattr(task_creator, "draw_classification_fallback_task", self.fallback)
        mp.setattr(task_creator, "add_tournament_tasks", add_tournament_tasks)
        mp.setattr(task_creator, "get_tournament_tasks", tournament_tasks)
        mp.setattr(task_creator, "get_task_gpu_requirement", lambda _task: GpuRequirement.H100_2X)
        mp.setattr(tm, "get_tournament_tasks", tournament_tasks)
        mp.setattr(task_sql, "get_task", get_task)
        mp.setattr(task_sql, "get_nodes_assigned_to_task", assigned_nodes)
        mp.setattr(task_sql, "assign_node_to_task", assign)
        mp.setattr(task_sql, "set_expected_repo_name", AsyncMock())
        mp.setattr(task_sql, "get_expected_repo_name", AsyncMock(return_value="expected-repo"))
        mp.setattr(task_sql, "detach_task_from_tournament", detach)
        mp.setattr(seeds_sql, "get_seed_task_by_task_id", seed_of_task)
        mp.setattr(seeds_sql, "is_seeded_text_tournament", AsyncMock(return_value=True))
        mp.setattr(seeds_sql, "mark_seed_attached", AsyncMock())
        mp.setattr(tm, "is_planned_image_tournament", AsyncMock(return_value=False))
        mp.setattr(tm, "get_node_by_hotkey", AsyncMock(side_effect=lambda hotkey, _db: SimpleNamespace(hotkey=hotkey)))
        rounds = [
            TournamentRoundData(
                round_id=ROUND_ID, tournament_id=TID, round_number=3, round_type=RoundType.GROUP, status=RoundStatus.PENDING
            )
        ]
        mp.setattr(task_creator, "get_tournament_rounds", AsyncMock(return_value=rounds))

    @property
    def round_structure(self) -> GroupRound:
        return GroupRound(groups=[Group(member_ids=list(MINERS))], round_id=ROUND_ID, round_number=3)

    async def create(self) -> list[str]:
        return await task_creator.create_text_tournament_tasks(self.round_structure, TID, self.config)

    async def assign_nodes(self) -> None:
        await tm.assign_nodes_to_tournament_tasks(TID, self.round_structure, None)

    def round_task(self):
        (row,) = [row for row in self.registry if row.round_id == ROUND_ID]
        assert row.group_id == GROUP_ID
        return self.tasks[str(row.task_id)]


class TestTheClassificationTask:
    async def test_round_three_creates_one_classification_task_on_the_lineage_cursor(self, monkeypatch):
        r3 = Round3(monkeypatch, train_index=4)

        task_ids = await r3.create()

        task = r3.round_task()
        assert task_ids == [str(task.task_id)]
        assert cls_cst.is_classification_task(task)
        assert task.ds == cls_cst.classification_ds(LINEAGE, "c0004") and task.model_id == SEED
        assert r3.chunk_service.await_args.kwargs["params"] == {"lineage": LINEAGE, "train_index": 4}
        assert [record.train_index for record in r3.records] == [4]
        r3.fallback.assert_not_called()

    async def test_a_second_pass_creates_nothing(self, monkeypatch):
        r3 = Round3(monkeypatch)
        first = await r3.create()

        second = await r3.create()

        assert second == first and r3.chunk_service.await_count == 1 and len(r3.registry) == 1

    async def test_the_boss_is_assigned_to_it_with_the_round(self, monkeypatch):
        r3 = Round3(monkeypatch)
        await r3.create()

        await r3.assign_nodes()

        assert sorted(r3.assigned[str(r3.round_task().task_id)]) == sorted([*MINERS, EMISSION_BURN_HOTKEY])

    async def test_a_round_three_that_plays_the_text_r3_seed_has_no_boss_entry(self, monkeypatch):
        # A round 3 given the text_r3 seed: the boss trained it at tournament start and is not assigned with the round.
        r3 = Round3(monkeypatch)
        seed_task = r3._store(
            SimpleNamespace(task_type=TaskType.INSTRUCTTEXTTASK, training_start_point=TrainingStartPoint.DEFAULT, ds="x")
        )
        r3.seeds.append(
            TournamentSeedTask(tournament_id=TID, role=SeedRole.TEXT_R3, task_id=seed_task.task_id, status=SeedStatus.TRAINED)
        )
        r3.registry.append(TournamentTask(tournament_id=TID, round_id=ROUND_ID, task_id=seed_task.task_id, group_id=GROUP_ID))

        await r3.assign_nodes()

        assert sorted(r3.assigned[str(seed_task.task_id)]) == sorted(MINERS)

    async def test_a_round_three_environment_task_has_no_boss_entry(self, monkeypatch):
        r3 = Round3(monkeypatch)
        env_task = r3._store(SimpleNamespace(task_type=TaskType.ENVIRONMENTTASK, training_start_point=None, ds="env"))
        r3.registry.append(TournamentTask(tournament_id=TID, round_id=ROUND_ID, task_id=env_task.task_id, group_id=GROUP_ID))

        await r3.assign_nodes()

        assert sorted(r3.assigned[str(env_task.task_id)]) == sorted(MINERS)

    async def test_round_one_and_two_tasks_have_no_boss_entry(self, monkeypatch):
        Round3(monkeypatch)  # wires the seed-row lookup
        task = SimpleNamespace(task_id=uuid4(), task_type=TaskType.INSTRUCTTEXTTASK)
        for round_number in (1, 2):
            assert not await task_creator.boss_trains_text_round_task(task, round_number, None)
        assert await task_creator.boss_trains_text_round_task(task, 3, None)


class TestTheHold:
    async def test_a_missing_chunk_holds_the_round_and_alerts_once_per_interval(self, monkeypatch):
        r3 = Round3(monkeypatch, round_age_hours=1.0)
        r3.chunk_service.side_effect = classification_data.ClassificationChunkGone("chunk 0 does not exist", 404)

        with pytest.raises(RuntimeError, match="cannot be created yet"):
            await r3.create()
        with pytest.raises(RuntimeError, match="cannot be created yet"):
            await r3.create()

        assert r3.registry == [] and r3.tasks == {}
        r3.fallback.assert_not_called()
        assert len(r3.alerts) == 1 and "HOLDING" in r3.alerts[0]

    async def test_the_hold_error_carries_no_url(self, monkeypatch):
        r3 = Round3(monkeypatch)
        r3.chunk_service.side_effect = ValueError(f"bad chunk at {TRAIN_URL}")

        with pytest.raises(RuntimeError) as raised:
            await r3.create()

        assert "secret" not in str(raised.value) and raised.value.__cause__ is None
        assert all("secret" not in alert for alert in r3.alerts)

    async def test_just_under_the_limit_still_holds(self, monkeypatch):
        r3 = Round3(monkeypatch, round_age_hours=cls_cst.CLASSIFICATION_HOLD_MAX_HOURS - 0.1)
        r3.chunk_service.side_effect = classification_data.ClassificationChunkGone("gone", 404)

        with pytest.raises(RuntimeError):
            await r3.create()
        r3.fallback.assert_not_called()

    async def test_after_the_limit_the_fallback_task_is_played_with_the_boss_and_the_cursor_unchanged(self, monkeypatch):
        r3 = Round3(
            monkeypatch,
            train_index=2,
            round_age_hours=cls_cst.CLASSIFICATION_HOLD_MAX_HOURS + 0.5,
            observed_hours=cls_cst.CLASSIFICATION_HOLD_MIN_OBSERVED_HOURS,
        )
        r3.chunk_service.side_effect = classification_data.ClassificationChunkGone("gone", 404)
        advance = AsyncMock()
        monkeypatch.setattr(tm, "advance_continuous_sft_state", advance)

        task_ids = await r3.create()
        await r3.assign_nodes()

        task = r3.round_task()
        assert task_ids == [str(task.task_id)] and not cls_cst.is_classification_task(task)
        r3.fallback.assert_awaited_once()
        assert r3.records == [] and r3.state.train_index == 2  # no chunk recorded, the cursor untouched
        advance.assert_not_called()
        assert sorted(r3.assigned[str(task.task_id)]) == sorted([*MINERS, EMISSION_BURN_HOTKEY])
        assert any("FALLBACK" in alert for alert in r3.alerts)
        # and a later pass keeps it
        assert await r3.create() == task_ids and r3.fallback.await_count == 1

    async def test_after_downtime_past_the_limit_one_failure_does_not_skip_the_chunk(self, monkeypatch):
        # The process was down while the round aged past the limit: its first failure after restart holds.
        r3 = Round3(monkeypatch, round_age_hours=cls_cst.CLASSIFICATION_HOLD_MAX_HOURS + 10)
        r3.chunk_service.side_effect = classification_data.DataFetchError("content service unreachable")

        with pytest.raises(RuntimeError, match="cannot be created yet"):
            await r3.create()
        r3.fallback.assert_not_called()

        # a later cycle, the content service back: the week's chunk is played
        r3.chunk_service.side_effect = lambda *_a, params, **_k: _chunk_response(params["train_index"])
        await r3.create()
        assert cls_cst.is_classification_task(r3.round_task())
        assert task_creator._CLASSIFICATION_HOLD_FIRST_SEEN == {}

    async def test_the_fallback_comes_once_the_hold_was_observed_long_enough(self, monkeypatch):
        r3 = Round3(
            monkeypatch,
            round_age_hours=cls_cst.CLASSIFICATION_HOLD_MAX_HOURS + 10,
            observed_hours=cls_cst.CLASSIFICATION_HOLD_MIN_OBSERVED_HOURS - 0.1,
        )
        r3.chunk_service.side_effect = classification_data.DataFetchError("content service unreachable")
        with pytest.raises(RuntimeError):
            await r3.create()
        r3.fallback.assert_not_called()

        task_creator._CLASSIFICATION_HOLD_FIRST_SEEN[ROUND_ID] -= timedelta(hours=0.2)
        await r3.create()
        r3.fallback.assert_awaited_once()

    async def test_a_failing_fallback_keeps_alerting_at_the_interval(self, monkeypatch):
        r3 = Round3(
            monkeypatch,
            round_age_hours=cls_cst.CLASSIFICATION_HOLD_MAX_HOURS + 1,
            observed_hours=cls_cst.CLASSIFICATION_HOLD_MIN_OBSERVED_HOURS,
        )
        r3.chunk_service.side_effect = classification_data.DataFetchError("content service unreachable")
        r3.fallback.side_effect = RuntimeError("no instruct datasets")

        for _ in range(2):
            with pytest.raises(RuntimeError, match="fallback task cannot be created yet"):
                await r3.create()
        assert r3.registry == []
        assert len(r3.alerts) == 1 and "could not draw it" in r3.alerts[0] and "HOLDING" in r3.alerts[0]

        key = f"{ROUND_ID}:fallback"
        last = task_creator._CLASSIFICATION_HOLD_LAST_ALERTED[key]
        task_creator._CLASSIFICATION_HOLD_LAST_ALERTED[key] = last - timedelta(
            hours=cls_cst.CLASSIFICATION_HOLD_ALERT_INTERVAL_HOURS
        )
        with pytest.raises(RuntimeError):
            await r3.create()
        assert len(r3.alerts) == 2

    async def test_a_failing_fallback_alerts_at_once_after_a_hold_alert(self, monkeypatch):
        r3 = Round3(
            monkeypatch,
            round_age_hours=cls_cst.CLASSIFICATION_HOLD_MAX_HOURS + 1,
            observed_hours=cls_cst.CLASSIFICATION_HOLD_MIN_OBSERVED_HOURS,
        )
        task_creator._CLASSIFICATION_HOLD_LAST_ALERTED[ROUND_ID] = datetime.now(timezone.utc)
        r3.chunk_service.side_effect = classification_data.DataFetchError("content service unreachable")
        r3.fallback.side_effect = RuntimeError("no instruct datasets")

        with pytest.raises(RuntimeError, match="fallback task cannot be created yet"):
            await r3.create()
        assert len(r3.alerts) == 1 and "could not draw it" in r3.alerts[0]

    async def test_the_fallback_is_a_small_standard_pool_instruct_task_with_kl_and_carve_off(self, monkeypatch):
        monkeypatch.setattr(task_creator, "_get_text_models", MagicMock(return_value="models"))
        monkeypatch.setattr(task_creator, "_get_instruct_text_datasets", MagicMock(return_value="datasets"))
        create = AsyncMock(return_value=SimpleNamespace(task_id=uuid4()))
        monkeypatch.setattr(task_creator, "create_synthetic_instruct_text_task", create)

        await task_creator.draw_classification_fallback_task(SimpleNamespace(keypair=None))

        task_creator._get_text_models.assert_called_once_with(
            None, cls_cst.CLASSIFICATION_FALLBACK_MIN_SIZE_B, cls_cst.CLASSIFICATION_FALLBACK_MAX_SIZE_B
        )
        assert create.await_args.args[1:] == ("models", "datasets")
        assert create.await_args.kwargs["enable_kl"] is False and create.await_args.kwargs["carve_calibration"] is False


class TestTheReplacement:
    async def test_a_classification_task_is_replaced_on_the_same_chunk_and_the_boss_moves_with_it(self, monkeypatch):
        r3 = Round3(monkeypatch, train_index=6)
        await r3.create()
        await r3.assign_nodes()
        original = r3.round_task()
        original.status = TaskStatus.PREP_TASK_FAILURE  # the first failure on the chunk: replaced on it

        new_id = await task_creator.replace_tournament_task(str(original.task_id), TID, ROUND_ID, GROUP_ID, None, r3.config)

        replacement = r3.round_task()
        assert str(replacement.task_id) == str(new_id) != str(original.task_id)
        assert replacement.ds == original.ds and replacement.model_id == original.model_id
        assert [record.train_index for record in r3.records] == [6, 6]
        assert sorted(r3.assigned[str(new_id)]) == sorted([*MINERS, EMISSION_BURN_HOTKEY])
        r3.fallback.assert_not_called()

    async def test_a_chunk_that_keeps_failing_prep_ends_in_the_fallback_with_an_alert(self, monkeypatch):
        r3 = Round3(monkeypatch, train_index=6)
        await r3.create()
        first = r3.round_task()
        first.status = TaskStatus.PREP_TASK_FAILURE
        second_id = await task_creator.replace_tournament_task(str(first.task_id), TID, ROUND_ID, GROUP_ID, None, r3.config)
        r3.tasks[str(second_id)].status = TaskStatus.PREP_TASK_FAILURE
        fetches = r3.chunk_service.await_count

        third_id = await task_creator.replace_tournament_task(str(second_id), TID, ROUND_ID, GROUP_ID, None, r3.config)

        third = r3.round_task()
        assert str(third.task_id) == str(third_id) and not cls_cst.is_classification_task(third)
        assert r3.chunk_service.await_count == fetches  # the bad chunk is not fetched again
        r3.fallback.assert_awaited_once()
        assert [record.train_index for record in r3.records] == [6, 6] and r3.state.train_index == 6
        assert any("FALLBACK" in alert and "fail prep" in alert for alert in r3.alerts)

    async def test_a_chunk_gone_at_replacement_plays_the_fallback_at_once(self, monkeypatch):
        r3 = Round3(monkeypatch)
        await r3.create()
        await r3.assign_nodes()
        original = r3.round_task()
        original.status = TaskStatus.PREP_TASK_FAILURE
        r3.chunk_service.side_effect = classification_data.ClassificationChunkGone("chunk 0 is retired", 410)

        new_id = await task_creator.replace_tournament_task(str(original.task_id), TID, ROUND_ID, GROUP_ID, None, r3.config)

        assert not cls_cst.is_classification_task(r3.round_task()) and str(r3.round_task().task_id) == str(new_id)
        r3.fallback.assert_awaited_once()
        assert sorted(r3.assigned[str(new_id)]) == sorted([*MINERS, EMISSION_BURN_HOTKEY])
        assert any("FALLBACK" in alert and "gone" in alert for alert in r3.alerts)

    async def test_a_content_service_error_at_replacement_holds_with_an_alert(self, monkeypatch):
        r3 = Round3(monkeypatch)
        await r3.create()
        original = r3.round_task()
        original.status = TaskStatus.PREP_TASK_FAILURE
        r3.chunk_service.side_effect = classification_data.DataFetchError("content service unreachable")

        with pytest.raises(RuntimeError, match="cannot be created yet"):
            await task_creator.replace_tournament_task(str(original.task_id), TID, ROUND_ID, GROUP_ID, None, r3.config)

        r3.fallback.assert_not_called()
        assert len(r3.alerts) == 1 and "HOLDING" in r3.alerts[0]

    async def test_a_fallback_task_is_replaced_by_another_fallback_with_the_boss(self, monkeypatch):
        r3 = Round3(
            monkeypatch,
            round_age_hours=cls_cst.CLASSIFICATION_HOLD_MAX_HOURS + 1,
            observed_hours=cls_cst.CLASSIFICATION_HOLD_MIN_OBSERVED_HOURS,
        )
        r3.chunk_service.side_effect = classification_data.ClassificationChunkGone("gone", 404)
        await r3.create()
        await r3.assign_nodes()
        original = r3.round_task()

        new_id = await task_creator.replace_tournament_task(str(original.task_id), TID, ROUND_ID, GROUP_ID, None, r3.config)

        assert r3.fallback.await_count == 2 and r3.records == []
        assert sorted(r3.assigned[str(new_id)]) == sorted([*MINERS, EMISSION_BURN_HOTKEY])


class _Connection:
    def __init__(self, calls: list) -> None:
        self.calls = calls

    async def fetchval(self, query, *params):
        self.calls.append((query, params))
        return True


class _FakeDb:
    def __init__(self) -> None:
        self.calls: list = []

    async def connection(self):
        outer = self

        class Context:
            async def __aenter__(self_inner):
                return _Connection(outer.calls)

            async def __aexit__(self_inner, *exc):
                return False

        return Context()


class TestTheHeadToHeadVectors:
    """Round 3's task (classification or fallback) is boss-trained, so its per-example losses are requested and stored for
    every player and the crown's head-to-head on it pairs; without them the challenger could never win it."""

    async def test_the_gate_counts_a_text_round_task_the_boss_is_assigned_to(self):
        db = _FakeDb()

        assert await tournament_performance.is_paired_comparison_task("task", db)

        query, params = db.calls[0]
        assert db_cst.TASK_NODES_TABLE in query and db_cst.TOURNAMENTS_TABLE in query
        assert params[4] == TournamentType.TEXT.value and params[5] == EMISSION_BURN_HOTKEY

    async def test_the_gate_on_postgres(self, cluster):  # noqa: F811
        classification, fallback, unentered, image = uuid4(), uuid4(), uuid4(), uuid4()
        connection = await cluster.connect()
        try:
            await connection.execute(_GATE_SCHEMA)
            await connection.execute("INSERT INTO tournaments VALUES ('t', 'text'), ('i', 'image')")
            await connection.execute(
                "INSERT INTO tournament_rounds VALUES ('r3', 't', 'group', FALSE), ('i1', 'i', 'group', FALSE)"
            )
            for task_id in (classification, fallback, unentered, image):
                await connection.execute("INSERT INTO tasks VALUES ($1, $2)", task_id, TaskType.INSTRUCTTEXTTASK.value)
            await connection.execute(
                "INSERT INTO tournament_tasks VALUES ($1, 'r3'), ($2, 'r3'), ($3, 'r3'), ($4, 'i1')",
                classification, fallback, unentered, image,
            )  # fmt: skip
            for task_id in (classification, fallback, unentered, image):
                await connection.execute("INSERT INTO task_nodes VALUES ($1, 'miner_a')", task_id)
            for task_id in (classification, fallback, image):
                await connection.execute("INSERT INTO task_nodes VALUES ($1, $2)", task_id, EMISSION_BURN_HOTKEY)
            db = _Db(connection)

            assert await tournament_performance.is_paired_comparison_task(classification, db) is True
            assert await tournament_performance.is_paired_comparison_task(fallback, db) is True
            assert await tournament_performance.is_paired_comparison_task(unentered, db) is False  # boss not assigned
            assert await tournament_performance.is_paired_comparison_task(image, db) is False  # not a text tournament
        finally:
            await connection.close()

    async def test_the_evaluation_asks_for_the_vectors(self, monkeypatch):
        r3 = Round3(monkeypatch)
        await r3.create()
        task = r3.round_task()
        gate = AsyncMock(return_value=True)
        monkeypatch.setattr(scoring_tasks, "is_paired_comparison_task", gate)

        assert await scoring_tasks._emits_per_example_losses(task, SimpleNamespace(psql_db=None))
        gate.assert_awaited_once_with(task.task_id, None)

    async def test_the_vectors_are_stored_and_the_challenger_can_win(self, monkeypatch):
        r3 = Round3(monkeypatch)
        await r3.create()
        task = r3.round_task()
        stored: dict[str, StoredLosses] = {}

        async def keep(task_id, hotkey, test_loss, synth_loss, psql_db, per_example_losses=None, eval_set_fingerprint=None, **_):
            if per_example_losses is not None:
                stored[hotkey] = StoredLosses(losses=list(per_example_losses), fingerprint=eval_set_fingerprint)

        monkeypatch.setattr(scoring_tasks, "is_paired_comparison_task", AsyncMock(return_value=True))
        monkeypatch.setattr(scoring_tasks, "set_task_node_losses", keep)
        rng = np.random.default_rng(3)
        rows = 2_000
        results = [
            MinerResultsText(
                hotkey=hotkey,
                test_loss=float(losses.mean()),
                synth_loss=float(losses.mean()),
                is_finetune=True,
                task_type=TaskType.INSTRUCTTEXTTASK,
                per_example_losses=list(losses),
                eval_set_fingerprint="chunk-test-fingerprint",
            )
            for hotkey, losses in ((EMISSION_BURN_HOTKEY, rng.uniform(0.4, 0.6, rows)), (MINERS[0], rng.uniform(0.2, 0.4, rows)))
        ]

        await scoring_tasks._persist_raw_task_results(task, results, None)

        assert set(stored) == {EMISSION_BURN_HOTKEY, MINERS[0]} and all(len(row.losses) == rows for row in stored.values())
        reads = TaskReads(results=results, statuses={}, losses=stored, eval_gpus={}, references={})
        head_to_head = await round_results.text_task_head_to_head(task.task_id, "round 3", task, MINERS[0], None, reads)
        assert head_to_head.paired is not None and head_to_head.paired.n_examples == rows
        assert head_to_head.outcome == HeadToHeadOutcome.WIN
