"""B5: a Cascade tournament's round tasks stay hidden on the public auditing endpoint until the tournament is completed.

A round task's train file is the stage's question set minus its drawn pool (gate splits included): set minus train file
is the pool. tournament_seeds.get_unfinished_cascade_task_ids feeds get_hidden_seed_task_ids, which every auditing read
uses (get_task_with_hotkey_details, the task lists), so a finished round task is blanked like one in flight.
"""

import uuid
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock
from unittest.mock import MagicMock

import pytest

import validator.db.constants as cst
from core.models.dataset_models import InstructTextDatasetType
from validator.db.sql import auditing
from validator.db.sql import tournament_seeds as seeds_sql
from validator.tasks.models import QuantFreeformTask
from validator.tournament.models import TournamentStatus
from validator.tournament.models import TournamentType


TASK_ID = uuid.uuid4()


class _Db:
    """Answers the Cascade query from `tournaments` (task id -> (type, status)), the seed query with no rows, and the
    endpoint's hotkey query with no rows."""

    def __init__(self, tournaments: dict):
        self.tournaments = tournaments
        self.queries: list[str] = []

    async def connection(self):
        db = self

        class _Connection:
            async def fetch(self, query, *args):
                db.queries.append(query)
                if "tournament_tasks" in query and "ANY($1::uuid[])" in query:
                    ids, kind, completed = args
                    return [
                        {cst.TASK_ID: task_id}
                        for task_id in ids
                        if task_id in db.tournaments
                        and db.tournaments[task_id][0] == kind
                        and db.tournaments[task_id][1] != completed
                    ]
                return []

        cm = MagicMock()
        cm.__aenter__ = AsyncMock(return_value=_Connection())
        cm.__aexit__ = AsyncMock(return_value=False)
        return cm


@pytest.mark.parametrize(
    "kind, status, hidden",
    [
        (TournamentType.CASCADE, TournamentStatus.ACTIVE, True),
        (TournamentType.CASCADE, TournamentStatus.PENDING, True),
        (TournamentType.CASCADE, TournamentStatus.COMPLETED, False),
        (TournamentType.TEXT, TournamentStatus.ACTIVE, False),  # the main tournaments follow their own seed rules
    ],
)
async def test_cascade_round_tasks_are_hidden_until_the_tournament_is_completed(kind, status, hidden):
    db = _Db({TASK_ID: (kind.value, status.value)})
    assert (str(TASK_ID) in await seeds_sql.get_hidden_seed_task_ids([str(TASK_ID)], db)) is hidden


def _task() -> QuantFreeformTask:
    return QuantFreeformTask(
        task_id=TASK_ID,
        is_organic=False,
        status="success",
        model_id="org/base",
        ds="side-if:v1",
        account_id=uuid.uuid4(),
        hours_to_complete=1.0,
        created_at=datetime(2027, 1, 10),
        test_data="https://bucket/round-1-test.json",
        training_data="https://bucket/round-1-train.json",
        dataset_type=InstructTextDatasetType(field_instruction="instruction", field_output="output"),
    )


@pytest.mark.parametrize("status, shown", [(TournamentStatus.ACTIVE, False), (TournamentStatus.COMPLETED, True)])
async def test_the_auditing_endpoint_serves_a_finished_round_tasks_files_only_after_completion(monkeypatch, status, shown):
    db = _Db({TASK_ID: (TournamentType.CASCADE.value, status.value)})
    monkeypatch.setattr(auditing.tasks_sql, "get_task_by_id", AsyncMock(return_value=_task()))
    monkeypatch.setattr(auditing, "quant_scorecards_for_task", AsyncMock(return_value={}))
    result = await auditing.get_task_with_hotkey_details(str(TASK_ID), SimpleNamespace(psql_db=db))
    assert result.status == "success"  # the round task finished
    if shown:
        assert result.training_data and result.test_data and result.ds == "side-if:v1"
    else:
        assert result.training_data is None and result.test_data is None and result.ds == "Hidden"
