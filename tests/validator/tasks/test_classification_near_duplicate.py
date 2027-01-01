"""A classification lineage task is exempt from the near-duplicate gate, in data prep and after model prep; an ordinary
instruct task is not. Its chunk is fixed (a replacement gets the same chunk) and its rows share a few instructions and
one-token answers by design."""

import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from datasets import Dataset

from core.constants.environments import TrainingStartPoint
from core.models.task_models import TaskType
from validator.tasks.datasets import preparation
from validator.tasks.models import InstructTextRawTask
from validator.tasks.synthetics import classification as cls_tasks
from validator.tasks.synthetics import scheduler
from validator.tournament import classification as cls_cst
from validator.tournament import constants as t_cst
from validator.tournament import orchestrator


LINEAGE, SEED = cls_cst.round_three_lineage()


def _classification_task() -> InstructTextRawTask:
    return InstructTextRawTask.model_construct(
        task_id=uuid.uuid4(),
        ds=cls_cst.classification_ds(LINEAGE, "c0"),
        is_organic=False,
        task_type=TaskType.INSTRUCTTEXTTASK,
        training_start_point=TrainingStartPoint.CONTINUOUS_SFT,
    )


def _ordinary_instruct_task() -> InstructTextRawTask:
    return InstructTextRawTask.model_construct(
        task_id=uuid.uuid4(), ds="some/dataset", is_organic=False, task_type=TaskType.INSTRUCTTEXTTASK
    )


def _rows(n: int = 50) -> Dataset:
    return Dataset.from_dict({"instruct": [f"question {i}" for i in range(n)], "input": ["text"] * n, "output": ["yes"] * n})


@pytest.fixture
def rate_09(monkeypatch):
    rate = AsyncMock(return_value=0.9)
    monkeypatch.setattr(preparation.asyncio, "to_thread", rate)
    return rate


async def test_prep_never_gates_a_classification_task_on_near_duplicates(rate_09):
    await preparation.reject_near_duplicate_dataset(_classification_task(), _rows())

    rate_09.assert_not_awaited()


async def test_prep_still_gates_an_ordinary_instruct_task(rate_09):
    with pytest.raises(preparation.NearDuplicateDatasetError):
        await preparation.reject_near_duplicate_dataset(_ordinary_instruct_task(), _rows())


def test_model_prep_never_rejects_a_classification_task_on_near_duplicates():
    stats = SimpleNamespace(dataset=SimpleNamespace(near_duplicate_rate=0.9))

    assert orchestrator._exceeds_near_duplicate_threshold(_classification_task(), stats) is False
    assert orchestrator._exceeds_near_duplicate_threshold(_ordinary_instruct_task(), stats) is True


def _chunk() -> SimpleNamespace:
    return SimpleNamespace(
        chunk_index=0,
        ds="c0",
        train_s3_url="https://s3/train.json?X-Amz-Signature=secret",
        test_s3_url="https://s3/test.json?X-Amz-Signature=secret",
        chunks_total=12,
        chunks_remaining=11,
        report=SimpleNamespace(
            train_rows=cls_cst.CLASSIFICATION_MIN_TRAIN_ROWS, test_rows=cls_cst.CLASSIFICATION_MIN_TEST_ROWS, tokenizer_repo=SEED
        ),
    )


async def test_creating_a_classification_task_never_checks_the_degenerate_floor(monkeypatch):
    degenerate = AsyncMock(side_effect=AssertionError("_is_dataset_degenerate called"))
    monkeypatch.setattr(scheduler, "_is_dataset_degenerate", degenerate)
    state = SimpleNamespace(chunk_scheme=t_cst.CONTINUOUS_SFT_CHUNK_SCHEME, train_index=0, last_winner_repo=None)
    monkeypatch.setattr(cls_tasks, "get_continuous_sft_state", AsyncMock(return_value=state))
    monkeypatch.setattr(cls_tasks, "fetch_classification_chunk", AsyncMock(return_value=_chunk()))
    def stored(task, db):
        task.task_id = uuid.uuid4()
        return task

    monkeypatch.setattr(cls_tasks, "add_task", AsyncMock(side_effect=stored))
    monkeypatch.setattr(cls_tasks, "record_continuous_sft_task_chunk", AsyncMock())
    monkeypatch.setattr(cls_tasks, "_alert_if_chunks_low", AsyncMock())
    config = SimpleNamespace(psql_db="db", keypair="keypair", discord_url=None)

    task = await cls_tasks.create_classification_task(config, LINEAGE, SEED)

    assert cls_cst.is_classification_task(task)
    degenerate.assert_not_awaited()
