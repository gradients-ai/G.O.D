"""create_affine_grpo_task builds the Affine GRPO task from the content service's latest build.

Mocks the content-service call, the model-size lookup and add_task, and asserts on the GrpoRawTask handed to add_task:
the fixed model, the math reward function, the rollout and SFT columns, Affine's system prompt, no YaRN or
augmentation, the build's ds label untouched. A build not checked recently (checked_at; built_at may be old), an
undersized build and a malformed response are refused before anything is stored, and no presigned url ever reaches a
log line or an error.
"""

import logging
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from unittest.mock import AsyncMock
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from tenacity import stop_after_attempt

import validator.infrastructure.service_constants as service_cst
import validator.tasks.datasets.constants as data_cst
import validator.tasks.synthetics.constants as synth_cst
from core.models.dataset_models import FileFormat
from core.models.task_models import TaskStatus
from core.models.task_models import TaskType
from validator.tasks.rewards.math_answer import math_answer_reward_function
from validator.tasks.synthetics import scheduler
from validator.tournament import constants as t_cst


TRAIN_URL = "https://content-s3.example/affine-grpo/blobs/aaaa.json?X-Amz-Signature=train-secret"
TEST_URL = "https://content-s3.example/affine-grpo/blobs/bbbb.json?X-Amz-Signature=test-secret"
NINE_B = 9_000_000_000
MANDATE = (
    "Solve the math problem. Reason step by step in plain text, then end your response with the final answer "
    "in `\\boxed{}`. Emit exactly one `\\boxed{}` block and nothing after it."
)


async def _assign_task_id(task, psql_db):
    task.task_id = uuid4()
    return task


DS = "affine-grpo:r000200:b95:build17"


def _hours_ago(hours: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()


def _response(
    *,
    built_hours_ago: float = 1.0,
    checked_hours_ago: float | None = None,
    n_test: int = 1_040,
    n_mixed: int = 6_223,
    **overrides,
) -> dict:
    response = {
        "build_id": 17,
        "built_at": _hours_ago(built_hours_ago),
        "checked_at": _hours_ago(built_hours_ago if checked_hours_ago is None else checked_hours_ago),
        "ds": DS,
        "affine_round": "r000200",
        "n_batches": 95,
        "train_s3_url": TRAIN_URL,
        "test_s3_url": TEST_URL,
        "train_sha256": "a" * 64,
        "test_sha256": "b" * 64,
        "report": {
            "test_rows": n_test,
            "prompts_mixed_rewards": n_mixed,
            "batches_by_format": {"affine-batch-v2": 43, "affine-batch-v3": 47, "affine-batch-v4": 5},
            "train_rows": 8_275,
            "train_rollouts": 33_240,
            "train_sft": 4_856,
            "groups_dropped": 1_142,
        },
    }
    response.update(overrides)
    return response


def _patch(monkeypatch, response):
    ccs = AsyncMock(return_value=response)
    monkeypatch.setattr(scheduler, "call_content_service", ccs)
    add_task = AsyncMock(side_effect=_assign_task_id)
    monkeypatch.setattr(scheduler, "add_task", add_task)
    monkeypatch.setattr(scheduler, "get_model_num_params", MagicMock(return_value=NINE_B))
    return ccs, add_task


def _single_attempt():
    # The creator's retry wrapper re-raises the original error; one attempt keeps the test from sleeping between tries.
    return scheduler.create_affine_grpo_task.retry_with(stop=stop_after_attempt(1))


def test_system_prompt_is_affines_mandate_verbatim():
    assert synth_cst.AFFINE_GRPO_SYSTEM_PROMPT == MANDATE


async def test_builds_the_expected_grpo_task(monkeypatch):
    ccs, add_task = _patch(monkeypatch, _response())

    await scheduler.create_affine_grpo_task(MagicMock())

    assert ccs.await_args.args[0] == service_cst.GET_AFFINE_GRPO_DATA_ENDPOINT
    task = add_task.call_args[0][0]
    assert task.task_type == TaskType.GRPOTASK
    assert task.model_id == t_cst.AFFINE_GRPO_MODEL_ID == "XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B"
    assert task.ds == DS  # the build id lives in the label; stored untouched
    assert task.file_format == FileFormat.S3
    assert task.training_data == TRAIN_URL
    assert task.test_data == TEST_URL
    assert task.field_prompt == "prompt"
    assert task.extra_column == "extra"
    assert task.field_rollouts == "rollouts"
    assert task.field_sft == "sft"
    assert task.system_prompt == MANDATE
    assert task.status == TaskStatus.PENDING
    assert task.is_organic is False
    assert task.yarn_factor is None
    assert task.augmentation_config is None


async def test_grades_with_the_math_reward_function_alone(monkeypatch):
    _, add_task = _patch(monkeypatch, _response())
    await scheduler.create_affine_grpo_task(MagicMock())
    [reward_function] = add_task.call_args[0][0].reward_functions
    expected = math_answer_reward_function()
    assert reward_function.reward_func == expected.reward_func
    assert reward_function.reward_weight == 1.0
    assert reward_function.func_hash is not None


async def test_hours_come_from_the_grpo_size_band(monkeypatch):
    _, add_task = _patch(monkeypatch, _response())
    await scheduler.create_affine_grpo_task(MagicMock())
    task = add_task.call_args[0][0]
    assert scheduler.get_model_num_params.call_args.args == (t_cst.AFFINE_GRPO_MODEL_ID,)
    assert task.hours_to_complete == scheduler.get_grpo_training_hours(NINE_B) == 2.5
    assert task.termination_at - task.created_at == timedelta(hours=2.5)


@pytest.mark.parametrize(
    ("response", "reason"),
    [
        (_response(built_hours_ago=7), "last checked 7.0 h ago"),
        (_response(built_hours_ago=72, checked_hours_ago=6.5), "last checked 6.5 h ago"),
        (_response(n_test=499), "eligible test prompts"),
        (_response(n_mixed=999), "mixed-reward prompts"),
    ],
)
async def test_refuses_a_stale_or_undersized_build(monkeypatch, response, reason):
    _, add_task = _patch(monkeypatch, response)
    with pytest.raises(ValueError, match=reason):
        await _single_attempt()(MagicMock())
    add_task.assert_not_called()


async def test_accepts_a_build_at_the_floors(monkeypatch):
    _, add_task = _patch(monkeypatch, _response(built_hours_ago=5.9, n_test=1_000, n_mixed=1_000))
    await scheduler.create_affine_grpo_task(MagicMock())
    add_task.assert_awaited_once()


async def test_an_old_build_checked_recently_is_accepted(monkeypatch):
    # The service rebuilds only when Affine publishes something newer, so a current build can be days old.
    _, add_task = _patch(monkeypatch, _response(built_hours_ago=96, checked_hours_ago=0.5))
    await scheduler.create_affine_grpo_task(MagicMock())
    add_task.assert_awaited_once()


async def test_a_naive_checked_at_is_read_as_utc(monkeypatch):
    stale = (datetime.now(timezone.utc) - timedelta(hours=7)).replace(tzinfo=None).isoformat()
    _, add_task = _patch(monkeypatch, _response(checked_at=stale))
    with pytest.raises(ValueError, match="last checked"):
        await _single_attempt()(MagicMock())
    add_task.assert_not_called()


@pytest.mark.parametrize(
    "response",
    [
        ["not", "a", "dict"],
        {k: v for k, v in _response().items() if k != "test_s3_url"},
        {k: v for k, v in _response().items() if k != "checked_at"},
        _response(train_s3_url=""),
        _response(report={"test_rows": 1_040}),
        _response(ds=TRAIN_URL),
    ],
)
async def test_refuses_a_malformed_response_without_echoing_it(monkeypatch, response):
    _, add_task = _patch(monkeypatch, response)
    with pytest.raises(ValueError) as excinfo:
        await _single_attempt()(MagicMock())
    add_task.assert_not_called()
    assert "secret" not in str(excinfo.value)
    assert excinfo.value.__cause__ is None


async def test_logs_no_url(monkeypatch, caplog):
    _patch(monkeypatch, _response())
    with caplog.at_level(logging.DEBUG):
        await scheduler.create_affine_grpo_task(MagicMock())
    assert caplog.records  # the build summary and the saved task are logged
    logged = "\n".join(record.getMessage() for record in caplog.records)
    assert "secret" not in logged
    assert "https://" not in logged


def test_build_repr_hides_the_urls():
    build = scheduler._parse_affine_grpo_build(_response())
    assert "secret" not in repr(build)
    assert "secret" not in str(build)


async def test_unknown_report_fields_are_ignored(monkeypatch):
    response = _response()
    response["report"]["conflicting_reward_rollouts_dropped"] = 3
    response["report"]["a_field_added_later"] = {"nested": True}
    _, add_task = _patch(monkeypatch, response)
    await scheduler.create_affine_grpo_task(MagicMock())
    add_task.assert_awaited_once()


def test_the_test_pool_floor_is_one_full_test_sample():
    assert synth_cst.AFFINE_GRPO_MIN_TEST_PROMPTS == data_cst.GRPO_ROLLOUT_TEST_SAMPLE_ROWS
