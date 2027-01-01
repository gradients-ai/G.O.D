"""create_verifiable_grpo_task builds the verifiable maths GRPO task from the content service's latest verifiable build.

Mocks the content-service call, the model-size lookup, add_task and the build record, and asserts on the GrpoRawTask
handed to add_task and on the record: the Affine task's model, the build's ds label, the prompt and answer columns, the
verifiable maths reward alone, no rollouts, YaRN or augmentation. A stale build is used with one alert per build; a
build of another kind, under its floors, over the row maximum or too stale is refused before anything is stored, and
so is a build locked out by prep failures. No presigned url ever reaches a log line or an error.

The reward (verifiable_math_reward_function) ships in its own change (G.O.D#1595). Until that change is in this
branch, the `reward_module` fixture puts a stand-in module in its place, so the creation logic is tested on its own;
the one test that needs the real reward is skipped with importorskip.
"""

import logging
import sys
import types
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from unittest.mock import AsyncMock
from unittest.mock import MagicMock
from uuid import uuid4

import httpx
import pytest
from tenacity import stop_after_attempt

import validator.infrastructure.service_constants as service_cst
import validator.tasks.datasets.constants as data_cst
import validator.tasks.synthetics.constants as synth_cst
from core.models.dataset_models import FileFormat
from core.models.reward_models import RewardFunction
from core.models.task_models import TaskStatus
from core.models.task_models import TaskType
from validator.tasks.models import is_absolutely_scored_grpo
from validator.tasks.models import is_verifiable_grpo_task
from validator.tasks.synthetics import scheduler
from validator.tournament import constants as t_cst


REWARD_MODULE = "validator.tasks.rewards.verifiable_math"
STAND_IN_SOURCE = "def verifiable_math_reward(completions, extra_data=None, **kwargs):\n    return [0.0 for _ in completions]\n"
TRAIN_URL = "https://content-s3.example/verifiable-grpo/train.jsonl?X-Amz-Signature=train-secret"
TEST_URL = "https://content-s3.example/verifiable-grpo/test.jsonl?X-Amz-Signature=test-secret"
DS = "verifiable-math:build12"
NINE_B = 9_000_000_000


def _hours_ago(hours: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()


def _response(*, checked_hours_ago: float = 1.0, train_rows: int = 40_000, test_rows: int = 2_000, **overrides) -> dict:
    response = {
        "build_id": 12,
        "built_at": _hours_ago(48),
        "checked_at": _hours_ago(checked_hours_ago),
        "ds": DS,
        "kind": "maths",
        "n_datasets": 31,
        "train_s3_url": TRAIN_URL,
        "test_s3_url": TEST_URL,
        "train_sha256": "a" * 64,
        "test_sha256": "b" * 64,
        "report": {
            "train_rows": train_rows,
            "test_rows": test_rows,
            "datasets": {"org/maths-a": 30_000, "org/maths-b": 12_000},
            "rows_dropped_by_reason": {"has_options": 812, "gold_unparseable": 97},
            "some_field_added_later": True,
        },
    }
    response.update(overrides)
    return response


@pytest.fixture(autouse=True)
def reward_module(monkeypatch):
    """The real reward module when it is in this branch, else a stand-in defining verifiable_math_reward_function."""
    try:
        __import__(REWARD_MODULE)
        return sys.modules[REWARD_MODULE]
    except ImportError:
        module = types.ModuleType(REWARD_MODULE)
        module.verifiable_math_reward_function = lambda reward_weight=1.0: RewardFunction(
            reward_func=STAND_IN_SOURCE, reward_weight=reward_weight, is_generic=False, is_manual=True
        )
        monkeypatch.setitem(sys.modules, REWARD_MODULE, module)
        return module


@pytest.fixture(autouse=True)
def _alerts(monkeypatch):
    monkeypatch.setattr(scheduler, "_VERIFIABLE_GRPO_STALE_BUILDS_ALERTED", set())
    send = AsyncMock()
    monkeypatch.setattr(scheduler, "send_to_discord", send)
    monkeypatch.setattr(synth_cst, "VERIFIABLE_GRPO_PINNED_BUILD_ID", None)
    return send


async def _assign_task_id(task, psql_db):
    task.task_id = uuid4()
    return task


def _patch(monkeypatch, response, prep_failures: int = 0):
    seams = types.SimpleNamespace(
        call=AsyncMock(return_value=response),
        add_task=AsyncMock(side_effect=_assign_task_id),
        record=AsyncMock(),
        delete=AsyncMock(),
        prep_failures=AsyncMock(return_value=prep_failures),
    )
    monkeypatch.setattr(scheduler, "call_content_service", seams.call)
    monkeypatch.setattr(scheduler, "add_task", seams.add_task)
    monkeypatch.setattr(scheduler, "record_verifiable_grpo_task_build", seams.record)
    monkeypatch.setattr(scheduler, "delete_task", seams.delete)
    monkeypatch.setattr(scheduler, "count_verifiable_grpo_build_prep_failures", seams.prep_failures)
    monkeypatch.setattr(scheduler, "get_model_num_params", MagicMock(return_value=NINE_B))
    return seams


def _config() -> MagicMock:
    config = MagicMock()
    config.discord_url = "https://discord.example/webhook"
    return config


def _single_attempt():
    return scheduler.create_verifiable_grpo_task.retry_with(stop=stop_after_attempt(1))


async def test_builds_the_expected_grpo_task(monkeypatch):
    seams = _patch(monkeypatch, _response())

    await scheduler.create_verifiable_grpo_task(_config())

    assert seams.call.await_args.args[0] == service_cst.GET_VERIFIABLE_GRPO_DATA_ENDPOINT
    assert seams.call.await_args.kwargs["params"] is None
    task = seams.add_task.await_args.args[0]
    assert task.task_type == TaskType.GRPOTASK
    assert task.model_id == t_cst.AFFINE_GRPO_MODEL_ID
    assert task.ds == DS
    assert task.file_format == FileFormat.S3
    assert (task.training_data, task.test_data) == (TRAIN_URL, TEST_URL)
    assert (task.field_prompt, task.extra_column) == ("prompt", "answer")
    assert task.field_rollouts is None and task.field_sft is None
    assert task.system_prompt == synth_cst.VERIFIABLE_GRPO_SYSTEM_PROMPT
    assert task.status == TaskStatus.PENDING and task.is_organic is False
    assert task.yarn_factor is None and task.augmentation_config is None
    assert task.hours_to_complete == scheduler.get_grpo_training_hours(NINE_B)
    # verifiable to prep and the evaluator by its reward alone, and scored per model like the Affine task
    assert is_verifiable_grpo_task(task) and is_absolutely_scored_grpo(task)


async def test_grades_with_the_verifiable_maths_reward_alone(monkeypatch, reward_module):
    seams = _patch(monkeypatch, _response())
    await scheduler.create_verifiable_grpo_task(_config())
    [reward_function] = seams.add_task.await_args.args[0].reward_functions
    assert reward_function.reward_func == reward_module.verifiable_math_reward_function().reward_func
    assert reward_function.reward_weight == 1.0


async def test_the_real_reward_is_recognised_as_the_verifiable_maths_reward():
    real = pytest.importorskip(REWARD_MODULE, reason="verifiable_math.py ships in G.O.D#1595, not yet in this branch")
    if real.verifiable_math_reward_function().reward_func == STAND_IN_SOURCE:
        pytest.skip("the stand-in reward module is loaded, not G.O.D#1595's")
    from validator.tasks.models import grades_verifiable_math

    assert grades_verifiable_math([real.verifiable_math_reward_function()])


async def test_the_build_used_is_recorded_fresh(monkeypatch, _alerts):
    seams = _patch(monkeypatch, _response(checked_hours_ago=2.0))

    task = await scheduler.create_verifiable_grpo_task(_config())

    record = seams.record.await_args.args[0]
    assert record.task_id == task.task_id
    assert (record.build_id, record.ds, record.stale) == (12, DS, False)
    assert record.check_age_hours == pytest.approx(2.0, abs=0.01)
    _alerts.assert_not_awaited()


async def test_a_stale_build_is_used_recorded_stale_and_alerted_once(monkeypatch, _alerts):
    hours = synth_cst.VERIFIABLE_GRPO_MAX_CHECK_AGE_HOURS + 5
    seams = _patch(monkeypatch, _response(checked_hours_ago=hours))

    for _ in range(2):
        await scheduler.create_verifiable_grpo_task(_config())

    assert seams.record.await_args.args[0].stale is True
    _alerts.assert_awaited_once()
    assert "STALE" in _alerts.await_args.kwargs["message"] and "build 12" in _alerts.await_args.kwargs["message"]


@pytest.mark.parametrize(
    ("response", "reason"),
    [
        (_response(checked_hours_ago=15 * 24), "over the 14-day limit"),
        (_response(kind="mcq"), "of kind 'mcq'"),
        (_response(test_rows=499), "499 test prompts"),
        (_response(train_rows=4_999), "4999 train prompts"),
        (_response(train_rows=data_cst.MAXIMUM_DATASET_ROWS), "row maximum"),
    ],
)
async def test_refuses_a_build_it_cannot_make_a_task_from(monkeypatch, response, reason):
    seams = _patch(monkeypatch, response)

    with pytest.raises(ValueError, match=reason):
        await _single_attempt()(_config())

    seams.add_task.assert_not_awaited()
    seams.record.assert_not_awaited()


async def test_refuses_a_build_locked_out_by_prep_failures(monkeypatch):
    seams = _patch(monkeypatch, _response(), prep_failures=synth_cst.VERIFIABLE_GRPO_MAX_PREP_FAILURES_PER_BUILD)

    with pytest.raises(ValueError, match="failed prep"):
        await _single_attempt()(_config())

    assert seams.prep_failures.await_args.args[:2] == (12, synth_cst.VERIFIABLE_GRPO_PREP_FAILURE_WINDOW_DAYS)
    seams.add_task.assert_not_awaited()


@pytest.mark.parametrize("missing", ["train_sha256", "test_sha256", "build_id", "report"])
async def test_a_malformed_build_is_refused_without_its_urls(monkeypatch, caplog, missing):
    response = _response()
    del response[missing]
    _patch(monkeypatch, response)

    with caplog.at_level(logging.ERROR), pytest.raises(ValueError, match=missing) as raised:
        await _single_attempt()(_config())

    assert "secret" not in str(raised.value) and "secret" not in caplog.text


async def test_a_ds_that_is_a_url_is_refused(monkeypatch):
    _patch(monkeypatch, _response(ds=TRAIN_URL))
    with pytest.raises(ValueError, match="ds"):
        await _single_attempt()(_config())


@pytest.mark.parametrize("status", [404, 410])
async def test_no_build_at_the_service_is_a_refusal(monkeypatch, status):
    seams = _patch(monkeypatch, _response())
    request = httpx.Request("GET", service_cst.GET_VERIFIABLE_GRPO_DATA_ENDPOINT)
    seams.call.side_effect = httpx.HTTPStatusError("gone", request=request, response=httpx.Response(status, request=request))

    with pytest.raises(ValueError, match=f"HTTP {status}"):
        await _single_attempt()(_config())


async def test_a_task_whose_build_cannot_be_recorded_is_deleted(monkeypatch):
    seams = _patch(monkeypatch, _response())
    seams.record.side_effect = RuntimeError("db down")

    with pytest.raises(RuntimeError, match="db down"):
        await _single_attempt()(_config())

    seams.delete.assert_awaited_once()


async def test_a_pinned_build_is_asked_for_by_id_and_never_stale(monkeypatch, _alerts):
    monkeypatch.setattr(synth_cst, "VERIFIABLE_GRPO_PINNED_BUILD_ID", 12)
    seams = _patch(monkeypatch, _response(checked_hours_ago=30 * 24))

    await scheduler.create_verifiable_grpo_task(_config())

    assert seams.call.await_args.kwargs["params"] == {"build_id": 12}
    assert seams.record.await_args.args[0].stale is False
    _alerts.assert_not_awaited()


async def test_a_pinned_build_answered_with_another_build_is_refused(monkeypatch):
    monkeypatch.setattr(synth_cst, "VERIFIABLE_GRPO_PINNED_BUILD_ID", 11)
    seams = _patch(monkeypatch, _response())

    with pytest.raises(ValueError, match="answered build 12 for pinned"):
        await _single_attempt()(_config())

    seams.add_task.assert_not_awaited()


async def test_without_the_reward_module_the_task_is_refused(monkeypatch):
    seams = _patch(monkeypatch, _response())
    monkeypatch.setitem(sys.modules, REWARD_MODULE, None)  # import raises ImportError

    with pytest.raises(ImportError):
        await _single_attempt()(_config())

    seams.call.assert_not_awaited()
    seams.add_task.assert_not_awaited()
