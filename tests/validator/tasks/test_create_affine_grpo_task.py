"""create_affine_grpo_task builds the Affine GRPO task from the content service's latest build.

Mocks the content-service call, the model-size lookup and add_task, and asserts on the GrpoRawTask handed to add_task:
the fixed model, the math reward function, the rollout and SFT columns, Affine's system prompt, no YaRN or
augmentation, the build's ds label untouched. A build checked over 6 h ago (checked_at; built_at may be old) is used as
stale, with one Discord alert per build and its staleness recorded; one checked over 14 days ago, an undersized build and
a malformed response are refused before anything is stored, with a rate-limited hold alert. Every other creation failure
(storing the task or its record, the model-size lookup) holds with the same alert, deduplicated per build and kind of
failure; a build locked out by prep failures gets one alert of its own; a task created after a hold says so. A failed
alert send never stops creation, and no presigned url ever reaches a log line, an alert or an error.

Tests run unpinned (AFFINE_GRPO_PINNED_BUILD_ID None) unless they pin a build: a pinned build is asked for by id, any
other build in the answer is refused, and it is never stale or refused for its age.
"""

import logging
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from unittest.mock import AsyncMock
from unittest.mock import MagicMock
from uuid import uuid4

import httpx
import pytest
from tenacity import stop_after_attempt
from tenacity import wait_none

import validator.infrastructure.service_constants as service_cst
import validator.tasks.datasets.constants as data_cst
import validator.tasks.synthetics.constants as synth_cst
from core.models.dataset_models import FileFormat
from core.models.task_models import TaskStatus
from core.models.task_models import TaskType
from validator.tasks.rewards.math_answer import math_answer_reward_function
from validator.tasks.synthetics import scheduler
from validator.tournament import constants as t_cst
from validator.tournament import task_creator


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


@pytest.fixture(autouse=True)
def _alerts(monkeypatch):
    """Fresh alert state per test, and a recorded Discord send in place of the real one."""
    monkeypatch.setattr(scheduler, "_AFFINE_GRPO_STALE_BUILDS_ALERTED", set())
    monkeypatch.setattr(scheduler, "_AFFINE_GRPO_LOCKED_OUT_BUILDS_ALERTED", set())
    monkeypatch.setattr(scheduler, "_AFFINE_GRPO_HOLD_LAST_ALERTED", {})
    send = AsyncMock()
    monkeypatch.setattr(scheduler, "send_to_discord", send)
    return send


@pytest.fixture(autouse=True)
def _unpinned(monkeypatch):
    monkeypatch.setattr(synth_cst, "AFFINE_GRPO_PINNED_BUILD_ID", None)


def _config() -> MagicMock:
    config = MagicMock()
    config.discord_url = "https://discord.example/webhook"
    return config


def _patch(monkeypatch, response):
    ccs = AsyncMock(return_value=response)
    monkeypatch.setattr(scheduler, "call_content_service", ccs)
    add_task = AsyncMock(side_effect=_assign_task_id)
    monkeypatch.setattr(scheduler, "add_task", add_task)
    monkeypatch.setattr(scheduler, "get_model_num_params", MagicMock(return_value=NINE_B))
    monkeypatch.setattr(scheduler, "record_affine_grpo_task_build", AsyncMock())
    monkeypatch.setattr(scheduler, "delete_task", AsyncMock())
    monkeypatch.setattr(scheduler, "count_affine_grpo_build_prep_failures", AsyncMock(return_value=0))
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
    assert task.model_id == t_cst.AFFINE_GRPO_MODEL_ID == "gradients-io-tournaments/affine-challenge-starting-point"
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
        (_response(built_hours_ago=15 * 24), "last checked 15.0 days ago"),
        (_response(built_hours_ago=30 * 24, checked_hours_ago=14 * 24 + 1), "last checked 14.0 days ago"),
        (_response(n_test=499), "eligible test prompts"),
        (_response(n_mixed=999), "mixed-reward prompts"),
    ],
)
async def test_refuses_a_too_stale_or_undersized_build(monkeypatch, _alerts, response, reason):
    _, add_task = _patch(monkeypatch, response)
    with pytest.raises(ValueError, match=reason):
        await _single_attempt()(_config())
    add_task.assert_not_called()
    _alerts.assert_awaited_once()
    message = _alerts.await_args.kwargs["message"]
    assert "HOLDING" in message and reason in message and "build 17" in message


async def test_a_fresh_build_sends_no_alert_and_is_recorded_fresh(monkeypatch, _alerts):
    _, add_task = _patch(monkeypatch, _response(built_hours_ago=96, checked_hours_ago=5.9))
    task = await scheduler.create_affine_grpo_task(_config())
    add_task.assert_awaited_once()
    _alerts.assert_not_called()
    record = scheduler.record_affine_grpo_task_build.await_args.args[0]
    assert record.task_id == task.task_id
    assert record.build_id == 17 and record.ds == DS
    assert record.stale is False
    assert record.check_age_hours == pytest.approx(5.9, abs=0.01)


async def test_a_stale_build_within_the_limit_is_used_alerted_once_and_recorded(monkeypatch, _alerts, caplog):
    response = _response(built_hours_ago=10 * 24, checked_hours_ago=3 * 24)
    _, add_task = _patch(monkeypatch, response)
    config = _config()

    with caplog.at_level(logging.WARNING):
        first = await scheduler.create_affine_grpo_task(config)
        second = await scheduler.create_affine_grpo_task(config)

    assert add_task.await_count == 2
    for task in (first, second):
        assert task.training_data == TRAIN_URL and task.test_data == TEST_URL  # train and test from the one build
        assert task.ds == DS
    _alerts.assert_awaited_once()
    message = _alerts.await_args.kwargs["message"]
    assert "STALE" in message and "build 17" in message and DS in message and "3.0 days" in message
    assert "secret" not in message
    assert sum("STALE" in record.getMessage() for record in caplog.records if record.levelno == logging.WARNING) == 2
    records = [call.args[0] for call in scheduler.record_affine_grpo_task_build.await_args_list]
    assert [record.task_id for record in records] == [first.task_id, second.task_id]
    assert all(record.stale for record in records)
    assert records[0].check_age_hours == pytest.approx(72, abs=0.01)
    assert records[0].checked_at == datetime.fromisoformat(response["checked_at"])
    assert records[0].built_at == datetime.fromisoformat(response["built_at"])


async def test_a_new_stale_build_alerts_again(monkeypatch, _alerts):
    _patch(monkeypatch, _response(checked_hours_ago=7))
    await scheduler.create_affine_grpo_task(_config())
    _patch(monkeypatch, _response(checked_hours_ago=8, build_id=18))
    await scheduler.create_affine_grpo_task(_config())
    assert _alerts.await_count == 2


async def test_an_alert_send_failure_does_not_stop_creation(monkeypatch, _alerts):
    _alerts.side_effect = RuntimeError("discord down")
    _, add_task = _patch(monkeypatch, _response(checked_hours_ago=7))
    task = await scheduler.create_affine_grpo_task(_config())
    add_task.assert_awaited_once()
    assert task.task_id is not None
    _alerts.assert_awaited_once()


async def test_an_alert_send_failure_keeps_the_original_refusal(monkeypatch, _alerts):
    _alerts.side_effect = RuntimeError("discord down")
    _patch(monkeypatch, _response(n_test=499))
    with pytest.raises(ValueError, match="eligible test prompts"):
        await _single_attempt()(_config())


async def test_the_hold_alert_is_rate_limited_per_build(monkeypatch, _alerts):
    _patch(monkeypatch, _response(checked_hours_ago=15 * 24))
    for _ in range(3):
        with pytest.raises(ValueError):
            await _single_attempt()(_config())
    _alerts.assert_awaited_once()

    # Past the interval the same refusal alerts again.
    past = datetime.now(timezone.utc) - timedelta(hours=synth_cst.AFFINE_GRPO_HOLD_ALERT_INTERVAL_HOURS + 0.1)
    scheduler._AFFINE_GRPO_HOLD_LAST_ALERTED[(17, "ValueError")] = past
    with pytest.raises(ValueError):
        await _single_attempt()(_config())
    assert _alerts.await_count == 2


async def test_no_build_at_all_holds_with_an_alert(monkeypatch, _alerts):
    _patch(monkeypatch, _response())
    monkeypatch.setattr(scheduler, "call_content_service", AsyncMock(side_effect=RuntimeError("404 no Affine GRPO build")))
    with pytest.raises(RuntimeError, match="no Affine GRPO build"):
        await _single_attempt()(_config())
    scheduler.add_task.assert_not_called()
    _alerts.assert_awaited_once()
    assert "HOLDING" in _alerts.await_args.kwargs["message"]


async def test_a_failed_build_record_deletes_the_task(monkeypatch):
    _patch(monkeypatch, _response())
    monkeypatch.setattr(scheduler, "record_affine_grpo_task_build", AsyncMock(side_effect=RuntimeError("db down")))
    with pytest.raises(RuntimeError, match="db down"):
        await _single_attempt()(_config())
    scheduler.delete_task.assert_awaited_once()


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
    too_stale = (datetime.now(timezone.utc) - timedelta(days=15)).replace(tzinfo=None).isoformat()
    _, add_task = _patch(monkeypatch, _response(checked_at=too_stale))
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
    assert "secret" not in scheduler.send_to_discord.await_args.kwargs["message"]


async def test_logs_no_url(monkeypatch, caplog):
    _patch(monkeypatch, _response())
    with caplog.at_level(logging.DEBUG):
        await scheduler.create_affine_grpo_task(MagicMock())
    assert caplog.records  # the build summary and the saved task are logged
    logged = "\n".join(record.getMessage() for record in caplog.records)
    assert "secret" not in logged
    assert "https://" not in logged


def test_build_repr_hides_the_urls():
    build = scheduler.parse_affine_grpo_build(_response())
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


async def test_a_build_whose_tasks_keep_failing_prep_is_refused_with_a_lockout_alert_once(monkeypatch, _alerts):
    _, add_task = _patch(monkeypatch, _response())
    failures = AsyncMock(return_value=synth_cst.AFFINE_GRPO_MAX_PREP_FAILURES_PER_BUILD)
    monkeypatch.setattr(scheduler, "count_affine_grpo_build_prep_failures", failures)

    for _ in range(3):
        with pytest.raises(ValueError, match="failed prep"):
            await _single_attempt()(_config())

    assert failures.await_args.args[:2] == (17, synth_cst.AFFINE_GRPO_PREP_FAILURE_WINDOW_DAYS)
    add_task.assert_not_called()
    # One alert for the lockout, standing for the first hold alert; the retries send nothing more.
    _alerts.assert_awaited_once()
    message = _alerts.await_args.kwargs["message"]
    assert "build 17" in message and DS in message and "LOCKED OUT" in message
    window = synth_cst.AFFINE_GRPO_PREP_FAILURE_WINDOW_DAYS
    assert f"{synth_cst.AFFINE_GRPO_MAX_PREP_FAILURES_PER_BUILD} tasks created from it in the last {window} days" in message
    assert "Round 3 is HOLDING" in message and f"over {window} days old" in message

    # The hold reminder repeats on its own interval; the lockout alert does not.
    past = datetime.now(timezone.utc) - timedelta(hours=synth_cst.AFFINE_GRPO_HOLD_ALERT_INTERVAL_HOURS + 0.1)
    scheduler._AFFINE_GRPO_HOLD_LAST_ALERTED[(17, "ValueError")] = past
    with pytest.raises(ValueError):
        await _single_attempt()(_config())
    assert _alerts.await_count == 2
    assert "LOCKED OUT" not in _alerts.await_args.kwargs["message"]


async def test_a_newer_locked_out_build_alerts_again(monkeypatch, _alerts):
    _patch(monkeypatch, _response())
    locked_out = AsyncMock(return_value=synth_cst.AFFINE_GRPO_MAX_PREP_FAILURES_PER_BUILD)
    monkeypatch.setattr(scheduler, "count_affine_grpo_build_prep_failures", locked_out)
    with pytest.raises(ValueError):
        await _single_attempt()(_config())
    monkeypatch.setattr(scheduler, "call_content_service", AsyncMock(return_value=_response(build_id=18)))
    with pytest.raises(ValueError):
        await _single_attempt()(_config())

    messages = [call.kwargs["message"] for call in _alerts.await_args_list]
    assert [("LOCKED OUT" in m, "build 17" in m, "build 18" in m) for m in messages] == [
        (True, True, False),
        (True, False, True),
    ]


async def test_a_lockout_alert_that_failed_to_send_is_sent_on_the_next_retry(monkeypatch, _alerts):
    _patch(monkeypatch, _response())
    locked_out = AsyncMock(return_value=synth_cst.AFFINE_GRPO_MAX_PREP_FAILURES_PER_BUILD)
    monkeypatch.setattr(scheduler, "count_affine_grpo_build_prep_failures", locked_out)
    # The lockout send fails, the generic hold alert goes out, then the lockout alert on the next retry.
    _alerts.side_effect = [RuntimeError("discord down"), None, None, None]
    for _ in range(3):
        with pytest.raises(ValueError):
            await _single_attempt()(_config())

    messages = [call.kwargs["message"] for call in _alerts.await_args_list]
    assert ["LOCKED OUT" in m for m in messages] == [True, False, True]


@pytest.mark.parametrize(
    "failing",
    ["add_task", "record_affine_grpo_task_build", "get_model_num_params", "count_affine_grpo_build_prep_failures"],
)
async def test_every_creation_failure_holds_with_an_alert(monkeypatch, _alerts, failing):
    _patch(monkeypatch, _response())
    error = RuntimeError("db down")
    monkeypatch.setattr(scheduler, failing, (MagicMock if failing == "get_model_num_params" else AsyncMock)(side_effect=error))

    with pytest.raises(RuntimeError, match="db down"):
        await _single_attempt()(_config())

    _alerts.assert_awaited_once()
    message = _alerts.await_args.kwargs["message"]
    assert "HOLDING" in message and "db down" in message and "RuntimeError" in message
    assert "secret" not in message


async def test_a_creation_failure_alerts_once_per_cause_until_the_interval(monkeypatch, _alerts):
    _, add_task = _patch(monkeypatch, _response())
    add_task.side_effect = RuntimeError("db down")
    for _ in range(3):
        with pytest.raises(RuntimeError):
            await _single_attempt()(_config())
    _alerts.assert_awaited_once()

    # Another kind of failure on the same build is a new cause: it alerts at once.
    add_task.side_effect = OSError("disk full")
    with pytest.raises(OSError):
        await _single_attempt()(_config())
    assert _alerts.await_count == 2

    # Past the interval the first cause alerts again.
    add_task.side_effect = RuntimeError("db down")
    past = datetime.now(timezone.utc) - timedelta(hours=synth_cst.AFFINE_GRPO_HOLD_ALERT_INTERVAL_HOURS + 0.1)
    scheduler._AFFINE_GRPO_HOLD_LAST_ALERTED[(17, "RuntimeError")] = past
    with pytest.raises(RuntimeError):
        await _single_attempt()(_config())
    assert _alerts.await_count == 3


async def test_a_task_created_after_a_held_failure_says_so_and_rearms_the_alert(monkeypatch, _alerts):
    _, add_task = _patch(monkeypatch, _response())
    add_task.side_effect = RuntimeError("db down")
    with pytest.raises(RuntimeError):
        await _single_attempt()(_config())

    add_task.side_effect = _assign_task_id
    task = await scheduler.create_affine_grpo_task(_config())
    assert _alerts.await_count == 2
    recovered = _alerts.await_args.kwargs["message"]
    assert "created again" in recovered and str(task.task_id) in recovered and "build 17" in recovered

    # The next failure alerts at once, and a second success after no failure sends nothing.
    add_task.side_effect = RuntimeError("db down")
    with pytest.raises(RuntimeError):
        await _single_attempt()(_config())
    assert _alerts.await_count == 3
    add_task.side_effect = _assign_task_id
    await scheduler.create_affine_grpo_task(_config())
    await scheduler.create_affine_grpo_task(_config())
    assert _alerts.await_count == 4


async def test_a_build_under_the_prep_failure_cap_is_used(monkeypatch):
    _, add_task = _patch(monkeypatch, _response())
    monkeypatch.setattr(
        scheduler,
        "count_affine_grpo_build_prep_failures",
        AsyncMock(return_value=synth_cst.AFFINE_GRPO_MAX_PREP_FAILURES_PER_BUILD - 1),
    )
    await scheduler.create_affine_grpo_task(_config())
    add_task.assert_awaited_once()


def _no_wait():
    return scheduler.create_affine_grpo_task.retry_with(wait=wait_none())


async def test_a_refusal_is_not_retried(monkeypatch):
    ccs, _ = _patch(monkeypatch, _response(n_test=499))
    with pytest.raises(ValueError):
        await _no_wait()(_config())
    assert ccs.await_count == 1


async def test_a_network_error_is_retried(monkeypatch):
    ccs, add_task = _patch(monkeypatch, _response())
    ccs.side_effect = [httpx.ConnectError("down"), _response()]
    await _no_wait()(_config())
    assert ccs.await_count == 2
    add_task.assert_awaited_once()


async def test_the_stale_alert_is_sent_only_once_the_task_is_stored(monkeypatch, _alerts):
    _, add_task = _patch(monkeypatch, _response(checked_hours_ago=7))
    add_task.side_effect = RuntimeError("db down")
    with pytest.raises(RuntimeError, match="db down"):
        await _single_attempt()(_config())
    assert ["STALE" in call.kwargs["message"] for call in _alerts.await_args_list] == [False]

    add_task.side_effect = _assign_task_id
    await scheduler.create_affine_grpo_task(_config())
    assert ["STALE" in call.kwargs["message"] for call in _alerts.await_args_list] == [False, False, True]


async def test_a_stale_alert_that_failed_to_send_is_sent_on_the_next_use(monkeypatch, _alerts):
    _patch(monkeypatch, _response(checked_hours_ago=7))
    _alerts.side_effect = [RuntimeError("discord down"), None]
    await scheduler.create_affine_grpo_task(_config())
    await scheduler.create_affine_grpo_task(_config())
    await scheduler.create_affine_grpo_task(_config())
    assert _alerts.await_count == 2


async def test_a_hold_alert_that_failed_to_send_is_sent_on_the_next_retry(monkeypatch, _alerts):
    _patch(monkeypatch, _response(n_test=499))
    _alerts.side_effect = [RuntimeError("discord down"), None]
    for _ in range(3):
        with pytest.raises(ValueError):
            await _single_attempt()(_config())
    assert _alerts.await_count == 2


async def test_the_round_task_hold_is_alerted_once_by_the_creator_only(monkeypatch):
    seed_alert = AsyncMock()
    monkeypatch.setattr("validator.tournament.seed_tasks.alert_seed_issue", seed_alert)
    monkeypatch.setattr(task_creator, "create_affine_grpo_task", AsyncMock(side_effect=ValueError("too stale")))
    monkeypatch.setattr(task_creator, "create_verifiable_grpo_task", AsyncMock(side_effect=ValueError("no build")))

    with pytest.raises(RuntimeError, match="cannot be created yet"):
        await task_creator.create_text_round_grpo_task("tourn", "tourn_round_003", _config())

    seed_alert.assert_not_awaited()


# ---- a pinned build ----


async def test_a_pinned_build_is_asked_for_by_id(monkeypatch):
    monkeypatch.setattr(synth_cst, "AFFINE_GRPO_PINNED_BUILD_ID", 17)
    ccs, add_task = _patch(monkeypatch, _response())

    await scheduler.create_affine_grpo_task(MagicMock())

    assert ccs.await_args.args[0] == service_cst.GET_AFFINE_GRPO_DATA_ENDPOINT
    assert ccs.await_args.kwargs["params"] == {"build_id": 17}
    assert add_task.call_args[0][0].ds == DS


async def test_unpinned_asks_for_the_latest_build(monkeypatch):
    ccs, _ = _patch(monkeypatch, _response())
    await scheduler.create_affine_grpo_task(MagicMock())
    assert ccs.await_args.kwargs["params"] is None


async def test_a_pinned_build_is_never_stale_or_refused_for_its_age(monkeypatch, _alerts):
    monkeypatch.setattr(synth_cst, "AFFINE_GRPO_PINNED_BUILD_ID", 17)
    days = synth_cst.AFFINE_GRPO_MAX_STALE_DAYS + 6
    _, add_task = _patch(monkeypatch, _response(built_hours_ago=days * 24 + 50, checked_hours_ago=days * 24))
    record = AsyncMock()
    monkeypatch.setattr(scheduler, "record_affine_grpo_task_build", record)

    await scheduler.create_affine_grpo_task(_config())

    add_task.assert_awaited_once()
    stored = record.await_args.args[0]
    assert stored.build_id == 17 and stored.stale is False and stored.check_age_hours > days * 24 - 1
    _alerts.assert_not_awaited()


async def test_a_pinned_build_still_needs_the_size_floors(monkeypatch):
    monkeypatch.setattr(synth_cst, "AFFINE_GRPO_PINNED_BUILD_ID", 17)
    _, add_task = _patch(monkeypatch, _response(n_test=synth_cst.AFFINE_GRPO_MIN_TEST_PROMPTS - 1))
    with pytest.raises(ValueError, match="eligible test prompts"):
        await _single_attempt()(_config())
    add_task.assert_not_called()


async def test_a_different_build_than_the_pinned_one_is_refused(monkeypatch, _alerts):
    monkeypatch.setattr(synth_cst, "AFFINE_GRPO_PINNED_BUILD_ID", 8)
    _, add_task = _patch(monkeypatch, _response())  # answers build 17

    with pytest.raises(ValueError, match="answered build 17 for pinned Affine GRPO build 8"):
        await _single_attempt()(_config())

    add_task.assert_not_called()
    message = _alerts.await_args.kwargs["message"]
    assert "HOLDING" in message and "build 8 (pinned)" in message and "secret" not in message


def test_the_prep_failure_window_is_shorter_than_a_week():
    assert 0 < synth_cst.AFFINE_GRPO_PREP_FAILURE_WINDOW_DAYS < 7


@pytest.mark.parametrize("status", [404, 410])
async def test_a_pinned_build_that_is_gone_holds_with_a_clear_refusal(monkeypatch, _alerts, status):
    monkeypatch.setattr(synth_cst, "AFFINE_GRPO_PINNED_BUILD_ID", 8)
    _, add_task = _patch(monkeypatch, _response())
    request = httpx.Request("GET", service_cst.GET_AFFINE_GRPO_DATA_ENDPOINT)
    gone = httpx.HTTPStatusError("gone", request=request, response=httpx.Response(status, request=request))
    monkeypatch.setattr(scheduler, "call_content_service", AsyncMock(side_effect=gone))

    with pytest.raises(ValueError, match=f"pinned Affine GRPO build 8 is gone from the content service \\(HTTP {status}\\)"):
        await _single_attempt()(_config())

    add_task.assert_not_called()
    assert "HOLDING" in _alerts.await_args.kwargs["message"]
