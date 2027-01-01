"""create_classification_task builds round 3's classification lineage task from the content service's chunk.

Mocks the lineage state read, the content-service call, add_task / delete_task and the chunk record, and asserts on the
InstructTextRawTask handed to add_task: the carried winner (else the seed) as the model, the chunk at the lineage's cursor,
the given train and test files, the CONTINUOUS_SFT start point, no KL, augmentation, YaRN or calibration carve. A chunk
the service does not have (404), has retired (410) or serves under its floors is refused before anything is stored; a
failed chunk record deletes the task. No presigned url reaches a log line, an alert or an error.
"""

import logging
from unittest.mock import AsyncMock
from unittest.mock import MagicMock
from uuid import uuid4

import httpx
import pytest

from core.constants.environments import TrainingStartPoint
from core.models.dataset_models import FileFormat
from core.models.task_models import TaskStatus
from core.models.task_models import TaskType
from validator.tasks.datasets import classification_data
from validator.tasks.synthetics import classification as cls_task
from validator.tournament import classification as cls_cst
from validator.tournament import constants as t_cst
from validator.tournament.models import ChunkScheme
from validator.tournament.models import ContinuousSftState


LINEAGE = "jev-qwen3-8b"
SEED = "Qwen/Qwen3-8B-Base"
TRAIN_URL = "https://content-s3.example/classification/aaaa.json?X-Amz-Signature=train-secret"
TEST_URL = "https://content-s3.example/classification/bbbb.json?X-Amz-Signature=test-secret"


def _response(index: int = 0, **report) -> dict:
    return {
        "chunk_index": index,
        "ds": f"c{index:04d}",
        "train_s3_url": TRAIN_URL,
        "test_s3_url": TEST_URL,
        "train_sha256": "a" * 64,
        "test_sha256": "b" * 64,
        "chunks_total": 12,
        "chunks_remaining": 12 - index - 1,
        "report": {"train_rows": 40_000, "test_rows": 3_000, "tokenizer_repo": SEED, **report},
    }


async def _assign_task_id(task, psql_db):
    task.task_id = uuid4()
    return task


@pytest.fixture(autouse=True)
def _fresh_alert_state(monkeypatch):
    monkeypatch.setattr(cls_task, "_LOW_CHUNKS_ALERTED", set())


def _patch(monkeypatch, response, *, state=None):
    state = state or ContinuousSftState(lineage=LINEAGE)
    monkeypatch.setattr(cls_task, "get_continuous_sft_state", AsyncMock(return_value=state))
    ccs = AsyncMock(side_effect=response) if isinstance(response, Exception) else AsyncMock(return_value=response)
    monkeypatch.setattr(classification_data, "call_content_service", ccs)
    add_task = AsyncMock(side_effect=_assign_task_id)
    monkeypatch.setattr(cls_task, "add_task", add_task)
    monkeypatch.setattr(cls_task, "delete_task", AsyncMock())
    monkeypatch.setattr(cls_task, "record_continuous_sft_task_chunk", AsyncMock())
    monkeypatch.setattr(cls_task, "send_to_discord", AsyncMock())
    return ccs, add_task


def _config():
    config = MagicMock()
    config.discord_url = "https://discord.example/webhook"
    return config


def _http_error(status: int) -> httpx.HTTPStatusError:
    request = httpx.Request("GET", "https://content.example/classification-data")
    return httpx.HTTPStatusError("error", request=request, response=httpx.Response(status, request=request))


async def test_first_run_uses_the_seed_and_chunk_zero(monkeypatch):
    ccs, add_task = _patch(monkeypatch, _response(0))

    await cls_task.create_classification_task(_config(), LINEAGE, SEED)

    assert ccs.await_args.kwargs["params"] == {"lineage": LINEAGE, "train_index": 0}
    assert add_task.await_args.args[0].model_id == SEED


async def test_a_later_run_uses_the_carried_winner_and_the_cursor(monkeypatch):
    state = ContinuousSftState(lineage=LINEAGE, train_index=4, last_winner_repo="miner/winner")
    ccs, add_task = _patch(monkeypatch, _response(4), state=state)

    await cls_task.create_classification_task(_config(), LINEAGE, SEED)

    assert ccs.await_args.kwargs["params"] == {"lineage": LINEAGE, "train_index": 4}
    assert add_task.await_args.args[0].model_id == "miner/winner"


async def test_the_task_fields(monkeypatch):
    _, add_task = _patch(monkeypatch, _response(2), state=ContinuousSftState(lineage=LINEAGE, train_index=2))

    created = await cls_task.create_classification_task(_config(), LINEAGE, SEED)

    task = add_task.await_args.args[0]
    assert task is created
    assert task.task_type == TaskType.INSTRUCTTEXTTASK
    assert task.ds == cls_cst.classification_ds(LINEAGE, "c0002") == "classification:jev-qwen3-8b:c0002"
    assert cls_cst.is_classification_task(task) and not t_cst.is_continuous_sft_task(task)
    assert (task.field_instruction, task.field_input, task.field_output) == ("instruction", "input", "output")
    assert task.field_system is None
    assert task.file_format == FileFormat.S3
    assert (task.training_data, task.test_data) == (TRAIN_URL, TEST_URL)
    assert task.training_start_point == TrainingStartPoint.CONTINUOUS_SFT
    assert task.use_kl is False and task.kl_coef is None
    assert task.augmentation_config is None and task.yarn_factor is None
    assert task.carve_calibration is False
    assert task.hours_to_complete == t_cst.CONTINUOUS_SFT_TRAINING_HOURS
    assert task.status == TaskStatus.PENDING and task.is_organic is False


async def test_the_chunk_is_recorded_on_the_cursor_in_the_v2_scheme(monkeypatch):
    _patch(monkeypatch, _response(3), state=ContinuousSftState(lineage=LINEAGE, train_index=3))

    task = await cls_task.create_classification_task(_config(), LINEAGE, SEED)

    record = cls_task.record_continuous_sft_task_chunk.await_args.args[0]
    assert (record.task_id, record.lineage, record.train_index, record.chunk_scheme) == (
        task.task_id,
        LINEAGE,
        3,
        ChunkScheme.V2,
    )


async def test_a_failed_chunk_record_deletes_the_task(monkeypatch):
    _patch(monkeypatch, _response(0))
    cls_task.record_continuous_sft_task_chunk.side_effect = RuntimeError("db down")

    with pytest.raises(RuntimeError, match="db down"):
        await cls_task.create_classification_task(_config(), LINEAGE, SEED)

    cls_task.delete_task.assert_awaited_once()


@pytest.mark.parametrize("status", [404, 410])
async def test_a_missing_or_retired_chunk_raises_before_anything_is_stored(monkeypatch, status):
    _, add_task = _patch(monkeypatch, _http_error(status))

    with pytest.raises(classification_data.ClassificationChunkGone) as raised:
        await cls_task.create_classification_task(_config(), LINEAGE, SEED)

    assert raised.value.status_code == status
    add_task.assert_not_called()


async def test_another_service_error_is_a_fetch_error(monkeypatch):
    _, add_task = _patch(monkeypatch, _http_error(502))

    with pytest.raises(classification_data.DataFetchError):
        await cls_task.create_classification_task(_config(), LINEAGE, SEED)
    add_task.assert_not_called()


@pytest.mark.parametrize(
    "report",
    [
        {"train_rows": cls_cst.CLASSIFICATION_MIN_TRAIN_ROWS - 1},
        {"test_rows": cls_cst.CLASSIFICATION_MIN_TEST_ROWS - 1},
        {"tokenizer_repo": "Qwen/Qwen3-4B"},
    ],
)
async def test_a_chunk_under_its_floors_or_of_another_tokenizer_is_refused(monkeypatch, report):
    _, add_task = _patch(monkeypatch, _response(0, **report))

    with pytest.raises(ValueError):
        await cls_task.create_classification_task(_config(), LINEAGE, SEED)
    add_task.assert_not_called()


async def test_an_answer_about_another_chunk_is_refused(monkeypatch):
    _, add_task = _patch(monkeypatch, _response(5), state=ContinuousSftState(lineage=LINEAGE, train_index=4))

    with pytest.raises(ValueError, match="answered chunk 5"):
        await cls_task.create_classification_task(_config(), LINEAGE, SEED)
    add_task.assert_not_called()


async def test_a_v1_lineage_state_is_refused(monkeypatch):
    _, add_task = _patch(monkeypatch, _response(0), state=ContinuousSftState(lineage=LINEAGE, chunk_scheme=ChunkScheme.V1))

    with pytest.raises(RuntimeError, match="chunk scheme"):
        await cls_task.create_classification_task(_config(), LINEAGE, SEED)
    add_task.assert_not_called()


async def test_a_malformed_answer_names_no_url(monkeypatch):
    response = _response(0)
    response["train_sha256"] = "short"
    _, add_task = _patch(monkeypatch, response)

    with pytest.raises(ValueError) as raised:
        await cls_task.create_classification_task(_config(), LINEAGE, SEED)

    assert "secret" not in str(raised.value) and "train_sha256" in str(raised.value)
    add_task.assert_not_called()


async def test_logs_and_the_chunk_repr_carry_no_url(monkeypatch, caplog):
    # 1 chunk left after this one: the low-chunks alert fires too
    _patch(monkeypatch, _response(10), state=ContinuousSftState(lineage=LINEAGE, train_index=10))

    with caplog.at_level(logging.DEBUG):
        await cls_task.create_classification_task(_config(), LINEAGE, SEED)

    logged = "\n".join(record.getMessage() for record in caplog.records)
    assert caplog.records and "secret" not in logged
    assert "secret" not in cls_task.send_to_discord.await_args.kwargs["message"]
    chunk = classification_data.parse_classification_chunk(_response(0))
    assert "secret" not in repr(chunk) and "secret" not in str(chunk)


async def test_the_low_chunks_alert_fires_once_per_chunk(monkeypatch):
    state = ContinuousSftState(lineage=LINEAGE, train_index=9)
    response = _response(9)
    assert response["chunks_remaining"] == 2 <= cls_cst.CLASSIFICATION_CHUNKS_LOW_ALERT
    _patch(monkeypatch, response, state=state)

    await cls_task.create_classification_task(_config(), LINEAGE, SEED)
    await cls_task.create_classification_task(_config(), LINEAGE, SEED)  # a replacement on the same chunk

    cls_task.send_to_discord.assert_awaited_once()
    assert "running out" in cls_task.send_to_discord.await_args.kwargs["message"]


async def test_no_low_chunks_alert_with_chunks_to_spare(monkeypatch):
    _patch(monkeypatch, _response(0))

    await cls_task.create_classification_task(_config(), LINEAGE, SEED)

    cls_task.send_to_discord.assert_not_called()


async def test_a_failed_alert_send_never_stops_creation(monkeypatch):
    _, add_task = _patch(monkeypatch, _response(11), state=ContinuousSftState(lineage=LINEAGE, train_index=11))
    cls_task.send_to_discord.side_effect = RuntimeError("discord down")

    await cls_task.create_classification_task(_config(), LINEAGE, SEED)

    add_task.assert_awaited_once()
