"""Task prep's view of the Affine GRPO builds: the recorded build fetched again at fresh urls, a gone build failing the
task, an unreachable service retried as a data fetch; the hash check of a download; and the near-duplicate gates leaving
an absolutely scored GRPO task through."""

import hashlib
from datetime import datetime
from datetime import timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from datasets import Dataset

import validator.tournament.constants as t_cst
from core.models.dataset_models import FileFormat
from core.models.reward_models import RewardFunction
from core.models.task_models import TaskStatus
from validator.tasks.datasets import affine_grpo_data
from validator.tasks.datasets import preparation
from validator.tasks.datasets.affine_grpo_data import AffineGrpoBuildGone
from validator.tasks.datasets.fetch import DataFetchError
from validator.tasks.models import AffineGrpoTaskBuild
from validator.tasks.models import GrpoRawTask
from validator.tournament import orchestrator


TASK_ID = uuid4()
FRESH_TRAIN = "https://content-s3/affine-grpo/train.json?X-Amz-Signature=fresh-train"
FRESH_TEST = "https://content-s3/affine-grpo/test.json?X-Amz-Signature=fresh-test"


def _record(build_id: int = 17) -> AffineGrpoTaskBuild:
    now = datetime.now(timezone.utc)
    return AffineGrpoTaskBuild(
        task_id=TASK_ID, build_id=build_id, ds=f"affine-grpo:r1:b9:build{build_id}", built_at=now, checked_at=now,
        check_age_hours=0.0, stale=False,
    )  # fmt: skip


def _response(build_id: int = 17) -> dict:
    return {
        "build_id": build_id,
        "built_at": datetime.now(timezone.utc).isoformat(),
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "ds": f"affine-grpo:r1:b9:build{build_id}",
        "affine_round": "r1",
        "n_batches": 9,
        "train_s3_url": FRESH_TRAIN,
        "test_s3_url": FRESH_TEST,
        "train_sha256": "a" * 64,
        "test_sha256": "b" * 64,
        "report": {"test_rows": 600, "prompts_mixed_rewards": 2000},
    }


def _status_error(status: int) -> httpx.HTTPStatusError:
    request = httpx.Request("GET", "https://content/affine-grpo-data")
    return httpx.HTTPStatusError("refused", request=request, response=httpx.Response(status, request=request))


@pytest.fixture
def service(monkeypatch):
    seams = SimpleNamespace(record=AsyncMock(return_value=_record()), call=AsyncMock(return_value=_response()))
    monkeypatch.setattr(affine_grpo_data, "get_affine_grpo_task_build", seams.record)
    monkeypatch.setattr(affine_grpo_data, "call_content_service", seams.call)
    return seams


async def test_the_recorded_build_is_fetched_by_id_at_fresh_urls(service):
    data = await affine_grpo_data.fresh_affine_grpo_task_data(TASK_ID, "keypair", "db")

    assert service.call.await_args.kwargs["params"] == {"build_id": 17}
    assert (data.build_id, data.train_url, data.test_url) == (17, FRESH_TRAIN, FRESH_TEST)
    assert (data.train_sha256, data.test_sha256) == ("a" * 64, "b" * 64)
    assert "fresh-train" not in repr(data)


async def test_a_task_without_a_build_record_is_left_as_it_is(service):
    service.record.return_value = None

    assert await affine_grpo_data.fresh_affine_grpo_task_data(TASK_ID, "keypair", "db") is None
    service.call.assert_not_awaited()


@pytest.mark.parametrize("status", [404, 410])
async def test_a_build_the_service_no_longer_has_is_gone(service, status):
    service.call.side_effect = _status_error(status)

    with pytest.raises(AffineGrpoBuildGone, match="build 17"):
        await affine_grpo_data.fresh_affine_grpo_task_data(TASK_ID, "keypair", "db")


@pytest.mark.parametrize("error", [_status_error(503), httpx.ConnectError("down"), httpx.ReadTimeout("slow")])
async def test_a_service_that_cannot_answer_is_a_data_fetch_error(service, error):
    service.call.side_effect = error

    with pytest.raises(DataFetchError):
        await affine_grpo_data.fresh_affine_grpo_task_data(TASK_ID, "keypair", "db")


async def test_an_answer_about_another_build_is_refused(service):
    service.call.return_value = _response(build_id=18)

    with pytest.raises(ValueError, match="answered build 18"):
        await affine_grpo_data.fresh_affine_grpo_task_data(TASK_ID, "keypair", "db")


@pytest.fixture
def s3_file(monkeypatch, tmp_path):
    content = b'{"prompt": "What is 1?", "extra": "{}"}\n'

    async def fetch(url, save_path=None):
        path = tmp_path / "data.json"
        path.write_bytes(content)
        return str(path)

    monkeypatch.setattr(preparation, "fetch_s3_file", fetch)
    return hashlib.sha256(content).hexdigest()


async def test_a_download_with_the_expected_hash_loads(s3_file):
    dataset = await preparation.load_dataset_from_s3("https://s3/data.json", expected_sha256=s3_file)

    assert len(dataset) == 1


async def test_a_download_with_another_hash_is_a_data_fetch_error(s3_file):
    with pytest.raises(DataFetchError, match="sha256"):
        await preparation.load_dataset_from_s3("https://s3/data.json", expected_sha256="0" * 64)


def _grpo_task(**overrides) -> GrpoRawTask:
    fields = dict(
        task_id=TASK_ID, model_id=t_cst.AFFINE_GRPO_MODEL_ID, ds="affine-grpo:r1:b9:build17", field_prompt="prompt",
        extra_column="extra", field_rollouts="rollouts", field_sft="sft",
        reward_functions=[RewardFunction(reward_func="def f(completions, **kwargs):\n    return [0.0]", reward_weight=1.0)],
        status=TaskStatus.PREPARING_DATA, is_organic=False, account_id=uuid4(), hours_to_complete=2.5,
        created_at=datetime(2026, 11, 30), file_format=FileFormat.S3,
    )  # fmt: skip
    fields.update(overrides)
    return GrpoRawTask(**fields)


async def test_prep_never_gates_an_absolutely_scored_grpo_task_on_near_duplicates(monkeypatch):
    rate = AsyncMock()
    monkeypatch.setattr(preparation.asyncio, "to_thread", rate)
    repeated = Dataset.from_list([{"prompt": "the same prompt"}] * 50)

    await preparation.reject_near_duplicate_dataset(_grpo_task(), repeated)

    rate.assert_not_awaited()


async def test_prep_still_gates_a_grpo_task_without_rollouts(monkeypatch):
    monkeypatch.setattr(preparation.asyncio, "to_thread", AsyncMock(return_value=0.9))
    repeated = Dataset.from_list([{"prompt": "the same prompt"}] * 50)

    with pytest.raises(preparation.NearDuplicateDatasetError):
        await preparation.reject_near_duplicate_dataset(_grpo_task(field_rollouts=None, field_sft=None), repeated)


def test_model_prep_never_rejects_an_absolutely_scored_grpo_task_on_near_duplicates():
    stats = SimpleNamespace(dataset=SimpleNamespace(near_duplicate_rate=0.9))

    assert orchestrator._exceeds_near_duplicate_threshold(_grpo_task(), stats) is False
    assert orchestrator._exceeds_near_duplicate_threshold(_grpo_task(field_rollouts=None, field_sft=None), stats) is True
