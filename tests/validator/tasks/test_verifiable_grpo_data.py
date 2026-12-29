"""Task prep's view of the verifiable maths GRPO builds: the recorded build fetched again by id at fresh urls, a gone
build failing the task, an unreachable service retried as a data fetch; the hash check of a download before its rows are
rewritten; the rows' string and list answers written as the extra data {"answer": ...}; and a prep of the task from a
build, with its test set drawn from the pool and the gold answers intact."""

import hashlib
import json
import uuid
from datetime import datetime
from datetime import timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from datasets import Dataset

import validator.tasks.datasets.constants as cst
from core.models.dataset_models import FileFormat
from core.models.reward_models import RewardFunction
from core.models.task_models import TaskStatus
from validator.evaluation.grpo_rewards import parse_extra_data
from validator.tasks.datasets import preparation
from validator.tasks.datasets import verifiable_grpo_data
from validator.tasks.datasets.fetch import DataFetchError
from validator.tasks.datasets.verifiable_grpo_data import VerifiableGrpoBuildGone
from validator.tasks.datasets.verifiable_grpo_data import VerifiableGrpoTaskData
from validator.tasks.datasets.verifiable_grpo_data import verifiable_row
from validator.tasks.datasets.verifiable_grpo_data import write_verifiable_rows
from validator.tasks.models import GrpoRawTask
from validator.tasks.models import VerifiableGrpoTaskBuild
from validator.tournament import constants as t_cst


TASK_ID = uuid.uuid4()
FRESH_TRAIN = "https://content-s3/verifiable-grpo/train.jsonl?X-Amz-Signature=fresh-train"
FRESH_TEST = "https://content-s3/verifiable-grpo/test.jsonl?X-Amz-Signature=fresh-test"
REWARD_SOURCE = "def verifiable_math_reward(completions, extra_data=None, **kwargs):\n    return [0.0 for _ in completions]\n"


def _record(build_id: int = 12) -> VerifiableGrpoTaskBuild:
    now = datetime.now(timezone.utc)
    return VerifiableGrpoTaskBuild(
        task_id=TASK_ID, build_id=build_id, ds=f"verifiable-math:build{build_id}", built_at=now, checked_at=now,
        check_age_hours=0.0, stale=False,
    )  # fmt: skip


def _response(build_id: int = 12) -> dict:
    now = datetime.now(timezone.utc).isoformat()
    return {
        "build_id": build_id, "built_at": now, "checked_at": now, "ds": f"verifiable-math:build{build_id}", "kind": "maths",
        "n_datasets": 3, "train_s3_url": FRESH_TRAIN, "test_s3_url": FRESH_TEST, "train_sha256": "a" * 64,
        "test_sha256": "b" * 64, "report": {"train_rows": 6000, "test_rows": 600},
    }  # fmt: skip


def _status_error(status: int) -> httpx.HTTPStatusError:
    request = httpx.Request("GET", "https://content/verifiable-grpo-data")
    return httpx.HTTPStatusError("refused", request=request, response=httpx.Response(status, request=request))


@pytest.fixture
def service(monkeypatch):
    seams = SimpleNamespace(record=AsyncMock(return_value=_record()), call=AsyncMock(return_value=_response()))
    monkeypatch.setattr(verifiable_grpo_data, "get_verifiable_grpo_task_build", seams.record)
    monkeypatch.setattr(verifiable_grpo_data, "call_content_service", seams.call)
    return seams


# ---- the build fetched again at prep ----


async def test_the_recorded_build_is_fetched_by_id_at_fresh_urls(service):
    data = await verifiable_grpo_data.fresh_verifiable_grpo_task_data(TASK_ID, "keypair", "db")

    assert service.call.await_args.kwargs["params"] == {"build_id": 12}
    assert (data.train_url, data.test_url) == (FRESH_TRAIN, FRESH_TEST)
    assert (data.train_sha256, data.test_sha256) == ("a" * 64, "b" * 64)
    assert "fresh-train" not in repr(data)


async def test_a_task_without_a_build_record_is_left_as_it_is(service):
    service.record.return_value = None
    assert await verifiable_grpo_data.fresh_verifiable_grpo_task_data(TASK_ID, "keypair", "db") is None
    service.call.assert_not_awaited()


@pytest.mark.parametrize("status", [404, 410])
async def test_a_build_the_service_no_longer_has_is_gone(service, status):
    service.call.side_effect = _status_error(status)
    with pytest.raises(VerifiableGrpoBuildGone, match="build 12"):
        await verifiable_grpo_data.fresh_verifiable_grpo_task_data(TASK_ID, "keypair", "db")


@pytest.mark.parametrize("error", [_status_error(503), httpx.ConnectError("down")])
async def test_a_service_that_cannot_answer_is_a_data_fetch_error(service, error):
    service.call.side_effect = error
    with pytest.raises(DataFetchError):
        await verifiable_grpo_data.fresh_verifiable_grpo_task_data(TASK_ID, "keypair", "db")


async def test_an_answer_about_another_build_is_refused(service):
    service.call.return_value = _response(build_id=13)
    with pytest.raises(ValueError, match="answered build 13 for build 12"):
        await verifiable_grpo_data.fresh_verifiable_grpo_task_data(TASK_ID, "keypair", "db")


# ---- rows ----


def test_a_string_answer_becomes_the_extra_data_answer():
    row = verifiable_row({"prompt": "What is 6*7?", "answer": "42", "source": "org/maths-a", "row_id": 7}, 1)

    assert row == {"prompt": "What is 6*7?", "answer": '{"answer": "42"}', "source": "org/maths-a", "row_id": "7"}


def test_a_list_answer_keeps_its_parts():
    row = verifiable_row({"prompt": "Solve x^2=4.", "answer": ["2", "-2"], "source": "s", "row_id": "r1"}, 1)

    assert json.loads(row["answer"]) == {"answer": ["2", "-2"]}


@pytest.mark.parametrize(
    "row",
    [
        pytest.param({"prompt": "Q", "answer": ""}, id="empty-answer"),
        pytest.param({"prompt": "Q"}, id="no-answer"),
        pytest.param({"prompt": "Q", "answer": 42}, id="non-string-answer"),
        pytest.param({"prompt": "Q", "answer": []}, id="empty-list"),
        pytest.param({"prompt": "Q", "answer": ["1", ""]}, id="empty-part"),
        pytest.param({"prompt": "Q", "answer": ["1", 2]}, id="non-string-part"),
        pytest.param({"prompt": " ", "answer": "1"}, id="blank-prompt"),
        pytest.param(["Q", "1"], id="not-an-object"),
    ],
)
def test_a_row_without_a_prompt_or_gold_answer_is_refused(row):
    with pytest.raises(ValueError, match="row 3"):
        verifiable_row(row, 3)


def test_a_file_mixing_string_and_list_answers_is_rewritten_row_by_row(tmp_path):
    source = tmp_path / "build.jsonl"
    source.write_text(
        json.dumps({"prompt": "A", "answer": "1", "source": "s", "row_id": 1})
        + "\n\n"
        + json.dumps({"prompt": "B", "answer": ["1", "2"], "source": "s", "row_id": 2})
        + "\n"
    )
    target = tmp_path / "rows.jsonl"

    write_verifiable_rows(str(source), str(target))

    rows = [json.loads(line) for line in target.read_text().splitlines()]
    assert [row["prompt"] for row in rows] == ["A", "B"]
    assert parse_extra_data([row["answer"] for row in rows]) == [{"answer": "1"}, {"answer": ["1", "2"]}]


def test_a_line_that_is_not_json_is_refused(tmp_path):
    source = tmp_path / "build.jsonl"
    source.write_text('{"prompt": "A", "answer": "1"}\nnot json\n')
    with pytest.raises(ValueError, match="row 2 is not JSON"):
        write_verifiable_rows(str(source), str(tmp_path / "rows.jsonl"))


# ---- download: the hash is checked on the file as served, then its rows are rewritten ----

CONTENT = (
    json.dumps({"prompt": "What is 1+1?", "answer": "2", "source": "s", "row_id": 1})
    + "\n"
    + json.dumps({"prompt": "Roots of x^2-1?", "answer": ["1", "-1"], "source": "s", "row_id": 2})
    + "\n"
).encode()


@pytest.fixture
def s3_file(monkeypatch, tmp_path):
    async def fetch(url, save_path=None):
        path = tmp_path / "build.jsonl"
        path.write_bytes(CONTENT)
        return str(path)

    monkeypatch.setattr(preparation, "fetch_s3_file", fetch)
    return hashlib.sha256(CONTENT).hexdigest()


async def test_a_build_file_with_the_expected_hash_loads_rewritten(s3_file):
    dataset = await preparation.load_dataset_from_s3(
        "https://s3/build.jsonl", expected_sha256=s3_file, rewrite_rows=write_verifiable_rows
    )

    assert dataset.column_names == ["prompt", "answer", "source", "row_id"]
    assert parse_extra_data(dataset["answer"]) == [{"answer": "2"}, {"answer": ["1", "-1"]}]


async def test_a_build_file_with_another_hash_is_a_data_fetch_error(s3_file):
    with pytest.raises(DataFetchError, match="sha256"):
        await preparation.load_dataset_from_s3(
            "https://s3/build.jsonl", expected_sha256="0" * 64, rewrite_rows=write_verifiable_rows
        )


# ---- prep of the task ----

N_TRAIN = 300
N_TEST = 100


def _train_row(i: int) -> dict:
    answer = [str(i), str(-i)] if i % 2 else str(i)
    return {"prompt": f"What is {i} + 0?", "answer": json.dumps({"answer": answer}), "source": "s", "row_id": str(i)}


def _test_row(i: int) -> dict:
    answer = [str(i), "7"] if i % 3 == 0 else str(i)
    return {"prompt": f"What is {i} * 1?", "answer": json.dumps({"answer": answer}), "source": "s", "row_id": f"t{i}"}


def _task(**overrides) -> GrpoRawTask:
    fields = dict(
        task_id=TASK_ID, model_id=t_cst.AFFINE_GRPO_MODEL_ID, ds="verifiable-math:build12", field_prompt="prompt",
        extra_column="answer", system_prompt="Solve the math problem.",
        reward_functions=[RewardFunction(reward_func=REWARD_SOURCE, reward_weight=1.0)],
        status=TaskStatus.PREPARING_DATA, is_organic=False, account_id=uuid.uuid4(), hours_to_complete=2.5,
        created_at=datetime(2026, 12, 29), file_format=FileFormat.S3, training_data="https://stored/train.jsonl",
        test_data="https://stored/test.jsonl",
    )  # fmt: skip
    fields.update(overrides)
    return GrpoRawTask(**fields)


@pytest.fixture
def prep(monkeypatch):
    state = SimpleNamespace(downloads=[], uploads={})

    async def download(name, file_format, max_file_size_bytes=None, expected_sha256=None, rewrite_rows=None):
        state.downloads.append((name, expected_sha256, rewrite_rows))
        rows = [_train_row(i) for i in range(N_TRAIN)] if name == FRESH_TRAIN else [_test_row(i) for i in range(N_TEST)]
        return Dataset.from_list(rows)

    async def upload(path, bucket, object_name):
        with open(path) as f:
            state.uploads[object_name.split("_", 1)[1]] = json.load(f)
        return f"https://minio/{object_name}?sig=secret"

    fresh = VerifiableGrpoTaskData(
        build_id=12, train_url=FRESH_TRAIN, test_url=FRESH_TEST, train_sha256="a" * 64, test_sha256="b" * 64
    )
    state.fetch = AsyncMock(return_value=fresh)
    state.affine_fetch = AsyncMock()
    monkeypatch.setattr(preparation, "download_and_load_dataset", download)
    monkeypatch.setattr(preparation, "upload_file_to_minio", upload)
    monkeypatch.setattr(preparation, "fresh_verifiable_grpo_task_data", state.fetch)
    monkeypatch.setattr(preparation, "fresh_affine_grpo_task_data", state.affine_fetch)
    # The real near-duplicate gate runs: an absolutely scored GRPO task must skip it.
    monkeypatch.setattr(preparation, "compute_near_duplicate_rate", lambda texts: pytest.fail("the near-duplicate gate ran"))
    monkeypatch.setattr(cst, "GRPO_ROLLOUT_TEST_SAMPLE_ROWS", 40)
    return state


async def test_prep_fetches_the_build_checks_its_hashes_and_rewrites_its_rows(prep):
    task = _task()

    await preparation.prepare_text_task(task, keypair="keypair", psql_db="db")

    assert prep.fetch.await_args.args == (TASK_ID, "keypair", "db")
    prep.affine_fetch.assert_not_awaited()
    assert prep.downloads == [
        (FRESH_TRAIN, "a" * 64, write_verifiable_rows),
        (FRESH_TEST, "b" * 64, write_verifiable_rows),
    ]


async def test_prep_draws_the_test_set_from_the_pool_and_keeps_the_gold_answers(prep):
    await preparation.prepare_text_task(_task(), keypair="keypair", psql_db="db")

    test_rows = prep.uploads["test_data.json"]
    assert len(test_rows) == 40  # the sample, not the whole pool of 100
    extra = parse_extra_data([row[cst.STANDARD_GRPO_EXTRA_COLUMN] for row in test_rows])
    assert all(isinstance(item["answer"], (str, list)) for item in extra)
    assert any(isinstance(item["answer"], list) for item in extra)
    train_rows = prep.uploads["train_data.json"]
    assert len(train_rows) == N_TRAIN
    assert set(train_rows[0]) == {cst.STANDARD_GRPO_PROMPT_COLUMN, cst.STANDARD_GRPO_EXTRA_COLUMN}


async def test_the_sample_is_fixed_by_the_task_id(prep):
    first, second = _task(), _task()
    await preparation.prepare_text_task(first, keypair="keypair", psql_db="db")
    rows_first = prep.uploads["test_data.json"]
    await preparation.prepare_text_task(second, keypair="keypair", psql_db="db")
    assert prep.uploads["test_data.json"] == rows_first


def test_only_a_task_graded_by_the_verifiable_reward_with_a_test_file_is_a_verifiable_build_split():
    other = RewardFunction(reward_func="def other(completions, extra_data=None, **kwargs):\n    return [0.0]", reward_weight=1.0)

    assert preparation._is_given_verifiable_split(_task())
    assert preparation._is_given_build_split(_task())
    assert not preparation._is_given_verifiable_split(_task(reward_functions=[other]))
    assert not preparation._is_given_verifiable_split(_task(test_data=None))
