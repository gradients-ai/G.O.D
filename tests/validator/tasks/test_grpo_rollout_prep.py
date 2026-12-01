"""Data prep of a GRPO task with rollout and SFT columns and a given split (the Affine GRPO task).

The train file keeps the rollout and SFT columns as nested lists, the test file (which has neither) gets the prompt and
the extra column only, and the given split is not held to the dataset row minimum. GRPO tasks without these columns
prep as before.
"""

import json
import uuid
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from datasets import Dataset

import validator.tasks.datasets.constants as cst
from core.models.dataset_models import FileFormat
from core.models.reward_models import RewardFunction
from core.models.task_models import TaskStatus
from validator.scoring.tasks import _get_dataset_type
from validator.tasks import requests
from validator.tasks.datasets import preparation
from validator.tasks.datasets.affine_grpo_data import AffineGrpoBuildGone
from validator.tasks.datasets.affine_grpo_data import AffineGrpoTaskData
from validator.tasks.models import GrpoRawTask
from validator.tasks.models import InstructTextRawTask


TRAIN_URL = "https://content-s3/affine-grpo/train.json"
TEST_URL = "https://content-s3/affine-grpo/test.json"
FRESH_TRAIN_URL = "https://content-s3/affine-grpo/train.json?sig=fresh"
FRESH_TEST_URL = "https://content-s3/affine-grpo/test.json?sig=fresh"
N_TRAIN = 300
N_TEST = 100


def _extra(i: int) -> str:
    return json.dumps({"answer": str(i), "task_id": f"t{i}"})


def _train_row(i: int) -> dict:
    rollouts = [
        {"output": f"<think>work {i}</think> \\boxed{{{i}}}", "reward": 1.0, "round": "r000197"},
        {"output": f"wrong \\boxed{{{i + 1}}}", "reward": 0.0, "round": "r000198"},
    ]
    sft = [{"output": f"trace {i} \\boxed{{{i}}}", "round": "r000186"}] if i % 2 else []
    return {"prompt": f"What is {i} + 0?", "extra": _extra(i), "rollouts": rollouts if i % 3 else [], "sft": sft}


def _test_row(i: int) -> dict:
    return {"prompt": f"What is {i} * 1?", "extra": _extra(i)}


def _task(**overrides) -> GrpoRawTask:
    fields = dict(
        task_id=uuid.uuid4(),
        model_id="org/model",
        ds="affine-grpo:r000200:b95:build17",
        field_prompt="prompt",
        extra_column="extra",
        field_rollouts="rollouts",
        field_sft="sft",
        system_prompt="Solve the math problem.",
        reward_functions=[
            RewardFunction(reward_func="def f(completions, extra_data=None, **kwargs):\n    return [0.0]", reward_weight=1.0)
        ],
        status=TaskStatus.PREPARING_DATA,
        is_organic=False,
        account_id=uuid.uuid4(),
        hours_to_complete=2.5,
        created_at=datetime(2026, 11, 30),
        file_format=FileFormat.S3,
        training_data=TRAIN_URL,
        test_data=TEST_URL,
    )
    fields.update(overrides)
    return GrpoRawTask(**fields)


@pytest.fixture
def seams(monkeypatch):
    state = SimpleNamespace(train=[_train_row(i) for i in range(N_TRAIN)], test=[_test_row(i) for i in range(N_TEST)], uploads={})

    state.downloads = []

    async def download(name, file_format, max_file_size_bytes=None, expected_sha256=None):
        state.downloads.append((name, expected_sha256))
        return Dataset.from_list(state.train if name in (TRAIN_URL, FRESH_TRAIN_URL) else state.test)

    async def upload(path, bucket, object_name):
        with open(path) as f:
            state.uploads[object_name.split("_", 1)[1]] = json.load(f)
        return f"https://minio/{object_name}?sig=secret"

    monkeypatch.setattr(preparation, "download_and_load_dataset", download)
    monkeypatch.setattr(preparation, "upload_file_to_minio", upload)
    monkeypatch.setattr(preparation, "reject_near_duplicate_dataset", AsyncMock())
    return state


@pytest.fixture(params=[False, True], ids=["in-memory", "memory-efficient"])
def prep_mode(request, monkeypatch):
    monkeypatch.setenv("GOD_MEMORY_EFFICIENT_PREP", "true" if request.param else "false")


async def test_train_keeps_rollouts_and_sft_as_nested_lists(seams, prep_mode):
    await preparation.prepare_text_task(_task(), keypair=None, psql_db="db")

    train = seams.uploads["train_data.json"]
    assert len(train) == N_TRAIN
    for row, source in zip(train, seams.train):
        assert set(row) == {cst.STANDARD_GRPO_PROMPT_COLUMN, cst.STANDARD_GRPO_EXTRA_COLUMN, "rollouts", "sft"}
        assert row[cst.STANDARD_GRPO_PROMPT_COLUMN] == source["prompt"]
        assert row[cst.STANDARD_GRPO_EXTRA_COLUMN] == source["extra"]
        assert row["rollouts"] == source["rollouts"]
        assert [{k: v for k, v in trace.items() if v is not None} for trace in row["sft"]] == source["sft"]


async def test_test_file_has_the_prompt_and_extra_column_only(seams, prep_mode):
    await preparation.prepare_text_task(_task(), keypair=None, psql_db="db")

    test = seams.uploads["test_data.json"]
    assert test == [
        {cst.STANDARD_GRPO_PROMPT_COLUMN: r["prompt"], cst.STANDARD_GRPO_EXTRA_COLUMN: r["extra"]} for r in seams.test
    ]


async def test_a_given_rollout_split_is_not_held_to_the_row_minimum(seams):
    assert N_TRAIN + N_TEST < cst.MINIMUM_DATASET_ROWS
    split = await preparation.prepare_text_task(_task(), keypair=None, psql_db="db")
    assert split.train_url and split.test_url


async def test_a_grpo_task_without_rollouts_is_still_held_to_the_row_minimum(seams):
    seams.train = [{"prompt": r["prompt"], "extra": r["extra"]} for r in seams.train]
    with pytest.raises(ValueError, match="minimum required"):
        await preparation.prepare_text_task(_task(field_rollouts=None, field_sft=None), keypair=None, psql_db="db")


async def test_a_train_file_without_the_rollout_column_fails_prep(seams):
    seams.train = [{"prompt": r["prompt"], "extra": r["extra"], "sft": r["sft"]} for r in seams.train]
    with pytest.raises(ValueError, match="not found in train dataset"):
        await preparation.prepare_text_task(_task(), keypair=None, psql_db="db")


def test_columns_of_a_grpo_task_without_rollouts_are_unchanged():
    task = _task(field_rollouts=None, field_sft=None)
    assert preparation.pick_columns_to_sample(task) == [cst.STANDARD_GRPO_PROMPT_COLUMN, cst.STANDARD_GRPO_EXTRA_COLUMN]
    assert preparation.pick_columns_to_sample(_task(extra_column=None, field_rollouts=None, field_sft=None)) == [
        cst.STANDARD_GRPO_PROMPT_COLUMN
    ]


def test_columns_include_rollout_and_sft_columns_when_set():
    assert preparation.pick_columns_to_sample(_task()) == [
        cst.STANDARD_GRPO_PROMPT_COLUMN,
        cst.STANDARD_GRPO_EXTRA_COLUMN,
        "rollouts",
        "sft",
    ]


def test_columns_for_split_drops_only_missing_trace_columns():
    columns = preparation.pick_columns_to_sample(_task())
    test_split = Dataset.from_list([_test_row(0)])
    assert preparation.columns_for_split(_task(), columns, test_split) == [
        cst.STANDARD_GRPO_PROMPT_COLUMN,
        cst.STANDARD_GRPO_EXTRA_COLUMN,
    ]
    instruct = InstructTextRawTask(
        model_id="org/model",
        ds="org/ds",
        field_instruction="instruction",
        field_output="output",
        status=TaskStatus.PREPARING_DATA,
        is_organic=False,
        account_id=uuid.uuid4(),
        hours_to_complete=1.0,
        created_at=datetime(2026, 11, 30),
    )
    instruct_columns = [cst.STANDARD_INSTRUCT_COLUMN, cst.STANDARD_OUTPUT_COLUMN]
    assert preparation.columns_for_split(instruct, instruct_columns, test_split) == instruct_columns


async def test_after_prep_the_task_names_the_files_columns(seams):
    """Prep writes the extra column as extra_data and keeps the rollout and SFT names: the task and the miner's dataset
    type must name exactly the columns the train file holds."""
    task = await requests.run_text_task_prep(_task(), keypair=None, psql_db="db")

    assert task.field_prompt == cst.STANDARD_GRPO_PROMPT_COLUMN
    assert task.extra_column == cst.STANDARD_GRPO_EXTRA_COLUMN
    assert (task.field_rollouts, task.field_sft) == ("rollouts", "sft")
    train_columns = set(seams.uploads["train_data.json"][0])
    for dataset_type in (requests.prepare_text_task_request(task).dataset_type, _get_dataset_type(task)):
        named = {dataset_type.field_prompt, dataset_type.extra_column, dataset_type.field_rollouts, dataset_type.field_sft}
        assert named == train_columns


async def test_after_prep_a_task_without_an_extra_column_names_none(seams):
    seams.train = [{"prompt": r["prompt"], "rollouts": r["rollouts"], "sft": r["sft"]} for r in seams.train]
    seams.test = [{"prompt": r["prompt"]} for r in seams.test]
    task = await requests.run_text_task_prep(_task(extra_column=None), keypair=None, psql_db="db")
    assert task.extra_column is None
    assert requests.prepare_text_task_request(task).dataset_type.extra_column is None


async def test_a_named_extra_column_missing_from_the_data_fails_prep(seams):
    seams.train = [{k: v for k, v in r.items() if k != "extra"} for r in seams.train]
    with pytest.raises(ValueError, match="not found in train dataset"):
        await preparation.prepare_text_task(_task(), keypair=None, psql_db="db")


# The test file of a given rollout split is a pool of eligible test prompts; prep keeps a seeded sample of it.
SAMPLE = 30


@pytest.fixture
def small_sample(monkeypatch):
    monkeypatch.setattr(cst, "GRPO_ROLLOUT_TEST_SAMPLE_ROWS", SAMPLE)


async def _prepped_test_rows(seams, task) -> list[dict]:
    await preparation.prepare_text_task(task, keypair=None, psql_db="db")
    return seams.uploads["test_data.json"]


def _pool_index(seams, rows: list[dict]) -> list[int]:
    prompts = [row["prompt"] for row in seams.test]
    return [prompts.index(row[cst.STANDARD_GRPO_PROMPT_COLUMN]) for row in rows]


async def test_the_test_set_is_a_sample_of_the_pool_in_file_order(seams, prep_mode, small_sample):
    rows = await _prepped_test_rows(seams, _task())

    assert len(rows) == SAMPLE
    indices = _pool_index(seams, rows)  # every row comes from the given file, so its exclusions carry through
    assert indices == sorted(indices) and len(set(indices)) == SAMPLE
    for row, index in zip(rows, indices):
        assert row[cst.STANDARD_GRPO_EXTRA_COLUMN] == seams.test[index]["extra"]
    assert len(seams.uploads["train_data.json"]) == N_TRAIN  # train rows untouched


async def test_the_sample_is_fixed_by_the_task_id(seams, small_sample):
    task_id = uuid.uuid4()
    first = await _prepped_test_rows(seams, _task(task_id=task_id))
    again = await _prepped_test_rows(seams, _task(task_id=task_id))
    other = await _prepped_test_rows(seams, _task(task_id=uuid.uuid4()))

    assert again == first
    assert other != first


async def test_a_pool_no_larger_than_the_sample_is_kept_whole(seams, monkeypatch):
    monkeypatch.setattr(cst, "GRPO_ROLLOUT_TEST_SAMPLE_ROWS", N_TEST)
    rows = await _prepped_test_rows(seams, _task())
    assert _pool_index(seams, rows) == list(range(N_TEST))


async def test_a_task_without_an_id_cannot_draw_its_test_set(seams, small_sample):
    with pytest.raises(ValueError, match="task id"):
        await preparation.prepare_text_task(_task(task_id=None), keypair=None, psql_db="db")


async def test_a_given_split_without_rollouts_keeps_its_whole_test_file(seams, small_sample, monkeypatch):
    monkeypatch.setattr(cst, "MINIMUM_DATASET_ROWS", 1)
    seams.train = [{"prompt": r["prompt"], "extra": r["extra"]} for r in seams.train]
    rows = await _prepped_test_rows(seams, _task(field_rollouts=None, field_sft=None))
    assert _pool_index(seams, rows) == list(range(N_TEST))


async def test_an_instruct_given_split_keeps_its_whole_test_file(seams, small_sample, monkeypatch):
    monkeypatch.setattr(cst, "MINIMUM_DATASET_ROWS", 1)
    seams.train = [{"instruction": f"q{i}", "output": f"a{i}"} for i in range(N_TRAIN)]
    seams.test = [{"instruction": f"tq{i}", "output": f"ta{i}"} for i in range(N_TEST)]
    task = InstructTextRawTask(
        task_id=uuid.uuid4(),
        model_id="org/model",
        ds="org/ds",
        field_instruction="instruction",
        field_output="output",
        status=TaskStatus.PREPARING_DATA,
        is_organic=False,
        account_id=uuid.uuid4(),
        hours_to_complete=1.0,
        created_at=datetime(2026, 11, 30),
        file_format=FileFormat.S3,
        training_data=TRAIN_URL,
        test_data=TEST_URL,
    )
    await preparation.prepare_text_task(task, keypair=None, psql_db="db")
    assert [row[cst.STANDARD_INSTRUCT_COLUMN] for row in seams.uploads["test_data.json"]] == [f"tq{i}" for i in range(N_TEST)]


async def test_prep_downloads_the_recorded_build_at_fresh_urls_and_checks_its_hashes(seams, monkeypatch):
    fresh = AffineGrpoTaskData(
        build_id=17, train_url=FRESH_TRAIN_URL, test_url=FRESH_TEST_URL, train_sha256="a" * 64, test_sha256="b" * 64
    )
    fetch = AsyncMock(return_value=fresh)
    monkeypatch.setattr(preparation, "fresh_affine_grpo_task_data", fetch)
    task = _task()

    await preparation.prepare_text_task(task, keypair="keypair", psql_db="db")

    assert fetch.await_args.args == (task.task_id, "keypair", "db")
    assert seams.downloads == [(FRESH_TRAIN_URL, "a" * 64), (FRESH_TEST_URL, "b" * 64)]


async def test_prep_of_a_task_whose_build_is_gone_fails_the_task(seams, monkeypatch):
    monkeypatch.setattr(
        preparation, "fresh_affine_grpo_task_data", AsyncMock(side_effect=AffineGrpoBuildGone("build 17 is gone"))
    )

    with pytest.raises(AffineGrpoBuildGone):
        await preparation.prepare_text_task(_task(), keypair="keypair", psql_db="db")

    assert seams.downloads == []


async def test_a_grpo_task_with_no_build_record_downloads_its_stored_urls_unchecked(seams, monkeypatch):
    monkeypatch.setattr(preparation, "fresh_affine_grpo_task_data", AsyncMock(return_value=None))

    await preparation.prepare_text_task(_task(), keypair="keypair", psql_db="db")

    assert seams.downloads == [(TRAIN_URL, None), (TEST_URL, None)]
