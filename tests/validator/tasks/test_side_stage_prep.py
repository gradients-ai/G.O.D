"""Prep of an IF, maths or code round task of the side tournament cascade (preparation.prepare_text_task, side branch).

The task's file is its stage's one questions file, fetched again at a fresh url and checked against the manifest's sha256; the
test set is the stage's round split, the train file has no pool question of that stage, and the eval set is recorded.
A task not registered on its round yet is held (DataFetchError); a pool of another question set fails prep. Also the
stage file set itself (stage_data: manifest pinned by sha256) and the per-stage question id key of the sharded eval.
"""

import hashlib
import json
import uuid
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from datasets import Dataset

import validator.tasks.datasets.constants as cst
from core.constants.environments import TrainingStartPoint
from core.models.dataset_models import FileFormat
from core.models.task_models import TaskStatus
from validator.side_tournament import sharded_eval
from validator.side_tournament import stage_data
from validator.side_tournament import stages
from validator.side_tournament.round_test_set import SideRoundTestSetError
from validator.tasks.datasets import preparation
from validator.tasks.datasets.fetch import DataFetchError
from validator.tasks.models import GrpoRawTask
from validator.tasks.rewards.code_tests import code_tests_reward_function
from validator.tasks.rewards.if_checks import if_constraints_reward_function
from validator.tournament import constants as t_cst


SHA = "b" * 64
POOL_URL = "https://s3/side/datasets/if/v1/pool.jsonl?sig=fresh"
ROUND_IDS = ["if-3", "if-7", "if-104"]  # r1: two former train rows, one former test row
SPARE_IDS = ["if-5", "if-101"]


def _if_row(i: int) -> dict:
    extra = {"id": f"if-{i}", "instruction_ids": ["punctuation:no_comma"], "kwargs": [{}]}
    return {"prompt": f"Write about topic {i} without commas.", "extra": json.dumps(extra)}


def _code_row(i: int) -> dict:
    extra = {"task_id": f"c-{i}", "id": f"c-{i}", "tests": [{"input": "1\n", "output": "1\n", "sample": True}]}
    return {"prompt": f"Problem {i}: echo the input.", "extra": json.dumps(extra)}


def _pool(stage: str, round_ids: list[str], spare_ids: list[str], split: str, source_ref: str) -> list[dict]:
    rows = [{"question_id": q, "split": split, "build_id": None, "stage": stage, "source_ref": source_ref} for q in round_ids]
    rows += [{"question_id": q, "split": "spare", "build_id": None, "stage": stage, "source_ref": source_ref} for q in spare_ids]
    return rows


def _files(stage: str) -> stage_data.StageFiles:
    dataset = stages.StageDataset(
        stage=stages.as_stage(stage),
        version="v1",
        prefix=f"side/datasets/{stage}/v1/",
        manifest_sha256=SHA,
        questions_file=stages.spec(stage).dataset_questions_file,
    )
    return stage_data.StageFiles(dataset, POOL_URL, "1" * 64)


def _task(stage: str) -> GrpoRawTask:
    factory = if_constraints_reward_function if stage == "if" else code_tests_reward_function
    return GrpoRawTask(
        task_id=uuid.uuid4(),
        model_id=t_cst.AFFINE_GRPO_MODEL_ID,
        ds=f"side-{stage}:v1",
        field_prompt="prompt",
        extra_column="extra",
        reward_functions=[factory(1.0)],
        status=TaskStatus.PREPARING_DATA,
        is_organic=False,
        account_id=uuid.uuid4(),
        hours_to_complete=2.0,
        created_at=datetime(2027, 1, 1),
        file_format=FileFormat.S3,
        training_data="https://s3/stale-train?sig=old",
        test_data="https://s3/stale-test?sig=old",
        training_start_point=TrainingStartPoint.OWN_PREVIOUS_ROUND,
    )


@pytest.fixture
def seams(monkeypatch):
    state = SimpleNamespace(
        files={"if": _files("if"), "code": _files("code")},
        data={
            # the IF pool file: the former test rows (100-109) first, then the former train rows
            "if": {POOL_URL: [_if_row(i) for i in [*range(100, 110), *range(100)]]},
            "code": {POOL_URL: [_code_row(i) for i in range(60)]},
        },
        stage="if",
        side_round=None,
        downloads=[],
        recorded=[],
        uploads={},
    )

    async def download(name, file_format, max_file_size_bytes=None, expected_sha256=None, all_columns=False):
        state.downloads.append((name, expected_sha256))
        return Dataset.from_list(state.data[state.stage][name])

    async def upload(path, bucket, object_name):
        with open(path) as f:
            state.uploads[object_name.split("_", 1)[1]] = json.load(f)
        return f"https://minio/{object_name}?sig=secret"

    async def stage_files(stage):
        return state.files[stages.as_stage(stage).value]

    async def round_pool(task_id, psql_db):
        return state.side_round

    async def record(task_id, question_ids, set_hash, psql_db):
        state.recorded.append((task_id, list(question_ids), set_hash))

    monkeypatch.setattr(preparation, "download_and_load_dataset", download)
    monkeypatch.setattr(preparation, "upload_file_to_minio", upload)
    monkeypatch.setattr(preparation, "reject_near_duplicate_dataset", AsyncMock())
    monkeypatch.setattr(preparation, "stage_files", stage_files)
    monkeypatch.setattr(preparation, "get_side_round_pool_for_task", round_pool)
    monkeypatch.setattr(preparation, "record_side_round_eval_set", record)
    return state


def _ids(rows: list[dict], key: str) -> list[str]:
    return [json.loads(row[cst.STANDARD_GRPO_EXTRA_COLUMN])[key] for row in rows]


async def test_an_if_task_tests_on_its_round_split_and_trains_on_every_other_question(seams):
    seams.side_round = (1, _pool("if", ROUND_IDS, SPARE_IDS, "r1", "side-if:v1"))
    task = _task("if")
    await preparation.prepare_text_task(task, keypair=None, psql_db="db")

    # the stage's one file at a fresh url, checked against the manifest's hash, downloaded once
    assert seams.downloads == [(POOL_URL, "1" * 64)]
    test_ids = _ids(seams.uploads["test_data.json"], "id")
    assert sorted(test_ids) == sorted(ROUND_IDS)
    assert test_ids == ["if-104", "if-3", "if-7"]  # in file order
    train_ids = set(_ids(seams.uploads["train_data.json"], "id"))
    assert not train_ids & set(ROUND_IDS + SPARE_IDS)
    assert len(train_ids) == 110 - 5  # the whole file minus the drawn ids, the former test rows included
    assert {"if-100", "if-109"} <= train_ids
    [(task_id, recorded_ids, set_hash)] = seams.recorded
    assert task_id == str(task.task_id) and recorded_ids == test_ids and len(set_hash) == 64
    assert "rollouts" not in seams.uploads["train_data.json"][0]


async def test_a_code_task_splits_its_one_questions_file(seams):
    seams.stage = "code"
    round_ids = ["c-1", "c-2", "c-40"]
    seams.side_round = (4, _pool("code", round_ids, ["c-9"], "final", "side-code:v1"))
    await preparation.prepare_text_task(_task("code"), keypair=None, psql_db="db")

    assert seams.downloads == [(POOL_URL, "1" * 64)]  # one file, downloaded once
    assert _ids(seams.uploads["test_data.json"], "task_id") == round_ids
    train_ids = set(_ids(seams.uploads["train_data.json"], "task_id"))
    assert not train_ids & {*round_ids, "c-9"} and len(train_ids) == 56
    assert seams.recorded[0][1] == round_ids


async def test_a_task_not_registered_on_its_round_yet_is_held(seams):
    seams.side_round = None
    with pytest.raises(DataFetchError, match="not registered"):
        await preparation.prepare_text_task(_task("if"), keypair=None, psql_db="db")
    assert seams.downloads == [] and seams.recorded == []


async def test_a_pool_of_another_question_set_fails_prep(seams):
    seams.side_round = (1, _pool("if", ROUND_IDS, SPARE_IDS, "r1", "side-if:v0"))
    with pytest.raises(SideRoundTestSetError, match="side-if:v0"):
        await preparation.prepare_text_task(_task("if"), keypair=None, psql_db="db")
    assert seams.downloads == [] and seams.recorded == []


async def test_a_question_of_the_split_not_in_the_file_fails_prep(seams):
    seams.side_round = (1, _pool("if", [*ROUND_IDS, "if-999"], SPARE_IDS, "r1", "side-if:v1"))
    with pytest.raises(SideRoundTestSetError, match="not in the questions file"):
        await preparation.prepare_text_task(_task("if"), keypair=None, psql_db="db")
    assert seams.recorded == []


# --- stage_data: the stage's frozen file set -------------------------------------------------------------------------


class FakeBucket:
    def __init__(self, objects: dict[str, bytes]):
        self.objects = objects
        self.presigned: list[str] = []

    async def download_file(self, bucket, key, path):
        if key not in self.objects:
            raise FileNotFoundError(key)
        with open(path, "wb") as f:
            f.write(self.objects[key])

    async def get_presigned_url(self, bucket, key, expires):
        self.presigned.append(key)
        return f"https://s3/{key}?sig=fresh"


def _manifest(files: dict[str, str]) -> bytes:
    return json.dumps({"files": {name: {"sha256": sha, "bytes": 1} for name, sha in files.items()}}).encode()


@pytest.fixture
def if_set(monkeypatch):
    manifest = _manifest({"pool.jsonl": "1" * 64})
    bucket = FakeBucket({"side/datasets/if/v7/manifest.json": manifest})
    monkeypatch.setattr(stage_data, "async_minio_client", bucket)
    monkeypatch.setenv("SIDE_DATASET_VERSION_IF", "v7")
    monkeypatch.setenv("SIDE_DATASET_MANIFEST_SHA256_IF", hashlib.sha256(manifest).hexdigest())
    monkeypatch.delenv("SIDE_DATASET_PREFIX_IF", raising=False)
    return bucket


async def test_the_stage_file_is_presigned_with_the_manifests_hash(if_set):
    files = await stage_data.stage_files("if")
    assert files.source_ref == "side-if:v7"
    assert files.sha256 == "1" * 64
    assert if_set.presigned == ["side/datasets/if/v7/pool.jsonl"]


async def test_a_manifest_without_the_pool_file_is_refused(if_set, monkeypatch):
    manifest = _manifest({"train.jsonl": "1" * 64, "test.jsonl": "2" * 64})  # an old two-file set
    if_set.objects["side/datasets/if/v7/manifest.json"] = manifest
    monkeypatch.setenv("SIDE_DATASET_MANIFEST_SHA256_IF", hashlib.sha256(manifest).hexdigest())
    with pytest.raises(DataFetchError, match="pool.jsonl"):
        await stage_data.stage_files("if")


async def test_a_manifest_of_another_hash_is_refused(if_set, monkeypatch):
    monkeypatch.setenv("SIDE_DATASET_MANIFEST_SHA256_IF", "f" * 64)
    with pytest.raises(DataFetchError, match="pinned"):
        await stage_data.stage_files("if")
    assert if_set.presigned == []


async def test_the_prefix_is_configurable_and_a_missing_set_is_held(if_set, monkeypatch):
    monkeypatch.setenv("SIDE_DATASET_PREFIX_IF", "elsewhere/if")
    with pytest.raises(DataFetchError, match="elsewhere/if/manifest.json"):
        await stage_data.stage_files("if")


def test_a_stage_without_a_version_is_not_configured(monkeypatch):
    monkeypatch.delenv("SIDE_DATASET_VERSION_IF", raising=False)
    monkeypatch.delenv("SIDE_DATASET_MANIFEST_SHA256_IF", raising=False)
    import dataclasses

    monkeypatch.setitem(
        stages.STAGES,
        stages.Stage.IF,
        dataclasses.replace(stages.STAGES[stages.Stage.IF], dataset_version=None, dataset_manifest_sha256=None),
    )
    with pytest.raises(stages.StageDatasetNotConfigured):
        stages.stage_dataset("if")
    monkeypatch.setenv("SIDE_DATASET_MANIFEST_SHA256_MATHS", "e" * 64)
    maths = stages.stage_dataset("maths")  # a frozen copy of an Affine build, like the other stages
    assert maths.source_ref == "side-maths:2027-01-02" and maths.prefix == "side/datasets/maths/2027-01-02/"


# --- sharded_eval: question ids per stage ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "eval_key, expected",
    [
        (1, "if-1"),
        (101, "t-1"),
        (2, "t-1"),
        (203, "t-1"),  # 101, 203: no extension keys any more
        (4, "t-1"),
        (None, "t-1"),
        (0, "t-1"),
        (1000, "t-1"),
    ],
)
def test_record_question_id_reads_the_stage_key_of_the_eval_set(eval_key, expected):
    record = {cst.STANDARD_GRPO_EXTRA_COLUMN: json.dumps({"id": "if-1", "task_id": "t-1"})}
    assert sharded_eval.record_question_id(record, eval_key) == expected


def test_shard_records_of_an_if_eval_set_find_the_if_ids():
    records = [{"extra": json.dumps({"id": f"if-{i}"})} for i in range(3)]
    assert sharded_eval.shard_records(records, [["if-2", "if-0"], ["if-1"]], eval_key=1) == [
        [records[2], records[0]],
        [records[1]],
    ]


def _pool_lines(path, n_plain: int, n_full: int) -> None:
    """A stage pool file: n_plain test rows without rollouts or SFT columns (about 1 KB each), then n_full train rows."""
    with open(path, "w", encoding="utf-8") as f:
        for i in range(n_plain):
            f.write(json.dumps({"prompt": "p" * 1000, "extra": json.dumps({"task_id": f"t{i}"})}) + "\n")
        for i in range(n_full):
            row = {
                "prompt": "q",
                "extra": json.dumps({"task_id": f"r{i}"}),
                "rollouts": [{"completion": "c", "reward": 1.0}],
                "sft": "answer",
            }
            f.write(json.dumps(row) + "\n")


async def test_a_pool_file_whose_first_block_has_no_rollouts_loads_every_column(tmp_path, monkeypatch):
    """12 MB of rows without rollouts/sft first (over the JSON loader's 10 MB block) still loads."""
    path = tmp_path / "pool.jsonl"
    _pool_lines(path, 12_000, 3)

    async def fetch(url, save_path):
        return str(path)

    monkeypatch.setattr(preparation, "fetch_s3_file", fetch)
    with pytest.raises(Exception):  # noqa: B017 - the plain loader infers the schema from the first block only
        await preparation.load_dataset_from_s3("s3://pool.jsonl")
    dataset = await preparation.load_dataset_from_s3("s3://pool.jsonl", all_columns=True)
    assert len(dataset) == 12_003 and {"prompt", "extra", "rollouts", "sft"} <= set(dataset.column_names)
    assert dataset[0]["rollouts"] is None and dataset[0]["sft"] is None
    assert dataset[-1]["rollouts"] == [{"completion": "c", "reward": 1.0}] and dataset[-1]["sft"] == "answer"


def test_json_lines_features_is_none_for_a_json_list(tmp_path):
    path = tmp_path / "list.json"
    path.write_text('[{"a": 1}]')
    assert preparation.json_lines_features(str(path)) is None


@pytest.mark.parametrize("bad", ['{"prompt": "cut off', '["not", "an", "object"]'])
def test_a_bad_json_line_raises_with_its_line_number_in_the_file(tmp_path, bad):
    path = tmp_path / "pool.jsonl"
    path.write_text('{"prompt": "a"}\n\n{"prompt": "b"}\n' + bad + '\n{"prompt": "c"}\n')  # the blank line counts
    with pytest.raises(preparation.JsonLinesError, match=rf"{path.name} line 4: not a"):
        preparation.load_json_lines_dataset(str(path))


async def test_a_pool_file_whose_first_sft_is_an_empty_list_loads_the_later_objects(tmp_path, monkeypatch):
    """The maths pool shape: test rows without the columns, then `sft: []`, then lists of objects (and an int first
    where a later row has a float, a struct key only a later row has)."""
    path = tmp_path / "pool.jsonl"
    rows = [
        {"prompt": "a", "extra": "{}"},
        {"prompt": "b", "extra": "{}", "rollouts": [], "sft": [], "n": 1},
        {"prompt": "c", "extra": "{}", "rollouts": [{"output": "o", "reward": 1.0}], "sft": [{"output": "s"}], "n": 2.5},
        {"prompt": "d", "extra": "{}", "rollouts": [{"output": "o", "reward": 0.5, "k": 3}], "sft": []},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    async def fetch(url, save_path):
        return str(path)

    monkeypatch.setattr(preparation, "fetch_s3_file", fetch)
    monkeypatch.setattr(preparation, "JSON_LINES_BATCH_ROWS", 1)  # every row its own batch: types merge across batches
    dataset = await preparation.load_dataset_from_s3("s3://pool.jsonl", all_columns=True)
    assert len(dataset) == 4
    assert dataset[0]["sft"] is None and dataset[1]["sft"] == [] and dataset[2]["sft"] == [{"output": "s"}]
    assert dataset[2]["n"] == 2.5 and dataset[1]["n"] == 1
    assert dataset[3]["rollouts"] == [{"output": "o", "reward": 0.5, "k": 3}]
    assert dataset[2]["rollouts"] == [{"output": "o", "reward": 1.0, "k": None}]


async def test_a_pool_file_with_a_line_over_2_mb_loads(tmp_path, monkeypatch):
    """pyarrow's JSON reader refuses a line over about 1 MB; the stage loader does not use it."""
    path = tmp_path / "pool.jsonl"
    big = {"prompt": "q", "extra": "{}", "rollouts": [{"output": "x" * 100_000, "reward": 1.0} for _ in range(22)]}
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"prompt": "p", "extra": "{}"}) + "\n")
        f.write(json.dumps(big) + "\n")
    assert path.stat().st_size > 2_000_000

    async def fetch(url, save_path):
        return str(path)

    monkeypatch.setattr(preparation, "fetch_s3_file", fetch)
    dataset = await preparation.load_dataset_from_s3("s3://pool.jsonl", all_columns=True)
    assert len(dataset) == 2 and dataset[0]["rollouts"] is None
    assert len(dataset[1]["rollouts"]) == 22 and len(dataset[1]["rollouts"][0]["output"]) == 100_000
