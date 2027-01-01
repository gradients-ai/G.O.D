import hashlib
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from validator.endpoints import cascade as cascade_endpoint
from validator.side_tournament import public_questions
from validator.side_tournament import stages
from validator.tasks.datasets.fetch import DataFetchError


KEY = "frontend-key"

IF_ROW = {
    "id": "if-1",
    "prompt": "Write a poem. Use no commas.",
    "base_id": "b1",
    "extra": json.dumps({"id": "if-1", "base_id": "b1", "instruction_ids": ["no_comma"], "kwargs": [{}]}),
}
MATHS_ROW = {
    "prompt": "What is 6 * 7?",
    "extra": json.dumps({"task_id": "m-1", "answer": "42"}),
    "rollouts": [{"output": "42", "reward": 1.0, "round": 1}],
    "sft": ["<think>...</think>42"],
}
CODE_ROW = {
    "id": "c-1",
    "prompt": "Sum the numbers.",
    "extra": json.dumps(
        {
            "task_id": "c-1",
            "id": "c-1",
            "source": "s",
            "url": "u",
            "tests": [
                {"input": "1 2", "output": "3", "sample": True},
                {"input": "5 5", "output": "10", "sample": False},
            ],
        }
    ),
}


def _write_jsonl(path, rows) -> str:
    data = "".join(json.dumps(row) + "\n" for row in rows).encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def test_an_if_row_keeps_its_id_prompt_and_constraints():
    row = public_questions.public_row(stages.Stage.IF, IF_ROW)
    assert row == {
        "id": "if-1",
        "prompt": IF_ROW["prompt"],
        "extra": {"id": "if-1", "base_id": "b1", "instruction_ids": ["no_comma"], "kwargs": [{}]},
    }


def test_a_maths_row_keeps_its_gold_answer_and_drops_rollouts_and_sft():
    row = public_questions.public_row(stages.Stage.MATHS, MATHS_ROW)
    assert row == {"id": "m-1", "prompt": "What is 6 * 7?", "extra": {"task_id": "m-1", "answer": "42"}}


def test_a_code_row_keeps_only_its_sample_tests():
    row = public_questions.public_row(stages.Stage.CODE, CODE_ROW)
    assert row["id"] == "c-1"
    assert row["extra"]["tests"] == [{"input": "1 2", "output": "3", "sample": True}]
    assert "10" not in json.dumps(row)


def test_a_row_without_a_question_id_is_left_out():
    assert public_questions.public_row(stages.Stage.MATHS, {"prompt": "x", "extra": "{}"}) is None


def test_the_projected_file_is_one_json_object_with_every_public_row(tmp_path):
    sha = _write_jsonl(tmp_path / "train.jsonl", [MATHS_ROW, {"prompt": "no id", "extra": "{}"}, MATHS_ROW | {"extra": '{"task_id": "m-2"}'}])
    out = tmp_path / "out.json"
    n = public_questions.project_file(stages.Stage.MATHS, "2027-01-01", str(tmp_path / "train.jsonl"), sha, str(out))
    body = json.loads(out.read_text())
    assert n == 2
    assert body["stage"] == "maths" and body["version"] == "2027-01-01" and body["id_field"] == "extra.task_id"
    assert body["n_questions"] == 2
    assert [q["id"] for q in body["questions"]] == ["m-1", "m-2"]
    assert "rollouts" not in out.read_text()


def test_an_empty_train_file_projects_to_an_empty_list(tmp_path):
    sha = _write_jsonl(tmp_path / "train.jsonl", [])
    out = tmp_path / "out.json"
    public_questions.project_file(stages.Stage.IF, "v", str(tmp_path / "train.jsonl"), sha, str(out))
    assert json.loads(out.read_text())["questions"] == []


def test_a_train_file_that_is_not_the_pinned_one_is_refused(tmp_path):
    _write_jsonl(tmp_path / "train.jsonl", [IF_ROW])
    out = tmp_path / "out.json"
    with pytest.raises(DataFetchError):
        public_questions.project_file(stages.Stage.IF, "v", str(tmp_path / "train.jsonl"), "0" * 64, str(out))
    assert not out.exists()


@pytest.mark.asyncio
async def test_the_set_is_built_once_from_the_train_file_only(tmp_path, monkeypatch):
    source = tmp_path / "source.jsonl"
    sha = _write_jsonl(source, [IF_ROW])
    monkeypatch.setenv(public_questions.CACHE_DIR_ENV, str(tmp_path / "cache"))
    monkeypatch.setattr(public_questions, "_files", {})
    from validator.side_tournament import stage_data

    dataset = stages.stage_dataset(stages.Stage.IF)
    files = SimpleNamespace(dataset=dataset, train_sha256=sha, test_sha256="t" * 64)
    monkeypatch.setattr(stage_data, "stage_files", AsyncMock(return_value=files))
    downloads = []

    async def download(bucket, key, path):
        downloads.append(key)
        with open(path, "wb") as f:
            f.write(source.read_bytes())

    monkeypatch.setattr(public_questions.async_minio_client, "download_file", download)
    first = await public_questions.question_set_file("if")
    second = await public_questions.question_set_file(stages.Stage.IF)
    assert first == second
    assert downloads == [dataset.prefix + dataset.train_file]
    assert json.loads(open(first.path).read())["questions"][0]["id"] == "if-1"
    assert first.etag.startswith('"if-2027-01-01-')


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("FRONTEND_API_KEY", KEY)
    path = tmp_path / "if.json"
    path.write_text('{"stage": "if", "questions": [], "n_questions": 0}')
    found = public_questions.QuestionSetFile(stage=stages.Stage.IF, version="v", path=str(path), etag='"if-v-abc-p1"')
    monkeypatch.setattr(cascade_endpoint.public_questions, "question_set_file", AsyncMock(return_value=found))
    app = FastAPI()
    app.include_router(cascade_endpoint.factory_router())
    return TestClient(app)


AUTH = {"Authorization": f"Bearer {KEY}"}


def test_the_endpoint_serves_the_file_with_cache_headers(client):
    response = client.get("/v1/cascade/questions?stage=if", headers=AUTH)
    assert response.status_code == 200
    assert response.json()["stage"] == "if"
    assert response.headers["etag"] == '"if-v-abc-p1"'
    assert "max-age" in response.headers["cache-control"]


def test_a_current_copy_gets_a_304(client):
    response = client.get("/v1/cascade/questions?stage=if", headers=AUTH | {"If-None-Match": '"if-v-abc-p1"'})
    assert response.status_code == 304


def test_an_unknown_stage_or_a_missing_key_is_refused(client):
    assert client.get("/v1/cascade/questions?stage=r3", headers=AUTH).status_code == 422
    assert client.get("/v1/cascade/questions?stage=if").status_code in (401, 403)


@pytest.mark.parametrize(
    "error,status", [(stages.StageDatasetNotConfigured("no set"), 404), (DataFetchError("bucket down secret-url"), 503)]
)
def test_a_set_that_cannot_be_read_is_an_error_without_detail(client, monkeypatch, error, status):
    monkeypatch.setattr(cascade_endpoint.public_questions, "question_set_file", AsyncMock(side_effect=error))
    response = client.get("/v1/cascade/questions?stage=maths", headers=AUTH)
    assert response.status_code == status
    assert "secret-url" not in response.text
