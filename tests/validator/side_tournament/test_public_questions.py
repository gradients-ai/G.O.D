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
    sha = _write_jsonl(
        tmp_path / "train.jsonl", [MATHS_ROW, {"prompt": "no id", "extra": "{}"}, MATHS_ROW | {"extra": '{"task_id": "m-2"}'}]
    )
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


def _if_row(qid: str) -> dict:
    return {"prompt": f"Question {qid}", "extra": json.dumps({"id": qid, "instruction_ids": [], "kwargs": []})}


def _mock_bucket(monkeypatch, tmp_path, stage, files_by_name: dict[str, bytes]):
    """The stage's frozen set in a fake bucket: stage_files answers the pinned hashes, download_file the file bodies."""
    from validator.side_tournament import stage_data

    monkeypatch.setenv(public_questions.CACHE_DIR_ENV, str(tmp_path / "cache"))
    monkeypatch.setattr(public_questions, "_files", {})
    dataset = stages.stage_dataset(stage)
    sha = {name: hashlib.sha256(body).hexdigest() for name, body in files_by_name.items()}
    files = SimpleNamespace(dataset=dataset, train_sha256=sha[dataset.train_file], test_sha256=sha[dataset.test_file])
    monkeypatch.setattr(stage_data, "stage_files", AsyncMock(return_value=files))
    downloads = []

    async def download(bucket, key, path):
        downloads.append(key)
        with open(path, "wb") as f:
            f.write(files_by_name[key.removeprefix(dataset.prefix)])

    monkeypatch.setattr(public_questions.async_minio_client, "download_file", download)
    return dataset, downloads


def _jsonl(rows) -> bytes:
    return "".join(json.dumps(row) + "\n" for row in rows).encode()


@pytest.mark.asyncio
async def test_the_set_is_built_once_from_the_train_file_without_test_rows(tmp_path, monkeypatch):
    dataset, downloads = _mock_bucket(
        monkeypatch, tmp_path, stages.Stage.IF, {"train.jsonl": _jsonl([IF_ROW]), "test.jsonl": _jsonl([_if_row("t-1")])}
    )
    first = await public_questions.question_set_file("if")
    second = await public_questions.question_set_file(stages.Stage.IF)
    assert first == second
    assert downloads == [dataset.prefix + dataset.train_file, dataset.prefix + dataset.test_file]
    body = json.loads(open(first.path).read())
    assert [q["id"] for q in body["questions"]] == ["if-1"]
    assert "t-1" not in open(first.path).read()
    assert first.etag.startswith('"if-2027-01-01-')


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", [stages.Stage.IF, stages.Stage.MATHS])
async def test_no_held_out_id_can_appear_even_when_the_train_file_repeats_it(tmp_path, monkeypatch, stage):
    """The held-out questions (the test file, the set the pool's test and gate splits are held out in) are never served,
    not even when a train row carries a held-out id."""
    key = stages.question_id_key(stage)
    train_ids = [f"q-{i}" for i in range(20)]
    heldout = [f"h-{i}" for i in range(10)] + ["q-3", "q-7"]  # two ids in both files

    def row(qid):
        return {"prompt": f"Question {qid}", "extra": json.dumps({key: qid, "answer": "1"})}

    _mock_bucket(
        monkeypatch,
        tmp_path,
        stage,
        {"train.jsonl": _jsonl([row(q) for q in train_ids + ["h-2"]]), "test.jsonl": _jsonl([row(q) for q in heldout])},
    )
    found = await public_questions.question_set_file(stage)
    served = [q["id"] for q in json.loads(open(found.path).read())["questions"]]
    assert not set(served) & set(heldout)
    assert set(served) == set(train_ids) - set(heldout)


@pytest.mark.asyncio
async def test_a_test_file_that_is_not_the_pinned_one_is_refused(tmp_path, monkeypatch):
    from validator.side_tournament import stage_data

    _mock_bucket(monkeypatch, tmp_path, stages.Stage.IF, {"train.jsonl": _jsonl([IF_ROW]), "test.jsonl": b"x"})
    files = await stage_data.stage_files(stages.Stage.IF)
    stage_data.stage_files.return_value = SimpleNamespace(
        dataset=files.dataset, train_sha256=files.train_sha256, test_sha256="0" * 64
    )
    with pytest.raises(DataFetchError):
        await public_questions.question_set_file(stages.Stage.IF)
    assert not list((tmp_path / "cache").glob("*.json"))


@pytest.mark.asyncio
async def test_code_serves_its_one_questions_file_once_with_sample_tests_only(tmp_path, monkeypatch):
    dataset, downloads = _mock_bucket(monkeypatch, tmp_path, stages.Stage.CODE, {"questions.jsonl": _jsonl([CODE_ROW])})
    found = await public_questions.question_set_file(stages.Stage.CODE)
    assert downloads == [dataset.prefix + "questions.jsonl"]
    text = open(found.path).read()
    assert [q["id"] for q in json.loads(text)["questions"]] == ["c-1"]
    assert '"10"' not in text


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


# --- GET /v1/cascade/pool-seeds: the draw inputs, only once the tournament is completed -------------------------------------

SEEDS = [
    dict(stage="if", seed="s" * 64, build_id=None, source_ref="side-if:v1", pool_excluded_sha256="e" * 64,
         candidates_sha256="c" * 64, split_sizes={"r1": 500, "spare": 1500, "gate_r2": 300, "gate_final": 300}),
]  # fmt: skip


@pytest.fixture
def seeds_client(monkeypatch):
    from core.models.tournament_models import TournamentType
    from validator.tournament.models import TournamentStatus

    monkeypatch.setenv("FRONTEND_API_KEY", KEY)
    state = SimpleNamespace(status=TournamentStatus.ACTIVE, type=TournamentType.CASCADE, reads=[])

    async def get_tournament(tid, db):
        if tid != "t-1":
            return None
        return SimpleNamespace(tournament_id=tid, tournament_type=state.type, status=state.status)

    async def get_seeds(tid, db):
        state.reads.append(tid)
        return SEEDS

    monkeypatch.setattr(cascade_endpoint.tournament_sql, "get_tournament", get_tournament)
    monkeypatch.setattr(cascade_endpoint.side_sql, "get_side_pool_seeds", get_seeds)
    app = FastAPI()
    app.state.config = SimpleNamespace(psql_db=SimpleNamespace(connect=AsyncMock()))
    app.include_router(cascade_endpoint.factory_router())
    return TestClient(app), state


def test_the_pool_seeds_are_hidden_until_the_tournament_is_completed_then_shown(seeds_client):
    from validator.tournament.models import TournamentStatus

    client, state = seeds_client
    for status in (TournamentStatus.PENDING, TournamentStatus.ACTIVE, TournamentStatus.CANCELLED):
        state.status = status
        response = client.get("/v1/cascade/pool-seeds?tournament_id=t-1", headers=AUTH)
        assert response.status_code == 404 and "s" * 64 not in response.text and "c" * 64 not in response.text
    assert state.reads == []  # not even read before completion
    state.status = TournamentStatus.COMPLETED
    response = client.get("/v1/cascade/pool-seeds?tournament_id=t-1", headers=AUTH)
    assert response.status_code == 200
    assert response.json() == {"tournament_id": "t-1", "stages": SEEDS}


def test_the_pool_seeds_of_an_unknown_or_other_tournament_are_a_404(seeds_client):
    from core.models.tournament_models import TournamentType
    from validator.tournament.models import TournamentStatus

    client, state = seeds_client
    state.status = TournamentStatus.COMPLETED
    assert client.get("/v1/cascade/pool-seeds?tournament_id=nope", headers=AUTH).status_code == 404
    state.type = TournamentType.TEXT
    assert client.get("/v1/cascade/pool-seeds?tournament_id=t-1", headers=AUTH).status_code == 404
    assert client.get("/v1/cascade/pool-seeds?tournament_id=t-1").status_code in (401, 403)


# --- stage_file and GET /v1/cascade/stage-files: a completed tournament's whole stage files --------------------------------


def _mock_stage_files(monkeypatch, tmp_path, stage, files_by_name: dict[str, bytes]):
    """_mock_bucket with every file of the set pinned: the manifest and the pool audit by their own sha256."""
    import dataclasses

    dataset, downloads = _mock_bucket(monkeypatch, tmp_path, stage, files_by_name)
    monkeypatch.setattr(public_questions, "_stage_files", {})
    sha = {name: hashlib.sha256(body).hexdigest() for name, body in files_by_name.items()}
    pinned = dataclasses.replace(
        dataset,
        manifest_sha256=sha.get(stages.DATASET_MANIFEST_NAME, dataset.manifest_sha256),
        pool_audit_sha256=sha.get(dataset.pool_audit_file or "", dataset.pool_audit_sha256),
    )
    monkeypatch.setattr(public_questions.stages, "stage_dataset", lambda s: pinned)
    return pinned, downloads


@pytest.mark.asyncio
async def test_each_stage_file_is_served_whole_checked_and_downloaded_once(tmp_path, monkeypatch):
    train, test = _jsonl([IF_ROW]), _jsonl([_if_row("t-1")])
    bodies = {stages.DATASET_MANIFEST_NAME: b'{"files": {}}', "train.jsonl": train, "test.jsonl": test}
    dataset, downloads = _mock_stage_files(monkeypatch, tmp_path, stages.Stage.IF, bodies)
    for kind, body in (("manifest", bodies[stages.DATASET_MANIFEST_NAME]), ("train", train), ("test", test)):
        found = await public_questions.stage_file("if", kind)
        assert open(found.path, "rb").read() == body  # whole: the test file's held-out rows are in it
        assert await public_questions.stage_file(stages.Stage.IF, kind) == found
    assert downloads == [dataset.prefix + name for name in (stages.DATASET_MANIFEST_NAME, "train.jsonl", "test.jsonl")]
    with pytest.raises(public_questions.StageFileMissing):
        await public_questions.stage_file("if", "pool_audit")  # the if stage has none
    with pytest.raises(public_questions.StageFileMissing):
        await public_questions.stage_file("if", "answers")


@pytest.mark.asyncio
async def test_a_stage_file_that_is_not_the_pinned_one_is_refused_and_not_cached(tmp_path, monkeypatch):
    from validator.side_tournament import stage_data

    _mock_stage_files(monkeypatch, tmp_path, stages.Stage.IF, {"train.jsonl": _jsonl([IF_ROW]), "test.jsonl": b"x"})
    files = await stage_data.stage_files(stages.Stage.IF)
    stage_data.stage_files.return_value = SimpleNamespace(
        dataset=files.dataset, train_sha256=files.train_sha256, test_sha256="0" * 64
    )
    with pytest.raises(DataFetchError):
        await public_questions.stage_file(stages.Stage.IF, "test")
    assert not list((tmp_path / "cache" / "stage_files").glob("*test*"))


@pytest.mark.asyncio
async def test_the_code_pool_audit_is_served_checked_against_its_pin(tmp_path, monkeypatch):
    audit = b'{"cheatable": []}'
    dataset, _ = _mock_stage_files(
        monkeypatch, tmp_path, stages.Stage.CODE, {"questions.jsonl": _jsonl([CODE_ROW]), "cheatable.json": audit}
    )
    found = await public_questions.stage_file("code", "pool_audit")
    assert open(found.path, "rb").read() == audit


STAGE_SEEDS = {
    "if": dict(SEEDS[0], source_ref=stages.stage_dataset(stages.Stage.IF).source_ref),
    "code": dict(SEEDS[0], stage="code", source_ref="side-code:an-older-version"),
}


@pytest.fixture
def files_client(monkeypatch, tmp_path):
    from core.models.tournament_models import TournamentType
    from validator.tournament.models import TournamentStatus

    monkeypatch.setenv("FRONTEND_API_KEY", KEY)
    state = SimpleNamespace(status=TournamentStatus.ACTIVE, type=TournamentType.CASCADE, reads=[])
    path = tmp_path / "train.jsonl"
    path.write_bytes(_jsonl([IF_ROW]))

    async def get_tournament(tid, db):
        return SimpleNamespace(tournament_id=tid, tournament_type=state.type, status=state.status) if tid == "t-1" else None

    async def stage_file(stage, kind):
        state.reads.append((stage.value, kind))
        if kind == "pool_audit":
            raise public_questions.StageFileMissing("no pool audit")
        return public_questions.QuestionSetFile(stage=stage, version="v", path=str(path), etag='"if-v-train-abc"')

    monkeypatch.setattr(cascade_endpoint.tournament_sql, "get_tournament", get_tournament)
    monkeypatch.setattr(cascade_endpoint.side_sql, "get_side_pool_seeds", AsyncMock(return_value=list(STAGE_SEEDS.values())))
    monkeypatch.setattr(cascade_endpoint.public_questions, "stage_file", stage_file)
    app = FastAPI()
    app.state.config = SimpleNamespace(psql_db=SimpleNamespace(connect=AsyncMock()))
    app.include_router(cascade_endpoint.factory_router())
    return TestClient(app), state


def _stage_file_url(stage="if", file="train", tournament_id="t-1") -> str:
    return f"/v1/cascade/stage-files?tournament_id={tournament_id}&stage={stage}&file={file}"


def test_the_stage_files_are_a_404_until_the_tournament_is_completed_then_served(files_client):
    from validator.tournament.models import TournamentStatus

    client, state = files_client
    for status in (TournamentStatus.PENDING, TournamentStatus.ACTIVE, TournamentStatus.CANCELLED):
        state.status = status
        assert client.get(_stage_file_url(), headers=AUTH).status_code == 404
    assert state.reads == []  # not even read before completion
    state.status = TournamentStatus.COMPLETED
    response = client.get(_stage_file_url(), headers=AUTH)
    assert response.status_code == 200 and response.content == _jsonl([IF_ROW])
    assert response.headers["etag"] == '"if-v-train-abc"'
    assert client.get(_stage_file_url(), headers=AUTH | {"If-None-Match": '"if-v-train-abc"'}).status_code == 304


def test_only_the_pinned_version_of_a_stage_the_tournament_drew_is_served(files_client):
    from validator.tournament.models import TournamentStatus

    client, state = files_client
    state.status = TournamentStatus.COMPLETED
    assert client.get(_stage_file_url(stage="code"), headers=AUTH).status_code == 404  # drew another version
    assert client.get(_stage_file_url(stage="maths"), headers=AUTH).status_code == 404  # drew no maths pool
    assert client.get(_stage_file_url(file="pool_audit"), headers=AUTH).status_code == 404  # the stage has none
    assert state.reads == [("if", "pool_audit")]


def test_no_other_file_and_no_other_tournament_is_served(files_client):
    from core.models.tournament_models import TournamentType
    from validator.tournament.models import TournamentStatus

    client, state = files_client
    state.status = TournamentStatus.COMPLETED
    for file in ("answers", "cleaned", "../answers"):
        assert client.get(_stage_file_url(file=file), headers=AUTH).status_code == 422
    assert client.get(_stage_file_url(tournament_id="nope"), headers=AUTH).status_code == 404
    assert client.get(_stage_file_url()).status_code in (401, 403)
    state.type = TournamentType.TEXT
    assert client.get(_stage_file_url(), headers=AUTH).status_code == 404
    assert state.reads == []


def test_the_stage_files_read_only_the_sets_own_keys():
    """Miners' answers live under other keys: stage_file reads the stage set's prefix and names, nothing else."""
    import inspect

    source = inspect.getsource(public_questions.stage_file)
    assert "answers" not in source.replace("Miners' answers", "")
    assert set(public_questions.STAGE_FILE_KINDS) == {"manifest", "train", "test", "pool_audit"}
