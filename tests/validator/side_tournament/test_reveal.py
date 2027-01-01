import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from validator.side_tournament import reveal

from .repo_fixtures import commit_all
from .repo_fixtures import write_answers


ROWS = [{"id": "q1", "completion": "a"}, {"id": "q2", "completion": "b"}]
LFS_POINTER = "version https://git-lfs.github.com/spec/v1\noid sha256:" + "a" * 64 + "\nsize 9\n"


@pytest.fixture
def env(monkeypatch, tmp_path):
    """A miner repo on disk; the fetch checks out its commit (the real one fetches from GitHub)."""
    m = SimpleNamespace(
        repo=tmp_path / "miner",
        uploaded={},
        upload_ok=True,
        fetch_error=None,
        recorded=AsyncMock(),
        rejected=AsyncMock(),
    )
    m.repo.mkdir()
    (m.repo / "train.py").write_text("print('train')\n")

    def fake_fetch(repo, commit, token, dest):
        if m.fetch_error:
            raise reveal.repo_answers.RepoFetchError(m.fetch_error)
        subprocess.run(["git", "clone", "-q", str(m.repo), dest], check=True, capture_output=True)
        subprocess.run(["git", "checkout", "-q", commit], cwd=dest, check=True, capture_output=True)
        shutil.rmtree(Path(dest) / ".git")

    async def upload(bucket, key, path):
        m.uploaded[key] = Path(path).read_bytes()
        return m.upload_ok

    monkeypatch.setattr(reveal.repo_answers, "fetch_repo_at_commit", fake_fetch)
    monkeypatch.setattr(reveal.async_minio_client, "upload_file", upload, raising=False)
    monkeypatch.setattr(reveal.side_sql, "record_side_repo_answers", m.recorded)
    monkeypatch.setattr(reveal.side_sql, "mark_side_submission_rejected", m.rejected)
    return m


def _sub(commit):
    return {"hotkey": "hk1", "repo": "https://github.com/o/r", "commit_hash": commit}


@pytest.mark.asyncio
async def test_reads_each_stage_from_the_repo_at_the_commit_and_stores_the_rows(env):
    write_answers(env.repo, "if", "part-1.json", ROWS[:1])
    write_answers(env.repo, "if", "part-2.json", ROWS[1:])
    write_answers(env.repo, "code", "a.json", ROWS)
    commit = commit_all(env.repo)
    write_answers(env.repo, "maths", "late.json", ROWS)
    commit_all(env.repo)  # after the entered commit: not read
    assert await reveal.reveal_entry_answers("t1", _sub(commit), None, None) == "revealed"
    assert json.loads(env.uploaded["side/t1/if/hk1/raw.json"]) == ROWS
    assert json.loads(env.uploaded["side/t1/code/hk1/raw.json"]) == ROWS
    assert set(env.uploaded) == {"side/t1/if/hk1/raw.json", "side/t1/code/hk1/raw.json"}
    tid, hotkey, records, _ = env.recorded.await_args.args
    assert (tid, hotkey, list(records)) == ("t1", "hk1", ["if", "code"])  # maths: no files at the commit, no answers
    assert records["if"]["rows_submitted"] == 2 and records["if"]["answers_object_key"] == "side/t1/if/hk1/raw.json"
    assert len(records["if"]["answers_sha256"]) == 64
    env.rejected.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_repo_without_answers_is_read_and_plays_without(env):
    commit = commit_all(env.repo)
    assert await reveal.reveal_entry_answers("t1", _sub(commit), None, None) == "revealed"
    assert env.recorded.await_args.args[2] == {} and env.uploaded == {}


@pytest.mark.asyncio
async def test_an_lfs_stage_is_rejected_alone(env):
    write_answers(env.repo, "if", "a.json", ROWS)
    write_answers(env.repo, "maths", "a.json", LFS_POINTER)
    commit = commit_all(env.repo)
    assert await reveal.reveal_entry_answers("t1", _sub(commit), None, None) == "revealed"
    records = env.recorded.await_args.args[2]
    assert "Git LFS pointer" in records["maths"]["rejected_reason"] and records["if"]["rows_submitted"] == 2
    assert "side/t1/maths/hk1/raw.json" not in env.uploaded


@pytest.mark.asyncio
async def test_a_stage_over_its_cap_is_rejected_alone(env, monkeypatch):
    write_answers(env.repo, "if", "a.json", ROWS)
    write_answers(env.repo, "code", "a.json", ROWS * 50)
    commit = commit_all(env.repo)
    cap = (env.repo / "answers" / "code" / "a.json").stat().st_size - 1
    real = reveal.repo_answers.list_answers
    monkeypatch.setattr(reveal.repo_answers, "list_answers", lambda root: real(root, max_stage_bytes=cap))
    assert await reveal.reveal_entry_answers("t1", _sub(commit), None, None) == "revealed"
    records = env.recorded.await_args.args[2]
    assert "over the cap" in records["code"]["rejected_reason"] and "rows_submitted" in records["if"]


@pytest.mark.asyncio
async def test_an_entry_over_the_entry_cap_is_rejected(env, monkeypatch):
    write_answers(env.repo, "if", "a.json", ROWS)
    write_answers(env.repo, "code", "a.json", ROWS)
    commit = commit_all(env.repo)
    real = reveal.repo_answers.list_answers
    monkeypatch.setattr(reveal.repo_answers, "list_answers", lambda root: real(root, max_entry_bytes=10))
    assert await reveal.reveal_entry_answers("t1", _sub(commit), None, None) == "rejected"
    assert "in total, over the cap of 10 bytes per entry" in env.rejected.await_args.args[2]
    env.recorded.assert_not_awaited()
    assert env.uploaded == {}


@pytest.mark.asyncio
async def test_a_failed_fetch_or_upload_records_nothing(env):
    write_answers(env.repo, "if", "a.json", ROWS)
    commit = commit_all(env.repo)
    env.fetch_error = "network"
    assert await reveal.reveal_entry_answers("t1", _sub(commit), None, None) == "retry"
    env.fetch_error = None
    env.upload_ok = False
    assert await reveal.reveal_entry_answers("t1", _sub(commit), None, None) == "retry"
    env.recorded.assert_not_awaited()
    env.rejected.assert_not_awaited()


@pytest.mark.asyncio
async def test_read_rows_streams_a_stored_file(monkeypatch):
    async def download(bucket, key, path):
        Path(path).write_text(json.dumps(ROWS))

    monkeypatch.setattr(reveal.async_minio_client, "download_file", download, raising=False)
    assert await reveal.read_rows("side/t1/if/hk1/cleaned.json") == ROWS


@pytest.mark.asyncio
async def test_upload_stage_answers_writes_one_json_list(env):
    assert await reveal.upload_stage_answers("t1", "hk1", "if", ROWS) == "side/t1/if/hk1/cleaned.json"
    assert json.loads(env.uploaded["side/t1/if/hk1/cleaned.json"]) == ROWS


@pytest.mark.asyncio
async def test_upload_cleaned_sets_url_on_round_tasks(env, monkeypatch):
    monkeypatch.setattr(
        reveal.tournament_sql,
        "get_tournament_rounds",
        AsyncMock(return_value=[SimpleNamespace(round_id="r1"), SimpleNamespace(round_id="r2")]),
    )
    monkeypatch.setattr(
        reveal.tournament_sql,
        "get_tournament_tasks",
        AsyncMock(side_effect=lambda rid, db: [SimpleNamespace(task_id=f"task-{rid}")]),
    )
    set_url = AsyncMock()
    monkeypatch.setattr(reveal.task_sql, "set_answers_url", set_url)
    monkeypatch.setattr(reveal.async_minio_client, "get_public_url", lambda b, k: f"https://s3/{b}/{k}", raising=False)
    assert await reveal.upload_cleaned_answers("t1", "hk1", ROWS, None) == 2
    assert "side/t1/hk1/cleaned.json" in env.uploaded
    assert {c.args[0] for c in set_url.await_args_list} == {"task-r1", "task-r2"}
    assert all(c.args[1] == "hk1" and c.args[2].endswith("/side/t1/hk1/cleaned.json") for c in set_url.await_args_list)


# --- Cascade: one answers file per stage ----------------------------------------------------------------------------------


def test_object_keys_are_per_stage_and_the_single_stage_keys_are_unchanged():
    assert reveal.raw_object_key("t1", "hk1") == "side/t1/hk1/raw.json"
    assert reveal.raw_object_key("t1", "hk1", "if") == "side/t1/if/hk1/raw.json"
    assert reveal.cleaned_object_key("t1", "hk1", "code") == "side/t1/code/hk1/cleaned.json"
    keys = {reveal.cleaned_object_key("t1", "hk1", stage) for stage in ("if", "maths", "code")}
    assert len(keys) == 3


@pytest.mark.asyncio
async def test_a_cleaned_stage_file_sets_no_task(env, monkeypatch):
    rounds_lookup = AsyncMock()
    monkeypatch.setattr(reveal.tournament_sql, "get_tournament_rounds", rounds_lookup)
    key = await reveal.upload_stage_answers("t1", "hk1", "if", ROWS)
    assert key == "side/t1/if/hk1/cleaned.json" and key in env.uploaded
    rounds_lookup.assert_not_awaited()  # the driver sets the url on the stage's round task only


BENCH_ITEM = (
    "Configure the nginx server in the container so that requests to the metrics path are proxied to the local exporter "
    "on port 9100 and every other path returns a static page reading hello terminal."
)


@pytest.mark.asyncio
async def test_the_repo_files_are_scanned_against_the_crown_benchmarks(env, monkeypatch):
    from ops.tools.benchmarks.common import BenchmarkItem

    monkeypatch.setattr(reveal.contamination, "LOADERS", {"lcb": lambda: [BenchmarkItem(id="x", prompt=BENCH_ITEM)]})
    (env.repo / "data.txt").write_text(f"warm-up prompts:\n{BENCH_ITEM}\n")
    write_answers(env.repo, "if", "a.json", [{"id": "q1", "completion": BENCH_ITEM}])  # answers/: scanned as rows later
    commit = commit_all(env.repo)
    assert await reveal.reveal_entry_answers("t1", _sub(commit), None, None) == "revealed"
    scan = env.recorded.await_args.kwargs["benchmark_scan"]
    assert [m["path"] for m in scan["matched_files"]] == ["data.txt"] and scan["files_scanned"] == 2


@pytest.mark.asyncio
async def test_a_benchmark_pool_that_cannot_load_retries_the_reveal(env, monkeypatch):
    def down():
        raise OSError("hub down")

    monkeypatch.setattr(reveal.contamination, "LOADERS", {"lcb": down})
    commit = commit_all(env.repo)
    assert await reveal.reveal_entry_answers("t1", _sub(commit), None, None) == "retry"
    env.recorded.assert_not_awaited()
