import hashlib
import json
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from validator.side_tournament import reveal


DEADLINE = datetime(2026, 12, 30, tzinfo=timezone.utc)
ROWS = [{"id": "q1", "completion": "a"}, {"id": "q2", "completion": "b"}]
RAW = json.dumps(ROWS).encode()
SHA = hashlib.sha256(RAW).hexdigest()


@pytest.fixture
def env(monkeypatch):
    m = SimpleNamespace(
        upload=AsyncMock(return_value=True),
        revealed=AsyncMock(),
        rejected=AsyncMock(),
        download=AsyncMock(return_value=RAW),
        submissions=[],
    )
    monkeypatch.setattr(reveal.async_minio_client, "upload_file", m.upload, raising=False)
    monkeypatch.setattr(reveal.side_sql, "mark_side_submission_revealed", m.revealed)
    monkeypatch.setattr(reveal.side_sql, "mark_side_submission_rejected", m.rejected)
    monkeypatch.setattr(reveal.side_sql, "get_side_submissions", AsyncMock(side_effect=lambda *a: m.submissions))
    monkeypatch.setattr(reveal, "download_answers", m.download)
    return m


def _sub(sha=SHA, **kw):
    return {"hotkey": "hk1", "answers_sha256": sha, "answers_url": "https://f.example/a.json", **kw}


@pytest.mark.asyncio
async def test_reveal_ok_uploads_raw_bytes(env):
    assert await reveal.reveal_submission("t1", _sub(), None) == "revealed"
    bucket, key, path = env.upload.await_args.args
    assert key == "side/t1/hk1/raw.json"
    env.revealed.assert_awaited_once_with("t1", "hk1", "side/t1/hk1/raw.json", 2, 0, 0, 0, None)
    env.rejected.assert_not_awaited()


@pytest.mark.asyncio
async def test_hash_mismatch_rejected(env):
    assert await reveal.reveal_submission("t1", _sub(sha="0" * 64), None) == "rejected"
    env.upload.assert_not_awaited()
    env.revealed.assert_not_awaited()
    assert "does not match" in env.rejected.await_args.args[2]


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", [b"not json", b'{"a": 1}', b'[{"id": 1}]'])
async def test_bad_schema_rejected(env, payload):
    env.download.return_value = payload
    assert await reveal.reveal_submission("t1", _sub(sha=hashlib.sha256(payload).hexdigest()), None) == "rejected"
    env.revealed.assert_not_awaited()


@pytest.mark.asyncio
async def test_oversize_from_download_rejected(env):
    env.download.side_effect = reveal.RevealRejected("over the cap")
    assert await reveal.reveal_submission("t1", _sub(), None) == "rejected"


@pytest.mark.asyncio
async def test_transient_failures_record_nothing(env):
    env.download.side_effect = reveal.RevealRetry("timeout")
    assert await reveal.reveal_submission("t1", _sub(), None) == "retry"
    env.download.side_effect = None
    env.upload.return_value = False
    assert await reveal.reveal_submission("t1", _sub(), None) == "retry"
    env.revealed.assert_not_awaited()
    env.rejected.assert_not_awaited()


@pytest.mark.asyncio
async def test_reveal_all_waits_for_deadline_and_skips_done(env):
    env.submissions = [_sub(), {**_sub(), "hotkey": "hk2", "revealed_at": "x"}, {**_sub(), "hotkey": "hk3", "rejected_at": "x"}]
    assert await reveal.reveal_side_tournament("t1", None, DEADLINE, now=DEADLINE - timedelta(seconds=1)) == {}
    assert await reveal.reveal_side_tournament("t1", None, DEADLINE, now=DEADLINE) == {"hk1": "revealed"}


def _patch_http(monkeypatch, handler):
    real = httpx.AsyncClient
    monkeypatch.setattr(reveal.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setattr(reveal, "check_url_is_public", AsyncMock())


@pytest.mark.asyncio
async def test_download_streams_and_caps(monkeypatch):
    _patch_http(monkeypatch, lambda request: httpx.Response(200, content=b"x" * 100))
    assert await reveal.download_answers("https://f.example/a", max_bytes=100) == b"x" * 100
    with pytest.raises(reveal.RevealRejected):
        await reveal.download_answers("https://f.example/a", max_bytes=99)


@pytest.mark.asyncio
async def test_download_http_error_is_retry(monkeypatch):
    _patch_http(monkeypatch, lambda request: httpx.Response(404))
    with pytest.raises(reveal.RevealRetry):
        await reveal.download_answers("https://f.example/a")


@pytest.mark.asyncio
async def test_private_and_non_https_urls_refused():
    with pytest.raises(reveal.RevealRejected):
        await reveal.check_url_is_public("http://f.example/a")
    with pytest.raises(reveal.RevealRejected):
        await reveal.check_url_is_public("https://127.0.0.1/a")
    with pytest.raises(reveal.RevealRejected):
        await reveal.check_url_is_public("https://10.0.0.5/a")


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
    assert env.upload.await_args.args[1] == "side/t1/hk1/cleaned.json"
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
async def test_a_stage_file_is_revealed_or_rejected_on_its_own_row(env, monkeypatch):
    revealed, rejected = AsyncMock(return_value=True), AsyncMock(return_value=True)
    monkeypatch.setattr(reveal.side_sql, "mark_side_answers_revealed", revealed)
    monkeypatch.setattr(reveal.side_sql, "mark_side_answers_rejected", rejected)
    row = {"hotkey": "hk1", "stage": "maths", "answers_sha256": SHA, "answers_url": "https://f.example/m.json"}
    assert await reveal.reveal_stage_answers("t1", row, None) == "revealed"
    assert env.upload.await_args.args[1] == "side/t1/maths/hk1/raw.json"
    revealed.assert_awaited_once_with("t1", "hk1", "maths", "side/t1/maths/hk1/raw.json", 2, None)
    assert await reveal.reveal_stage_answers("t1", {**row, "answers_sha256": "0" * 64}, None) == "rejected"
    assert rejected.await_args.args[:3] == ("t1", "hk1", "maths")
    env.rejected.assert_not_awaited()  # the entry itself is never rejected for one stage's file


@pytest.mark.asyncio
async def test_a_cleaned_stage_file_sets_no_task(env, monkeypatch):
    rounds_lookup = AsyncMock()
    monkeypatch.setattr(reveal.tournament_sql, "get_tournament_rounds", rounds_lookup)
    key = await reveal.upload_stage_answers("t1", "hk1", "if", ROWS)
    assert key == "side/t1/if/hk1/cleaned.json" and env.upload.await_args.args[1] == key
    rounds_lookup.assert_not_awaited()  # the driver sets the url on the stage's round task only
