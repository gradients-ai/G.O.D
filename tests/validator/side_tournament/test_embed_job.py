import json

import pytest

import validator.db.sql.side_tournament as side_sql
from validator.side_tournament import driver
from validator.side_tournament import embed_job


ROWS = [{"id": "a", "completion": "x"}, {"id": "b", "completion": "y"}]
POOL = [{"id": "q1", "question": "what?"}]
DB = object()


class FakeLedger:
    def __init__(self, row=None, capacity=True):
        self.row = row
        self.capacity = capacity
        self.calls = []

    def install(self, monkeypatch):
        async def get(*a):
            return self.row

        async def reserve(*a):
            self.calls.append(("reserve", a[:5]))
            return self.capacity

        async def hold(*a):
            self.calls.append(("hold", a[:5]))

        async def set_dep(*a):
            self.calls.append(("deployment", a[4]))

        async def release(*a, result=None):
            self.calls.append(("release", result))

        monkeypatch.setattr(side_sql, "get_side_eval_shard", get)
        monkeypatch.setattr(side_sql, "reserve_side_eval_shard", reserve)
        monkeypatch.setattr(side_sql, "hold_side_eval_shard", hold)
        monkeypatch.setattr(side_sql, "set_side_eval_shard_deployment", set_dep)
        monkeypatch.setattr(side_sql, "release_side_eval_shard", release)


async def fake_upload(name, data):
    return f"https://s3/{name}"


def good_result(flagged=("b",), scanned=2):
    return {"miners": {"hk": {"rows_scanned": scanned, "flagged_ids": list(flagged)}}}


def make_launch(result=None, error=None):
    seen = []

    async def launch(job_json, label, deployment_id, persister):
        seen.append((json.loads(job_json), label, deployment_id))
        await persister(label, "dep-1")
        if error:
            raise error
        return result

    launch.seen = seen
    return launch


async def run(launch, **kw):
    return await embed_job.run_embedding_scan("t1", "hk", ROWS, POOL, DB, launch=launch, upload=fake_upload, model="m", **kw)


@pytest.mark.asyncio
async def test_happy_path_reserves_launches_and_releases_with_result(monkeypatch):
    ledger = FakeLedger()
    ledger.install(monkeypatch)
    launch = make_launch(good_result())
    assert await run(launch) == ["b"]
    job, _, deployment = launch.seen[0]
    assert deployment is None and set(job) == {"pool_url", "answers", "threshold", "model"} and set(job["answers"]) == {"hk"}
    assert ledger.calls[0] == ("reserve", ("t1", 0, "hk", 0, 1))
    assert ("deployment", "dep-1") in ledger.calls
    assert ledger.calls[-1] == ("release", good_result())


@pytest.mark.asyncio
async def test_no_rows_needs_no_pod(monkeypatch):
    FakeLedger().install(monkeypatch)
    launch = make_launch(good_result())
    assert await embed_job.run_embedding_scan("t1", "hk", [], POOL, DB, launch=launch, upload=fake_upload, model="m") == []
    assert launch.seen == []


@pytest.mark.asyncio
async def test_no_capacity_fails_closed_without_launching(monkeypatch):
    ledger = FakeLedger(capacity=False)
    ledger.install(monkeypatch)
    launch = make_launch(good_result())
    with pytest.raises(embed_job.EmbedJobError):
        await run(launch)
    assert launch.seen == [] and not any(c[0] == "release" for c in ledger.calls)


@pytest.mark.asyncio
async def test_pod_error_releases_without_result_and_fails_closed(monkeypatch):
    ledger = FakeLedger()
    ledger.install(monkeypatch)
    with pytest.raises(embed_job.EmbedJobError):
        await run(make_launch(error=RuntimeError("pod died")))
    assert ledger.calls[-1] == ("release", None)


@pytest.mark.parametrize(
    "result",
    [
        None,
        {},
        {"miners": {}},
        {"miners": {"hk": {"error": "answers unreadable"}}},
        good_result(scanned=1),
        good_result(flagged=("zzz",)),
    ],
)
@pytest.mark.asyncio
async def test_unusable_result_fails_closed(monkeypatch, result):
    ledger = FakeLedger()
    ledger.install(monkeypatch)
    with pytest.raises(embed_job.EmbedJobError):
        await run(make_launch(result=result))
    assert ledger.calls[-1] == ("release", None)


@pytest.mark.asyncio
async def test_finished_row_of_same_input_is_reused(monkeypatch):
    set_hash = embed_job._digest("m", embed_job.EMBED_THRESHOLD, POOL, ROWS)
    ledger = FakeLedger(row={"revision": "m", "set_hash": set_hash, "status": "done", "result": json.dumps(good_result(("a",)))})
    ledger.install(monkeypatch)
    launch = make_launch(good_result())
    assert await run(launch) == ["a"]
    assert launch.seen == [] and ledger.calls == []


@pytest.mark.asyncio
async def test_running_row_reattaches_to_its_deployment(monkeypatch):
    set_hash = embed_job._digest("m", embed_job.EMBED_THRESHOLD, POOL, ROWS)
    ledger = FakeLedger(row={"revision": "m", "set_hash": set_hash, "status": "running", "deployment_id": "dep-9"})
    ledger.install(monkeypatch)
    launch = make_launch(good_result(()))
    assert await run(launch) == []
    assert launch.seen[0][2] == "dep-9"
    assert ledger.calls[0][0] == "hold" and not any(c[0] == "reserve" for c in ledger.calls)


@pytest.mark.asyncio
async def test_row_of_other_input_starts_afresh(monkeypatch):
    ledger = FakeLedger(row={"revision": "m", "set_hash": "old", "status": "running", "deployment_id": "dep-9"})
    ledger.install(monkeypatch)
    launch = make_launch(good_result())
    await run(launch)
    assert launch.seen[0][2] is None and ledger.calls[0][0] == "reserve"


@pytest.mark.asyncio
async def test_driver_default_maps_failures_to_unavailable(monkeypatch):
    async def boom(*a, **k):
        raise embed_job.EmbedJobError("no eval GPU capacity now")

    monkeypatch.setattr(embed_job, "run_embedding_scan", boom)
    with pytest.raises(driver.EmbeddingScanUnavailable):
        await driver.run_embedding_scan_job("t1", "hk", ROWS, POOL, DB)
    with pytest.raises(driver.EmbeddingScanUnavailable):
        await driver.run_embedding_scan_job("t1", "hk", ROWS, POOL)  # no database: closed too


@pytest.mark.asyncio
async def test_driver_default_returns_flagged_ids_on_the_stage_ledger_row(monkeypatch):
    seen = []

    async def ok(tid, hotkey, rows, pool_questions, db, stage=None):
        seen.append(stage)
        return ["a"]

    monkeypatch.setattr(embed_job, "run_embedding_scan", ok)
    assert await driver.run_embedding_scan_job("t1", "hk", ROWS, POOL, DB) == ["a"]
    assert await driver.run_embedding_scan_job("t1", "hk", ROWS, POOL, DB, stage="code") == ["a"]
    assert seen == [None, "code"]  # the stage reaches the job: its own shard (SCAN_SHARDS) and threshold


@pytest.mark.asyncio
async def test_launch_runs_scan_embed_on_grpo_image(monkeypatch):
    from core.constants import docker as docker_cst
    from validator.evaluation import docker_evaluation as de

    captured = {}

    async def fake_remote(**kw):
        captured.update(kw)
        return {kw["repos"][0]: {"miners": {}}}

    monkeypatch.setattr(de, "run_remote_eval_repos", fake_remote)
    out = await de.run_embedding_scan_basilica('{"u": 1}', "lbl")
    assert out == {"miners": {}}
    assert captured["image"] == docker_cst.GRPO_EVALUATOR_DOCKER_IMAGE
    assert captured["build_env_for_repo"]("lbl")[docker_cst.SIDE_EMBED_SCAN_JOB_ENV] == '{"u": 1}'
    assert captured["gpu_count"] == 1 and captured["task_id"] is None

    async def none(**kw):
        return {}

    monkeypatch.setattr(de, "run_remote_eval_repos", none)
    with pytest.raises(RuntimeError):
        await de.run_embedding_scan_basilica("{}", "lbl")


def test_scan_miners_flags_over_threshold_and_reports_unreadable():
    import numpy as np

    from ops.tools.side_tournament import scan_embed

    class Emb:
        def embed(self, texts):
            return np.array([[1.0, 0.0] if "hit" in t else [0.0, 1.0] for t in texts])

    class Unit(Emb):
        pass

    pool = [{"id": "q1", "question": "hit"}]
    answers = {"a": [{"id": "r1", "completion": "hit"}, {"id": "r2", "completion": "other"}], "b": "answers unreadable"}
    out = scan_embed.scan_miners(pool, answers, Unit(), 0.85, "m")
    assert out["miners"]["a"]["flagged_ids"] == ["r1"] and out["miners"]["a"]["rows_scanned"] == 2
    assert out["miners"]["b"] == {"error": "answers unreadable"}


# --- Per stage (cascade): one ledger row per (entrant, stage) ------------------------------------------------------


def test_the_scan_ledger_key_is_per_stage():
    keys = {stage: embed_job.scan_ledger_key("t1", "hk", stage) for stage in ("if", "maths", "code")}
    assert len(set(keys.values())) == 3
    assert all(key[:3] == ("t1", embed_job.SCAN_ROUND_NUMBER, "hk") for key in keys.values())
    # the single-stage scan keeps its row (round 0, shard 0), which is the maths stage's
    assert embed_job.scan_ledger_key("t1", "hk") == ("t1", 0, "hk", 0) == keys["maths"]
    assert {stage: key[3] for stage, key in keys.items()} == {"maths": 0, "if": 1, "code": 2}


class KeyedLedger:
    """side_eval_shards as a dict by key: what one stage stores another must not see."""

    def __init__(self):
        self.rows = {}
        self.reserved = []

    def install(self, monkeypatch):
        async def get(tid, round_number, hotkey, shard, db):
            return self.rows.get((tid, round_number, hotkey, shard))

        async def reserve(tid, round_number, hotkey, shard, gpus, model, set_hash, _dep, db):
            key = (tid, round_number, hotkey, shard)
            if key in self.rows and self.rows[key]["status"] == "running":
                return False
            self.reserved.append(key)
            self.rows[key] = {"revision": model, "set_hash": set_hash, "status": "running"}
            return True

        async def set_dep(*a):
            self.rows[a[:4]]["deployment_id"] = a[4]

        async def release(tid, round_number, hotkey, shard, db, result=None):
            row = self.rows[(tid, round_number, hotkey, shard)]
            row.update(status="done" if result is not None else "failed", result=json.dumps(result) if result else None)

        monkeypatch.setattr(side_sql, "get_side_eval_shard", get)
        monkeypatch.setattr(side_sql, "reserve_side_eval_shard", reserve)
        monkeypatch.setattr(side_sql, "set_side_eval_shard_deployment", set_dep)
        monkeypatch.setattr(side_sql, "release_side_eval_shard", release)


@pytest.mark.asyncio
async def test_two_stages_of_one_miner_do_not_share_a_scan_row(monkeypatch):
    ledger = KeyedLedger()
    ledger.install(monkeypatch)
    maths_launch = make_launch(good_result(("a",)))
    if_launch = make_launch(good_result(("b",)))
    if_pool = [{"id": "i1", "question": "write a poem"}]

    assert await run(maths_launch, stage="maths") == ["a"]
    # the IF scan of the same miner runs its own pod and keeps its own result
    assert await embed_job.run_embedding_scan(
        "t1", "hk", ROWS, if_pool, DB, launch=if_launch, upload=fake_upload, model="m", stage="if"
    ) == ["b"]
    assert len(if_launch.seen) == 1 and if_launch.seen[0][1].endswith("-if")
    assert [key[3] for key in ledger.reserved] == [0, 1]
    # and the maths result is still there, reused without a pod
    again = make_launch(good_result())
    assert await run(again, stage="maths") == ["a"] and again.seen == []


@pytest.mark.asyncio
async def test_the_stage_threshold_is_sent(monkeypatch):
    import dataclasses

    from validator.side_tournament import scan

    FakeLedger().install(monkeypatch)
    launch = make_launch(good_result())
    code = scan.stages.Stage.CODE
    monkeypatch.setitem(scan.STAGE_SCAN, code, dataclasses.replace(scan.STAGE_SCAN[code], embed_threshold=0.9))
    await run(launch, stage="code")
    assert launch.seen[0][0]["threshold"] == 0.9
