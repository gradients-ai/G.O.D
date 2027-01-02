"""The Cascade crown on Lium (validator/side_tournament/lium.py) and the public runner (ops/tools/benchmarks/cascade_runner.py).

HTTP is mocked (httpx.MockTransport), the node is a fake box, the bucket and DB are in memory.
- The price limit: a node over CASCADE_LIUM_MAX_USD_PER_HOUR is never rented; no key, limit or spend alert: the final
  parks (awaiting_benchmarks). CASCADE_LIUM_MAX_USD is a spend alert, never a stop.
- No wall-clock limit: a run is waited for until the runner exits; the node is deleted when the run finished (done or
  failed) or is dead (its process gone, the node unreachable), not when the validator is cancelled (re-attached by name).
- The runner hashes the weights before generating. Samples: 8 for maths and BeyondAIME, 4 for LCB, IFEval, MMLU-Pro and
  IFBench; maths and BeyondAIME at 65,536 new tokens, LCB at 81,920 and temperature 0.6 (CROWN_DECODING), each request
  with its own benchmark's settings, and the Runpod slice re-run with the same decoding.
- TB2 runs on its own Lium node per model (LiumTB2Runner; tb2_box.TB2BoxRunner is a fake here): no token, deleted after.
- A slice that disagrees with Runpod holds the result; a parked final resumes from a results file in the bucket.
"""

import asyncio
import hashlib
import json
import random
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from core.models.grpo_eval_models import GrpoGenerationSettings
from ops.tools.benchmarks import cascade_runner as runner
from ops.tools.benchmarks import constants as bcst
from ops.tools.benchmarks.tb2_box import BoxResult
from validator.evaluation.grpo_generation import GrpoSample
from validator.side_tournament import lium


def _settings() -> GrpoGenerationSettings:
    return GrpoGenerationSettings(
        samples_per_prompt=1,
        temperature=0.7,
        top_p=0.9,
        top_k=-1,
        max_new_tokens=16,
        enable_thinking=False,
        skip_special_tokens=True,
        seed_rule="x",
    )


def _job(files=None) -> runner.CrownJob:
    return runner.CrownJob(
        tournament_id="t1",
        original_model="org/base",
        settings=_settings(),
        models=[
            runner.JobModel(
                label="org/fin",
                repo="org/fin",
                revision="r1",
                files=files or {"config.json": runner.FileHash(sha256="0" * 64)},
                benchmarks=["maths"],
            )
        ],
        benchmarks=[runner.JobBenchmark(name="maths", seed_key="s", samples_per_item=16, question_ids=["a"], prompts=["p"])],
    )


def _executor(id_, price, tier="secure", name="4xH100", count=4):
    return {"id": id_, "machine_name": name, "gpu_count": count, "price_per_gpu": price, "tier": tier}


def _client(executors, calls, pods=None):
    running = {"id": "pod1", "status": "RUNNING", "ssh_connect_cmd": "ssh root@h -p 2200"}

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        path = request.url.path
        if path.endswith("/executors") and request.method == "GET":
            return httpx.Response(200, json=executors)
        if path.endswith("/executors/default-docker-image"):
            return httpx.Response(200, json=[{"docker_image": "pytorch/x", "docker_image_tag": "1"}])
        if path.endswith("/templates"):
            return httpx.Response(200, json=[{"id": "tpl", "docker_image": "pytorch/x", "docker_image_tag": "1"}])
        if path.endswith("/rent"):
            return httpx.Response(200, json={"id": "pod1"})
        if path.endswith("/pods") and request.method == "GET":
            return httpx.Response(200, json=[running] if pods is None else pods)
        return httpx.Response(200, json={})

    return lium.LiumClient("k", transport=httpx.MockTransport(handler))


@pytest.fixture(autouse=True)
def public_models(monkeypatch):
    """Every model is public unless a test says otherwise (ensure_models_public runs before any rental)."""
    made_public = []
    monkeypatch.setattr(lium, "IS_PUBLIC", lambda repo, revision: True)
    monkeypatch.setattr(lium, "MAKE_PUBLIC", made_public.append)
    return made_public


class FakeBox:
    """The node: the runner runs for running_waits waits, then exits (or its process is gone: dead); unreachable: the first
    that many waits cannot reach it."""

    def __init__(self, results: dict, fail: bool = False, running_waits: int = 0, dead: bool = False, unreachable: int = 0):
        self.results, self.fail, self.scripts, self.envs, self.files = results, fail, [], [], {}
        self.running_waits, self.dead, self.unreachable = running_waits, dead, unreachable

    async def run(self, script, timeout_s=0, env=None, max_output_bytes=None):
        self.scripts.append(script)
        self.envs.append(env)
        if "TB2BOX wait" in script:
            if self.unreachable:
                self.unreachable -= 1
                raise lium.LiumError("ssh failed")
            if self.running_waits:
                self.running_waits -= 1
                return BoxResult(0, "TB2BOX wait\tstate=running\n", "")
            return BoxResult(0, "TB2BOX wait\tstate=dead\n" if self.dead else "TB2BOX wait\tstate=exited\texit=0\n", "")
        if "2>/dev/null" in script and "FAILED" in script:
            return BoxResult(0, "boom" if self.fail else "", "")
        if "DONE" in script:
            return BoxResult(0, json.dumps(self.results), "")
        return BoxResult(0, "", "")

    async def put_text(self, path, text):
        self.scripts.append(f"put {path}")
        self.files[path] = text


def _cfg(tmp_path) -> lium.LiumConfig:
    (tmp_path / "key.pub").write_text("ssh-ed25519 AAA")
    return lium.LiumConfig("k", 50.0, 100.0, str(tmp_path / "key"))


WAIT = {"reconnect_s": 0.0}  # tb2_box.wait_for_background: no real pause between reconnects


async def _run(job, cfg, client, box):
    return await lium.run_job_on_lium(job, cfg, client, lambda *a: box, poll_s=0, wait=WAIT)


ENV = {
    "LIUM_API_KEY": "k",
    "CASCADE_LIUM_MAX_USD_PER_HOUR": "40",
    "CASCADE_LIUM_MAX_USD": "200",
}


def test_sample_counts_are_the_agreed_ones():
    assert bcst.CROWN_SAMPLES_PER_ITEM == {"maths": 8, "beyond_aime": 8, "lcb": 4, "ifeval": 4, "mmlu_pro": 4, "ifbench": 4}
    assert bcst.CROWN_DECODING == {
        "maths": {"max_new_tokens": 65_536},
        "beyond_aime": {"max_new_tokens": 65_536},
        "lcb": {"temperature": 0.6, "max_new_tokens": 81_920},
    }


def test_config_needs_key_price_limit_spend_alert_and_ssh_key(tmp_path):
    (tmp_path / "key").write_text("x")
    (tmp_path / "key.pub").write_text("y")
    env = {**ENV, "CASCADE_LIUM_SSH_KEY": str(tmp_path / "key"), "DISCORD_WEBHOOK": "https://discord/hook"}
    cfg = lium.lium_config(env)
    assert (cfg.max_usd_per_hour, cfg.alert_usd, cfg.discord_url) == (40, 200, "https://discord/hook")
    assert lium.lium_config({**env, "LIUM_API_KEY": ""}) is None
    for name in ("CASCADE_LIUM_MAX_USD_PER_HOUR", "CASCADE_LIUM_MAX_USD"):
        assert lium.lium_config({**env, name: ""}) is None
        assert lium.lium_config({**env, name: "-3"}) is None
    assert lium.lium_config({**env, "CASCADE_LIUM_SSH_KEY": "/nope"}) is None


async def test_rent_picks_cheapest_secure_node_within_the_price_limit_and_the_most_termination_hours():
    calls, bodies = [], []
    client = _client([_executor("dear", 3.0), _executor("cheap", 1.0), _executor("community", 0.1, tier="community")], calls)
    handler = client._transport.handler

    def recording(request):
        if request.url.path.endswith("/rent"):
            bodies.append(json.loads(request.content))
        return handler(request)

    client._transport = httpx.MockTransport(recording)
    node, pod = await lium.rent_within_cap(client, 4.0, "n", "pub")  # $4/h for the node: 4 x $1 fits, 4 x $3 does not
    assert (node.id, pod) == ("cheap", "pod1")
    assert ("POST", "/api/executors/cheap/rent") in calls
    assert bodies[0]["termination_hours"] == lium.MAX_TERMINATION_HOURS == 720


async def test_rent_refused_over_the_price_limit_and_nothing_rented():
    calls = []
    client = _client([_executor("dear", 3.0)], calls)
    with pytest.raises(lium.SpendCapExceeded, match="price limit"):
        await lium.rent_within_cap(client, 5.0, "n", "pub")  # 4 x $3 = $12/h
    assert not [c for c in calls if c[0] == "POST"]


async def test_rent_with_no_node_fails():
    with pytest.raises(lium.LiumError):
        await lium.rent_within_cap(_client([], []), 5.0, "n", "pub")


async def test_node_deleted_after_a_good_run(tmp_path):
    calls = []
    job = _job()
    results = {"job_sha256": runner.job_sha256(job), "generations": {}}
    client = _client([_executor("e", 1.0)], calls)
    got = await _run(job, _cfg(tmp_path), client, FakeBox(results))
    assert got == results
    assert ("DELETE", "/api/pods/pod1") in calls


async def test_a_long_run_is_never_cut_by_a_time_limit(tmp_path):
    """The runner runs past any duration the rental could have been capped at: it is waited for and collected."""
    calls = []
    job = _job()
    results = {"job_sha256": runner.job_sha256(job), "generations": {}}
    box = FakeBox(results, running_waits=200)
    assert await _run(job, _cfg(tmp_path), _client([_executor("e", 1.0)], calls), box) == results
    assert sum("TB2BOX wait" in script for script in box.scripts) == 201
    assert [c for c in calls if c[0] == "DELETE"] == [("DELETE", "/api/pods/pod1")]  # deleted once, after the results
    assert sum("nohup" in script for script in box.scripts) == 1  # started once, in the background


async def test_node_deleted_when_the_runner_fails(tmp_path):
    calls = []
    client = _client([_executor("e", 1.0)], calls)
    with pytest.raises(lium.LiumError):
        await _run(_job(), _cfg(tmp_path), client, FakeBox({}, fail=True))
    assert ("DELETE", "/api/pods/pod1") in calls


async def test_node_deleted_when_the_run_is_dead(tmp_path):
    calls = []
    with pytest.raises(lium.LiumError, match="died on the box"):
        await _run(_job(), _cfg(tmp_path), _client([_executor("e", 1.0)], calls), FakeBox({}, dead=True))
    assert ("DELETE", "/api/pods/pod1") in calls


async def test_a_short_loss_of_the_node_is_not_a_dead_run(tmp_path):
    job = _job()
    results = {"job_sha256": runner.job_sha256(job), "generations": {}}
    assert await _run(job, _cfg(tmp_path), _client([_executor("e", 1.0)], []), FakeBox(results, unreachable=3)) == results


async def test_a_node_unreachable_for_the_liveness_window_is_a_dead_run(tmp_path):
    calls, now = [], [0.0]

    async def sleep(seconds):
        now[0] += seconds

    wait = {"reconnect_s": 60.0, "unreachable_s": 1800.0, "clock": lambda: now[0], "sleep": sleep}
    box = FakeBox({}, unreachable=1000)
    with pytest.raises(lium.LiumError, match="unreachable"):
        await lium.run_job_on_lium(_job(), _cfg(tmp_path), _client([_executor("e", 1.0)], calls), lambda *a: box, 0, wait)
    assert ("DELETE", "/api/pods/pod1") in calls and now[0] == pytest.approx(1800.0)


async def test_a_cancelled_validator_leaves_the_live_pod_and_the_next_run_re_attaches(tmp_path):
    calls = []
    job = _job()

    class Stopped(FakeBox):
        async def run(self, script, timeout_s=0, env=None, max_output_bytes=None):
            if "TB2BOX wait" in script:
                raise asyncio.CancelledError
            return await super().run(script, timeout_s, env)

    with pytest.raises(asyncio.CancelledError):
        await _run(job, _cfg(tmp_path), _client([_executor("e", 1.0)], calls), Stopped({}))
    assert not [c for c in calls if c[0] == "DELETE"]
    # the next run finds the job's pod by name: no second rental, the runner is not started again (RUNNER_LAUNCHED)
    calls = []
    live = {"id": "pod7", "pod_name": lium.crown_pod_name(job), "status": "RUNNING", "ssh_connect_cmd": "ssh root@h -p 2200"}
    results = {"job_sha256": runner.job_sha256(job), "generations": {}}
    box = FakeBox(results)
    assert await _run(job, _cfg(tmp_path), _client([_executor("e", 1.0)], calls, pods=[live]), box) == results
    assert not [c for c in calls if c[0] == "POST"] and ("DELETE", "/api/pods/pod7") in calls
    assert f"[ -e {lium.RUNNER_LAUNCHED} ] && exit 0" in box.scripts[0]  # setup skipped on a started node
    launch = next(script for script in box.scripts if "nohup" in script)
    assert launch.startswith(f"if [ ! -e {lium.RUNNER_LAUNCHED} ]")


async def test_nothing_deleted_when_nothing_was_rented(tmp_path):
    calls = []
    client = _client([_executor("dear", 99.0)], calls)
    with pytest.raises(lium.SpendCapExceeded):
        await _run(_job(), _cfg(tmp_path), client, FakeBox({}))
    assert not [c for c in calls if c[0] == "DELETE"]


def test_the_spend_alert_counts_multiples_of_the_alert_amount():
    assert lium.spend_level(10.0, 3600 * 9.9, 100.0) == 0
    assert lium.spend_level(10.0, 3600 * 10, 100.0) == 1
    assert lium.spend_level(10.0, 3600 * 35, 100.0) == 3


async def test_watch_rental_alerts_spend_and_no_progress_from_its_record_across_a_restart(tmp_path, monkeypatch):
    """The spend clock and the last progress are in the rental's record: a watch started again (a validator restart)
    goes on from them and never repeats an alert already sent. Alerts only: nothing is stopped."""
    alerts, now = [], [0.0]

    async def alert(cfg, message):
        alerts.append(message)

    monkeypatch.setattr(lium, "alert_operators", alert)
    cfg = _cfg(tmp_path)  # spend alert every $100, no-progress alert every 6 h
    store = lium.MemoryRentals()
    store.records["cascade-x"] = {"pod_id": "pod1", "price_per_hour": 10.0, "rented_at": 0.0, "progress_at": 0.0}
    rental = lium.Rental(lium.Pod(id="pod1"), "cascade-x", store, clock=lambda: now[0])

    def sleeper(stop_at):
        async def sleep(seconds):
            now[0] += seconds
            if now[0] <= 12 * 3600 and now[0] % 3600 == 0:  # the run reports new progress every hour until 12 h
                await rental.on_progress(str(int(now[0] // 3600)))
            if now[0] > stop_at:
                raise asyncio.CancelledError  # the rental ends (or the validator stops): the watch is cancelled

        return sleep

    with pytest.raises(asyncio.CancelledError):
        await lium.watch_rental(cfg, rental, "crown", check_s=600, clock=lambda: now[0], sleep=sleeper(25 * 3600))
    spend = [a for a in alerts if "spend alert" in a]
    stall = [a for a in alerts if "no progress" in a]
    assert len(spend) == 2 and "past 1 x" in spend[0] and "past 2 x" in spend[1]  # $100 at 10 h, $200 at 20 h
    assert len(stall) == 2 and "past 1 x" in stall[0] and "past 2 x" in stall[1]  # quiet since 12 h: at 18 h and 24 h
    assert all("keeps running" in a and "delete the pod" in a for a in alerts)
    alerts.clear()
    with pytest.raises(asyncio.CancelledError):  # a restart: a new watch on the same record
        await lium.watch_rental(cfg, rental, "crown", check_s=600, clock=lambda: now[0], sleep=sleeper(31 * 3600))
    assert [a for a in alerts if "spend alert" in a] and "past 3 x" in alerts[0]  # $300 at 30 h, nothing repeated
    assert len(alerts) == 2 and "past 3 x" in alerts[1]  # quiet 18 h at 30 h


class _FailingRentals(lium.MemoryRentals):
    """A store whose reads fail `fails` times (the database down), then work."""

    def __init__(self, fails):
        super().__init__()
        self.fails = fails

    async def get(self, name):
        if self.fails:
            self.fails -= 1
            raise OSError("database down")
        return await super().get(name)


def _watch_env(monkeypatch, tmp_path, fails):
    alerts, now, sleeps = [], [0.0], []

    async def alert(cfg, message):
        alerts.append(message)

    monkeypatch.setattr(lium, "alert_operators", alert)
    store = _FailingRentals(fails)
    store.records["cascade-x"] = {"pod_id": "pod1", "price_per_hour": 10.0, "rented_at": 0.0, "progress_at": 0.0}
    rental = lium.Rental(lium.Pod(id="pod1"), "cascade-x", store, clock=lambda: now[0])

    def sleeper(stop_at):
        async def sleep(seconds):
            sleeps.append(seconds)
            now[0] += seconds
            if now[0] > stop_at:
                raise asyncio.CancelledError

        return sleep

    return SimpleNamespace(alerts=alerts, now=now, sleeps=sleeps, store=store, rental=rental, sleeper=sleeper)


async def test_one_failed_check_never_ends_the_rental_watch(tmp_path, monkeypatch):
    env = _watch_env(monkeypatch, tmp_path, fails=1)
    with pytest.raises(asyncio.CancelledError):
        await lium.watch_rental(
            _cfg(tmp_path), env.rental, "crown", check_s=600, clock=lambda: env.now[0], sleep=env.sleeper(11 * 3600)
        )
    assert env.sleeps[:3] == [600, lium.LIUM_WATCH_RETRY_S, 600]  # a retry after the backoff, then the normal period
    assert not [a for a in env.alerts if "could not be checked" in a]  # one failure: logged, no alert
    spend = [a for a in env.alerts if "spend alert" in a]
    assert len(spend) == 1 and "past 1 x" in spend[0]  # the watch went on: $100 at 10 h


async def test_repeated_failed_checks_alert_the_operators_and_the_watch_goes_on(tmp_path, monkeypatch):
    fails = lium.LIUM_WATCH_ALERT_FAILURES * 2 + 1
    env = _watch_env(monkeypatch, tmp_path, fails=fails)
    with pytest.raises(asyncio.CancelledError):
        await lium.watch_rental(
            _cfg(tmp_path), env.rental, "crown", check_s=600, clock=lambda: env.now[0], sleep=env.sleeper(11 * 3600)
        )
    down = [a for a in env.alerts if "could not be checked" in a]
    assert len(down) == 2 and f"{lium.LIUM_WATCH_ALERT_FAILURES} times" in down[0]  # at 3 and at 6 failures in a row
    backoff = env.sleeps[1 : fails + 1]
    assert backoff[:4] == [60, 120, 240, 480] and max(backoff) == 600  # doubling, capped at the check period
    assert [a for a in env.alerts if "spend alert" in a]  # the database back: the watch still alerts


async def test_a_re_attached_rental_keeps_its_rent_time_and_the_price_at_rent_when_the_listing_has_none(tmp_path):
    job = _job()
    store = lium.MemoryRentals()
    cfg = lium.LiumConfig("k", 50.0, 100.0, str(tmp_path / "key"), rentals=store)
    (tmp_path / "key.pub").write_text("ssh-ed25519 AAA")

    class Stopped(FakeBox):
        async def run(self, script, timeout_s=0, env=None, max_output_bytes=None):
            if "TB2BOX wait" in script:
                raise asyncio.CancelledError
            return await super().run(script, timeout_s, env)

    with pytest.raises(asyncio.CancelledError):
        await _run(job, cfg, _client([_executor("e", 1.0)], []), Stopped({}))
    first = dict(store.records[lium.crown_pod_name(job)])
    assert (first["pod_id"], first["executor_id"], first["price_per_hour"]) == ("pod1", "e", 4.0)
    # the listing of the live pod carries no price: the record's price at rent and rent time are kept
    live = {"id": "pod1", "pod_name": lium.crown_pod_name(job), "status": "RUNNING", "ssh_connect_cmd": "ssh root@h -p 2200"}
    seen = {}

    async def watch(cfg_, rental, what, **kwargs):
        seen.update(await store.get(rental.name))

    import unittest.mock

    results = {"job_sha256": runner.job_sha256(job), "generations": {}}
    with unittest.mock.patch.object(lium, "watch_rental", watch):
        assert await _run(job, cfg, _client([_executor("e", 1.0)], [], pods=[live]), FakeBox(results)) == results
    assert seen["price_per_hour"] == 4.0 and seen["rented_at"] == first["rented_at"]


async def test_a_retry_after_a_failed_or_dead_run_never_rents_the_same_node(tmp_path):
    store = lium.MemoryRentals()
    (tmp_path / "key.pub").write_text("ssh-ed25519 AAA")
    cfg = lium.LiumConfig("k", 50.0, 100.0, str(tmp_path / "key"), rentals=store)
    calls = []
    with pytest.raises(lium.LiumError, match="died on the box"):
        await _run(_job(), cfg, _client([_executor("e", 1.0), _executor("f", 2.0)], calls), FakeBox({}, dead=True))
    assert ("POST", "/api/executors/e/rent") in calls
    assert store.records[lium.crown_pod_name(_job())]["failed_executors"] == ["e"]
    calls.clear()
    job = _job()
    results = {"job_sha256": runner.job_sha256(job), "generations": {}}
    assert await _run(job, cfg, _client([_executor("e", 1.0), _executor("f", 2.0)], calls), FakeBox(results)) == results
    assert ("POST", "/api/executors/f/rent") in calls and ("POST", "/api/executors/e/rent") not in calls


async def test_an_operator_retry_clears_failed_nodes_and_never_rents_a_held_node_again(tmp_path, monkeypatch):
    """A run whose results were held ends as a success (its node is not in failed_executors): the retry excludes it
    through held_executors, and clears failed_executors (a node may have failed for a reason not its own)."""
    store = lium.MemoryRentals()
    (tmp_path / "key.pub").write_text("ssh-ed25519 AAA")
    cfg = lium.LiumConfig("k", 50.0, 100.0, str(tmp_path / "key"), rentals=store)
    job = _job()
    name = lium.crown_pod_name(job)
    results = {"job_sha256": runner.job_sha256(job), "generations": {}}
    calls = []
    with pytest.raises(lium.LiumError, match="died on the box"):  # e fails (say the hub was down at setup)
        await _run(
            job, cfg, _client([_executor("e", 1.0), _executor("f", 2.0), _executor("g", 3.0)], calls), FakeBox({}, dead=True)
        )
    assert await _run(job, cfg, _client([_executor("e", 1.0), _executor("f", 2.0), _executor("g", 3.0)], calls), FakeBox(results))
    assert store.records[name]["failed_executors"] == ["e"] and store.records[name]["last_executor_id"] == "f"
    # f's results are held; an operator presses retry
    rows = [
        {
            "hotkey": "org/fin",
            "details": {"status": lium.BENCHMARKS_HELD, "job_sha256": runner.job_sha256(job), "lium_executor": "f"},
        }
    ]

    async def get(tid, db, benchmark=None, round_number=None):
        return rows

    async def put(tid, r, label, details, db):
        pass

    monkeypatch.setattr(lium.side_sql, "get_side_benchmarks", get)
    monkeypatch.setattr(lium, "_set_status", put)
    monkeypatch.setattr(lium, "BUCKET", Bucket())
    assert await lium.reset_crown_status("t1", 4, None, rentals=store) == ["org/fin"]
    assert await lium.clear_failed_nodes(None, rentals=store) == 1
    assert store.records[name]["failed_executors"] == [] and store.records[name]["held_executors"] == ["f"]
    calls.clear()
    assert await _run(job, cfg, _client([_executor("e", 1.0), _executor("f", 2.0), _executor("g", 3.0)], calls), FakeBox(results))
    rents = [path for method, path in calls if path.endswith("/rent")]
    assert rents == ["/api/executors/e/rent"]  # e may be rented again; f never is
    assert store.records[name]["held_executors"] == ["f"]  # kept across the rental's records


async def test_after_a_held_tb2_verification_both_nodes_are_kept_out_of_the_runs_and_the_verification(monkeypatch):
    """The two nodes disagreed and which one is wrong is unknown: neither is rented again for that model's TB2 runs nor
    for its verification."""
    from validator.side_tournament import gates

    store = lium.MemoryRentals()
    tasks, slice_ids = ["t1", "t2", "t3"], ["t2"]
    runs = [
        {"hotkey": "m", "details": {"repo": "org/m", "revision": "abc", "task_ids": tasks, "node": {"executor_id": "n1"}}},
        {"hotkey": "ok", "details": {"repo": "org/ok", "revision": "def", "task_ids": tasks, "node": {"executor_id": "n9"}}},
    ]
    checks = [
        {"hotkey": "m", "details": {"status": gates.TB2_VERIFY_HELD, "slice": slice_ids, "verify_node": {"executor_id": "n2"}}},
        {"hotkey": "ok", "details": {"status": gates.TB2_VERIFY_AGREES, "slice": slice_ids, "verify_node": {"executor_id": "n"}}},
    ]

    async def get(tid, db, benchmark=None, round_number=None):
        return checks if benchmark == gates.TB2_VERIFY_BENCHMARK else runs

    monkeypatch.setattr(lium.side_sql, "get_side_benchmarks", get)
    assert await lium.hold_tb2_nodes("t1", 4, None, rentals=store) == ["n1", "n2"]
    assert store.records == {
        lium.tb2_pod_name("org/m", "abc", tasks): {"held_executors": ["n1", "n2"]},
        lium.tb2_verify_pod_name("org/m", "abc", slice_ids): {"held_executors": ["n1", "n2"]},
    }


async def test_the_run_s_progress_is_recorded_on_every_wait(tmp_path):
    class Progressing(FakeBox):
        async def run(self, script, timeout_s=0, env=None, max_output_bytes=None):
            if "TB2BOX wait" in script and self.running_waits:
                assert "progress=%s" in script and "gpu-*" in script  # the runner's samples finished
                self.running_waits -= 1
                return BoxResult(0, f"TB2BOX wait\tstate=running\tprogress={10 - self.running_waits}\n", "")
            return await super().run(script, timeout_s, env, max_output_bytes)

    class Recording(lium.MemoryRentals):
        progress: list = []

        async def put(self, name, record):
            Recording.progress.append(record.get("progress"))
            await super().put(name, record)

    (tmp_path / "key.pub").write_text("ssh-ed25519 AAA")
    cfg = lium.LiumConfig("k", 50.0, 100.0, str(tmp_path / "key"), rentals=Recording())
    job = _job()
    results = {"job_sha256": runner.job_sha256(job), "generations": {}}
    assert await _run(job, cfg, _client([_executor("e", 1.0)], []), Progressing(results, running_waits=3)) == results
    assert [p for p in Recording.progress if p] == ["8", "9", "10"]


async def test_two_rentals_at_once_never_pick_the_same_node(tmp_path):
    """TB2 of challenger and boss start in one step: the second rental skips the node the first holds."""
    rented, pods = [], []

    def handler(request):
        path = request.url.path
        if path.endswith("/executors") and request.method == "GET":
            return httpx.Response(200, json=[_executor("e", 1.0), _executor("f", 2.0)])
        if path.endswith("/executors/default-docker-image"):
            return httpx.Response(200, json=[{"docker_image": "pytorch/x", "docker_image_tag": "1"}])
        if path.endswith("/templates"):
            return httpx.Response(200, json=[{"id": "tpl", "docker_image": "pytorch/x", "docker_image_tag": "1"}])
        if path.endswith("/rent"):
            executor = path.split("/")[-2]
            rented.append(executor)
            pods.append({"id": f"pod-{executor}", "status": "RUNNING", "ssh_connect_cmd": f"ssh root@{executor} -p 22"})
            return httpx.Response(200, json={"id": f"pod-{executor}"})
        if path.endswith("/pods") and request.method == "GET":
            return httpx.Response(200, json=pods)
        return httpx.Response(200, json={})

    client = lium.LiumClient("k", transport=httpx.MockTransport(handler))
    cfg = _cfg(tmp_path)
    release = asyncio.Event()

    async def hold(name):
        async with lium.lium_rental(client, cfg, name, "tb2", poll_s=0) as rental:
            await release.wait()
            return rental.pod.node_id()

    tasks = [asyncio.create_task(hold("cascade-tb2-a")), asyncio.create_task(hold("cascade-tb2-b"))]
    await asyncio.sleep(0.1)
    release.set()
    assert sorted(await asyncio.gather(*tasks)) == ["e", "f"] and sorted(rented) == ["e", "f"]
    assert not lium._HELD_EXECUTORS


async def test_a_new_pod_forgets_the_old_host_key_of_its_address_and_a_deleted_one_too(tmp_path):
    path = Path(lium.known_hosts_path("h", 2200))
    path.write_text("h ssh-ed25519 OLDKEY\n")
    seen = []

    class Checking(FakeBox):
        async def run(self, script, timeout_s=0, env=None, max_output_bytes=None):
            seen.append(path.exists())
            return await super().run(script, timeout_s, env, max_output_bytes)

    job = _job()
    results = {"job_sha256": runner.job_sha256(job), "generations": {}}
    assert await _run(job, _cfg(tmp_path), _client([_executor("e", 1.0)], []), Checking(results)) == results
    assert seen and not any(seen)  # gone before the first ssh call to the new pod
    assert not path.exists()


async def test_a_dropped_ssh_call_after_the_run_does_not_throw_the_run_away(tmp_path):
    class Flaky(FakeBox):
        drops = 2

        async def run(self, script, timeout_s=0, env=None, max_output_bytes=None):
            if ("DONE" in script or "FAILED" in script) and Flaky.drops:
                Flaky.drops -= 1
                raise lium.LiumError("ssh to h:2200 failed: connection reset")
            return await super().run(script, timeout_s, env, max_output_bytes)

    calls = []
    job = _job()
    results = {"job_sha256": runner.job_sha256(job), "generations": {}}
    assert await _run(job, _cfg(tmp_path), _client([_executor("e", 1.0)], calls), Flaky(results)) == results
    assert Flaky.drops == 0 and [c for c in calls if c[0] == "DELETE"] == [("DELETE", "/api/pods/pod1")]


def test_the_no_progress_alert_is_configurable(tmp_path):
    (tmp_path / "key").write_text("x")
    (tmp_path / "key.pub").write_text("y")
    env = {**ENV, "CASCADE_LIUM_SSH_KEY": str(tmp_path / "key")}
    assert lium.lium_config(env).stall_alert_s == lium.LIUM_STALL_ALERT_HOURS_DEFAULT * 3600
    assert lium.lium_config({**env, lium.LIUM_STALL_ALERT_HOURS_ENV: "2"}).stall_alert_s == 7200
    assert (
        lium.lium_config({**env, lium.LIUM_STALL_ALERT_HOURS_ENV: "0"}).stall_alert_s
        == lium.LIUM_STALL_ALERT_HOURS_DEFAULT * 3600
    )


async def test_live_cascade_pods_are_the_named_pods_that_did_not_end():
    pods = [
        {"id": "a", "pod_name": "cascade-crown-1", "status": "RUNNING"},
        {"id": "b", "pod_name": "cascade-tb2-2", "status": "STOPPED"},
        {"id": "c", "pod_name": "someone-else", "status": "RUNNING"},
    ]
    live = await lium.live_cascade_pods(client=_client([], [], pods=pods))
    assert [pod.id for pod in live] == ["a"]
    assert await lium.live_cascade_pods(environ={}) == []


SECRETS = {
    "HUGGINGFACE_TOKEN": "hf_validator_secret_token",
    "HF_TOKEN": "hf_other_secret_token",
    "LIUM_API_KEY": "lium_secret_key",
    "WANDB_API_KEY": "wandb_secret",
    "LLM_API_KEY": "llm_secret",
    "S3_SECRET_KEY": "s3_secret",
    "DATABASE_URL": "postgres://secret@db",
}


async def test_no_env_secret_reaches_the_node(tmp_path, monkeypatch):
    """Nothing sent to the rented node (scripts, exported env, uploaded files) holds a secret of the validator's env."""
    for name, value in SECRETS.items():
        monkeypatch.setenv(name, value)
    job = _job()
    results = {"job_sha256": runner.job_sha256(job), "generations": {}}
    box = FakeBox(results)
    await _run(job, _cfg(tmp_path), _client([_executor("e", 1.0)], []), box)
    assert any("cascade_runner" in script for script in box.scripts)
    assert all(not env for env in box.envs)
    sent = "\n".join(box.scripts + list(box.files.values()))
    for value in SECRETS.values():
        assert value not in sent


async def test_a_private_org_model_is_made_public_before_the_rental(tmp_path, monkeypatch, public_models):
    from core.constants.credentials import RAYONLABS_HF_USERNAME

    public = set()
    monkeypatch.setattr(lium, "IS_PUBLIC", lambda repo, revision: repo in public or repo == "org/base")
    monkeypatch.setattr(lium, "MAKE_PUBLIC", lambda repo: (public_models.append(repo), public.add(repo)))
    job = _job()
    repo = f"{RAYONLABS_HF_USERNAME}/finalist"
    job = job.model_copy(update={"models": [job.models[0].model_copy(update={"repo": repo})]})
    results = {"job_sha256": runner.job_sha256(job), "generations": {}}
    await _run(job, _cfg(tmp_path), _client([_executor("e", 1.0)], []), FakeBox(results))
    assert public_models == [repo]


async def test_a_private_model_outside_the_org_rents_nothing(tmp_path, monkeypatch, public_models):
    calls = []
    monkeypatch.setattr(lium, "IS_PUBLIC", lambda repo, revision: repo != "org/fin")
    with pytest.raises(lium.ModelNotPublic, match="org/fin is not public"):
        await _run(_job(), _cfg(tmp_path), _client([_executor("e", 1.0)], calls), FakeBox({}))
    assert not calls and not public_models


def test_lium_sends_no_token():
    text = Path(lium.__file__).read_text()
    assert "env=" not in text.split("async def run_job_on_lium", 1)[1].split("# --- Public models only", 1)[0]
    assert "HF_TOKEN_ENV" not in text


def test_parse_results_checks_the_job():
    job = _job()
    good = json.dumps({"job_sha256": runner.job_sha256(job), "generations": {}})
    assert lium.parse_results(good, job)["generations"] == {}
    for bad in ("nope", json.dumps({"job_sha256": "x", "generations": {}}), json.dumps({"job_sha256": runner.job_sha256(job)})):
        with pytest.raises(lium.CrownResultsError):
            lium.parse_results(bad, job)


def test_slice_check_holds_on_disagreement():
    rng = random.Random(1)
    box = {"maths": [1.0] * 12 + [float(rng.random() < 0.9) for _ in range(12)]}
    assert lium.slice_agrees(box, {"maths": list(box["maths"])})[0]
    assert not lium.slice_agrees(box, {"maths": [0.0] * 24})[0]
    assert not lium.slice_agrees(box, {})[0]
    assert len(lium.draw_slice([str(i) for i in range(100)], 24)) == 24


# --- the step: park, resume, hold ----------------------------------------------------------------------------------------


class Bucket:
    def __init__(self):
        self.files = {}

    async def write_text(self, path, text):
        self.files[path] = text

    async def read_text(self, path):
        return self.files.get(path)

    async def delete(self, path):
        self.files.pop(path, None)


@pytest.fixture
def step_env(monkeypatch):
    job = _job()
    bucket, statuses, finished, runs = Bucket(), {}, [], []
    bench = SimpleNamespace(name="maths")

    async def prepare(*args):
        return "org/fin", [bench], job

    async def status(t, r, label, db):
        return statuses.get(label)

    async def set_status(t, r, label, details, db):
        statuses[label] = details

    async def all_stored(*args):
        return False

    async def finish(t, r, j, results, benches, st, config, grader=None):
        finished.append(results)
        return True

    async def run_on_lium(j, cfg):
        runs.append(cfg)
        raise lium.LiumError("no node")

    monkeypatch.setattr(lium, "BUCKET", bucket)
    monkeypatch.setattr(lium, "_prepare", prepare)
    monkeypatch.setattr(lium, "_status", status)
    monkeypatch.setattr(lium, "_set_status", set_status)
    monkeypatch.setattr(lium, "_all_stored", all_stored)
    monkeypatch.setattr(lium, "_finish", finish)
    monkeypatch.setattr(lium, "RUN_ON_LIUM", run_on_lium)
    return SimpleNamespace(job=job, bucket=bucket, statuses=statuses, finished=finished, runs=runs)


CONFIG = SimpleNamespace(psql_db=None)


async def test_no_key_parks_the_final_and_resumes_from_the_bucket(step_env):
    args = ("t1", 3, "org/fin", "org/base", ["maths"], CONFIG)
    assert await lium.crown_benchmarks_step(*args, environ={}) is False
    assert step_env.statuses["org/fin"]["status"] == lium.AWAITING_BENCHMARKS
    assert not step_env.runs
    prefix = lium.bucket_prefix("t1", "org/fin")
    assert prefix + lium.JOB_OBJECT in step_env.bucket.files
    assert await lium.crown_benchmarks_step(*args, environ={}) is False  # no results file yet
    results = {"job_sha256": runner.job_sha256(step_env.job), "generations": {}}
    step_env.bucket.files[prefix + lium.RESULTS_FILE] = json.dumps(results)
    assert await lium.crown_benchmarks_step(*args, environ={}) is True
    assert step_env.finished == [results]


async def test_a_wrong_results_file_does_not_resume(step_env):
    args = ("t1", 3, "org/fin", "org/base", ["maths"], CONFIG)
    await lium.crown_benchmarks_step(*args, environ={})
    path = lium.bucket_prefix("t1", "org/fin") + lium.RESULTS_FILE
    step_env.bucket.files[path] = json.dumps({"job_sha256": "other", "generations": {}})
    assert await lium.crown_benchmarks_step(*args, environ={}) is False
    assert not step_env.finished


async def test_failed_rentals_park_after_the_attempts(step_env, tmp_path):
    (tmp_path / "key").write_text("x")
    (tmp_path / "key.pub").write_text("y")
    env = {**ENV, "CASCADE_LIUM_SSH_KEY": str(tmp_path / "key")}
    args = ("t1", 3, "org/fin", "org/base", ["maths"], CONFIG)
    assert await lium.crown_benchmarks_step(*args, environ=env) is False
    assert step_env.statuses["org/fin"]["lium_failures"] == 1  # counted in the database: a restart keeps it
    assert step_env.statuses["org/fin"].get("status") is None
    for _ in range(lium.LIUM_ATTEMPTS - 1):
        assert await lium.crown_benchmarks_step(*args, environ=env) is False
    assert len(step_env.runs) == lium.LIUM_ATTEMPTS
    assert step_env.statuses["org/fin"]["status"] == lium.AWAITING_BENCHMARKS and step_env.statuses["org/fin"]["alerted"]
    assert await lium.crown_benchmarks_step(*args, environ=env) is False
    assert len(step_env.runs) == lium.LIUM_ATTEMPTS  # parked: no more rentals


async def test_held_stays_held(step_env):
    step_env.statuses["org/fin"] = {"status": lium.BENCHMARKS_HELD, "job_sha256": runner.job_sha256(step_env.job)}
    assert await lium.crown_benchmarks_step("t1", 3, "org/fin", "org/base", ["maths"], CONFIG, environ={}) is False
    assert not step_env.bucket.files


# --- the public runner ---------------------------------------------------------------------------------------------------


def test_runner_has_no_secrets_and_no_validator_credentials():
    text = Path(runner.__file__).read_text()
    for forbidden in ("LIUM_API_KEY", "S3_", "POSTGRES", "WANDB", "RUNPOD", "minio", "psql"):
        assert forbidden not in text


def test_verify_weights(tmp_path):
    (tmp_path / "w.safetensors").write_bytes(b"weights")
    (tmp_path / "config.json").write_text("{}")
    good = {
        "w.safetensors": runner.FileHash(sha256=hashlib.sha256(b"weights").hexdigest(), size=7),
        "config.json": runner.FileHash(git_sha1=runner.git_blob_sha1(tmp_path / "config.json")),
    }
    assert set(runner.verify_weights(tmp_path, good)) == set(good)
    (tmp_path / "w.safetensors").write_bytes(b"tampered")
    with pytest.raises(runner.WeightsMismatch):
        runner.verify_weights(tmp_path, good)
    with pytest.raises(runner.WeightsMismatch):
        runner.verify_weights(tmp_path, {"missing": runner.FileHash(sha256="0" * 64)})
    with pytest.raises(runner.WeightsMismatch):
        runner.verify_weights(tmp_path, {})


def test_runner_refuses_bad_weights_before_generating(tmp_path):
    def download(model, model_dir, token):
        model_dir.mkdir(parents=True)
        (model_dir / "config.json").write_text("tampered")

    def generate(*args):
        raise AssertionError("generated from unverified weights")

    with pytest.raises(runner.WeightsMismatch):
        runner.run_job(
            _job(),
            tmp_path / "out",
            tmp_path / "work",
            generate=generate,
            download=download,
            tokenizer_loader=lambda *a: SimpleNamespace(chat_template=None, encode=lambda text, **kw: [1, 2]),
            stop_tokens=lambda *a: [],
        )
    assert not (tmp_path / "out" / runner.RESULTS_FILE).exists()


def test_each_benchmark_generates_with_its_own_decoding_in_one_engine_load(tmp_path):
    content = b"{}"
    files = {"config.json": runner.FileHash(sha256=hashlib.sha256(content).hexdigest())}
    job = _job(files).model_copy(
        update={
            "models": [_job(files).models[0].model_copy(update={"benchmarks": ["maths", "ifeval"]})],
            "benchmarks": [
                runner.JobBenchmark(
                    name="maths",
                    seed_key="m",
                    samples_per_item=2,
                    question_ids=["a"],
                    prompts=["p"],
                    decoding={"max_new_tokens": 64},
                ),
                runner.JobBenchmark(name="ifeval", seed_key="i", samples_per_item=1, question_ids=["b", "c"], prompts=["q", "r"]),
            ],
        }
    )

    def download(model, model_dir, token):
        model_dir.mkdir(parents=True)
        (model_dir / "config.json").write_bytes(content)

    calls = []

    def generate(model_dir, original, max_model_len, requests, settings, stop, deadline):
        calls.append((max_model_len, requests, settings))
        return [GrpoSample(text="x", capped=False, n_tokens=1) for _ in requests]

    results = runner.run_job(
        job,
        tmp_path / "out",
        tmp_path / "work",
        generate=generate,
        download=download,
        tokenizer_loader=lambda *a: SimpleNamespace(chat_template=None, encode=lambda text, **kw: [1] * len(text)),
        stop_tokens=lambda *a: [],
    )
    ((max_model_len, requests, settings),) = calls  # one engine load for both benchmarks
    assert settings == job.settings
    assert [(r.settings.max_new_tokens, r.settings.samples_per_prompt) for r in requests] == [(64, 2)] * 2 + [(16, 1)] * 2
    assert max_model_len == len(requests[0].prompt_token_ids) + 64  # the longest prompt plus the largest cap
    maths = results["generations"][runner.output_name(0, "maths")]
    assert maths["settings"]["max_new_tokens"] == 64 and maths["settings"]["samples_per_prompt"] == 2
    assert results["generations"][runner.output_name(0, "ifeval")]["settings"]["max_new_tokens"] == 16
    assert job.settings_for("maths") == job.settings.model_copy(update={"max_new_tokens": 64, "samples_per_prompt": 2})


def test_a_benchmark_may_only_set_decoding_fields():
    with pytest.raises(ValueError):
        runner.JobBenchmark(name="m", seed_key="s", samples_per_item=1, question_ids=[], prompts=[], decoding={"seed_rule": "x"})


def test_the_crown_job_carries_each_benchmark_s_decoding_and_the_slice_re_runs_it():
    from validator.evaluation.grpo_generation import generation_settings

    names = ["maths", "beyond_aime", "lcb", "ifeval"]
    job = runner.CrownJob(
        tournament_id="t1",
        original_model="org/base",
        settings=generation_settings(),
        models=[],
        benchmarks=[
            runner.JobBenchmark(
                name=name,
                seed_key="s",
                samples_per_item=bcst.CROWN_SAMPLES_PER_ITEM[name],
                question_ids=[],
                prompts=[],
                decoding=bcst.CROWN_DECODING.get(name, {}),
            )
            for name in names
        ],
    )
    assert lium.slice_decoding(job, "maths") == {"samples_per_prompt": 8, "max_new_tokens": 65_536}
    assert lium.slice_decoding(job, "beyond_aime") == {"samples_per_prompt": 8, "max_new_tokens": 65_536}
    assert lium.slice_decoding(job, "lcb") == {"temperature": 0.6, "max_new_tokens": 81_920}
    assert lium.slice_decoding(job, "ifeval") == {}  # the eval path's own settings
    lcb = job.settings_for("lcb")
    assert (lcb.samples_per_prompt, lcb.temperature, lcb.top_p, lcb.top_k, lcb.max_new_tokens) == (4, 0.6, 0.95, 20, 81_920)


@pytest.mark.parametrize("honoured", [True, False])
async def test_the_runpod_slice_must_report_the_box_s_settings(monkeypatch, honoured):
    from validator.evaluation.grpo_generation import generation_settings
    from validator.evaluation.grpo_scoring import canonical_settings_json
    from validator.side_tournament import evals
    from validator.side_tournament import sharded_eval

    decoding = {"samples_per_prompt": 8, "max_new_tokens": 65_536}
    ids = ["aime26:0", "hmmtf26:3"]
    seen = {}

    async def run(task, repo, plan, records, **kwargs):
        seen.update(kwargs)
        reported = generation_settings().model_copy(update=decoding if honoured else {})
        fingerprint = evals.EvalFingerprint(
            repo=repo, revision="rev", decoding=canonical_settings_json(reported), test_set_sha256=evals.question_set_sha256(plan)
        ).digest()
        return evals.CombinedEval(question_ids=list(plan[0]), scores=[1.0, 0.5], run_fingerprint=fingerprint, shards=[])

    monkeypatch.setattr(sharded_eval, "run_sharded_grpo_eval", run)
    monkeypatch.setattr(lium, "_bench_task", lambda *a: SimpleNamespace())
    bench = SimpleNamespace(name="maths", key=41, gate_set=SimpleNamespace(records=[]))
    call = lium.runpod_slice_scores("t1", bench, ids, "gate:org/m@rev", "org/m", "rev", "org/base", None, decoding)
    if honoured:
        assert await call == [1.0, 0.5]
        assert seen["decoding"] == decoding
    else:  # an evaluator that ignored GRPO_EVAL_DECODING: never compared with the box
        with pytest.raises(lium.CrownResultsError):
            await call


# ---- Terminal-Bench 2 on Lium (lium.LiumTB2Runner: gates.tb2_runner when no TB2_RUNNER is set)

SUITE_URL = "https://content.example.org/tb2/suite.tar.gz"


class FakeTB2BoxRunner:
    """Stands in for tb2_box.TB2BoxRunner (its own tests drive a fake box): records what the Lium runner gives it."""

    made: list = []
    fail = False

    def __init__(self, box, suite_url, hf_token=None, wait=None, original_model=None):
        self.box, self.suite_url, self.hf_token, self.wait = box, suite_url, hf_token, wait
        self.original_model = original_model
        FakeTB2BoxRunner.made.append(self)

    async def evaluate(self, model_repo, revision, task_ids, runs, first_run=0):
        if FakeTB2BoxRunner.fail:
            raise RuntimeError("harbor failed")
        return SimpleNamespace(model_repo=model_repo, revision=revision, task_ids=task_ids, runs=[None] * runs)


@pytest.fixture
def tb2_fake(monkeypatch):
    FakeTB2BoxRunner.made, FakeTB2BoxRunner.fail = [], False
    monkeypatch.setattr(lium.tb2_box, "TB2BoxRunner", FakeTB2BoxRunner)
    return FakeTB2BoxRunner


def test_tb2_suite_url_must_be_a_plain_public_https_url():
    env = lium.TB2_SUITE_URL_ENV
    assert lium.tb2_suite_url({env: SUITE_URL}) == SUITE_URL
    assert lium.tb2_suite_url({}) is None
    assert lium.tb2_suite_url({env: "http://content.example.org/suite.tar.gz"}) is None
    assert lium.tb2_suite_url({env: f"{SUITE_URL}?X-Amz-Signature=abc"}) is None  # a presigned URL is a credential
    assert lium.tb2_suite_url({env: "https://user:pw@content.example.org/suite.tar.gz"}) is None


def test_tb2_runner_from_env_needs_the_lium_settings_and_the_suite_url(tmp_path):
    (tmp_path / "key").write_text("x")
    (tmp_path / "key.pub").write_text("y")
    env = {**ENV, "CASCADE_LIUM_SSH_KEY": str(tmp_path / "key")}
    assert isinstance(lium.tb2_runner_from_env({**env, lium.TB2_SUITE_URL_ENV: SUITE_URL}), lium.LiumTB2Runner)
    assert lium.tb2_runner_from_env(env) is None
    assert lium.tb2_runner_from_env({lium.TB2_SUITE_URL_ENV: SUITE_URL}) is None


def test_the_gates_use_the_lium_tb2_runner_unless_one_is_set(monkeypatch):
    from validator.side_tournament import gates

    sentinel = object()
    monkeypatch.setattr(gates, "TB2_RUNNER", None)
    monkeypatch.setattr(lium, "tb2_runner_from_env", lambda environ=None, db=None: sentinel)
    assert gates.tb2_runner() is sentinel
    other = object()
    monkeypatch.setattr(gates, "TB2_RUNNER", other)
    assert gates.tb2_runner() is other


async def test_tb2_on_lium_rents_one_node_per_model_with_no_token_and_deletes_it(tmp_path, tb2_fake):
    calls = []
    boxes = []
    runner_ = lium.LiumTB2Runner(
        _cfg(tmp_path), SUITE_URL, _client([_executor("e", 1.0)], calls), lambda *a: boxes.append(a) or object(), 0, WAIT
    )
    got = await runner_.evaluate("org/fin", "r1", ["task-a", "task-b"], 2)
    assert (got.model_repo, got.revision, got.task_ids, len(got.runs)) == ("org/fin", "r1", ["task-a", "task-b"], 2)
    made = tb2_fake.made[-1]
    assert made.suite_url == SUITE_URL and made.hf_token is None
    from validator.side_tournament import gates

    assert made.original_model == gates.GATE_ORIGINAL_MODEL  # the base model's tokenizer and template, never the finalist's
    assert {k: v for k, v in made.wait.items() if k != "on_progress"} == WAIT and callable(made.wait["on_progress"])
    assert boxes == [("root", "h", 2200, str(tmp_path / "key"))]
    assert ("POST", "/api/executors/e/rent") in calls and ("DELETE", "/api/pods/pod1") in calls


async def test_tb2_on_lium_deletes_the_node_when_the_run_fails(tmp_path, tb2_fake):
    tb2_fake.fail = True
    calls = []
    runner_ = lium.LiumTB2Runner(_cfg(tmp_path), SUITE_URL, _client([_executor("e", 1.0)], calls), lambda *a: object(), 0)
    with pytest.raises(RuntimeError, match="harbor failed"):
        await runner_.evaluate("org/fin", "r1", ["task-a"], 1)
    assert ("DELETE", "/api/pods/pod1") in calls


async def test_tb2_on_lium_rents_nothing_for_a_private_model(tmp_path, monkeypatch, tb2_fake):
    calls = []
    monkeypatch.setattr(lium, "IS_PUBLIC", lambda repo, revision: False)
    runner_ = lium.LiumTB2Runner(_cfg(tmp_path), SUITE_URL, _client([_executor("e", 1.0)], calls), lambda *a: object(), 0)
    with pytest.raises(lium.ModelNotPublic):
        await runner_.evaluate("org/fin", "r1", ["task-a"], 1)
    assert not calls and not tb2_fake.made


async def test_tb2_on_lium_re_attaches_to_the_model_s_live_pod(tmp_path, tb2_fake):
    calls = []
    live = {
        "id": "pod9",
        "pod_name": lium.tb2_pod_name("org/fin", "r1", ["task-a"]),
        "status": "RUNNING",
        "ssh_connect_cmd": "ssh root@h",
    }
    runner_ = lium.LiumTB2Runner(_cfg(tmp_path), SUITE_URL, _client([_executor("e", 1.0)], calls, pods=[live]), lambda *a: 0, 0)
    await runner_.evaluate("org/fin", "r1", ["task-a"], 1)
    assert not [c for c in calls if c[0] == "POST"] and ("DELETE", "/api/pods/pod9") in calls


def test_the_crown_job_has_no_generation_time_limit():
    assert _job().generation_timeout_s is None
    assert "generation_timeout_s" not in Path(lium.__file__).read_text()


# --- ssh target, output caps, independent nodes, persistent crown attempts -------------------------------------------


@pytest.mark.parametrize(
    "cmd, target",
    [
        ("ssh root@1.2.3.4 -p 2200", ("root", "1.2.3.4", 2200)),
        ("ssh root@node-7.lium.io", ("root", "node-7.lium.io", 22)),
        ("ssh -oProxyCommand=x@y root@h", None),
        ("ssh -p 2200 root@h", ("root", "h", 2200)),
        ("ssh -oProxyCommand=evil@h", None),
        ("ssh root@-oProxyCommand=evil -p 22", None),
        ("ssh -x@h", None),
        ("ssh root@h;rm -p 22", None),
        ("ssh root@h -p 22x", None),
        ("ssh root@h -p", None),
        ("ssh root@h -p 70000", None),
        ("ssh ro ot@h", None),
        ("ssh 'root@h h'", None),
        ("ssh root@h -J jump", None),
    ],
)
def test_the_ssh_target_is_checked_against_strict_patterns(cmd, target):
    assert lium.Pod(id="p", ssh_connect_cmd=cmd).ssh_target() == target


async def test_ssh_output_of_a_node_is_capped(tmp_path, monkeypatch):
    box = lium.SshBox("root", "h", 22, str(tmp_path / "key"))
    monkeypatch.setattr(box, "_argv", lambda: ["bash", "-s"])  # the script runs here instead of on a node
    ok = await box.run("head -c 1000 /dev/zero | tr '\\0' a", timeout_s=30, max_output_bytes=4096)
    assert ok.exit_code == 0 and ok.stdout == "a" * 1000
    with pytest.raises(lium.LiumError, match="more than 4096 bytes"):
        await box.run("head -c 100000000 /dev/zero", timeout_s=30, max_output_bytes=4096)
    noisy = await box.run("head -c 3000000 /dev/zero >&2; echo done", timeout_s=30)
    assert noisy.stdout == "done\n" and len(noisy.stderr) == lium.LIUM_STDERR_MAX_BYTES


async def test_read_capped_and_tail():
    stream = asyncio.StreamReader()
    stream.feed_data(b"x" * 10)
    stream.feed_eof()
    assert await lium.read_capped(stream, 10) == b"x" * 10
    stream = asyncio.StreamReader()
    stream.feed_data(b"x" * 11)
    stream.feed_eof()
    with pytest.raises(lium.OutputTooLarge):
        await lium.read_capped(stream, 10)
    stream = asyncio.StreamReader()
    stream.feed_data(b"abcdef")
    stream.feed_eof()
    assert await lium.read_tail(stream, 3) == b"def"


def test_the_cheapest_node_skips_excluded_executors():
    executors = [lium.Executor.model_validate(_executor("a", 1.0)), lium.Executor.model_validate(_executor("b", 2.0))]
    assert lium.cheapest_secure_node(executors, "H100", 4, 100.0).id == "a"
    assert lium.cheapest_secure_node(executors, "H100", 4, 100.0, exclude=("a",)).id == "b"


async def test_a_tb2_verification_rents_another_node_and_refuses_the_same_host(tmp_path, tb2_fake):
    calls = []
    runner_ = lium.LiumTB2Runner(
        _cfg(tmp_path), SUITE_URL, _client([_executor("e", 1.0), _executor("f", 2.0)], calls), lambda *a: object(), 0
    )
    first = await runner_.evaluate("org/fin", "r1", ["task-a"], 1)
    assert first.node == {"executor_id": "e", "host": "h", "pod_id": "pod1"}
    calls.clear()
    with pytest.raises(lium.LiumError, match="independent"):  # the fake's only pod is on host h again
        await runner_.verify("org/fin", "r1", ["task-a"], 1, exclude={"executor_id": "e", "host": "h"})
    assert ("POST", "/api/executors/f/rent") in calls and ("POST", "/api/executors/e/rent") not in calls
    assert ("DELETE", "/api/pods/pod1") in calls  # the refused pod is deleted
    calls.clear()
    second = await runner_.verify("org/fin", "r1", ["task-a"], 1, exclude={"executor_id": "e", "host": "other"})
    assert second.node["executor_id"] == "f" and ("POST", "/api/executors/f/rent") in calls
    assert lium.tb2_verify_pod_name("org/fin", "r1", ["task-a"]) != lium.tb2_pod_name("org/fin", "r1", ["task-a"])
    assert lium.tb2_pod_name("org/fin", "r1", ["task-a"]) != lium.tb2_pod_name("org/fin", "r1", ["task-b"])


@pytest.mark.parametrize(
    "record",
    [{"last_executor_id": "e9", "ended_at": 1.0}, {"executor_id": "e9", "pod_id": "p"}],
    ids=["closed", "close-failed"],
)
async def test_a_crown_run_is_a_background_run_and_its_results_are_kept_before_grading(step_env, tmp_path, monkeypatch, record):
    (tmp_path / "key").write_text("x")
    (tmp_path / "key.pub").write_text("y")
    env = {**ENV, "CASCADE_LIUM_SSH_KEY": str(tmp_path / "key")}
    args = ("t1", 3, "org/fin", "org/base", ["maths"], SimpleNamespace(psql_db="db"))  # a db: rental records kept
    release = asyncio.Event()
    results = {"job_sha256": runner.job_sha256(step_env.job), "generations": {}}

    async def slow_run(job, cfg):
        step_env.runs.append(cfg)
        await release.wait()
        return results

    grading = {"fail": True}

    async def finish(t, r, j, res, benches, st, config, grader=None):
        if grading["fail"]:
            raise RuntimeError("runpod slice failed")
        step_env.finished.append(res)
        return True

    async def rental_record(name, db):
        assert name == lium.crown_pod_name(step_env.job)
        return record  # close-failed: _end_rental could not write last_executor_id; the rent's executor_id is still there

    monkeypatch.setattr(lium, "RUN_ON_LIUM", slow_run)
    monkeypatch.setattr(lium, "_finish", finish)
    monkeypatch.setattr(lium.side_sql, "get_side_lium_rental", rental_record)
    from validator.side_tournament import benchmark_jobs

    monkeypatch.setattr(benchmark_jobs, "GRACE_S", 0.0)
    assert await lium.crown_benchmarks_step(*args, environ=env) is False  # started, the step does not wait
    await asyncio.sleep(0)
    assert await lium.crown_benchmarks_step(*args, environ=env) is False
    assert len(step_env.runs) == 1  # one run, not one per step
    release.set()
    await asyncio.sleep(0.05)
    monkeypatch.setattr(benchmark_jobs, "GRACE_S", 30.0)
    assert await lium.crown_benchmarks_step(*args, environ=env) is False  # grading failed after the run
    status = step_env.statuses["org/fin"]
    assert status["status"] == lium.CHECKING_BENCHMARKS and status["from_lium"] and status["finish_failures"] == 1
    assert status["lium_executor"] == "e9"  # the node the results came from (excluded on a retry if they are held)
    assert json.loads(step_env.bucket.files[status["results_path"]]) == results  # kept: no second rental for a retry
    grading["fail"] = False
    assert await lium.crown_benchmarks_step(*args, environ=env) is True
    assert len(step_env.runs) == 1 and step_env.finished == [results]


async def test_an_operator_retry_restarts_held_and_parked_crown_runs(monkeypatch):
    rows = [
        {"hotkey": "a", "details": {"status": lium.BENCHMARKS_HELD}},
        {"hotkey": "b", "details": {"status": lium.AWAITING_BENCHMARKS, "lium_failures": 2}},
        {"hotkey": "c", "details": {"status": lium.BENCHMARKS_DONE}},
    ]
    written = {}

    async def get(tid, db, benchmark=None, round_number=None):
        return rows

    async def put(tid, r, label, details, db):
        written[label] = details

    bucket = Bucket()
    for label in ("a", "b"):
        bucket.files[lium.bucket_prefix("t1", label) + lium.RESULTS_FILE] = f'{{"label": "{label}"}}'
    monkeypatch.setattr(lium.side_sql, "get_side_benchmarks", get)
    monkeypatch.setattr(lium, "_set_status", put)
    monkeypatch.setattr(lium, "BUCKET", bucket)
    assert await lium.reset_crown_status("t1", 3, None, rentals=lium.MemoryRentals()) == ["a", "b"]
    assert set(written) == {"a", "b"} and all("status" not in d and "lium_failures" not in d for d in written.values())
    # the held run's results are moved aside (only fresh results are checked after the retry); a parked run's stay
    a, b = lium.bucket_prefix("t1", "a"), lium.bucket_prefix("t1", "b")
    assert a + lium.RESULTS_FILE not in bucket.files and b + lium.RESULTS_FILE in bucket.files
    assert [text for path, text in bucket.files.items() if path.startswith(a + "held-")] == ['{"label": "a"}']


# --- one "grade, check, store" per crown job (B3): the finish lease, one slice, a hold is final -------------------------


@pytest.fixture
def finish_env(monkeypatch, tmp_path):
    """The real crown step and _finish over fakes: the status rows, the lease rows, grading, the Runpod slice (held until
    released), the stored vectors and the bucket are in memory."""
    job = _job()
    ids = [f"q{i}" for i in range(40)]
    bench = SimpleNamespace(name="maths", gate_set=SimpleNamespace(question_ids=ids))
    env = SimpleNamespace(
        job=job,
        statuses={},
        leases={},
        stored=[],
        slices=[],
        runpod_calls=[],
        runpod_decodings=[],
        release=asyncio.Event(),
        disagree=False,
        bucket=Bucket(),
        runs=[],
    )

    async def prepare(*args):
        return "org/fin", [bench], job

    async def status(t, r, label, db):
        return dict(env.statuses[label]) if label in env.statuses else None

    async def set_status(t, r, label, details, db):
        env.statuses[label] = dict(details)

    async def all_stored(*args):
        return bool(env.stored)

    async def grade(tid, j, results, benches, runner=None):
        return {"maths": lium.GradedBench({qid: 1.0 for qid in ids}, "fp")}

    real_draw = lium.draw_slice

    def draw(question_ids, n=bcst.CROWN_VERIFY_ITEMS, rng=None):
        picked = real_draw(question_ids, n, rng)
        env.slices.append(picked)
        return picked

    async def runpod(tid, b, slice_ids, label, repo, revision, original_model, db, decoding=None):
        env.runpod_calls.append(list(slice_ids))
        env.runpod_decodings.append(decoding)
        await env.release.wait()
        return [0.0 if env.disagree else 1.0] * len(slice_ids)

    async def store(tid, b, label, repo, revision, graded, settings, db):
        env.stored.append(label)

    async def claim(t, r, hotkey, benchmark, token, stale_s, db):
        held = env.leases.get((t, r, hotkey, benchmark))
        if held is None or held == token:
            env.leases[(t, r, hotkey, benchmark)] = token
            return True
        return False

    async def renew(t, r, hotkey, benchmark, token, db):
        return env.leases.get((t, r, hotkey, benchmark)) == token

    async def release(t, r, hotkey, benchmark, token, db):
        if env.leases.get((t, r, hotkey, benchmark)) == token:
            del env.leases[(t, r, hotkey, benchmark)]

    async def run_on_lium(j, cfg):
        env.runs.append(cfg)
        return {"job_sha256": runner.job_sha256(job), "generations": {}}

    for name, value in dict(
        _prepare=prepare,
        _status=status,
        _set_status=set_status,
        _all_stored=all_stored,
        grade_results=grade,
        draw_slice=draw,
        runpod_slice_scores=runpod,
        store_vectors=store,
        RUN_ON_LIUM=run_on_lium,
        BUCKET=env.bucket,
    ).items():
        monkeypatch.setattr(lium, name, value)
    monkeypatch.setattr(lium.side_sql, "claim_side_benchmark_lease", claim)
    monkeypatch.setattr(lium.side_sql, "renew_side_benchmark_lease", renew)
    monkeypatch.setattr(lium.side_sql, "release_side_benchmark_lease", release)
    (tmp_path / "key").write_text("x")
    (tmp_path / "key.pub").write_text("y")
    env.environ = {**ENV, "CASCADE_LIUM_SSH_KEY": str(tmp_path / "key")}
    return env


async def test_a_crown_job_s_results_are_graded_and_checked_once_even_across_steps_and_a_restart(finish_env, monkeypatch):
    """The Lium run's own _finish is still on its Runpod slice when the next steps come: no second _finish starts (the
    run is still live in this process), and after a restart that lost the in-memory run the bucket run finds the lease
    taken and does not grade, draw a slice or start Runpod again."""
    from validator.side_tournament import benchmark_jobs

    monkeypatch.setattr(benchmark_jobs, "GRACE_S", 0.05)
    args = ("t1", 3, "org/fin", "org/base", ["maths"], CONFIG)
    assert await lium.crown_benchmarks_step(*args, environ=finish_env.environ) is False
    await asyncio.sleep(0.05)
    assert finish_env.statuses["org/fin"]["status"] == lium.CHECKING_BENCHMARKS
    assert len(finish_env.runpod_calls) == 1 and len(finish_env.slices) == 1
    assert finish_env.statuses["org/fin"]["slice"] == {"maths": finish_env.slices[0]}  # persisted before it is used
    assert finish_env.runpod_decodings == [lium.slice_decoding(finish_env.job, "maths")]  # the box's decoding
    for _ in range(3):  # the next cycles: the run's own check is still going
        assert await lium.crown_benchmarks_step(*args, environ=finish_env.environ) is False
    assert len(finish_env.runpod_calls) == 1 and benchmark_jobs.running("crown-finish:") == []
    lost = dict(benchmark_jobs._JOBS)
    benchmark_jobs._JOBS.clear()  # a restart: the in-memory run is gone, its lease is not
    assert await lium.crown_benchmarks_step(*args, environ=finish_env.environ) is False
    await asyncio.sleep(0.05)
    assert len(finish_env.runpod_calls) == 1 and len(finish_env.slices) == 1  # no second _finish ran
    finish_env.release.set()
    results = await asyncio.gather(*lost.values())
    assert results == [True] and finish_env.stored == ["org/fin"]
    assert finish_env.statuses["org/fin"]["status"] == lium.BENCHMARKS_DONE
    assert not finish_env.leases and len(finish_env.runs) == 1
    assert await lium.crown_benchmarks_step(*args, environ=finish_env.environ) is True


async def test_a_finish_after_a_restart_reuses_the_stored_slice(finish_env):
    """A lease gone stale (the validator stopped mid-check): the next _finish uses the slice already drawn for the job."""
    job = finish_env.job
    slice_ids = {"maths": ["q1", "q2", "q3"]}
    finish_env.statuses["org/fin"] = {
        "job_sha256": runner.job_sha256(job),
        "status": lium.CHECKING_BENCHMARKS,
        "slice": slice_ids,
        "from_lium": True,
    }
    finish_env.release.set()
    bench = (await lium._prepare())[1]
    assert await lium._finish("t1", 3, job, {}, bench, {"job_sha256": runner.job_sha256(job)}, CONFIG) is True
    assert finish_env.runpod_calls == [["q1", "q2", "q3"]] and finish_env.slices == []


async def test_a_held_crown_is_never_overridden_by_a_later_agrees(finish_env):
    job = finish_env.job
    bench = (await lium._prepare())[1]
    finish_env.release.set()
    finish_env.disagree = True
    status = {"job_sha256": runner.job_sha256(job)}
    assert await lium._finish("t1", 3, job, {}, bench, status, CONFIG) is False
    assert finish_env.statuses["org/fin"]["status"] == lium.BENCHMARKS_HELD and not finish_env.stored
    finish_env.disagree = False  # a later run whose slice agrees
    assert await lium._finish("t1", 3, job, {}, bench, status, CONFIG) is False
    assert await lium.resume_from_bucket("t1", 3, "org/fin", "org/base", ["maths"], "x", CONFIG) is False
    assert finish_env.statuses["org/fin"]["status"] == lium.BENCHMARKS_HELD and not finish_env.stored
    finish_env.stored.append("org/fin")  # even with vectors stored (an older run): the step reports held, not done
    assert await lium.crown_benchmarks_step("t1", 3, "org/fin", "org/base", ["maths"], CONFIG, environ={}) is False


async def test_a_hold_written_while_a_check_runs_is_not_replaced_by_its_agrees(finish_env):
    job = finish_env.job
    bench = (await lium._prepare())[1]
    status = {"job_sha256": runner.job_sha256(job)}
    task = asyncio.create_task(lium._finish("t1", 3, job, {}, bench, status, CONFIG))
    await asyncio.sleep(0.01)
    finish_env.statuses["org/fin"] = {**finish_env.statuses["org/fin"], "status": lium.BENCHMARKS_HELD, "reason": "person"}
    finish_env.release.set()
    assert await task is False and not finish_env.stored
    assert finish_env.statuses["org/fin"]["reason"] == "person"


async def test_grading_failures_alert_the_operators_at_the_gate_attempts(step_env, monkeypatch):
    alerts = []

    async def alert(config, message):
        alerts.append(message)

    from validator.side_tournament import gates

    monkeypatch.setattr(gates, "alert_operators", alert)
    status = {}
    for _ in range(bcst.GATE_EVAL_ATTEMPTS + 1):
        status = await lium._count_failure("t1", 3, "org/fin", status, "finish_failures", RuntimeError("x"), CONFIG)
    assert len(alerts) == 1 and "failed 3 times" in alerts[0]


async def test_results_refused_by_our_slice_check_are_held_and_told_once_and_kept_for_a_retry(finish_env, monkeypatch):
    """Review M2: the Runpod slice ran with other settings (an evaluator image that does not read GRPO_EVAL_DECODING).
    Every later step would refuse it the same way: the run is held and the operators told, no loop; a retry checks the
    same results again (no new Lium run, the node kept)."""
    from validator.side_tournament import benchmark_jobs
    from validator.side_tournament import gates

    monkeypatch.setattr(benchmark_jobs, "GRACE_S", 0.5)
    alerts = []

    async def alert(config, message):
        alerts.append(message)

    monkeypatch.setattr(gates, "alert_operators", alert)

    async def refusing(*args, **kwargs):
        finish_env.runpod_calls.append(args[2])
        raise lium.CrownCheckRefused("maths: the Runpod slice did not run with the box's settings")

    monkeypatch.setattr(lium, "runpod_slice_scores", refusing)
    job = finish_env.job
    prefix = lium.bucket_prefix("t1", "org/fin")
    finish_env.bucket.files[prefix + lium.RESULTS_FILE] = json.dumps({"job_sha256": runner.job_sha256(job), "generations": {}})
    checking = {
        "job_sha256": runner.job_sha256(job),
        "status": lium.CHECKING_BENCHMARKS,
        "results_path": prefix + lium.RESULTS_FILE,
        "from_lium": True,
        "lium_executor": "e-good",
    }
    finish_env.statuses["org/fin"] = dict(checking)
    monkeypatch.setattr(lium, "read_bucket_results", lambda path, j: asyncio.sleep(0, {"generations": {}}))
    args = ("t1", 3, "org/fin", "org/base", ["maths"], CONFIG)
    assert await lium.crown_benchmarks_step(*args, environ=finish_env.environ) is False
    held = finish_env.statuses["org/fin"]
    assert held["status"] == lium.BENCHMARKS_HELD and held["results_trusted"] and "box's settings" in held["reason"]
    assert len(alerts) == 1 and "HELD" in alerts[0] and "GRPO_EVAL_DECODING" in alerts[0]
    for _ in range(3):  # no loop: held, nothing runs again, no second alert
        assert await lium.crown_benchmarks_step(*args, environ=finish_env.environ) is False
    assert len(finish_env.runpod_calls) == 1 and len(alerts) == 1 and finish_env.runs == []

    async def rows(tid, db, benchmark=None, round_number=None):
        return [{"hotkey": "org/fin", "details": finish_env.statuses["org/fin"]}]

    dropped = []

    async def drop_shards(tid, hotkey, db):
        dropped.append((tid, hotkey))
        return 1

    monkeypatch.setattr(lium.side_sql, "get_side_benchmarks", rows)
    monkeypatch.setattr(lium.side_sql, "delete_finished_side_eval_shards", drop_shards)
    rentals = lium.MemoryRentals()
    assert await lium.reset_crown_status("t1", 3, None, rentals=rentals) == ["org/fin"]
    # review M1 (f040663b): the refused slice's stored shard rows go, so the retry runs the slice again, not reuses it
    assert dropped == [("t1", lium.VERIFY_LABEL_PREFIX + "org/fin")]
    again = finish_env.statuses["org/fin"]
    assert again["status"] == lium.CHECKING_BENCHMARKS and again["results_path"] == checking["results_path"]
    assert prefix + lium.RESULTS_FILE in finish_env.bucket.files  # not moved aside
    assert not (await rentals.get(lium._crown_pod_name(runner.job_sha256(job))) or {}).get("held_executors")


async def test_a_results_file_that_cannot_be_used_is_held_as_in_doubt_not_trusted(finish_env, monkeypatch):
    """Review L1 (f040663b): only our own check's refusal keeps the results and the node; a results file that cannot be
    used (not this job's, no generations) is held with results_trusted False, so a retry sets it aside."""
    from validator.side_tournament import benchmark_jobs
    from validator.side_tournament import gates

    monkeypatch.setattr(benchmark_jobs, "GRACE_S", 0.5)
    alerts = []

    async def alert(config, message):
        alerts.append(message)

    async def unusable(path, job):
        raise lium.CrownResultsError("the results file is not of this job")

    monkeypatch.setattr(gates, "alert_operators", alert)
    monkeypatch.setattr(lium, "read_bucket_results", unusable)
    job = finish_env.job
    prefix = lium.bucket_prefix("t1", "org/fin")
    finish_env.statuses["org/fin"] = {
        "job_sha256": runner.job_sha256(job),
        "status": lium.CHECKING_BENCHMARKS,
        "results_path": prefix + lium.RESULTS_FILE,
        "from_lium": True,
        "lium_executor": "e-good",
    }
    args = ("t1", 3, "org/fin", "org/base", ["maths"], CONFIG)
    assert await lium.crown_benchmarks_step(*args, environ=finish_env.environ) is False
    held = finish_env.statuses["org/fin"]
    assert held["status"] == lium.BENCHMARKS_HELD and held["results_trusted"] is False
    assert "cannot be used" in held["reason"] and len(alerts) == 1 and "another node" in alerts[0]


async def test_the_crown_job_refuses_an_adapter_repo(monkeypatch):
    """Full weights only: a repo with adapter files never gets a crown job (its safetensors are an adapter's)."""
    monkeypatch.setattr(
        lium, "HUB_FILE_HASHES", lambda repo, revision: {"adapter_config.json": None, "adapter_model.safetensors": None}
    )
    with pytest.raises(lium.CrownResultsError, match="full weights only"):
        await lium.build_job("t1", "org/fin", "org/fin", "a" * 40, "org/base", [])
