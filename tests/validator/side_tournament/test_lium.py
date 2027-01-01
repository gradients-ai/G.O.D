"""The Cascade crown on Lium (validator/side_tournament/lium.py) and the public runner (ops/tools/benchmarks/cascade_runner.py).

HTTP is mocked (httpx.MockTransport), the node is a fake box, the bucket and DB are in memory.
- The price limit: a node over CASCADE_LIUM_MAX_USD_PER_HOUR is never rented; no key, limit or spend alert: the final
  parks (awaiting_benchmarks). CASCADE_LIUM_MAX_USD is a spend alert, never a stop.
- No wall-clock limit: a run is waited for until the runner exits; the node is deleted when the run finished (done or
  failed) or is dead (its process gone, the node unreachable), not when the validator is cancelled (re-attached by name).
- The runner hashes the weights before generating. Samples: 16 for AIME, BeyondAIME, LCB; 4 for IFEval, MMLU-Pro, IFBench.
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

    async def run(self, script, timeout_s=0, env=None):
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
    assert bcst.CROWN_SAMPLES_PER_ITEM == {"maths": 16, "beyond_aime": 16, "lcb": 16, "ifeval": 4, "mmlu_pro": 4, "ifbench": 4}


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
        async def run(self, script, timeout_s=0, env=None):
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


async def test_watch_spend_alerts_each_multiple_once_and_never_stops_the_rental(tmp_path, monkeypatch):
    alerts, now = [], [0.0]

    async def alert(cfg, message):
        alerts.append(message)

    async def sleep(seconds):
        now[0] += seconds
        if now[0] > 3600 * 25:
            raise asyncio.CancelledError  # the rental ends (its run finished): the watch is cancelled

    monkeypatch.setattr(lium, "alert_operators", alert)
    cfg = _cfg(tmp_path)  # alert every $100
    with pytest.raises(asyncio.CancelledError):
        await lium.watch_spend(cfg, "pod1", "crown", 10.0, 0.0, check_s=600, clock=lambda: now[0], sleep=sleep)
    assert len(alerts) == 2 and "past 1 x" in alerts[0] and "past 2 x" in alerts[1]
    assert "keeps running" in alerts[0]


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
    monkeypatch.setattr(lium, "_FAILED_RUNS", {})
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
    for _ in range(lium.LIUM_ATTEMPTS):
        assert await lium.crown_benchmarks_step(*args, environ=env) is False
    assert len(step_env.runs) == lium.LIUM_ATTEMPTS
    assert "org/fin" not in step_env.statuses
    assert await lium.crown_benchmarks_step(*args, environ=env) is False
    assert step_env.statuses["org/fin"]["status"] == lium.AWAITING_BENCHMARKS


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


# ---- Terminal-Bench 2 on Lium (lium.LiumTB2Runner: gates.tb2_runner when no TB2_RUNNER is set)

SUITE_URL = "https://content.example.org/tb2/suite.tar.gz"


class FakeTB2BoxRunner:
    """Stands in for tb2_box.TB2BoxRunner (its own tests drive a fake box): records what the Lium runner gives it."""

    made: list = []
    fail = False

    def __init__(self, box, suite_url, hf_token=None, wait=None):
        self.box, self.suite_url, self.hf_token, self.wait = box, suite_url, hf_token, wait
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
    monkeypatch.setattr(lium, "tb2_runner_from_env", lambda environ=None: sentinel)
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
    assert made.suite_url == SUITE_URL and made.hf_token is None and made.wait == WAIT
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
    live = {"id": "pod9", "pod_name": lium.tb2_pod_name("org/fin", "r1"), "status": "RUNNING", "ssh_connect_cmd": "ssh root@h"}
    runner_ = lium.LiumTB2Runner(_cfg(tmp_path), SUITE_URL, _client([_executor("e", 1.0)], calls, pods=[live]), lambda *a: 0, 0)
    await runner_.evaluate("org/fin", "r1", ["task-a"], 1)
    assert not [c for c in calls if c[0] == "POST"] and ("DELETE", "/api/pods/pod9") in calls


def test_the_crown_job_has_no_generation_time_limit():
    assert _job().generation_timeout_s is None
    assert "generation_timeout_s" not in Path(lium.__file__).read_text()
