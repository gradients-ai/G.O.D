"""The TB2 box runner (ops/tools/benchmarks/tb2_box.py, build plan C8) against a fake box: no box, no network, no Docker."""

import hashlib
import json
import re
import shlex
import subprocess
import sys
from unittest import mock

import pytest

from ops.tools.benchmarks import constants as cst
from ops.tools.benchmarks import tb2
from ops.tools.benchmarks import tb2_box
from ops.tools.benchmarks.common import BenchmarkConfig


def _result(task: str, reward=1.0, exception=None, out_tokens=1000, seconds=100) -> dict:
    return {
        "task_name": task,
        "trial_name": f"{task}__abc",
        "verifier_result": None if reward is None else {"rewards": {"reward": reward}},
        "exception_info": {"exception_type": exception} if exception else None,
        "agent_execution": {
            "started_at": "2026-12-22T00:00:00",
            "finished_at": f"2026-12-22T00:{seconds // 60:02d}:{seconds % 60:02d}",
        },
        "agent_result": {"n_input_tokens": 5000, "n_output_tokens": out_tokens},
    }


class FakeBox:
    """Answers each box step the way the scripts would. outcome(job, task) -> a trial result.json dict, or None (missing)."""

    def __init__(self, gpus=8, pools=True, outcome=None):
        self.gpus, self.pools = gpus, pools
        self.outcome = outcome or (lambda job, task: _result(task))
        self.calls: list[tuple[str, str, dict | None]] = []
        self.jobs: dict[str, dict] = {}
        self.drop_waits = 0
        self.running_waits = 0  # waits that answer "running" before the job exits
        self.dead = False  # the job's process is gone without an exit code
        self.healthy = True

    def kinds(self) -> list[str]:
        return [kind for kind, _, _ in self.calls]

    async def run(self, command, *, timeout_s, env=None):
        kind = re.search(r"TB2BOX (\w+)", command).group(1)
        self.calls.append((kind, command, env))
        ok = lambda out="": tb2_box.BoxResult(0, out)  # noqa: E731
        if kind == "setup":
            return ok(f"noise\nTB2BOX setup\tgpus={self.gpus}\tgpu_name=NVIDIA H200\tdocker_pools={int(self.pools)}\n")
        if kind == "serve":
            return ok("TB2BOX serve\tmodel=x\n")
        if kind == "launch":
            job = re.search(r"--job-name (\S+)", command).group(1)
            tasks = json.loads(re.search(r"\.cfg\.json (\d+) '(\[.*?\])'", command).group(2))
            n = int(re.search(r" -n (\d+) ", command).group(1))
            self.jobs.setdefault(job, {"tasks": tasks, "n": n, "launches": 0})["launches"] += 1
            return ok(f"TB2BOX launch\tjob={job}\n")
        if kind == "wait":
            if self.drop_waits:
                self.drop_waits -= 1
                raise ConnectionError("ssh dropped")
            if self.running_waits:
                self.running_waits -= 1
                return ok("TB2BOX wait\tstate=running\n")
            if self.dead:
                return ok("TB2BOX wait\tstate=dead\n")
            return ok("TB2BOX wait\tstate=exited\texit=0\n")
        if kind == "health":
            return ok("TB2BOX health\tok=1\n") if self.healthy else tb2_box.BoxResult(1, "")
        if kind in ("discard", "stop"):
            return ok(f"TB2BOX {kind}\n")
        raise AssertionError(kind)


class CollectingBox(FakeBox):
    async def run(self, command, *, timeout_s, env=None):
        if command.startswith("python3 -c") and "result.json" in command:
            job = command.rsplit("/", 1)[1].strip()
            self.calls.append(("collect", command, env))
            lines = []
            for task in self.jobs[job]["tasks"]:
                result = self.outcome(job, task)
                if result is not None:
                    lines.append(json.dumps({"trial_dir": f"{task}__abc", "result": result}))
            return tb2_box.BoxResult(0, "\n".join(lines))
        return await super().run(command, timeout_s=timeout_s, env=env)


def _runner(box, **kwargs):
    kwargs.setdefault("wait", {"reconnect_s": 0.0})
    return tb2_box.TB2BoxRunner(box, suite_url="https://bucket/presigned?sig=secret", hf_token="hf_secret", **kwargs)


def test_pool_is_the_87_scored_tasks_without_qemu():
    pool = tb2_box.load_pool()
    assert len(tb2_box.SUITE_TASKS) == tb2_box.SUITE_TASK_COUNT == 89
    assert len(pool) == 87 and not {"qemu-startup", "qemu-alpine-ssh"} & {item.id for item in pool}


def test_a_harbor_031_trial_is_keyed_by_its_bare_task_id():
    """Harbor 0.31 writes task_name "terminal-bench/<task>": the trial is keyed by the bare id the runner asked for, else
    every trial looked missing, counted as infra and scored 0 of 150."""
    real = {
        "task_name": "terminal-bench/adaptive-rejection-sampler",
        "trial_name": "adaptive-rejection-sampler__AbC123",
        "verifier_result": {"rewards": {"reward": 1.0}},
        "agent_result": {"n_input_tokens": 10, "n_output_tokens": 20},
    }
    assert tb2_box.parse_trial(real).task_id == "adaptive-rejection-sampler"
    assert tb2_box.parse_trial({**real, "trial_name": None}).task_id == "adaptive-rejection-sampler"
    line = json.dumps({"trial_dir": "adaptive-rejection-sampler__AbC123", "result": real})
    assert [t.task_id for t in tb2_box.parse_trials(line)] == ["adaptive-rejection-sampler"]


def test_parse_trial_reads_the_c67_extractor_fields():
    trial = tb2_box.parse_trial(_result("fix-git", reward=0.0, exception="AgentTimeoutError", out_tokens=900, seconds=90))
    assert (trial.task_id, trial.reward, trial.exception, trial.agent_sec) == ("fix-git", 0.0, "AgentTimeoutError", 90.0)
    assert trial.score == 0.0 and trial.tok_s == pytest.approx(10.0)
    assert tb2_box.parse_trial(_result("a", reward=1.0, exception="AgentTimeoutError")).score == 1.0  # reward 1 passes
    assert tb2_box.parse_trial(_result("a", reward=None, out_tokens=50)).score == 0.0  # the model ran: a fail
    infra = tb2_box.parse_trial(_result("a", reward=None, exception="EnvironmentStartTimeoutError", out_tokens=0))
    assert infra.infra and infra.score is None


def test_the_box_scripts_are_valid_bash_and_carry_the_c67_pins():
    serve = tb2_box.serve_script("org/m", "abc123", 8, tb2_box.ServeConfig())
    launch = tb2_box.launch_script("tb2-j-r0", ["fix-git", "regex-log"], 9, 900, 8000)
    scripts = [tb2_box.setup_script(), serve, launch, tb2_box.wait_script("j", 60), tb2_box.collect_script("j")]
    assert "timeout" not in tb2_box.wait_script("j", 60)  # a wait never ends a job: it reports its state
    scripts += [tb2_box.health_script(8000), tb2_box.discard_script(["a", "b"]), tb2_box.stop_script(8000)]
    for script in scripts:
        assert subprocess.run(["bash", "-n", "-c", script], capture_output=True).returncode == 0
    setup = tb2_box.setup_script()
    assert "harbor==0.31.0" in setup and "vllm==0.35.0 transformers==5.25.1" in setup and "^3ed3931d7caf6cfb" in setup
    assert '"$TB2_SUITE_URL"' in setup  # the presigned URL comes from the environment, never the command text
    assert "--revision abc123" in serve and "--tool-call-parser qwen3_coder --reasoning-parser qwen3" in serve
    assert "--data-parallel-size 8" in serve and '"tool_calls":\\[{' in serve
    assert "--ak version=0.30.6" in launch and "http://172.17.0.1:8000/v1" in launch
    assert "override_timeout_sec" in launch and '"override_timeout_sec": 900' in launch and '["fix-git", "regex-log"]' in launch


async def test_evaluate_serves_once_runs_all_runs_and_scores_from_the_trial_rewards():
    def outcome(job, task):
        if task == "b":
            return _result(task, reward=0.0, exception="AgentTimeoutError")
        if task == "c" and job.endswith("r1"):
            return _result(task, reward=None, out_tokens=30)  # verifier gave nothing after the model ran: a fail
        return _result(task)

    box = CollectingBox(outcome=outcome)
    runner = _runner(box)
    evaluation = await runner.evaluate("org/m", "rev1", ["a", "b", "c"], 5)
    assert box.kinds().count("setup") == 1 and box.kinds().count("serve") == 1
    assert len(box.jobs) == 5 and {job["n"] for job in box.jobs.values()} == {8 * cst.TB2_TASKS_PER_GPU // 5}
    assert evaluation.runs[0] == [1.0, 0.0, 1.0] and evaluation.runs[1] == [1.0, 0.0, 0.0]
    assert evaluation.task_scores() == [1.0, 0.0, pytest.approx(0.8)]
    assert evaluation.run_score(0) == pytest.approx(2 / 3)
    assert evaluation.tooling["gpu_name"] == "NVIDIA H200" and evaluation.tooling["agent_timeout_s"] == 900
    assert evaluation.median_tok_s() == pytest.approx(10.0)
    # secrets go in env only
    assert all("secret" not in command for _, command, _ in box.calls)
    assert box.calls[0][2] == {"TB2_SUITE_URL": "https://bucket/presigned?sig=secret"}
    assert next(env for kind, _, env in box.calls if kind == "serve") == {"HF_TOKEN": "hf_secret"}
    await runner.evaluate("org/m", "rev1", ["a"], 1)
    assert box.kinds().count("serve") == 1  # same model: not served again
    await runner.evaluate("org/other", "rev9", ["a"], 1)
    assert box.kinds().count("serve") == 2 and box.kinds().count("setup") == 1


async def test_infra_failures_are_rerun_once_then_left_out():
    seen: dict[tuple[str, str], int] = {}

    def outcome(job, task):
        seen[(job, task)] = seen.get((job, task), 0) + 1
        rerun = job.endswith("-rerun")
        if task == "flaky" and not rerun:
            return _result(task, reward=None, exception="EnvironmentStartTimeoutError", out_tokens=0)
        if task == "broken":
            return _result(task, reward=None, exception="NonZeroAgentExitCodeError", out_tokens=None)
        if task == "lost" and not rerun:
            return None  # no result.json at all: counted as infra
        return _result(task)

    box = CollectingBox(outcome=outcome)
    evaluation = await _runner(box).evaluate("org/m", "rev1", ["ok", "flaky", "broken", "lost"], 2)
    reruns = {job: spec for job, spec in box.jobs.items() if job.endswith("-rerun")}
    assert len(reruns) == 2 and all(spec["tasks"] == ["flaky", "broken", "lost"] for spec in reruns.values())
    assert evaluation.runs == [[1.0, 1.0, None, 1.0], [1.0, 1.0, None, 1.0]]
    assert evaluation.task_scores() == [1.0, 1.0, None, 1.0]
    assert evaluation.run_score(0) == 1.0  # over the scored tasks only


async def test_harbor_031_results_are_scored_and_a_job_matching_no_task_raises():
    def harbor_031(job, task):
        return {**_result(task), "task_name": f"terminal-bench/{task}", "trial_name": f"{task}__AbC123"}

    evaluation = await _runner(CollectingBox(outcome=harbor_031)).evaluate("org/m", "rev1", ["a", "b"], 1)
    assert evaluation.runs == [[1.0, 1.0]]  # not 0 of 2 with every trial taken for infra

    def renamed(job, task):
        return {**_result(task), "task_name": f"other-{task}", "trial_name": f"other-{task}__x"}

    with pytest.raises(tb2_box.TB2BoxError, match="no trial matches a requested task id"):
        await _runner(CollectingBox(outcome=renamed)).evaluate("org/m", "rev1", ["a", "b"], 1)


async def test_a_dropped_wait_is_repeated_without_relaunching_the_job():
    box = CollectingBox()
    box.drop_waits = 2
    evaluation = await _runner(box).evaluate("org/m", "rev1", ["a"], 1)
    assert evaluation.runs == [[1.0]]
    assert box.kinds().count("wait") == 3 and all(job["launches"] == 1 for job in box.jobs.values())


async def test_a_long_job_is_waited_for_until_it_exits_with_no_time_limit():
    box = CollectingBox()
    box.running_waits = 50  # far past any cap the job could have had
    evaluation = await _runner(box).evaluate("org/m", "rev1", ["a"], 1)
    assert evaluation.runs == [[1.0]]
    assert box.kinds().count("wait") == 51 and all(job["launches"] == 1 for job in box.jobs.values())


async def test_a_job_whose_process_died_without_an_exit_code_is_dead():
    box = CollectingBox()
    box.dead = True
    with pytest.raises(tb2_box.BoxJobDead, match="died on the box"):
        await _runner(box).evaluate("org/m", "rev1", ["a"], 1)


async def test_a_box_unreachable_for_the_liveness_window_is_dead_but_a_short_drop_is_not():
    now = [0.0]

    async def sleep(seconds):
        now[0] += seconds

    wait = {"reconnect_s": 60.0, "unreachable_s": 1800.0, "clock": lambda: now[0], "sleep": sleep}
    box = CollectingBox()
    box.drop_waits = 10  # 10 minutes unreachable: still alive
    assert (await _runner(box, wait=wait).evaluate("org/m", "rev1", ["a"], 1)).runs == [[1.0]]
    box = CollectingBox()
    box.drop_waits = 100  # 30 minutes in a row: dead
    with pytest.raises(tb2_box.BoxJobDead, match="unreachable"):
        await _runner(box, wait=wait).evaluate("org/m", "rev1", ["a"], 1)


def test_the_background_wait_reports_running_dead_and_exited(tmp_path):
    exit_file, pid_file = tmp_path / "j.exit", tmp_path / "j.pid"

    def state():
        script = tb2_box.background_wait_script(str(exit_file), str(pid_file), 0)
        return subprocess.run(["bash", "-c", script], capture_output=True, text=True).stdout.strip()

    sleeper = subprocess.Popen(["sleep", "30"])
    try:
        pid_file.write_text(str(sleeper.pid))
        assert state() == "TB2BOX wait\tstate=running"
    finally:
        sleeper.kill()
        sleeper.wait()
    assert state() == "TB2BOX wait\tstate=dead"
    exit_file.write_text("0")
    assert state() == "TB2BOX wait\tstate=exited\texit=0"


def test_serving_the_model_already_served_leaves_the_server_running():
    serve = tb2_box.serve_script("org/m", "abc123", 8, tb2_box.ServeConfig())
    keep = serve.index('tb2-vllm.model 2>/dev/null)" = org/m@abc123')
    assert keep < serve.index("kill $(cat /root/tb2-vllm.pid)") and "echo org/m@abc123 > /root/tb2-vllm.model" in serve


def test_the_base_model_s_tokenizer_and_chat_template_are_served_never_the_repo_s(tmp_path):
    """Review H4 (H5 for TB2): the challenger's repo may carry a chat template that adds text to chosen instructions."""
    serve = tb2_box.serve_script("org/m", "abc123", 8, tb2_box.ServeConfig(), original_model="base/model")
    assert subprocess.run(["bash", "-n", "-c", serve], capture_output=True).returncode == 0
    base_dir = "/root/models/base-" + hashlib.sha256(b"base/model").hexdigest()[:16]
    assert "hf download base/model --include 'tokenizer*' --include special_tokens_map.json" in serve
    assert f"--local-dir {base_dir}" in serve
    assert f"--tokenizer {base_dir} --chat-template {base_dir}/{tb2_box.TEMPLATE_FILE}" in serve
    assert "org/m@abc123+tokenizer=base/model" in serve  # a server of the repo's own template is never kept
    assert "--tokenizer" not in tb2_box.serve_script("org/m", "abc123", 8, tb2_box.ServeConfig())

    def template(files: dict) -> tuple[int, str | None]:
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        for name, text in files.items():
            (folder / name).write_text(text)
        code = subprocess.run([sys.executable, "-c", tb2_box._TEMPLATE_PY, str(folder)]).returncode
        out = folder / tb2_box.TEMPLATE_FILE
        return code, out.read_text() if out.exists() else None

    assert template({"chat_template.jinja": "J", "tokenizer_config.json": '{"chat_template": "T"}'}) == (0, "J")
    assert template({"tokenizer_config.json": '{"chat_template": "T"}'}) == (0, "T")
    assert template({"tokenizer_config.json": '{"chat_template": [{"name": "default", "template": "D"}]}'}) == (0, "D")
    assert template({"tokenizer_config.json": "{}"}) == (5, None)  # no template: the serve step fails


def test_the_base_tokenizer_download_asks_the_hf_cli_for_every_pattern():
    """Review f040 H1: with one --include and many values, the hf CLI (huggingface_hub 1.x) took the other values as file
    names and ignored --include, so tokenizer.json and tokenizer_config.json were never fetched."""
    click_testing = pytest.importorskip("click.testing")
    hf_download = pytest.importorskip("huggingface_hub.cli.download")
    hf_app = pytest.importorskip("huggingface_hub.cli.hf").app
    serve = tb2_box.serve_script("org/m", "abc123", 8, tb2_box.ServeConfig(), original_model="base/model")
    line = next(line for line in serve.splitlines() if "hf download base/model" in line)
    args = shlex.split(line.split(">/dev/null")[0])
    args = args[args.index("download") :]
    seen: dict = {}

    def record(**kwargs):
        seen.update(kwargs)
        return "/x"

    with (
        mock.patch.object(hf_download, "snapshot_download", record),
        mock.patch.object(hf_download, "hf_hub_download", lambda **kwargs: pytest.fail(f"a single file download: {kwargs}")),
    ):
        result = click_testing.CliRunner().invoke(hf_app, args)
    assert result.exit_code == 0, result.output
    assert seen["repo_id"] == "base/model" and seen["allow_patterns"] == list(tb2_box.TOKENIZER_FILES)


def test_the_serve_step_fails_when_the_base_tokenizer_files_are_missing(tmp_path):
    def check(*names: str) -> int:
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        for name in names:
            (folder / name).write_text("{}")
        return subprocess.run([sys.executable, "-c", tb2_box._TOKENIZER_CHECK_PY, str(folder)], capture_output=True).returncode

    assert check("tokenizer_config.json", "tokenizer.json") == 0
    assert check("tokenizer_config.json", "tokenizer.model") == 0
    assert check("tokenizer_config.json", "vocab.json", "merges.txt") == 0
    assert check("tokenizer_config.json", "qwen.tiktoken") == 0
    assert check("special_tokens_map.json", "vocab.json", "merges.txt", "config.json") == 6  # what the old flag fetched
    assert check("tokenizer.json") == 6
    assert check("tokenizer_config.json", "vocab.json") == 6
    assert check() == 6
    assert subprocess.run([sys.executable, "-c", tb2_box._TOKENIZER_CHECK_PY, str(tmp_path / "none")]).returncode == 6
    serve = tb2_box.serve_script("org/m", "abc123", 8, tb2_box.ServeConfig(), original_model="base/model")
    assert serve.index("tokenizer files missing") < serve.index("vllm serve")


async def test_the_runner_serves_with_the_original_model_it_is_given():
    box = CollectingBox()
    runner = _runner(box, original_model="base/model")
    await runner.evaluate("org/m", "rev1", ["a"], 1)
    serves = [command for kind, command, _ in box.calls if kind == "serve"]
    assert serves and all("--tokenizer /root/models/base-" in command for command in serves)
    assert runner.tooling()["tokenizer"] == "base/model"


async def test_job_names_are_deterministic_so_a_restart_collects_the_same_jobs():
    a = tb2_box.job_name("org/m", "rev1", ["b", "a"], 900, 0)
    assert a == tb2_box.job_name("org/m", "rev1", ["a", "b"], 900, 0)
    assert a != tb2_box.job_name("org/m", "rev2", ["a", "b"], 900, 0) != tb2_box.job_name("org/m", "rev1", ["a", "b"], 1800, 0)
    assert tb2_box.job_name("org/m", "rev1", ["a"], 900, 1, rerun=True).endswith("-r1-rerun")


async def test_a_server_that_died_discards_the_runs_and_raises():
    box = CollectingBox()
    box.healthy = False
    runner = _runner(box)
    with pytest.raises(tb2_box.TB2BoxError, match="health"):
        await runner.evaluate("org/m", "rev1", ["a"], 2)
    discard = next(command for kind, command, _ in box.calls if kind == "discard")
    assert all(job in discard for job in box.jobs)
    box.healthy = True
    await runner.evaluate("org/m", "rev1", ["a"], 2)
    assert box.kinds().count("serve") == 2  # served again after the crash


async def test_setup_refuses_docker_without_address_pools_at_high_concurrency():
    with pytest.raises(tb2_box.TB2BoxError, match="default-address-pools"):
        await _runner(CollectingBox(gpus=8, pools=False)).prepare()
    assert (await _runner(CollectingBox(gpus=4, pools=False)).prepare())["gpus"] == 4  # 24 trials: no pools needed
    with pytest.raises(tb2_box.TB2BoxError, match="no GPU"):
        await _runner(CollectingBox(gpus=0)).prepare()


async def test_a_failing_step_raises_with_its_output():
    class Broken(CollectingBox):
        async def run(self, command, *, timeout_s, env=None):
            if "TB2BOX setup" in command:
                return tb2_box.BoxResult(3, "NET FAIL https://nodejs.org/dist/...")
            return await super().run(command, timeout_s=timeout_s, env=env)

    with pytest.raises(tb2_box.TB2BoxError, match="setup exited 3: NET FAIL"):
        await _runner(Broken()).evaluate("org/m", "rev1", ["a"], 1)


async def test_run_task_is_the_common_tb2_runner_interface():
    box = CollectingBox(outcome=lambda job, task: _result(task, reward=1.0 if job.endswith(("r0", "r2")) else 0.0))
    cfg = BenchmarkConfig(tb2_runner=_runner(box), tb2_runs=3)
    assert await tb2.run("org/m", tb2.load_items(["a"]), cfg) == [pytest.approx(2 / 3)]
    await cfg.tb2_runner.close()
    assert box.kinds()[-1] == "stop"


def test_the_background_wait_reports_a_plain_progress_counter(tmp_path):
    exit_file, pid_file = tmp_path / "j.exit", tmp_path / "j.pid"
    script = tb2_box.background_wait_script(str(exit_file), str(pid_file), 0, progress_cmd="printf '4\\t2\\nx=y'")
    sleeper = subprocess.Popen(["sleep", "30"])
    try:
        pid_file.write_text(str(sleeper.pid))
        out = subprocess.run(["bash", "-c", script], capture_output=True, text=True).stdout.strip()
    finally:
        sleeper.kill()
        sleeper.wait()
    assert out == "TB2BOX wait\tstate=running\tprogress=42xy"  # no tab, newline or '=' from the box gets through
    assert tb2_box.TB2_PROGRESS_CMD in tb2_box.wait_script("j", 60)


async def test_each_running_wait_reports_the_box_s_progress():
    seen = []

    class Progressing(CollectingBox):
        async def run(self, command, *, timeout_s, env=None):
            if "TB2BOX wait" in command and self.running_waits:
                self.calls.append(("wait", command, env))
                self.running_waits -= 1
                return tb2_box.BoxResult(0, f"TB2BOX wait\tstate=running\tprogress={3 - self.running_waits}\n")
            return await super().run(command, timeout_s=timeout_s, env=env)

    async def on_progress(value):
        seen.append(value)
        if value == "2":
            raise RuntimeError("database down")  # recording progress never breaks the wait

    box = Progressing()
    box.running_waits = 3
    runner = _runner(box, wait={"reconnect_s": 0.0, "on_progress": on_progress})
    assert (await runner.evaluate("org/m", "rev1", ["a"], 1)).runs == [[1.0]]
    assert seen == ["1", "2", "3"]


async def test_a_dropped_ssh_call_on_a_repeatable_step_is_tried_again():
    class Flaky(CollectingBox):
        drops = {"collect": 2, "health": 1}

        async def run(self, command, *, timeout_s, env=None):
            kind = "collect" if command.startswith("python3 -c") else re.search(r"TB2BOX (\w+)", command).group(1)
            if Flaky.drops.get(kind):
                Flaky.drops[kind] -= 1
                raise ConnectionError("ssh dropped")
            return await super().run(command, timeout_s=timeout_s, env=env)

    box = Flaky()
    assert (await _runner(box).evaluate("org/m", "rev1", ["a"], 1)).runs == [[1.0]]
    assert Flaky.drops == {"collect": 0, "health": 0}
