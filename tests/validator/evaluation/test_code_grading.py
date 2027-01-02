"""Code tasks split in two: generation on the pod (generate only), grading by the code grader outside it.

Nothing here needs docker, a GPU or network: the grader's docker CLI is a fake script, the pod's dispatch and the
object store are replaced, and grading runs in this process or, for the end-to-end case, in a network namespace
(`unshare -rn`, skipped where it cannot be made) standing in for the `--network none` container.
"""

import asyncio
import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import core.constants as core_cst
import core.constants.docker as docker_cst
import validator.evaluation.constants as vcst
from core.models.dataset_models import FileFormat
from core.models.dataset_models import GrpoDatasetType
from core.models.payload_models import EvaluationResultText
from core.models.reward_models import RewardFunction
from validator.evaluation import code_grader
from validator.evaluation import code_grading
from validator.evaluation import docker_evaluation
from validator.evaluation import local_evaluation
from validator.evaluation.errors import EVALUATION_ERROR_RESULT_KEY
from validator.evaluation.errors import EvaluationInfraError
from validator.evaluation.errors import RepoEvaluationFailed
from validator.evaluation.evaluators import code_grading as grading_entrypoint
from validator.evaluation.evaluators import grpo_absolute
from validator.evaluation.evaluators import quant
from validator.evaluation.grpo_generation import GrpoGenerationFailure
from validator.evaluation.grpo_generation import GrpoGenerationOutput
from validator.evaluation.grpo_generation import GrpoSample
from validator.evaluation.grpo_generation import generation_settings
from validator.evaluation.grpo_generation import rows_from_records
from validator.evaluation.grpo_generation import sample_seed
from validator.evaluation.grpo_generation import self_test_rows
from validator.evaluation.grpo_rewards import GradingFailed
from validator.evaluation.grpo_rewards import grade_in_workers
from validator.evaluation.grpo_rewards import load_reward_functions
from validator.tasks.rewards.code_tests import PARALLEL_ENV as CODE_PARALLEL_ENV
from validator.tasks.rewards.code_tests import REQUIRE_ISOLATION_ENV as CODE_REQUIRE_ISOLATION_ENV
from validator.tasks.rewards.code_tests import code_tests_reward_function


REPO_ROOT = Path(__file__).resolve().parents[3]
BASE = "org/base"
REPO = "org/repo"
OTHER = "org/other"
SEED_KEY = "task-1"
FENCE = chr(96) * 3
# 1.0 when the completion holds the row's expected output (a stand-in for the code reward that runs no program).
EXPECTED_FN = """def expected_reward(completions, extra_data=None, **kwargs):
    import json
    scores = []
    for completion, item in zip(completions, extra_data or [None] * len(completions)):
        if isinstance(item, str):
            item = json.loads(item)
        tests = item.get("tests") if isinstance(item, dict) else None
        scores.append(1.0 if tests and str(tests[0]["output"]).strip() in completion else 0.0)
    return scores
"""
RECORDS = [
    {"prompt": "Double it.", "extra_data": json.dumps({"task_id": "c:0", "tests": [{"input": "2", "output": "4"}]})},
    {"prompt": "Triple it.", "extra_data": json.dumps({"task_id": "c:1", "tests": [{"input": "2", "output": "6"}]})},
]


def _dataset_type(*sources: str) -> GrpoDatasetType:
    return GrpoDatasetType(
        field_prompt="prompt",
        extra_column="extra_data",
        system_prompt="Write a program.",
        reward_functions=[RewardFunction(reward_func=source, reward_weight=1.0) for source in sources],
    )


def _code_dataset_type() -> GrpoDatasetType:
    return GrpoDatasetType(field_prompt="prompt", extra_column="extra_data", reward_functions=[code_tests_reward_function()])


def _program(code: str) -> str:
    return f"{FENCE}python\n{code}\n{FENCE}"


def _output(samples) -> GrpoGenerationOutput:
    return GrpoGenerationOutput(
        is_finetune=True, chat_template_sha256="c" * 64, prompt_opens_reasoning=[False] * len(samples), samples=samples
    )


# Row 0: 3 of 4 right, one capped while still reasoning with the right number in it; row 1: 1 of 4, one looped.
SAMPLES = [
    [
        GrpoSample(text="<think>hmm</think>prints 4", capped=False, n_tokens=7),
        GrpoSample(text="<think>a</think><think>b</think>prints 4", capped=False),
        GrpoSample(text="<think>still 4", capped=True),
        GrpoSample(text="prints 5", capped=False),
    ],
    [
        GrpoSample(text="<think>x</think>prints 6", capped=False),
        GrpoSample(text="<think>x</think>prints 7", capped=False),
        GrpoSample(text="<think>6 6 6</think>prints 6", capped=False, looped=True),
        GrpoSample(text="<think>x</think>", capped=False),
    ],
]


class Recorder:
    def __init__(self, outcome):
        self.outcome = outcome
        self.jobs = []

    def __call__(self, job):
        self.jobs.append(job)
        return self.outcome


def _rows(dataset_type, records=RECORDS):
    return rows_from_records(records, dataset_type)


def _in_process_grading(monkeypatch):
    def grade(functions, rows, chunks, processes, timeout_seconds=None):
        return grade_in_workers(functions, rows, chunks, processes=0)

    monkeypatch.setattr(grpo_absolute, "grade_in_workers", grade)
    monkeypatch.setattr(grading_entrypoint, "grade_in_workers", grade)


def _generation_entry(dataset_type, outcome=None, repo=REPO):
    rows = _rows(dataset_type)
    entry = grpo_absolute.generate_repo(repo, BASE, rows, dataset_type, SEED_KEY, Recorder(outcome or _output(SAMPLES)))
    return entry, rows


def _job(dataset_type, entry, rows, repo=REPO, cpus=4):
    return code_grading.CodeGradingJob(
        repo=repo,
        dataset_type=dataset_type,
        rows=rows,
        generation=code_grading.decode_generation(entry),
        cpus=cpus,
        grading_timeout_seconds=600,
    )


# --- the pod: generate only ---------------------------------------------------------------------------------------


def test_a_generate_only_entry_holds_each_samples_answer_flags_and_seed_and_no_reasoning():
    dataset_type = _dataset_type(EXPECTED_FN)
    entry, rows = _generation_entry(dataset_type)

    assert set(entry) == {code_grading.CODE_GENERATION_RESULT_KEY}
    generation = code_grading.decode_generation(entry)
    assert generation.repo == REPO and generation.seed_key == SEED_KEY
    assert generation.chat_template_sha256 == "c" * 64
    assert generation.prompts_sha256 == code_grading.prompts_sha256([row.prompt for row in rows])
    first = generation.samples[0]
    assert [sample.answer for sample in first] == ["prints 4", "prints 4", "<think>still 4", "prints 5"]
    assert [sample.closed_reasoning for sample in first] == [True, True, False, False]
    assert first[0].n_tokens == 7 and first[2].capped
    assert all("hmm" not in sample.answer for sample in first)
    # A looped sample scores 0 unread: its text is not kept.
    assert generation.samples[1][2].looped and generation.samples[1][2].answer == ""
    assert [[sample.seed for sample in row] for row in generation.samples] == [
        [sample_seed(SEED_KEY, i, j) for j in range(4)] for i in range(2)
    ]


@pytest.mark.parametrize(
    "failure, expected",
    [
        (GrpoGenerationFailure(error="not a model", evaluation_error=False), "not a model"),
        (GrpoGenerationFailure(error="hub down", evaluation_error=True), {EVALUATION_ERROR_RESULT_KEY: "hub down"}),
    ],
)
def test_a_generate_only_failure_keeps_whose_fault_it_was(failure, expected):
    entry, _ = _generation_entry(_dataset_type(EXPECTED_FN), outcome=failure)
    assert entry == expected


def test_a_generate_only_run_with_the_wrong_sample_count_is_an_evaluation_error():
    entry, _ = _generation_entry(_dataset_type(EXPECTED_FN), outcome=_output([SAMPLES[0][:3], SAMPLES[1]]))
    assert EVALUATION_ERROR_RESULT_KEY in entry


def test_the_graded_generation_is_what_the_pod_would_have_written(monkeypatch):
    """Same scores, vector, report and eval-set fingerprint as grading on the pod from the same samples."""
    _in_process_grading(monkeypatch)
    dataset_type = _dataset_type(EXPECTED_FN)
    rows = _rows(dataset_type)
    loaded = load_reward_functions(dataset_type.reward_functions, self_test_rows(rows))

    def grade(chunks):
        return grade_in_workers(dataset_type.reward_functions, self_test_rows(rows), chunks, processes=0)

    on_pod = grpo_absolute.evaluate_repo(REPO, BASE, rows, dataset_type, loaded, SEED_KEY, Recorder(_output(SAMPLES)), grade)
    entry, _ = _generation_entry(dataset_type)
    graded = grading_entrypoint.grade_job(_job(dataset_type, entry, rows))

    assert graded.evaluation_error is None
    assert graded.result == on_pod
    assert graded.result["per_example_losses"] == pytest.approx([1 - 3 / 4, 1 - 1 / 4])
    assert graded.result["grpo"]["capped_while_thinking_rate"] == pytest.approx(1 / 8)
    assert graded.result["grpo"]["loop_rate"] == pytest.approx(1 / 8)


def _run_main(monkeypatch, tmp_path, dataset_type, records, generate):
    dataset = tmp_path / "prompts.json"
    dataset.write_text(json.dumps(records))
    monkeypatch.setattr(quant, "CONTAINER_EVAL_RESULTS_PATH", str(tmp_path / "results.json"))
    monkeypatch.setattr(grpo_absolute, "record_base_model_params", lambda model: None)
    monkeypatch.setattr(grpo_absolute, "generate_in_subprocess", generate)
    monkeypatch.setenv("DATASET", str(dataset))
    monkeypatch.setenv("ORIGINAL_MODEL", BASE)
    monkeypatch.setenv("DATASET_TYPE", dataset_type.model_dump_json())
    monkeypatch.setenv("FILE_FORMAT", "json")
    monkeypatch.setenv("MODELS", f"{REPO},{OTHER}")
    monkeypatch.setenv(core_cst.GRPO_EVAL_SEED_KEY_ENV, SEED_KEY)
    monkeypatch.setenv(core_cst.GRPO_GENERATE_ONLY_ENV, "1")
    grpo_absolute.main()
    return json.loads((tmp_path / "results.json").read_text())


def test_the_pod_generates_from_the_prompt_only_file_and_runs_no_reward_function(monkeypatch, tmp_path):
    dataset_type = _code_dataset_type()
    records, pod_type = code_grading.generation_records(_rows(dataset_type), dataset_type)

    def no_grading(*_args, **_kwargs):
        raise AssertionError("a reward function ran on the pod")

    monkeypatch.setattr(grpo_absolute, "grade_in_workers", no_grading)
    monkeypatch.setattr(grpo_absolute, "self_test", no_grading)
    generate = Recorder(_output(SAMPLES))

    results = _run_main(monkeypatch, tmp_path, pod_type, records, generate)

    assert [job.repo for job in generate.jobs] == [REPO, OTHER]
    assert [job.prompts for job in generate.jobs][0] == ["Double it.", "Triple it."]
    assert all(code_grading.is_generation_entry(results[repo]) for repo in (REPO, OTHER))


def test_the_pod_file_has_the_prompts_alone_and_the_pod_reads_no_extra_column():
    dataset_type = _code_dataset_type()
    records, pod_type = code_grading.generation_records(_rows(dataset_type), dataset_type)

    assert records == [{"prompt": "Double it."}, {"prompt": "Triple it."}]
    assert "tests" not in json.dumps(records) and '"output"' not in json.dumps(records)
    assert pod_type.extra_column is None
    assert pod_type.reward_functions == dataset_type.reward_functions
    assert [row.prompt for row in rows_from_records(records, pod_type)] == ["Double it.", "Triple it."]


# --- the generation's checks --------------------------------------------------------------------------------------


def test_a_generation_of_another_repo_other_rows_or_other_seeds_is_refused():
    dataset_type = _dataset_type(EXPECTED_FN)
    entry, rows = _generation_entry(dataset_type)
    generation = code_grading.decode_generation(entry)

    with pytest.raises(code_grading.CodeGenerationError, match="not org/other"):
        code_grading.check_generation(generation, OTHER, rows)
    with pytest.raises(code_grading.CodeGenerationError, match="test rows"):
        code_grading.check_generation(generation, REPO, list(reversed(rows)))
    reseeded = generation.model_copy(update={"seed_key": "another-task"})
    with pytest.raises(code_grading.CodeGenerationError, match="wrong seed"):
        code_grading.check_generation(reseeded, REPO, rows)
    short = generation.model_copy(update={"samples": [generation.samples[0][:3], generation.samples[1]]})
    with pytest.raises(code_grading.CodeGenerationError, match="3 samples"):
        code_grading.check_generation(short, REPO, rows)


def test_the_answer_size_cap_grows_with_a_higher_token_cap():
    dataset_type = _dataset_type(EXPECTED_FN)
    entry, rows = _generation_entry(dataset_type)
    generation = code_grading.decode_generation(entry)
    long_answer = "x" * (code_grading.MAX_ANSWER_CHARS + 1)
    samples = [[row[0].model_copy(update={"answer": long_answer}), *row[1:]] for row in generation.samples]
    over = generation.model_copy(update={"samples": samples})
    with pytest.raises(code_grading.CodeGenerationError, match="size cap"):
        code_grading.check_generation(over, REPO, rows)
    higher = over.model_copy(update={"settings": over.settings.model_copy(update={"max_new_tokens": 81_920})})
    code_grading.check_generation(higher, REPO, rows)  # 64 characters per token of its own cap


def test_grpo_eval_decoding_sets_only_the_decoding_fields(monkeypatch):
    monkeypatch.delenv(docker_cst.GRPO_EVAL_DECODING_ENV, raising=False)
    assert grpo_absolute.eval_settings() == generation_settings()
    monkeypatch.setenv(docker_cst.GRPO_EVAL_DECODING_ENV, json.dumps({"samples_per_prompt": 8, "max_new_tokens": 65_536}))
    assert grpo_absolute.eval_settings() == generation_settings().model_copy(
        update={"samples_per_prompt": 8, "max_new_tokens": 65_536}
    )
    monkeypatch.setenv(docker_cst.GRPO_EVAL_DECODING_ENV, json.dumps({"loop_stop": None}))
    with pytest.raises(ValueError):
        grpo_absolute.eval_settings()


@pytest.mark.parametrize(
    "entry", [{code_grading.CODE_GENERATION_RESULT_KEY: "not base64!"}, {code_grading.CODE_GENERATION_RESULT_KEY: "aGVsbG8="}]
)
def test_an_unreadable_generation_is_refused(entry):
    with pytest.raises(code_grading.CodeGenerationError):
        code_grading.decode_generation(entry)


def test_the_grading_bound_scales_with_the_cpus_and_never_drops_under_the_pods():
    assert code_grading.grading_timeout_seconds(2000, 48) == 625
    assert code_grading.grading_timeout_seconds(2000, 16) == 1875
    assert code_grading.grading_timeout_seconds(8, 64) == vcst.GRPO_EVAL_GRADING_TIMEOUT_SECONDS


# --- the grader's entrypoint --------------------------------------------------------------------------------------


def test_the_grader_requires_isolation_and_shares_its_cpus_out(monkeypatch):
    monkeypatch.delenv(CODE_REQUIRE_ISOLATION_ENV, raising=False)
    seen = []

    def grade(functions, rows, chunks, processes, timeout_seconds=None):
        seen.append((os.environ.get(CODE_REQUIRE_ISOLATION_ENV), os.environ.get(CODE_PARALLEL_ENV), processes, timeout_seconds))
        return grade_in_workers(functions, rows, chunks, processes=0)

    monkeypatch.setattr(grpo_absolute, "grade_in_workers", grade)
    monkeypatch.setattr(grading_entrypoint, "grade_in_workers", grade)
    dataset_type = _dataset_type(EXPECTED_FN)
    entry, rows = _generation_entry(dataset_type)

    output = grading_entrypoint.grade_job(_job(dataset_type, entry, rows, cpus=24))

    assert output.result is not None
    # The self-test first (one worker), then the one chunk: one worker running all 24 CPUs' programs, bounded by the job.
    assert seen[0][0] == "1" and seen[0][2] == 1
    assert seen[-1] == ("1", "24", 1, 600)


RAISES_FN = """def picky(completions, **kwargs):
    if any("prints" in c for c in completions):
        raise ValueError("cannot grade this")
    return [1.0 for _ in completions]
"""


@pytest.mark.parametrize(
    "source, message",
    [
        ("def broken(completions, **kwargs):\n    raise RuntimeError('no')\n", "self-test failed"),
        (RAISES_FN, "task reward function failed"),
    ],
)
def test_every_grading_failure_is_an_evaluation_error(monkeypatch, source, message):
    _in_process_grading(monkeypatch)
    dataset_type = _dataset_type(source)
    entry, rows = _generation_entry(dataset_type)

    output = grading_entrypoint.grade_job(_job(dataset_type, entry, rows))

    assert output.result is None and message in output.evaluation_error


def test_a_grading_timeout_is_an_evaluation_error(monkeypatch):
    _in_process_grading(monkeypatch)

    def timed_out(*_args, **_kwargs):
        raise GradingFailed("grading 1 chunks ran past 600 s; the workers were killed")

    monkeypatch.setattr(grading_entrypoint, "grade_in_workers", timed_out)
    dataset_type = _dataset_type(EXPECTED_FN)
    entry, rows = _generation_entry(dataset_type)

    output = grading_entrypoint.grade_job(_job(dataset_type, entry, rows))

    assert output.result is None and "ran past" in output.evaluation_error


def test_the_grader_refuses_to_run_unless_it_can_drop_programs_to_nobody(monkeypatch):
    monkeypatch.setattr(grading_entrypoint.os, "geteuid", lambda: 1000)
    with pytest.raises(grading_entrypoint.GraderPreflightFailed, match="not root"):
        grading_entrypoint.preflight()


def test_the_grader_writes_only_its_output_on_stdout(tmp_path):
    """A reward function printing, and the logs, go to stderr: stdout is the output alone."""
    printing = EXPECTED_FN.replace("    scores = []\n", "    print('noise from the reward')\n    scores = []\n")
    dataset_type = _dataset_type(printing)
    entry, rows = _generation_entry(dataset_type)
    job = _job(dataset_type, entry, rows)
    script = (
        "import logging, sys\n"
        "from validator.evaluation.evaluators import code_grading as m\n"
        "m.preflight = lambda: None\n"
        "logging.basicConfig(level=logging.INFO, stream=sys.stderr)\n"
        "m.main()\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script], input=job.model_dump_json(), capture_output=True, text=True, cwd=REPO_ROOT, timeout=300
    )

    assert done.returncode == 0, done.stderr[-2000:]
    output = code_grading.CodeGradingOutput.model_validate_json(done.stdout)
    assert output.result is not None and output.result["eval_loss"] == pytest.approx(0.5)
    assert "noise from the reward" in done.stderr


def _netns_works() -> bool:
    return shutil.which("unshare") is not None and subprocess.run(["unshare", "-rn", "true"], capture_output=True).returncode == 0


@pytest.mark.skipif("not _netns_works()")
def test_the_grader_grades_real_programs_where_the_only_network_is_none(tmp_path):
    """The grading container stood in for by a network namespace with no up interface, and no unshare on PATH for the
    programs: the isolation check passes through the grader's own namespace, and the programs' results are scored."""
    dataset_type = _code_dataset_type()
    samples = [
        [GrpoSample(text=f"<think>x</think>{_program('print(int(input()) * 2)')}", capped=False)] * 2
        + [GrpoSample(text=_program("print(5)"), capped=False)] * 2,
        [GrpoSample(text=f"</think>{_program('print(int(input()) * 3)')}", capped=False)] * 4,
    ]
    entry, rows = _generation_entry(dataset_type, outcome=_output(samples))
    job = _job(dataset_type, entry, rows, cpus=2)
    empty = tmp_path / "bin"
    empty.mkdir()
    script = textwrap.dedent(
        f"""
        import os, sys
        os.environ["PATH"] = {str(empty)!r}
        from validator.evaluation.code_grading import CodeGradingJob
        from validator.evaluation.evaluators import code_grading as m
        job = CodeGradingJob.model_validate_json(sys.stdin.read())
        print(m.grade_job(job).model_dump_json())
        """
    )
    done = subprocess.run(
        ["unshare", "-rn", sys.executable, "-c", script],
        input=job.model_dump_json(),
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=600,
    )

    assert done.returncode == 0, done.stderr[-2000:]
    output = code_grading.CodeGradingOutput.model_validate_json(done.stdout.strip().splitlines()[-1])
    assert output.evaluation_error is None, output.evaluation_error
    assert output.result["per_example_losses"] == pytest.approx([0.5, 0.0])


def test_the_grader_refuses_real_programs_where_the_network_is_reachable(tmp_path):
    """The control: the same job on this host (which has network), no unshare for the programs, is an evaluation error."""
    import socket

    if not [name for _, name in socket.if_nameindex() if name != "lo"]:
        pytest.skip("this host has no network interface")
    dataset_type = _code_dataset_type()
    samples = [[GrpoSample(text=_program("print(4)"), capped=False)] * 4] * 2
    entry, rows = _generation_entry(dataset_type, outcome=_output(samples))
    job = _job(dataset_type, entry, rows, cpus=2)
    empty = tmp_path / "bin"
    empty.mkdir()
    script = textwrap.dedent(
        f"""
        import os, sys
        os.environ["PATH"] = {str(empty)!r}
        from validator.evaluation.code_grading import CodeGradingJob
        from validator.evaluation.evaluators import code_grading as m
        print(m.grade_job(CodeGradingJob.model_validate_json(sys.stdin.read())).model_dump_json())
        """
    )
    done = subprocess.run(
        [sys.executable, "-c", script], input=job.model_dump_json(), capture_output=True, text=True, cwd=REPO_ROOT, timeout=600
    )

    output = code_grading.CodeGradingOutput.model_validate_json(done.stdout.strip().splitlines()[-1])
    assert output.result is None and "can reach the network" in output.evaluation_error


# --- the runner -----------------------------------------------------------------------------------------------------

FAKE_DOCKER = """#!{python}
import json, os, sys, time
log = os.environ["FAKE_DOCKER_LOG"]
with open(log, "a") as f:
    f.write(json.dumps({{"argv": sys.argv[1:], "docker_host": os.environ.get("DOCKER_HOST")}}) + "\\n")
if sys.argv[1] == "rm":
    sys.exit(0)
mode = os.environ.get("FAKE_DOCKER_MODE", "ok")
job = json.loads(sys.stdin.read())
if mode == "ok":
    print(json.dumps({{"result": {{"repo": job["repo"], "rows": len(job["rows"])}}}}))
elif mode == "error":
    print(json.dumps({{"evaluation_error": "isolation check failed"}}))
elif mode == "crash":
    sys.stderr.write("boom")
    sys.exit(3)
elif mode == "garbage":
    print("not json")
elif mode == "hang":
    time.sleep(60)
"""


@pytest.fixture
def fake_docker(tmp_path, monkeypatch):
    binary = tmp_path / "docker"
    binary.write_text(FAKE_DOCKER.format(python=sys.executable))
    binary.chmod(0o755)
    log = tmp_path / "docker.log"
    monkeypatch.setenv("FAKE_DOCKER_LOG", str(log))
    code_grader._SLOTS.clear()

    def calls():
        return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

    return str(binary), calls


def _runner(binary, **kwargs):
    return code_grader.DockerNetworkNoneRunner(cpus=48, image="grader:test", docker_binary=binary, **kwargs)


def _small_job():
    dataset_type = _dataset_type(EXPECTED_FN)
    entry, rows = _generation_entry(dataset_type)
    return _job(dataset_type, entry, rows, cpus=48)


def test_the_container_has_no_network_runs_as_root_with_few_capabilities_and_gets_the_job_on_stdin(fake_docker, monkeypatch):
    binary, calls = fake_docker
    job = _small_job()

    output = asyncio.run(_runner(binary, docker_host="ssh://grader@10.0.0.5", memory="96g").grade(job))

    assert output.result == {"repo": REPO, "rows": 2}
    (call,) = calls()
    argv = call["argv"]
    assert call["docker_host"] == "ssh://grader@10.0.0.5"
    assert argv[:3] == ["run", "--rm", "-i"]
    pairs = list(zip(argv, argv[1:]))
    for pair in [("--network", "none"), ("--user", "0:0"), ("--cap-drop", "ALL"), ("--cpus", "48"), ("--memory", "96g")]:
        assert pair in pairs
    assert {value for flag, value in pairs if flag == "--cap-add"} == {"SETUID", "SETGID", "KILL"}
    assert ("--env", f"{CODE_REQUIRE_ISOLATION_ENV}=1") in pairs
    assert "--init" in argv and ("--security-opt", "no-new-privileges") in pairs
    assert argv[-4:] == ["grader:test", *code_grader.GRADER_COMMAND]
    # The rows travel on stdin only: no volume, no env var, no argument carries them.
    assert "-v" not in argv and "--volume" not in argv and "--mount" not in argv
    assert not any("Double it." in arg or "tests" in arg for arg in argv)


@pytest.mark.parametrize("mode, message", [("crash", "exited 3: boom"), ("garbage", "unreadable output")])
def test_a_container_that_fails_or_writes_nonsense_raises_an_evaluation_error(fake_docker, monkeypatch, mode, message):
    binary, _ = fake_docker
    monkeypatch.setenv("FAKE_DOCKER_MODE", mode)
    with pytest.raises(EvaluationInfraError, match=message):
        asyncio.run(_runner(binary).grade(_small_job()))


def test_a_container_past_its_bound_is_removed_and_is_an_evaluation_error(fake_docker, monkeypatch):
    binary, calls = fake_docker
    monkeypatch.setenv("FAKE_DOCKER_MODE", "hang")
    job = _small_job().model_copy(update={"grading_timeout_seconds": 0.5})

    with pytest.raises(EvaluationInfraError, match="ran past"):
        asyncio.run(_runner(binary, start_slack_seconds=0.5).grade(job))

    run_call, rm_call = calls()
    name = run_call["argv"][run_call["argv"].index("--name") + 1]
    assert rm_call["argv"] == ["rm", "-f", name]


def test_a_missing_docker_cli_is_an_evaluation_error(tmp_path):
    with pytest.raises(EvaluationInfraError, match="cannot start"):
        asyncio.run(_runner(str(tmp_path / "no-docker")).grade(_small_job()))


def test_no_grader_is_configured_until_the_backend_is_set():
    assert code_grader.runner_from_env({}) is None
    runner = code_grader.runner_from_env(
        {
            vcst.CODE_GRADER_BACKEND_ENV: "docker",
            vcst.CODE_GRADER_CPUS_ENV: "64",
            vcst.CODE_GRADER_DOCKER_HOST_ENV: "ssh://grader@h",
            vcst.CODE_GRADER_CONCURRENCY_ENV: "2",
        }
    )
    assert isinstance(runner, code_grader.DockerNetworkNoneRunner)
    assert (runner.cpus, runner.docker_host, runner.concurrency, runner.image) == (
        64,
        "ssh://grader@h",
        2,
        docker_cst.GRPO_EVALUATOR_DOCKER_IMAGE,
    )


def test_the_grader_runs_one_container_per_finalist_by_default():
    """The final's code answers files are graded side by side (WanderingWeights, 2 Jan): one container per entrant."""
    from validator.side_tournament import stages

    runner = code_grader.runner_from_env({vcst.CODE_GRADER_BACKEND_ENV: "docker", vcst.CODE_GRADER_CPUS_ENV: "8"})
    assert runner.concurrency == stages.FINAL_FIELD == code_grader.configured_concurrency({})
    assert code_grader.configured_concurrency({vcst.CODE_GRADER_CONCURRENCY_ENV: "1"}) == 1


@pytest.mark.parametrize(
    "environ",
    [
        {vcst.CODE_GRADER_BACKEND_ENV: "kubernetes", vcst.CODE_GRADER_CPUS_ENV: "8"},
        {vcst.CODE_GRADER_BACKEND_ENV: "docker", vcst.CODE_GRADER_CPUS_ENV: "8", vcst.CODE_GRADER_CONCURRENCY_ENV: "0"},
        {vcst.CODE_GRADER_BACKEND_ENV: "docker", vcst.CODE_GRADER_CPUS_ENV: "8", vcst.CODE_GRADER_CONCURRENCY_ENV: "x"},
        {vcst.CODE_GRADER_BACKEND_ENV: "docker"},
        {vcst.CODE_GRADER_BACKEND_ENV: "docker", vcst.CODE_GRADER_CPUS_ENV: "0"},
        {vcst.CODE_GRADER_BACKEND_ENV: "docker", vcst.CODE_GRADER_CPUS_ENV: "many"},
    ],
)
def test_a_bad_grader_setting_is_refused(environ):
    with pytest.raises(code_grader.CodeGraderNotConfigured):
        code_grader.runner_from_env(environ)


# --- grade_entry and the dispatch -----------------------------------------------------------------------------------


class FakeRunner:
    """Grades in this process (grade_job), or fails as told."""

    cpus = 8

    def __init__(self, monkeypatch=None, fail: BaseException | None = None, evaluation_error: str | None = None):
        self.jobs = []
        self.fail = fail
        self.evaluation_error = evaluation_error
        if monkeypatch is not None:
            _in_process_grading(monkeypatch)

    async def grade(self, job):
        self.jobs.append(job)
        if self.fail is not None:
            raise self.fail
        if self.evaluation_error is not None:
            return code_grading.CodeGradingOutput(evaluation_error=self.evaluation_error)
        return grading_entrypoint.grade_job(job)


@pytest.mark.parametrize(
    "entry, kept",
    [("the model does not load", True), ({EVALUATION_ERROR_RESULT_KEY: "hub down"}, True), ({"eval_loss": 1.0}, False)],
)
def test_only_a_generation_is_graded_and_a_graded_looking_entry_is_refused(entry, kept):
    dataset_type = _dataset_type(EXPECTED_FN)
    runner = FakeRunner()

    result = asyncio.run(code_grader.grade_entry(REPO, entry, _rows(dataset_type), dataset_type, runner))

    assert runner.jobs == []
    if kept:
        assert result == entry
    else:
        assert isinstance(result, EvaluationInfraError)


@pytest.mark.parametrize(
    "runner",
    [FakeRunner(fail=RuntimeError("ssh: connection refused")), FakeRunner(evaluation_error="isolation check failed")],
)
def test_a_runner_failure_is_an_evaluation_error_never_a_score(runner):
    dataset_type = _dataset_type(EXPECTED_FN)
    entry, rows = _generation_entry(dataset_type)

    result = asyncio.run(code_grader.grade_entry(REPO, entry, rows, dataset_type, runner))

    assert isinstance(result, EvaluationInfraError)


DATASET_URL = "https://bucket.example/test_data.json"
POD_URL = "https://bucket.example/prompts.json"


async def _dispatch(monkeypatch, dataset_type, repo_results, runner_factory, plan_error=None):
    captured = {}
    uploads = []

    async def fake_state(*_args, **_kwargs):
        return {}, {REPO: "hk_a", OTHER: "hk_b"}

    async def fake_remote(**kwargs):
        captured.update(kwargs)
        return repo_results

    async def fake_fetch(url):
        assert url == DATASET_URL
        if plan_error is not None:
            raise plan_error
        return json.dumps(RECORDS)

    async def fake_upload(records):
        uploads.append(records)
        return POD_URL

    monkeypatch.setattr(docker_evaluation, "load_eval_pair_state_for_models", fake_state)
    monkeypatch.setattr(docker_evaluation, "run_remote_eval_repos", fake_remote)
    monkeypatch.setattr(docker_evaluation, "code_grading_runner", runner_factory)
    monkeypatch.setattr(code_grader, "fetch_test_file", fake_fetch)
    monkeypatch.setattr(code_grader, "upload_generation_file", fake_upload)
    results = await docker_evaluation.run_evaluation_basilica_grpo_absolute(
        DATASET_URL, [REPO, OTHER], BASE, dataset_type, FileFormat.S3, 2, task_id=None, psql_db=None, seed_key=SEED_KEY
    )
    return results, captured, uploads


@pytest.mark.asyncio
async def test_a_code_task_pod_generates_from_prompts_alone_and_its_generations_are_graded_outside(monkeypatch):
    dataset_type = _code_dataset_type()
    rows = _rows(dataset_type)
    generate = Recorder(_output(SAMPLES))
    # The pod's results files: one repo generated, the other failed as the miner's fault.
    entry = grpo_absolute.generate_repo(REPO, BASE, rows, dataset_type, SEED_KEY, generate)
    repo_results = {REPO: {REPO: entry, "model_params_count": 9}, OTHER: {OTHER: "not full weights"}}
    graded = {}

    class Runner(FakeRunner):
        async def grade(self, job):
            self.jobs.append(job)
            graded[job.repo] = job
            return code_grading.CodeGradingOutput(
                result=json.loads(json.dumps(_success(len(job.rows)), default=str)),
            )

    runner = Runner()
    results, captured, uploads = await _dispatch(monkeypatch, dataset_type, repo_results, lambda: runner)

    env = captured["build_env_for_repo"](REPO)
    assert env["DATASET_URL"] == POD_URL
    assert env[docker_cst.GRPO_GENERATE_ONLY_ENV] == "1"
    assert CODE_REQUIRE_ISOLATION_ENV not in env
    assert GrpoDatasetType.model_validate_json(env["DATASET_TYPE"]).extra_column is None
    assert uploads == [[{"prompt": "Double it."}, {"prompt": "Triple it."}]]
    # The grader got the full rows, tests included, and the task's own dataset type.
    assert graded[REPO].rows == rows and graded[REPO].dataset_type == dataset_type
    assert isinstance(results.results[REPO], EvaluationResultText)
    assert isinstance(results.results[OTHER], RepoEvaluationFailed)


def _success(n_rows):
    return {
        "is_finetune": True,
        "eval_loss": 0.5,
        "per_example_losses": [0.5] * n_rows,
        "eval_set_fingerprint": "f" * 32,
        "final_raw_rewards": {"reward_func_0_weight_1.00": 0.5},
        "final_weighted_rewards": {"reward_func_0_weight_1.00": 0.5},
        "weights": {"reward_func_0_weight_1.00": 1.0},
        "grpo": {
            "n_prompts": n_rows,
            "samples_per_prompt": 4,
            "capped_rate": 0.0,
            "capped_while_thinking_rate": 0.0,
            "generation": generation_settings().model_dump(),
        },
    }


@pytest.mark.asyncio
async def test_a_code_task_graded_by_a_failing_grader_is_an_evaluation_error(monkeypatch):
    dataset_type = _code_dataset_type()
    entry = grpo_absolute.generate_repo(REPO, BASE, _rows(dataset_type), dataset_type, SEED_KEY, Recorder(_output(SAMPLES)))
    repo_results = {REPO: {REPO: entry}, OTHER: {OTHER: {"eval_loss": 1.0, "per_example_losses": [0.0, 0.0]}}}

    results, _, _ = await _dispatch(monkeypatch, dataset_type, repo_results, lambda: FakeRunner(fail=RuntimeError("host down")))

    # The generated repo, and a pod that graded on its own (an image without generate-only): neither is a score.
    assert isinstance(results.results[REPO], EvaluationInfraError)
    assert isinstance(results.results[OTHER], EvaluationInfraError)


@pytest.mark.asyncio
async def test_a_code_task_without_a_grader_starts_no_pod(monkeypatch):
    def runner_missing():
        raise code_grader.CodeGraderNotConfigured("unset")

    results, captured, uploads = await _dispatch(monkeypatch, _code_dataset_type(), {}, runner_missing)

    assert captured == {} and uploads == []
    assert set(results.results) == {REPO, OTHER}
    assert all(isinstance(result, EvaluationInfraError) for result in results.results.values())


@pytest.mark.asyncio
async def test_a_code_task_whose_test_file_cannot_be_read_starts_no_pod(monkeypatch):
    results, captured, _ = await _dispatch(monkeypatch, _code_dataset_type(), {}, lambda: FakeRunner(), plan_error=OSError("403"))

    assert captured == {}
    assert all(isinstance(result, EvaluationInfraError) for result in results.results.values())


@pytest.mark.asyncio
async def test_a_task_without_the_code_reward_keeps_todays_pod_env(monkeypatch):
    dataset_type = _dataset_type(EXPECTED_FN)

    def no_runner():
        raise AssertionError("a non-code task asked for the code grader")

    results, captured, uploads = await _dispatch(
        monkeypatch, dataset_type, {REPO: {REPO: _success(2)}, OTHER: {OTHER: _success(2)}}, no_runner
    )

    env = captured["build_env_for_repo"](REPO)
    assert env["DATASET_URL"] == DATASET_URL
    assert env["DATASET_TYPE"] == dataset_type.model_dump_json()
    assert docker_cst.GRPO_GENERATE_ONLY_ENV not in env and CODE_REQUIRE_ISOLATION_ENV not in env
    assert uploads == []
    assert all(isinstance(result, EvaluationResultText) for result in results.results.values())


# --- local docker ---------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_local_code_eval_mounts_the_prompt_only_file_and_grades_outside(monkeypatch, tmp_path):
    dataset_type = _code_dataset_type()
    test_file = tmp_path / "data" / "test.json"
    test_file.parent.mkdir()
    test_file.write_text(json.dumps(RECORDS))
    seen = {}

    async def fake_containers(dataset, models, original_model, pod_type, file_format, gpu_ids, seed_key, score_base, grade=None):
        seen["mounted"] = sorted(os.listdir(os.path.dirname(dataset)))
        seen["file"] = json.loads(Path(dataset).read_text())
        seen["pod_type"] = pod_type
        entry = grpo_absolute.generate_repo(REPO, BASE, _rows(dataset_type), dataset_type, SEED_KEY, Recorder(_output(SAMPLES)))
        graded = await grade(REPO, entry)
        seen["graded"] = graded
        seen["dir"] = os.path.dirname(dataset)
        return "done"

    class Runner(FakeRunner):
        async def grade(self, job):
            seen["job"] = job
            return code_grading.CodeGradingOutput(result=_success(len(job.rows)))

    monkeypatch.setattr(local_evaluation, "_run_grpo_absolute_containers", fake_containers)
    monkeypatch.setattr(local_evaluation, "code_grading_runner", lambda: Runner())

    result = await local_evaluation._run_evaluation_docker_grpo_absolute(
        str(test_file), [REPO], BASE, dataset_type, FileFormat.JSON, [0], SEED_KEY, False
    )

    assert result == "done"
    assert seen["mounted"] == ["prompts.json"] and seen["file"] == [{"prompt": "Double it."}, {"prompt": "Triple it."}]
    assert seen["pod_type"].extra_column is None
    assert seen["job"].rows == _rows(dataset_type) and seen["job"].dataset_type == dataset_type
    assert seen["graded"]["eval_loss"] == 0.5
    assert not os.path.exists(seen["dir"])


@pytest.mark.asyncio
async def test_local_code_eval_without_a_grader_starts_no_container(monkeypatch, tmp_path):
    test_file = tmp_path / "test.json"
    test_file.write_text(json.dumps(RECORDS))

    async def no_containers(*_args, **_kwargs):
        raise AssertionError("a container started")

    def runner_missing():
        raise code_grader.CodeGraderNotConfigured("unset")

    monkeypatch.setattr(local_evaluation, "_run_grpo_absolute_containers", no_containers)
    monkeypatch.setattr(local_evaluation, "code_grading_runner", runner_missing)

    result = await local_evaluation._run_evaluation_docker_grpo_absolute(
        str(test_file), [REPO], BASE, _code_dataset_type(), FileFormat.JSON, [0], SEED_KEY, False
    )

    assert isinstance(result.results[REPO], EvaluationInfraError)


# --- one process-wide bound on grading containers (review M1) and no presigned url in errors (review L1) ---------------


def test_the_container_bound_holds_across_event_loops_and_threads():
    """The side tournament grades each answers file piece on an event loop of its own, several files at once: the bound
    is the process's, not a loop's (a semaphore per loop let 50 calls run 50 containers)."""
    import threading
    import time as _time

    code_grader._SLOTS.clear()
    slots = code_grader._slots(2)
    assert code_grader._slots(2) is slots
    running, peak, lock = [0], [0], threading.Lock()

    async def hold():
        async with code_grader._HostSlot(slots):
            with lock:
                running[0] += 1
                peak[0] = max(peak[0], running[0])
            await asyncio.sleep(0.05)
            with lock:
                running[0] -= 1

    started = _time.monotonic()
    threads = [threading.Thread(target=lambda: asyncio.run(hold())) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert peak[0] == 2 and _time.monotonic() - started >= 0.14  # 6 holds, 2 at a time: 3 rounds
    assert slots.acquire(blocking=False) and slots.acquire(blocking=False)  # every slot given back
    slots.release()
    slots.release()


def test_a_wait_for_a_slot_that_is_cancelled_gives_the_slot_back():
    code_grader._SLOTS.clear()
    slots = code_grader._slots(1)

    async def scenario():
        assert slots.acquire(blocking=False)  # someone else holds the only slot
        waiter = asyncio.ensure_future(code_grader._HostSlot(slots).__aenter__())
        await asyncio.sleep(0.05)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        slots.release()  # the holder is done: the cancelled waiter gets the slot in its thread and gives it back
        await asyncio.sleep(0.1)

    asyncio.run(scenario())
    assert slots.acquire(blocking=False)
    slots.release()


def test_a_cancelled_wait_whose_event_loop_closes_at_once_leaves_no_slot_held():
    """_grade_code_jobs cancels the rest on the first failure and asyncio.run then ends: the waiting thread must not get
    the slot later and keep it (another file's job held it all along and gives it back after the loop closed)."""
    import threading
    import time as _time

    code_grader._SLOTS.clear()
    slots = code_grader._slots(1)
    assert slots.acquire(blocking=False)  # another file's job holds the only slot
    threading.Timer(0.3, slots.release).start()  # ... and is done after the cancelled loop is gone

    async def job_that_waits():
        async with code_grader._HostSlot(slots, poll_seconds=0.05):
            raise AssertionError("never got the slot")

    async def scenario():
        waiter = asyncio.ensure_future(job_that_waits())
        await asyncio.sleep(0.05)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter

    asyncio.run(scenario())
    deadline = _time.monotonic() + 5
    while not slots.acquire(blocking=False):
        assert _time.monotonic() < deadline, "the slot leaked"
        _time.sleep(0.02)
    slots.release()


def test_a_job_cancelled_while_it_holds_the_slot_gives_it_back():
    code_grader._SLOTS.clear()
    slots = code_grader._slots(1)
    entered = []

    async def job():
        async with code_grader._HostSlot(slots):
            entered.append(1)
            await asyncio.sleep(60)

    async def scenario():
        holder = asyncio.ensure_future(job())
        await asyncio.sleep(0.05)
        assert entered and not slots.acquire(blocking=False)
        holder.cancel()
        with pytest.raises(asyncio.CancelledError):
            await holder

    asyncio.run(scenario())
    assert slots.acquire(blocking=False)
    slots.release()


def test_a_waiter_cancelled_after_its_thread_got_the_slot_gives_it_back():
    """The thread got the slot but the waiter is cancelled before it resumed: the waiter, not the thread, owns it then."""
    import time

    code_grader._SLOTS.clear()
    slots = code_grader._slots(1)

    async def scenario():
        assert slots.acquire(blocking=False)
        waiter = asyncio.ensure_future(code_grader._HostSlot(slots, poll_seconds=0.05).__aenter__())
        await asyncio.sleep(0.05)
        slots.release()
        # Let the thread take the slot, then cancel before the loop hands the result to the waiter.
        time.sleep(0.2)  # blocks the loop: the thread finishes, the waiter has not resumed yet
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter

    asyncio.run(scenario())
    assert slots.acquire(blocking=False)
    slots.release()


def test_a_failed_test_file_fetch_never_carries_the_presigned_url(monkeypatch):
    import httpx

    url = "https://bucket.example/code/tests.json?X-Amz-Signature=secret"
    real = httpx.AsyncClient

    def client(**kwargs):
        return real(transport=httpx.MockTransport(lambda request: httpx.Response(403)), **kwargs)

    monkeypatch.setattr(code_grader.httpx, "AsyncClient", client)
    with pytest.raises(EvaluationInfraError) as raised:
        asyncio.run(code_grader.fetch_test_file(url))
    assert "403" in str(raised.value) and "secret" not in str(raised.value) and "bucket" not in str(raised.value)
    assert raised.value.__cause__ is None and raised.value.__suppress_context__
