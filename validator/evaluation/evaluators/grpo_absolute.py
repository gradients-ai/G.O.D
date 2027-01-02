"""GRPO absolute scoring: each model is scored on its own, through vLLM, with the task's reward functions.

Env: as evaluators/grpo.py (DATASET or DATASET_URL, ORIGINAL_MODEL, DATASET_TYPE, FILE_FORMAT, MODELS), plus
GRPO_EVAL_SEED_KEY (the first part of every sampling seed; the task id), GRPO_SCORE_BASE_MODEL ("1" also scores
ORIGINAL_MODEL, written under GRPO_BASE_REFERENCE_RESULT_KEY) and GRPO_REQUIRE_FULL_WEIGHTS ("1": a LoRA adapter is the
repo's failed evaluation, never merged into ORIGINAL_MODEL) and GRPO_GENERATE_ONLY ("1", code tasks: no reward function
runs here; each repo's entry is its sampled answers, code_grading.CodeGeneration, which the code grader grades outside the
pod through score_generation, the scoring below).

Per repo: GRPO_EVAL_SAMPLES_PER_PROMPT samples of every test prompt (single_grpo_absolute.py, one process per repo), the
text after each sample's last </think> (or the whole sample) graded by every reward function in worker processes, then
the result: eval_loss is the mean sample score (higher is better), per_example_losses is 1 - each prompt's mean sample
score, with the eval-set fingerprint and the `grpo` report. A sample the loop rule stopped during generation, or one
still unfinished at the generation time limit, is not graded and scores 0 (grpo_scoring). No cross-repo normalisation, no
KL step. How weights and out-of-range rewards are handled: grpo_scoring.

The generation time limit (GRPO_EVAL_GENERATION_TIMEOUT_SECONDS from the start of the generation process) is the
model's: at it the engines stop, the unfinished samples score 0 and the model is scored on the rest. An engine that
finished no sample by then, or a generation process still running GRPO_EVAL_GENERATION_KILL_GRACE_SECONDS after it
(killed then), is an evaluation error. GRPO_EVAL_NO_TIME_LIMIT ("1", the Cascade side tournament's sharded evals) turns
the limit and the kill off: every sample runs to its end.
GRPO_EVAL_DECODING (a JSON object, the Cascade crown runner's Runpod slice re-run) sets samples_per_prompt, temperature,
top_p, top_k or max_new_tokens over the evaluator's settings (eval_settings), so the slice decodes as the crown box did.

The reward functions and their weights are the task's (a customer's, on an organic job), never the submission's, so
nothing they do is the miner's failed evaluation. Before any model is loaded the weights are checked and the functions
are validated on the first test rows and graded in a worker process on the first prompt and on "" (what is graded for
an empty completion or one that ends on </think>). For the math answer reward, each of those rows' own gold answer,
boxed, must grade 1.0, so a broken gold column fails here rather than scoring every model 0. If that self-test fails the
container exits non-zero, so a broken task or image never looks like a broken model. A function that still raises,
returns the wrong number of rewards or a non-finite one while grading a repo gives that repo an evaluation error
(re-queued, then held for a human); it is never scored as zero and never charged to the miner.

This module imports no torch or vLLM: the generation subprocess does. It is testable on CPU with generation mocked.
"""

import json
import logging
import os
import re
import signal
import subprocess
import tempfile
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path

from pydantic import TypeAdapter

import core.constants as core_cst
import validator.evaluation.constants as vcst
from core.logging import get_logger
from core.models.dataset_models import GrpoDatasetType
from core.models.grpo_eval_models import GrpoGenerationSettings
from core.models.reward_models import RewardFunction
from validator.evaluation.code_grading import encode_generation
from validator.evaluation.code_grading import generation_from_output
from validator.evaluation.errors import EVALUATION_ERROR_RESULT_KEY
from validator.evaluation.errors import evaluation_error_result
from validator.evaluation.evaluation_logging import log_model_start
from validator.evaluation.evaluators.quant import load_results
from validator.evaluation.evaluators.quant import record_base_model_params
from validator.evaluation.evaluators.quant import save_results
from validator.evaluation.grpo_generation import GrpoEvalRow
from validator.evaluation.grpo_generation import GrpoGenerationFailure
from validator.evaluation.grpo_generation import GrpoGenerationJob
from validator.evaluation.grpo_generation import GrpoGenerationOutput
from validator.evaluation.grpo_generation import answer_text
from validator.evaluation.grpo_generation import generation_settings
from validator.evaluation.grpo_generation import load_rows
from validator.evaluation.grpo_generation import self_test_rows
from validator.evaluation.grpo_rewards import GradingChunk
from validator.evaluation.grpo_rewards import LoadedRewardFunction
from validator.evaluation.grpo_rewards import RewardFunctionFailed
from validator.evaluation.grpo_rewards import grade_in_workers
from validator.evaluation.grpo_rewards import load_reward_functions
from validator.evaluation.grpo_rewards import parse_extra_data
from validator.evaluation.grpo_rewards import reward_weights
from validator.evaluation.grpo_scoring import GrpoEvalSuccess
from validator.evaluation.grpo_scoring import aggregate
from validator.evaluation.grpo_scoring import build_report
from validator.evaluation.grpo_scoring import grpo_eval_set_fingerprint
from validator.evaluation.grpo_scoring import normalised_weights
from validator.evaluation.grpo_scoring import zero_unscored_rewards
from validator.tasks.rewards.code_tests import PARALLEL_ENV as CODE_PARALLEL_ENV
from validator.tasks.rewards.code_tests import uses_code_tests_reward
from validator.tasks.rewards.math_answer import math_boxed_answer_reward


logger = get_logger(__name__)

# The math answer reward is recognised by the name of the function its source defines (validator/tasks/rewards/
# math_answer.py), which stays the same across versions of its body.
MATH_ANSWER_REWARD_DEF = re.compile(rf"^def {math_boxed_answer_reward.__name__}\(", re.MULTILINE)
# The Cascade maths stage's math_rules_reward (validator/tasks/rewards/stage_rules.py) holds the math answer reward's source
# unchanged: its gold self-test is the same, except that a row with format rules (extra instruction_ids) passes at its
# answer_only credit (a bare \boxed{gold} follows no rule).
MATH_RULES_REWARD_DEF = re.compile(r"^def math_rules_reward\(", re.MULTILINE)
GOLD_ANSWER_KEY = "answer"

_GENERATION_RESULT = TypeAdapter(GrpoGenerationOutput | GrpoGenerationFailure)

Generate = Callable[[GrpoGenerationJob], GrpoGenerationOutput | GrpoGenerationFailure]
Grade = Callable[[list[GradingChunk]], list[list[list[float]]]]


class GrpoSelfTestFailed(RuntimeError):
    """The reward functions could not be validated or graded before any model was loaded."""


def _signal_group(pid: int, signum: int) -> None:
    try:
        os.killpg(pid, signum)
    except ProcessLookupError:
        pass


def run_process_tree(command: list[str], timeout_seconds: float | None) -> int | None:
    """Run command in its own process group; its exit status, or None when it ran past timeout_seconds (None: no limit).

    On timeout the group gets SIGTERM, then SIGKILL after GRPO_EVAL_STOP_GRACE_SECONDS. The grace lets
    single_grpo_absolute stop its engine processes, which run in process groups of their own and would otherwise keep
    the GPUs; the SIGKILL then takes whatever is left of the group, not just the direct child.
    """
    process = subprocess.Popen(command, start_new_session=True)
    try:
        return process.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        _signal_group(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=vcst.GRPO_EVAL_STOP_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            pass
        _signal_group(process.pid, signal.SIGKILL)
        process.wait()
        return None


def generate_in_subprocess(job: GrpoGenerationJob) -> GrpoGenerationOutput | GrpoGenerationFailure:
    """Run single_grpo_absolute for one repo, its engines stopping at GRPO_EVAL_GENERATION_TIMEOUT_SECONDS from now. A
    process that dies without writing its output, or is still running GRPO_EVAL_GENERATION_KILL_GRACE_SECONDS after the
    limit (hung: its engines should have stopped at it), is an evaluation error. With GRPO_EVAL_NO_TIME_LIMIT=1 there is
    no limit and no kill: the generation runs until every sample is done (or the process exits)."""
    timeout_seconds: float | None = None
    if os.environ.get(core_cst.GRPO_EVAL_NO_TIME_LIMIT_ENV, "").strip() != "1":
        timeout_seconds = vcst.GRPO_EVAL_GENERATION_TIMEOUT_SECONDS + vcst.GRPO_EVAL_GENERATION_KILL_GRACE_SECONDS
        job = job.model_copy(update={"deadline_unix": time.time() + vcst.GRPO_EVAL_GENERATION_TIMEOUT_SECONDS})
    with tempfile.TemporaryDirectory(prefix="grpo-generation-") as work_dir:
        job_path, output_path = Path(work_dir) / "job.json", Path(work_dir) / "output.json"
        job_path.write_text(job.model_dump_json())
        returncode = run_process_tree(
            ["python", "-m", "validator.evaluation.evaluators.single_grpo_absolute", str(job_path), str(output_path)],
            timeout_seconds,
        )
        if returncode is None:
            return GrpoGenerationFailure(
                error=f"generation process was still running {timeout_seconds} s after it started (past its time limit) "
                f"and was killed",
                evaluation_error=True,
            )
        if not output_path.exists():
            return GrpoGenerationFailure(
                error=f"generation process exited with status {returncode} without writing its output",
                evaluation_error=True,
            )
        return _GENERATION_RESULT.validate_json(output_path.read_text())


def available_cpus() -> int:
    """CPUs this process may run on: its affinity mask where the platform has one, else the machine's count."""
    if hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)))
    return max(1, os.cpu_count() or 1)


def grading_processes(n_chunks: int, cpus: int) -> int:
    """Worker processes to grade n_chunks with: at most GRPO_EVAL_MAX_GRADING_PROCESSES, cpus and n_chunks, at least 1."""
    return max(1, min(vcst.GRPO_EVAL_MAX_GRADING_PROCESSES, cpus, n_chunks))


def code_programs_per_worker(cpus: int, processes: int) -> int:
    """Programs each grading worker runs at once under the code tests reward: the CPUs shared out over the workers, so
    about one program per CPU in all (see GRPO_EVAL_GRADING_TIMEOUT_SECONDS)."""
    return max(1, cpus // max(1, processes))


def _chunks(answers: list[list[str]], extra_data: list | None) -> list[GradingChunk]:
    size = vcst.GRPO_EVAL_GRADING_CHUNK_ROWS
    return [
        GradingChunk(
            completions=answers[start : start + size],
            extra_data=None if extra_data is None else extra_data[start : start + size],
        )
        for start in range(0, len(answers), size)
    ]


def _parsed_extra_data(rows: list[GrpoEvalRow], dataset_type: GrpoDatasetType) -> list | None:
    """The extra column parsed per row, or None when the task has none (no function is then given extra data)."""
    if not dataset_type.extra_column:
        return None
    return parse_extra_data([row.extra for row in rows])


# The settings GRPO_EVAL_DECODING may set (core/constants/docker.py).
DECODING_OVERRIDE_FIELDS = ("samples_per_prompt", "temperature", "top_p", "top_k", "max_new_tokens")


def eval_settings() -> GrpoGenerationSettings:
    """generation_settings, with GRPO_EVAL_DECODING's fields over it when set. Raises ValueError for any other field."""
    raw = os.environ.get(core_cst.GRPO_EVAL_DECODING_ENV, "").strip()
    settings = generation_settings()
    if not raw:
        return settings
    override = json.loads(raw)
    if not isinstance(override, dict) or set(override) - set(DECODING_OVERRIDE_FIELDS):
        raise ValueError(f"{core_cst.GRPO_EVAL_DECODING_ENV} may only set {list(DECODING_OVERRIDE_FIELDS)}")
    return GrpoGenerationSettings.model_validate({**settings.model_dump(), **override})


def evaluate_repo(
    repo: str,
    original_model: str,
    rows: list[GrpoEvalRow],
    dataset_type: GrpoDatasetType,
    loaded: list[LoadedRewardFunction],
    seed_key: str,
    generate: Generate,
    grade: Grade,
    require_full_weights: bool = False,
) -> dict | str:
    """The repo's results-file entry: a GrpoEvalSuccess dump, an error string (the repo's failed evaluation: only a
    generation failure the submission caused) or an evaluation-error entry (not the miner's fault: an outage, our own
    fault, or the task's reward functions failing on this repo's answers)."""
    settings = eval_settings()
    outcome = _generate(repo, original_model, rows, dataset_type, seed_key, settings, generate, require_full_weights)
    if not isinstance(outcome, GrpoGenerationOutput):
        return outcome
    return score_generation(repo, rows, dataset_type, loaded, settings, outcome, grade)


def generate_repo(
    repo: str,
    original_model: str,
    rows: list[GrpoEvalRow],
    dataset_type: GrpoDatasetType,
    seed_key: str,
    generate: Generate,
    require_full_weights: bool = False,
) -> dict | str:
    """The repo's results-file entry on a generate-only run (GRPO_GENERATE_ONLY=1, code tasks): its CodeGeneration
    (code_grading.encode_generation), or the failure string or evaluation-error entry evaluate_repo would give. Nothing
    is graded."""
    settings = eval_settings()
    outcome = _generate(repo, original_model, rows, dataset_type, seed_key, settings, generate, require_full_weights)
    if not isinstance(outcome, GrpoGenerationOutput):
        return outcome
    if len(outcome.samples) != len(rows) or any(len(samples) != settings.samples_per_prompt for samples in outcome.samples):
        return {EVALUATION_ERROR_RESULT_KEY: f"generation returned the wrong number of samples for {repo}"}
    generation = generation_from_output(repo, seed_key, settings, [row.prompt for row in rows], outcome)
    logger.info(f"{repo}: generated {len(rows)} prompts x {settings.samples_per_prompt}; grading is left to the code grader")
    return encode_generation(generation)


def _generate(
    repo: str,
    original_model: str,
    rows: list[GrpoEvalRow],
    dataset_type: GrpoDatasetType,
    seed_key: str,
    settings: GrpoGenerationSettings,
    generate: Generate,
    require_full_weights: bool,
) -> GrpoGenerationOutput | dict | str:
    """The generation's output, or the repo's entry for a failed generation."""
    job = GrpoGenerationJob(
        repo=repo,
        original_model=original_model,
        prompts=[row.prompt for row in rows],
        system_prompt=dataset_type.system_prompt,
        seed_key=seed_key,
        settings=settings,
        require_full_weights=require_full_weights,
    )
    outcome = generate(job)
    if isinstance(outcome, GrpoGenerationFailure):
        logger.error(
            f"Generation for {repo} failed ({'evaluation error' if outcome.evaluation_error else 'scored'}): {outcome.error}"
        )
        return {EVALUATION_ERROR_RESULT_KEY: outcome.error} if outcome.evaluation_error else outcome.error
    return outcome


def score_generation(
    repo: str,
    rows: list[GrpoEvalRow],
    dataset_type: GrpoDatasetType,
    loaded: list[LoadedRewardFunction],
    settings: GrpoGenerationSettings,
    outcome: GrpoGenerationOutput,
    grade: Grade,
) -> dict:
    """A generation graded into the repo's entry: a GrpoEvalSuccess dump, or an evaluation-error entry. The same whether
    it runs on the pod (evaluate_repo) or in the code grader (evaluators/code_grading.py) on a CodeGeneration."""
    expected = settings.samples_per_prompt
    if len(outcome.samples) != len(rows) or any(len(samples) != expected for samples in outcome.samples):
        return {EVALUATION_ERROR_RESULT_KEY: f"generation returned the wrong number of samples for {repo}"}

    answers = [[answer_text(sample.text) for sample in samples] for samples in outcome.samples]
    unscored = [[sample.scores_zero for sample in samples] for samples in outcome.samples]
    # A looped or unfinished sample scores 0 whatever its text holds; it is handed to the functions as "" (as the
    # self-test grades) only so every chunk keeps its shape, and its rewards are then replaced.
    graded = [
        [("" if is_unscored else answer) for answer, is_unscored in zip(row, row_unscored)]
        for row, row_unscored in zip(answers, unscored)
    ]
    try:
        raw_rewards = grade(_chunks(graded, _parsed_extra_data(rows, dataset_type)))
    except RewardFunctionFailed as e:
        # The task's function failed on this repo's answers: the task's fault, not the submission's.
        logger.error(f"Grading {repo} failed in the task's reward function (evaluation error, not the miner's): {e}")
        return {EVALUATION_ERROR_RESULT_KEY: f"task reward function failed while grading {repo}: {e}"}

    names = [function.name for function in loaded]
    score = aggregate(zero_unscored_rewards(raw_rewards, unscored), names, [function.weight for function in loaded])
    unfinished = [sample.unfinished for samples in outcome.samples for sample in samples]
    report = build_report(
        n_prompts=len(rows),
        settings=settings,
        capped=[sample.capped for samples in outcome.samples for sample in samples],
        looped=[sample.looped for samples in outcome.samples for sample in samples],
        texts=[sample.text for samples in outcome.samples for sample in samples],
        clipped_reward_rate=score.clipped_reward_rate,
        unfinished=unfinished,
    )
    if any(unfinished):
        logger.warning(
            f"{repo}: {sum(unfinished)} of {len(unfinished)} samples were unfinished at the generation time limit and score 0"
        )
    fingerprint = grpo_eval_set_fingerprint(
        dataset_type.reward_functions, settings, dataset_type.system_prompt, outcome.chat_template_sha256, rows
    )
    logger.info(
        f"{repo}: mean sample score {score.eval_loss:.4f} over {len(rows)} prompts x {expected}, "
        f"capped {report.capped_rate:.1%}, looped {report.loop_rate:.1%}, unfinished {report.unfinished_rate:.1%}, "
        f"capped while still reasoning {report.capped_while_thinking_rate:.1%}"
    )
    if score.clipped_rewards:
        logger.warning(
            f"{repo}: {score.clipped_rewards} raw rewards ({score.clipped_reward_rate:.1%}) were outside [0, 1] and clipped; "
            f"the task's reward functions are not bounded to [0, 1]"
        )
    return GrpoEvalSuccess(
        is_finetune=outcome.is_finetune,
        eval_loss=score.eval_loss,
        per_example_losses=score.per_example_losses,
        eval_set_fingerprint=fingerprint,
        final_raw_rewards=score.final_raw_rewards,
        final_weighted_rewards=score.final_weighted_rewards,
        weights=reward_weights(loaded),
        grpo=report,
    ).model_dump()


def self_test(
    reward_functions: list[RewardFunction], rows: list[GrpoEvalRow], dataset_type: GrpoDatasetType, processes: int
) -> list[LoadedRewardFunction]:
    """Check the weights can be normalised, validate every reward function on the first rows, then grade the first row
    in a worker process as grading will, with two answers: its prompt and "" (nothing to grade, e.g. a completion that
    is empty or ends on </think>)."""
    sample_rows = self_test_rows(rows)
    try:
        normalised_weights([float(function.reward_weight) for function in reward_functions])
        loaded = load_reward_functions(reward_functions, sample_rows)
        probe_extra = _parsed_extra_data(rows[:1], dataset_type)
        probe = GradingChunk(completions=[[rows[0].prompt, ""]], extra_data=probe_extra)
        grade_in_workers(reward_functions, sample_rows, [probe], processes)
        _check_gold_answers_grade(reward_functions, rows, dataset_type, sample_rows, processes)
    except (ValueError, RewardFunctionFailed) as e:
        raise GrpoSelfTestFailed(f"reward function self-test failed: {e}") from e
    return loaded


def _check_gold_answers_grade(
    reward_functions: list[RewardFunction],
    rows: list[GrpoEvalRow],
    dataset_type: GrpoDatasetType,
    sample_rows: list[dict],
    processes: int,
) -> None:
    """For the math answer reward: the self-test rows' own gold answers as \\boxed{gold} must grade 1.0. ValueError when
    more than GRPO_EVAL_GOLD_SELF_TEST_MAX_FAILING_SHARE of them do not (no gold answer, or one the checker cannot read
    back): a broken gold column fails every row, while one odd gold answer must not stop the whole evaluation."""
    math_rewards = [
        function
        for function in reward_functions
        if MATH_ANSWER_REWARD_DEF.search(function.reward_func) or MATH_RULES_REWARD_DEF.search(function.reward_func)
    ]
    if not math_rewards:
        return
    checked = rows[: len(sample_rows)]
    extra = _parsed_extra_data(checked, dataset_type) or [None] * len(checked)
    golds = [item.get(GOLD_ANSWER_KEY) if isinstance(item, dict) else None for item in extra]
    chunk = GradingChunk(
        completions=[["\\boxed{" + str(gold) + "}"] for gold in golds],
        extra_data=None if dataset_type.extra_column is None else extra,
    )
    graded = grade_in_workers(math_rewards, sample_rows, [chunk], processes)
    passes = [[_gold_pass_score(function, item) for function in math_rewards] for item in extra]
    failing = [index for index, row in enumerate(graded) if any(_gold_fails(r, passes[index][k]) for k, r in enumerate(row[0]))]
    if len(failing) > vcst.GRPO_EVAL_GOLD_SELF_TEST_MAX_FAILING_SHARE * len(checked):
        raise ValueError(
            f"the math answer reward does not grade the gold answer of test rows {failing} (of the first {len(checked)}) "
            f"as correct: the extra column's '{GOLD_ANSWER_KEY}' is missing or unreadable"
        )


def _gold_fails(reward: float, pass_score: float) -> bool:
    return reward != 1.0 if pass_score == 1.0 else reward < pass_score


def _gold_pass_score(function: RewardFunction, item) -> float:
    """The score \\boxed{gold} must reach: 1.0, or for math_rules_reward on a row with format rules its answer_only."""
    if not MATH_RULES_REWARD_DEF.search(function.reward_func) or not isinstance(item, dict) or not item.get("instruction_ids"):
        return 1.0
    partial = item.get("answer_only")
    if isinstance(partial, (int, float)) and not isinstance(partial, bool) and 0.0 <= partial < 1.0:
        return float(partial)
    return 1.0


def _download_dataset(dataset_url: str) -> str:
    parsed_name = os.path.basename(dataset_url.split("?")[0]) or "dataset.json"
    dataset = os.path.join(tempfile.gettempdir(), parsed_name)
    urllib.request.urlretrieve(dataset_url, dataset)
    logger.info(f"Downloaded dataset from DATASET_URL to {dataset}")
    return dataset


def _targets(repos: list[str], original_model: str, score_base: bool) -> list[tuple[str, str]]:
    """(results key, model) in scoring order: the base first when asked for, unless it is also one of the repos."""
    targets = [(repo, repo) for repo in repos]
    if score_base and original_model not in repos:
        targets.insert(0, (vcst.GRPO_BASE_REFERENCE_RESULT_KEY, original_model))
    return targets


def _generate_only(
    repos: list[str],
    original_model: str,
    score_base: bool,
    rows: list[GrpoEvalRow],
    dataset_type: GrpoDatasetType,
    seed_key: str,
    require_full_weights: bool,
) -> None:
    """GRPO_GENERATE_ONLY=1: each target's generation (generate_repo) written as its entry; no reward function runs, so
    there is no self-test (the code grader runs it on the full rows)."""
    results = load_results()
    for key, model in _targets(repos, original_model, score_base):
        if key in results:
            logger.info(f"Skipping {model} as it's already generated")
            continue
        try:
            results[key] = generate_repo(
                model, original_model, rows, dataset_type, seed_key, generate_in_subprocess, require_full_weights
            )
        except Exception as e:
            logger.error(f"Error generating for {model}: {e}", exc_info=True)
            results[key] = evaluation_error_result(e)
        save_results(results)
    if score_base and original_model in repos and original_model in results:
        results[vcst.GRPO_BASE_REFERENCE_RESULT_KEY] = results[original_model]
        save_results(results)
    try:
        record_base_model_params(original_model)
    except Exception as e:
        logger.error(f"Error recording base model size: {e}")
    logger.info("=== GRPO ABSOLUTE GENERATION (generate only) COMPLETED ===")


def main() -> None:
    logger.info("=== GRPO ABSOLUTE EVALUATION SCRIPT STARTING ===")
    dataset = os.environ.get("DATASET")
    dataset_url = os.environ.get("DATASET_URL")
    original_model = os.environ.get("ORIGINAL_MODEL")
    dataset_type_str = os.environ.get("DATASET_TYPE", "")
    models_str = os.environ.get("MODELS", "")
    seed_key = os.environ.get(core_cst.GRPO_EVAL_SEED_KEY_ENV, "")
    score_base = os.environ.get(core_cst.GRPO_SCORE_BASE_MODEL_ENV, "").strip() == "1"
    require_full_weights = os.environ.get(core_cst.GRPO_REQUIRE_FULL_WEIGHTS_ENV, "").strip() == "1"
    generate_only = os.environ.get(core_cst.GRPO_GENERATE_ONLY_ENV, "").strip() == "1"
    if not dataset and dataset_url:
        dataset = _download_dataset(dataset_url)

    repos = [m.strip() for m in models_str.split(",") if m.strip()]
    if not all([dataset, original_model, dataset_type_str, repos]):
        logger.error("Missing required environment variables.")
        exit(1)
    if not seed_key:
        logger.warning(f"{core_cst.GRPO_EVAL_SEED_KEY_ENV} is unset: seeds are keyed by the empty string")

    dataset_type = GrpoDatasetType.model_validate_json(dataset_type_str)
    if not dataset_type.reward_functions:
        raise GrpoSelfTestFailed("the task has no reward functions")
    rows = load_rows(Path(dataset), dataset_type)
    if not rows:
        raise GrpoSelfTestFailed(f"test set {dataset} has no rows")
    code_task = uses_code_tests_reward(dataset_type.reward_functions)
    if code_task and dataset_url and not os.environ.get("DATASET"):
        # The graded programs run on this machine: the downloaded test set (expected outputs included, at a path the
        # public code names) must not be there for them to read. The rows are in memory from here on.
        os.remove(dataset)

    if generate_only:
        _generate_only(repos, original_model, score_base, rows, dataset_type, seed_key, require_full_weights)
        return

    # Uncaught on failure: the container exits non-zero before any model is loaded.
    loaded = self_test(dataset_type.reward_functions, rows, dataset_type, processes=1)
    sample_rows = self_test_rows(rows)
    cpus = available_cpus()

    def grade(chunks: list[GradingChunk]) -> list[list[list[float]]]:
        processes = grading_processes(len(chunks), cpus)
        if code_task:
            # Read by the workers, which are spawned with this environment.
            os.environ.setdefault(CODE_PARALLEL_ENV, str(code_programs_per_worker(cpus, processes)))
        return grade_in_workers(dataset_type.reward_functions, sample_rows, chunks, processes)

    results = load_results()
    targets = _targets(repos, original_model, score_base)
    for index, (key, model) in enumerate(targets, start=1):
        log_model_start(logger, index, len(targets), model)
        if key in results:
            logger.info(f"Skipping {model} as it's already evaluated")
            continue
        try:
            results[key] = evaluate_repo(
                model,
                original_model,
                rows,
                dataset_type,
                loaded,
                seed_key,
                generate_in_subprocess,
                grade,
                require_full_weights=require_full_weights,
            )
        except Exception as e:
            # evaluate_repo turns every fault of the submission into its result, so whatever escapes is ours.
            logger.error(f"Error evaluating {model}: {e}", exc_info=True)
            results[key] = evaluation_error_result(e)
        save_results(results)

    if score_base and original_model in repos and original_model in results:
        results[vcst.GRPO_BASE_REFERENCE_RESULT_KEY] = results[original_model]
        save_results(results)

    try:
        record_base_model_params(original_model)
    except Exception as e:
        logger.error(f"Error recording base model size: {e}")
    logger.info("=== GRPO ABSOLUTE EVALUATION SCRIPT COMPLETED ===")


if __name__ == "__main__":
    # The evaluator image has no fiber, so get_logger returns a bare logger; without this nothing below WARNING prints.
    logging.basicConfig(level=logging.INFO)
    main()
