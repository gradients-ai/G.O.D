"""GRPO absolute scoring: each model is scored on its own, through vLLM, with the task's reward functions.

Env: as evaluators/grpo.py (DATASET or DATASET_URL, ORIGINAL_MODEL, DATASET_TYPE, FILE_FORMAT, MODELS), plus
GRPO_EVAL_SEED_KEY (the first part of every sampling seed; the task id) and GRPO_SCORE_BASE_MODEL ("1" also scores
ORIGINAL_MODEL, written under GRPO_BASE_REFERENCE_RESULT_KEY).

Per repo: GRPO_EVAL_SAMPLES_PER_PROMPT samples of every test prompt (single_grpo_absolute.py, one process per repo), the
text after each sample's reasoning block graded by every reward function in worker processes, then the result:
eval_loss is the mean sample score (higher is better), per_example_losses is 1 - each prompt's mean sample score, with
the eval-set fingerprint and the `grpo` report. No cross-repo normalisation, no KL step.

Before any model is loaded the reward functions are validated on the first test rows and graded once in a worker
process. If that self-test fails the container exits non-zero, so a broken image never looks like a broken model.
A reward function that raises while grading fails that repo's evaluation; it is never scored as zero.

This module imports no torch or vLLM: the generation subprocess does. It is testable on CPU with generation mocked.
"""

import os
import subprocess
import tempfile
import urllib.request
from collections.abc import Callable
from pathlib import Path

from pydantic import TypeAdapter

import core.constants as core_cst
import validator.evaluation.constants as vcst
from core.logging import get_logger
from core.models.dataset_models import GrpoDatasetType
from core.models.reward_models import RewardFunction
from validator.evaluation.errors import EVALUATION_ERROR_RESULT_KEY
from validator.evaluation.errors import evaluation_error_result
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


logger = get_logger(__name__)

_GENERATION_RESULT = TypeAdapter(GrpoGenerationOutput | GrpoGenerationFailure)

Generate = Callable[[GrpoGenerationJob], GrpoGenerationOutput | GrpoGenerationFailure]
Grade = Callable[[list[GradingChunk]], list[list[list[float]]]]


class GrpoSelfTestFailed(RuntimeError):
    """The reward functions could not be validated or graded before any model was loaded."""


def generate_in_subprocess(job: GrpoGenerationJob) -> GrpoGenerationOutput | GrpoGenerationFailure:
    """Run single_grpo_absolute for one repo. A process that dies without writing its output is an evaluation error."""
    with tempfile.TemporaryDirectory(prefix="grpo-generation-") as work_dir:
        job_path, output_path = Path(work_dir) / "job.json", Path(work_dir) / "output.json"
        job_path.write_text(job.model_dump_json())
        completed = subprocess.run(
            ["python", "-m", "validator.evaluation.evaluators.single_grpo_absolute", str(job_path), str(output_path)],
            check=False,
        )
        if not output_path.exists():
            return GrpoGenerationFailure(
                error=f"generation process exited with status {completed.returncode} without writing its output",
                evaluation_error=True,
            )
        return _GENERATION_RESULT.validate_json(output_path.read_text())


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


def evaluate_repo(
    repo: str,
    original_model: str,
    rows: list[GrpoEvalRow],
    dataset_type: GrpoDatasetType,
    loaded: list[LoadedRewardFunction],
    seed_key: str,
    generate: Generate,
    grade: Grade,
) -> dict | str:
    """The repo's results-file entry: a GrpoEvalSuccess dump, an error string (the repo's failed evaluation) or an
    evaluation-error entry (not the miner's fault)."""
    settings = generation_settings()
    job = GrpoGenerationJob(
        repo=repo,
        original_model=original_model,
        prompts=[row.prompt for row in rows],
        system_prompt=dataset_type.system_prompt,
        seed_key=seed_key,
        settings=settings,
    )
    outcome = generate(job)
    if isinstance(outcome, GrpoGenerationFailure):
        logger.error(
            f"Generation for {repo} failed ({'evaluation error' if outcome.evaluation_error else 'scored'}): {outcome.error}"
        )
        return {EVALUATION_ERROR_RESULT_KEY: outcome.error} if outcome.evaluation_error else outcome.error

    expected = settings.samples_per_prompt
    if len(outcome.samples) != len(rows) or any(len(samples) != expected for samples in outcome.samples):
        return {EVALUATION_ERROR_RESULT_KEY: f"generation returned the wrong number of samples for {repo}"}
    if len(outcome.prompt_opens_reasoning) != len(rows):
        return {EVALUATION_ERROR_RESULT_KEY: f"generation returned the wrong number of prompts for {repo}"}

    answers = [
        [answer_text(sample.text, opens) for sample in samples]
        for samples, opens in zip(outcome.samples, outcome.prompt_opens_reasoning)
    ]
    try:
        raw_rewards = grade(_chunks(answers, _parsed_extra_data(rows, dataset_type)))
    except RewardFunctionFailed as e:
        logger.error(f"Grading {repo} failed: {e}")
        return str(e)

    names = [function.name for function in loaded]
    score = aggregate(raw_rewards, names, [function.weight for function in loaded])
    report = build_report(
        n_prompts=len(rows),
        settings=settings,
        capped=[sample.capped for samples in outcome.samples for sample in samples],
        answers=[answer for row_answers in answers for answer in row_answers],
        withheld=score.vector_withheld_reason,
    )
    fingerprint = grpo_eval_set_fingerprint(
        dataset_type.reward_functions, settings, dataset_type.system_prompt, outcome.chat_template_sha256, rows
    )
    logger.info(
        f"{repo}: mean sample score {score.eval_loss:.4f} over {len(rows)} prompts x {expected}, "
        f"capped {report.capped_rate:.1%}, empty answers {report.empty_answer_rate:.1%}"
    )
    if score.vector_withheld_reason:
        logger.warning(f"{repo}: per-prompt vector withheld: {score.vector_withheld_reason}")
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
    """Validate every reward function on the first rows, then grade one row in a worker process as grading will."""
    sample_rows = self_test_rows(rows)
    try:
        loaded = load_reward_functions(reward_functions, sample_rows)
        probe_extra = _parsed_extra_data(rows[:1], dataset_type)
        grade_in_workers(
            reward_functions, sample_rows, [GradingChunk(completions=[[rows[0].prompt]], extra_data=probe_extra)], processes
        )
    except (ValueError, RewardFunctionFailed) as e:
        raise GrpoSelfTestFailed(f"reward function self-test failed: {e}") from e
    return loaded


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


def main() -> None:
    logger.info("=== GRPO ABSOLUTE EVALUATION SCRIPT STARTING ===")
    dataset = os.environ.get("DATASET")
    dataset_url = os.environ.get("DATASET_URL")
    original_model = os.environ.get("ORIGINAL_MODEL")
    dataset_type_str = os.environ.get("DATASET_TYPE", "")
    models_str = os.environ.get("MODELS", "")
    seed_key = os.environ.get(core_cst.GRPO_EVAL_SEED_KEY_ENV, "")
    score_base = os.environ.get(core_cst.GRPO_SCORE_BASE_MODEL_ENV, "").strip() == "1"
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

    processes = max(1, os.cpu_count() or 1)
    # Uncaught on failure: the container exits non-zero before any model is loaded.
    loaded = self_test(dataset_type.reward_functions, rows, dataset_type, processes=1)
    sample_rows = self_test_rows(rows)

    def grade(chunks: list[GradingChunk]) -> list[list[list[float]]]:
        return grade_in_workers(dataset_type.reward_functions, sample_rows, chunks, processes)

    results = load_results()
    for key, model in _targets(repos, original_model, score_base):
        if key in results:
            logger.info(f"Skipping {model} as it's already evaluated")
            continue
        try:
            results[key] = evaluate_repo(
                model, original_model, rows, dataset_type, loaded, seed_key, generate_in_subprocess, grade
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
    main()
