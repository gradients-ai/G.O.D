"""Grade mode of the quant evaluator: an Affine compression task is scored on graded generations, not on test loss.

An Affine compression task is a quant task whose dataset_type is a GrpoDatasetType (tasks.models.is_affine_quant_task).
The dispatcher sets QUANT_GRADE_MODE=1 for it and evaluators/quant.py hands the run to run_grade_mode. Env, besides
quant.py's: DATASET_TYPE (the task's GrpoDatasetType JSON), GRPO_EVAL_SEED_KEY (the task id), and DATASET or DATASET_URL
holding GRPO eval rows (grpo_generation.load_rows), not tokenised examples.

Per repo, everything a loss scoring does except the loss:

- materialised as quant.py does (quant.local_model_for): a freeform repo's decoded model from DECODED_MODEL_URLS, an MLX
  upload decoded by LOCAL_DECODERS, a GGUF upload's one file fetched and held to its layout check (quant_llamacpp
  fetch_gguf_file) by LOCAL_DECODERS, a fixed or mixed checkpoint served as uploaded;
- single_quant_grade.py (one process per repo) runs the fixed-track config check (quant.fixed_config_verdict) and starts
  one vLLM engine per GPU (quant_grade_shard.py), each held to the layer and kernel checks of single_quant
  (quant_vllm.checked_kernel_classes) before it generates GRPO_EVAL_SAMPLES_PER_PROMPT samples of every test prompt with
  the GRPO evaluation settings (grpo_generation.generation_settings), as single_grpo_absolute does. A GGUF file
  (QUANT_LLAMACPP_KINDS) loads only in llama.cpp: its engines are quant_grade_llamacpp_shard.py instead, one llama.cpp
  context per GPU generating the same requests with the same settings, stops, loop rule and time limit
  (grpo_llamacpp, whose docstring lists where its samples can differ from vLLM's);
- the samples are graded here by the task's reward functions exactly as a GRPO absolute evaluation grades them
  (grpo_absolute.evaluate_repo: grpo_rewards.grade_in_workers, grpo_scoring.aggregate).

single_grpo_absolute's own submission checks (structural_problem, model_is_a_finetune) are not applied: they refuse every
quantised checkpoint. The structural check of a fixed repo runs in the validator before dispatch, as for loss scoring.

Result convention: the quant one, lower is better. pass rate = the mean sample score (grpo_scoring: the mean over prompts
and samples of the weighted, clipped reward; for the Affine math reward, the share of correct answers).
eval_loss = 1 - pass rate; per_example_losses = 1 - each prompt's mean sample score (the GRPO vector, unchanged). The
result is a QuantEvalSuccess like any quant result, so the quant ranking (r = eval_loss / the bf16 reference's), the fixed
paired crown, the freeform rule and every report read it unchanged. This is NOT the grpo_absolute convention
(eval_loss = mean score, higher is better), which no quant consumer reads.

Faults, as in loss scoring: a config or kernel mismatch, a repo the hub refuses and a model that fails to load (not an
outage) are scored fails; an outage, the input model, the reward functions and a failure while generating from a model
that loaded are evaluation errors. A sample cut by the generation time limit scores 0 (grpo_scoring), as in GRPO. A GGUF
file that fails its layout check is a scored fail before any engine starts; llama.cpp dying by SIGABRT or SIGSEGV once
it was handed the file is the file's scored fail unless llama.cpp logged a GPU fault (quant.llamacpp_crash), as in
loss scoring.

The bf16 reference (QUANT_REFERENCE_MODEL) is scored here only on a reference-only run, where it is the one repo: one
generation takes most of a deployment's time limit, so a deployment cannot generate for the reference and a submission
both. The reference pre-pass measures it before training and caches it (tournament/quant_reference_prepass.py).

The reward functions are self-tested before any model is loaded (grpo_absolute.self_test); a failure exits non-zero.
This module imports no torch or vLLM: the generation subprocess does.
"""

import logging
import os
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import TypeAdapter

import core.constants as core_cst
import validator.evaluation.constants as vcst
from core.models.dataset_models import GrpoDatasetType
from core.models.quant_models import AnyQuantFormat
from core.models.quant_models import QuantEvalGpu
from core.models.quant_models import QuantTaskSpec
from core.models.quant_models import quant_kind_of
from validator.evaluation.errors import EVALUATION_ERROR_RESULT_KEY
from validator.evaluation.errors import evaluation_error_result
from validator.evaluation.evaluators.grpo_absolute import Grade
from validator.evaluation.evaluators.grpo_absolute import GrpoSelfTestFailed
from validator.evaluation.evaluators.grpo_absolute import available_cpus
from validator.evaluation.evaluators.grpo_absolute import evaluate_repo as grade_samples
from validator.evaluation.evaluators.grpo_absolute import generate_in_subprocess
from validator.evaluation.evaluators.grpo_absolute import grading_processes
from validator.evaluation.evaluators.grpo_absolute import self_test
from validator.evaluation.evaluators.quant import QuantEvalSuccess
from validator.evaluation.evaluators.quant import _copy_reference_result
from validator.evaluation.evaluators.quant import _scored_fail
from validator.evaluation.evaluators.quant import fixed_spec
from validator.evaluation.evaluators.quant import load_results
from validator.evaluation.evaluators.quant import loaded_spec
from validator.evaluation.evaluators.quant import local_model_for
from validator.evaluation.evaluators.quant import record_base_model_params
from validator.evaluation.evaluators.quant import release_local_model
from validator.evaluation.evaluators.quant import save_results
from validator.evaluation.grpo_generation import GrpoEvalRow
from validator.evaluation.grpo_generation import GrpoGenerationFailure
from validator.evaluation.grpo_generation import GrpoGenerationJob
from validator.evaluation.grpo_generation import GrpoGenerationOutput
from validator.evaluation.grpo_generation import GrpoShardJob
from validator.evaluation.grpo_generation import GrpoShardOutput
from validator.evaluation.grpo_generation import load_rows
from validator.evaluation.grpo_generation import self_test_rows
from validator.evaluation.grpo_rewards import GradingChunk
from validator.evaluation.grpo_rewards import LoadedRewardFunction
from validator.evaluation.grpo_rewards import grade_in_workers
from validator.evaluation.grpo_scoring import GrpoEvalSuccess


logger = logging.getLogger(__name__)

GENERATION_MODULE = "validator.evaluation.evaluators.single_quant_grade"
SHARD_MODULE = "validator.evaluation.evaluators.quant_grade_shard"
LLAMACPP_SHARD_MODULE = "validator.evaluation.evaluators.quant_grade_llamacpp_shard"


class QuantGradeJob(GrpoGenerationJob):
    """A GrpoGenerationJob plus what loss scoring would load and check: model_path is the local model dir to serve (a
    decoded freeform or MLX model, or a checked .gguf file; None serves the repo as uploaded), quant_spec the spec its
    config and every loaded layer are held to (quant.loaded_spec: None on the freeform track, for a kind prepared before
    scoring and for a bf16 reference) and llamacpp whether model_path is a GGUF file generated from in llama.cpp."""

    model_config = ConfigDict(protected_namespaces=())

    model_path: str | None = None
    quant_spec: QuantTaskSpec | None = None
    llamacpp: bool = False


class QuantGradeOutput(GrpoGenerationOutput):
    """A GrpoGenerationOutput plus the kernel class per quantised layer, as loss scoring records it."""

    kernel_classes: dict[str, str] = {}


class QuantGradeShardJob(GrpoShardJob):
    """A GrpoShardJob plus the layer check: repo names the submission and quant_spec the spec every layer must match (None
    reports the kernels only). A llama.cpp engine's gpu_fault_log is where it mirrors llama.cpp's GPU-fault messages
    (quant_llamacpp.mirror_gpu_faults_to), so its parent can settle a crash."""

    repo: str
    quant_spec: QuantTaskSpec | None = None
    gpu_fault_log: str | None = None


class QuantGradeShardOutput(GrpoShardOutput):
    kernel_classes: dict[str, str] = {}


GRADE_RESULT = TypeAdapter(QuantGradeOutput | GrpoGenerationFailure)

Generate = Callable[[QuantGradeJob], QuantGradeOutput | GrpoGenerationFailure]


class QuantGradeRun(BaseModel):
    """What quant.main read from the env for a grade-mode run."""

    model_config = ConfigDict(protected_namespaces=())

    dataset: str
    original_model: str
    repos: list[str]
    quant_spec: QuantTaskSpec | None = None
    quant_format: AnyQuantFormat | None = None
    decoded_model_urls: dict = {}
    reference_model: str | None = None
    cached_references: dict[str, float] = {}
    eval_gpu: QuantEvalGpu


def pass_rate_result(graded: dict, kernel_classes: dict[str, str], eval_gpu: QuantEvalGpu | None) -> dict:
    """A graded GRPO result (grpo_scoring.GrpoEvalSuccess: eval_loss = mean sample score) as a quant result:
    eval_loss = 1 - pass rate, per_example_losses kept (already 1 - each prompt's mean sample score)."""
    success = GrpoEvalSuccess.model_validate(graded)
    return QuantEvalSuccess(
        eval_loss=1.0 - success.eval_loss,
        per_example_losses=success.per_example_losses,
        eval_set_fingerprint=success.eval_set_fingerprint,
        kernel_classes=kernel_classes,
        eval_gpu=eval_gpu,
    ).model_dump()


def grade_repo(
    repo: str,
    original_model: str,
    rows: list[GrpoEvalRow],
    dataset_type: GrpoDatasetType,
    loaded: list[LoadedRewardFunction],
    seed_key: str,
    generate: Generate,
    grade: Grade,
    model_path: str | None = None,
    quant_spec: QuantTaskSpec | None = None,
    eval_gpu: QuantEvalGpu | None = None,
    llamacpp: bool = False,
) -> dict:
    """The repo's results-file entry: a QuantEvalSuccess (eval_loss = 1 - pass rate), a scored fail (a fault of the
    submission: its generation failure says so) or an evaluation-error entry."""
    kernel_classes: dict[str, str] = {}

    def generate_with_checks(job: GrpoGenerationJob) -> GrpoGenerationOutput | GrpoGenerationFailure:
        outcome = generate(QuantGradeJob(**job.model_dump(), model_path=model_path, quant_spec=quant_spec, llamacpp=llamacpp))
        if isinstance(outcome, QuantGradeOutput):
            kernel_classes.update(outcome.kernel_classes)
        return outcome

    graded = grade_samples(repo, original_model, rows, dataset_type, loaded, seed_key, generate_with_checks, grade)
    if isinstance(graded, str):
        return _scored_fail(repo, graded, eval_gpu)
    if EVALUATION_ERROR_RESULT_KEY in graded:
        return graded
    result = pass_rate_result(graded, kernel_classes, eval_gpu)
    logger.info(
        f"{repo}: pass rate {1.0 - result['eval_loss']:.4f} (eval_loss {result['eval_loss']:.4f}) over {len(rows)} prompts, "
        f"{len(kernel_classes)} quantised layers"
    )
    return result


def generate_quant_in_subprocess(job: QuantGradeJob) -> QuantGradeOutput | GrpoGenerationFailure:
    """single_quant_grade for one repo, with grpo_absolute's kill rules and the Affine task's own time limit
    (AFFINE_QUANT_GENERATION_TIMEOUT_SECONDS)."""
    return generate_in_subprocess(
        job,
        module=GENERATION_MODULE,
        result_type=GRADE_RESULT,
        generation_timeout_seconds=vcst.AFFINE_QUANT_GENERATION_TIMEOUT_SECONDS,
    )


def load_task(dataset: str) -> tuple[GrpoDatasetType, list[GrpoEvalRow]]:
    """The task's GrpoDatasetType (DATASET_TYPE) and its eval rows; GrpoSelfTestFailed when either is unusable."""
    dataset_type = GrpoDatasetType.model_validate_json(os.environ.get("DATASET_TYPE", ""))
    if not dataset_type.reward_functions:
        raise GrpoSelfTestFailed("the task has no reward functions")
    rows = load_rows(Path(dataset), dataset_type)
    if not rows:
        raise GrpoSelfTestFailed(f"test set {dataset} has no rows")
    return dataset_type, rows


def run_grade_mode(run: QuantGradeRun, generate: Generate | None = None) -> None:
    """Grade every repo of the run into the shared results file (generate: generate_quant_in_subprocess unless given). A
    failing self-test raises before any model is loaded."""
    generate = generate or generate_quant_in_subprocess
    spec = fixed_spec(run.quant_spec, run.quant_format)
    # A GGUF task's files load only in llama.cpp: they generate there (quant_grade_llamacpp_shard), every other kind in vLLM.
    llamacpp = spec is not None and quant_kind_of(spec) in vcst.QUANT_LLAMACPP_KINDS
    dataset_type, rows = load_task(run.dataset)
    seed_key = os.environ.get(core_cst.GRPO_EVAL_SEED_KEY_ENV, "")
    if not seed_key:
        logger.warning(f"{core_cst.GRPO_EVAL_SEED_KEY_ENV} is unset: seeds are keyed by the empty string")
    loaded = self_test(dataset_type.reward_functions, rows, dataset_type, processes=1)
    sample_rows = self_test_rows(rows)
    cpus = available_cpus()

    def grade(chunks: list[GradingChunk]) -> list[list[list[float]]]:
        return grade_in_workers(dataset_type.reward_functions, sample_rows, chunks, grading_processes(len(chunks), cpus))

    reference_measured_here = bool(run.reference_model) and run.eval_gpu.reference_key not in run.cached_references
    if reference_measured_here and run.reference_model not in run.repos:
        logger.error(
            f"The bf16 reference {run.reference_model} has no cached result on {run.eval_gpu.reference_key}; grade mode "
            "does not measure it next to a submission (the reference pre-pass does)"
        )

    for repo in run.repos:
        if repo in load_results():
            logger.info(f"Skipping {repo} as it's already evaluated")
            continue
        local = local_model_for(repo, run.original_model, run.quant_spec, run.decoded_model_urls, run.eval_gpu)
        if not local.proceed:
            continue
        try:
            spec = loaded_spec(run.quant_spec, run.quant_format, local.model_path)
            result = grade_repo(
                repo,
                run.original_model,
                rows,
                dataset_type,
                loaded,
                seed_key,
                generate,
                grade,
                model_path=local.model_path,
                quant_spec=spec,
                eval_gpu=run.eval_gpu,
                llamacpp=llamacpp,
            )
        except Exception as e:
            # grade_repo turns every fault of the submission into its result, so whatever escapes is ours.
            logger.error(f"Error grading {repo}: {e}", exc_info=True)
            result = evaluation_error_result(e)
        finally:
            release_local_model(local)
        results = load_results()
        results[repo] = result
        save_results(results)

    if reference_measured_here and run.reference_model in run.repos:
        _copy_reference_result(run.reference_model)

    try:
        record_base_model_params(run.original_model)
    except Exception as e:
        logger.error(f"Error recording base model size: {e}")
