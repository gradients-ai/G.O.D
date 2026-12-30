"""Generation for one repo of a quant grade-mode evaluation (evaluators/quant_grade.py), in its own process.

Usage: python -m validator.evaluation.evaluators.single_quant_grade <job_json_path> <output_json_path>

Reads a QuantGradeJob and writes a QuantGradeOutput, or a GrpoGenerationFailure saying whose fault it was. Grading is not
done here: quant_grade.py grades the samples once this process has exited.

As single_grpo_absolute.py: prompts are rendered with the input model's tokenizer and chat template (the task's system
prompt first), stop tokens are the input model's, the GPUs are used data parallel (one full engine per GPU, rows dealt
between them, every request keeping its seed) and every engine stops at the job's deadline. Unlike it, the submission is
loaded as loss scoring loads it, quantised: no structural_problem or model_is_a_finetune check (both refuse a quantised
checkpoint). Instead, before any engine starts, a fixed or mixed repo is held to the config check of loss scoring
(quant.fixed_config_verdict), and every engine (quant_grade_shard.py) is held to its layer and kernel checks.

A GGUF file (job.llamacpp: the checked file quant.local_model_for fetched) generates in llama.cpp instead, one
quant_grade_llamacpp_shard.py per GPU with the same rows dealt the same way. Its layout was checked when it was fetched,
so no config or layer check runs here; the kernel classes reported are its quantised tensors' types. An engine that dies
by SIGABRT or SIGSEGV once it was handed the file is settled from its GPU-fault mirror (quant.llamacpp_crash): the file's
scored fail, or an evaluation error when llama.cpp logged a GPU fault.

Whose fault a failure is, as in loss scoring: a config that is not the spec, a repo the hub refuses, a model that fails to
load in vLLM (unless the failure is an outage or the model is the input model itself) and a layer or kernel mismatch are
the submission's; the input model, the test set, an outage and a failure while generating from a model that loaded are
ours (evaluation_error=True).

Runs inside the quant evaluator image only (torch, transformers and vLLM; llama-cpp-python for a GGUF file).
"""

import logging
import os
import signal
import sys
import tempfile
from pathlib import Path

import validator.evaluation.constants as vcst


# The engines run in-process (quant_vllm.collect_linear_layers reads the loaded layers through LLM.apply_model); set before
# vLLM is imported here, and inherited by every engine process this one starts.
os.environ.update(vcst.QUANT_VLLM_ENV)

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from validator.evaluation.errors import describe_error
from validator.evaluation.errors import is_infra_error
from validator.evaluation.evaluators.quant import FixedConfigCheck
from validator.evaluation.evaluators.quant import fixed_config_verdict
from validator.evaluation.evaluators.quant import llamacpp_crash
from validator.evaluation.evaluators.quant_grade import LLAMACPP_SHARD_MODULE
from validator.evaluation.evaluators.quant_grade import SHARD_MODULE
from validator.evaluation.evaluators.quant_grade import QuantGradeJob
from validator.evaluation.evaluators.quant_grade import QuantGradeOutput
from validator.evaluation.evaluators.quant_grade import QuantGradeShardJob
from validator.evaluation.evaluators.quant_grade import QuantGradeShardOutput
from validator.evaluation.evaluators.single_grpo_absolute import context_limit
from validator.evaluation.evaluators.single_grpo_absolute import gpu_devices
from validator.evaluation.evaluators.single_grpo_absolute import original_model_config
from validator.evaluation.evaluators.single_grpo_absolute import run_engine_shards
from validator.evaluation.grpo_generation import GrpoGenerationFailure
from validator.evaluation.grpo_generation import GrpoGenerationRequest
from validator.evaluation.grpo_generation import GrpoSample
from validator.evaluation.grpo_generation import GrpoShardFailure
from validator.evaluation.grpo_generation import GrpoShardStage
from validator.evaluation.grpo_generation import chat_template_sha256
from validator.evaluation.grpo_generation import generation_requests
from validator.evaluation.grpo_generation import group_samples
from validator.evaluation.grpo_generation import merge_shards
from validator.evaluation.grpo_generation import render_prompt
from validator.evaluation.grpo_generation import shard_requests
from validator.evaluation.grpo_vllm import original_stop_token_ids
from validator.evaluation.quant_vllm import resolved_model_config


logger = logging.getLogger(__name__)

# What vLLM reads of a checkpoint (quant_vllm: HF config, safetensors only); nothing else of the repo is downloaded.
SERVED_FILE_PATTERNS = ["config.json", "*.safetensors", "model.safetensors.index.json"]
# Which failure is reported when several engines fail: whether the model loads, then whether it is the spec, then the rest.
_FAILURE_ORDER = {GrpoShardStage.ENGINE_START: 0, GrpoShardStage.LAYER_CHECK: 1, GrpoShardStage.FILE_CRASH: 2}


def _hf_token() -> str | None:
    return os.environ.get("HUGGINGFACE_TOKEN")


def _download(repo: str, work_dir: Path) -> str:
    """The repo's config.json and safetensors in a local dir, so both engines load the same files and a hub failure is
    told apart from a model that does not load."""
    return snapshot_download(repo, allow_patterns=SERVED_FILE_PATTERNS, local_dir=work_dir / "model", token=_hf_token())


def generate_on_gpus(
    served_path: str,
    job: QuantGradeJob,
    max_model_len: int,
    requests: list[GrpoGenerationRequest],
    stop_token_ids: list[int],
) -> tuple[list[GrpoSample], dict[str, str]] | GrpoShardFailure:
    """Every request's sample in request order and the kernel class per quantised layer, from one checked engine per GPU;
    or the failure that stopped them (single_grpo_absolute.generate_on_gpus with the quant engine module)."""
    devices = gpu_devices()
    shards = shard_requests(requests, len(devices))
    with tempfile.TemporaryDirectory(prefix="quant-grade-faults-") as fault_dir:
        jobs = [
            QuantGradeShardJob(
                served_path=served_path,
                tokenizer=job.original_model,
                max_model_len=max_model_len,
                settings=job.settings,
                stop_token_ids=stop_token_ids,
                requests=shard,
                deadline_unix=job.deadline_unix,
                repo=job.repo,
                quant_spec=job.quant_spec,
                gpu_fault_log=str(Path(fault_dir) / f"shard-{index}.log") if job.llamacpp else None,
            )
            for index, shard in enumerate(shards)
        ]
        engine = "llama.cpp" if job.llamacpp else "vLLM"
        logger.info(
            f"Generating {len(requests)} samples of {job.repo} on {len(jobs)} {engine} engine(s), devices {devices[: len(jobs)]}"
        )
        results = run_engine_shards(
            jobs,
            devices[: len(jobs)],
            shard_module=LLAMACPP_SHARD_MODULE if job.llamacpp else SHARD_MODULE,
            output_type=QuantGradeShardOutput,
        )
        if job.llamacpp:
            results = [settle_llamacpp_shard(result, shard_job) for result, shard_job in zip(results, jobs)]
    failures = [result for result in results if isinstance(result, GrpoShardFailure) and result.stage != GrpoShardStage.STOPPED]
    if failures:
        return min(failures, key=lambda failure: _FAILURE_ORDER.get(failure.stage, len(_FAILURE_ORDER)))
    try:
        samples = merge_shards(requests, shards, [result.samples for result in results])
    except ValueError as e:
        return GrpoShardFailure(stage=GrpoShardStage.GENERATION, error=str(e), infra_error=False)
    kernel_classes: dict[str, str] = {}
    for result in results:
        kernel_classes.update(getattr(result, "kernel_classes", {}))
    return samples, kernel_classes


def settle_llamacpp_shard(
    result: QuantGradeShardOutput | GrpoShardFailure, shard_job: QuantGradeShardJob
) -> QuantGradeShardOutput | GrpoShardFailure:
    """A llama.cpp engine that died without writing its output, settled from its GPU-fault mirror as loss scoring settles
    it: FILE_CRASH (the file's) or a GENERATION failure of ours naming the GPU fault; anything else as it was."""
    if not isinstance(result, GrpoShardFailure) or result.returncode is None or shard_job.gpu_fault_log is None:
        return result
    crash = llamacpp_crash(result.returncode, Path(shard_job.gpu_fault_log), "generating from")
    if crash is None:
        return result
    stage = GrpoShardStage.GENERATION if crash.gpu_fault else GrpoShardStage.FILE_CRASH
    return GrpoShardFailure(stage=stage, error=crash.reason, infra_error=crash.gpu_fault, returncode=result.returncode)


def _failure_of(outcome: GrpoShardFailure, job: QuantGradeJob, served_path: str) -> GrpoGenerationFailure:
    engine = "llama.cpp" if job.llamacpp else "vLLM"
    if outcome.stage == GrpoShardStage.ENGINE_START:
        logger.error(f"{engine} failed to load {job.repo} from {served_path}: {outcome.error}")
        # As loss scoring: a model that does not load is the submission's, unless it is an outage or the input model.
        evaluation_error = outcome.infra_error or job.repo == job.original_model
        return GrpoGenerationFailure(
            error=f"model failed to load in {engine}: {outcome.error}", evaluation_error=evaluation_error
        )
    if outcome.stage == GrpoShardStage.FILE_CRASH:
        logger.error(f"{job.repo}: {outcome.error}")
        return GrpoGenerationFailure(error=outcome.error, evaluation_error=False)
    if outcome.stage == GrpoShardStage.LAYER_CHECK:
        logger.error(f"{job.repo} failed the layer check: {outcome.error}")
        return GrpoGenerationFailure(error=outcome.error, evaluation_error=False)
    logger.error(f"Generation failed for {job.repo}: {outcome.error}")
    return GrpoGenerationFailure(error=outcome.error, evaluation_error=True)


def generate(job: QuantGradeJob) -> QuantGradeOutput | GrpoGenerationFailure:
    # The input model's tokenizer, generation config and config are ours: any failure reading them is an evaluation error.
    try:
        tokenizer = AutoTokenizer.from_pretrained(job.original_model, trust_remote_code=False, token=_hf_token())
        prompts = [render_prompt(tokenizer, prompt, job.system_prompt) for prompt in job.prompts]
        stop_token_ids = original_stop_token_ids(job.original_model, _hf_token())
        original_config = original_model_config(job.original_model)
    except Exception as e:
        logger.error(f"Could not prepare prompts from {job.original_model}: {e}", exc_info=True)
        return GrpoGenerationFailure(error=describe_error(e), evaluation_error=True)

    settings = job.settings
    longest_prompt = max(len(prompt.token_ids) for prompt in prompts)
    max_model_len = longest_prompt + settings.max_new_tokens
    limit = context_limit(original_config)
    if limit is not None and max_model_len > limit:
        error = (
            f"the longest prompt is {longest_prompt} tokens; with {settings.max_new_tokens} new tokens that needs "
            f"{max_model_len}, above the {limit} {job.original_model} supports"
        )
        logger.error(error)
        return GrpoGenerationFailure(error=error, evaluation_error=True)

    if job.quant_spec is not None:
        try:
            verdict = fixed_config_verdict(
                job.repo, job.quant_spec, FixedConfigCheck(base_model=job.original_model, resolve=resolved_model_config)
            )
        except Exception as e:
            # Whatever escapes the check is ours (the hub unreachable, the input model's config).
            logger.error(f"Config check of {job.repo} could not run: {e}", exc_info=True)
            return GrpoGenerationFailure(error=describe_error(e), evaluation_error=True)
        if verdict is not None:
            reason = verdict.get("quant_failure")
            if reason is None:
                return GrpoGenerationFailure(error=str(verdict), evaluation_error=True)
            return GrpoGenerationFailure(error=reason, evaluation_error=False)

    if job.llamacpp and job.model_path is None:
        return GrpoGenerationFailure(error=f"{job.repo} is a GGUF submission without its checked file", evaluation_error=True)

    with tempfile.TemporaryDirectory(prefix="quant-grade-") as work_dir:
        served_path = job.model_path
        if served_path is None:
            try:
                served_path = _download(job.repo, Path(work_dir))
            except Exception as e:
                ours = is_infra_error(e) or job.repo == job.original_model
                logger.error(f"Could not download {job.repo}: {e}", exc_info=ours)
                return GrpoGenerationFailure(error=f"weights could not be downloaded: {describe_error(e)}", evaluation_error=ours)

        requests = generation_requests(prompts, job.seed_key, settings.samples_per_prompt)
        outcome = generate_on_gpus(served_path, job, max_model_len, requests, stop_token_ids)
        if isinstance(outcome, GrpoShardFailure):
            return _failure_of(outcome, job, served_path)
        samples, kernel_classes = outcome

    return QuantGradeOutput(
        is_finetune=True,
        chat_template_sha256=chat_template_sha256(tokenizer),
        prompt_opens_reasoning=[prompt.opens_reasoning for prompt in prompts],
        samples=group_samples(samples, len(prompts), settings.samples_per_prompt),
        kernel_classes=kernel_classes,
    )


def _exit_on_sigterm(signum, frame) -> None:
    # SystemExit unwinds through run_engine_shards' finally, which kills the engine process groups before this exits.
    raise SystemExit(128 + signum)


def main() -> None:
    signal.signal(signal.SIGTERM, _exit_on_sigterm)
    if len(sys.argv) != 3:
        print("Usage: python -m validator.evaluation.evaluators.single_quant_grade <job_json_path> <output_json_path>")
        sys.exit(1)
    job = QuantGradeJob.model_validate_json(Path(sys.argv[1]).read_text())
    result = generate(job)
    Path(sys.argv[2]).write_text(result.model_dump_json())
    logger.info(f"Wrote generation output for {job.repo}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
