"""Generation for one repo of a GRPO absolute-scoring evaluation, in its own process so the GPU is released on exit.

Usage: python -m validator.evaluation.evaluators.single_grpo_absolute <job_json_path> <output_json_path>

Reads a GrpoGenerationJob and writes a GrpoGenerationOutput, or a GrpoGenerationFailure saying whose fault it was. A LoRA
submission is merged into the original model on disk first and the merged directory is served. Grading is not done
here: evaluators/grpo_absolute.py grades the samples once this process has exited.

Runs inside the GRPO evaluator image only (torch, peft, transformers and vLLM).
"""

import gc
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from huggingface_hub import HfApi
from peft import PeftModel
from transformers import AutoConfig
from transformers import AutoModelForCausalLM
from transformers import AutoTokenizer

from core.logging import get_logger
from validator.evaluation.errors import describe_error
from validator.evaluation.errors import is_infra_error
from validator.evaluation.grpo_generation import GrpoGenerationFailure
from validator.evaluation.grpo_generation import GrpoGenerationJob
from validator.evaluation.grpo_generation import GrpoGenerationOutput
from validator.evaluation.grpo_generation import chat_template_sha256
from validator.evaluation.grpo_generation import generation_requests
from validator.evaluation.grpo_generation import group_samples
from validator.evaluation.grpo_generation import render_prompt
from validator.evaluation.grpo_vllm import VllmSampler
from validator.evaluation.grpo_vllm import original_stop_token_ids
from validator.evaluation.model_checks import model_is_a_finetune


logger = get_logger(__name__)

LORA_CONFIG_FILE = "adapter_config.json"


class SubmissionUnusable(RuntimeError):
    """The submission could not be turned into a model to serve: the repo's fault, unless the cause was an outage."""


def _hf_token() -> str | None:
    return os.environ.get("HUGGINGFACE_TOKEN")


def _is_lora(repo: str) -> bool:
    # Not model_checks.check_for_lora: it answers False on any error, which would serve an adapter repo as a full model.
    return LORA_CONFIG_FILE in HfApi().list_repo_files(repo, token=_hf_token())


def _merge_lora(repo: str, original_model: str) -> str:
    """The adapter merged into the original model (never the base its config names), saved as safetensors."""
    base = AutoModelForCausalLM.from_pretrained(
        original_model, torch_dtype=torch.bfloat16, device_map="cpu", trust_remote_code=False, token=_hf_token()
    )
    merged = PeftModel.from_pretrained(base, repo, token=_hf_token()).merge_and_unload()
    merged_dir = tempfile.mkdtemp(prefix="grpo-merged-")
    merged.save_pretrained(merged_dir, safe_serialization=True)
    del merged, base
    gc.collect()
    return merged_dir


def _is_finetune(original_model: str, repo: str) -> bool:
    try:
        config = AutoConfig.from_pretrained(repo, trust_remote_code=False, token=_hf_token())
        return model_is_a_finetune(original_model, SimpleNamespace(config=config))
    except Exception as e:
        logger.info(f"Problem with detection of finetune for {repo}: {e}")
        logger.info("Assuming False")
        return False


def _model_to_serve(job: GrpoGenerationJob) -> tuple[str, bool]:
    """(model path or repo id to load, is_finetune)."""
    if job.repo == job.original_model:
        return job.repo, False
    try:
        is_lora = _is_lora(job.repo)
    except Exception as e:
        if is_infra_error(e):
            raise
        raise SubmissionUnusable(f"repo could not be listed: {describe_error(e)}") from e
    if not is_lora:
        return job.repo, _is_finetune(job.original_model, job.repo)
    try:
        return _merge_lora(job.repo, job.original_model), True
    except Exception as e:
        if is_infra_error(e):
            raise
        raise SubmissionUnusable(f"LoRA adapter could not be merged: {describe_error(e)}") from e


def generate(job: GrpoGenerationJob) -> GrpoGenerationOutput | GrpoGenerationFailure:
    # The original model's tokenizer and generation config are ours: any failure reading them is an evaluation error.
    try:
        tokenizer = AutoTokenizer.from_pretrained(job.original_model, trust_remote_code=False, token=_hf_token())
        prompts = [render_prompt(tokenizer, prompt, job.system_prompt) for prompt in job.prompts]
        stop_token_ids = original_stop_token_ids(job.original_model, _hf_token())
    except Exception as e:
        logger.error(f"Could not prepare prompts from {job.original_model}: {e}", exc_info=True)
        return GrpoGenerationFailure(error=describe_error(e), evaluation_error=True)

    try:
        model_path, is_finetune = _model_to_serve(job)
    except SubmissionUnusable as e:
        return GrpoGenerationFailure(error=str(e), evaluation_error=False)
    except Exception as e:
        logger.error(f"Could not fetch {job.repo}: {e}", exc_info=True)
        return GrpoGenerationFailure(
            error=describe_error(e), evaluation_error=is_infra_error(e) or job.repo == job.original_model
        )

    settings = job.settings
    max_model_len = max(len(prompt.token_ids) for prompt in prompts) + settings.max_new_tokens
    try:
        sampler = VllmSampler(model_path, job.original_model, max_model_len, max(1, torch.cuda.device_count()))
    except Exception as e:
        logger.error(f"vLLM failed to load {job.repo} from {model_path}: {e}", exc_info=True)
        # A hub drop or a transport timeout says nothing about the model; the original model failing to load is ours.
        evaluation_error = is_infra_error(e) or job.repo == job.original_model
        return GrpoGenerationFailure(
            error=f"model failed to load in vLLM: {describe_error(e)}", evaluation_error=evaluation_error
        )

    # Generating from a model that loaded fails for reasons of ours (memory, the engine), not the submission's.
    requests = generation_requests(prompts, job.seed_key, settings.samples_per_prompt)
    try:
        samples = sampler.generate(requests, settings, stop_token_ids)
    except Exception as e:
        logger.error(f"Generation failed for {job.repo}: {e}", exc_info=True)
        return GrpoGenerationFailure(error=describe_error(e), evaluation_error=True)

    return GrpoGenerationOutput(
        is_finetune=is_finetune,
        chat_template_sha256=chat_template_sha256(tokenizer),
        prompt_opens_reasoning=[prompt.opens_reasoning for prompt in prompts],
        samples=group_samples(samples, len(prompts), settings.samples_per_prompt),
    )


def main() -> None:
    if len(sys.argv) != 3:
        print("Usage: python -m validator.evaluation.evaluators.single_grpo_absolute <job_json_path> <output_json_path>")
        sys.exit(1)
    job = GrpoGenerationJob.model_validate_json(Path(sys.argv[1]).read_text())
    result = generate(job)
    Path(sys.argv[2]).write_text(result.model_dump_json())
    logger.info(f"Wrote generation output for {job.repo}")


if __name__ == "__main__":
    main()
