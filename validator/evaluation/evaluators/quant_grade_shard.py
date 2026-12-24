"""One data-parallel engine of a quant grade-mode generation: grpo_engine_shard.py with the layer check of loss scoring.

Usage: python -m validator.evaluation.evaluators.quant_grade_shard <shard_job_json_path> <output_json_path>

single_quant_grade.py starts one of these per GPU. Reads a QuantGradeShardJob and writes a QuantGradeShardOutput, or a
GrpoShardFailure naming the stage that failed: ENGINE_START (the model did not load), LAYER_CHECK (it loaded, but a
linear layer is not the task's spec or runs another kernel: quant_vllm.checked_kernel_classes, as single_quant holds it)
or GENERATION (anything after, and a broken image). The engine is grpo_vllm.VllmSampler, which loads a quantised
checkpoint as quant_vllm's engine does: its quantization_config decides the scheme, the config is read in HF format
only, weights are safetensors only and the tokenizer is the input model's. Humming's stream-K is off before the engine is
built (quant_vllm.disable_humming_stream_k), so a W3/W2 model samples the same tokens run to run.

Runs inside the quant evaluator image only (vLLM).
"""

import json
import logging
import os
import sys
from pathlib import Path

import validator.evaluation.constants as vcst


# In-process engine (LLM.apply_model reads the loaded layers); set before vLLM is imported.
os.environ.update(vcst.QUANT_VLLM_ENV)

from validator.evaluation.errors import describe_error
from validator.evaluation.errors import is_infra_error
from validator.evaluation.evaluators.quant import load_hub_config
from validator.evaluation.evaluators.quant_grade import QuantGradeShardJob
from validator.evaluation.evaluators.quant_grade import QuantGradeShardOutput
from validator.evaluation.grpo_generation import GrpoShardFailure
from validator.evaluation.grpo_generation import GrpoShardStage
from validator.evaluation.grpo_vllm import VllmSampler
from validator.evaluation.quant_loss import QuantKernelMismatch
from validator.evaluation.quant_vllm import checked_kernel_classes
from validator.evaluation.quant_vllm import disable_humming_stream_k
from validator.evaluation.quant_vllm import expected_kernels_for


logger = logging.getLogger(__name__)

# Each engine holds the whole model on its own GPU; the GPUs are used data parallel, never tensor parallel.
TENSOR_PARALLEL_SIZE = 1
CONFIG_FILENAME = "config.json"


def _served_config(job: QuantGradeShardJob) -> object:
    """The config.json the engine loaded: the local copy when it serves a local dir, else the repo's on the hub."""
    local = Path(job.served_path) / CONFIG_FILENAME
    return json.loads(local.read_text()) if local.is_file() else load_hub_config(job.repo)


def run_shard(job: QuantGradeShardJob) -> QuantGradeShardOutput | GrpoShardFailure:
    try:
        # A missing patch target is a broken image, never the submission's: reported as a generation (our) failure.
        disable_humming_stream_k()
        expected_kernels = expected_kernels_for(job.quant_spec) if job.quant_spec is not None else None
    except Exception as e:
        logger.error(f"Engine setup failed before loading {job.served_path}: {e}", exc_info=True)
        return GrpoShardFailure(stage=GrpoShardStage.GENERATION, error=describe_error(e), infra_error=True)
    try:
        sampler = VllmSampler(job.served_path, job.tokenizer, job.max_model_len, TENSOR_PARALLEL_SIZE)
    except Exception as e:
        logger.error(f"vLLM failed to load {job.served_path}: {e}", exc_info=True)
        return GrpoShardFailure(stage=GrpoShardStage.ENGINE_START, error=describe_error(e), infra_error=is_infra_error(e))
    try:
        kernel_classes = checked_kernel_classes(
            sampler.llm, job.quant_spec, expected_kernels, config_loader=lambda: _served_config(job)
        )
    except QuantKernelMismatch as e:
        return GrpoShardFailure(stage=GrpoShardStage.LAYER_CHECK, error=str(e), infra_error=False)
    except Exception as e:
        logger.error(f"Layer check of {job.served_path} could not run: {e}", exc_info=True)
        return GrpoShardFailure(stage=GrpoShardStage.GENERATION, error=describe_error(e), infra_error=is_infra_error(e))
    logger.info(f"{job.repo}: {len(kernel_classes)} quantised layers, kernels {sorted(set(kernel_classes.values()))}")
    try:
        samples = sampler.generate(job.requests, job.settings, job.stop_token_ids, job.deadline_unix)
    except Exception as e:
        logger.error(f"Generation failed for {job.served_path}: {e}", exc_info=True)
        return GrpoShardFailure(stage=GrpoShardStage.GENERATION, error=describe_error(e), infra_error=is_infra_error(e))
    return QuantGradeShardOutput(samples=samples, kernel_classes=kernel_classes)


def main() -> None:
    if len(sys.argv) != 3:
        print("Usage: python -m validator.evaluation.evaluators.quant_grade_shard <shard_job_json_path> <output_json_path>")
        sys.exit(1)
    job = QuantGradeShardJob.model_validate_json(Path(sys.argv[1]).read_text())
    result = run_shard(job)
    Path(sys.argv[2]).write_text(result.model_dump_json())
    logger.info(f"Wrote {len(job.requests)} requests' output for {job.served_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
