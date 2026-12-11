"""One data-parallel engine of a GRPO absolute-scoring generation: a full vLLM engine on the one GPU this process sees.

Usage: python -m validator.evaluation.evaluators.grpo_engine_shard <shard_job_json_path> <output_json_path>

single_grpo_absolute.py starts one of these per GPU, with CUDA_VISIBLE_DEVICES set to that GPU, after the model to serve
is on local disk. Reads a GrpoShardJob and writes a GrpoShardOutput, or a GrpoShardFailure naming the stage that failed;
whose fault that is, single_grpo_absolute decides. Runs inside the GRPO evaluator image only (vLLM).
"""

import logging
import sys
from pathlib import Path

from core.logging import get_logger
from validator.evaluation.errors import describe_error
from validator.evaluation.errors import is_infra_error
from validator.evaluation.grpo_generation import GrpoShardFailure
from validator.evaluation.grpo_generation import GrpoShardJob
from validator.evaluation.grpo_generation import GrpoShardOutput
from validator.evaluation.grpo_generation import GrpoShardStage
from validator.evaluation.grpo_vllm import VllmSampler


logger = get_logger(__name__)

# Each engine holds the whole model on its own GPU; the evaluation's GPUs are used data parallel, never tensor parallel.
TENSOR_PARALLEL_SIZE = 1


def run_shard(job: GrpoShardJob) -> GrpoShardOutput | GrpoShardFailure:
    try:
        sampler = VllmSampler(job.served_path, job.tokenizer, job.max_model_len, TENSOR_PARALLEL_SIZE)
    except Exception as e:
        logger.error(f"vLLM failed to load {job.served_path}: {e}", exc_info=True)
        return GrpoShardFailure(stage=GrpoShardStage.ENGINE_START, error=describe_error(e), infra_error=is_infra_error(e))
    try:
        samples = sampler.generate(job.requests, job.settings, job.stop_token_ids, job.deadline_unix)
    except Exception as e:
        logger.error(f"Generation failed for {job.served_path}: {e}", exc_info=True)
        return GrpoShardFailure(stage=GrpoShardStage.GENERATION, error=describe_error(e), infra_error=is_infra_error(e))
    return GrpoShardOutput(samples=samples)


def main() -> None:
    if len(sys.argv) != 3:
        print("Usage: python -m validator.evaluation.evaluators.grpo_engine_shard <shard_job_json_path> <output_json_path>")
        sys.exit(1)
    job = GrpoShardJob.model_validate_json(Path(sys.argv[1]).read_text())
    result = run_shard(job)
    Path(sys.argv[2]).write_text(result.model_dump_json())
    logger.info(f"Wrote {len(job.requests)} requests' output for {job.served_path}")


if __name__ == "__main__":
    # The evaluator image has no fiber, so get_logger returns a bare logger; without this nothing below WARNING prints.
    logging.basicConfig(level=logging.INFO)
    main()
