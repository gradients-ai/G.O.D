"""One data-parallel llama.cpp engine of a quant grade-mode generation from a GGUF file (quant_grade_shard.py's contract).

Usage: python -m validator.evaluation.evaluators.quant_grade_llamacpp_shard <shard_job_json_path> <output_json_path>

single_quant_grade.py starts one of these per GPU for a GGUF task. Reads a QuantGradeShardJob whose served_path is the
.gguf file quant.local_model_for fetched and held to its layout check, and writes a QuantGradeShardOutput (kernel classes:
the stored type of every quantised tensor, quant_llamacpp.quantised_tensor_types, as a loss result records them) or a
GrpoShardFailure:

- GENERATION, infra_error: llama.cpp cannot offload to a GPU here, or logged a GPU fault while loading or generating;
- ENGINE_START: the file did not load in llama.cpp (the file's, as in loss scoring);
- GENERATION: anything after it loaded.

llama.cpp's GPU-fault messages are mirrored to job.gpu_fault_log as they are logged and the load-started line written
before the file is handed to llama.cpp, so when llama.cpp aborts the process the parent still tells a GPU fault from the
file's fault (quant.llamacpp_crash). The sampler is grpo_llamacpp.LlamaCppSampler.

Runs inside the quant evaluator image only (llama-cpp-python, transformers); imports no vLLM.
"""

import logging
import os
import sys
from pathlib import Path

import validator.evaluation.constants as vcst
from validator.evaluation.errors import describe_error
from validator.evaluation.errors import is_infra_error
from validator.evaluation.evaluators.quant_grade import QuantGradeShardJob
from validator.evaluation.evaluators.quant_grade import QuantGradeShardOutput
from validator.evaluation.grpo_generation import GrpoShardFailure
from validator.evaluation.grpo_generation import GrpoShardStage


logger = logging.getLogger(__name__)


def _hf_token() -> str | None:
    return os.environ.get("HUGGINGFACE_TOKEN")


def run_shard(job: QuantGradeShardJob) -> QuantGradeShardOutput | GrpoShardFailure:
    # Imported here: tests run this module without llama.cpp.
    from transformers import AutoTokenizer

    from validator.evaluation import quant_llamacpp
    from validator.evaluation.grpo_llamacpp import LlamaCppBackend
    from validator.evaluation.grpo_llamacpp import LlamaCppSampler

    try:
        if job.gpu_fault_log is not None:
            quant_llamacpp.mirror_gpu_faults_to(Path(job.gpu_fault_log))
        quant_llamacpp.require_gpu_offload()
        kernel_classes = quant_llamacpp.quantised_tensor_types(Path(job.served_path))
        tokenizer = AutoTokenizer.from_pretrained(job.tokenizer, trust_remote_code=False, token=_hf_token())
    except Exception as e:
        # Nothing of the file has been handed to llama.cpp yet (its header was read when it was checked), and the
        # tokenizer is the input model's: ours.
        logger.error(f"llama.cpp setup failed before loading {job.served_path}: {e}", exc_info=True)
        return GrpoShardFailure(stage=GrpoShardStage.GENERATION, error=describe_error(e), infra_error=True)
    quant_llamacpp.clear_llama_log()
    quant_llamacpp.mark_file_load_started()
    try:
        backend = LlamaCppBackend(job.served_path, job.max_model_len, vcst.QUANT_LLAMACPP_GRADE_SEQUENCES)
    except Exception as e:
        log = quant_llamacpp.llama_log_tail()
        if quant_llamacpp.gpu_fault_logged():
            logger.error(f"llama.cpp hit a GPU fault loading {job.served_path}: {log}")
            return GrpoShardFailure(stage=GrpoShardStage.GENERATION, error=f"GPU fault: {log}", infra_error=True)
        logger.error(f"llama.cpp failed to load {job.served_path}: {e}; llama.cpp log: {log or '(empty)'}", exc_info=True)
        error = f"{describe_error(e)}; llama.cpp log: {log or '(empty)'}"
        return GrpoShardFailure(stage=GrpoShardStage.ENGINE_START, error=error, infra_error=is_infra_error(e))
    sampler = LlamaCppSampler(backend, tokenizer)
    logger.info(f"{job.repo}: {len(kernel_classes)} quantised tensors, types {sorted(set(kernel_classes.values()))}")
    quant_llamacpp.clear_llama_log()
    try:
        samples = sampler.generate(job.requests, job.settings, job.stop_token_ids, job.deadline_unix)
    except Exception as e:
        log = quant_llamacpp.llama_log_tail()
        logger.error(f"Generation failed for {job.served_path}: {e}; llama.cpp log: {log or '(empty)'}", exc_info=True)
        infra = quant_llamacpp.gpu_fault_logged() or is_infra_error(e)
        return GrpoShardFailure(stage=GrpoShardStage.GENERATION, error=describe_error(e), infra_error=infra)
    return QuantGradeShardOutput(samples=samples, kernel_classes=kernel_classes)


def main() -> None:
    if len(sys.argv) != 3:
        print(
            "Usage: python -m validator.evaluation.evaluators.quant_grade_llamacpp_shard <shard_job_json_path> <output_json_path>"
        )
        sys.exit(1)
    job = QuantGradeShardJob.model_validate_json(Path(sys.argv[1]).read_text())
    result = run_shard(job)
    Path(sys.argv[2]).write_text(result.model_dump_json())
    logger.info(f"Wrote {len(job.requests)} requests' output for {job.served_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
