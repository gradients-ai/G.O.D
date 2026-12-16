import logging
import sys
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import validator.evaluation.constants as vcst
from core.models.quant_models import QuantTaskSpec
from core.models.quant_models import quant_kind_of
from validator.evaluation.errors import evaluation_error_result
from validator.evaluation.evaluators.quant import FixedConfigCheck
from validator.evaluation.evaluators.quant import QuantEvaluationArgs
from validator.evaluation.evaluators.quant import evaluate_repo
from validator.evaluation.evaluators.quant import load_hub_config
from validator.evaluation.evaluators.quant import load_results
from validator.evaluation.evaluators.quant import record_base_model_params
from validator.evaluation.evaluators.quant import save_results
from validator.evaluation.quant_loss import PromptLogprobEngine
from validator.evaluation.quant_loss import QuantEvalExample
from validator.evaluation.quant_loss import load_examples
from validator.evaluation.quant_vllm import VllmPromptLogprobEngine
from validator.evaluation.quant_vllm import checked_kernel_classes
from validator.evaluation.quant_vllm import disable_humming_stream_k
from validator.evaluation.quant_vllm import expected_kernels_for
from validator.evaluation.quant_vllm import resolved_model_config


logger = logging.getLogger(__name__)


def _fixed_spec(evaluation_args: QuantEvaluationArgs) -> QuantTaskSpec | None:
    """The spec every layer must match, or None on the freeform track."""
    spec, quant_format = evaluation_args.quant_spec, evaluation_args.quant_format
    if quant_format is None:
        return spec
    if spec is not None and quant_format.spec() != spec:
        raise ValueError(f"QUANT_FORMAT {quant_format.value} does not match QUANT_SPEC {spec.name}")
    return quant_format.spec()


def _loaded_spec(evaluation_args: QuantEvaluationArgs) -> QuantTaskSpec | None:
    """The spec the model vLLM loads is checked against (its config and every layer's format and kernel).

    None on the freeform track and for a kind prepared before scoring (evaluators/quant.py LOCAL_DECODERS), whose upload
    was held to its format there: a decoded kind (QUANT_DECODED_KINDS), where what is loaded here is the decoded bf16
    model, and a kind scored in llama.cpp (QUANT_LLAMACPP_KINDS), where it is the checked file.
    """
    spec = _fixed_spec(evaluation_args)
    if spec is None or quant_kind_of(spec) not in vcst.QUANT_DECODED_KINDS | vcst.QUANT_LLAMACPP_KINDS:
        return spec
    if evaluation_args.model_path is None:
        raise ValueError(f"a {spec.name} repo is scored from its prepared model, but no model_path was given")
    return None


def _scored_in_llamacpp(evaluation_args: QuantEvaluationArgs) -> bool:
    spec = _fixed_spec(evaluation_args)
    return spec is not None and quant_kind_of(spec) in vcst.QUANT_LLAMACPP_KINDS


class _Engine(NamedTuple):
    """The engine a repo is scored with: how it is built from a path, and what it reports per quantised layer."""

    name: str
    factory: Callable[[str], PromptLogprobEngine]
    layer_check: Callable[[PromptLogprobEngine], dict[str, str]]


def _llamacpp_engine(evaluation_args: QuantEvaluationArgs, max_prompt_len: int) -> _Engine:
    # Imported here: llama.cpp is loaded only for a kind it scores.
    from validator.evaluation.quant_llamacpp import LlamaCppPromptLogprobEngine
    from validator.evaluation.quant_llamacpp import quantised_tensor_types
    from validator.evaluation.quant_llamacpp import require_gpu_offload

    # Both before any file is loaded, and outside evaluate_repo: neither is the miner's scored fail.
    if evaluation_args.model_path is None:
        raise ValueError(f"{evaluation_args.repo} is a GGUF submission without its checked file (model_path)")
    require_gpu_offload()
    return _Engine(
        name="llama.cpp",
        factory=lambda path: LlamaCppPromptLogprobEngine(path, max_prompt_len),
        layer_check=lambda engine: quantised_tensor_types(Path(engine.model_path)),
    )


def _vllm_engine(evaluation_args: QuantEvaluationArgs, spec: QuantTaskSpec | None, max_prompt_len: int) -> _Engine:
    # Before any engine is built, and outside evaluate_repo: a missing patch target is an evaluation error, not the
    # miner's scored fail.
    disable_humming_stream_k()
    expected_kernels = expected_kernels_for(spec) if spec is not None else None
    return _Engine(
        name="vLLM",
        factory=lambda path: VllmPromptLogprobEngine(path, max_prompt_len, evaluation_args.original_model),
        layer_check=lambda engine: checked_kernel_classes(
            engine.llm, spec, expected_kernels, config_loader=lambda: load_hub_config(evaluation_args.repo)
        ),
    )


def _calibration_examples(evaluation_args: QuantEvaluationArgs) -> list[QuantEvalExample]:
    """The second example set of a bare reference run; empty when there is none."""
    if evaluation_args.calibration_dataset is None:
        return []
    examples = load_examples(Path(evaluation_args.calibration_dataset))
    if not examples:
        raise ValueError(f"quant calibration set {evaluation_args.calibration_dataset} has no examples")
    return examples


def run(evaluation_args: QuantEvaluationArgs) -> None:
    """Evaluate a single repo, in vLLM or (a QUANT_LLAMACPP_KINDS task's submission) in llama.cpp, and save its result
    to the shared results file."""
    results = load_results()
    repo, key = evaluation_args.repo, evaluation_args.saved_as
    if key in results:
        logger.info(f"Skipping {repo} as it's already evaluated")
        return

    try:
        spec = _loaded_spec(evaluation_args)
        examples = load_examples(Path(evaluation_args.dataset))
        if not examples:
            raise ValueError(f"quant test set {evaluation_args.dataset} has no examples")
        calibration_examples = _calibration_examples(evaluation_args)
        max_prompt_len = max(len(example.input_ids) for example in examples + calibration_examples)
        if _scored_in_llamacpp(evaluation_args):
            engine = _llamacpp_engine(evaluation_args, max_prompt_len)
        else:
            engine = _vllm_engine(evaluation_args, spec, max_prompt_len)
        result = evaluate_repo(
            repo=repo,
            examples=examples,
            engine_factory=engine.factory,
            layer_check=engine.layer_check,
            quant_spec=spec,
            config_check=FixedConfigCheck(base_model=evaluation_args.original_model, resolve=resolved_model_config),
            model_path=evaluation_args.model_path,
            eval_gpu=evaluation_args.eval_gpu,
            calibration_examples=calibration_examples,
            engine_name=engine.name,
        )
        if vcst.QUANT_CALIBRATION_REFERENCE_RESULT_KEY in result:
            results[vcst.QUANT_CALIBRATION_REFERENCE_RESULT_KEY] = result.pop(vcst.QUANT_CALIBRATION_REFERENCE_RESULT_KEY)
        results[key] = result
    except Exception as e:
        # evaluate_repo turns every fault of the submission into a quant_failure result, so whatever escapes it (the
        # hub unreachable, the Humming patch target missing, an empty test set) is an evaluation error, never the
        # miner's scored fail: the validator re-queues it.
        logger.error(f"Error evaluating {repo}: {e}", exc_info=True)
        results[key] = evaluation_error_result(e)
    finally:
        save_results(results)
        logger.info(f"Saved evaluation result for {repo}")

    try:
        record_base_model_params(evaluation_args.original_model)
    except Exception as e:
        logger.error(f"Error recording base model size: {e}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    if len(sys.argv) != 2:
        print("Usage: python -m validator.evaluation.evaluators.single_quant <serialized_quant_evaluation_args>")
        sys.exit(1)

    run(QuantEvaluationArgs.model_validate_json(sys.argv[1]))
