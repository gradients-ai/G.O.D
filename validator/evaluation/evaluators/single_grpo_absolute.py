"""Generation for one repo of a GRPO absolute-scoring evaluation, in its own process so the GPU is released on exit.

Usage: python -m validator.evaluation.evaluators.single_grpo_absolute <job_json_path> <output_json_path>

Reads a GrpoGenerationJob and writes a GrpoGenerationOutput, or a GrpoGenerationFailure saying whose fault it was. A LoRA
submission is merged into the original model on disk first and the merged directory is served. Grading is not done
here: evaluators/grpo_absolute.py grades the samples once this process has exited.

Whose fault a failure is. The miner is charged only for properties of the submission:

- the repo cannot be listed or downloaded because the hub refused it (missing, gated, a missing file), its config.json
  does not parse, it declares a shorter context than the evaluation needs, its safetensors are missing, malformed or
  truncated, or a tensor it shares with the original model has another shape or a non-float dtype (SubmissionUnusable);
- a submission that is not a fine-tune of the original model (model_checks.model_is_a_finetune) fails to start in the
  engine.

Everything else is ours (evaluation_error=True): hub outages, the original model, the test set (a prompt longer than
the original model's context), and an engine that fails to start on a fine-tune that passed the checks above. The
weights are on local disk before the engine starts, so a download failure never reaches the engine; an engine that
still fails on a model of the original's architecture fails for reasons of ours (memory, the engine core).

Runs inside the GRPO evaluator image only (torch, peft, transformers and vLLM).
"""

import gc
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Callable
from typing import TypeVar

import torch
from huggingface_hub import HfApi
from huggingface_hub import hf_hub_download
from huggingface_hub import snapshot_download
from huggingface_hub.errors import HfHubHTTPError
from huggingface_hub.errors import HFValidationError
from huggingface_hub.errors import NotASafetensorsRepoError
from huggingface_hub.errors import SafetensorsParsingError
from peft import PeftModel
from pydantic import BaseModel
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
CONFIG_FILE = "config.json"
SAFETENSORS_INDEX_FILE = "model.safetensors.index.json"
# Shard names are downloaded as allow_patterns: plain file names only, so no glob character or path reaches the hub client.
SHARD_FILE_NAME = re.compile(r"[A-Za-z0-9._-]+\.safetensors")
# The config keys vLLM derives a model's maximum length from (the smallest one present wins). Rope scaling is not
# applied here, so the limit can only be under-estimated: an original model refused for it is a task error, never a miner's.
CONTEXT_LENGTH_KEYS = (
    "max_position_embeddings",
    "n_positions",
    "max_seq_len",
    "seq_length",
    "model_max_length",
    "max_target_positions",
    "max_sequence_length",
    "max_seq_length",
    "seq_len",
)
QUANTIZATION_CONFIG_KEY = "quantization_config"
# vLLM serves in bfloat16 and casts these on load; any other dtype must equal the original model's for that tensor.
FLOAT_DTYPES = frozenset({"BF16", "F16", "F32"})
SAFETENSORS_DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}
SAFETENSORS_LENGTH_PREFIX_BYTES = 8
SAFETENSORS_MAX_HEADER_BYTES = 100 * 1024 * 1024
SAFETENSORS_METADATA_KEY = "__metadata__"
MAX_REPORTED_NAMES = 5

T = TypeVar("T")


class SubmissionUnusable(RuntimeError):
    """The submission could not be turned into a model to serve: the repo's fault."""


class TensorSpec(BaseModel):
    dtype: str  # safetensors dtype name
    shape: list[int]


class RepoListing(BaseModel):
    sha: str
    files: list[str]


class ModelToServe(BaseModel):
    path: str  # a local directory, or the original model's repo id
    is_finetune: bool


def _hf_token() -> str | None:
    return os.environ.get("HUGGINGFACE_TOKEN")


def _hub_refused(exc: BaseException) -> bool:
    """The hub answered about the repo itself (not found, gated, a missing file, an invalid id): the submission's fault.

    Only meaningful once is_infra_error is ruled out, which takes 5xx, 408 and 429 out of HfHubHTTPError.
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        if isinstance(current, (HfHubHTTPError, HFValidationError)):
            return True
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return False


def _fetch_from_submission(what: str, call: Callable[[], T]) -> T:
    """call(), with an outage re-raised (evaluation error), a hub refusal as SubmissionUnusable, and anything else
    re-raised as ours."""
    try:
        return call()
    except SubmissionUnusable:
        raise
    except Exception as e:
        if not is_infra_error(e) and _hub_refused(e):
            raise SubmissionUnusable(f"{what}: {describe_error(e)}") from e
        raise


def _list_repo(repo: str) -> RepoListing:
    # Not model_checks.check_for_lora: it answers False on any error, which would serve an adapter repo as a full model.
    info = HfApi().model_info(repo, token=_hf_token())
    return RepoListing(sha=info.sha, files=[sibling.rfilename for sibling in info.siblings or []])


def _merge_lora(repo: str, original_model: str, work_dir: Path) -> str:
    """The adapter merged into the original model (never the base its config names), saved as safetensors."""
    base = AutoModelForCausalLM.from_pretrained(
        original_model, torch_dtype=torch.bfloat16, device_map="cpu", trust_remote_code=False, token=_hf_token()
    )
    merged = PeftModel.from_pretrained(base, repo, token=_hf_token()).merge_and_unload()
    merged_dir = work_dir / "merged"
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    del merged, base
    gc.collect()
    return str(merged_dir)


def _read_json(path: str | Path) -> dict:
    with open(path) as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{Path(path).name} is not a JSON object")
    return data


def _text_config(config: dict) -> dict:
    """The language model's part of a config, as vLLM reads it (text_config for a multimodal config)."""
    text_config = config.get("text_config")
    return text_config if isinstance(text_config, dict) else config


def context_limit(config: dict) -> int | None:
    """The longest sequence the config allows, by the keys vLLM reads; None when it declares none."""
    text_config = _text_config(config)
    values = [
        value for key in CONTEXT_LENGTH_KEYS if isinstance(value := text_config.get(key), int) and not isinstance(value, bool)
    ]
    return min(values) if values else None


def original_model_config(original_model: str) -> dict:
    return _read_json(hf_hub_download(original_model, CONFIG_FILE, token=_hf_token()))


def _names(names: list[str]) -> str:
    shown = ", ".join(sorted(names)[:MAX_REPORTED_NAMES])
    return f"{shown} (+{len(names) - MAX_REPORTED_NAMES} more)" if len(names) > MAX_REPORTED_NAMES else shown


def structural_problem(
    submission: dict[str, TensorSpec], submission_config: dict, original: dict[str, TensorSpec], original_config: dict
) -> str | None:
    """Why the submission's tensors cannot load as a fine-tune of the original model, or None.

    Only certain failures are flagged: a tensor the original also has must keep its shape (the vocabulary dimension of
    the embedding and the head may follow the submission's own vocab_size), dtypes are floats vLLM casts or the
    original's own, and no quantization the original does not have. Tensors missing from the submission or added by it
    are not flagged: a legitimate save can drop what the original checkpoint carries beyond the model (multi-token
    prediction heads, rotary buffers).
    """
    if not submission:
        return "no tensors in the safetensors files"
    if submission_config.get(QUANTIZATION_CONFIG_KEY) != original_config.get(QUANTIZATION_CONFIG_KEY):
        return f"config.json {QUANTIZATION_CONFIG_KEY} differs from the original model's"
    bad_dtypes = [
        name
        for name, tensor in submission.items()
        if tensor.dtype not in FLOAT_DTYPES and (name not in original or original[name].dtype != tensor.dtype)
    ]
    if bad_dtypes:
        return f"tensors with a dtype vLLM cannot serve as bf16: {_names(bad_dtypes)}"
    original_vocab = _text_config(original_config).get("vocab_size")
    submission_vocab = _text_config(submission_config).get("vocab_size", original_vocab)
    mismatched = []
    for name, tensor in submission.items():
        expected = original.get(name)
        if expected is None:
            continue
        expected_shape = list(expected.shape)
        if len(expected_shape) == 2 and expected_shape[0] == original_vocab:
            expected_shape[0] = submission_vocab
        if tensor.shape != expected_shape:
            mismatched.append(f"{name} {tensor.shape} != {expected_shape}")
    if mismatched:
        return f"tensor shapes differ from the original model's: {_names(mismatched)}"
    return None


def read_safetensors_header(path: Path) -> dict[str, TensorSpec]:
    """The tensors a safetensors file declares, after checking the file is complete: the header parses, the data
    offsets tile the data region exactly and each tensor's byte length matches its dtype and shape. Reads the header
    only, never the tensor data. ValueError on any defect."""
    size = path.stat().st_size
    with path.open("rb") as f:
        prefix = f.read(SAFETENSORS_LENGTH_PREFIX_BYTES)
        if len(prefix) < SAFETENSORS_LENGTH_PREFIX_BYTES:
            raise ValueError(f"{path.name}: shorter than the header length prefix")
        header_bytes = int.from_bytes(prefix, "little")
        if header_bytes > SAFETENSORS_MAX_HEADER_BYTES or SAFETENSORS_LENGTH_PREFIX_BYTES + header_bytes > size:
            raise ValueError(f"{path.name}: header length {header_bytes} does not fit the file")
        try:
            header = json.loads(f.read(header_bytes))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise ValueError(f"{path.name}: header is not JSON") from e
    if not isinstance(header, dict):
        raise ValueError(f"{path.name}: header is not a JSON object")
    tensors: dict[str, TensorSpec] = {}
    spans: list[tuple[int, int, str]] = []
    for name, entry in header.items():
        if name == SAFETENSORS_METADATA_KEY:
            continue
        try:
            dtype, shape, (begin, end) = entry["dtype"], [int(d) for d in entry["shape"]], entry["data_offsets"]
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"{path.name}: malformed entry for {name}") from e
        element_bytes = SAFETENSORS_DTYPE_BYTES.get(dtype)
        if element_bytes is None:
            raise ValueError(f"{path.name}: unknown dtype {dtype} for {name}")
        numel = 1
        for dim in shape:
            numel *= dim
        if not isinstance(begin, int) or not isinstance(end, int) or end - begin != numel * element_bytes:
            raise ValueError(f"{path.name}: data offsets of {name} do not match its dtype and shape")
        tensors[name] = TensorSpec(dtype=dtype, shape=shape)
        spans.append((begin, end, name))
    position = 0
    for begin, end, name in sorted(spans):
        if begin != position:
            raise ValueError(f"{path.name}: data of {name} does not start where the previous tensor ends")
        position = end
    if SAFETENSORS_LENGTH_PREFIX_BYTES + header_bytes + position != size:
        raise ValueError(f"{path.name}: file is {size} bytes, its header accounts for {header_bytes + position + 8}")
    return tensors


def _remote_tensors(repo: str, revision: str | None) -> tuple[dict[str, TensorSpec], list[str]]:
    """Every tensor the repo's safetensors headers declare (hub metadata, headers only) and the files to download:
    model.safetensors, or the index and the shards it names."""
    metadata = HfApi().get_safetensors_metadata(repo, revision=revision, token=_hf_token())
    tensors = {
        name: TensorSpec(dtype=info.dtype, shape=list(info.shape))
        for file_metadata in metadata.files_metadata.values()
        for name, info in file_metadata.tensors.items()
    }
    files = sorted(metadata.files_metadata)
    return tensors, [SAFETENSORS_INDEX_FILE, *files] if metadata.sharded else files


def _full_model(
    job: GrpoGenerationJob, listing: RepoListing, original_config: dict, max_model_len: int, work_dir: Path
) -> ModelToServe:
    """The submission's config and weights on local disk, checked."""
    repo, revision = job.repo, listing.sha
    model_dir = work_dir / "model"

    config_path = _fetch_from_submission(
        f"{CONFIG_FILE} could not be downloaded",
        lambda: hf_hub_download(repo, CONFIG_FILE, revision=revision, local_dir=model_dir, token=_hf_token()),
    )
    try:
        submission_config = _read_json(config_path)
        config = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=False)
    except Exception as e:
        raise SubmissionUnusable(f"{CONFIG_FILE} could not be parsed: {describe_error(e)}") from e

    # vLLM refuses a max_model_len above the served model's own declared limit, so a shorter one is the submission's.
    declared = context_limit(submission_config)
    if context_limit(original_config) is not None and (declared is None or declared < max_model_len):
        raise SubmissionUnusable(
            f"{CONFIG_FILE} declares a context of {declared} tokens; the evaluation needs {max_model_len} "
            f"(the original model declares {context_limit(original_config)})"
        )

    # The original model's config is ours: an exception from here is an evaluation error.
    is_finetune = model_is_a_finetune(job.original_model, SimpleNamespace(config=config))

    def remote_tensors() -> tuple[dict[str, TensorSpec], list[str]]:
        try:
            return _remote_tensors(repo, revision)
        except NotASafetensorsRepoError as e:
            raise SubmissionUnusable("no safetensors weights (model.safetensors or model.safetensors.index.json)") from e
        except SafetensorsParsingError as e:
            raise SubmissionUnusable(f"unreadable safetensors header: {describe_error(e)}") from e

    tensors, files = _fetch_from_submission("safetensors metadata could not be read", remote_tensors)
    unsafe_names = [name for name in files if name != SAFETENSORS_INDEX_FILE and not SHARD_FILE_NAME.fullmatch(name)]
    if unsafe_names:
        raise SubmissionUnusable(f"safetensors shard names must be plain file names: {_names(unsafe_names)}")
    original_tensors, _ = _remote_tensors(job.original_model, None)
    problem = structural_problem(tensors, submission_config, original_tensors, original_config)
    if problem:
        raise SubmissionUnusable(problem)

    _fetch_from_submission(
        "weights could not be downloaded",
        lambda: snapshot_download(repo, revision=revision, allow_patterns=files, local_dir=model_dir, token=_hf_token()),
    )
    try:
        for name in files:
            if name != SAFETENSORS_INDEX_FILE:
                read_safetensors_header(model_dir / name)
    except (OSError, ValueError) as e:
        raise SubmissionUnusable(f"downloaded safetensors are not complete: {describe_error(e)}") from e
    return ModelToServe(path=str(model_dir), is_finetune=is_finetune)


def _model_to_serve(job: GrpoGenerationJob, original_config: dict, max_model_len: int, work_dir: Path) -> ModelToServe:
    """SubmissionUnusable for the submission's faults; any other exception is ours."""
    if job.repo == job.original_model:
        return ModelToServe(path=job.repo, is_finetune=False)
    listing = _fetch_from_submission("repo could not be listed", lambda: _list_repo(job.repo))
    if LORA_CONFIG_FILE not in listing.files:
        return _full_model(job, listing, original_config, max_model_len, work_dir)
    try:
        return ModelToServe(path=_merge_lora(job.repo, job.original_model, work_dir), is_finetune=True)
    except Exception as e:
        if is_infra_error(e):
            raise
        raise SubmissionUnusable(f"LoRA adapter could not be merged: {describe_error(e)}") from e


def generate(job: GrpoGenerationJob) -> GrpoGenerationOutput | GrpoGenerationFailure:
    # The original model's tokenizer, generation config and config are ours: any failure reading them is an evaluation
    # error.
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
        # The test set has a prompt the task's model cannot take with the token cap: the task's problem, never a miner's.
        error = (
            f"the longest prompt is {longest_prompt} tokens; with {settings.max_new_tokens} new tokens that needs "
            f"{max_model_len}, above the {limit} {job.original_model} supports"
        )
        logger.error(error)
        return GrpoGenerationFailure(error=error, evaluation_error=True)

    with tempfile.TemporaryDirectory(prefix="grpo-submission-") as work_dir:
        try:
            model = _model_to_serve(job, original_config, max_model_len, Path(work_dir))
        except SubmissionUnusable as e:
            logger.error(f"{job.repo} is unusable: {e}")
            return GrpoGenerationFailure(error=str(e), evaluation_error=False)
        except Exception as e:
            # Every fault of the submission is a SubmissionUnusable: whatever else fails (an outage, the original
            # model, our code) is ours.
            logger.error(f"Could not fetch {job.repo}: {e}", exc_info=True)
            return GrpoGenerationFailure(error=describe_error(e), evaluation_error=True)

        try:
            sampler = VllmSampler(model.path, job.original_model, max_model_len, max(1, torch.cuda.device_count()))
        except Exception as e:
            logger.error(f"vLLM failed to load {job.repo} from {model.path}: {e}", exc_info=True)
            # The weights are already on disk and checked. A fine-tune has the original's architecture, so its
            # memory needs are the original's: an engine that will not start on it (OOM, an engine-core crash) is ours.
            # One that is not a fine-tune can fail for its own differences, and that is the submission's.
            evaluation_error = is_infra_error(e) or job.repo == job.original_model or model.is_finetune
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
        is_finetune=model.is_finetune,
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
