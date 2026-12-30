"""llama.cpp prompt-logprob engine: scores a GGUF file as llama.cpp runs it.

A GGUF task's upload is loaded in llama.cpp itself (llama-cpp-python, built with CUDA at QUANT_LLAMA_CPP_COMMIT), fully on
the GPU, and scored on the same tokenised rows and with the same loss (quant_loss) as every other compression task:

- Rows enter as token ids, exactly as stored. Nothing is tokenised and no BOS is added; the file's own tokenizer and chat
  template are never used.
- Each row is evaluated alone from an empty context, in batches of QUANT_LLAMACPP_N_BATCH tokens (logical and physical
  batch). The logits of every position are kept and turned into log-probabilities in float64, on the GPU: a 2,048-token
  row over a 150k vocabulary is 300M logits, which a CPU log-softmax took over a second per row on.
- The context is sized to the longest row.

fetch_gguf_file downloads the one .gguf file of a repo at a pinned commit and holds the bytes it got to the layout check
(quant_gguf) before anything is loaded.

Imported only inside the quant evaluator image, by single_quant when the task's kind is in QUANT_LLAMACPP_KINDS.
"""

import collections
import ctypes
import logging
import os
import re
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download

import validator.evaluation.constants as vcst
from core.models.quant_models import QuantGgufSpec
from validator.evaluation.errors import EvaluationRetryableError
from validator.evaluation.quant_gguf import GGML_TYPES
from validator.evaluation.quant_gguf import GgufFormatError
from validator.evaluation.quant_gguf import GgufHeader
from validator.evaluation.quant_gguf import allows_quantisation
from validator.evaluation.quant_gguf import base_checkpoint_facts
from validator.evaluation.quant_gguf import expected_gguf_base
from validator.evaluation.quant_gguf import find_gguf_upload
from validator.evaluation.quant_gguf import gguf_layout_failure
from validator.evaluation.quant_gguf import parse_gguf_header
from validator.evaluation.quant_loss import QuantScoringError
from validator.evaluation.quant_structure import StructuralMismatch
from validator.evaluation.quant_structure import fetch_model_config


logger = logging.getLogger(__name__)

ALL_LAYERS_ON_GPU = -1


class GgufSubmissionInvalid(Exception):
    """The upload is not the task's GGUF file type: the miner's scored fail, with the reason."""


class LlamaCppGpuFault(EvaluationRetryableError):
    """llama.cpp's own log shows a GPU fault (out of memory, a CUDA error) while loading a file: an evaluation error, so
    the file is scored again later instead of being blamed for the GPU."""


class LlamaCppUnavailable(RuntimeError):
    """llama.cpp cannot offload to a GPU in this container: an evaluation error, never a scored fail."""


def read_gguf_header(path: Path) -> GgufHeader:
    with open(path, "rb") as f:
        return parse_gguf_header(f.read)


def fetch_gguf_file(
    original_model: str, repo: str, spec: QuantGgufSpec, dest: Path, token: str | None, *, decoded: bool = False
) -> Path:
    """Download the repo's .gguf file into dest and hold it to the task's layout (decoded: the file is decoded to bf16, not
    run in llama.cpp; see quant_gguf.expected_gguf_base).

    Raises GgufSubmissionInvalid when the upload is not the task's file type (a scored fail). Anything else (the hub, the
    input model, the disk) is not the miner's: it propagates as an evaluation error.
    """
    base = expected_gguf_base(
        fetch_model_config(original_model, token), *base_checkpoint_facts(original_model, token), decoded=decoded
    )
    try:
        upload = find_gguf_upload(repo, token)
    except StructuralMismatch as e:
        raise GgufSubmissionInvalid(f"structural: {e}") from e
    if upload.size > base.max_file_bytes:
        raise GgufSubmissionInvalid(
            f"structural: the file is {upload.size} bytes, over the {base.max_file_bytes} a {spec.name} file can need"
        )
    path = Path(hf_hub_download(repo, upload.filename, revision=upload.revision, local_dir=dest, token=token))
    try:
        header = read_gguf_header(path)
    except GgufFormatError as e:
        raise GgufSubmissionInvalid(f"structural: {e}") from e
    failure = gguf_layout_failure(header, os.path.getsize(path), base, spec)
    if failure is not None:
        raise GgufSubmissionInvalid(failure)
    logger.info(f"Downloaded {repo}/{upload.filename} ({spec.name}, {upload.size} bytes) to {path}")
    return path


def quantised_tensor_types(path: Path) -> dict[str, str]:
    """The stored type of every tensor llama-quantize quantises, by name: what a GGUF result records where a vLLM
    result records its kernel classes."""
    header = read_gguf_header(path)
    return {tensor.name: GGML_TYPES[tensor.type_id][0] for tensor in header.tensors if allows_quantisation(tensor)}


def logprobs_of_next_tokens(logits: np.ndarray, token_ids: list[int], rows_per_step: int) -> list[float]:
    """log p(token_ids[t + 1] | tokens up to t) for every row t of logits but the last, in float64 on the CPU.

    logits is [len(token_ids), vocabulary]: row t is the model's output after token t. The reference the GPU version is
    tested against; the engine uses logprobs_of_next_tokens_on_gpu.
    """
    targets = np.asarray(token_ids[1:], dtype=np.int64)
    logprobs: list[float] = []
    for first in range(0, len(targets), rows_per_step):
        rows = np.asarray(logits[first : first + rows_per_step][: len(targets) - first], dtype=np.float64)
        peak = rows.max(axis=1, keepdims=True)
        log_norm = peak[:, 0] + np.log(np.exp(rows - peak).sum(axis=1))
        picked = rows[np.arange(len(rows)), targets[first : first + len(rows)]]
        logprobs.extend((picked - log_norm).tolist())
    return logprobs


def logprobs_of_next_tokens_on_gpu(
    logits: np.ndarray, token_ids: list[int], rows_per_step: int, device: str = "cuda"
) -> list[float]:
    """logprobs_of_next_tokens, computed the same way (float64, max-shifted) in torch on the given device.

    Each step copies rows_per_step rows of float32 logits to the device. CUDA reductions over a fixed shape are run to
    run identical, so a file's loss stays repeatable.
    """
    import torch

    n_targets = len(token_ids) - 1
    if n_targets <= 0:
        return []
    targets = torch.as_tensor(token_ids[1:], dtype=torch.int64, device=device)
    steps = []
    for first in range(0, n_targets, rows_per_step):
        last = min(n_targets, first + rows_per_step)
        rows = torch.from_numpy(np.ascontiguousarray(logits[first:last], dtype=np.float32)).to(device).double()
        peak = rows.max(dim=1, keepdim=True).values
        log_norm = peak[:, 0] + (rows - peak).exp().sum(dim=1).log()
        picked = rows.gather(1, targets[first:last, None])[:, 0]
        steps.append(picked - log_norm)
    return torch.cat(steps).cpu().tolist()


def require_gpu_offload() -> None:
    """Raise LlamaCppUnavailable unless this llama.cpp build can put a model on a GPU. Called before any file is loaded,
    so a CPU-only build or container is an evaluation error and never a submission's failed load."""
    import llama_cpp

    if not llama_cpp.llama_supports_gpu_offload():
        raise LlamaCppUnavailable("this llama.cpp build or container cannot offload to a GPU")
    logger.info(f"llama.cpp system info: {llama_cpp.llama_print_system_info().decode(errors='replace').strip()}")


# What llama.cpp logs while loading a file (verbose=False sends nothing to stderr): its tail goes into the reason of a
# failed load, and a GPU fault in it makes the failure ours (LlamaCppGpuFault).
_LLAMA_LOG: collections.deque[str] = collections.deque(maxlen=vcst.QUANT_LLAMACPP_LOG_FRAGMENTS)
_LLAMA_LOG_CALLBACK = None
# Where every GPU-fault message is also appended as it is logged (mirror_gpu_faults_to), or None.
_GPU_FAULT_MIRROR: Path | None = None


def mirror_gpu_faults_to(path: Path) -> None:
    """Append every GPU-fault message llama.cpp logs from now on to path, as it is logged: when llama.cpp then aborts the
    process (ggml's CUDA error handler logs and aborts), the parent still reads that the GPU was at fault."""
    global _GPU_FAULT_MIRROR
    _GPU_FAULT_MIRROR = path
    # Installed now, before require_gpu_offload starts the CUDA backend: a CUDA error there is logged, then aborts.
    _capture_llama_log()


def mark_file_load_started() -> None:
    """Write vcst.QUANT_LLAMACPP_FILE_LOAD_STARTED to the mirror: from here on a crash with no GPU fault logged is the file's."""
    if _GPU_FAULT_MIRROR is None:
        return
    with open(_GPU_FAULT_MIRROR, "a", encoding="utf-8") as mirror:
        mirror.write(vcst.QUANT_LLAMACPP_FILE_LOAD_STARTED + "\n")


def _log_fragment(text: str) -> None:
    _LLAMA_LOG.append(text)
    if _GPU_FAULT_MIRROR is not None and _gpu_fault_message(text):
        try:
            with open(_GPU_FAULT_MIRROR, "a", encoding="utf-8") as mirror:
                mirror.write(text.rstrip("\n") + "\n")
        except OSError as e:
            logger.error(f"Could not mirror a llama.cpp GPU fault to {_GPU_FAULT_MIRROR}: {e}")


def _capture_llama_log() -> None:
    """Route llama.cpp's (and ggml's) log into _LLAMA_LOG, once per process."""
    global _LLAMA_LOG_CALLBACK
    if _LLAMA_LOG_CALLBACK is not None:
        return
    import llama_cpp

    @llama_cpp.llama_log_callback
    def _append(level, text, user_data):
        _log_fragment(text.decode("utf-8", errors="replace") if text else "")

    llama_cpp.llama_log_set(_append, ctypes.c_void_p(0))
    _LLAMA_LOG_CALLBACK = _append  # held so ctypes never frees the callback


def llama_log_tail() -> str:
    return "".join(_LLAMA_LOG)[-vcst.QUANT_LLAMACPP_LOG_TAIL_CHARS :].strip()


def gpu_fault_logged() -> bool:
    """Whether llama.cpp logged a GPU fault since the log was last cleared: a whole message from the CUDA backend or an
    allocator (vcst.QUANT_LLAMACPP_GPU_LOG_PREFIXES) naming one, or the load error of a GPU buffer. Each message is
    judged whole, so text from the file (a metadata value, an error quoting one) can never make a failure ours."""
    return any(_gpu_fault_message(fragment) for fragment in _LLAMA_LOG)


def _gpu_fault_message(fragment: str) -> bool:
    message = fragment.strip().lower()
    if re.fullmatch(vcst.QUANT_LLAMACPP_GPU_LOAD_ERROR, message):
        return True
    return message.startswith(vcst.QUANT_LLAMACPP_GPU_LOG_PREFIXES) and any(
        marker in message for marker in vcst.QUANT_LLAMACPP_GPU_FAULT_MARKERS
    )


class LlamaCppPromptLogprobEngine:
    """PromptLogprobEngine over one GGUF file, with every layer on the GPU."""

    def __init__(self, model_path: str, max_prompt_len: int) -> None:
        import llama_cpp

        self.model_path = model_path
        _capture_llama_log()
        _LLAMA_LOG.clear()
        mark_file_load_started()
        try:
            self.llm = llama_cpp.Llama(
                model_path=model_path,
                n_gpu_layers=ALL_LAYERS_ON_GPU,
                n_ctx=max_prompt_len,
                n_batch=vcst.QUANT_LLAMACPP_N_BATCH,
                n_ubatch=vcst.QUANT_LLAMACPP_N_BATCH,
                seed=vcst.QUANT_LLAMACPP_SEED,
                logits_all=True,
                verbose=False,
            )
        except Exception as e:
            log = llama_log_tail()
            if gpu_fault_logged():
                raise LlamaCppGpuFault(f"llama.cpp hit a GPU fault loading {model_path}: {log}") from e
            raise ValueError(f"{e}; llama.cpp log: {log or '(empty)'}") from e

    def prompt_logprobs(self, token_ids: list[int]) -> list[float | None]:
        n_vocab = self.llm.n_vocab()
        if any(not 0 <= token < n_vocab for token in token_ids):
            # The rows are the input model's tokens and the file's token list was held to its vocabulary.
            raise QuantScoringError(f"a row holds a token id outside the file's vocabulary of {n_vocab}")
        self.llm.reset()
        _LLAMA_LOG.clear()
        try:
            self.llm.eval(token_ids)
        except Exception as e:
            # The file loaded, so a failed decode is the file's, unless llama.cpp's log shows the GPU at fault.
            log = llama_log_tail()
            if gpu_fault_logged():
                raise LlamaCppGpuFault(f"llama.cpp hit a GPU fault evaluating a row: {log}") from e
            raise QuantScoringError(f"llama.cpp failed to evaluate a row: {e}; llama.cpp log: {log or '(empty)'}") from e
        logits = self.llm.scores[: len(token_ids)]
        return [None, *logprobs_of_next_tokens_on_gpu(logits, token_ids, vcst.QUANT_LLAMACPP_LOGPROB_ROWS)]
