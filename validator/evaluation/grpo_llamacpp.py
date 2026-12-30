"""llama.cpp sampler for quant grade mode: GRPO samples from a GGUF file, as grpo_vllm.VllmSampler gives them from vLLM.

A GGUF task's upload loads only in llama.cpp, so an Affine compression task of that kind generates here
(evaluators/quant_grade_llamacpp_shard.py, one per GPU). Everything that decides what is graded is the vLLM sampler's:

- the same requests: prompts rendered by the input model's tokenizer and chat template, entered as token ids (the file's
  own tokenizer and chat template are never read, no BOS is added), each with its sample_seed;
- the same settings: temperature, top_k, top_p, max_new_tokens (grpo_generation.generation_settings);
- the same stops: the input model's generation_config eos ids plus its tokenizer's eos, as vLLM stops; llama.cpp's own
  end-of-generation list (from the file) is not used, since tokens are sampled here and never by llama.cpp;
- the same loop rule (grpo_loops.LoopDetector), fed every token as it is sampled; a sample it fires on is dropped from
  the batch at once and its text is its tokens up to where the rule fired;
- the same text: the input model's tokenizer decodes the tokens, skip_special_tokens as set; a sample ended by a stop
  token has that token in n_tokens but not in its text, as vLLM's detokenizer leaves it out;
- the same time limit: at deadline_unix every unfinished sample is kept as unfinished (scores 0), and RuntimeError when
  no sample finished at all.

Continuous batching over QUANT_LLAMACPP_GRADE_SEQUENCES parallel sequences, as llama-server's slots do: one context with
one KV stream per sequence (kv_unified off, each stream sized to the longest prompt plus max_new_tokens), every decode
call one batch of at most QUANT_LLAMACPP_N_BATCH tokens holding the next token of every running sample and, in what is
left, the prompts of samples just started. A finished sample's sequence is cleared and its slot takes the next request.

Where the samples can differ from vLLM's on the same model (parity gaps; none changes the settings, the prompts or the
grading, but a pass rate measured here is not sample-for-sample comparable with a vLLM one):

1. RNG. Each sample draws from llama.cpp's dist sampler (std::mt19937 seeded per sample, one uniform draw per token,
   inverse-CDF over the kept tokens), vLLM from a per-request torch generator (exponential race over the probabilities).
   The same seed gives different tokens. The seed is the sample's sample_seed reduced mod 2**32 - 1 (llama_seed): the
   dist sampler takes 32 bits, and 0xFFFFFFFF (LLAMA_DEFAULT_SEED) would mean a random seed.
2. Truncation order and ties. The chain is top-k, then top-p over the top-k renormalised probabilities, then temperature,
   then the draw. vLLM applies temperature first and the same top-k-then-top-p truncation; at temperature 1.0 the order
   makes no difference. top-p keeps the smallest prefix whose mass reaches p (llama.cpp) where vLLM drops the largest
   tail whose mass is at most 1 - p: the two can differ by one token at an exact boundary, and ties at the k-th logit
   are broken by each engine's own sort.
3. Numerics. Logits come from llama.cpp's CUDA kernels (its own matmul, attention and Gated DeltaNet kernels, an F16 KV
   cache), not vLLM's; the bf16 reference of the task is still measured in vLLM. Which kernel runs depends on the batch
   size, so, as in vLLM, a sample's tokens can depend on what else is in its batch.
4. Detokenisation. One decode of the kept tokens with the input model's tokenizer, where vLLM concatenates its
   incremental (DecodeStream) output; for a byte-level BPE tokenizer the two agree except where the tokenizer cleans up
   spaces (clean_up_tokenization_spaces), which vLLM's incremental path never does.
5. Not used on either side: min_p, repetition, presence and frequency penalties, logit bias. Prefix caching is off in
   both (no prompt KV is shared between a prompt's samples).
6. Scheduling. vLLM admits as many requests as its paged KV cache holds; here at most QUANT_LLAMACPP_GRADE_SEQUENCES run
   at once. That changes only how fast samples finish, so how many are unfinished at the time limit.

llama_cpp is imported by LlamaCppBackend alone (quant evaluator image only); the scheduling (generate_samples) needs
neither llama.cpp nor torch.
"""

import os
import time
from collections import deque
from dataclasses import dataclass
from dataclasses import field
from typing import Protocol

import validator.evaluation.constants as vcst
from core.logging import get_logger
from core.models.grpo_eval_models import GrpoGenerationSettings
from validator.evaluation.grpo_generation import GrpoGenerationRequest
from validator.evaluation.grpo_generation import GrpoSample
from validator.evaluation.grpo_loops import LoopDetector


logger = get_logger(__name__)

ALL_LAYERS_ON_GPU = -1
# llama_sampler_init_dist reads this seed as "pick a random one" (llama.h LLAMA_DEFAULT_SEED).
LLAMA_DEFAULT_SEED = 0xFFFFFFFF


def llama_seed(seed: int) -> int:
    """The 32-bit dist-sampler seed of a sample_seed: never LLAMA_DEFAULT_SEED, which llama.cpp reads as random."""
    return seed % LLAMA_DEFAULT_SEED


class TokenDecoder(Protocol):
    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str: ...


class Backend(Protocol):
    """The llama.cpp calls generation needs, so the scheduling is tested without llama.cpp (LlamaCppBackend in use)."""

    n_slots: int
    n_batch: int
    n_vocab: int

    def start(self, slot: int, seed: int, settings: GrpoGenerationSettings) -> None:
        """A fresh sequence in slot (empty memory) with its own sampler chain seeded with seed."""

    def decode(self, tokens: list[int], positions: list[int], slots: list[int], logits: list[bool]) -> None:
        """One llama_decode of the batch; RuntimeError when it fails."""

    def sample(self, slot: int, batch_index: int) -> int:
        """The next token of slot's sequence, drawn from the logits of batch_index of the last decode."""

    def release(self, slot: int) -> None:
        """Clear slot's sequence from memory and free its sampler."""


@dataclass
class _Running:
    index: int
    request: GrpoGenerationRequest
    slot: int
    detector: LoopDetector | None
    # Prompt tokens already in the batch; the prompt is in memory once fed == len(prompt).
    fed: int = 0
    tokens: list[int] = field(default_factory=list)
    # The batch index whose logits give this sequence's next token, after the decode just made.
    logits_at: int | None = None


def generate_samples(
    backend: Backend,
    decoder: TokenDecoder,
    requests: list[GrpoGenerationRequest],
    settings: GrpoGenerationSettings,
    stop_token_ids: list[int],
    deadline_unix: float | None = None,
) -> list[GrpoSample]:
    """One sample per request, in request order, by continuous batching over backend's slots (module docstring)."""
    stops = frozenset(stop_token_ids)
    for request in requests:
        if any(not 0 <= token < backend.n_vocab for token in request.prompt_token_ids):
            # The prompts are the input model's tokens and the file's vocabulary was held to its (quant_gguf).
            raise ValueError(f"a prompt holds a token id outside the file's vocabulary of {backend.n_vocab}")
        if not request.prompt_token_ids:
            raise ValueError("a prompt has no tokens")
    waiting = deque(range(len(requests)))
    free_slots = list(range(backend.n_slots - 1, -1, -1))
    running: dict[int, _Running] = {}
    samples: dict[int, GrpoSample] = {}
    progress = _Progress(len(requests))

    def finish(sequence: _Running, sample: GrpoSample) -> None:
        samples[sequence.index] = sample
        backend.release(sequence.slot)
        free_slots.append(sequence.slot)
        del running[sequence.slot]

    while waiting or running:
        if deadline_unix is not None and time.time() >= deadline_unix:
            for sequence in list(running.values()):
                finish(sequence, _unfinished(decoder, sequence, settings))
            for index in waiting:
                samples[index] = GrpoSample(text="", capped=False, unfinished=True, n_tokens=0)
            waiting.clear()
            break
        progress.maybe_log(samples)
        while free_slots and waiting:
            index = waiting.popleft()
            slot = free_slots.pop()
            backend.start(slot, llama_seed(requests[index].seed), settings)
            running[slot] = _Running(
                index=index,
                request=requests[index],
                slot=slot,
                detector=LoopDetector(settings.loop_stop) if settings.loop_stop else None,
            )

        tokens: list[int] = []
        positions: list[int] = []
        slots: list[int] = []
        logits: list[bool] = []

        def add(sequence: _Running, token: int, position: int, wants_logits: bool) -> None:
            if wants_logits:
                sequence.logits_at = len(tokens)
            tokens.append(token)
            positions.append(position)
            slots.append(sequence.slot)
            logits.append(wants_logits)

        # Every running sample's next token first, so a long prompt never holds back the samples already generating.
        for sequence in running.values():
            sequence.logits_at = None
            if sequence.tokens:
                add(sequence, sequence.tokens[-1], len(sequence.request.prompt_token_ids) + len(sequence.tokens) - 1, True)
        for sequence in running.values():
            prompt = sequence.request.prompt_token_ids
            room = backend.n_batch - len(tokens)
            if room <= 0:
                break
            if sequence.fed == len(prompt):
                continue
            last = min(len(prompt), sequence.fed + room)
            for position in range(sequence.fed, last):
                add(sequence, prompt[position], position, position == len(prompt) - 1)
            sequence.fed = last

        backend.decode(tokens, positions, slots, logits)

        for sequence in [sequence for sequence in running.values() if sequence.logits_at is not None]:
            token = backend.sample(sequence.slot, sequence.logits_at)
            sequence.tokens.append(token)
            progress.tokens += 1
            stop = sequence.detector.feed([token]) if sequence.detector else None
            if stop is not None:
                kept = sequence.tokens[:stop]
                text = decoder.decode(kept, skip_special_tokens=settings.skip_special_tokens)
                finish(sequence, GrpoSample(text=text, capped=False, looped=True, n_tokens=stop))
            elif token in stops:
                # vLLM's detokenizer leaves the stop token out of the text; it is counted in n_tokens.
                text = decoder.decode(sequence.tokens[:-1], skip_special_tokens=settings.skip_special_tokens)
                finish(sequence, GrpoSample(text=text, capped=False, n_tokens=len(sequence.tokens)))
            elif len(sequence.tokens) >= settings.max_new_tokens:
                text = decoder.decode(sequence.tokens, skip_special_tokens=settings.skip_special_tokens)
                finish(sequence, GrpoSample(text=text, capped=True, n_tokens=len(sequence.tokens)))

    progress.log(samples)
    unfinished = sum(1 for sample in samples.values() if sample.unfinished)
    if unfinished:
        if unfinished == len(requests):
            raise RuntimeError(f"no sample of {len(requests)} finished before the generation time limit")
        logger.warning(
            f"GPU {progress.device}: {unfinished} of {len(requests)} samples unfinished at the generation time limit; "
            f"each scores 0"
        )
    missing = [index for index in range(len(requests)) if index not in samples]
    if missing:
        raise RuntimeError(f"generation ended without an output for {len(missing)} requests")
    return [samples[index] for index in range(len(requests))]


def _unfinished(decoder: TokenDecoder, sequence: _Running, settings: GrpoGenerationSettings) -> GrpoSample:
    text = decoder.decode(sequence.tokens, skip_special_tokens=settings.skip_special_tokens)
    return GrpoSample(text=text, capped=False, unfinished=True, n_tokens=len(sequence.tokens))


class LlamaCppBackend:
    """One llama.cpp context over a GGUF file, every layer on the GPU, with n_slots sequences of max_model_len tokens."""

    def __init__(self, model_path: str, max_model_len: int, n_slots: int) -> None:
        import llama_cpp

        self._llama = llama_cpp
        self.n_slots = n_slots
        self.n_batch = vcst.QUANT_LLAMACPP_N_BATCH
        self._samplers: dict[int, object] = {}
        self._model = None
        self._ctx = None
        self._batch = None
        llama_cpp.llama_backend_init()
        model_params = llama_cpp.llama_model_default_params()
        model_params.n_gpu_layers = ALL_LAYERS_ON_GPU
        # The MTP block (a qwen35 file's nextn layer) is never used to sample: drafting would change nothing graded.
        model_params.load_mtp = False
        self._model = llama_cpp.llama_model_load_from_file(model_path.encode(), model_params)
        if not self._model:
            raise ValueError(f"llama.cpp could not load {model_path}")
        context_params = llama_cpp.llama_context_default_params()
        context_params.n_ctx = n_slots * max_model_len
        context_params.n_batch = self.n_batch
        context_params.n_ubatch = self.n_batch
        context_params.n_seq_max = n_slots
        # One KV stream per sequence: the samples share no prefix (llama.h's advice for n_seq_max > 1).
        context_params.kv_unified = False
        context_params.n_rs_seq = 0
        context_params.no_perf = True
        self._ctx = llama_cpp.llama_init_from_model(self._model, context_params)
        if not self._ctx:
            raise ValueError(f"llama.cpp could not create a context of {n_slots} x {max_model_len} tokens for {model_path}")
        self._memory = llama_cpp.llama_get_memory(self._ctx)
        self.n_vocab = llama_cpp.llama_vocab_n_tokens(llama_cpp.llama_model_get_vocab(self._model))
        self._batch = llama_cpp.llama_batch_init(self.n_batch, 0, 1)

    def _clear(self, slot: int) -> None:
        # A whole sequence can always be removed, the recurrent state of a hybrid (qwen35) model included.
        if not self._llama.llama_memory_seq_rm(self._memory, slot, -1, -1):
            raise RuntimeError(f"llama.cpp could not clear sequence {slot}")

    def start(self, slot: int, seed: int, settings: GrpoGenerationSettings) -> None:
        llama = self._llama
        self._clear(slot)
        chain = llama.llama_sampler_chain_init(llama.llama_sampler_chain_default_params())
        if settings.top_k > 0:
            llama.llama_sampler_chain_add(chain, llama.llama_sampler_init_top_k(settings.top_k))
        if settings.top_p < 1.0:
            llama.llama_sampler_chain_add(chain, llama.llama_sampler_init_top_p(settings.top_p, 1))
        llama.llama_sampler_chain_add(chain, llama.llama_sampler_init_temp(settings.temperature))
        llama.llama_sampler_chain_add(chain, llama.llama_sampler_init_dist(seed))
        self._samplers[slot] = chain

    def decode(self, tokens: list[int], positions: list[int], slots: list[int], logits: list[bool]) -> None:
        batch = self._batch
        n = len(tokens)
        if not 0 < n <= self.n_batch:
            raise RuntimeError(f"a batch of {n} tokens (at most {self.n_batch})")
        batch.n_tokens = n
        for i in range(n):
            batch.token[i] = tokens[i]
            batch.pos[i] = positions[i]
            batch.n_seq_id[i] = 1
            batch.seq_id[i][0] = slots[i]
            batch.logits[i] = 1 if logits[i] else 0
        status = self._llama.llama_decode(self._ctx, batch)
        if status != 0:
            # 1: no room in the KV cache (the context is sized so this cannot happen), 2: aborted, < 0: an error.
            raise RuntimeError(f"llama_decode returned {status} for a batch of {n} tokens")

    def sample(self, slot: int, batch_index: int) -> int:
        return int(self._llama.llama_sampler_sample(self._samplers[slot], self._ctx, batch_index))

    def release(self, slot: int) -> None:
        self._clear(slot)
        chain = self._samplers.pop(slot, None)
        if chain is not None:
            self._llama.llama_sampler_free(chain)

    def close(self) -> None:
        llama = self._llama
        for slot in list(self._samplers):
            llama.llama_sampler_free(self._samplers.pop(slot))
        if self._batch is not None:
            llama.llama_batch_free(self._batch)
            self._batch = None
        if self._ctx:
            llama.llama_free(self._ctx)
            self._ctx = None
        if self._model:
            llama.llama_model_free(self._model)
            self._model = None


class LlamaCppSampler:
    """grpo_vllm.VllmSampler's interface over a GGUF file in llama.cpp: backend holds the file, tokenizer is the input
    model's (it rendered the prompts' token ids and decodes the samples)."""

    def __init__(self, backend: Backend, tokenizer: TokenDecoder):
        self.backend = backend
        self.tokenizer = tokenizer

    def stop_token_ids(self, stop_token_ids: list[int]) -> list[int]:
        """What vLLM stops on: the given ids and the tokenizer's eos (vLLM ignores eos only when asked to)."""
        eos = getattr(self.tokenizer, "eos_token_id", None)
        return sorted(set(stop_token_ids) | ({int(eos)} if isinstance(eos, int) else set()))

    def generate(
        self,
        requests: list[GrpoGenerationRequest],
        settings: GrpoGenerationSettings,
        stop_token_ids: list[int],
        deadline_unix: float | None = None,
    ) -> list[GrpoSample]:
        return generate_samples(
            self.backend, self.tokenizer, requests, settings, self.stop_token_ids(stop_token_ids), deadline_unix
        )


class _Progress:
    """Periodic progress lines, as grpo_vllm logs them."""

    def __init__(self, total: int):
        self.total = total
        self.tokens = 0
        self.started = time.monotonic()
        self.last_logged = self.started
        self.device = os.environ.get("CUDA_VISIBLE_DEVICES", "default")

    def maybe_log(self, samples: dict[int, GrpoSample]) -> None:
        if time.monotonic() - self.last_logged >= vcst.GRPO_VLLM_PROGRESS_LOG_SECONDS:
            self.log(samples)

    def log(self, samples: dict[int, GrpoSample]) -> None:
        now = time.monotonic()
        self.last_logged = now
        elapsed = max(now - self.started, 1e-9)
        looped = sum(1 for sample in samples.values() if sample.looped)
        capped = sum(1 for sample in samples.values() if sample.capped)
        unfinished = sum(1 for sample in samples.values() if sample.unfinished)
        logger.info(
            f"GPU {self.device}: {len(samples)}/{self.total} requests finished ({looped} looped, {capped} capped, "
            f"{unfinished} unfinished), {self.tokens} tokens in {elapsed:.0f} s, {self.tokens / elapsed:.0f} tokens/s"
        )
