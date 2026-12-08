"""vLLM sampler for GRPO absolute scoring. Imported only inside the GRPO evaluator image.

Prompts go in as token ids from the original model's tokenizer, so a submission's tokenizer files and chat template are
never read. Weights are safetensors only, the config is parsed in HF format, and the submission's generation_config.json
supplies neither sampling defaults nor stop tokens: the stop tokens are the original model's.

Generation drives the engine step by step and receives each request's new tokens as they are produced, so the loop rule
(grpo_loops) runs on every sample as it grows and a sample it fires on is aborted at once, the way vLLM's own output
processor stops a request on a stop string. The rule reads only the sample's own tokens and aborting a request does not
touch any other request's seeded sampling, so which samples are stopped, and where, depends on the tokens alone.

The token budget (GrpoGenerationSettings.token_budget) is checked every GRPO_EVAL_TOKEN_BUDGET_CHECK_SECONDS: once the
running total of a group's samples, counting each unfinished one at the tokens it has so far, passes the group's budget,
the unfinished samples from that point on are aborted as over budget, so a model cannot make the evaluation run past its
budget. grpo_generation.apply_token_budget then fixes the cut from the token counts, so it does not depend on when the
check ran.
"""

import os
import time

import validator.evaluation.constants as vcst


# vLLM reads these at import time, so they are set here rather than trusted to the image.
os.environ.update(vcst.GRPO_VLLM_ENV)

from transformers import GenerationConfig
from vllm import LLM
from vllm import SamplingParams
from vllm.inputs import TokensPrompt
from vllm.sampling_params import RequestOutputKind

from core.logging import get_logger
from core.models.grpo_eval_models import GrpoGenerationSettings
from validator.evaluation.grpo_generation import GrpoGenerationRequest
from validator.evaluation.grpo_generation import GrpoSample
from validator.evaluation.grpo_generation import apply_token_budget
from validator.evaluation.grpo_generation import budget_group_positions
from validator.evaluation.grpo_generation import first_past_budget
from validator.evaluation.grpo_loops import LoopDetector


logger = get_logger(__name__)

FINISH_REASON_LENGTH = "length"
FINISH_REASON_STOP = "stop"
# The only ways a sample legitimately ends: a stop token, or the token cap. Anything else (an abort, an engine error)
# is the engine failing, never an answer: the sample is not scored, the generation fails as ours.
SAMPLE_FINISH_REASONS = frozenset({FINISH_REASON_STOP, FINISH_REASON_LENGTH})


def original_stop_token_ids(original_model: str, token: str | None) -> list[int]:
    """The eos ids of the original model's generation_config.json; empty when it has none (the tokenizer's eos still
    stops generation)."""
    try:
        config = GenerationConfig.from_pretrained(original_model, token=token)
    except OSError as e:
        if "generation_config.json" not in str(e):
            raise
        return []
    eos = config.eos_token_id
    if eos is None:
        return []
    return [int(eos)] if isinstance(eos, int) else [int(token_id) for token_id in eos]


class VllmSampler:
    def __init__(self, model_path: str, tokenizer: str, max_model_len: int, tensor_parallel_size: int):
        """tokenizer is the original model, whose tokenizer rendered the prompts' token ids and decodes the samples."""
        self.llm = LLM(
            model=model_path,
            tokenizer=tokenizer,
            tokenizer_mode=vcst.GRPO_VLLM_TOKENIZER_MODE,
            config_format=vcst.GRPO_VLLM_CONFIG_FORMAT,
            load_format=vcst.GRPO_VLLM_LOAD_FORMAT,
            generation_config=vcst.GRPO_VLLM_GENERATION_CONFIG,
            language_model_only=vcst.GRPO_VLLM_LANGUAGE_MODEL_ONLY,
            dtype="bfloat16",
            max_model_len=max_model_len,
            tensor_parallel_size=tensor_parallel_size,
            enable_prefix_caching=vcst.GRPO_VLLM_ENABLE_PREFIX_CACHING,
            seed=vcst.GRPO_VLLM_SEED,
            trust_remote_code=False,
        )
        self.tokenizer = self.llm.get_tokenizer()

    def generate(
        self, requests: list[GrpoGenerationRequest], settings: GrpoGenerationSettings, stop_token_ids: list[int]
    ) -> list[GrpoSample]:
        """One sample per request, in request order. A sample the loop rule fires on is aborted there: its text is its
        tokens up to and including the one that completed the repeat, decoded, and it is neither capped nor finished.
        requests must hold whole budget groups (grpo_generation.shard_requests); a sample past its group's token budget
        is aborted, or marked once finished, as over_budget (apply_token_budget)."""
        engine = self.llm.llm_engine
        detectors: dict[str, LoopDetector | None] = {}
        token_ids: dict[str, list[int]] = {}
        texts: dict[str, list[str]] = {}
        for index, request in enumerate(requests):
            request_id = str(index)
            params = SamplingParams(
                n=1,
                temperature=settings.temperature,
                top_p=settings.top_p,
                top_k=settings.top_k,
                max_tokens=settings.max_new_tokens,
                seed=request.seed,
                stop_token_ids=stop_token_ids,
                skip_special_tokens=settings.skip_special_tokens,
                output_kind=RequestOutputKind.DELTA,
            )
            engine.add_request(request_id, TokensPrompt(prompt_token_ids=request.prompt_token_ids), params)
            detectors[request_id] = LoopDetector(settings.loop_stop) if settings.loop_stop else None
            token_ids[request_id] = []
            texts[request_id] = []

        samples: dict[str, GrpoSample] = {}
        progress = _Progress(len(requests))
        budget_check = _BudgetCheck(requests, settings)
        while engine.has_unfinished_requests():
            progress.maybe_log(samples)
            for output in engine.step():
                request_id = output.request_id
                if request_id in samples:
                    continue
                completion = output.outputs[0]
                token_ids[request_id].extend(completion.token_ids)
                progress.tokens += len(completion.token_ids)
                texts[request_id].append(completion.text)
                detector = detectors[request_id]
                stop = detector.feed(list(completion.token_ids)) if detector else None
                if stop is not None:
                    engine.abort_request([request_id])
                    kept = token_ids[request_id][:stop]
                    text = self.tokenizer.decode(kept, skip_special_tokens=settings.skip_special_tokens)
                    samples[request_id] = GrpoSample(text=text, capped=False, looped=True, n_tokens=stop)
                elif output.finished:
                    if completion.finish_reason not in SAMPLE_FINISH_REASONS:
                        raise RuntimeError(
                            f"the engine ended request {request_id} with finish reason {completion.finish_reason!r}"
                        )
                    samples[request_id] = GrpoSample(
                        text="".join(texts[request_id]),
                        capped=completion.finish_reason == FINISH_REASON_LENGTH,
                        n_tokens=len(token_ids[request_id]),
                    )
                if request_id in samples:
                    del detectors[request_id], token_ids[request_id], texts[request_id]
            for request_id in budget_check.maybe_past_budget(samples, token_ids):
                engine.abort_request([request_id])
                samples[request_id] = GrpoSample(
                    text="".join(texts[request_id]), capped=False, over_budget=True, n_tokens=len(token_ids[request_id])
                )
                del detectors[request_id], token_ids[request_id], texts[request_id]
        progress.log(samples)
        missing = [request_id for request_id in map(str, range(len(requests))) if request_id not in samples]
        if missing:
            raise RuntimeError(f"the engine finished without an output for {len(missing)} requests")
        return apply_token_budget(requests, [samples[str(index)] for index in range(len(requests))], settings.token_budget)


class _BudgetCheck:
    """Which unfinished requests are already past their group's token budget, checked every
    GRPO_EVAL_TOKEN_BUDGET_CHECK_SECONDS (each check walks every request, too slow for every engine step)."""

    def __init__(self, requests: list[GrpoGenerationRequest], settings: GrpoGenerationSettings):
        self.budget = settings.token_budget
        self.groups = budget_group_positions(requests, self.budget) if self.budget else []
        self.last_checked = time.monotonic()

    def maybe_past_budget(self, samples: dict[str, GrpoSample], token_ids: dict[str, list[int]]) -> list[str]:
        """Request ids of unfinished requests at or after the first position where the running total of the group's
        token counts (an unfinished request's tokens so far, a lower bound on its length) passes the budget."""
        if self.budget is None or time.monotonic() - self.last_checked < vcst.GRPO_EVAL_TOKEN_BUDGET_CHECK_SECONDS:
            return []
        self.last_checked = time.monotonic()
        past: list[str] = []
        for positions in self.groups:
            ids = [str(position) for position in positions]
            counts = [samples[i].n_tokens if i in samples else len(token_ids[i]) for i in ids]
            cut = first_past_budget(counts, self.budget.tokens_per_sample * len(ids))
            if cut is not None:
                past.extend(i for i in ids[cut:] if i not in samples)
        return past


class _Progress:
    """Periodic progress lines for one engine: requests finished, looped and capped so far, and generated tokens/s."""

    def __init__(self, total: int):
        self.total = total
        self.tokens = 0
        self.started = time.monotonic()
        self.last_logged = self.started
        self.device = os.environ.get("CUDA_VISIBLE_DEVICES", "default")

    def maybe_log(self, samples: dict[str, GrpoSample]) -> None:
        if time.monotonic() - self.last_logged >= vcst.GRPO_VLLM_PROGRESS_LOG_SECONDS:
            self.log(samples)

    def log(self, samples: dict[str, GrpoSample]) -> None:
        now = time.monotonic()
        self.last_logged = now
        elapsed = max(now - self.started, 1e-9)
        looped = sum(1 for sample in samples.values() if sample.looped)
        capped = sum(1 for sample in samples.values() if sample.capped)
        over_budget = sum(1 for sample in samples.values() if sample.over_budget)
        logger.info(
            f"GPU {self.device}: {len(samples)}/{self.total} requests finished ({looped} looped, {capped} capped, "
            f"{over_budget} over budget), "
            f"{self.tokens} tokens in {elapsed:.0f} s, {self.tokens / elapsed:.0f} tokens/s"
        )
