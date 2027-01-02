"""vLLM sampler for GRPO absolute scoring. Imported only inside the GRPO evaluator image.

Prompts go in as token ids from the original model's tokenizer, so a submission's tokenizer files and chat template are
never read. Weights are safetensors only, the config is parsed in HF format, and the submission's generation_config.json
supplies neither sampling defaults nor stop tokens: the stop tokens are the original model's.

Generation drives the engine step by step and receives each request's new tokens as they are produced, so the loop rule
(grpo_loops) runs on every sample as it grows and a sample it fires on is aborted at once, the way vLLM's own output
processor stops a request on a stop string. The rule reads only the sample's own tokens and aborting a request does not
touch any other request's seeded sampling, so which samples are stopped, and where, depends on the tokens alone.

At the generation's time limit (deadline_unix) every unfinished request is aborted and kept as an unfinished sample,
which scores 0. An engine that finished no sample at all by then produced nothing to score: that is the engine's failure
(RuntimeError), not the model's.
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
        self,
        requests: list[GrpoGenerationRequest],
        settings: GrpoGenerationSettings,
        stop_token_ids: list[int],
        deadline_unix: float | None = None,
    ) -> list[GrpoSample]:
        """One sample per request, in request order. A sample the loop rule fires on is aborted there: its text is its
        tokens up to and including the one that completed the repeat, decoded, and it is neither capped nor finished. At
        deadline_unix the unfinished requests are aborted and returned as unfinished samples."""
        engine = self.llm.llm_engine
        detectors: dict[str, LoopDetector | None] = {}
        token_ids: dict[str, list[int]] = {}
        texts: dict[str, list[str]] = {}
        skip_special: dict[str, bool] = {}
        for index, request in enumerate(requests):
            request_id = str(index)
            decoding = request.settings or settings  # a request's own decoding (the crown runner), else the job's
            params = SamplingParams(
                n=1,
                temperature=decoding.temperature,
                top_p=decoding.top_p,
                top_k=decoding.top_k,
                max_tokens=decoding.max_new_tokens,
                seed=request.seed,
                stop_token_ids=stop_token_ids,
                skip_special_tokens=decoding.skip_special_tokens,
                output_kind=RequestOutputKind.DELTA,
            )
            engine.add_request(request_id, TokensPrompt(prompt_token_ids=request.prompt_token_ids), params)
            detectors[request_id] = LoopDetector(decoding.loop_stop) if decoding.loop_stop else None
            skip_special[request_id] = decoding.skip_special_tokens
            token_ids[request_id] = []
            texts[request_id] = []

        samples: dict[str, GrpoSample] = {}
        progress = _Progress(len(requests))
        while engine.has_unfinished_requests():
            if deadline_unix is not None and time.time() >= deadline_unix:
                self._stop_at_deadline(engine, samples, token_ids, texts)
                break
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
                    text = self.tokenizer.decode(kept, skip_special_tokens=skip_special[request_id])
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
        progress.log(samples)
        unfinished = sum(1 for sample in samples.values() if sample.unfinished)
        if unfinished:
            if unfinished == len(requests):
                raise RuntimeError(f"no sample of {len(requests)} finished before the generation time limit")
            logger.warning(
                f"GPU {progress.device}: {unfinished} of {len(requests)} samples unfinished at the generation time limit; "
                f"each scores 0"
            )
        missing = [request_id for request_id in map(str, range(len(requests))) if request_id not in samples]
        if missing:
            raise RuntimeError(f"the engine finished without an output for {len(missing)} requests")
        return [samples[str(index)] for index in range(len(requests))]

    @staticmethod
    def _stop_at_deadline(
        engine, samples: dict[str, GrpoSample], token_ids: dict[str, list[int]], texts: dict[str, list[str]]
    ) -> None:
        """Abort every request still running or waiting and keep it as an unfinished sample."""
        pending = [request_id for request_id in token_ids if request_id not in samples]
        if pending:
            engine.abort_request(pending)
        for request_id in pending:
            samples[request_id] = GrpoSample(
                text="".join(texts[request_id]), capped=False, unfinished=True, n_tokens=len(token_ids[request_id])
            )


class _Progress:
    """Periodic progress lines for one engine: requests finished, looped and capped so far, and generated tokens/s."""

    def __init__(self, total: int):
        self.total = total
        self.tokens = 0
        self.started = time.monotonic()
        self.last_logged = self.started
        self.device = os.environ.get("CUDA_VISIBLE_DEVICES", "default")
        self.write(0)

    def write(self, finished: int) -> None:
        """The progress file of this engine, when GRPO_VLLM_PROGRESS_DIR_ENV names a folder (written whole, then renamed)."""
        folder = os.environ.get(vcst.GRPO_VLLM_PROGRESS_DIR_ENV)
        if not folder:
            return
        try:
            os.makedirs(folder, exist_ok=True)
            path = os.path.join(folder, f"gpu-{self.device.replace(',', '_').replace('/', '_')}")
            with open(path + ".tmp", "w") as handle:
                handle.write(f"{finished} {self.total} {self.tokens}\n")
            os.replace(path + ".tmp", path)
        except OSError as error:  # progress is an aid for the operators, never the generation's failure
            logger.warning(f"Could not write the progress file in {folder}: {error}")

    def maybe_log(self, samples: dict[str, GrpoSample]) -> None:
        if time.monotonic() - self.last_logged >= vcst.GRPO_VLLM_PROGRESS_LOG_SECONDS:
            self.log(samples)

    def log(self, samples: dict[str, GrpoSample]) -> None:
        now = time.monotonic()
        self.last_logged = now
        self.write(len(samples))
        elapsed = max(now - self.started, 1e-9)
        looped = sum(1 for sample in samples.values() if sample.looped)
        capped = sum(1 for sample in samples.values() if sample.capped)
        unfinished = sum(1 for sample in samples.values() if sample.unfinished)
        logger.info(
            f"GPU {self.device}: {len(samples)}/{self.total} requests finished ({looped} looped, {capped} capped, "
            f"{unfinished} unfinished), "
            f"{self.tokens} tokens in {elapsed:.0f} s, {self.tokens / elapsed:.0f} tokens/s"
        )
