"""vLLM sampler for GRPO absolute scoring. Imported only inside the GRPO evaluator image.

Prompts go in as token ids from the original model's tokenizer, so a submission's tokenizer files and chat template are
never read. Weights are safetensors only, the config is parsed in HF format, and the submission's generation_config.json
supplies neither sampling defaults nor stop tokens: the stop tokens are the original model's.
"""

import os

import validator.evaluation.constants as vcst


# vLLM reads these at import time, so they are set here rather than trusted to the image.
os.environ.update(vcst.GRPO_VLLM_ENV)

from transformers import GenerationConfig
from vllm import LLM
from vllm import SamplingParams
from vllm.inputs import TokensPrompt

from core.models.grpo_eval_models import GrpoGenerationSettings
from validator.evaluation.grpo_generation import GrpoGenerationRequest
from validator.evaluation.grpo_generation import GrpoSample


FINISH_REASON_LENGTH = "length"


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
            dtype="bfloat16",
            max_model_len=max_model_len,
            tensor_parallel_size=tensor_parallel_size,
            enable_prefix_caching=True,
            seed=vcst.GRPO_VLLM_SEED,
            trust_remote_code=False,
        )

    def generate(
        self, requests: list[GrpoGenerationRequest], settings: GrpoGenerationSettings, stop_token_ids: list[int]
    ) -> list[GrpoSample]:
        """One sample per request, in request order."""
        params = [
            SamplingParams(
                n=1,
                temperature=settings.temperature,
                top_p=settings.top_p,
                top_k=settings.top_k,
                max_tokens=settings.max_new_tokens,
                seed=request.seed,
                stop_token_ids=stop_token_ids,
                skip_special_tokens=settings.skip_special_tokens,
            )
            for request in requests
        ]
        prompts = [TokensPrompt(prompt_token_ids=request.prompt_token_ids) for request in requests]
        outputs = self.llm.generate(prompts, params, use_tqdm=False)
        return [
            GrpoSample(text=output.outputs[0].text, capped=output.outputs[0].finish_reason == FINISH_REASON_LENGTH)
            for output in outputs
        ]
