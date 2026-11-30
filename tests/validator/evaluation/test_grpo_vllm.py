"""grpo_vllm against stand-ins for vllm and transformers: the pinned engine inputs and one request per sample."""

import importlib
import sys
from types import ModuleType
from types import SimpleNamespace

import pytest

import validator.evaluation.constants as vcst
from validator.evaluation.grpo_generation import GrpoGenerationRequest
from validator.evaluation.grpo_generation import generation_settings


class FakeLLM:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.calls = []

    def generate(self, prompts, params, use_tqdm):
        self.calls.append((prompts, params))
        return [
            SimpleNamespace(outputs=[SimpleNamespace(text=f"out-{p.seed}", finish_reason="length" if i == 1 else "stop")])
            for i, p in enumerate(params)
        ]


class FakeGenerationConfig:
    eos = None
    missing = False

    @classmethod
    def from_pretrained(cls, model, token=None):
        if cls.missing:
            raise OSError(f"{model} does not appear to have a file named generation_config.json.")
        return SimpleNamespace(eos_token_id=cls.eos)


@pytest.fixture
def grpo_vllm(monkeypatch):
    vllm = ModuleType("vllm")
    vllm.LLM = FakeLLM
    vllm.SamplingParams = SimpleNamespace
    inputs = ModuleType("vllm.inputs")
    inputs.TokensPrompt = SimpleNamespace
    transformers = ModuleType("transformers")
    transformers.GenerationConfig = FakeGenerationConfig
    for name, module in {"vllm": vllm, "vllm.inputs": inputs, "transformers": transformers}.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delitem(sys.modules, "validator.evaluation.grpo_vllm", raising=False)
    yield importlib.import_module("validator.evaluation.grpo_vllm")
    sys.modules.pop("validator.evaluation.grpo_vllm", None)


def test_engine_inputs_are_pinned(grpo_vllm):
    sampler = grpo_vllm.VllmSampler("/tmp/merged", "org/base", max_model_len=9000, tensor_parallel_size=2)

    kwargs = sampler.llm.kwargs
    assert kwargs["model"] == "/tmp/merged"
    assert kwargs["tokenizer"] == "org/base"
    assert kwargs["load_format"] == "safetensors"
    assert kwargs["config_format"] == "hf"
    assert kwargs["tokenizer_mode"] == "hf"
    assert kwargs["generation_config"] == "vllm"
    assert kwargs["trust_remote_code"] is False
    assert kwargs["max_model_len"] == 9000
    assert kwargs["tensor_parallel_size"] == 2
    assert all(grpo_vllm.os.environ[name] == value for name, value in vcst.GRPO_VLLM_ENV.items())


def test_one_request_per_sample_with_its_seed_and_the_task_settings(grpo_vllm):
    sampler = grpo_vllm.VllmSampler("m", "org/base", max_model_len=100, tensor_parallel_size=1)
    requests = [GrpoGenerationRequest(row_index=0, sample_index=j, prompt_token_ids=[1, 2], seed=100 + j) for j in range(2)]

    samples = sampler.generate(requests, generation_settings(), stop_token_ids=[7])

    ((prompts, params),) = sampler.llm.calls
    assert [p.prompt_token_ids for p in prompts] == [[1, 2], [1, 2]]
    assert [p.seed for p in params] == [100, 101]
    assert {(p.n, p.temperature, p.top_p, p.top_k, p.max_tokens, p.skip_special_tokens) for p in params} == {
        (1, 1.0, 0.95, 20, 32768, False)
    }
    assert params[0].stop_token_ids == [7]
    assert [(s.text, s.capped) for s in samples] == [("out-100", False), ("out-101", True)]


def test_stop_tokens_come_from_the_original_models_generation_config(grpo_vllm, monkeypatch):
    monkeypatch.setattr(FakeGenerationConfig, "eos", [151645, 151643])
    assert grpo_vllm.original_stop_token_ids("org/base", None) == [151645, 151643]
    monkeypatch.setattr(FakeGenerationConfig, "eos", 2)
    assert grpo_vllm.original_stop_token_ids("org/base", None) == [2]
    monkeypatch.setattr(FakeGenerationConfig, "missing", True)
    assert grpo_vllm.original_stop_token_ids("org/base", None) == []
