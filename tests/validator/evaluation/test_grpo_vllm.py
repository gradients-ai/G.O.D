"""grpo_vllm against stand-ins for vllm and transformers: the pinned engine inputs and one request per sample."""

import importlib
import sys
from types import ModuleType
from types import SimpleNamespace

import pytest

import validator.evaluation.constants as vcst
from core.models.grpo_eval_models import GrpoLoopRule
from core.models.grpo_eval_models import GrpoTokenBudget
from validator.evaluation.grpo_generation import GrpoGenerationRequest
from validator.evaluation.grpo_generation import generation_settings


class FakeEngine:
    """LLMEngine's streaming surface: add_request, step, abort_request, has_unfinished_requests.

    A request's tokens are scripted per seed (default: three steps of two tokens then a stop), streamed DELTA-wise one
    step at a time; requests are stepped in a rotating order, as a continuous batch interleaves them.
    """

    def __init__(self, scripts):
        self.scripts = scripts
        self.requests = {}
        self.aborted = []
        self.steps = 0

    def add_request(self, request_id, prompt, params):
        assert params.output_kind == "DELTA"
        script = self.scripts.get(params.seed, ([[1, 2], [3, 4], [5, 6]], "stop"))
        self.requests[request_id] = {"params": params, "prompt": prompt, "chunks": list(script[0]), "finish": script[1]}

    def has_unfinished_requests(self):
        return bool(self.requests)

    def step(self):
        self.steps += 1
        ids = list(self.requests)
        ids = ids[self.steps % len(ids) :] + ids[: self.steps % len(ids)]
        outputs = []
        for request_id in ids:
            request = self.requests[request_id]
            chunk = request["chunks"].pop(0)
            finished = not request["chunks"]
            finish_reason = request["finish"] if finished else None
            completion = SimpleNamespace(token_ids=chunk, text="".join(f"<{t}>" for t in chunk), finish_reason=finish_reason)
            outputs.append(SimpleNamespace(request_id=request_id, outputs=[completion], finished=finished))
            if finished:
                del self.requests[request_id]
        return outputs

    def abort_request(self, request_ids):
        self.aborted.extend(request_ids)
        for request_id in request_ids:
            self.requests.pop(request_id, None)


class FakeTokenizer:
    def decode(self, token_ids, skip_special_tokens):
        return "".join(f"<{t}>" for t in token_ids)


class FakeLLM:
    scripts: dict = {}

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.llm_engine = FakeEngine(FakeLLM.scripts)

    def get_tokenizer(self):
        return FakeTokenizer()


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
    sampling_params = ModuleType("vllm.sampling_params")
    sampling_params.RequestOutputKind = SimpleNamespace(DELTA="DELTA")
    transformers = ModuleType("transformers")
    transformers.GenerationConfig = FakeGenerationConfig
    modules = {"vllm": vllm, "vllm.inputs": inputs, "vllm.sampling_params": sampling_params, "transformers": transformers}
    for name, module in modules.items():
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
    assert kwargs["enable_prefix_caching"] is False
    assert kwargs["language_model_only"] is True
    assert all(grpo_vllm.os.environ[name] == value for name, value in vcst.GRPO_VLLM_ENV.items())


def test_one_request_per_sample_with_its_seed_and_the_task_settings(grpo_vllm, monkeypatch):
    monkeypatch.setattr(FakeLLM, "scripts", {101: ([[9], [8, 7]], "length")})
    sampler = grpo_vllm.VllmSampler("m", "org/base", max_model_len=100, tensor_parallel_size=1)
    requests = [GrpoGenerationRequest(row_index=0, sample_index=j, prompt_token_ids=[1, 2], seed=100 + j) for j in range(2)]

    samples = sampler.generate(requests, generation_settings(), stop_token_ids=[7])

    assert [(s.text, s.capped, s.looped, s.n_tokens) for s in samples] == [
        ("<1><2><3><4><5><6>", False, False, 6),
        ("<9><8><7>", True, False, 3),
    ]


def test_every_request_carries_the_task_settings_and_its_own_seed(grpo_vllm):
    sampler = grpo_vllm.VllmSampler("m", "org/base", max_model_len=100, tensor_parallel_size=1)
    engine = sampler.llm.llm_engine
    seen = []
    original_add = engine.add_request

    def add_request(request_id, prompt, params):
        seen.append((request_id, prompt.prompt_token_ids, params))
        original_add(request_id, prompt, params)

    engine.add_request = add_request
    requests = [GrpoGenerationRequest(row_index=0, sample_index=j, prompt_token_ids=[1, 2], seed=100 + j) for j in range(2)]

    sampler.generate(requests, generation_settings(), stop_token_ids=[7])

    assert [(rid, ids, p.seed) for rid, ids, p in seen] == [("0", [1, 2], 100), ("1", [1, 2], 101)]
    assert {(p.n, p.temperature, p.top_p, p.top_k, p.max_tokens, p.skip_special_tokens) for _, _, p in seen} == {
        (1, 1.0, 0.95, 20, 32768, False)
    }
    assert seen[0][2].stop_token_ids == [7]


def test_a_looping_sample_is_aborted_where_the_rule_fires_and_the_others_finish(grpo_vllm, monkeypatch):
    rule = GrpoLoopRule(ngram_tokens=2, repeats=3)
    # Seed 200 repeats [4, 5]: its third [4, 5] ends on its 6th token, in the middle of the second chunk.
    monkeypatch.setattr(FakeLLM, "scripts", {200: ([[4, 5, 4, 5], [4, 5, 4, 5], [4, 5, 4, 5], [9]], "length")})
    sampler = grpo_vllm.VllmSampler("m", "org/base", max_model_len=100, tensor_parallel_size=1)
    settings = generation_settings().model_copy(update={"loop_stop": rule})
    requests = [GrpoGenerationRequest(row_index=0, sample_index=j, prompt_token_ids=[1], seed=200 + j) for j in range(2)]

    looped, normal = sampler.generate(requests, settings, stop_token_ids=[7])

    assert sampler.llm.llm_engine.aborted == ["0"]
    assert (looped.text, looped.capped, looped.looped, looped.n_tokens) == ("<4><5><4><5><4><5>", False, True, 6)
    assert (normal.text, normal.capped, normal.looped) == ("<1><2><3><4><5><6>", False, False)


def test_without_a_loop_rule_nothing_is_aborted(grpo_vllm, monkeypatch):
    monkeypatch.setattr(FakeLLM, "scripts", {300: ([[4, 4, 4, 4], [4, 4, 4, 4]], "length")})
    sampler = grpo_vllm.VllmSampler("m", "org/base", max_model_len=100, tensor_parallel_size=1)
    settings = generation_settings().model_copy(update={"loop_stop": None})
    requests = [GrpoGenerationRequest(row_index=0, sample_index=0, prompt_token_ids=[1], seed=300)]

    (sample,) = sampler.generate(requests, settings, stop_token_ids=[7])

    assert sampler.llm.llm_engine.aborted == []
    assert (sample.capped, sample.looped, sample.n_tokens) == (True, False, 8)


class Lines:
    def __init__(self):
        self.lines = []

    def info(self, message):
        self.lines.append(message)


def test_each_engine_logs_its_progress_while_generating(grpo_vllm, monkeypatch):
    lines = Lines()
    monkeypatch.setattr(grpo_vllm, "logger", lines)
    monkeypatch.setattr(grpo_vllm.vcst, "GRPO_VLLM_PROGRESS_LOG_SECONDS", 0)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    sampler = grpo_vllm.VllmSampler("m", "org/base", max_model_len=100, tensor_parallel_size=1)
    requests = [GrpoGenerationRequest(row_index=0, sample_index=j, prompt_token_ids=[1], seed=400 + j) for j in range(2)]

    sampler.generate(requests, generation_settings(), stop_token_ids=[7])

    assert len(lines.lines) >= 2
    assert lines.lines[0].startswith("GPU 1: 0/2 requests finished")
    assert lines.lines[-1].startswith("GPU 1: 2/2 requests finished (0 looped, 0 capped, 0 over budget), 12 tokens in")
    assert lines.lines[-1].endswith("tokens/s")


def test_stop_tokens_come_from_the_original_models_generation_config(grpo_vllm, monkeypatch):
    monkeypatch.setattr(FakeGenerationConfig, "eos", [151645, 151643])
    assert grpo_vllm.original_stop_token_ids("org/base", None) == [151645, 151643]
    monkeypatch.setattr(FakeGenerationConfig, "eos", 2)
    assert grpo_vllm.original_stop_token_ids("org/base", None) == [2]
    monkeypatch.setattr(FakeGenerationConfig, "missing", True)
    assert grpo_vllm.original_stop_token_ids("org/base", None) == []


@pytest.mark.parametrize("finish_reason", ["abort", "error", None])
def test_a_request_the_engine_ends_without_a_stop_or_the_cap_fails_the_generation(grpo_vllm, monkeypatch, finish_reason):
    # An aborted or failed request is the engine failing: never scored as the (possibly empty) text it produced.
    monkeypatch.setattr(FakeLLM, "scripts", {501: ([[9]], finish_reason)})
    sampler = grpo_vllm.VllmSampler("m", "org/base", max_model_len=100, tensor_parallel_size=1)
    requests = [GrpoGenerationRequest(row_index=0, sample_index=j, prompt_token_ids=[1], seed=500 + j) for j in range(2)]

    with pytest.raises(RuntimeError, match="finish reason"):
        sampler.generate(requests, generation_settings(), stop_token_ids=[7])


def _budget_requests(n_rows: int, samples_per_prompt: int = 2) -> list[GrpoGenerationRequest]:
    return [
        GrpoGenerationRequest(row_index=row, sample_index=j, prompt_token_ids=[1], seed=500 + row * samples_per_prompt + j)
        for row in range(n_rows)
        for j in range(samples_per_prompt)
    ]


def _long_scripts(requests, long_seeds):
    """Seeds in long_seeds run 6 steps of 4 tokens to the cap; the others stop after 1 step of 2 tokens."""
    return {r.seed: ([[1, 1, 1, 1]] * 6, "length") if r.seed in long_seeds else ([[2, 2]], "stop") for r in requests}


@pytest.mark.parametrize("check_seconds", [0, 10**9])
def test_samples_past_the_token_budget_are_over_budget_whenever_the_engine_checks(grpo_vllm, monkeypatch, check_seconds):
    # One group, 4 samples, 5 tokens per sample: 20 tokens. Lengths in request order 24, 2, 24, 2: the running total
    # passes 20 at the first sample, so all four are over budget.
    monkeypatch.setattr(grpo_vllm.vcst, "GRPO_EVAL_TOKEN_BUDGET_CHECK_SECONDS", check_seconds)
    requests = _budget_requests(2)
    monkeypatch.setattr(FakeLLM, "scripts", _long_scripts(requests, {500, 502}))
    sampler = grpo_vllm.VllmSampler("m", "org/base", max_model_len=100, tensor_parallel_size=1)
    settings = generation_settings().model_copy(
        update={"token_budget": GrpoTokenBudget(tokens_per_sample=5, groups=1), "loop_stop": None}
    )

    samples = sampler.generate(requests, settings, stop_token_ids=[7])

    assert [s.over_budget for s in samples] == [True, True, True, True]


@pytest.mark.parametrize("check_seconds", [0, 10**9])
def test_the_cut_is_the_same_whenever_the_engine_checks(grpo_vllm, monkeypatch, check_seconds):
    # One group, 6 samples x 9 tokens = 54. Lengths 2, 2, 24, 24, 2, 2: the running totals 2, 4, 28, 52, 54, 56 pass
    # 54 at the sixth sample only.
    monkeypatch.setattr(grpo_vllm.vcst, "GRPO_EVAL_TOKEN_BUDGET_CHECK_SECONDS", check_seconds)
    requests = _budget_requests(3)
    monkeypatch.setattr(FakeLLM, "scripts", _long_scripts(requests, {502, 503}))
    sampler = grpo_vllm.VllmSampler("m", "org/base", max_model_len=100, tensor_parallel_size=1)
    settings = generation_settings().model_copy(
        update={"token_budget": GrpoTokenBudget(tokens_per_sample=9, groups=1), "loop_stop": None}
    )

    samples = sampler.generate(requests, settings, stop_token_ids=[7])

    assert [s.over_budget for s in samples] == [False, False, False, False, False, True]
    assert [s.n_tokens for s in samples[:5]] == [2, 2, 24, 24, 2]


def test_unfinished_samples_already_past_the_budget_are_aborted(grpo_vllm, monkeypatch):
    # One group, 4 samples x 3 tokens = 12. Every sample runs to 24 tokens; after the first step each has 4, so the
    # running total passes 12 at the fourth sample, which is aborted; once the first ones grow, the rest go too.
    monkeypatch.setattr(grpo_vllm.vcst, "GRPO_EVAL_TOKEN_BUDGET_CHECK_SECONDS", 0)
    requests = _budget_requests(2)
    monkeypatch.setattr(FakeLLM, "scripts", _long_scripts(requests, {500, 501, 502, 503}))
    sampler = grpo_vllm.VllmSampler("m", "org/base", max_model_len=100, tensor_parallel_size=1)
    settings = generation_settings().model_copy(
        update={"token_budget": GrpoTokenBudget(tokens_per_sample=3, groups=1), "loop_stop": None}
    )

    samples = sampler.generate(requests, settings, stop_token_ids=[7])

    assert all(s.over_budget for s in samples)
    assert sorted(sampler.llm.llm_engine.aborted) == ["0", "1", "2", "3"]
    assert all(s.n_tokens < 24 for s in samples)


def test_within_the_budget_nothing_is_aborted(grpo_vllm, monkeypatch):
    monkeypatch.setattr(grpo_vllm.vcst, "GRPO_EVAL_TOKEN_BUDGET_CHECK_SECONDS", 0)
    sampler = grpo_vllm.VllmSampler("m", "org/base", max_model_len=100, tensor_parallel_size=1)

    samples = sampler.generate(_budget_requests(2), generation_settings(), stop_token_ids=[7])

    assert sampler.llm.llm_engine.aborted == []
    assert not any(s.over_budget for s in samples)
